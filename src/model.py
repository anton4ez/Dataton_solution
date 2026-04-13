"""
Speaker ID model definitions.

Includes:
  - ECAPA_TDNN_1024  : large ECAPA-TDNN (1024 channels, 256-dim embedding)
  - ECAPASpeakerId   : wrapper with MelFrontend + classification head
                       (compatible with baseline checkpoints)
  - load_pretrained  : helper to initialise from SpeechBrain / WeSpeaker ckpt
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Union

from .mel_frontend import MelFrontend
from .ecapa import ECAPA_TDNN          # baseline 512-ch version
from .aam_softmax import AAMSoftmax, SubcenterAAMSoftmax


# ---------------------------------------------------------------------------
# Large ECAPA-TDNN (1024 channels, 256-dim embedding)
# ---------------------------------------------------------------------------

class ASTP(nn.Module):
    """Attentive Statistics Pooling."""

    def __init__(self, in_dim: int, bottleneck_dim: int = 128):
        super().__init__()
        self.linear1 = nn.Conv1d(in_dim, bottleneck_dim, 1)
        self.linear2 = nn.Conv1d(bottleneck_dim, in_dim, 1)

    @property
    def out_dim(self) -> int:
        return 2 * self.in_dim if hasattr(self, '_in_dim') else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, C, T)
        alpha = torch.softmax(self.linear2(torch.tanh(self.linear1(x))), dim=2)
        mean = (alpha * x).sum(dim=2)
        var = (alpha * x.pow(2)).sum(dim=2) - mean.pow(2)
        std = var.clamp(min=1e-7).sqrt()
        return torch.cat([mean, std], dim=1)


class Conv1dBnRelu(nn.Module):
    def __init__(self, in_c, out_c, k=1, s=1, p=0, d=1):
        super().__init__()
        self.conv = nn.Conv1d(in_c, out_c, k, s, p, d)
        self.bn = nn.BatchNorm1d(out_c)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))


class Res2Conv1d(nn.Module):
    def __init__(self, channels, k=3, s=1, p=2, d=2, scale=8):
        super().__init__()
        assert channels % scale == 0
        self.scale = scale
        w = channels // scale
        n = scale - 1
        # p is already the correct same-length padding (= dilation for k=3)
        self.convs = nn.ModuleList(
            [nn.Conv1d(w, w, k, s, p, d) for _ in range(n)]
        )
        self.bns = nn.ModuleList([nn.BatchNorm1d(w) for _ in range(n)])
        self.width = w
        self.nums = n

    def forward(self, x):
        spx = torch.split(x, self.width, 1)
        out, sp = [], spx[0]
        for i, (c, b) in enumerate(zip(self.convs, self.bns)):
            sp = sp + spx[i] if i >= 1 else sp
            sp = F.relu(b(c(sp)))
            out.append(sp)
        out.append(spx[self.nums])
        return torch.cat(out, 1)


class SEConnect(nn.Module):
    def __init__(self, channels, bn=128):
        super().__init__()
        self.fc1 = nn.Linear(channels, bn)
        self.fc2 = nn.Linear(bn, channels)

    def forward(self, x):
        s = torch.sigmoid(self.fc2(F.relu(self.fc1(x.mean(2)))))
        return x * s.unsqueeze(2)


class SERes2Block(nn.Module):
    def __init__(self, channels, k, s, p, d, scale):
        super().__init__()
        self.block = nn.Sequential(
            Conv1dBnRelu(channels, channels),
            Res2Conv1d(channels, k, s, p, d, scale),
            Conv1dBnRelu(channels, channels),
            SEConnect(channels),
        )

    def forward(self, x):
        return x + self.block(x)


class ECAPA_TDNN_Large(nn.Module):
    """
    ECAPA-TDNN with 1024 channels and 256-dim embeddings.
    ~21M parameters — significantly more powerful than baseline 512-ch version.
    """

    def __init__(self, feat_dim: int = 80, channels: int = 1024, embed_dim: int = 256):
        super().__init__()
        self.embed_dim = embed_dim
        self.channels = channels

        self.layer1 = Conv1dBnRelu(feat_dim, channels, k=5, p=2)
        self.layer2 = SERes2Block(channels, k=3, s=1, p=2, d=2, scale=8)
        self.layer3 = SERes2Block(channels, k=3, s=1, p=3, d=3, scale=8)
        self.layer4 = SERes2Block(channels, k=3, s=1, p=4, d=4, scale=8)

        cat_channels = channels * 3
        out_channels = channels * 3
        self.conv = nn.Conv1d(cat_channels, out_channels, 1)
        self.pool = ASTP(in_dim=out_channels)
        pool_out_dim = out_channels * 2
        self.bn = nn.BatchNorm1d(pool_out_dim)
        self.linear = nn.Linear(pool_out_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, feat_dim) → (B, embed_dim)"""
        x = x.permute(0, 2, 1)   # (B, feat_dim, T)
        o1 = self.layer1(x)
        o2 = self.layer2(o1)
        o3 = self.layer3(o2)
        o4 = self.layer4(o3)
        out = F.relu(self.conv(torch.cat([o2, o3, o4], dim=1)))
        out = self.linear(self.bn(self.pool(out)))
        return out

    def __str__(self):
        return f"ECAPA_TDNN_Large_{self.channels}ch_{self.embed_dim}emb"


# ---------------------------------------------------------------------------
# Full model: frontend + encoder + (optional) classification head
# ---------------------------------------------------------------------------

class ECAPASpeakerId(nn.Module):
    """
    Wrapper combining MelFrontend + ECAPA backbone + optional classifier.

    Supports both:
      - Classification head (CrossEntropy or AAM-Softmax) for training
      - Embedding extraction for inference/retrieval
    """

    def __init__(
        self,
        sample_rate: int,
        n_fft: int,
        hop_length: int,
        n_mels: int,
        embed_dim: int = 256,
        channels: int = 1024,
        num_classes: Optional[int] = None,
        loss_type: str = "aam",          # "ce" | "aam" | "subcenter_aam"
        aam_margin: float = 0.2,
        aam_scale: float = 30.0,
        aam_k: int = 3,                  # sub-centers (only for subcenter_aam)
    ):
        super().__init__()
        self.frontend = MelFrontend(sample_rate, n_fft, hop_length, n_mels)
        self.encoder = ECAPA_TDNN_Large(feat_dim=n_mels, channels=channels, embed_dim=embed_dim)

        self.classifier: Optional[nn.Module] = None
        if num_classes:
            if loss_type == "ce":
                self.classifier = nn.Linear(embed_dim, num_classes)
            elif loss_type == "aam":
                self.classifier = AAMSoftmax(embed_dim, num_classes, aam_margin, aam_scale)
            elif loss_type == "subcenter_aam":
                self.classifier = SubcenterAAMSoftmax(
                    embed_dim, num_classes, aam_margin, aam_scale, k=aam_k
                )

        self.loss_type = loss_type

    def forward(
        self,
        waveform: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Training forward.
        If loss_type in {aam, subcenter_aam}: returns loss scalar.
        If loss_type == "ce":               returns logits.
        """
        emb = self.extract_embeddings(waveform)
        if self.classifier is None:
            return emb
        if self.loss_type in ("aam", "subcenter_aam") and labels is not None:
            return self.classifier(emb, labels)
        return self.classifier(emb)

    def extract_embeddings(self, waveform: torch.Tensor) -> torch.Tensor:
        """Inference: returns L2-normalised embeddings (B, embed_dim)."""
        feats = self.frontend(waveform)
        emb = self.encoder(feats)
        return F.normalize(emb, p=2, dim=1)


# ---------------------------------------------------------------------------
# Compatibility shim for baseline (512ch, 192-dim, CE head)
# ---------------------------------------------------------------------------

class ECAPASpeakerIdBaseline(nn.Module):
    """
    Drop-in replacement for the baseline ECAPASpeakerId.
    Uses the original 512-channel ECAPA_TDNN with CrossEntropy head.
    """

    def __init__(
        self,
        sample_rate: int,
        n_fft: int,
        hop_length: int,
        n_mels: int,
        embed_dim: int = 192,
        num_classes: Optional[int] = None,
    ):
        super().__init__()
        self.frontend = MelFrontend(sample_rate, n_fft, hop_length, n_mels)
        self.ecapa = ECAPA_TDNN(feat_dim=n_mels, embed_dim=embed_dim)
        self.classifier = (
            nn.Linear(embed_dim, num_classes) if num_classes else None
        )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        feats = self.frontend(waveform)
        emb = self.ecapa(feats)
        return self.classifier(emb) if self.classifier else emb

    def extract_embeddings(self, waveform: torch.Tensor) -> torch.Tensor:
        feats = self.frontend(waveform)
        return self.ecapa(feats)


# ---------------------------------------------------------------------------
# Pretrained weight loaders
# ---------------------------------------------------------------------------

def load_speechbrain_weights(
    model: ECAPASpeakerId,
    sb_ckpt_path: str,
) -> ECAPASpeakerId:
    """
    Attempt to load SpeechBrain ECAPA-TDNN weights.
    SpeechBrain stores weights in a different key naming convention.
    This performs a best-effort key remapping.

    Args:
        model     : ECAPASpeakerId instance (channels=1024, embed_dim=256 or 192)
        sb_ckpt_path : path to SpeechBrain .ckpt file
                       (e.g. pretrained_models/spkrec-ecapa-voxceleb/embedding_model.ckpt)
    Returns:
        model with loaded weights (in-place)
    """
    state = torch.load(sb_ckpt_path, map_location="cpu")
    if "model" in state:
        state = state["model"]

    # Drop unexpected keys; load matching ones
    model_state = model.state_dict()
    matched, skipped = {}, []
    for k, v in state.items():
        if k in model_state and model_state[k].shape == v.shape:
            matched[k] = v
        else:
            skipped.append(k)

    model.load_state_dict(matched, strict=False)
    print(f"[load_speechbrain_weights] loaded {len(matched)} / {len(state)} tensors "
          f"(skipped {len(skipped)})")
    return model


# ---------------------------------------------------------------------------
# SpeechBrain fine-tune wrapper
# ---------------------------------------------------------------------------

class SpeechBrainFineTune(nn.Module):
    """
    Fine-tunable wrapper around SpeechBrain's pretrained ECAPA-TDNN.

    Keeps SpeechBrain's Fbank + CMVN feature extraction intact,
    replaces the classifier head with AAM-Softmax for metric learning.
    """

    def __init__(
        self,
        sb_model_path: str,
        num_classes: Optional[int] = None,
        aam_margin: float = 0.2,
        aam_scale: float = 30.0,
        device: str = "cpu",
    ):
        super().__init__()
        from speechbrain.inference.speaker import EncoderClassifier
        import os

        savedir = os.path.join("pretrained_models", os.path.basename(sb_model_path))
        sb = EncoderClassifier.from_hparams(
            source=sb_model_path,
            savedir=savedir,
            run_opts={"device": device},
        )

        # Extract trainable SpeechBrain modules
        self.compute_features = sb.mods.compute_features
        self.mean_var_norm = sb.mods.mean_var_norm
        self.embedding_model = sb.mods.embedding_model
        self.encoder = self.embedding_model   # alias for train_augmented.py print
        self.embed_dim = 192

        # AAM-Softmax head
        self.classifier: Optional[nn.Module] = None
        if num_classes:
            self.classifier = AAMSoftmax(self.embed_dim, num_classes, aam_margin, aam_scale)

        self.loss_type = "aam"

    def extract_embeddings(self, waveform: torch.Tensor) -> torch.Tensor:
        """waveform: (B, T) → (B, 192) L2-normalised embeddings."""
        feats = self.compute_features(waveform)            # (B, T, n_mels)
        lens = torch.ones(waveform.shape[0], device=waveform.device)
        feats = self.mean_var_norm(feats, lens)
        emb = self.embedding_model(feats)                  # (B, 1, 192) or (B, 192)
        if emb.dim() == 3:
            emb = emb.squeeze(1)
        return F.normalize(emb, p=2, dim=1)

    def forward(
        self,
        waveform: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        emb = self.extract_embeddings(waveform)
        if self.classifier is not None and labels is not None:
            return self.classifier(emb, labels)
        return emb

    def __str__(self):
        return f"SpeechBrainFineTune(embed_dim={self.embed_dim})"


def build_model(cfg: dict, num_classes: Optional[int] = None):
    """
    Build model from a config dict.

    If cfg contains "model_type": "speechbrain_finetune", returns SpeechBrainFineTune.
    Otherwise returns ECAPASpeakerId (default).
    """
    if cfg.get("model_type") == "speechbrain_finetune":
        device_cfg = cfg.get("device", "auto")
        if device_cfg == "auto":
            import torch as _torch
            device_cfg = "cuda" if _torch.cuda.is_available() else "cpu"
        return SpeechBrainFineTune(
            sb_model_path=cfg["sb_model_path"],
            num_classes=num_classes,
            aam_margin=cfg.get("aam_margin", 0.2),
            aam_scale=cfg.get("aam_scale", 30.0),
            device=device_cfg,
        )

    return ECAPASpeakerId(
        sample_rate=cfg["sample_rate"],
        n_fft=cfg["n_fft"],
        hop_length=cfg["hop_length"],
        n_mels=cfg["n_mels"],
        embed_dim=cfg.get("embed_dim", 256),
        channels=cfg.get("channels", 1024),
        num_classes=num_classes,
        loss_type=cfg.get("loss_type", "aam"),
        aam_margin=cfg.get("aam_margin", 0.2),
        aam_scale=cfg.get("aam_scale", 30.0),
        aam_k=cfg.get("aam_k", 3),
    )
