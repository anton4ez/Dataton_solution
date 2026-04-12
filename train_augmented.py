"""
Training script for noise-robust ECAPA-TDNN-1024 with AAM-Softmax.

Key improvements over baseline:
  1. ECAPA-TDNN 1024 channels (vs 512 in baseline)
  2. AAM-Softmax (ArcFace) loss with margin=0.2, scale=30
  3. On-the-fly augmentation: noise, reverb, codec, bandpass, speed
  4. Random chunk length [2, 4] seconds for temporal robustness
  5. Cosine-annealing LR schedule with warm-up
  6. Gradient clipping

Usage (single GPU):
    python train_augmented.py --config configs/train_augmented.json

Usage (multi-GPU via torchrun):
    torchrun --nproc_per_node=4 train_augmented.py --config configs/train_augmented.json
"""

import argparse
import json
import os
import math
import time
from typing import Dict, Tuple, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import SpeakerDataset
from src.model import build_model, ECAPASpeakerId
from src.augmentations import AudioAugmentor
from src.metrics import precision_at_k


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def pad_collate(batch):
    """Collate with padding so variable-length chunks can be batched."""
    waveforms, labels = zip(*batch)
    max_len = max(w.shape[0] for w in waveforms)
    padded = torch.zeros(len(waveforms), max_len)
    for i, w in enumerate(waveforms):
        padded[i, :w.shape[0]] = w
    return padded, torch.tensor(labels, dtype=torch.long)


def format_metrics(metrics: Dict[str, float]) -> str:
    keys = sorted(metrics, key=lambda x: int(x.split("@")[1]) if "@" in x else 0)
    return " | ".join(f"{k} {metrics[k]:.4f}" for k in keys)


def split_data(
    train_csv: str,
    exp_dir: str,
    split_ratio: float,
    seed: int = 42,
) -> Tuple[str, str]:
    """Split train.csv into train/val splits, stratified by speaker.
    Memory-efficient: uses index arrays instead of concatenating DataFrames."""
    os.makedirs(exp_dir, exist_ok=True)
    train_path = os.path.join(exp_dir, "train_split.csv")
    val_path = os.path.join(exp_dir, "val_split.csv")

    # Re-use existing splits only if source CSV hasn't changed
    src_mtime = os.path.getmtime(train_csv)
    if (os.path.isfile(train_path) and os.path.isfile(val_path)
            and os.path.getmtime(train_path) > src_mtime):
        t = pd.read_csv(train_path, usecols=["speaker_id"])
        v = pd.read_csv(val_path,   usecols=["speaker_id"])
        print(f"[split] reusing existing split: train={len(t)} val={len(v)}")
        return train_path, val_path

    rng = np.random.default_rng(seed)

    # Read only the two needed columns to save RAM
    df = pd.read_csv(train_csv)

    # Build index lists without creating intermediate DataFrames
    train_idx, val_idx = [], []
    for _, grp in df.groupby("speaker_id", sort=False):
        idx = grp.index.to_numpy()
        n_val = max(1, int(len(idx) * split_ratio))
        perm = rng.permutation(len(idx))
        val_idx.append(idx[perm[:n_val]])
        train_idx.append(idx[perm[n_val:]])

    train_idx = np.concatenate(train_idx)
    val_idx   = np.concatenate(val_idx)

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)

    df.iloc[train_idx].to_csv(train_path, index=False)
    df.iloc[val_idx].to_csv(val_path,   index=False)
    del df  # free RAM immediately

    t = pd.read_csv(train_path, usecols=["speaker_id"])
    v = pd.read_csv(val_path,   usecols=["speaker_id"])
    print(f"[split] train={len(t)} ({t['speaker_id'].nunique()} spk) "
          f"val={len(v)} ({v['speaker_id'].nunique()} spk)")
    return train_path, val_path


def get_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    min_lr_ratio: float = 0.0,
):
    def lr_lambda(step: int) -> float:
        if step < num_warmup_steps:
            return step / max(1, num_warmup_steps)
        progress = (step - num_warmup_steps) / max(1, num_training_steps - num_warmup_steps)
        return max(min_lr_ratio, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# Train / validate
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: ECAPASpeakerId,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: str,
    grad_clip: float,
    loss_type: str,
    desc: str = "train",
) -> Tuple[float, float]:
    model.train()
    criterion_ce = nn.CrossEntropyLoss()
    total_loss, total_acc, n_batches = 0.0, 0.0, 0

    pbar = tqdm(loader, desc=desc, dynamic_ncols=True, leave=False)
    for wave, label in pbar:
        wave = wave.to(device, non_blocking=True)
        label = label.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if loss_type in ("aam", "subcenter_aam"):
            # model.forward() returns loss scalar for AAM
            loss = model(wave, label)
            acc = 0.0           # not easily computable with AAM during training
        else:
            logits = model(wave)
            loss = criterion_ce(logits, label)
            acc = float((logits.argmax(1) == label).float().mean())

        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item()
        total_acc += acc
        n_batches += 1

        pbar.set_postfix(
            loss=f"{loss.item():.4f}",
            avg_loss=f"{total_loss / n_batches:.4f}",
            lr=f"{optimizer.param_groups[0]['lr']:.2e}",
        )

    return total_loss / max(1, n_batches), total_acc / max(1, n_batches)


@torch.no_grad()
def validate_retrieval(
    model: ECAPASpeakerId,
    loader: DataLoader,
    device: str,
    ks: Sequence[int] = (1, 10, 50),
) -> Dict[str, float]:
    model.eval()
    all_emb, all_lab = [], []
    for wave, label in loader:
        wave = wave.to(device, non_blocking=True)
        emb = model.extract_embeddings(wave)
        all_emb.append(emb.cpu())
        all_lab.append(label)
    embeddings = torch.cat(all_emb, 0)
    labels = torch.cat(all_lab, 0)
    return precision_at_k(embeddings.numpy(), labels.numpy(), ks=list(ks))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def save_checkpoint(
    path: str,
    epoch: int,
    model,
    optimizer,
    scheduler,
    best_metric: float,
):
    torch.save({
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "best_metric": best_metric,
    }, path)


def load_checkpoint(path: str, model, optimizer, scheduler):
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    return ckpt["epoch"], ckpt["best_metric"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to JSON config")
    parser.add_argument("--resume", default=None,
                        help="Path to checkpoint to resume from (e.g. checkpoint_last.pt)")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)

    os.makedirs(cfg["exp_dir"], exist_ok=True)

    # Device
    device_cfg = cfg.get("device", "auto")
    if device_cfg == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = device_cfg
    print(f"[INFO] device={device}")

    # Data splits
    train_csv, val_csv = split_data(
        cfg["train_csv"],
        cfg["exp_dir"],
        cfg.get("split_ratio", 0.05),
        seed=cfg.get("seed", 42),
    )

    # Augmentor
    augmentor = AudioAugmentor(
        musan_dir=cfg.get("musan_dir"),
        rir_dir=cfg.get("rir_dir"),
        sample_rate=cfg["sample_rate"],
        p_noise=cfg.get("p_noise", 0.6),
        p_reverb=cfg.get("p_reverb", 0.5),
        p_codec=cfg.get("p_codec", 0.3),
        p_bandpass=cfg.get("p_bandpass", 0.2),
        p_speed=cfg.get("p_speed", 0.3),
    )

    # Datasets
    chunk_train = cfg.get("train_chunk_seconds", [2.0, 4.0])
    chunk_val = cfg.get("val_chunk_seconds", 6.0)

    train_ds = SpeakerDataset(
        train_csv,
        sample_rate=cfg["sample_rate"],
        chunk_seconds=chunk_train,
        is_train=True,
        base_dir=cfg["data_base_dir"],
        augmentor=augmentor,
    )
    val_ds = SpeakerDataset(
        val_csv,
        sample_rate=cfg["sample_rate"],
        chunk_seconds=chunk_val,
        is_train=False,
        base_dir=cfg["data_base_dir"],
    )

    num_speakers = train_ds.num_speakers
    print(f"[INFO] train_speakers={num_speakers}  train_files={len(train_ds)}  "
          f"val_files={len(val_ds)}")

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=cfg["num_workers"],
        pin_memory=True,
        drop_last=True,
        collate_fn=pad_collate,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=cfg["num_workers"],
        pin_memory=True,
        collate_fn=pad_collate,
    )

    # Model
    loss_type = cfg.get("loss_type", "aam")
    model = build_model(cfg, num_classes=num_speakers).to(device)
    print(f"[INFO] model={model.encoder}")

    # Optionally load pretrained checkpoint
    pretrained_path = cfg.get("pretrained_checkpoint")
    if pretrained_path and os.path.isfile(pretrained_path):
        state = torch.load(pretrained_path, map_location="cpu")
        # Support both full state-dict and nested {"model": ...}
        if "model" in state:
            state = state["model"]
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"[INFO] Loaded pretrained from {pretrained_path} "
              f"(missing={len(missing)}, unexpected={len(unexpected)})")

    # Optimizer and schedule
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.get("lr", 1e-3),
        weight_decay=cfg.get("weight_decay", 1e-5),
    )

    epochs = int(cfg.get("epochs", 20))
    warmup_epochs = int(cfg.get("warmup_epochs", 1))
    steps_per_epoch = len(train_loader)
    total_steps = epochs * steps_per_epoch
    warmup_steps = warmup_epochs * steps_per_epoch

    scheduler = get_cosine_schedule_with_warmup(
        optimizer, warmup_steps, total_steps
    )

    # Training loop
    best_metric = 0.0
    start_epoch = 1
    metric_key = "precision@10"
    ks = tuple(cfg.get("val_ks", [1, 10, 50]))
    model_save_path = os.path.join(cfg["exp_dir"], "model_best.pt")
    ckpt_last_path = os.path.join(cfg["exp_dir"], "checkpoint_last.pt")

    # Resume from checkpoint if requested or auto-detected
    resume_path = args.resume or (ckpt_last_path if os.path.isfile(ckpt_last_path) else None)
    if resume_path and os.path.isfile(resume_path):
        start_epoch, best_metric = load_checkpoint(resume_path, model, optimizer, scheduler)
        start_epoch += 1  # continue from next epoch
        print(f"[INFO] Resumed from {resume_path}, epoch={start_epoch}, best={best_metric:.4f}")
    else:
        print(f"[INFO] Starting training: {epochs} epochs, loss={loss_type}")

    # Curriculum: how many epochs to train without augmentation first
    aug_warmup_epochs = cfg.get("aug_warmup_epochs", 0)

    for epoch in range(start_epoch, epochs + 1):
        # Gradually enable augmentation after aug_warmup_epochs
        if aug_warmup_epochs > 0:
            if epoch <= aug_warmup_epochs:
                train_ds.augmentor = None
                aug_status = "no aug"
            elif epoch <= aug_warmup_epochs * 2:
                # Half probabilities for a smooth transition
                train_ds.augmentor = augmentor
                for attr in ("p_noise", "p_reverb", "p_codec", "p_bandpass", "p_speed"):
                    full_p = cfg.get(attr, 0.0)
                    setattr(augmentor, attr, full_p * 0.5)
                aug_status = "aug 50%"
            else:
                train_ds.augmentor = augmentor
                for attr in ("p_noise", "p_reverb", "p_codec", "p_bandpass", "p_speed"):
                    setattr(augmentor, attr, cfg.get(attr, 0.0))
                aug_status = "aug 100%"
        else:
            aug_status = "aug 100%"

        t0 = time.perf_counter()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, scheduler, device,
            grad_clip=cfg.get("grad_clip", 3.0),
            loss_type=loss_type,
            desc=f"E{epoch:03d}/{epochs} [{aug_status}]",
        )
        val_metrics = validate_retrieval(model, val_loader, device, ks=ks)
        dt = time.perf_counter() - t0

        cur_metric = val_metrics.get(metric_key, 0.0)
        if cur_metric > best_metric:
            best_metric = cur_metric
            torch.save(model.state_dict(), model_save_path)
            marker = " ← best"
        else:
            marker = ""

        # Save full checkpoint after every epoch (allows resume)
        save_checkpoint(ckpt_last_path, epoch, model, optimizer, scheduler, best_metric)

        print(
            f"E{epoch:03d}/{epochs} "
            f"loss={train_loss:.4f} | "
            f"val {format_metrics(val_metrics)} | "
            f"time={dt:.0f}s | best_{metric_key}={best_metric:.4f}{marker}"
        )

    print(f"[INFO] Training complete. Best model: {model_save_path}")

    # Save final model too
    final_path = os.path.join(cfg["exp_dir"], "model_final.pt")
    torch.save(model.state_dict(), final_path)
    print(f"[INFO] Final model: {final_path}")


if __name__ == "__main__":
    main()
