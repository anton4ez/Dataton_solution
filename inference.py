"""
Robust speaker recognition inference script.

Supports multiple model backends:
  --model_type onnx        : baseline ONNX model
  --model_type pytorch     : our trained ECAPA-1024 .pt checkpoint
  --model_type speechbrain : SpeechBrain pretrained ECAPA-TDNN
  --model_type wespeaker   : WeSpeaker pretrained model

Key features:
  - Multi-chunk averaging: extracts embeddings from multiple overlapping
    segments and averages them → more robust than single random chunk
  - Mean subtraction: removes systematic offset in embedding space
  - AS-Norm: adaptive score normalisation for better ranking
  - FAISS GPU/CPU nearest-neighbour search

Usage (quickest — baseline ONNX):
    python inference.py \
        --model_type onnx \
        --model_path datasets/baseline.onnx \
        --test_csv datasets/test_public.csv \
        --data_dir datasets/ \
        --output submission.csv

Usage (SpeechBrain, best out-of-the-box):
    python inference.py \
        --model_type speechbrain \
        --model_path speechbrain/spkrec-ecapa-voxceleb \
        --test_csv datasets/test_public.csv \
        --data_dir datasets/ \
        --output submission.csv \
        --multi_chunk \
        --chunk_seconds 4.0 \
        --chunk_stride 2.0

Usage (our fine-tuned model):
    python inference.py \
        --model_type pytorch \
        --model_path experiments/best/model_best.pt \
        --config configs/train_augmented.json \
        --test_csv datasets/test_public.csv \
        --data_dir datasets/ \
        --output submission.csv \
        --multi_chunk
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from typing import List, Optional

# Workaround for OpenMP duplicate lib on macOS (faiss + PyTorch both ship libomp)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchaudio
from tqdm import tqdm

# faiss import: try GPU-aware import first, then CPU, then numpy fallback
# Note: faiss-cpu + PyTorch have a known OpenMP conflict on macOS → use numpy there
import platform as _platform
_FAISS_AVAILABLE = False
if _platform.system() != "Darwin":   # skip faiss on macOS to avoid segfault
    try:
        import faiss
        _FAISS_AVAILABLE = True
    except ImportError:
        pass
else:
    print("[search] macOS detected — using numpy fallback for NN search "
          "(faiss will be used on the competition Linux server)")


# ---------------------------------------------------------------------------
# Embedding extraction backends
# ---------------------------------------------------------------------------

class ONNXBackend:
    """Run baseline ONNX model for embedding extraction."""

    def __init__(self, onnx_path: str, device: str = "auto"):
        import onnxruntime as ort

        available = ort.get_available_providers()
        if device == "cpu":
            providers = ["CPUExecutionProvider"]
        else:
            providers = [p for p in ["CUDAExecutionProvider", "CPUExecutionProvider"]
                         if p in available]

        self.session = ort.InferenceSession(onnx_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        provider = self.session.get_providers()[0]
        print(f"[ONNXBackend] provider={provider}")

    def encode_batch(self, waveforms: np.ndarray) -> np.ndarray:
        """waveforms: (B, T) float32 → embeddings: (B, D) float32"""
        return self.session.run(None, {self.input_name: waveforms.astype(np.float32)})[0]


class PyTorchBackend:
    """Our trained ECAPA-1024 .pt model."""

    def __init__(self, ckpt_path: str, config_path: str, device: str = "auto"):
        import json
        from src.model import build_model

        with open(config_path) as f:
            cfg = json.load(f)

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        self.model = build_model(cfg, num_classes=None).to(device)
        state = torch.load(ckpt_path, map_location="cpu")
        # Strip "module." prefix if saved from DDP
        state = {k.replace("module.", ""): v for k, v in state.items()}
        # Drop classifier weights (not needed at inference)
        state = {k: v for k, v in state.items() if not k.startswith("classifier")}
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        if missing:
            print(f"[PyTorchBackend] missing keys: {missing[:5]}...")
        self.model.eval()
        print(f"[PyTorchBackend] loaded from {ckpt_path} on {device}")

    @torch.no_grad()
    def encode_batch(self, waveforms: np.ndarray) -> np.ndarray:
        wav = torch.from_numpy(waveforms).to(self.device)
        emb = self.model.extract_embeddings(wav)
        return emb.cpu().numpy()


class SpeechBrainBackend:
    """
    SpeechBrain pretrained ECAPA-TDNN.

    model_path: HuggingFace repo ID or local directory.
      e.g. "speechbrain/spkrec-ecapa-voxceleb"
           "speechbrain/spkrec-resnet-voxceleb"
    """

    def __init__(self, model_path: str, device: str = "auto", savedir: str = "pretrained_models"):
        from speechbrain.inference.speaker import EncoderClassifier

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        print(f"[SpeechBrainBackend] loading {model_path} (device={device}) ...")
        self.classifier = EncoderClassifier.from_hparams(
            source=model_path,
            savedir=os.path.join(savedir, os.path.basename(model_path)),
            run_opts={"device": device},
        )
        print(f"[SpeechBrainBackend] ready")

    def encode_batch(self, waveforms: np.ndarray) -> np.ndarray:
        """waveforms: (B, T) float32 → (B, D) float32"""
        wav = torch.from_numpy(waveforms).to(self.device)
        with torch.no_grad():
            emb = self.classifier.encode_batch(wav)  # (B, 1, D)
        return emb.squeeze(1).cpu().numpy()


class FineTunedSBBackend:
    """Fine-tuned SpeechBrain model saved via train_augmented.py."""

    def __init__(self, ckpt_path: str, config_path: str, device: str = "auto"):
        import json
        from src.model import build_model

        with open(config_path) as f:
            cfg = json.load(f)

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        self.model = build_model(cfg, num_classes=None).to(device)
        state = torch.load(ckpt_path, map_location="cpu")
        if "model" in state:
            state = state["model"]
        state = {k: v for k, v in state.items() if not k.startswith("classifier")}
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        if missing:
            print(f"[FineTunedSBBackend] missing keys: {len(missing)}")
        self.model.eval()
        print(f"[FineTunedSBBackend] loaded {ckpt_path} on {device}")

    @torch.no_grad()
    def encode_batch(self, waveforms: np.ndarray) -> np.ndarray:
        wav = torch.from_numpy(waveforms).to(self.device)
        emb = self.model.extract_embeddings(wav)
        return emb.cpu().numpy()


class WeSpeakerBackend:
    """
    WeSpeaker pretrained model (ECAPA-TDNN-1024 or ResNet293, VoxCeleb2).

    model_name options:
      "english"                           : WeSpeaker English ECAPA
      path/to/local/model/dir             : local WeSpeaker checkpoint
    """

    def __init__(self, model_name: str, device: str = "auto"):
        import wespeaker

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        print(f"[WeSpeakerBackend] loading {model_name} ...")
        if os.path.isdir(model_name):
            self.model = wespeaker.load_model_local(model_name)
        else:
            self.model = wespeaker.load_model(model_name)
        self.model.set_device(device)
        print(f"[WeSpeakerBackend] ready")

    def encode_batch(self, waveforms: np.ndarray) -> np.ndarray:
        """waveforms: (B, T) float32 → (B, D) float32"""
        results = []
        for wav in waveforms:
            emb = self.model.extract_embedding_wav(
                wav, sample_rate=16000
            )
            results.append(emb)
        return np.stack(results, axis=0)


# ---------------------------------------------------------------------------
# Audio loading and multi-chunk extraction
# ---------------------------------------------------------------------------

def load_audio_full(filepath: str, sample_rate: int = 16000) -> np.ndarray:
    """Load full audio, return (T,) float32 numpy array at `sample_rate`."""
    waveform, sr = torchaudio.load(filepath)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != sample_rate:
        waveform = torchaudio.functional.resample(waveform, sr, sample_rate)
    return waveform.squeeze(0).numpy()


def extract_chunks(
    waveform: np.ndarray,
    chunk_samples: int,
    stride_samples: int,
) -> np.ndarray:
    """
    Extract overlapping chunks from waveform.

    Returns (N_chunks, chunk_samples) float32 array.
    Always returns at least one chunk (pads if audio is shorter).
    """
    T = len(waveform)

    if T < chunk_samples:
        # Pad by repeating
        repeats = (chunk_samples // T) + 1
        padded = np.tile(waveform, repeats)[:chunk_samples]
        return padded[np.newaxis, :]  # (1, chunk_samples)

    starts = list(range(0, T - chunk_samples + 1, stride_samples))
    if not starts:
        starts = [0]

    chunks = [waveform[s: s + chunk_samples] for s in starts]
    return np.stack(chunks, axis=0)  # (N, chunk_samples)


def pad_or_trim(waveform: np.ndarray, target_len: int) -> np.ndarray:
    """Ensure waveform has exactly target_len samples."""
    T = len(waveform)
    if T >= target_len:
        return waveform[:target_len]
    repeats = (target_len // T) + 1
    return np.tile(waveform, repeats)[:target_len]


# ---------------------------------------------------------------------------
# Embedding normalisation and score normalisation
# ---------------------------------------------------------------------------

def l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-12)
    return x / norms


def mean_subtraction(x: np.ndarray) -> np.ndarray:
    """Remove global mean → helps when all recordings share acoustic channel."""
    return x - x.mean(axis=0, keepdims=True)


def as_norm(
    scores: np.ndarray,
    cohort_scores: np.ndarray,
    top_n: int = 300,
) -> np.ndarray:
    """
    Adaptive Score Normalisation (AS-Norm).

    Normalises each score by the statistics of the top-N most similar
    cohort entries for that probe.

    scores        : (N, N) cosine similarity matrix
    cohort_scores : same as scores when cohort == test set
    top_n         : number of impostor scores to use for normalisation
    """
    N = scores.shape[0]
    normed = np.empty_like(scores)

    for i in range(N):
        row = cohort_scores[i]
        # Exclude self
        cohort_row = np.concatenate([row[:i], row[i + 1:]])
        sorted_desc = np.sort(cohort_row)[::-1]
        top = sorted_desc[:top_n]
        mu, sigma = top.mean(), top.std() + 1e-9
        normed[i] = (scores[i] - mu) / sigma

    return normed


# ---------------------------------------------------------------------------
# FAISS nearest-neighbour search (with numpy fallback for macOS dev)
# ---------------------------------------------------------------------------

def _numpy_search_topk(
    embeddings: np.ndarray,
    topk: int,
    batch_size: int = 512,
) -> np.ndarray:
    """Pure numpy cosine search — slow but works everywhere (no faiss needed)."""
    N = embeddings.shape[0]
    k_search = topk + 1
    all_indices = np.empty((N, k_search), dtype=np.int64)

    for start in tqdm(range(0, N, batch_size), desc="Searching (numpy)", leave=False):
        end = min(start + batch_size, N)
        q = embeddings[start:end]                # (B, D)
        scores = q @ embeddings.T                # (B, N) cosine sim (already L2-normed)
        top_idx = np.argsort(-scores, axis=1)[:, :k_search]
        all_indices[start:end] = top_idx

    return all_indices


def build_faiss_index(embeddings: np.ndarray, use_gpu: bool = False):
    """Build FAISS index; falls back to None if faiss unavailable."""
    if not _FAISS_AVAILABLE:
        print("[search] faiss not available — will use numpy fallback")
        return None
    D = embeddings.shape[1]
    index = faiss.IndexFlatIP(D)
    if use_gpu and faiss.get_num_gpus() > 0:
        res = faiss.StandardGpuResources()
        index = faiss.index_cpu_to_gpu(res, 0, index)
        print("[FAISS] using GPU index")
    index.add(embeddings.astype(np.float32))
    return index


def search_topk(
    index,
    query_embeddings: np.ndarray,
    topk: int,
    batch_size: int = 512,
) -> np.ndarray:
    """
    Search for top-(k+1) neighbours (will exclude self later).
    Returns (N, topk+1) int64 index array.
    Uses FAISS if available, otherwise numpy.
    """
    if index is None:
        # numpy fallback
        return _numpy_search_topk(query_embeddings, topk, batch_size)

    N = query_embeddings.shape[0]
    k_search = topk + 1
    all_indices = np.empty((N, k_search), dtype=np.int64)

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        q = query_embeddings[start:end].astype(np.float32)
        _, I = index.search(q, k_search)
        all_indices[start:end] = I

    return all_indices


# ---------------------------------------------------------------------------
# Main embedding extraction loop
# ---------------------------------------------------------------------------

def extract_all_embeddings(
    backend,
    filepaths: List[str],
    data_dir: str,
    sample_rate: int = 16000,
    chunk_seconds: float = 4.0,
    stride_seconds: float = 2.0,
    multi_chunk: bool = True,
    batch_size: int = 64,
) -> np.ndarray:
    """
    Extract embeddings for all files.

    Multi-chunk mode:
        For each file, extract overlapping chunks → embed each → L2-norm → average.
        This gives more stable embeddings for variable-length recordings.

    Single-chunk mode:
        Pad/trim each file to exactly `chunk_seconds` and embed once.
    """
    chunk_samples = int(sample_rate * chunk_seconds)
    stride_samples = int(sample_rate * stride_seconds) if multi_chunk else chunk_samples

    all_embeddings = []

    # Process in batches of whole files
    for i in tqdm(range(0, len(filepaths), batch_size), desc="Extracting embeddings"):
        batch_files = filepaths[i: i + batch_size]
        batch_embs = []

        for fp in batch_files:
            full_path = os.path.join(data_dir, fp) if not os.path.isabs(fp) else fp
            try:
                wav = load_audio_full(full_path, sample_rate)
            except Exception as e:
                print(f"[WARN] Failed to load {full_path}: {e}")
                # Use zero embedding as fallback (will be replaced by L2-norm)
                batch_embs.append(None)
                continue

            if multi_chunk:
                chunks = extract_chunks(wav, chunk_samples, stride_samples)
                # Embed all chunks for this file at once
                chunk_embs = backend.encode_batch(chunks)  # (N_chunks, D)
                chunk_embs = l2_normalize(chunk_embs)
                file_emb = chunk_embs.mean(axis=0)        # average
            else:
                wav_chunk = pad_or_trim(wav, chunk_samples)
                file_emb = backend.encode_batch(
                    wav_chunk[np.newaxis, :]
                )[0]  # (D,)

            batch_embs.append(file_emb)

        # Handle failed files: replace None with zero vector of correct dim
        valid = [e for e in batch_embs if e is not None]
        if valid:
            D = valid[0].shape[0]
            for j, e in enumerate(batch_embs):
                if e is None:
                    batch_embs[j] = np.zeros(D, dtype=np.float32)
        else:
            # All files in batch failed — defer, will be filled after loop
            pass

        all_embeddings.extend(batch_embs)

    # Fill any remaining None entries (edge case: entire first batch failed)
    valid_embs = [e for e in all_embeddings if e is not None]
    if not valid_embs:
        raise RuntimeError("All audio files failed to load. Check data_dir and file paths.")
    D = valid_embs[0].shape[0]
    all_embeddings = [
        e if e is not None else np.zeros(D, dtype=np.float32)
        for e in all_embeddings
    ]

    embeddings = np.stack(all_embeddings, axis=0)
    print(f"[extract] shape={embeddings.shape} dtype={embeddings.dtype}")
    return embeddings


# ---------------------------------------------------------------------------
# Submission CSV writer
# ---------------------------------------------------------------------------

def write_submission(
    neighbour_indices: np.ndarray,
    filepaths: List[str],
    output_path: str,
    topk: int = 10,
) -> None:
    """Write submission.csv with proper format."""
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filepath", "neighbours"])
        for row_idx, (fp, row) in enumerate(zip(filepaths, neighbour_indices)):
            neighbours = [int(x) for x in row if x >= 0 and x != row_idx][:topk]
            if len(neighbours) < topk:
                # Fill missing slots with arbitrary valid indices (edge case)
                extra = [j for j in range(len(filepaths)) if j != row_idx and j not in neighbours]
                neighbours.extend(extra[: topk - len(neighbours)])
            w.writerow([fp, ",".join(str(x) for x in neighbours)])
    print(f"[submission] saved {len(filepaths)} rows → {output_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Speaker recognition inference → submission.csv"
    )
    # Model
    parser.add_argument("--model_type", required=True,
                        choices=["onnx", "pytorch", "speechbrain", "wespeaker"],
                        help="Which backend to use")
    parser.add_argument("--model_path", required=True,
                        help="Path/name of the model")
    parser.add_argument("--config", default=None,
                        help="JSON config (required for --model_type pytorch)")

    # Data
    parser.add_argument("--test_csv", required=True,
                        help="CSV with filepath column (e.g. test_public.csv)")
    parser.add_argument("--data_dir", required=True,
                        help="Base directory for resolving relative paths in CSV")
    parser.add_argument("--filepath_col", default="filepath")

    # Inference settings
    parser.add_argument("--sample_rate", type=int, default=16000)
    parser.add_argument("--chunk_seconds", type=float, default=4.0,
                        help="Chunk length in seconds for embedding extraction")
    parser.add_argument("--chunk_stride", type=float, default=2.0,
                        help="Stride between chunks (only used with --multi_chunk)")
    parser.add_argument("--multi_chunk", action="store_true",
                        help="Use multi-chunk averaging (recommended)")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--topk", type=int, default=10,
                        help="Number of neighbours to return")
    parser.add_argument("--device", default="auto",
                        choices=["auto", "cuda", "cpu"])

    # Post-processing
    parser.add_argument("--mean_sub", action="store_true",
                        help="Apply mean subtraction before cosine search")
    parser.add_argument("--as_norm", action="store_true",
                        help="Apply AS-Norm score normalisation")
    parser.add_argument("--as_norm_top_n", type=int, default=300,
                        help="Cohort size for AS-Norm")

    # Output
    parser.add_argument("--output", default="submission.csv")
    parser.add_argument("--save_embeddings", default=None,
                        help="Optional path to save embeddings (.npy)")

    return parser.parse_args()


def main():
    args = parse_args()
    t_start = time.perf_counter()

    # ---- Load test file list ----
    df = pd.read_csv(args.test_csv, engine="python")
    filepaths = df[args.filepath_col].tolist()
    print(f"[INFO] test files: {len(filepaths)}")

    # ---- Build backend ----
    if args.model_type == "onnx":
        backend = ONNXBackend(args.model_path, device=args.device)
    elif args.model_type == "pytorch":
        if not args.config:
            raise ValueError("--config is required for --model_type pytorch")
        backend = PyTorchBackend(args.model_path, args.config, device=args.device)
    elif args.model_type == "speechbrain":
        backend = SpeechBrainBackend(args.model_path, device=args.device)
    elif args.model_type == "wespeaker":
        backend = WeSpeakerBackend(args.model_path, device=args.device)
    elif args.model_type == "sb_finetune":
        if not args.config:
            raise ValueError("--config is required for --model_type sb_finetune")
        backend = FineTunedSBBackend(args.model_path, args.config, device=args.device)
    else:
        raise ValueError(f"Unknown model_type: {args.model_type}")

    # ---- Extract embeddings ----
    embeddings = extract_all_embeddings(
        backend=backend,
        filepaths=filepaths,
        data_dir=args.data_dir,
        sample_rate=args.sample_rate,
        chunk_seconds=args.chunk_seconds,
        stride_seconds=args.chunk_stride,
        multi_chunk=args.multi_chunk,
        batch_size=args.batch_size,
    )

    if args.save_embeddings:
        np.save(args.save_embeddings, embeddings)
        print(f"[INFO] Embeddings saved to {args.save_embeddings}")

    # ---- Post-processing ----
    # L2 normalise
    embeddings = l2_normalize(embeddings)

    # Optional mean subtraction
    if args.mean_sub:
        embeddings = mean_subtraction(embeddings)
        embeddings = l2_normalize(embeddings)
        print("[INFO] Mean subtraction applied")

    # ---- FAISS search ----
    use_gpu = (
        torch.cuda.is_available()
        and args.device != "cpu"
        and faiss.get_num_gpus() > 0
    )
    index = build_faiss_index(embeddings.astype(np.float32), use_gpu=use_gpu)

    if args.as_norm:
        print("[INFO] Running AS-Norm (this requires full score matrix — may be slow for large N) ...")
        k_search = min(args.as_norm_top_n + 1, len(filepaths))
        _, raw_I = index.search(embeddings.astype(np.float32), k_search)
        # Reconstruct approx score matrix for cohort stats
        # For large test sets, use approximate cohort from top-K scores
        _, cohort_I = index.search(embeddings.astype(np.float32), args.as_norm_top_n + 1)

        # Build score matrix subset (only over top cohort)
        neighbour_indices = search_topk(index, embeddings, args.topk)
        # AS-Norm applied via re-ranking on raw cosine scores
        raw_scores, raw_idx = index.search(embeddings.astype(np.float32), args.topk + 1)
        # Compute per-sample cohort stats
        cohort_scores, _ = index.search(embeddings.astype(np.float32), args.as_norm_top_n + 1)
        normed_scores = as_norm(raw_scores, cohort_scores, top_n=args.as_norm_top_n)
        # Re-rank using normed scores
        rerank_order = np.argsort(-normed_scores, axis=1)
        neighbour_indices = np.take_along_axis(raw_idx, rerank_order, axis=1)
        print("[INFO] AS-Norm complete")
    else:
        neighbour_indices = search_topk(index, embeddings, args.topk)

    # ---- Write submission ----
    write_submission(neighbour_indices, filepaths, args.output, topk=args.topk)

    t_end = time.perf_counter()
    print(f"[INFO] Total wall time: {t_end - t_start:.1f}s")
    print(json.dumps({
        "output": args.output,
        "n_files": len(filepaths),
        "embed_dim": int(embeddings.shape[1]),
        "multi_chunk": args.multi_chunk,
        "mean_sub": args.mean_sub,
        "as_norm": args.as_norm,
    }, indent=2))


if __name__ == "__main__":
    main()
