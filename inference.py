"""

  --model_type onnx        : baseline ONNX (нахуй)
  --model_type pytorch     : наш ECAPA-1024 .pt чекпоинт (нахуй)
  --model_type speechbrain : SpeechBrain pretrained ECAPA-TDNN 
  --model_type sb_finetune : fine-tuned SpeechBrain (наш)

    python inference.py --model_type onnx --model_path datasets/baseline.onnx \\
        --test_csv datasets/test_public.csv --data_dir datasets/ --output submission.csv

    python inference.py --model_type speechbrain \\
        --model_path speechbrain/spkrec-ecapa-voxceleb \\
        --test_csv datasets/test_public.csv --data_dir datasets/ \\
        --output submission.csv --multi_chunk --chunk_seconds 4.0 --chunk_stride 2.0

    python inference.py --model_type sb_finetune \\
        --model_path experiments/sb_finetune_windows/model_best.pt \\
        --config configs/train_sb_finetune_windows.json \\
        --test_csv datasets/test_public.csv --data_dir datasets/ \\
        --output submission_sb_ft.csv --multi_chunk --mean_sub
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from typing import List, Optional

# это себе для мака
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchaudio
from tqdm import tqdm

# faiss: сначала GPU-aware, потом CPU, потом numpy-fallback
# На macOS faiss+PyTorch дают segfault из-за OpenMP -> numpy
import platform as _platform
_FAISS_AVAILABLE = False
if _platform.system() != "Darwin":
    try:
        import faiss
        _FAISS_AVAILABLE = True
    except ImportError:
        pass
else:
    print("[search] macOS — numpy fallback (faiss будет на Linux-сервере конкурса)")



class ONNXBackend:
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
        print(f"[ONNXBackend] provider={self.session.get_providers()[0]}")

    def encode_batch(self, waveforms: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input_name: waveforms.astype(np.float32)})[0]


class PyTorchBackend:
    def __init__(self, ckpt_path: str, config_path: str, device: str = "auto"):
        from src.model import build_model

        with open(config_path) as f:
            cfg = json.load(f)

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        self.model = build_model(cfg, num_classes=None).to(device)
        state = torch.load(ckpt_path, map_location="cpu")
        state = {k.replace("module.", ""): v for k, v in state.items()}  # DDP prefix
        state = {k: v for k, v in state.items() if not k.startswith("classifier")}
        missing, _ = self.model.load_state_dict(state, strict=False)
        if missing:
            print(f"[PyTorchBackend] missing keys: {missing[:5]}...")
        self.model.eval()
        print(f"[PyTorchBackend] loaded from {ckpt_path} on {device}")

    @torch.no_grad()
    def encode_batch(self, waveforms: np.ndarray) -> np.ndarray:
        wav = torch.from_numpy(waveforms).to(self.device)
        return self.model.extract_embeddings(wav).cpu().numpy()


class SpeechBrainBackend:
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
        print("[SpeechBrainBackend] ready")

    def encode_batch(self, waveforms: np.ndarray) -> np.ndarray:
        wav = torch.from_numpy(waveforms).to(self.device)
        with torch.no_grad():
            emb = self.classifier.encode_batch(wav)  # (B, 1, D)
        return emb.squeeze(1).cpu().numpy()


class FineTunedSBBackend:
    def __init__(self, ckpt_path: str, config_path: str, device: str = "auto"):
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
        missing, _ = self.model.load_state_dict(state, strict=False)
        if missing:
            print(f"[FineTunedSBBackend] missing keys: {len(missing)}")
        self.model.eval()
        print(f"[FineTunedSBBackend] loaded {ckpt_path} on {device}")

    @torch.no_grad()
    def encode_batch(self, waveforms: np.ndarray) -> np.ndarray:
        wav = torch.from_numpy(waveforms).to(self.device)
        return self.model.extract_embeddings(wav).cpu().numpy()


class WeSpeakerBackend:
    # хотел тестить но забил )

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
        print("[WeSpeakerBackend] ready")

    def encode_batch(self, waveforms: np.ndarray) -> np.ndarray:
        results = []
        for wav in waveforms:
            emb = self.model.extract_embedding_wav(wav, sample_rate=16000)
            results.append(emb)
        return np.stack(results, axis=0)


def load_audio_full(filepath: str, sample_rate: int = 16000) -> np.ndarray:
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

    T = len(waveform)

    if T < chunk_samples:
        repeats = (chunk_samples // T) + 1
        padded = np.tile(waveform, repeats)[:chunk_samples]
        return padded[np.newaxis, :]

    starts = list(range(0, T - chunk_samples + 1, stride_samples))
    if not starts:
        starts = [0]

    return np.stack([waveform[s: s + chunk_samples] for s in starts], axis=0)


def pad_or_trim(waveform: np.ndarray, target_len: int) -> np.ndarray:
    T = len(waveform)
    if T >= target_len:
        return waveform[:target_len]
    return np.tile(waveform, (target_len // T) + 1)[:target_len]


def l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-12)
    return x / norms


def mean_subtraction(x: np.ndarray) -> np.ndarray:
    # помогает при общем акустическом канале
    return x - x.mean(axis=0, keepdims=True)


def as_norm(
        scores: np.ndarray,
        cohort_scores: np.ndarray,
        top_n: int = 300,
    ) -> np.ndarray:

    N = scores.shape[0]
    normed = np.empty_like(scores)

    for i in range(N):
        row = cohort_scores[i]
        cohort_row = np.concatenate([row[:i], row[i + 1:]])  # убираем self
        sorted_desc = np.sort(cohort_row)[::-1]
        top = sorted_desc[:top_n]
        mu, sigma = top.mean(), top.std() + 1e-9
        normed[i] = (scores[i] - mu) / sigma

    return normed

def _numpy_search_topk(
        embeddings: np.ndarray,
        topk: int,
        batch_size: int = 512,
    ) -> np.ndarray:

    N = embeddings.shape[0]
    k_search = topk + 1
    all_indices = np.empty((N, k_search), dtype=np.int64)

    for start in tqdm(range(0, N, batch_size), desc="Searching (numpy)", leave=False):
        end = min(start + batch_size, N)
        q = embeddings[start:end]
        scores = q @ embeddings.T
        all_indices[start:end] = np.argsort(-scores, axis=1)[:, :k_search]

    return all_indices


def build_faiss_index(embeddings: np.ndarray, use_gpu: bool = False):
    if not _FAISS_AVAILABLE:
        print("[search] faiss не доступен — используем numpy fallback")
        return None
    D = embeddings.shape[1]
    index = faiss.IndexFlatIP(D)
    if use_gpu and faiss.get_num_gpus() > 0:
        res = faiss.StandardGpuResources()
        index = faiss.index_cpu_to_gpu(res, 0, index)
        print("[FAISS] GPU index")
    index.add(embeddings.astype(np.float32))
    return index


def search_topk(
        index,
        query_embeddings: np.ndarray,
        topk: int,
        batch_size: int = 512,
    ) -> np.ndarray:

    if index is None:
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

    chunk_samples = int(sample_rate * chunk_seconds)
    stride_samples = int(sample_rate * stride_seconds) if multi_chunk else chunk_samples

    all_embeddings = []

    for i in tqdm(range(0, len(filepaths), batch_size), desc="Extracting embeddings"):
        batch_files = filepaths[i: i + batch_size]
        batch_embs = []

        for fp in batch_files:
            full_path = os.path.join(data_dir, fp) if not os.path.isabs(fp) else fp
            try:
                wav = load_audio_full(full_path, sample_rate)
            except Exception as e:
                print(f"[WARN] Failed to load {full_path}: {e}")
                batch_embs.append(None)
                continue

            if multi_chunk:
                chunks = extract_chunks(wav, chunk_samples, stride_samples)
                chunk_embs = l2_normalize(backend.encode_batch(chunks))
                file_emb = chunk_embs.mean(axis=0)
            else:
                wav_chunk = pad_or_trim(wav, chunk_samples)
                file_emb = backend.encode_batch(wav_chunk[np.newaxis, :])[0]

            batch_embs.append(file_emb)

        valid = [e for e in batch_embs if e is not None]
        if valid:
            D = valid[0].shape[0]
            batch_embs = [e if e is not None else np.zeros(D, dtype=np.float32)
                          for e in batch_embs]

        all_embeddings.extend(batch_embs)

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


def write_submission(
        neighbour_indices: np.ndarray,
        filepaths: List[str],
        output_path: str,
        topk: int = 10,
    ) -> None:

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filepath", "neighbours"])
        for row_idx, (fp, row) in enumerate(zip(filepaths, neighbour_indices)):
            neighbours = [int(x) for x in row if x >= 0 and x != row_idx][:topk]
            if len(neighbours) < topk:
                
                extra = [j for j in range(len(filepaths)) if j != row_idx and j not in neighbours]
                neighbours.extend(extra[: topk - len(neighbours)])
            w.writerow([fp, ",".join(str(x) for x in neighbours)])
    print(f"[submission] saved {len(filepaths)} rows → {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Speaker recognition inference → submission.csv")
    parser.add_argument("--model_type", required=True, choices=["onnx", "pytorch", "speechbrain", "wespeaker", "sb_finetune"])
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--config", default=None,help="JSON конфиг (нужен для pytorch и sb_finetune)")

    parser.add_argument("--test_csv", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--filepath_col", default="filepath")

    parser.add_argument("--sample_rate", type=int, default=16000)
    parser.add_argument("--chunk_seconds", type=float, default=4.0)
    parser.add_argument("--chunk_stride", type=float, default=2.0)
    parser.add_argument("--multi_chunk", action="store_true")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])

    parser.add_argument("--mean_sub", action="store_true")
    parser.add_argument("--as_norm", action="store_true")
    parser.add_argument("--as_norm_top_n", type=int, default=300)

    parser.add_argument("--output", default="submission.csv")
    parser.add_argument("--save_embeddings", default=None, help="Путь для сохранения эмбеддингов (.npy), опционально")

    return parser.parse_args()


def main():
    args = parse_args()
    t_start = time.perf_counter()

    df = pd.read_csv(args.test_csv, engine="python")
    filepaths = df[args.filepath_col].tolist()
    print(f"[INFO] test files: {len(filepaths)}")

    if args.model_type == "onnx":
        backend = ONNXBackend(args.model_path, device=args.device)
    elif args.model_type == "pytorch":
        if not args.config:
            raise ValueError("--config нужен для pytorch")
        backend = PyTorchBackend(args.model_path, args.config, device=args.device)
    elif args.model_type == "speechbrain":
        backend = SpeechBrainBackend(args.model_path, device=args.device)
    elif args.model_type == "wespeaker":
        backend = WeSpeakerBackend(args.model_path, device=args.device)
    elif args.model_type == "sb_finetune":
        if not args.config:
            raise ValueError("--config нужен для sb_finetune")
        backend = FineTunedSBBackend(args.model_path, args.config, device=args.device)
    else:
        raise ValueError(f"Unknown model_type: {args.model_type}")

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

    embeddings = l2_normalize(embeddings)

    if args.mean_sub:
        embeddings = l2_normalize(mean_subtraction(embeddings))
        print("[INFO] Mean subtraction applied")

    use_gpu = (
        torch.cuda.is_available()
        and args.device != "cpu"
        and _FAISS_AVAILABLE
        and faiss.get_num_gpus() > 0
    )
    index = build_faiss_index(embeddings.astype(np.float32), use_gpu=use_gpu)

    if args.as_norm:
        print("[INFO] AS-Norm ...")
        raw_scores, raw_idx = index.search(embeddings.astype(np.float32), args.topk + 1)
        cohort_scores, _ = index.search(embeddings.astype(np.float32), args.as_norm_top_n + 1)
        normed_scores = as_norm(raw_scores, cohort_scores, top_n=args.as_norm_top_n)
        rerank_order = np.argsort(-normed_scores, axis=1)
        neighbour_indices = np.take_along_axis(raw_idx, rerank_order, axis=1)
        print("[INFO] AS-Norm complete")
    else:
        neighbour_indices = search_topk(index, embeddings, args.topk)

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
