import faiss
import numpy as np

from typing import Dict, Sequence, Union


def _l2_normalize_rows(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True) + eps
    return x / norms


def precision_at_k_from_indices(
        indices: np.ndarray, labels: np.ndarray, ks: Union[int, Sequence[int]] = (1, 10, 50)
    ) -> Dict[str, float]:
    # precison@K по готовым индексам соседей

    I = np.asarray(indices, dtype=np.int64)
    y = np.asarray(labels)

    if I.ndim != 2:
        raise ValueError("indices must be a 2D array of shape (N, K+1)")
    n = int(I.shape[0])
    if y.shape[0] != n:
        raise ValueError(f"labels length {y.shape[0]} != indices rows {n}")

    if isinstance(ks, int):
        ks = (int(ks),)
    else:
        ks = tuple(int(k) for k in ks)

    if len(ks) == 0:
        raise ValueError("ks must contain at least one value")

    k_max = max(ks)
    row_ids = np.arange(n, dtype=I.dtype)[:, None]
    order = np.argsort(I == row_ids, axis=1, kind="stable")

    I = np.take_along_axis(I, order, axis=1)[:, :k_max]
    matches = y[I] == y[:, None]
    pref = np.cumsum(matches, axis=1, dtype=np.int32)

    return {f"precision@{k}": float((pref[:, k - 1] / k).mean()) for k in ks}


def precision_at_k(
        embeddings: np.ndarray, labels: np.ndarray, ks: Sequence[int] = (1, 10, 50)
    ) -> Dict[str, float]:

    emb_np = np.asarray(embeddings, dtype=np.float32)
    labels_np = np.asarray(labels)

    n = int(emb_np.shape[0])
    if n <= 1:
        return {f"precision@{k}": 0.0 for k in ks}

    emb_norm = _l2_normalize_rows(emb_np).astype(np.float32, copy=False)

    index = faiss.IndexFlatIP(int(emb_norm.shape[1]))
    index.add(emb_norm)

    _, I = index.search(emb_norm, max(ks) + 1)
    return precision_at_k_from_indices(np.asarray(I, dtype=np.int64), labels_np, ks=ks)
