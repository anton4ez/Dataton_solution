from __future__ import annotations

import os
import random
import math
from typing import Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torchaudio
from torch.utils.data import Dataset

from .augmentations import AudioAugmentor


def load_audio(filepath: str, sample_rate: int) -> torch.Tensor:
    waveform, sr = torchaudio.load(filepath)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != sample_rate:
        waveform = torchaudio.functional.resample(waveform, sr, sample_rate)
    return waveform.squeeze(0)


def get_chunk(waveform: Union[torch.Tensor, np.ndarray], chunk_len: Union[int, Tuple[int, int]], random_chunk: bool = True,) -> torch.Tensor:
    arr = waveform.numpy() if isinstance(waveform, torch.Tensor) else np.asarray(waveform, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[0]

    if isinstance(chunk_len, tuple):
        chunk_len = int(np.random.uniform(*chunk_len))

    data_len = len(arr)
    if data_len >= chunk_len:
        start = random.randint(0, data_len - chunk_len) if random_chunk else 0
        arr = arr[start: start + chunk_len]
    elif data_len > 0:
        arr = np.tile(arr, math.ceil(chunk_len / data_len))[:chunk_len]
    else:
        arr = np.zeros(chunk_len, dtype=np.float32)

    return torch.tensor(arr, dtype=torch.float32)


class SpeakerDataset(Dataset):
    def __init__(
        self,
        csv_path: str,
        sample_rate: int,
        chunk_seconds: Union[float, Tuple[float, float]],
        is_train: bool,
        base_dir: Optional[str] = None,
        augmentor: Optional[AudioAugmentor] = None,
        filepath_col: str = "filepath",
        speaker_id_col: str = "speaker_id",
    ):
        self.df = pd.read_csv(csv_path)
        self.file_col = filepath_col
        self.spk_col = speaker_id_col
        self.sample_rate = sample_rate
        self.is_train = is_train
        self.base_dir = base_dir
        self.augmentor = augmentor if is_train else None

        assert self.file_col in self.df.columns, f"Колонка '{self.file_col}' не найдена в {csv_path}"

        if isinstance(chunk_seconds, (list, tuple)):
            self.chunk_samples: Union[int, Tuple[int, int]] = (
                int(sample_rate * chunk_seconds[0]),
                int(sample_rate * chunk_seconds[1]),
            )
        else:
            self.chunk_samples = int(sample_rate * float(chunk_seconds))

        self.has_sid = self.spk_col in self.df.columns
        if self.has_sid:
            speakers = sorted(self.df[self.spk_col].unique())
            self.speaker_to_label = {s: i for i, s in enumerate(speakers)}
        else:
            self.speaker_to_label = {}
        self.num_speakers = len(self.speaker_to_label)

    def _resolve_path(self, rel_path: str) -> str:
        if not os.path.isabs(rel_path) and self.base_dir:
            return os.path.normpath(os.path.join(self.base_dir, rel_path))
        return rel_path

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        for _ in range(10):
            try:
                row = self.df.iloc[idx]
                waveform = load_audio(self._resolve_path(str(row[self.file_col])), self.sample_rate)
                if self.augmentor is not None:
                    waveform = self.augmentor(waveform)
                waveform = get_chunk(waveform, self.chunk_samples, random_chunk=self.is_train)
                label = self.speaker_to_label[row[self.spk_col]] if self.has_sid else -1
                return waveform, label
            except Exception:
                idx = random.randint(0, len(self.df) - 1)

        chunk_len = self.chunk_samples if isinstance(self.chunk_samples, int) else self.chunk_samples[1]
        return torch.zeros(chunk_len), 0


class BalancedSpeakerSampler(torch.utils.data.Sampler):
    def __init__(self, dataset: SpeakerDataset, n_classes_per_batch: int,
                 n_per_class: int, n_batches: int):
        super().__init__(dataset)
        assert dataset.has_sid, "BalancedSpeakerSampler требует speaker_id"
        self.n_classes = n_classes_per_batch
        self.n_per = n_per_class
        self.n_batches = n_batches

        self.class_to_indices: dict = {}
        for i, row in dataset.df.iterrows():
            label = dataset.speaker_to_label[row[dataset.spk_col]]
            self.class_to_indices.setdefault(label, []).append(dataset.df.index.get_loc(i))
        self.classes = list(self.class_to_indices.keys())

    def __iter__(self):
        for _ in range(self.n_batches):
            batch = []
            for cls in random.sample(self.classes, self.n_classes):
                idxs = self.class_to_indices[cls]
                chosen = (
                    random.choices(idxs, k=self.n_per)
                    if len(idxs) < self.n_per
                    else random.sample(idxs, self.n_per)
                )
                batch.extend(chosen)
            yield from batch

    def __len__(self) -> int:
        return self.n_batches * self.n_classes * self.n_per
