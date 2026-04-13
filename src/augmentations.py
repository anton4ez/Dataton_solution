import os
import glob
import random
import math
from typing import Optional, List

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio


def _load_random_file(paths: List[str], sample_rate: int) -> Optional[torch.Tensor]:
    if not paths:
        return None
    path = random.choice(paths)
    try:
        wav, sr = torchaudio.load(path)
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if sr != sample_rate:
            wav = torchaudio.functional.resample(wav, sr, sample_rate)
        return wav.squeeze(0)
    except Exception:
        return None


def _match_length(noise: torch.Tensor, target_len: int) -> torch.Tensor:
    if len(noise) >= target_len:
        start = random.randint(0, len(noise) - target_len)
        return noise[start: start + target_len]
    repeats = math.ceil(target_len / len(noise))
    return noise.repeat(repeats)[:target_len]


def _rms(x: torch.Tensor) -> float:
    return float(x.pow(2).mean().sqrt().clamp(min=1e-9))


class AddNoise:
    #Шум из MUSAN /w random SNR 

    def __init__(
            self,
            musan_dir: str,
            noise_type: str = "all",  # 'noise' | 'music' | 'speech' | 'all'
            snr_min: float = 5.0,
            snr_max: float = 20.0,
            sample_rate: int = 16000,
        ):
        
        self.sample_rate = sample_rate
        self.snr_min = snr_min
        self.snr_max = snr_max

        subdirs = ["noise", "music", "speech"] if noise_type == "all" else [noise_type]
        self.files: List[str] = []
        for sub in subdirs:
            self.files.extend(glob.glob(os.path.join(musan_dir, sub, "**", "*.wav"), recursive=True))

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        if not self.files:
            return waveform
        noise = _load_random_file(self.files, self.sample_rate)
        if noise is None:
            return waveform
        noise = _match_length(noise, len(waveform))
        snr_db = random.uniform(self.snr_min, self.snr_max)
        scale = _rms(waveform) / (_rms(noise) * (10 ** (snr_db / 20.0)))
        return waveform + scale * noise


class AddReverb:
    def __init__(self, rir_dir: str, sample_rate: int = 16000):
        self.sample_rate = sample_rate
        self.files: List[str] = []
        for ext in ("*.wav", "*.flac"):
            self.files.extend(glob.glob(os.path.join(rir_dir, "**", ext), recursive=True))

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        if not self.files:
            return waveform
        rir = _load_random_file(self.files, self.sample_rate)
        if rir is None or len(rir) == 0:
            return waveform
        rir = rir / (rir.abs().max().clamp(min=1e-9))
        wav_2d = waveform.unsqueeze(0).unsqueeze(0)      # (1,1,T)
        rir_2d = rir.flip(0).unsqueeze(0).unsqueeze(0)   # (1,1,L)
        convolved = F.conv1d(wav_2d, rir_2d, padding=len(rir) - 1)
        
        return convolved.squeeze(0).squeeze(0)[: len(waveform)]


class SimulateCodec:
    # g711, g726, gsm, mp3

    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate
        try:
            torchaudio.functional.mu_law_encoding(torch.zeros(1), 256)
            self._available = True
        except Exception:
            self._available = False

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        if not self._available:
            return self._fallback_codec(waveform)
        try:
            return self._apply_sox_codec(waveform)
        except Exception:
            return self._fallback_codec(waveform)

    def _apply_sox_codec(self, waveform: torch.Tensor) -> torch.Tensor:
        codec = random.choice(["g711", "g726", "gsm", "mp3"])
        wav_2d = waveform.unsqueeze(0)

        if codec == "g711":
            # 8кГц -> encode -> decode -> обратно
            wav_8k = torchaudio.functional.resample(wav_2d, self.sample_rate, 8000)
            wav_out = torchaudio.functional.resample(
                torchaudio.functional.mu_law_decoding(
                    torchaudio.functional.mu_law_encoding(wav_8k, 256), 256
                ), 8000, self.sample_rate
            )
        elif codec == "g726":
            wav_out = torchaudio.functional.lowpass_biquad(wav_2d, self.sample_rate, 3400.0)
        elif codec == "gsm":
            wav_8k = torchaudio.functional.resample(wav_2d, self.sample_rate, 8000)
            wav_out = torchaudio.functional.resample(wav_8k, 8000, self.sample_rate)
        else:
            wav_out = torchaudio.functional.apply_codec(wav_2d, self.sample_rate, format="mp3", compression=-9)
            if wav_out.shape[-1] != waveform.shape[-1]:
                wav_out = F.interpolate(
                    wav_out.unsqueeze(0), size=waveform.shape[-1], mode="linear", align_corners=False
                ).squeeze(0)

        return wav_out.squeeze(0)

    def _fallback_codec(self, waveform: torch.Tensor) -> torch.Tensor:
        wav_2d = waveform.unsqueeze(0)
        wav_8k = torchaudio.functional.resample(wav_2d, self.sample_rate, 8000)
        wav_out = torchaudio.functional.resample(
            torchaudio.functional.mu_law_decoding(
                torchaudio.functional.mu_law_encoding(wav_8k, 256), 256
            ), 8000, self.sample_rate
        )
        return wav_out.squeeze(0)


class BandpassFilter:
    def __init__(self, sample_rate: int = 16000, low_cutoff: float = 300.0, high_cutoff: float = 3400.0):
        self.sample_rate = sample_rate
        self.low_cutoff = low_cutoff
        self.high_cutoff = high_cutoff

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        wav = waveform.unsqueeze(0)
        wav = torchaudio.functional.lowpass_biquad(wav, self.sample_rate, self.high_cutoff)
        wav = torchaudio.functional.highpass_biquad(wav, self.sample_rate, self.low_cutoff)
        return wav.squeeze(0)


class SpeedPerturb:
    def __init__(self, sample_rate: int = 16000, factors=(0.9, 1.0, 1.1)):
        self.sample_rate = sample_rate
        self.factors = list(factors)

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        factor = random.choice(self.factors)
        if factor == 1.0:
            return waveform
        wav = torchaudio.functional.resample(
            waveform.unsqueeze(0), int(self.sample_rate * factor), self.sample_rate
        )
        return wav.squeeze(0)


class SpecAugment:
    def __init__(self, freq_mask_param: int = 15, time_mask_param: int = 30,
                 n_freq_masks: int = 2, n_time_masks: int = 2):
        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param
        self.n_freq_masks = n_freq_masks
        self.n_time_masks = n_time_masks

    def __call__(self, features: torch.Tensor) -> torch.Tensor:
        feat = features.clone()
        if feat.dim() == 3:
            for i in range(feat.shape[0]):
                feat[i] = self._apply_single(feat[i])
            return feat
        return self._apply_single(feat)

    def _apply_single(self, feat: torch.Tensor) -> torch.Tensor:
        T, n_mels = feat.shape
        for _ in range(self.n_freq_masks):
            f = random.randint(0, self.freq_mask_param)
            f0 = random.randint(0, max(0, n_mels - f))
            feat[:, f0: f0 + f] = 0.0
        for _ in range(self.n_time_masks):
            t = random.randint(0, min(self.time_mask_param, T))
            t0 = random.randint(0, max(0, T - t))
            feat[t0: t0 + t, :] = 0.0
        return feat


class AudioAugmentor:
    # пайплайн speed -> reverb -0> noise -> codec/bandpass

    def __init__(
            self,
            musan_dir: Optional[str] = None,
            rir_dir: Optional[str] = None,
            sample_rate: int = 16000,
            p_noise: float = 0.6,
            p_reverb: float = 0.5,
            p_codec: float = 0.3,
            p_bandpass: float = 0.2,
            p_speed: float = 0.3,
        ):
        
        self.sample_rate = sample_rate
        self.p_noise = p_noise
        self.p_reverb = p_reverb
        self.p_codec = p_codec
        self.p_bandpass = p_bandpass
        self.p_speed = p_speed

        self.add_noise = (
            AddNoise(musan_dir, noise_type="all", sample_rate=sample_rate)
            if musan_dir and os.path.isdir(musan_dir) else None
        )
        
        self.add_reverb = (
            AddReverb(rir_dir, sample_rate=sample_rate)
            if rir_dir and os.path.isdir(rir_dir) else None
        )
        
        self.codec = SimulateCodec(sample_rate=sample_rate)
        self.bandpass = BandpassFilter(sample_rate=sample_rate)
        self.speed = SpeedPerturb(sample_rate=sample_rate)
        self._report_init()

    def _report_init(self):
        noise_files = len(self.add_noise.files) if self.add_noise else 0
        rir_files = len(self.add_reverb.files) if self.add_reverb else 0
        print(f"[AudioAugmentor] noise_files={noise_files} rir_files={rir_files} "
              f"p_noise={self.p_noise} p_reverb={self.p_reverb} "
              f"p_codec={self.p_codec} p_bandpass={self.p_bandpass} p_speed={self.p_speed}")

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        if random.random() < self.p_speed:
            waveform = self.speed(waveform)
        if self.add_reverb and random.random() < self.p_reverb:
            waveform = self.add_reverb(waveform)
        if self.add_noise and random.random() < self.p_noise:
            waveform = self.add_noise(waveform)
        # codec и bandpass взаимоисключающие
        if random.random() < self.p_codec:
            waveform = self.codec(waveform)
        elif random.random() < self.p_bandpass:
            waveform = self.bandpass(waveform)
        return waveform
