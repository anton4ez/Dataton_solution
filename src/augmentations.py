"""
Audio augmentation pipeline for robust speaker recognition.

Supported augmentations:
  - AddNoise       : additive noise from MUSAN (noise/music/speech)
  - AddReverb      : convolution with Room Impulse Responses (RIRS_NOISES)
  - SimulateCodec  : telephone codec artefacts via torchaudio sox backend
  - BandpassFilter : band-limited recording (far-field / telephone)
  - SpeedPerturb   : speed perturbation ×0.9 / ×1.0 / ×1.1
  - SpecAugment    : frequency + time masking on log-mel features

Usage
-----
from src.augmentations import AudioAugmentor

aug = AudioAugmentor(
    musan_dir="/data/musan",
    rir_dir="/data/RIRS_NOISES",
    sample_rate=16000,
)
augmented_waveform = aug(waveform)        # torch.Tensor (T,)
"""

import os
import glob
import random
import math
from typing import Optional, List

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_random_file(paths: List[str], sample_rate: int) -> Optional[torch.Tensor]:
    """Load a random audio file and resample if necessary."""
    if not paths:
        return None
    path = random.choice(paths)
    try:
        wav, sr = torchaudio.load(path)
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if sr != sample_rate:
            wav = torchaudio.functional.resample(wav, sr, sample_rate)
        return wav.squeeze(0)  # (T,)
    except Exception:
        return None


def _match_length(noise: torch.Tensor, target_len: int) -> torch.Tensor:
    """Tile or trim noise to target_len samples."""
    if len(noise) >= target_len:
        start = random.randint(0, len(noise) - target_len)
        return noise[start: start + target_len]
    repeats = math.ceil(target_len / len(noise))
    return noise.repeat(repeats)[:target_len]


def _rms(x: torch.Tensor) -> float:
    return float(x.pow(2).mean().sqrt().clamp(min=1e-9))


# ---------------------------------------------------------------------------
# Individual augmentations
# ---------------------------------------------------------------------------

class AddNoise:
    """
    Add noise from MUSAN dataset at a random SNR in [snr_min, snr_max] dB.
    noise_type: 'noise' | 'music' | 'speech' | 'all'
    """

    def __init__(
        self,
        musan_dir: str,
        noise_type: str = "all",
        snr_min: float = 5.0,
        snr_max: float = 20.0,
        sample_rate: int = 16000,
    ):
        self.sample_rate = sample_rate
        self.snr_min = snr_min
        self.snr_max = snr_max

        subdirs = (
            ["noise", "music", "speech"] if noise_type == "all"
            else [noise_type]
        )
        self.files: List[str] = []
        for sub in subdirs:
            pattern = os.path.join(musan_dir, sub, "**", "*.wav")
            self.files.extend(glob.glob(pattern, recursive=True))

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        if not self.files:
            return waveform
        noise = _load_random_file(self.files, self.sample_rate)
        if noise is None:
            return waveform
        noise = _match_length(noise, len(waveform))
        snr_db = random.uniform(self.snr_min, self.snr_max)
        signal_rms = _rms(waveform)
        noise_rms = _rms(noise)
        scale = signal_rms / (noise_rms * (10 ** (snr_db / 20.0)))
        return waveform + scale * noise


class AddReverb:
    """
    Convolve waveform with a random Room Impulse Response from RIRS_NOISES.
    """

    def __init__(self, rir_dir: str, sample_rate: int = 16000):
        self.sample_rate = sample_rate
        self.files: List[str] = []
        for ext in ("*.wav", "*.flac"):
            self.files.extend(
                glob.glob(os.path.join(rir_dir, "**", ext), recursive=True)
            )

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        if not self.files:
            return waveform
        rir = _load_random_file(self.files, self.sample_rate)
        if rir is None or len(rir) == 0:
            return waveform
        # Normalise RIR so peak = 1
        rir = rir / (rir.abs().max().clamp(min=1e-9))
        # Full convolution, then trim to original length
        wav_2d = waveform.unsqueeze(0).unsqueeze(0)   # (1, 1, T)
        rir_2d = rir.flip(0).unsqueeze(0).unsqueeze(0)  # (1, 1, L)
        pad = len(rir) - 1
        convolved = F.conv1d(wav_2d, rir_2d, padding=pad)
        convolved = convolved.squeeze(0).squeeze(0)[: len(waveform)]
        return convolved


class SimulateCodec:
    """
    Simulate telephone codec artefacts using torchaudio effects.
    Applies one of: g711 (µ-law 8kHz), g726, gsm, mp3 compression.
    Falls back gracefully if sox backend is unavailable.
    """

    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate
        # Check if sox backend is available
        try:
            # torchaudio 2.x: list_audio_backends deprecated; sox support
            # detected by attempting a known no-op encode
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
        wav_2d = waveform.unsqueeze(0)  # (1, T)

        if codec == "g711":
            # µ-law encoding: downsample to 8kHz, encode, decode, upsample
            wav_8k = torchaudio.functional.resample(wav_2d, self.sample_rate, 8000)
            wav_enc = torchaudio.functional.mu_law_encoding(wav_8k, 256)
            wav_dec = torchaudio.functional.mu_law_decoding(wav_enc, 256)
            wav_out = torchaudio.functional.resample(wav_dec, 8000, self.sample_rate)
        elif codec == "g726":
            # Simulate narrow-band telephone: lowpass at 3.4 kHz
            wav_out = torchaudio.functional.lowpass_biquad(
                wav_2d, self.sample_rate, cutoff_freq=3400.0
            )
        elif codec == "gsm":
            # GSM-like: lowpass + resample to 8kHz and back
            wav_8k = torchaudio.functional.resample(wav_2d, self.sample_rate, 8000)
            wav_out = torchaudio.functional.resample(wav_8k, 8000, self.sample_rate)
        else:  # mp3
            wav_out = torchaudio.functional.apply_codec(
                wav_2d, self.sample_rate, format="mp3", compression=-9
            )
            if wav_out.shape[-1] != waveform.shape[-1]:
                wav_out = F.interpolate(
                    wav_out.unsqueeze(0), size=waveform.shape[-1], mode="linear",
                    align_corners=False
                ).squeeze(0)

        return wav_out.squeeze(0)

    def _fallback_codec(self, waveform: torch.Tensor) -> torch.Tensor:
        """Fallback: µ-law encode/decode at 8kHz (no sox needed)."""
        wav_2d = waveform.unsqueeze(0)
        wav_8k = torchaudio.functional.resample(wav_2d, self.sample_rate, 8000)
        encoded = torchaudio.functional.mu_law_encoding(wav_8k, 256)
        decoded = torchaudio.functional.mu_law_decoding(encoded, 256)
        wav_out = torchaudio.functional.resample(decoded, 8000, self.sample_rate)
        return wav_out.squeeze(0)


class BandpassFilter:
    """
    Far-field / telephone frequency band simulation.
    Applies lowpass (cutoff ~ 3400 Hz) + optional highpass (cutoff ~ 300 Hz).
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        low_cutoff: float = 300.0,
        high_cutoff: float = 3400.0,
    ):
        self.sample_rate = sample_rate
        self.low_cutoff = low_cutoff
        self.high_cutoff = high_cutoff

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        wav = waveform.unsqueeze(0)
        wav = torchaudio.functional.lowpass_biquad(
            wav, self.sample_rate, self.high_cutoff
        )
        wav = torchaudio.functional.highpass_biquad(
            wav, self.sample_rate, self.low_cutoff
        )
        return wav.squeeze(0)


class SpeedPerturb:
    """
    Speed perturbation: randomly select from factors [0.9, 1.0, 1.1].
    Resamples to maintain original sample rate.
    """

    def __init__(self, sample_rate: int = 16000, factors=(0.9, 1.0, 1.1)):
        self.sample_rate = sample_rate
        self.factors = list(factors)

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        factor = random.choice(self.factors)
        if factor == 1.0:
            return waveform
        orig_freq = int(self.sample_rate * factor)
        wav = torchaudio.functional.resample(
            waveform.unsqueeze(0), orig_freq, self.sample_rate
        )
        return wav.squeeze(0)


# ---------------------------------------------------------------------------
# SpecAugment (applied on log-mel features, not waveform)
# ---------------------------------------------------------------------------

class SpecAugment:
    """
    SpecAugment: frequency masking + time masking.
    Applied to log-mel features of shape (T, n_mels).
    """

    def __init__(
        self,
        freq_mask_param: int = 15,
        time_mask_param: int = 30,
        n_freq_masks: int = 2,
        n_time_masks: int = 2,
    ):
        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param
        self.n_freq_masks = n_freq_masks
        self.n_time_masks = n_time_masks

    def __call__(self, features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: (T, n_mels) or (B, T, n_mels)
        Returns:
            features with masks applied
        """
        feat = features.clone()
        is_batched = feat.dim() == 3

        if is_batched:
            # Apply per sample in batch
            for i in range(feat.shape[0]):
                feat[i] = self._apply_single(feat[i])
            return feat
        return self._apply_single(feat)

    def _apply_single(self, feat: torch.Tensor) -> torch.Tensor:
        """feat: (T, n_mels)"""
        T, n_mels = feat.shape

        # Frequency masking
        for _ in range(self.n_freq_masks):
            f = random.randint(0, self.freq_mask_param)
            f0 = random.randint(0, max(0, n_mels - f))
            feat[:, f0: f0 + f] = 0.0

        # Time masking
        for _ in range(self.n_time_masks):
            t = random.randint(0, min(self.time_mask_param, T))
            t0 = random.randint(0, max(0, T - t))
            feat[t0: t0 + t, :] = 0.0

        return feat


# ---------------------------------------------------------------------------
# Main AudioAugmentor
# ---------------------------------------------------------------------------

class AudioAugmentor:
    """
    Composable waveform augmentor.

    Parameters
    ----------
    musan_dir : str or None
        Path to MUSAN dataset root (contains noise/, music/, speech/)
    rir_dir : str or None
        Path to RIRS_NOISES dataset root
    sample_rate : int
        Target sample rate (default 16000)
    p_noise : float
        Probability of adding noise augmentation
    p_reverb : float
        Probability of adding reverb
    p_codec : float
        Probability of applying codec simulation
    p_bandpass : float
        Probability of applying bandpass filter
    p_speed : float
        Probability of speed perturbation
    """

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
            if musan_dir and os.path.isdir(musan_dir)
            else None
        )
        self.add_reverb = (
            AddReverb(rir_dir, sample_rate=sample_rate)
            if rir_dir and os.path.isdir(rir_dir)
            else None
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
              f"p_codec={self.p_codec} p_bandpass={self.p_bandpass} "
              f"p_speed={self.p_speed}")

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Apply random subset of augmentations to waveform.

        Args:
            waveform: (T,) float32 tensor
        Returns:
            augmented waveform: (T,) float32 tensor
        """
        # Speed perturbation (changes length, apply first)
        if random.random() < self.p_speed:
            waveform = self.speed(waveform)

        # Reverb (before adding noise for realism)
        if self.add_reverb and random.random() < self.p_reverb:
            waveform = self.add_reverb(waveform)

        # Noise
        if self.add_noise and random.random() < self.p_noise:
            waveform = self.add_noise(waveform)

        # Codec / channel distortion
        if random.random() < self.p_codec:
            waveform = self.codec(waveform)
        elif random.random() < self.p_bandpass:
            waveform = self.bandpass(waveform)

        return waveform
