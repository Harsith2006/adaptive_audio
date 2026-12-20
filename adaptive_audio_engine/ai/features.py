"""
Real-time spectral feature extractor running on a sliding 1.5-second window.

Computes:
  - RMS energy (dBFS)
  - Crest Factor (dB)
  - Spectral Centroid (Hz)
  - Spectral Rolloff (85%, Hz)
  - Spectral Flux (frame-to-frame onset energy change)
  - 20 MFCCs (via librosa when available, or deterministic DCT filterbank fallback)
  - Band energy ratios (sub/bass/low-mid/mid/high-mid/air)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np

from config import SAMPLE_RATE

try:
    import librosa  # type: ignore

    _HAS_LIBROSA = True
except ImportError:
    _HAS_LIBROSA = False


@dataclass
class SpectralFeatures:
    rms_db: float
    crest_db: float
    centroid_hz: float
    rolloff_hz: float
    flux: float
    mfccs: np.ndarray            # shape (20,)
    band_ratios: np.ndarray      # shape (6,): sub, bass, lowmid, mid, presence, air
    stereo_width_ratio: float    # Side / (Mid + Side) energy ratio


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


class FeatureExtractor:
    """Computes acoustic descriptors from a sliding mono + stereo window."""

    def __init__(self, sample_rate: int = SAMPLE_RATE, n_fft: int = 2048, n_mfcc: int = 20) -> None:
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = 512
        self.n_mfcc = n_mfcc
        self._window = np.hanning(n_fft).astype(np.float32)
        self._freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate).astype(np.float32)
        self._prev_mag: Optional[np.ndarray] = None

        # Precompute 32-filter Mel bank & DCT-II matrix for offline fallback MFCCs
        n_mels = 32
        mel_pts = np.linspace(_hz_to_mel(30.0), _hz_to_mel(min(18_000.0, sample_rate * 0.5)), n_mels + 2)
        hz_pts = _mel_to_hz(mel_pts)
        bins = np.floor((n_fft + 1) * hz_pts / sample_rate).astype(int)
        fb = np.zeros((n_mels, len(self._freqs)), dtype=np.float32)
        for m in range(1, n_mels + 1):
            f_left, f_center, f_right = bins[m - 1], bins[m], bins[m + 1]
            if f_center > f_left:
                fb[m - 1, f_left:f_center] = (np.arange(f_left, f_center) - f_left) / (f_center - f_left)
            if f_right > f_center:
                fb[m - 1, f_center:f_right] = (f_right - np.arange(f_center, f_right)) / (f_right - f_center)
        self._mel_fb = fb

        n = np.arange(n_mels, dtype=np.float32)
        k = np.arange(n_mfcc, dtype=np.float32)[:, None]
        self._dct_matrix = np.cos(np.pi * k * (n + 0.5) / n_mels).astype(np.float32)

    def _compute_mfccs_fallback(self, mag: np.ndarray) -> np.ndarray:
        mel_energy = np.maximum(self._mel_fb @ (mag * mag), 1e-10)
        log_mel = np.log(mel_energy)
        return (self._dct_matrix @ log_mel).astype(np.float32)

    def extract(self, stereo_window: np.ndarray) -> SpectralFeatures:
        """Analyze stereo window of shape (N, 2) covering ~1.5 s of audio."""
        left = stereo_window[:, 0]
        right = stereo_window[:, 1]
        mono = 0.5 * (left + right)
        side = 0.5 * (left - right)

        rms = float(np.sqrt(np.mean(mono * mono) + 1e-12))
        peak = float(np.max(np.abs(mono)) + 1e-12)
        rms_db = 20.0 * np.log10(max(rms, 1e-6))
        crest_db = 20.0 * np.log10(max(peak / rms, 1.0))

        mid_e = float(np.mean(mono * mono))
        side_e = float(np.mean(side * side))
        stereo_width_ratio = side_e / (mid_e + side_e + 1e-12)

        # STFT magnitude averaged over recent frames (fast & robust)
        n_frames = max(1, (len(mono) - self.n_fft) // self.hop_length + 1)
        # Subsample up to 16 evenly spaced frames for low CPU overhead
        step = max(1, n_frames // 16)
        mags = []
        flux_vals = []
        prev = self._prev_mag

        for start in range(0, len(mono) - self.n_fft + 1, self.hop_length * step):
            frame = mono[start : start + self.n_fft] * self._window
            mag = np.abs(np.fft.rfft(frame)).astype(np.float32)
            mags.append(mag)
            if prev is not None:
                diff = mag - prev
                flux_vals.append(float(np.mean(np.maximum(diff, 0.0))))
            prev = mag

        if not mags:
            mag_avg = np.abs(np.fft.rfft(np.pad(mono, (0, max(0, self.n_fft - len(mono))))[: self.n_fft] * self._window))
        else:
            mag_avg = np.mean(mags, axis=0)

        self._prev_mag = prev
        flux = float(np.mean(flux_vals)) if flux_vals else 0.0

        # Spectral Centroid & 85% Rolloff
        mag_sum = float(np.sum(mag_avg) + 1e-12)
        centroid_hz = float(np.sum(self._freqs * mag_avg) / mag_sum)
        cumsum = np.cumsum(mag_avg)
        roll_idx = int(np.searchsorted(cumsum, 0.85 * cumsum[-1]))
        rolloff_hz = float(self._freqs[min(roll_idx, len(self._freqs) - 1)])

        # 6-band normalized energy distribution
        power = mag_avg * mag_avg
        total_p = float(np.sum(power) + 1e-12)
        edges = (20.0, 80.0, 220.0, 600.0, 2200.0, 6500.0, 20000.0)
        ratios = np.zeros(6, dtype=np.float32)
        for i in range(6):
            mask = (self._freqs >= edges[i]) & (self._freqs < edges[i + 1])
            ratios[i] = float(np.sum(power[mask])) / total_p

        # 20 MFCCs (prefer librosa if available, else fast DCT fallback)
        if _HAS_LIBROSA and len(mono) >= self.n_fft:
            try:
                mfcc_mat = librosa.feature.mfcc(
                    y=mono.astype(np.float32),
                    sr=self.sample_rate,
                    n_mfcc=self.n_mfcc,
                    n_fft=self.n_fft,
                    hop_length=self.hop_length * 2,
                )
                mfccs = np.mean(mfcc_mat, axis=1).astype(np.float32)
            except Exception:
                mfccs = self._compute_mfccs_fallback(mag_avg)
        else:
            mfccs = self._compute_mfccs_fallback(mag_avg)

        return SpectralFeatures(
            rms_db=rms_db,
            crest_db=crest_db,
            centroid_hz=centroid_hz,
            rolloff_hz=rolloff_hz,
            flux=flux,
            mfccs=mfccs,
            band_ratios=ratios,
            stereo_width_ratio=stereo_width_ratio,
        )
