"""
Psychoacoustic Harmonic Bass Synthesizer (MaxxBass-style).

Signal Flow (fixed-point friendly, zero-allocation):
  1. Sum L/R to mono bass detection path: m = 0.5 * (L + R).
  2. Linkwitz-Riley 4th-order low-pass @ 110 Hz (two cascaded 2nd-order Butterworth LPFs)
     to isolate sub-bass fundamentals.
  3. Asymmetric harmonic saturation (tanh + 2nd/3rd order polynomial harmonics)
     to synthesize audible upper-bass overtones that small laptop drivers reproduce.
  4. Bandpass-filter the harmonics between 100 Hz and 220 Hz.
  5. Blend cleanly back into L and R channels with gain compensation.
"""

from __future__ import annotations

import math
import numpy as np

from config import (
    BASS_HARMONIC_HIGH_HZ,
    BASS_HARMONIC_LOW_HZ,
    BASS_LPF_HZ,
    BLOCK_SIZE,
    SAMPLE_RATE,
)
from dsp.biquad import compute_highpass_coeffs, compute_lowpass_coeffs


class _MonoBiquad:
    """Zero-allocation mono DF2T biquad stage for internal bass paths."""

    def __init__(self, coeffs: tuple[float, float, float, float, float]) -> None:
        self.b0, self.b1, self.b2, self.a1, self.a2 = coeffs
        self.z1 = 0.0
        self.z2 = 0.0

    def process_sample(self, x: float) -> float:
        y = self.b0 * x + self.z1
        self.z1 = self.b1 * x - self.a1 * y + self.z2
        self.z2 = self.b2 * x - self.a2 * y
        return y


class HarmonicBassEnhancer:
    """MaxxBass-inspired psychoacoustic harmonic bass generator."""

    def __init__(
        self,
        sample_rate: float = SAMPLE_RATE,
        max_block_size: int = BLOCK_SIZE,
    ) -> None:
        self.sample_rate = float(sample_rate)
        butter_q = 0.70710678

        # 4th-order Linkwitz-Riley low-pass @ 110 Hz (2 cascaded Butterworth stages)
        lp_c = compute_lowpass_coeffs(BASS_LPF_HZ, butter_q, self.sample_rate)
        self._lr_lp1 = _MonoBiquad(lp_c)
        self._lr_lp2 = _MonoBiquad(lp_c)

        # Bandpass 100 Hz - 260 Hz (speakers) / 210 Hz (tight laptop anti-rattle)
        bp_hp_c = compute_highpass_coeffs(BASS_HARMONIC_LOW_HZ, butter_q, self.sample_rate)
        bp_lp_c = compute_lowpass_coeffs(BASS_HARMONIC_HIGH_HZ, butter_q, self.sample_rate)
        bp_lp_lap_c = compute_lowpass_coeffs(210.0, butter_q, self.sample_rate)
        self._bp_hp = _MonoBiquad(bp_hp_c)
        self._bp_lp = _MonoBiquad(bp_lp_c)
        self._bp_lp_lap = _MonoBiquad(bp_lp_lap_c)

        # DC blocker state (prevents offset from asymmetric 2nd-harmonic term)
        self._dc_x1 = 0.0
        self._dc_y1 = 0.0

        # Smooth parameter state
        self._current_amount = 0.0
        self._target_amount = 0.0
        self.laptop_mode = False

        # Pre-allocated scratch (reserved for vector paths; scalar loop uses none)
        self._scratch = np.zeros(max_block_size, dtype=np.float32)

    def set_amount(self, amount: float, laptop_mode: bool = False) -> None:
        """Set harmonic bass blend amount in [0.0, 1.0]."""
        self._target_amount = float(max(0.0, min(1.0, amount)))
        self.laptop_mode = bool(laptop_mode)

    def process_inplace(self, buf: np.ndarray, n_frames: int) -> None:
        """Apply harmonic bass synthesis in place with zero heap allocation."""
        if n_frames <= 0:
            return

        amt = self._current_amount
        d_amt = (self._target_amount - amt) / n_frames
        if amt < 1e-4 and self._target_amount < 1e-4:
            self._current_amount = self._target_amount
            return

        lr_lp1 = self._lr_lp1
        lr_lp2 = self._lr_lp2
        bp_hp = self._bp_hp
        bp_lp = self._bp_lp_lap if self.laptop_mode else self._bp_lp
        dc_x1 = self._dc_x1
        dc_y1 = self._dc_y1

        for i in range(n_frames):
            amt += d_amt
            xl = float(buf[i, 0])
            xr = float(buf[i, 1])
            mono = 0.5 * (xl + xr)

            # 1. Isolate sub-bass (< 110 Hz) via LR4 low-pass
            sub = lr_lp2.process_sample(lr_lp1.process_sample(mono))

            # 2. Warm asymmetric harmonic saturation (gentler on tiny laptop speakers)
            drive = (0.72 + 0.60 * amt) if self.laptop_mode else (1.1 + 1.4 * amt)
            driven = sub * drive
            sat_odd = math.tanh(driven)
            sat_even = (0.10 if self.laptop_mode else 0.16) * (driven * driven) / (1.0 + abs(driven))
            harm_raw = sat_odd + sat_even

            # 3. 1-pole DC blocker for asymmetric 2nd harmonic
            dc_y = harm_raw - dc_x1 + 0.995 * dc_y1
            dc_x1 = harm_raw
            dc_y1 = dc_y

            # 4. Bandpass filter generated harmonics (100-210 Hz laptop / 100-260 Hz speakers)
            harm_bp = bp_lp.process_sample(bp_hp.process_sample(dc_y))

            # 5. Harmonic blend (0.18 laptop anti-rattle / 0.35 full speakers)
            inject = harm_bp * ((0.18 if self.laptop_mode else 0.35) * amt)
            buf[i, 0] = xl + inject
            buf[i, 1] = xr + inject

        self._dc_x1 = dc_x1
        self._dc_y1 = dc_y1
        self._current_amount = self._target_amount
