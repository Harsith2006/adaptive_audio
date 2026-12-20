"""
Mid-Side (M/S) Stereo Spatializer & Subtle Headphone Crossfeed.

Design Goals:
  - Keep frequencies below 150 Hz strictly mono-centered for solid punch.
  - Keep vocal Mid channel (L + R) focused and phase-coherent.
  - Gently widen high/upper-mid Side channel (L - R) without hollow comb-filtering.
  - Optional Bauer-style headphone crossfeed (low-passed L->R and R->L blend)
    to reduce listening fatigue on IEMs/headphones.
"""

from __future__ import annotations

import math
import numpy as np

from config import SAMPLE_RATE, SPATIAL_MONO_CROSSOVER_HZ
from dsp.biquad import compute_lowpass_coeffs


class _OnePoleLP:
    """Tiny 1-pole low-pass for headphone crossfeed shadowing."""

    def __init__(self, cutoff_hz: float, sample_rate: float) -> None:
        w = 2.0 * math.pi * cutoff_hz / sample_rate
        self.alpha = w / (w + 1.0)
        self.y = 0.0

    def process(self, x: float) -> float:
        self.y += self.alpha * (x - self.y)
        return self.y


class Spatializer:
    """Phase-safe M/S Stereo Widener with Mono Bass Lock & Headphone Crossfeed."""

    def __init__(self, sample_rate: float = SAMPLE_RATE) -> None:
        self.sample_rate = float(sample_rate)

        # Low-pass on Side channel @ 150 Hz to extract low-end side and remove it
        # (s_high = side - s_low preserves exact unity magnitude & linear phase)
        b0, b1, b2, a1, a2 = compute_lowpass_coeffs(
            SPATIAL_MONO_CROSSOVER_HZ, 0.70710678, self.sample_rate
        )
        self._b0, self._b1, self._b2, self._a1, self._a2 = b0, b1, b2, a1, a2
        self._z1 = 0.0
        self._z2 = 0.0

        # Subtle crossfeed low-pass filters (~700 Hz head-shadow cue)
        self._cf_l = _OnePoleLP(700.0, self.sample_rate)
        self._cf_r = _OnePoleLP(700.0, self.sample_rate)

        # Smoothed parameters
        self._current_width = 0.5
        self._target_width = 0.5
        self._current_clarity = 0.4
        self._target_clarity = 0.4
        self.crossfeed_enabled = False

    def set_params(self, width: float, vocal_clarity: float, crossfeed: bool) -> None:
        self._target_width = float(max(0.0, min(1.0, width)))
        self._target_clarity = float(max(0.0, min(1.0, vocal_clarity)))
        self.crossfeed_enabled = bool(crossfeed)

    def process_inplace(self, buf: np.ndarray, n_frames: int) -> None:
        """Apply M/S widening with <150 Hz mono lock and optional crossfeed."""
        if n_frames <= 0:
            return

        w = self._current_width
        dw = (self._target_width - w) / n_frames
        c = self._current_clarity
        dc = (self._target_clarity - c) / n_frames

        b0, b1, b2, a1, a2 = self._b0, self._b1, self._b2, self._a1, self._a2
        z1, z2 = self._z1, self._z2
        cf_on = self.crossfeed_enabled
        cf_l = self._cf_l
        cf_r = self._cf_r
        inv_sqrt2 = 0.7071067811865475

        for i in range(n_frames):
            w += dw
            c += dc

            xl = float(buf[i, 0])
            xr = float(buf[i, 1])

            # Encode Mid / Side (power-preserving factor 1/sqrt(2))
            mid = (xl + xr) * inv_sqrt2
            side = (xl - xr) * inv_sqrt2

            # Isolate Side < 150 Hz and subtract so sub-bass stays strictly mono
            side_low = b0 * side + z1
            z1 = b1 * side - a1 * side_low + z2
            z2 = b2 * side - a2 * side_low
            side_high = side - side_low

            # Side gain: 0.72 (focused) -> 1.55 (wide, anti-phase-artifact ceiling)
            side_gain = 0.72 + 0.83 * w
            # Gentle mid presence anchor when vocal clarity is raised
            mid_gain = 1.0 + 0.14 * c

            m_out = mid * mid_gain
            s_out = side_high * side_gain

            # Decode back to L/R
            yl = (m_out + s_out) * inv_sqrt2
            yr = (m_out - s_out) * inv_sqrt2

            if cf_on:
                # Subtle headphone crossfeed (14% head-shadowed bleed)
                feed_r = cf_l.process(yl) * 0.14
                feed_l = cf_r.process(yr) * 0.14
                yl = yl * 0.90 + feed_l
                yr = yr * 0.90 + feed_r

            buf[i, 0] = yl
            buf[i, 1] = yr

        self._z1, self._z2 = z1, z2
        self._current_width = self._target_width
        self._current_clarity = self._target_clarity
