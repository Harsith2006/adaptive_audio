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
from dsp.biquad import compute_highpass_coeffs, compute_lowpass_coeffs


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

        # Dolby-style Center-Channel Dialogue Extractor (280 Hz – 3.8 kHz)
        # Physically excludes sub-bass rumble (<280 Hz) and "sss"/hiss (>3.8 kHz)!
        self._vh_b0, self._vh_b1, self._vh_b2, self._vh_a1, self._vh_a2 = compute_highpass_coeffs(
            280.0, 0.70710678, self.sample_rate
        )
        self._vh_z1 = 0.0
        self._vh_z2 = 0.0
        self._vl_b0, self._vl_b1, self._vl_b2, self._vl_a1, self._vl_a2 = compute_lowpass_coeffs(
            3800.0, 0.70710678, self.sample_rate
        )
        self._vl_z1 = 0.0
        self._vl_z2 = 0.0
        self._vox_env = 0.0
        self._vox_att = math.exp(-1.0 / (0.004 * self.sample_rate))
        self._vox_rel = math.exp(-1.0 / (0.095 * self.sample_rate))

        # Subtle crossfeed low-pass filters (~700 Hz head-shadow cue)
        self._cf_l = _OnePoleLP(700.0, self.sample_rate)
        self._cf_r = _OnePoleLP(700.0, self.sample_rate)

        # Smoothed parameters
        self._current_width = 0.55
        self._target_width = 0.55
        self._current_clarity = 0.65
        self._target_clarity = 0.65
        self.dolby_dialogue = True
        self.crossfeed_enabled = False

    def set_params(
        self, width: float, vocal_clarity: float, crossfeed: bool, dolby_dialogue: bool = True
    ) -> None:
        self._target_width = float(max(0.0, min(1.0, width)))
        self._target_clarity = float(max(0.0, min(1.0, vocal_clarity)))
        self.crossfeed_enabled = bool(crossfeed)
        self.dolby_dialogue = bool(dolby_dialogue)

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
        vh_b0, vh_b1, vh_b2, vh_a1, vh_a2 = self._vh_b0, self._vh_b1, self._vh_b2, self._vh_a1, self._vh_a2
        vh_z1, vh_z2 = self._vh_z1, self._vh_z2
        vl_b0, vl_b1, vl_b2, vl_a1, vl_a2 = self._vl_b0, self._vl_b1, self._vl_b2, self._vl_a1, self._vl_a2
        vl_z1, vl_z2 = self._vl_z1, self._vl_z2
        vox_env = self._vox_env
        vox_att, vox_rel = self._vox_att, self._vox_rel
        dolby_on = self.dolby_dialogue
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

            # Extract center-channel dialogue band (280 Hz – 3.8 kHz) from Mid ONLY
            vh = vh_b0 * mid + vh_z1
            vh_z1 = vh_b1 * mid - vh_a1 * vh + vh_z2
            vh_z2 = vh_b2 * mid - vh_a2 * vh
            mid_vox = vl_b0 * vh + vl_z1
            vl_z1 = vl_b1 * vh - vl_a1 * mid_vox + vl_z2
            vl_z2 = vl_b2 * vh - vl_a2 * mid_vox

            # Noise-gated fast vocal leveler lifts quiet voices cleanly (never boosts hiss!)
            ax = abs(mid_vox)
            vox_env = vox_att * vox_env + (1.0 - vox_att) * ax if ax > vox_env else vox_rel * vox_env + (1.0 - vox_rel) * ax
            if dolby_on and vox_env > 0.0063:  # > -44 dBFS gate
                # Soft upward leveling toward -14 dBFS capped at +8.5 dB (2.66x)
                vox_level_g = min(2.66, 0.20 / vox_env)
            else:
                vox_level_g = 1.0

            # Wide Dolby surround stage, softly tucked by up to 16% when Dialogue Boost is active
            side_duck = (1.0 - 0.16 * c) if dolby_on else 1.0
            side_gain = (0.75 + 0.90 * w) * side_duck
            # Stronger center anchor + isolated hiss-free dialogue injection
            mid_gain = 1.0 + 0.35 * c + (0.28 if dolby_on else 0.0)
            vox_mix = min(2.05, 0.50 + 1.55 * c) if dolby_on else (0.90 * c)

            m_out = mid * mid_gain + mid_vox * vox_level_g * vox_mix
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
        self._vh_z1, self._vh_z2 = vh_z1, vh_z2
        self._vl_z1, self._vl_z2 = vl_z1, vl_z2
        self._vox_env = vox_env
        self._current_width = self._target_width
        self._current_clarity = self._target_clarity
