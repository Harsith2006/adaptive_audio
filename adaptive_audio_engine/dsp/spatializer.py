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
from dsp.biquad import (
    StereoBiquadDF2T,
    compute_highshelf_coeffs,
    compute_lowpass_coeffs,
    compute_peaking_coeffs,
)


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

        # Dual-band reference Mid vocal presence (1.2 kHz Q=0.9 + 3.0 kHz Q=1.4)
        self._mp_b0, self._mp_b1, self._mp_b2, self._mp_a1, self._mp_a2 = compute_peaking_coeffs(
            1200.0, 0.0, 0.90, self.sample_rate
        )
        self._mp_z1 = 0.0
        self._mp_z2 = 0.0
        self._mp_last_gain_db = 0.0

        self._mc_b0, self._mc_b1, self._mc_b2, self._mc_a1, self._mc_a2 = compute_peaking_coeffs(
            2300.0, 0.0, 1.60, self.sample_rate
        )
        self._mc_z1 = 0.0
        self._mc_z2 = 0.0
        self._mc_last_gain_db = 0.0

        # Reference 9 kHz Air Clarity high-shelf (stereo)
        self._air_shelf = StereoBiquadDF2T(
            compute_highshelf_coeffs(9000.0, 0.0, 0.71, self.sample_rate)
        )
        self._air_last_gain_db = 0.0

        # Subtle Atmos-style ambient Side reflection (single smooth 23 ms LP @ 3.2 kHz — zero slap echo!)
        self._dl_len = max(1, int(0.023 * self.sample_rate))
        self._dl_buf = np.zeros(self._dl_len, dtype=np.float32)
        self._dl_idx = 0
        self._atmos_lp = _OnePoleLP(3200.0, self.sample_rate)

        # Subtle crossfeed low-pass filters (~700 Hz head-shadow cue)
        self._cf_l = _OnePoleLP(700.0, self.sample_rate)
        self._cf_r = _OnePoleLP(700.0, self.sample_rate)

        # Smoothed parameters
        self._current_width = 0.58
        self._target_width = 0.58
        self._current_clarity = 0.50
        self._target_clarity = 0.50
        self.dolby_dialogue = False
        self.atmos_enabled = False
        self.crossfeed_enabled = False
        self.laptop_mode = False
        self.air_clarity = 0.38
        self.boost_db = 0.0

    def set_params(
        self,
        width: float,
        vocal_clarity: float,
        crossfeed: bool,
        dolby_dialogue: bool = False,
        atmos_enabled: bool = False,
        laptop_mode: bool = False,
        air_clarity: float = 0.38,
        boost_db: float = 0.0,
    ) -> None:
        self._target_width = float(max(0.0, min(1.0, width)))
        self._target_clarity = float(max(0.0, min(1.0, vocal_clarity)))
        self.crossfeed_enabled = bool(crossfeed)
        self.dolby_dialogue = bool(dolby_dialogue)
        self.atmos_enabled = bool(atmos_enabled)
        self.laptop_mode = bool(laptop_mode)
        self.air_clarity = float(max(0.0, min(1.0, air_clarity)))
        self.boost_db = float(max(0.0, min(18.0, boost_db)))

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
        dolby_on = self.dolby_dialogue
        is_lap = self.laptop_mode
        eff_vocal = min(1.0, self._target_clarity + (0.25 if dolby_on else 0.0))
        target_bell_db = (
            min(4.6, eff_vocal * 4.2 + (0.4 if dolby_on else 0.0))
            if is_lap
            else min(5.6, eff_vocal * 5.0 + (0.6 if dolby_on else 0.0))
        )
        if abs(target_bell_db - self._mp_last_gain_db) > 0.05:
            self._mp_b0, self._mp_b1, self._mp_b2, self._mp_a1, self._mp_a2 = compute_peaking_coeffs(
                1200.0, target_bell_db, 0.90, self.sample_rate
            )
            self._mp_last_gain_db = target_bell_db
        target_clar_db = (
            min(3.4, eff_vocal * 3.0 + (0.4 if dolby_on else 0.0))
            if is_lap
            else min(4.4, eff_vocal * 3.8 + (0.6 if dolby_on else 0.0))
        )
        if abs(target_clar_db - self._mc_last_gain_db) > 0.05:
            self._mc_b0, self._mc_b1, self._mc_b2, self._mc_a1, self._mc_a2 = compute_peaking_coeffs(
                2300.0, target_clar_db, 1.60, self.sample_rate
            )
            self._mc_last_gain_db = target_clar_db

        mp_b0, mp_b1, mp_b2, mp_a1, mp_a2 = self._mp_b0, self._mp_b1, self._mp_b2, self._mp_a1, self._mp_a2
        mp_z1, mp_z2 = self._mp_z1, self._mp_z2
        mc_b0, mc_b1, mc_b2, mc_a1, mc_a2 = self._mc_b0, self._mc_b1, self._mc_b2, self._mc_a1, self._mc_a2
        mc_z1, mc_z2 = self._mc_z1, self._mc_z2
        atmos_on = self.atmos_enabled
        dl_buf = self._dl_buf
        dl_len = self._dl_len
        dl_idx = self._dl_idx
        atmos_lp = self._atmos_lp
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

            # Dual-band reference vocal clarity (1.2 kHz body + 3.0 kHz articulation)
            m1 = mp_b0 * mid + mp_z1
            mp_z1 = mp_b1 * mid - mp_a1 * m1 + mp_z2
            mp_z2 = mp_b2 * mid - mp_a2 * m1
            m_eq = mc_b0 * m1 + mc_z1
            mc_z1 = mc_b1 * m1 - mc_a1 * m_eq + mc_z2
            mc_z2 = mc_b2 * m1 - mc_a2 * m_eq

            # Dynamic mid-priority Side ducking makes vocals pop forward cleanly
            clarity_duck = max(0.0, c - 0.3) * 0.22
            side_duck = (1.0 - 0.22 * c) if dolby_on else (1.0 - clarity_duck)
            if is_lap:
                base_width = (1.05 + 0.85 * w) if atmos_on else (1.0 + 0.65 * w)
                mid_gain = 1.0 + 0.16 * c + (0.08 if dolby_on else 0.0)
                atmos_wet = (0.06 + 0.06 * w) if atmos_on else 0.0
            else:
                base_width = (1.15 + 1.35 * w) if atmos_on else (1.0 + 1.2 * w)
                mid_gain = 1.0 + 0.20 * c + (0.10 if dolby_on else 0.0)
                atmos_wet = (0.10 + 0.10 * w) if atmos_on else 0.0
            side_gain = base_width * side_duck

            s_dry = side_high * side_gain
            # Keep delay line warm for click-free Music <-> Movie switching
            dl_out = float(dl_buf[dl_idx])
            dl_buf[dl_idx] = s_dry
            dl_idx = (dl_idx + 1) if (dl_idx + 1) < dl_len else 0
            refl = atmos_lp.process(dl_out)

            m_out = m_eq * mid_gain
            s_out = s_dry + refl * atmos_wet

            # Decode back to L/R
            yl = (m_out + s_out) * inv_sqrt2
            yr = (m_out - s_out) * inv_sqrt2

            if cf_on:
                # Headphone crossfeed (24% head-shadowed bleed)
                feed_r = cf_l.process(yl) * 0.24
                feed_l = cf_r.process(yr) * 0.24
                yl = yl * 0.85 + feed_l
                yr = yr * 0.85 + feed_r

            buf[i, 0] = yl
            buf[i, 1] = yr

        self._z1, self._z2 = z1, z2
        self._mp_z1, self._mp_z2 = mp_z1, mp_z2
        self._mc_z1, self._mc_z2 = mc_z1, mc_z2
        self._dl_idx = dl_idx

        # Steady, silky 9 kHz air clarity high-shelf (never collapses clarity at high boost!)
        boost_norm = self.boost_db / 18.0
        air_db = (
            self.air_clarity * 1.4 - boost_norm * 0.9
            if is_lap
            else self.air_clarity * 2.8 - boost_norm * 1.2
        )
        air_db = max(-1.2 if is_lap else -0.8, min(1.4 if is_lap else 2.8, air_db))
        if abs(air_db - self._air_last_gain_db) > 0.05:
            self._air_last_gain_db = air_db
            self._air_shelf.set_target(compute_highshelf_coeffs(9000.0, air_db, 0.71, self.sample_rate))
        self._air_shelf.process_inplace(buf, n_frames)

        self._current_width = self._target_width
        self._current_clarity = self._target_clarity
