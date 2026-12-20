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
from dsp.biquad import compute_lowpass_coeffs, compute_peaking_coeffs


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

        # Series phase-coherent Dolby-style Mid Presence & Opto Leveler
        # (Zero parallel comb-filtering! Warm, natural, studio-mic voice lift.)
        self._mp_b0, self._mp_b1, self._mp_b2, self._mp_a1, self._mp_a2 = compute_peaking_coeffs(
            1800.0, 1.8, 0.65, self.sample_rate
        )
        self._mp_z1 = 0.0
        self._mp_z2 = 0.0
        self._mp_last_gain_db = 1.8
        self._vox_env = 0.0
        self._vox_att = math.exp(-1.0 / (0.015 * self.sample_rate))
        self._vox_rel = math.exp(-1.0 / (0.220 * self.sample_rate))

        # Atmos-style Side-only 3D early-reflection delay lines (11 ms / 17 ms, LP @ 5.5 kHz)
        # Center Mid dialogue stays 100% dry & phase-coherent!
        self._dl_len = max(1, int(0.011 * self.sample_rate))
        self._dr_len = max(1, int(0.017 * self.sample_rate))
        self._dl_buf = np.zeros(self._dl_len, dtype=np.float32)
        self._dr_buf = np.zeros(self._dr_len, dtype=np.float32)
        self._dl_idx = 0
        self._dr_idx = 0
        self._atmos_lp_l = _OnePoleLP(5500.0, self.sample_rate)
        self._atmos_lp_r = _OnePoleLP(5500.0, self.sample_rate)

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

    def set_params(
        self,
        width: float,
        vocal_clarity: float,
        crossfeed: bool,
        dolby_dialogue: bool = False,
        atmos_enabled: bool = False,
    ) -> None:
        self._target_width = float(max(0.0, min(1.0, width)))
        self._target_clarity = float(max(0.0, min(1.0, vocal_clarity)))
        self.crossfeed_enabled = bool(crossfeed)
        self.dolby_dialogue = bool(dolby_dialogue)
        self.atmos_enabled = bool(atmos_enabled)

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
        target_bell_db = 2.4 * self._target_clarity + (1.4 if dolby_on else 0.0)
        if abs(target_bell_db - self._mp_last_gain_db) > 0.05:
            self._mp_b0, self._mp_b1, self._mp_b2, self._mp_a1, self._mp_a2 = compute_peaking_coeffs(
                1800.0, target_bell_db, 0.65, self.sample_rate
            )
            self._mp_last_gain_db = target_bell_db
        mp_b0, mp_b1, mp_b2, mp_a1, mp_a2 = self._mp_b0, self._mp_b1, self._mp_b2, self._mp_a1, self._mp_a2
        mp_z1, mp_z2 = self._mp_z1, self._mp_z2
        vox_env = self._vox_env
        vox_att, vox_rel = self._vox_att, self._vox_rel
        atmos_on = self.atmos_enabled
        dl_buf, dr_buf = self._dl_buf, self._dr_buf
        dl_len, dr_len = self._dl_len, self._dr_len
        dl_idx, dr_idx = self._dl_idx, self._dr_idx
        atmos_lp_l, atmos_lp_r = self._atmos_lp_l, self._atmos_lp_r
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

            # Series phase-coherent wide-Q 1.8 kHz presence shaping on Mid
            m_eq = mp_b0 * mid + mp_z1
            mp_z1 = mp_b1 * mid - mp_a1 * m_eq + mp_z2
            mp_z2 = mp_b2 * mid - mp_a2 * m_eq

            # Slow musical opto-style Mid leveler (capped +4.5 dB, noise-gated at -44 dBFS)
            ax = abs(m_eq)
            vox_env = vox_att * vox_env + (1.0 - vox_att) * ax if ax > vox_env else vox_rel * vox_env + (1.0 - vox_rel) * ax
            if dolby_on and vox_env > 0.0063:
                vox_level_g = min(1.68, max(0.85, (0.18 / vox_env) ** 0.38))
            else:
                vox_level_g = 1.0

            # Natural stereo width in Music mode; expansive wraparound in Movie Atmos-Style mode
            side_duck = (1.0 - 0.08 * c) if dolby_on else 1.0
            base_width = (0.96 + 0.62 * w) if atmos_on else (0.85 + 0.55 * w)
            side_gain = base_width * side_duck
            # Smooth, natural center forward lift
            mid_gain = 1.0 + 0.22 * c + (0.25 if dolby_on else 0.0)

            s_dry = side_high * side_gain
            # Always keep delay lines warm for click-free Music <-> Movie switching
            dl_out = float(dl_buf[dl_idx])
            dr_out = float(dr_buf[dr_idx])
            dl_buf[dl_idx] = s_dry
            dr_buf[dr_idx] = s_dry
            dl_idx = (dl_idx + 1) if (dl_idx + 1) < dl_len else 0
            dr_idx = (dr_idx + 1) if (dr_idx + 1) < dr_len else 0
            refl = atmos_lp_l.process(dl_out) + atmos_lp_r.process(dr_out)
            atmos_wet = (0.10 + 0.09 * w) if atmos_on else 0.0

            m_out = m_eq * vox_level_g * mid_gain
            s_out = s_dry + refl * atmos_wet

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
        self._mp_z1, self._mp_z2 = mp_z1, mp_z2
        self._vox_env = vox_env
        self._dl_idx, self._dr_idx = dl_idx, dr_idx
        self._current_width = self._target_width
        self._current_clarity = self._target_clarity
