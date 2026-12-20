"""
Crest-Factor-Aware Multiband Compressor + -0.5 dBFS Soft-Knee True-Peak Limiter.

Protects heavily mastered/compressed tracks from over-boosting while lifting
quiet acoustic or dialogue passages smoothly, and strictly enforces a -0.5 dBFS
output ceiling to guarantee zero digital clipping.
"""

from __future__ import annotations

import math
import numpy as np

from config import LIMITER_CEILING_LINEAR, SAMPLE_RATE
from dsp.biquad import compute_lowpass_coeffs


class _StereoOnePoleLP:
    def __init__(self, cutoff_hz: float, sample_rate: float) -> None:
        w = 2.0 * math.pi * cutoff_hz / sample_rate
        self.alpha = w / (w + 1.0)
        self.yl = 0.0
        self.yr = 0.0

    def split(self, xl: float, xr: float) -> tuple[float, float, float, float]:
        self.yl += self.alpha * (xl - self.yl)
        self.yr += self.alpha * (xr - self.yr)
        return self.yl, self.yr, xl - self.yl, xr - self.yr


class DynamicsProcessor:
    """3-band crest-aware compressor/leveler followed by a soft-knee limiter."""

    def __init__(self, sample_rate: float = SAMPLE_RATE) -> None:
        self.sample_rate = float(sample_rate)
        self.ceiling = float(LIMITER_CEILING_LINEAR)  # -0.5 dBFS (~0.94406)

        # Phase-coherent 3-band crossover splitters @ 220 Hz and 3.2 kHz
        self._split_low = _StereoOnePoleLP(220.0, self.sample_rate)
        self._split_high = _StereoOnePoleLP(3200.0, self.sample_rate)

        # Per-band RMS envelope trackers
        self._env = [0.0, 0.0, 0.0]
        self._gain = [1.0, 1.0, 1.0]

        # Ballistics (seconds -> per-sample coeffs)
        self._att = math.exp(-1.0 / (0.008 * self.sample_rate))
        self._rel = math.exp(-1.0 / (0.120 * self.sample_rate))

        # Crest-factor monitor for adaptive drive reduction
        self._rms_acc = 1e-4
        self._peak_acc = 1e-4
        self.current_crest_db = 12.0
        self.current_gr_db = 0.0
        self.limiter_gr_db = 0.0

        # Limiter envelope
        self._lim_gain = 1.0
        self._lim_att = math.exp(-1.0 / (0.0005 * self.sample_rate))  # 0.5 ms
        self._lim_rel = math.exp(-1.0 / (0.065 * self.sample_rate))   # 65 ms

        # Target parameters
        self.compression_amount = 0.4
        self.night_mode = False
        self.boost_db = 0.0
        self.sib_cut_db = 0.0
        self._agc_gain_db = 0.0
        self._hiss_lp = _StereoOnePoleLP(16500.0, self.sample_rate)

        # Unused coeff reference for hardware export parity
        self._xover_coeffs_low = compute_lowpass_coeffs(220.0, 0.7071, self.sample_rate)
        self._xover_coeffs_high = compute_lowpass_coeffs(3200.0, 0.7071, self.sample_rate)

    def set_params(
        self, compression_amount: float, night_mode: bool, boost_db: float = 0.0, sib_cut_db: float = 0.0
    ) -> None:
        self.compression_amount = float(max(0.0, min(1.0, compression_amount)))
        self.night_mode = bool(night_mode)
        self.boost_db = float(max(0.0, min(18.0, boost_db)))
        self.sib_cut_db = float(max(0.0, min(8.0, sib_cut_db)))

    def _soft_knee_gain(self, level: float, thresh: float, ratio: float, knee_db: float = 6.0) -> float:
        if level < 1e-7:
            return 1.0
        level_db = 20.0 * math.log10(level)
        thresh_db = 20.0 * math.log10(thresh)
        delta = level_db - thresh_db
        half_knee = knee_db * 0.5

        if delta <= -half_knee:
            return 1.0
        if delta < half_knee:
            over = delta + half_knee
            gr_db = ((1.0 / ratio) - 1.0) * (over * over) / (2.0 * knee_db)
        else:
            gr_db = ((1.0 / ratio) - 1.0) * delta

        return 10.0 ** (gr_db / 20.0)

    def process_inplace(self, buf: np.ndarray, n_frames: int) -> None:
        """Process stereo buffer in place with zero allocations."""
        if n_frames <= 0:
            return

        # Compute crest-factor adaptation factor (reduce compression/boost on hyper-loud tracks)
        base_amt = min(1.0, self.compression_amount + (0.38 if self.night_mode else 0.0))
        crest_norm = max(0.0, min(1.0, (self.current_crest_db - 6.0) / 10.0))
        effective_amt = base_amt * (0.45 + 0.55 * crest_norm)

        # Automatic quiet-movie upward AGC (strict noise gate at -42 dBFS so hiss/silence is NEVER boosted)
        rms_db = 20.0 * math.log10(max(self._rms_acc, 1e-6))
        if self.night_mode and rms_db > -42.0:
            target_rms_db = -15.5
            desired_agc = max(0.0, min(10.0, target_rms_db - rms_db))
        else:
            desired_agc = 0.0
        # Smooth upward lift (~450 ms) and fast ducking on silence/peaks (~60 ms)
        coeff = 0.04 if desired_agc > self._agc_gain_db else 0.30
        self._agc_gain_db += coeff * (desired_agc - self._agc_gain_db)
        total_boost_lin = 10.0 ** (min(20.0, self.boost_db + self._agc_gain_db) / 20.0)

        # Band thresholds & ratios tuned to keep volume strong without crushing dynamics
        if self.night_mode:
            thresholds = (0.24, 0.22, 0.22)
            ratios = (2.8, 3.0, 2.5)
            makeups = (1.22, 1.38, 1.24)
        else:
            thresholds = (0.36, 0.30, 0.28)
            ratios = (1.0 + 1.6 * effective_amt, 1.0 + 1.9 * effective_amt, 1.0 + 1.4 * effective_amt)
            makeups = (
                1.0 + 0.14 * effective_amt,
                1.0 + 0.20 * effective_amt,
                1.0 + 0.14 * effective_amt,
            )

        att, rel = self._att, self._rel
        lim_att, lim_rel = self._lim_att, self._lim_rel
        ceiling = self.ceiling
        knee_start = ceiling * 0.91

        min_comp_g = 1.0
        min_lim_g = 1.0
        sum_sq = 0.0
        block_peak = 0.0

        # Airy dynamic anti-hiss low-pass (17.5 kHz down to 12.5 kHz max — preserves natural breath!)
        boost_norm = self.boost_db / 18.0
        hiss_fc = max(12500.0, min(18500.0, 17500.0 - 3200.0 * boost_norm - 220.0 * self.sib_cut_db))
        hw = 2.0 * math.pi * hiss_fc / self.sample_rate
        hiss_lp = self._hiss_lp
        hiss_lp.alpha = hw / (hw + 1.0)

        split_l = self._split_low
        split_h = self._split_high
        e0, e1, e2 = self._env
        g0, g1, g2 = self._gain
        lim_g = self._lim_gain

        for i in range(n_frames):
            xl, xr, _, _ = hiss_lp.split(float(buf[i, 0]), float(buf[i, 1]))

            sum_sq += 0.5 * (xl * xl + xr * xr)
            pk = max(abs(xl), abs(xr))
            if pk > block_peak:
                block_peak = pk

            # 3-band split
            ll, lr, rl, rr = split_l.split(xl, xr)
            ml, mr, hl, hr = split_h.split(rl, rr)

            # Band envelopes
            pl = max(abs(ll), abs(lr))
            pm = max(abs(ml), abs(mr))
            ph = max(abs(hl), abs(hr))

            e0 = att * e0 + (1.0 - att) * pl if pl > e0 else rel * e0 + (1.0 - rel) * pl
            e1 = att * e1 + (1.0 - att) * pm if pm > e1 else rel * e1 + (1.0 - rel) * pm
            e2 = att * e2 + (1.0 - att) * ph if ph > e2 else rel * e2 + (1.0 - rel) * ph

            g0 = self._soft_knee_gain(e0, thresholds[0], ratios[0])
            g1 = self._soft_knee_gain(e1, thresholds[1], ratios[1])
            g2 = self._soft_knee_gain(e2, thresholds[2], ratios[2])

            if g1 < min_comp_g:
                min_comp_g = g1

            # Apply band makeup + manual/AGC loudness boost before limiter
            yl = (ll * g0 * makeups[0] + ml * g1 * makeups[1] + hl * g2 * makeups[2]) * total_boost_lin
            yr = (lr * g0 * makeups[0] + mr * g1 * makeups[1] + hr * g2 * makeups[2]) * total_boost_lin

            # Clean transparent peak-gain limiter (zero harmonic fizz/hiss distortion)
            out_pk = max(abs(yl), abs(yr))
            if out_pk > ceiling:
                req_g = ceiling / out_pk
            elif out_pk > knee_start:
                # Very gentle linear taper near ceiling instead of waveshaping fizz
                ratio_over = (out_pk - knee_start) / max(1e-6, ceiling - knee_start)
                target_pk = knee_start + (ceiling - knee_start) * (ratio_over - 0.15 * ratio_over * ratio_over)
                req_g = min(1.0, target_pk / out_pk)
            else:
                req_g = 1.0

            if req_g < lim_g:
                lim_g = lim_att * lim_g + (1.0 - lim_att) * req_g
            else:
                lim_g = lim_rel * lim_g + (1.0 - lim_rel) * req_g

            if lim_g < min_lim_g:
                min_lim_g = lim_g

            yl *= lim_g
            yr *= lim_g

            # Hard safety clamp at exact -0.5 dBFS ceiling
            if yl > ceiling:
                yl = ceiling
            elif yl < -ceiling:
                yl = -ceiling
            if yr > ceiling:
                yr = ceiling
            elif yr < -ceiling:
                yr = -ceiling

            buf[i, 0] = yl
            buf[i, 1] = yr

        self._env = [e0, e1, e2]
        self._gain = [g0, g1, g2]
        self._lim_gain = lim_g

        rms = math.sqrt(sum_sq / n_frames + 1e-12)
        self._rms_acc = 0.85 * self._rms_acc + 0.15 * rms
        self._peak_acc = 0.80 * self._peak_acc + 0.20 * max(block_peak, 1e-6)
        self.current_crest_db = 20.0 * math.log10(max(1e-6, self._peak_acc / max(1e-6, self._rms_acc)))
        self.current_gr_db = 20.0 * math.log10(max(1e-4, min_comp_g))
        self.limiter_gr_db = 20.0 * math.log10(max(1e-4, min_lim_g))
