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
from dsp.biquad import (
    StereoBiquadDF2T,
    compute_highpass_coeffs,
    compute_highshelf_coeffs,
    compute_lowpass_coeffs,
    compute_lowshelf_coeffs,
    compute_peaking_coeffs,
)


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

        # 4x oversampled true-peak lookahead limiter (3 ms = 144 samples @ 48 kHz)
        self._lim_delay_len = max(16, int(round(0.003 * self.sample_rate)))
        self._lim_buf_l = [0.0] * self._lim_delay_len
        self._lim_buf_r = [0.0] * self._lim_delay_len
        self._lim_req_ring = [1.0] * self._lim_delay_len
        self._lim_wp = 0
        self._lim_min_req = 1.0
        self._lim_min_age = 0
        self._p0_l = self._p1_l = self._p2_l = self._p3_l = 0.0
        self._p0_r = self._p1_r = self._p2_r = self._p3_r = 0.0

        # Limiter envelope: 4x Catmull-Rom true-peak lookahead + 150 ms anti-pump release
        self._lim_gain = 1.0
        self._lim_att = math.exp(-1.0 / (0.0007 * self.sample_rate))  # 0.7 ms smooth lookahead attack
        self._lim_rel = math.exp(-1.0 / (0.150 * self.sample_rate))   # 150 ms anti-pump release

        # K-weighted ITU-R BS.1770 sidechain loudness meter (never touches audio path!)
        self._kw_hs = StereoBiquadDF2T(compute_highshelf_coeffs(1681.0, 4.0, 0.71, self.sample_rate))
        self._kw_hp = StereoBiquadDF2T(compute_highpass_coeffs(38.0, 0.5, self.sample_rate))
        self._kw_ms_i = 0.0
        self.lufs_i = -70.0
        self._crest_smooth_db = 10.0
        self.boost_auto_scale = 1.0
        self._eff_boost_db = 0.0
        self._prev_boost_lin = 1.0

        # Final 20 Hz 1-pole DC blocker (kills subsonic offset clicks & speaker buzz)
        self._dc_r = 1.0 - 2.0 * math.pi * 20.0 / self.sample_rate
        self._dc_x1_l = self._dc_y1_l = 0.0
        self._dc_x1_r = self._dc_y1_r = 0.0

        # Fletcher-Munson ISO 226-inspired dynamic equal-loudness contour shelves
        self.dynamic_loudness = True
        self._fm_low_gain_db = 0.0
        self._fm_high_gain_db = 0.0
        self._fm_low_shelf = StereoBiquadDF2T(compute_lowshelf_coeffs(100.0, 0.0, 0.7071, self.sample_rate))
        self._fm_high_shelf = StereoBiquadDF2T(compute_highshelf_coeffs(10000.0, 0.0, 0.7071, self.sample_rate))

        # Fast per-block dynamic De-Esser (6.8 kHz), Harshness/Resonance Tamer (3.2 kHz),
        # and independent broad De-Harsh notch (8.2 kHz, Q=1.2) — zero shared filter state!
        self.fast_deess = True
        self._deess_hp = _StereoOnePoleLP(5000.0, self.sample_rate)
        self._deess_lp = _StereoOnePoleLP(9500.0, self.sample_rate)
        self._res_hp = _StereoOnePoleLP(3000.0, self.sample_rate)
        self._res_lp = _StereoOnePoleLP(5200.0, self.sample_rate)
        self._deharsh_hp = _StereoOnePoleLP(5500.0, self.sample_rate)
        self._deharsh_lp = _StereoOnePoleLP(11000.0, self.sample_rate)
        self._deess_env_db = 0.0
        self._res_env_db = 0.0
        self._deharsh_env_db = 0.0
        self.deess_gr_db = 0.0
        self.res_tamer_gr_db = 0.0
        self._deess_filter = StereoBiquadDF2T(compute_peaking_coeffs(6800.0, 0.0, 1.8, self.sample_rate))
        self._res_tamer_filter = StereoBiquadDF2T(compute_peaking_coeffs(3800.0, 0.0, 2.0, self.sample_rate))
        self._deharsh_filter = StereoBiquadDF2T(compute_peaking_coeffs(8500.0, 0.0, 1.1, self.sample_rate))

        # Target parameters
        self.compression_amount = 0.4
        self.night_mode = False
        self.boost_db = 0.0
        self.sib_cut_db = 0.0
        self.laptop_mode = False
        self._agc_gain_db = 0.0
        self._hiss_lp = _StereoOnePoleLP(16500.0, self.sample_rate)

        # Unused coeff reference for hardware export parity
        self._xover_coeffs_low = compute_lowpass_coeffs(220.0, 0.7071, self.sample_rate)
        self._xover_coeffs_high = compute_lowpass_coeffs(3200.0, 0.7071, self.sample_rate)

    def set_params(
        self,
        compression_amount: float,
        night_mode: bool,
        boost_db: float = 0.0,
        sib_cut_db: float = 0.0,
        dynamic_loudness: bool = True,
        fast_deess: bool = True,
        laptop_mode: bool = False,
    ) -> None:
        self.compression_amount = float(max(0.0, min(1.0, compression_amount)))
        self.night_mode = bool(night_mode)
        self.boost_db = float(max(0.0, min(18.0, boost_db)))
        self.sib_cut_db = float(max(0.0, min(8.0, sib_cut_db)))
        self.dynamic_loudness = bool(dynamic_loudness)
        self.fast_deess = bool(fast_deess)
        self.laptop_mode = bool(laptop_mode)

    @staticmethod
    def _max_intersample_peak(p0: float, p1: float, p2: float, p3: float) -> float:
        """4x Catmull-Rom cubic Hermite inter-sample peak check at t = 0.25, 0.50, 0.75."""
        m = abs(p1)
        a2 = abs(p2)
        if a2 > m:
            m = a2
        c0 = -0.5 * p0 + 1.5 * p1 - 1.5 * p2 + 0.5 * p3
        c1 = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3
        c2 = -0.5 * p0 + 0.5 * p2
        c3 = p1
        v = abs(((c0 * 0.25 + c1) * 0.25 + c2) * 0.25 + c3)
        if v > m:
            m = v
        v = abs(((c0 * 0.5 + c1) * 0.5 + c2) * 0.5 + c3)
        if v > m:
            m = v
        v = abs(((c0 * 0.75 + c1) * 0.75 + c2) * 0.75 + c3)
        if v > m:
            m = v
        return m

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

        # Gentle auto-scale (floor 0.78): keeps loud Tamil kuthu & rap FULL without canceling Boost
        rms_db = 20.0 * math.log10(max(self._rms_acc, 1e-6))
        crest_alpha = 1.0 - math.exp(-n_frames / (1.8 * self.sample_rate))
        self._crest_smooth_db += crest_alpha * (self.current_crest_db - self._crest_smooth_db)
        crest_scale = max(0.78, min(1.0, (self._crest_smooth_db - 0.5) / 7.5))
        loud_track_scale = max(0.78, min(1.0, (-2.0 - rms_db) / 10.0))
        self.boost_auto_scale = min(crest_scale, loud_track_scale)

        # Automatic quiet-melody upward AGC (strict -46 dBFS gate so silent gaps stay dead quiet)
        sense_db = self.lufs_i if self._kw_ms_i > 1e-9 else rms_db
        if self.night_mode and rms_db > -46.0:
            target_rms_db = -15.5
            desired_agc = max(0.0, min(10.0, target_rms_db - sense_db))
        else:
            desired_agc = 0.0
        coeff = 0.04 if desired_agc > self._agc_gain_db else 0.18
        self._agc_gain_db += coeff * (desired_agc - self._agc_gain_db)

        is_lap = self.laptop_mode
        boost_norm = self.boost_db / 18.0
        safe_boost_db = (
            boost_norm * 9.0 * self.boost_auto_scale
            if is_lap
            else boost_norm * 12.0 * self.boost_auto_scale
        )
        safe_agc_db = (
            min(2.5 if is_lap else 4.5, self._agc_gain_db) * self.boost_auto_scale
            if self.night_mode
            else 0.0
        )
        desired_boost_db = min(10.5 if is_lap else 14.0, safe_boost_db + safe_agc_db)
        boost_tau = 0.380 if desired_boost_db < self._eff_boost_db else 0.250
        boost_alpha = 1.0 - math.exp(-n_frames / (boost_tau * self.sample_rate))
        self._eff_boost_db += boost_alpha * (desired_boost_db - self._eff_boost_db)
        boost_lin = self._prev_boost_lin
        next_boost_lin = 10.0 ** (min(18.0, self._eff_boost_db) / 20.0)
        d_boost = (next_boost_lin - boost_lin) / n_frames

        # Fletcher-Munson dynamic equal-loudness contour (capped gently on Laptop to avoid rattle & squeak)
        if self.dynamic_loudness and rms_db > -44.0:
            fm_norm = max(0.0, min(1.0, (-14.0 - rms_db) / 26.0))
            target_low = (2.0 if is_lap else 6.0) * fm_norm
            target_high = (1.5 if is_lap else 4.0) * fm_norm
        else:
            target_low = 0.0
            target_high = 0.0
        next_low = self._fm_low_gain_db + 0.16 * (target_low - self._fm_low_gain_db)
        next_high = self._fm_high_gain_db + 0.16 * (target_high - self._fm_high_gain_db)
        if abs(next_low - self._fm_low_gain_db) > 0.08 or (next_low == 0.0 and self._fm_low_gain_db != 0.0):
            self._fm_low_gain_db = next_low
            self._fm_low_shelf.set_target(compute_lowshelf_coeffs(100.0, next_low, 0.7071, self.sample_rate))
        if abs(next_high - self._fm_high_gain_db) > 0.08 or (next_high == 0.0 and self._fm_high_gain_db != 0.0):
            self._fm_high_gain_db = next_high
            self._fm_high_shelf.set_target(compute_highshelf_coeffs(10000.0, next_high, 0.7071, self.sample_rate))
        self._fm_low_shelf.process_inplace(buf, n_frames)
        self._fm_high_shelf.process_inplace(buf, n_frames)

        # Fast per-block (~10.67 ms) sidechain sibilance, resonance & broad 5.5-11 kHz de-harsh detection
        if self.fast_deess:
            bb_sq = 0.0
            de_sq = 0.0
            res_sq = 0.0
            dh_sq = 0.0
            d_hp, d_lp = self._deess_hp, self._deess_lp
            r_hp, r_lp = self._res_hp, self._res_lp
            h_hp, h_lp = self._deharsh_hp, self._deharsh_lp
            for i in range(n_frames):
                bl, br = float(buf[i, 0]), float(buf[i, 1])
                bb_sq += 0.5 * (bl * bl + br * br)
                _, _, dh_l, dh_r = d_hp.split(bl, br)
                dl_s, dr_s, _, _ = d_lp.split(dh_l, dh_r)
                de_sq += 0.5 * (dl_s * dl_s + dr_s * dr_s)
                _, _, rh_l, rh_r = r_hp.split(bl, br)
                rl_s, rr_s, _, _ = r_lp.split(rh_l, rh_r)
                res_sq += 0.5 * (rl_s * rl_s + rr_s * rr_s)
                _, _, hh_l, hh_r = h_hp.split(bl, br)
                hl_s, hr_s, _, _ = h_lp.split(hh_l, hh_r)
                dh_sq += 0.5 * (hl_s * hl_s + hr_s * hr_s)

            bb_rms = math.sqrt(bb_sq / n_frames + 1e-12)
            bb_db = 20.0 * math.log10(max(bb_rms, 1e-6))
            loud_factor = max(0.0, min(1.0, (bb_db + 20.0) / 14.0))
            tgt_de = 0.0
            tgt_res = 0.0
            tgt_dh = 0.0
            if bb_db > -46.0:
                sib_ratio = math.sqrt(de_sq / n_frames + 1e-12) / (bb_rms + 1e-6)
                res_ratio = math.sqrt(res_sq / n_frames + 1e-12) / (bb_rms + 1e-6)
                dh_ratio = math.sqrt(dh_sq / n_frames + 1e-12) / (bb_rms + 1e-6)
                max_de = 5.5 if is_lap else 4.5
                max_res = 4.8 if is_lap else 3.5
                max_dh = 4.2 if is_lap else 3.2
                if sib_ratio > 0.28:
                    tgt_de = min(max_de, (sib_ratio - 0.28) * (13.0 + 4.0 * boost_norm))
                if bb_db > -40.0 and res_ratio > 0.32:
                    tgt_res = min(max_res, (res_ratio - 0.32) * (11.0 + 3.5 * boost_norm))
                if dh_ratio > 0.26:
                    tgt_dh = min(max_dh, (dh_ratio - 0.26) * (11.0 + 3.5 * boost_norm))
                if is_lap and loud_factor > 0.3:
                    tgt_res = max(tgt_res, loud_factor * (0.9 + 1.1 * boost_norm))
                    tgt_de = max(tgt_de, loud_factor * (0.8 + 1.0 * boost_norm))

            # Smooth optical ballistics (eliminates modulation squeaks & keeps clarity steady)
            de_coeff = 0.26 if tgt_de > self._deess_env_db else 0.11
            res_coeff = 0.22 if tgt_res > self._res_env_db else 0.10
            dh_coeff = 0.22 if tgt_dh > self._deharsh_env_db else 0.10
            self._deess_env_db += de_coeff * (tgt_de - self._deess_env_db)
            self._res_env_db += res_coeff * (tgt_res - self._res_env_db)
            self._deharsh_env_db += dh_coeff * (tgt_dh - self._deharsh_env_db)
            self._deess_filter.set_target(
                compute_peaking_coeffs(6800.0, -self._deess_env_db, 1.8, self.sample_rate)
            )
            self._res_tamer_filter.set_target(
                compute_peaking_coeffs(3800.0, -self._res_env_db, 2.0, self.sample_rate)
            )
            self._deharsh_filter.set_target(
                compute_peaking_coeffs(8500.0, -self._deharsh_env_db, 1.1, self.sample_rate)
            )
            self._deess_filter.process_inplace(buf, n_frames)
            self._res_tamer_filter.process_inplace(buf, n_frames)
            self._deharsh_filter.process_inplace(buf, n_frames)
            self.deess_gr_db = -max(self._deess_env_db, self._deharsh_env_db * 0.85)
            self.res_tamer_gr_db = -self._res_env_db
        else:
            self._deess_env_db = 0.0
            self._res_env_db = 0.0
            self._deharsh_env_db = 0.0
            self.deess_gr_db = 0.0
            self.res_tamer_gr_db = 0.0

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

        # Keep hiss low-pass silky & open so clarity shines through loud kuthu, rap & melody
        if is_lap:
            hiss_fc = max(13200.0, min(16000.0, 16000.0 - 2200.0 * boost_norm - 160.0 * min(2.5, self.sib_cut_db)))
        else:
            hiss_fc = max(15200.0, min(18500.0, 18500.0 - 2600.0 * boost_norm - 160.0 * min(2.5, self.sib_cut_db)))
        hw = 2.0 * math.pi * hiss_fc / self.sample_rate
        hiss_lp = self._hiss_lp
        hiss_lp.alpha = hw / (hw + 1.0)

        split_l = self._split_low
        split_h = self._split_high
        e0, e1, e2 = self._env
        g0, g1, g2 = self._gain
        lim_g = self._lim_gain
        lim_buf_l = self._lim_buf_l
        lim_buf_r = self._lim_buf_r
        lim_req_ring = self._lim_req_ring
        lim_len = self._lim_delay_len
        wp = self._lim_wp
        min_req = self._lim_min_req
        min_age = self._lim_min_age
        p0_l, p1_l, p2_l, p3_l = self._p0_l, self._p1_l, self._p2_l, self._p3_l
        p0_r, p1_r, p2_r, p3_r = self._p0_r, self._p1_r, self._p2_r, self._p3_r
        max_isp = self._max_intersample_peak

        micro_th = ceiling * 0.96
        micro_span = max(1e-6, ceiling - micro_th)
        dc_r = self._dc_r
        dc_x1_l, dc_y1_l = self._dc_x1_l, self._dc_y1_l
        dc_x1_r, dc_y1_r = self._dc_x1_r, self._dc_y1_r

        kw_hs = self._kw_hs
        kw_hs_b0, kw_hs_b1, kw_hs_b2, kw_hs_a1, kw_hs_a2 = kw_hs.b0, kw_hs.b1, kw_hs.b2, kw_hs.a1, kw_hs.a2
        kw_hs_z1l, kw_hs_z2l, kw_hs_z1r, kw_hs_z2r = kw_hs.z1_l, kw_hs.z2_l, kw_hs.z1_r, kw_hs.z2_r
        kw_hp = self._kw_hp
        kw_hp_b0, kw_hp_b1, kw_hp_b2, kw_hp_a1, kw_hp_a2 = kw_hp.b0, kw_hp.b1, kw_hp.b2, kw_hp.a1, kw_hp.a2
        kw_hp_z1l, kw_hp_z2l, kw_hp_z1r, kw_hp_z2r = kw_hp.z1_l, kw_hp.z2_l, kw_hp.z1_r, kw_hp.z2_r
        kw_sum_sq = 0.0

        for i in range(n_frames):
            raw_l = float(buf[i, 0])
            raw_r = float(buf[i, 1])

            # ITU-R BS.1770 K-weighted sidechain sensing (strictly read-only, zero audio alteration)
            kw1_l = kw_hs_b0 * raw_l + kw_hs_z1l
            kw_hs_z1l = kw_hs_b1 * raw_l - kw_hs_a1 * kw1_l + kw_hs_z2l
            kw_hs_z2l = kw_hs_b2 * raw_l - kw_hs_a2 * kw1_l
            kw2_l = kw_hp_b0 * kw1_l + kw_hp_z1l
            kw_hp_z1l = kw_hp_b1 * kw1_l - kw_hp_a1 * kw2_l + kw_hp_z2l
            kw_hp_z2l = kw_hp_b2 * kw1_l - kw_hp_a2 * kw2_l

            kw1_r = kw_hs_b0 * raw_r + kw_hs_z1r
            kw_hs_z1r = kw_hs_b1 * raw_r - kw_hs_a1 * kw1_r + kw_hs_z2r
            kw_hs_z2r = kw_hs_b2 * raw_r - kw_hs_a2 * kw1_r
            kw2_r = kw_hp_b0 * kw1_r + kw_hp_z1r
            kw_hp_z1r = kw_hp_b1 * kw1_r - kw_hp_a1 * kw2_r + kw_hp_z2r
            kw_hp_z2r = kw_hp_b2 * kw1_r - kw_hp_a2 * kw2_r
            kw_sum_sq += 0.5 * (kw2_l * kw2_l + kw2_r * kw2_r)

            xl, xr, _, _ = hiss_lp.split(raw_l, raw_r)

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

            # Per-sample linear ramp for click-free asymmetric crest-scaled loudness boost
            boost_lin += d_boost
            yl = (ll * g0 * makeups[0] + ml * g1 * makeups[1] + hl * g2 * makeups[2]) * boost_lin
            yr = (lr * g0 * makeups[0] + mr * g1 * makeups[1] + hr * g2 * makeups[2]) * boost_lin

            # Read stereo-linked delayed sample exiting 3 ms lookahead ring buffer
            dl = lim_buf_l[wp]
            dr = lim_buf_r[wp]
            lim_buf_l[wp] = yl
            lim_buf_r[wp] = yr

            # Advance 4-tap Catmull-Rom cubic Hermite history & detect 4x inter-sample peak
            p0_l, p1_l, p2_l, p3_l = p1_l, p2_l, p3_l, yl
            p0_r, p1_r, p2_r, p3_r = p1_r, p2_r, p3_r, yr
            tp_l = max_isp(p0_l, p1_l, p2_l, p3_l)
            tp_r = max_isp(p0_r, p1_r, p2_r, p3_r)
            out_tp = tp_l if tp_l > tp_r else tp_r

            if out_tp > ceiling:
                req_g = ceiling / out_tp
            elif out_tp > knee_start:
                ratio_over = (out_tp - knee_start) / max(1e-6, ceiling - knee_start)
                target_pk = knee_start + (ceiling - knee_start) * (ratio_over - 0.15 * ratio_over * ratio_over)
                req_g = min(1.0, target_pk / out_tp)
            else:
                req_g = 1.0

            lim_req_ring[wp] = req_g
            if req_g <= min_req:
                min_req = req_g
                min_age = 0
            else:
                min_age += 1
                if min_age >= lim_len:
                    m = 1.0
                    age = 0
                    for k in range(lim_len):
                        idx = wp + 1 + k
                        if idx >= lim_len:
                            idx -= lim_len
                        gv = lim_req_ring[idx]
                        if gv <= m:
                            m = gv
                            age = lim_len - 1 - k
                    min_req = m
                    min_age = age

            if min_req < lim_g:
                lim_g = lim_att * lim_g + (1.0 - lim_att) * min_req
            else:
                lim_g = lim_rel * lim_g + (1.0 - lim_rel) * min_req

            # Anti-pump minimum envelope: instant safe ceiling or slower 150 ms recovery
            eff_g = lim_g if lim_g < min_req else min_req
            if eff_g < min_lim_g:
                min_lim_g = eff_g

            dl *= eff_g
            dr *= eff_g

            # Final 20 Hz 1-pole DC blocker (kills subsonic offset buzz/pops)
            dy_l = dl - dc_x1_l + dc_r * dc_y1_l
            dc_x1_l = dl
            dc_y1_l = dy_l
            dy_r = dr - dc_x1_r + dc_r * dc_y1_r
            dc_x1_r = dr
            dc_y1_r = dy_r

            # Transparent top-sliver soft-tanh micro-ceiling (0.96*ceiling -> ceiling)
            # Leaves 96% of waveform bit-for-bit untouched while eliminating hard-clip edges!
            a_l = dy_l if dy_l >= 0.0 else -dy_l
            if a_l <= micro_th:
                dl = dy_l
            else:
                s_l = micro_th + micro_span * math.tanh((a_l - micro_th) / micro_span)
                dl = s_l if dy_l > 0.0 else -s_l

            a_r = dy_r if dy_r >= 0.0 else -dy_r
            if a_r <= micro_th:
                dr = dy_r
            else:
                s_r = micro_th + micro_span * math.tanh((a_r - micro_th) / micro_span)
                dr = s_r if dy_r > 0.0 else -s_r

            buf[i, 0] = dl
            buf[i, 1] = dr

            wp += 1
            if wp >= lim_len:
                wp = 0

        self._env = [e0, e1, e2]
        self._gain = [g0, g1, g2]
        self._lim_gain = lim_g
        self._lim_wp = wp
        self._lim_min_req = min_req
        self._lim_min_age = min_age
        self._p0_l, self._p1_l, self._p2_l, self._p3_l = p0_l, p1_l, p2_l, p3_l
        self._p0_r, self._p1_r, self._p2_r, self._p3_r = p0_r, p1_r, p2_r, p3_r
        self._dc_x1_l, self._dc_y1_l = dc_x1_l, dc_y1_l
        self._dc_x1_r, self._dc_y1_r = dc_x1_r, dc_y1_r
        self._prev_boost_lin = next_boost_lin
        kw_hs.z1_l, kw_hs.z2_l, kw_hs.z1_r, kw_hs.z2_r = kw_hs_z1l, kw_hs_z2l, kw_hs_z1r, kw_hs_z2r
        kw_hp.z1_l, kw_hp.z2_l, kw_hp.z1_r, kw_hp.z2_r = kw_hp_z1l, kw_hp_z2l, kw_hp_z1r, kw_hp_z2r

        kw_ms = kw_sum_sq / n_frames
        kw_alpha = 1.0 - math.exp(-n_frames / (0.400 * self.sample_rate))
        self._kw_ms_i += kw_alpha * (kw_ms - self._kw_ms_i)
        self.lufs_i = -0.691 + 10.0 * math.log10(max(self._kw_ms_i, 1e-12))

        rms = math.sqrt(sum_sq / n_frames + 1e-12)
        self._rms_acc = 0.85 * self._rms_acc + 0.15 * rms
        self._peak_acc = 0.80 * self._peak_acc + 0.20 * max(block_peak, 1e-6)
        self.current_crest_db = 20.0 * math.log10(max(1e-6, self._peak_acc / max(1e-6, self._rms_acc)))
        self.current_gr_db = 20.0 * math.log10(max(1e-4, min_comp_g))
        self.limiter_gr_db = 20.0 * math.log10(max(1e-4, min_lim_g))
