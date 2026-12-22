"""
Stereo 10-band Parametric EQ + 35 Hz Subsonic Protection HPF.

Implemented in Direct-Form II Transposed (DF2T) with stateful delay lines
(z1, z2) across blocks and linear per-block coefficient interpolation to
prevent clicks/pops during continuous AI profile morphing.

Fixed-Point FPGA Reference:
  - Internal coefficients map cleanly to signed Q2.30 (int32, [-2.0, +2.0)).
  - Difference equations:
        y[n]  = b0 * x[n] + z1
        z1    = b1 * x[n] - a1 * y[n] + z2
        z2    = b2 * x[n] - a2 * y[n]
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple
import numpy as np

from config import (
    EQ_BANDS_HZ,
    EQ_DEFAULT_Q,
    FIXED_POINT_COEFF_FRAC_BITS,
    HPF_CUTOFF_HZ,
    HPF_Q,
    OUTPUT_PROFILES,
    SAMPLE_RATE,
)


def compute_peaking_coeffs(
    freq_hz: float, gain_db: float, q: float, sample_rate: float = SAMPLE_RATE
) -> Tuple[float, float, float, float, float]:
    """RBJ Audio EQ Cookbook peaking filter normalized by a0."""
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / sample_rate
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * q)

    b0 = 1.0 + alpha * A
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * A
    a0 = 1.0 + alpha / A
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / A

    inv_a0 = 1.0 / a0
    return (b0 * inv_a0, b1 * inv_a0, b2 * inv_a0, a1 * inv_a0, a2 * inv_a0)


def compute_highpass_coeffs(
    freq_hz: float, q: float = HPF_Q, sample_rate: float = SAMPLE_RATE
) -> Tuple[float, float, float, float, float]:
    """RBJ Audio EQ Cookbook 2nd-order Butterworth high-pass filter."""
    w0 = 2.0 * math.pi * freq_hz / sample_rate
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * q)

    b0 = (1.0 + cos_w0) * 0.5
    b1 = -(1.0 + cos_w0)
    b2 = (1.0 + cos_w0) * 0.5
    a0 = 1.0 + alpha
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha

    inv_a0 = 1.0 / a0
    return (b0 * inv_a0, b1 * inv_a0, b2 * inv_a0, a1 * inv_a0, a2 * inv_a0)


def compute_lowpass_coeffs(
    freq_hz: float, q: float = HPF_Q, sample_rate: float = SAMPLE_RATE
) -> Tuple[float, float, float, float, float]:
    """RBJ Audio EQ Cookbook 2nd-order Butterworth low-pass filter."""
    w0 = 2.0 * math.pi * freq_hz / sample_rate
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * q)

    b0 = (1.0 - cos_w0) * 0.5
    b1 = 1.0 - cos_w0
    b2 = (1.0 - cos_w0) * 0.5
    a0 = 1.0 + alpha
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha

    inv_a0 = 1.0 / a0
    return (b0 * inv_a0, b1 * inv_a0, b2 * inv_a0, a1 * inv_a0, a2 * inv_a0)


def compute_lowshelf_coeffs(
    freq_hz: float, gain_db: float, q: float = HPF_Q, sample_rate: float = SAMPLE_RATE
) -> Tuple[float, float, float, float, float]:
    """RBJ Audio EQ Cookbook low-shelf filter normalized by a0."""
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / sample_rate
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * q)
    two_sqrt_a_alpha = 2.0 * math.sqrt(A) * alpha

    b0 = A * ((A + 1.0) - (A - 1.0) * cos_w0 + two_sqrt_a_alpha)
    b1 = 2.0 * A * ((A - 1.0) - (A + 1.0) * cos_w0)
    b2 = A * ((A + 1.0) - (A - 1.0) * cos_w0 - two_sqrt_a_alpha)
    a0 = (A + 1.0) + (A - 1.0) * cos_w0 + two_sqrt_a_alpha
    a1 = -2.0 * ((A - 1.0) + (A + 1.0) * cos_w0)
    a2 = (A + 1.0) + (A - 1.0) * cos_w0 - two_sqrt_a_alpha

    inv_a0 = 1.0 / a0
    return (b0 * inv_a0, b1 * inv_a0, b2 * inv_a0, a1 * inv_a0, a2 * inv_a0)


def compute_highshelf_coeffs(
    freq_hz: float, gain_db: float, q: float = HPF_Q, sample_rate: float = SAMPLE_RATE
) -> Tuple[float, float, float, float, float]:
    """RBJ Audio EQ Cookbook high-shelf filter normalized by a0."""
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * freq_hz / sample_rate
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * q)
    two_sqrt_a_alpha = 2.0 * math.sqrt(A) * alpha

    b0 = A * ((A + 1.0) + (A - 1.0) * cos_w0 + two_sqrt_a_alpha)
    b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cos_w0)
    b2 = A * ((A + 1.0) + (A - 1.0) * cos_w0 - two_sqrt_a_alpha)
    a0 = (A + 1.0) - (A - 1.0) * cos_w0 + two_sqrt_a_alpha
    a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cos_w0)
    a2 = (A + 1.0) - (A - 1.0) * cos_w0 - two_sqrt_a_alpha

    inv_a0 = 1.0 / a0
    return (b0 * inv_a0, b1 * inv_a0, b2 * inv_a0, a1 * inv_a0, a2 * inv_a0)


def to_q_format(value: float, frac_bits: int = FIXED_POINT_COEFF_FRAC_BITS) -> int:
    """Quantize a floating-point coefficient to signed 32-bit Q(31-frac).frac."""
    scale = 1 << frac_bits
    q_val = int(round(value * scale))
    return max(-(1 << 31), min((1 << 31) - 1, q_val))


class StereoBiquadDF2T:
    """
    Single stereo Direct-Form II Transposed biquad stage with zero-allocation
    per-block coefficient ramping.
    """

    def __init__(self, coeffs: Tuple[float, float, float, float, float]) -> None:
        self.b0, self.b1, self.b2, self.a1, self.a2 = coeffs
        self.target_b0, self.target_b1, self.target_b2, self.target_a1, self.target_a2 = coeffs
        # Persistent stereo state registers (z1[0]=L, z1[1]=R)
        self.z1_l = 0.0
        self.z2_l = 0.0
        self.z1_r = 0.0
        self.z2_r = 0.0

    def set_target(self, coeffs: Tuple[float, float, float, float, float]) -> None:
        self.target_b0, self.target_b1, self.target_b2, self.target_a1, self.target_a2 = coeffs

    def reset_state(self) -> None:
        self.z1_l = self.z2_l = self.z1_r = self.z2_r = 0.0

    def process_inplace(self, buf: np.ndarray, n_frames: int) -> None:
        """
        Process stereo buffer buf[:n_frames, :2] in place with zero allocations.
        Linearly interpolates filter coefficients from current -> target over n_frames.
        """
        if n_frames <= 0:
            return

        inv_n = 1.0 / n_frames
        b0, b1, b2, a1, a2 = self.b0, self.b1, self.b2, self.a1, self.a2
        db0 = (self.target_b0 - b0) * inv_n
        db1 = (self.target_b1 - b1) * inv_n
        db2 = (self.target_b2 - b2) * inv_n
        da1 = (self.target_a1 - a1) * inv_n
        da2 = (self.target_a2 - a2) * inv_n

        z1_l, z2_l = self.z1_l, self.z2_l
        z1_r, z2_r = self.z1_r, self.z2_r

        # Tight scalar loop mirrors FPGA pipeline sample-by-sample scheduling
        if abs(db0) + abs(db1) + abs(db2) + abs(da1) + abs(da2) < 1e-12:
            for i in range(n_frames):
                xl = float(buf[i, 0])
                yl = b0 * xl + z1_l
                z1_l = b1 * xl - a1 * yl + z2_l
                z2_l = b2 * xl - a2 * yl
                buf[i, 0] = yl

                xr = float(buf[i, 1])
                yr = b0 * xr + z1_r
                z1_r = b1 * xr - a1 * yr + z2_r
                z2_r = b2 * xr - a2 * yr
                buf[i, 1] = yr
        else:
            for i in range(n_frames):
                b0 += db0
                b1 += db1
                b2 += db2
                a1 += da1
                a2 += da2

                xl = float(buf[i, 0])
                yl = b0 * xl + z1_l
                z1_l = b1 * xl - a1 * yl + z2_l
                z2_l = b2 * xl - a2 * yl
                buf[i, 0] = yl

                xr = float(buf[i, 1])
                yr = b0 * xr + z1_r
                z1_r = b1 * xr - a1 * yr + z2_r
                z2_r = b2 * xr - a2 * yr
                buf[i, 1] = yr

        self.b0, self.b1, self.b2, self.a1, self.a2 = (
            self.target_b0,
            self.target_b1,
            self.target_b2,
            self.target_a1,
            self.target_a2,
        )
        self.z1_l, self.z2_l = z1_l, z2_l
        self.z1_r, self.z2_r = z1_r, z2_r

    def export_q_coeffs(self) -> Dict[str, int]:
        return {
            "b0_q2_30": to_q_format(self.target_b0),
            "b1_q2_30": to_q_format(self.target_b1),
            "b2_q2_30": to_q_format(self.target_b2),
            "a1_q2_30": to_q_format(self.target_a1),
            "a2_q2_30": to_q_format(self.target_a2),
        }


class TenBandParametricEQ:
    """
    35 Hz Subsonic Protection HPF + 10-band DF2T Stereo Parametric EQ.
    """

    def __init__(
        self,
        sample_rate: float = SAMPLE_RATE,
        bands_hz: Sequence[float] = EQ_BANDS_HZ,
        q: float = EQ_DEFAULT_Q,
    ) -> None:
        self.sample_rate = float(sample_rate)
        self.bands_hz = tuple(bands_hz)
        self.q = float(q)
        self.current_gains_db = np.zeros(len(self.bands_hz), dtype=np.float32)

        # Stage 0: Subsonic protection HPF at 35 Hz
        self.subsonic_hpf = StereoBiquadDF2T(
            compute_highpass_coeffs(HPF_CUTOFF_HZ, HPF_Q, self.sample_rate)
        )
        # Stages 1..10: ISO 10-band EQ (31 Hz lowshelf, 62-8k peaking, 16 kHz highshelf)
        self.bands: List[StereoBiquadDF2T] = []
        for idx, fc in enumerate(self.bands_hz):
            if idx == 0:
                c = compute_lowshelf_coeffs(fc, 0.0, 0.71, self.sample_rate)
            elif idx == len(self.bands_hz) - 1:
                c = compute_highshelf_coeffs(fc, 0.0, 0.71, self.sample_rate)
            else:
                c = compute_peaking_coeffs(fc, 0.0, self.q, self.sample_rate)
            self.bands.append(StereoBiquadDF2T(c))
        # Stages 11..13: Output-specific speaker/headphone compensation trims
        self.output_profile = "speakers"
        default_comp = OUTPUT_PROFILES["speakers"]["comp_filters"]
        self.out_comp_stages: List[StereoBiquadDF2T] = [
            StereoBiquadDF2T(compute_peaking_coeffs(fc, g, q, self.sample_rate))
            for fc, q, g in default_comp  # type: ignore[misc]
        ]

    def set_output_profile(self, profile_key: str) -> None:
        """Switch HPF cutoff & 3-band output compensation (laptop / headphones / speakers)."""
        if profile_key not in OUTPUT_PROFILES or profile_key == self.output_profile:
            return
        self.output_profile = profile_key
        cfg = OUTPUT_PROFILES[profile_key]
        hpf_hz = float(cfg["hpf_hz"])  # type: ignore[arg-type]
        self.subsonic_hpf.set_target(compute_highpass_coeffs(hpf_hz, HPF_Q, self.sample_rate))
        for stage, (fc, q, g) in zip(self.out_comp_stages, cfg["comp_filters"]):  # type: ignore[arg-type]
            stage.set_target(compute_peaking_coeffs(float(fc), float(g), float(q), self.sample_rate))

    def set_gains_db(self, gains_db: Sequence[float]) -> None:
        """Update target EQ gains (in dB); smoothly ramped inside next block."""
        for idx, fc in enumerate(self.bands_hz):
            g = float(max(-15.0, min(15.0, gains_db[idx])))
            if abs(g - float(self.current_gains_db[idx])) > 1e-4:
                self.current_gains_db[idx] = g
                if idx == 0:
                    c = compute_lowshelf_coeffs(fc, g, 0.71, self.sample_rate)
                elif idx == len(self.bands_hz) - 1:
                    c = compute_highshelf_coeffs(fc, g, 0.71, self.sample_rate)
                else:
                    c = compute_peaking_coeffs(fc, g, self.q, self.sample_rate)
                self.bands[idx].set_target(c)

    def process_inplace(self, buf: np.ndarray, n_frames: int) -> None:
        """Zero-allocation DF2T cascade: HPF -> 10 parametric bands -> output compensation."""
        self.subsonic_hpf.process_inplace(buf, n_frames)
        for band in self.bands:
            band.process_inplace(buf, n_frames)
        for stage in self.out_comp_stages:
            stage.process_inplace(buf, n_frames)

    def export_fpga_table(self) -> List[Dict[str, object]]:
        """Export all SOS coefficients quantized in Q2.30 format for Verilog ROMs."""
        rows: List[Dict[str, object]] = [
            {"stage": "HPF_35Hz", "freq_hz": HPF_CUTOFF_HZ, **self.subsonic_hpf.export_q_coeffs()}
        ]
        for fc, stage in zip(self.bands_hz, self.bands):
            rows.append({"stage": f"EQ_{int(fc)}Hz", "freq_hz": fc, **stage.export_q_coeffs()})
        return rows
