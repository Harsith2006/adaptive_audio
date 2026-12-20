"""
Automated Self-Test & Real-Time Budget Benchmark for Adaptive Audio Engine.

Verifies:
  1. All 6 EQ profiles load and filter cleanly without NaNs/Infs.
  2. Harmonic bass synthesizer injects audible 100-220 Hz energy from a 55 Hz tone.
  3. True-Peak Limiter strictly enforces <= -0.5 dBFS ceiling (<= 0.94407 linear).
  4. AI classifier probability-weighted continuous blend sums to 1.0.
  5. Per-block execution time targets <2 ms per 512-sample block at 48 kHz.
"""

from __future__ import annotations

import math
import time
import numpy as np

from ai.classifier import AudioClassifierWorker, LockFreeStereoRingBuffer, blend_profiles
from config import BLOCK_SIZE, LIMITER_CEILING_LINEAR, PROFILES, SAMPLE_RATE
from dsp.bass_enhancer import HarmonicBassEnhancer
from dsp.biquad import TenBandParametricEQ
from dsp.dynamics import DynamicsProcessor
from dsp.spatializer import Spatializer


def make_test_tone(freqs: list[tuple[float, float]], duration_sec: float = 1.6) -> np.ndarray:
    n = int(SAMPLE_RATE * duration_sec)
    t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
    left = np.zeros(n, dtype=np.float32)
    right = np.zeros(n, dtype=np.float32)
    for freq, amp in freqs:
        left += amp * np.sin(2.0 * math.pi * freq * t)
        right += amp * np.sin(2.0 * math.pi * freq * t + 0.35)
    return np.stack([left, right], axis=1)


def main() -> None:
    print("=" * 72)
    print("ADAPTIVE AUDIO ENGINE - SELF-TEST & BENCHMARK (48 kHz / 512 samples)")
    print("=" * 72)

    eq = TenBandParametricEQ(SAMPLE_RATE)
    bass = HarmonicBassEnhancer(SAMPLE_RATE, BLOCK_SIZE)
    spatial = Spatializer(SAMPLE_RATE)
    dynamics = DynamicsProcessor(SAMPLE_RATE)

    # 1. Profile sweep & NaN check
    sig = make_test_tone([(55.0, 0.35), (440.0, 0.18), (2200.0, 0.15), (9000.0, 0.12)], 0.5)
    for prof in PROFILES:
        eq.set_gains_db(prof.eq_gains_db)
        buf = sig[:BLOCK_SIZE].copy()
        eq.process_inplace(buf, BLOCK_SIZE)
        assert np.all(np.isfinite(buf)), f"Non-finite output for profile {prof.name}"
    print(f"[PASS] All {len(PROFILES)} EQ profiles verified finite & stable.")

    # 2. Harmonic Bass Synthesis test (55 Hz sine -> energy in 100-220 Hz)
    sub_only = make_test_tone([(55.0, 0.5)], 0.3)
    bass.set_amount(0.85)
    out_sub = sub_only.copy()
    for start in range(0, len(out_sub) - BLOCK_SIZE + 1, BLOCK_SIZE):
        bass.process_inplace(out_sub[start : start + BLOCK_SIZE], BLOCK_SIZE)
    freqs = np.fft.rfftfreq(len(out_sub), 1.0 / SAMPLE_RATE)
    harm_mask = (freqs >= 100.0) & (freqs <= 220.0)
    pre_h = float(np.sum(np.abs(np.fft.rfft(sub_only[:, 0]))[harm_mask]))
    post_h = float(np.sum(np.abs(np.fft.rfft(out_sub[:, 0]))[harm_mask]))
    assert post_h > pre_h * 1.5, "Harmonic bass synthesizer did not generate 100-220 Hz overtones"
    print(f"[PASS] Harmonic Bass Synthesizer: 100-220 Hz energy {pre_h:.1f} -> {post_h:.1f}")

    # 3. Limiter -0.5 dBFS ceiling verification (hot +6 dBFS input)
    hot = make_test_tone([(120.0, 1.4), (1000.0, 1.2)], 0.1)
    dynamics.set_params(0.7, night_mode=False)
    for start in range(0, len(hot) - BLOCK_SIZE + 1, BLOCK_SIZE):
        dynamics.process_inplace(hot[start : start + BLOCK_SIZE], BLOCK_SIZE)
    max_peak = float(np.max(np.abs(hot)))
    assert max_peak <= LIMITER_CEILING_LINEAR + 1e-5, f"Limiter exceeded ceiling: {max_peak}"
    print(f"[PASS] True-Peak Limiter ceiling: peak={max_peak:.5f} <= {LIMITER_CEILING_LINEAR:.5f} (-0.5 dBFS)")

    # 4. AI Classifier & Continuous Blend test
    ring = LockFreeStereoRingBuffer()
    worker = AudioClassifierWorker(ring, SAMPLE_RATE)
    edm_sig = make_test_tone([(48.0, 0.45), (96.0, 0.3), (8500.0, 0.2)], 1.6)
    for start in range(0, len(edm_sig) - BLOCK_SIZE + 1, BLOCK_SIZE):
        ring.push_block(edm_sig[start : start + BLOCK_SIZE], BLOCK_SIZE)
    result = worker.analyze_once()
    assert abs(float(np.sum(result.probabilities)) - 1.0) < 1e-4
    print(f"[PASS] AI Classifier blend sum=1.000 | Top profile: {PROFILES[result.dominant_index].name}")

    # 5. Per-block timing benchmark (200 blocks of 512 samples)
    bench_buf = sig[:BLOCK_SIZE].copy()
    blended = blend_profiles(result.probabilities)
    eq.set_gains_db(blended.eq_gains_db)
    bass.set_amount(0.6)
    spatial.set_params(0.6, 0.5, True)
    dynamics.set_params(0.5, False)

    t0 = time.perf_counter()
    iters = 200
    for _ in range(iters):
        eq.process_inplace(bench_buf, BLOCK_SIZE)
        bass.process_inplace(bench_buf, BLOCK_SIZE)
        spatial.process_inplace(bench_buf, BLOCK_SIZE)
        dynamics.process_inplace(bench_buf, BLOCK_SIZE)
    avg_ms = ((time.perf_counter() - t0) * 1000.0) / iters
    status = "PASS" if avg_ms < 2.0 else "WARN"
    print(f"[{status}] Golden-Ref DF2T Block Time: {avg_ms:.3f} ms / 512 samples (budget: 10.67 ms, target <2.0 ms)")
    print("=" * 72)


if __name__ == "__main__":
    main()
