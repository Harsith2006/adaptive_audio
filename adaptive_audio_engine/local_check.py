"""
Pre-Setup Local Audio Check & A/B Listening Tool (Zero VB-Cable Required).

Run BEFORE setting up VB-Cable or the full Windows dashboard to:
  1. Verify every upgraded DSP stage runs cleanly on your PC with zero clipping.
  2. Hear the BEFORE vs AFTER difference right on your speakers/headphones.

Usage:
  python local_check.py                     # Uses built-in 6-sec musical test track
  python local_check.py path/to/song.wav    # Tests your own WAV file
  python local_check.py --boost 12 --output laptop --play

Only requires numpy (uses Python's built-in 'wave' module; sounddevice is
optional and only used if you pass --play).
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Tuple

import numpy as np

# Ensure local modules import cleanly when run from any directory
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from ai.classifier import blend_profiles
from config import (
    BLOCK_SIZE,
    LIMITER_CEILING_DBFS,
    LIMITER_CEILING_LINEAR,
    OUTPUT_PROFILES,
    SAMPLE_RATE,
)
from dsp.bass_enhancer import HarmonicBassEnhancer
from dsp.biquad import TenBandParametricEQ
from dsp.dynamics import DynamicsProcessor
from dsp.spatializer import Spatializer


def read_wav_stereo_float32(path: Path, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Read 16-bit, 24-bit, or 32-bit PCM WAV using Python stdlib only."""
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sw == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        signed = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
        data = signed.astype(np.float32) / 8388608.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV bit depth ({sw * 8}-bit). Export as 16-bit or 24-bit PCM WAV.")

    data = data.reshape(-1, ch)
    if ch == 1:
        stereo = np.repeat(data, 2, axis=1)
    else:
        stereo = data[:, :2].copy()

    if sr != target_sr and len(stereo) > 1:
        new_len = int(round(len(stereo) * target_sr / sr))
        old_x = np.linspace(0.0, 1.0, len(stereo), dtype=np.float64)
        new_x = np.linspace(0.0, 1.0, new_len, dtype=np.float64)
        left = np.interp(new_x, old_x, stereo[:, 0]).astype(np.float32)
        right = np.interp(new_x, old_x, stereo[:, 1]).astype(np.float32)
        stereo = np.stack([left, right], axis=1)

    return np.ascontiguousarray(np.clip(stereo, -1.0, 1.0), dtype=np.float32)


def read_audio_stereo_float32(path: Path, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    Read WAV, MP3, FLAC, OGG, M4A, or AAC as float32 stereo at target_sr.
    WAV uses Python stdlib directly; MP3/other formats try miniaudio -> soundfile -> ffmpeg.
    """
    ext = path.suffix.lower()
    if ext == ".wav":
        return read_wav_stereo_float32(path, target_sr)

    errors: list[str] = []

    # 1) miniaudio (lightweight single-wheel decoder for MP3, FLAC, WAV)
    try:
        import miniaudio  # type: ignore

        decoded = miniaudio.decode_file(
            str(path),
            output_format=miniaudio.SampleFormat.FLOAT32,
            nchannels=2,
            sample_rate=int(target_sr),
        )
        stereo = np.frombuffer(decoded.samples, dtype=np.float32).reshape(-1, 2).copy()
        if len(stereo) >= 1024:
            return np.ascontiguousarray(np.clip(stereo, -1.0, 1.0), dtype=np.float32)
    except Exception as exc:
        errors.append(f"miniaudio: {exc}")

    # 2) soundfile (FLAC, OGG, MP3 on libsndfile >= 1.1)
    try:
        import soundfile as sf  # type: ignore

        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        stereo = data[:, :2].copy() if data.shape[1] >= 2 else np.repeat(data[:, :1], 2, axis=1)
        if sr != target_sr and len(stereo) > 1:
            new_len = int(round(len(stereo) * target_sr / sr))
            old_x = np.linspace(0.0, 1.0, len(stereo), dtype=np.float64)
            new_x = np.linspace(0.0, 1.0, new_len, dtype=np.float64)
            left = np.interp(new_x, old_x, stereo[:, 0]).astype(np.float32)
            right = np.interp(new_x, old_x, stereo[:, 1]).astype(np.float32)
            stereo = np.stack([left, right], axis=1)
        if len(stereo) >= 1024:
            return np.ascontiguousarray(np.clip(stereo, -1.0, 1.0), dtype=np.float32)
    except Exception as exc:
        errors.append(f"soundfile: {exc}")

    # 3) ffmpeg on PATH (decodes MP3, M4A, AAC, OGG, WMA, etc.)
    if shutil.which("ffmpeg"):
        try:
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    str(path),
                    "-f",
                    "f32le",
                    "-acodec",
                    "pcm_f32le",
                    "-ac",
                    "2",
                    "-ar",
                    str(int(target_sr)),
                    "pipe:1",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
            )
            stereo = np.frombuffer(proc.stdout, dtype=np.float32).reshape(-1, 2).copy()
            if len(stereo) >= 1024:
                return np.ascontiguousarray(np.clip(stereo, -1.0, 1.0), dtype=np.float32)
        except Exception as exc:
            errors.append(f"ffmpeg: {exc}")

    raise RuntimeError(
        f"Cannot decode '{path.name}' ({ext}).\n"
        "To load MP3 / FLAC files, run:\n"
        "  pip install miniaudio\n\n"
        + "\n".join(errors)
    )


def write_wav_stereo_int16(path: Path, stereo: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    """Write float32 stereo [-1, 1] buffer as 16-bit PCM WAV using stdlib only."""
    pcm = np.clip(stereo, -1.0, 1.0)
    pcm_i16 = (pcm * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm_i16.tobytes())


def generate_demo_track(duration_sec: float = 6.0, sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    Generate a pleasant 6-second stereo musical demo with quiet -> full dynamics:
      0-2s: Soft warm chord (Am7) — shows clean quiet lift
      2-4s: Rich chord (Fmaj7) + gentle punchy kick — shows bass & limiter safety
      4-6s: Bright chord (Cmaj7) + light melody chime — shows clarity & stereo width
    """
    n = int(sr * duration_sec)
    t = np.arange(n, dtype=np.float32) / sr
    left = np.zeros(n, dtype=np.float32)
    right = np.zeros(n, dtype=np.float32)

    chords = [
        (0.0, 2.0, [220.0, 261.63, 329.63, 392.0], 0.14),   # Quiet Am7
        (2.0, 4.0, [174.61, 220.0, 261.63, 329.63], 0.24),  # Fuller Fmaj7
        (4.0, 6.0, [196.0, 246.94, 293.66, 392.0], 0.20),   # Bright G/C shimmer
    ]
    pans = [0.0, -0.45, 0.35, 0.65]
    for start, end, freqs, amp in chords:
        mask = (t >= start) & (t < end)
        seg_t = t[mask] - start
        env = np.minimum(1.0, seg_t / 0.12) * np.exp(-seg_t * 0.65)
        for idx, f in enumerate(freqs):
            tone = (amp / len(freqs)) * (
                np.sin(2.0 * math.pi * f * seg_t)
                + 0.18 * np.sin(4.0 * math.pi * f * seg_t)
            ) * env
            p = pans[idx % len(pans)]
            left[mask] += tone * (0.75 - 0.35 * p)
            right[mask] += tone * (0.75 + 0.35 * p)

    # Gentle warm kick pulse every 0.5s during 2.0-6.0s
    for beat_t in (2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5):
        mask = (t >= beat_t) & (t < beat_t + 0.24)
        bt = t[mask] - beat_t
        freq_sweep = 58.0 + 48.0 * np.exp(-bt * 24.0)
        phase = 2.0 * math.pi * np.cumsum(freq_sweep) / sr
        kick = 0.28 * np.sin(phase) * np.exp(-bt * 11.0)
        left[mask] += kick
        right[mask] += kick

    # Clean stereo sparkle melody notes (gentle bell decay, no harsh squeal)
    notes = [(4.0, 523.25, -0.35), (4.5, 659.25, 0.35), (5.0, 783.99, -0.25), (5.5, 659.25, 0.25)]
    for nt, nf, npan in notes:
        mask = (t >= nt) & (t < nt + 0.45)
        mt = t[mask] - nt
        bell = 0.12 * np.sin(2.0 * math.pi * nf * mt) * np.minimum(1.0, mt / 0.01) * np.exp(-mt * 5.0)
        left[mask] += bell * (0.75 - 0.35 * npan)
        right[mask] += bell * (0.75 + 0.35 * npan)

    return np.ascontiguousarray(np.clip(np.stack([left, right], axis=1), -0.95, 0.95), dtype=np.float32)


def run_pipeline(
    dry: np.ndarray,
    boost_db: float,
    output_profile: str,
) -> Tuple[np.ndarray, dict]:
    eq = TenBandParametricEQ(SAMPLE_RATE)
    bass = HarmonicBassEnhancer(SAMPLE_RATE, BLOCK_SIZE)
    spatial = Spatializer(SAMPLE_RATE)
    dynamics = DynamicsProcessor(SAMPLE_RATE)

    eq.set_output_profile(output_profile)
    # Balanced Pop/Movie blend for the quick listening test
    probs = np.array([0.25, 0.35, 0.05, 0.05, 0.10, 0.20], dtype=np.float32)
    blended = blend_profiles(probs)
    eq.set_gains_db(blended.eq_gains_db)
    bass.set_amount(0.55)
    spatial.set_params(width=0.60, vocal_clarity=0.52, crossfeed=(output_profile == "headphones"), dolby_dialogue=True, atmos_enabled=False)
    dynamics.set_params(
        compression_amount=0.45,
        night_mode=True,
        boost_db=boost_db,
        dynamic_loudness=True,
        fast_deess=True,
    )

    n_total = (len(dry) // BLOCK_SIZE) * BLOCK_SIZE
    wet = dry[:n_total].copy()

    min_lim_gr = 0.0
    min_deess_gr = 0.0
    auto_scales: list[float] = []
    block_times_ms: list[float] = []
    lufs_trace: list[float] = []

    for start in range(0, n_total, BLOCK_SIZE):
        blk = wet[start : start + BLOCK_SIZE]
        t0 = time.perf_counter()
        eq.process_inplace(blk, BLOCK_SIZE)
        bass.process_inplace(blk, BLOCK_SIZE)
        spatial.process_inplace(blk, BLOCK_SIZE)
        dynamics.process_inplace(blk, BLOCK_SIZE)
        block_times_ms.append((time.perf_counter() - t0) * 1000.0)

        min_lim_gr = min(min_lim_gr, dynamics.limiter_gr_db)
        min_deess_gr = min(min_deess_gr, dynamics.deess_gr_db)
        auto_scales.append(dynamics.boost_auto_scale)
        lufs_trace.append(dynamics.lufs_i)

    dry_trim = dry[:n_total]
    dry_rms = float(np.sqrt(np.mean(dry_trim * dry_trim) + 1e-12))
    wet_rms = float(np.sqrt(np.mean(wet * wet) + 1e-12))
    dry_peak = float(np.max(np.abs(dry_trim)))
    wet_peak = float(np.max(np.abs(wet)))
    dry_dc = float(np.mean(dry_trim[-int(SAMPLE_RATE * 1.5) :]))
    wet_dc = float(np.mean(wet[-int(SAMPLE_RATE * 1.5) :]))
    clipped = int(np.sum(np.abs(wet) >= 0.9999))
    finite_ok = bool(np.all(np.isfinite(wet)))

    metrics = {
        "finite_ok": finite_ok,
        "dry_peak_db": 20.0 * math.log10(max(dry_peak, 1e-9)),
        "wet_peak_db": 20.0 * math.log10(max(wet_peak, 1e-9)),
        "wet_peak_lin": wet_peak,
        "dry_rms_db": 20.0 * math.log10(max(dry_rms, 1e-9)),
        "wet_rms_db": 20.0 * math.log10(max(wet_rms, 1e-9)),
        "lufs_end": lufs_trace[-1] if lufs_trace else -70.0,
        "dry_dc": dry_dc,
        "wet_dc": wet_dc,
        "clipped": clipped,
        "min_lim_gr_db": min_lim_gr,
        "min_deess_gr_db": min_deess_gr,
        "auto_scale_min": min(auto_scales) if auto_scales else 1.0,
        "auto_scale_max": max(auto_scales) if auto_scales else 1.0,
        "avg_block_ms": sum(block_times_ms) / max(1, len(block_times_ms)),
        "duration_sec": n_total / SAMPLE_RATE,
    }
    return wet, metrics


def maybe_play_ab(dry: np.ndarray, wet: np.ndarray) -> None:
    try:
        import sounddevice as sd
    except ImportError:
        print("\n[INFO] Optional 'sounddevice' not installed — open the saved WAV files to listen.")
        return
    print("\nPlaying BEFORE (original)...")
    sd.play(dry, SAMPLE_RATE, blocking=True)
    time.sleep(0.35)
    print("Playing AFTER (boosted & protected)...")
    sd.play(wet, SAMPLE_RATE, blocking=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Local pre-setup check for Adaptive Audio Engine")
    parser.add_argument("wav", nargs="?", default=None, help="Optional path to a .wav file to test")
    parser.add_argument("--boost", type=float, default=10.0, help="Boost in dB (default: 10.0)")
    parser.add_argument(
        "--output",
        choices=tuple(OUTPUT_PROFILES.keys()),
        default="laptop",
        help="Output tuning profile (default: laptop)",
    )
    parser.add_argument("--play", action="store_true", help="Play Before/After immediately if sounddevice is installed")
    args = parser.parse_args()

    print("=" * 68)
    print("ADAPTIVE AUDIO ENGINE — PRE-SETUP LOCAL CHECK")
    print("=" * 68)

    if args.wav:
        wav_path = Path(args.wav).expanduser().resolve()
        if not wav_path.is_file():
            print(f"[ERROR] File not found: {wav_path}")
            sys.exit(1)
        print(f"Input      : {wav_path.name}")
        dry = read_audio_stereo_float32(wav_path, SAMPLE_RATE)
    else:
        print("Input      : Built-in 6s demo (quiet -> loud bass drop -> sibilant + DC)")
        dry = generate_demo_track(6.0, SAMPLE_RATE)

    boost_db = max(0.0, min(18.0, float(args.boost)))
    print(f"Settings   : Boost +{boost_db:.1f} dB | Output: {args.output} | Ceiling: {LIMITER_CEILING_DBFS:.1f} dBFS")
    print("Processing ...")

    wet, m = run_pipeline(dry, boost_db, args.output)
    dry_trimmed = dry[: len(wet)]

    out_dir = Path.cwd()
    before_path = out_dir / "local_check_before.wav"
    after_path = out_dir / "local_check_after.wav"
    write_wav_stereo_int16(before_path, dry_trimmed, SAMPLE_RATE)
    write_wav_stereo_int16(after_path, wet, SAMPLE_RATE)

    budget_ms = (BLOCK_SIZE / SAMPLE_RATE) * 1000.0
    cpu_pct = (m["avg_block_ms"] / budget_ms) * 100.0
    ceil_ok = m["wet_peak_lin"] <= LIMITER_CEILING_LINEAR + 1e-4

    print("\n--- REPORT ---")
    print(f"Signal valid       : {'PASS' if m['finite_ok'] else 'FAIL'} (NaN/Inf free)")
    print(f"Peak ceiling       : {'PASS' if ceil_ok else 'FAIL'} ({m['dry_peak_db']:+.2f} -> {m['wet_peak_db']:+.2f} dBFS, clipped={m['clipped']})")
    print(f"Overall loudness   : {m['dry_rms_db']:+.2f} -> {m['wet_rms_db']:+.2f} dBFS RMS (K-weighted: {m['lufs_end']:.1f} LUFS)")
    print(f"DC offset removal  : {m['dry_dc']:+.5f} -> {m['wet_dc']:+.5f}")
    print(f"Crest auto-scale   : {m['auto_scale_min']*100:.0f}% (loud) .. {m['auto_scale_max']*100:.0f}% (quiet)")
    print(f"Peak protection    : Limiter {m['min_lim_gr_db']:.1f} dB | De-Esser {m['min_deess_gr_db']:.1f} dB")
    print(f"Speed / CPU budget : {m['avg_block_ms']:.3f} ms / {budget_ms:.2f} ms block ({cpu_pct:.1f}% of real-time budget)")
    print("\n--- SAVED A/B FILES ---")
    print(f"BEFORE : {before_path}")
    print(f"AFTER  : {after_path}")
    print("Tip: Double-click both WAV files (or run with --play) to hear the difference!")
    print("=" * 68)

    if args.play:
        maybe_play_ab(dry_trimmed, wet)


if __name__ == "__main__":
    main()
