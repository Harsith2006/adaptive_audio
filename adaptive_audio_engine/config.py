"""
Global configuration and EQ profile definitions for the Adaptive Audio Engine.

Designed as a fixed-point-ready golden reference model (48 kHz, 512-sample blocks)
for future Verilog/FPGA hardware acceleration.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import json
import math
import re
from pathlib import Path

# ---------------------------------------------------------------------------
# Global Audio Stream & Real-Time Timing Constants
# ---------------------------------------------------------------------------
SAMPLE_RATE: int = 48_000          # Target sample rate (Hz)
CHANNELS: int = 2                  # Stereo L/R interleaved
BLOCK_SIZE: int = 512              # 512 samples @ 48 kHz = 10.67 ms per block (<15 ms)
DTYPE: str = "float32"             # Internal floating-point golden reference

# Subsonic protection filter (prevents small laptop speaker cone rattle)
HPF_CUTOFF_HZ: float = 35.0
HPF_Q: float = 0.70710678          # Butterworth maximally flat (1/sqrt(2))

# Fixed-point FPGA reference format (Q2.30 for biquad coeffs, Q1.31 for audio)
FIXED_POINT_COEFF_FRAC_BITS: int = 30
FIXED_POINT_DATA_FRAC_BITS: int = 31

# 10-band ISO octave EQ center frequencies (Hz)
EQ_BANDS_HZ: Tuple[float, ...] = (
    31.0, 62.0, 125.0, 250.0, 500.0,
    1000.0, 2000.0, 4000.0, 8000.0, 16000.0,
)
EQ_DEFAULT_Q: float = 1.1          # Broad musical ~1.3-octave bandwidth (matches reference)

# Psychoacoustic Harmonic Bass Synthesizer
BASS_LPF_HZ: float = 110.0         # Crossover to isolate fundamental sub-bass
BASS_HARMONIC_LOW_HZ: float = 100.0
BASS_HARMONIC_HIGH_HZ: float = 260.0

# Spatializer
SPATIAL_MONO_CROSSOVER_HZ: float = 150.0  # Keep <150 Hz strictly mono-centered

# Dynamics & Limiter Ceiling
LIMITER_CEILING_DBFS: float = -0.5
LIMITER_CEILING_LINEAR: float = 10.0 ** (LIMITER_CEILING_DBFS / 20.0)  # ~0.94406

# AI Feature Window & Background Thread Timing
AI_WINDOW_SECONDS: float = 1.5
AI_WINDOW_SAMPLES: int = int(SAMPLE_RATE * AI_WINDOW_SECONDS)  # 72,000 samples
AI_HOP_INTERVAL_SEC: float = 0.5                               # Run every 500 ms
AI_RING_CAPACITY: int = 131_072                                # Power-of-2 (2^17)

# Virtual cable default names for Windows device discovery
DEFAULT_INPUT_HINT: str = "CABLE Output"
DEFAULT_OUTPUT_HINT: str = "Speakers"

# ---------------------------------------------------------------------------
# Six Target Audio Profiles (Probability-Weighted Continuous Blending)
# ---------------------------------------------------------------------------
PROFILE_NAMES: Tuple[str, ...] = (
    "Bass / Hip-Hop / EDM",
    "Pop / Electronic",
    "Jazz / Acoustic / Classical",
    "Rock / Metal",
    "Speech / Podcast / Dialogue",
    "Movie / Cinematic",
)


@dataclass(frozen=True)
class AudioProfile:
    """Target DSP parameters for one acoustic genre/content profile."""

    name: str
    eq_gains_db: Tuple[float, ...]  # Length 10 matching EQ_BANDS_HZ
    bass_drive: float               # 0.0 - 1.0 harmonic bass synthesizer blend
    spatial_width: float            # 0.0 - 1.0 M/S side widening target
    vocal_clarity: float            # 0.0 - 1.0 presence / mid intelligibility
    compression_amount: float       # 0.0 - 1.0 multiband glue intensity
    description: str


PROFILES: Tuple[AudioProfile, ...] = (
    AudioProfile(
        name="Bass / Hip-Hop / EDM",
        eq_gains_db=(6.0, 5.0, 3.0, 0.0, -1.0, 0.0, 1.0, 1.6, 1.8, 1.2),
        bass_drive=0.80,
        spatial_width=0.72,
        vocal_clarity=0.45,
        compression_amount=0.42,
        description="Deep punchy low-end with smooth silky highs and full headroom protection.",
    ),
    AudioProfile(
        name="Pop / Electronic",
        eq_gains_db=(3.0, 2.0, 1.0, 0.0, 0.0, 1.0, 1.6, 1.8, 1.8, 1.5),
        bass_drive=0.55,
        spatial_width=0.70,
        vocal_clarity=0.55,
        compression_amount=0.42,
        description="Balanced warm studio clarity with punchy lows and smooth air.",
    ),
    AudioProfile(
        name="Jazz / Acoustic / Classical",
        eq_gains_db=(1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.2, 1.2),
        bass_drive=0.25,
        spatial_width=0.76,
        vocal_clarity=0.45,
        compression_amount=0.20,
        description="Open natural headroom, warm acoustic detail, and airy stereo stage.",
    ),
    AudioProfile(
        name="Rock / Metal",
        eq_gains_db=(3.0, 3.0, 1.0, -1.0, -0.5, 1.0, 2.0, 1.8, 1.4, 0.8),
        bass_drive=0.45,
        spatial_width=0.65,
        vocal_clarity=0.55,
        compression_amount=0.46,
        description="Guitar-forward energy, tight low-mids, and controlled snare punch.",
    ),
    AudioProfile(
        name="Speech / Podcast / Dialogue",
        eq_gains_db=(-6.0, -4.0, -2.0, 0.0, 2.0, 3.5, 3.2, 0.8, -0.8, -1.5),
        bass_drive=0.05,
        spatial_width=0.20,
        vocal_clarity=0.90,
        compression_amount=0.58,
        description="Clear forward center voice with rumble cut and controlled highs.",
    ),
    AudioProfile(
        name="Movie / Cinematic",
        eq_gains_db=(5.0, 4.0, 2.0, 0.0, -0.8, 0.2, 1.5, 1.6, 1.8, 1.5),
        bass_drive=0.68,
        spatial_width=0.88,
        vocal_clarity=0.72,
        compression_amount=0.50,
        description="Wide Atmos-style 3D soundstage with locked, forward dialogue.",
    ),
)


# ---------------------------------------------------------------------------
# Output-Specific Speaker / Headphone Compensation Profiles
# ---------------------------------------------------------------------------
OUTPUT_PROFILES: Dict[str, Dict[str, object]] = {
    "laptop": {
        "label": "Laptop Speakers",
        "hpf_hz": 115.0,
        "comp_filters": (
            (160.0, 1.0, 1.8),
            (680.0, 1.6, -3.2),
            (3800.0, 1.6, -4.5),
        ),
    },
    "headphones": {
        "label": "Headphones / IEMs",
        "hpf_hz": 30.0,
        "comp_filters": (
            (55.0, 0.9, 0.8),
            (1000.0, 1.0, 0.0),
            (3500.0, 1.6, -1.2),
        ),
    },
    "speakers": {
        "label": "External Speakers",
        "hpf_hz": 35.0,
        "comp_filters": (
            (100.0, 1.0, 0.0),
            (800.0, 1.0, 0.0),
            (3000.0, 1.0, 0.0),
        ),
    },
}


def parse_autoeq_to_10band_offsets(raw_text: str) -> Optional[Tuple[List[float], int, str]]:
    """
    Parse AutoEQ / Equalizer APO text files into 10 ISO EQ band offsets (dB).
    Supports GraphicEQ lines, parametric Filter lines, and plain freq/gain pairs.
    """
    text = raw_text.strip()
    if not text:
        return None

    def _interp_points(pts: List[Tuple[float, float]]) -> List[float]:
        pts.sort(key=lambda p: p[0])
        out: List[float] = []
        for fc in EQ_BANDS_HZ:
            log_fc = math.log10(fc)
            if fc <= pts[0][0]:
                val = pts[0][1]
            elif fc >= pts[-1][0]:
                val = pts[-1][1]
            else:
                val = 0.0
                for i in range(len(pts) - 1):
                    f0, g0 = pts[i]
                    f1, g1 = pts[i + 1]
                    if f0 <= fc <= f1:
                        x0, x1 = math.log10(f0), math.log10(f1)
                        t = (log_fc - x0) / (x1 - x0) if x1 > x0 else 0.0
                        val = g0 + t * (g1 - g0)
                        break
            out.append(round(max(-12.0, min(12.0, val)), 2))
        return out

    gm = re.search(r"GraphicEQ:\s*([^\r\n]+)", text, re.IGNORECASE)
    if gm:
        pts: List[Tuple[float, float]] = []
        for seg in gm.group(1).split(";"):
            m = re.match(r"^([0-9.]+)\s+([-+]?[0-9.]+)$", seg.strip())
            if m:
                f, g = float(m.group(1)), float(m.group(2))
                if f > 0:
                    pts.append((f, g))
        if len(pts) >= 2:
            return (_interp_points(pts), len(pts), "GraphicEQ")

    filt_pat = re.compile(
        r"Filter\s+\d+:\s*ON\s+(?:PK|LS|HS|LP|HP|PEAKING|LSC|HSC)\s+Fc\s+([0-9.]+)\s*Hz\s+Gain\s+([-+]?[0-9.]+)\s*dB(?:\s+Q\s+([0-9.]+))?",
        re.IGNORECASE,
    )
    filters = [(float(m.group(1)), float(m.group(2)), max(0.25, float(m.group(3) or EQ_DEFAULT_Q))) for m in filt_pat.finditer(text)]
    if filters:
        out: List[float] = []
        for fc in EQ_BANDS_HZ:
            total_db = 0.0
            for f0, g0, q0 in filters:
                A = 10.0 ** (g0 / 40.0)
                w0 = 2.0 * math.pi * f0 / SAMPLE_RATE
                c, s = math.cos(w0), math.sin(w0)
                alpha = s / (2.0 * q0)
                a0 = 1.0 + alpha / A
                b0 = (1.0 + alpha * A) / a0
                b1 = (-2.0 * c) / a0
                b2 = (1.0 - alpha * A) / a0
                a1 = (-2.0 * c) / a0
                a2 = (1.0 - alpha / A) / a0
                w = 2.0 * math.pi * fc / SAMPLE_RATE
                c1, s1 = math.cos(w), math.sin(w)
                c2, s2 = math.cos(2.0 * w), math.sin(2.0 * w)
                n_re = b0 + b1 * c1 + b2 * c2
                n_im = -(b1 * s1 + b2 * s2)
                d_re = 1.0 + a1 * c1 + a2 * c2
                d_im = -(a1 * s1 + a2 * s2)
                mag_sq = (n_re * n_re + n_im * n_im) / max(1e-18, d_re * d_re + d_im * d_im)
                total_db += 10.0 * math.log10(max(1e-12, mag_sq))
            out.append(round(max(-12.0, min(12.0, total_db)), 2))
        return (out, len(filters), "Parametric EQ")

    pts = []
    for line in text.splitlines():
        clean = line.strip()
        if not clean or clean.startswith("#") or clean.startswith("//"):
            continue
        m = re.match(r"^([0-9.]+)[\s,;]+([-+]?[0-9.]+)$", clean)
        if m:
            f, g = float(m.group(1)), float(m.group(2))
            if 10.0 <= f <= 24000.0:
                pts.append((f, g))
    if len(pts) >= 2:
        return (_interp_points(pts), len(pts), "Frequency Table")
    return None


@dataclass
class UserControls:
    """Thread-safe snapshot of user-facing control parameters."""

    listening_mode: str = "music"     # "music" or "movie_atmos"
    output_profile: str = "speakers"  # "laptop", "headphones", or "speakers"
    auto_mode: bool = True
    manual_profile_index: int = 0
    bass_punch: float = 0.75          # 0.0 - 1.0 slider
    spatial_width: float = 0.72       # 0.0 - 1.0 slider
    vocal_clarity: float = 0.60       # 0.0 - 1.0 slider
    air_clarity: float = 0.38         # 0.0 - 1.0 squeak-free 9 kHz air high-shelf
    dynamics: float = 0.40            # 0.0 - 1.0 multiband glue / punch control
    genre_eq_amount: float = 0.80     # 0.0 - 1.0 profile EQ depth multiplier
    match_level: bool = False         # Loudness-matched A/B bypass comparison
    dolby_dialogue: bool = False      # Center-channel series opto leveler & warm presence
    dynamic_loudness: bool = True     # Fletcher-Munson ISO 226 dynamic equal-loudness contour
    fast_deess: bool = True           # Fast per-block 6.8 kHz de-esser, 3.2 kHz resonance & 8.2 kHz de-harsh
    loudness_boost_db: float = 6.0    # 0.0 - 18.0 dB quiet-movie loudness boost
    night_mode: bool = False          # Automatic upward AGC / quiet-dialogue leveler
    headphone_crossfeed: bool = False
    bypass: bool = False              # Instant A/B raw vs enhanced bypass
    eq_user_offset_db: List[float] = field(default_factory=lambda: [0.0] * 10)
    output_device_index: int | None = None

    def to_dict(self) -> Dict[str, object]:
        return {
            "listening_mode": self.listening_mode,
            "output_profile": self.output_profile,
            "auto_mode": self.auto_mode,
            "manual_profile_index": self.manual_profile_index,
            "bass_punch": round(self.bass_punch, 4),
            "spatial_width": round(self.spatial_width, 4),
            "vocal_clarity": round(self.vocal_clarity, 4),
            "air_clarity": round(self.air_clarity, 4),
            "dynamics": round(self.dynamics, 4),
            "genre_eq_amount": round(self.genre_eq_amount, 4),
            "match_level": self.match_level,
            "dolby_dialogue": self.dolby_dialogue,
            "dynamic_loudness": self.dynamic_loudness,
            "fast_deess": self.fast_deess,
            "loudness_boost_db": round(self.loudness_boost_db, 2),
            "night_mode": self.night_mode,
            "headphone_crossfeed": self.headphone_crossfeed,
            "bypass": self.bypass,
            "eq_user_offset_db": [round(float(x), 2) for x in self.eq_user_offset_db],
        }

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    def load_json(self, path: str | Path) -> None:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        mode = data.get("listening_mode", self.listening_mode)
        if mode in ("music", "movie_atmos"):
            self.listening_mode = str(mode)
        out_prof = data.get("output_profile", self.output_profile)
        if out_prof in OUTPUT_PROFILES:
            self.output_profile = str(out_prof)
        self.auto_mode = bool(data.get("auto_mode", self.auto_mode))
        self.manual_profile_index = int(data.get("manual_profile_index", 0)) % len(PROFILES)
        self.bass_punch = float(min(1.0, max(0.0, data.get("bass_punch", self.bass_punch))))
        self.spatial_width = float(min(1.0, max(0.0, data.get("spatial_width", self.spatial_width))))
        self.vocal_clarity = float(min(1.0, max(0.0, data.get("vocal_clarity", self.vocal_clarity))))
        self.air_clarity = float(min(1.0, max(0.0, data.get("air_clarity", self.air_clarity))))
        self.dynamics = float(min(1.0, max(0.0, data.get("dynamics", self.dynamics))))
        self.genre_eq_amount = float(min(1.0, max(0.0, data.get("genre_eq_amount", self.genre_eq_amount))))
        self.match_level = bool(data.get("match_level", self.match_level))
        self.dolby_dialogue = bool(data.get("dolby_dialogue", self.dolby_dialogue))
        self.dynamic_loudness = bool(data.get("dynamic_loudness", self.dynamic_loudness))
        self.fast_deess = bool(data.get("fast_deess", self.fast_deess))
        self.loudness_boost_db = float(min(18.0, max(0.0, data.get("loudness_boost_db", self.loudness_boost_db))))
        self.night_mode = bool(data.get("night_mode", self.night_mode))
        self.headphone_crossfeed = bool(data.get("headphone_crossfeed", self.headphone_crossfeed))
        self.bypass = bool(data.get("bypass", False))
        offsets = data.get("eq_user_offset_db", self.eq_user_offset_db)
        if isinstance(offsets, list) and len(offsets) == len(EQ_BANDS_HZ):
            self.eq_user_offset_db = [float(min(12.0, max(-12.0, v))) for v in offsets]
