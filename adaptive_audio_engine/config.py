"""
Global configuration and EQ profile definitions for the Adaptive Audio Engine.

Designed as a fixed-point-ready golden reference model (48 kHz, 512-sample blocks)
for future Verilog/FPGA hardware acceleration.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import json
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
EQ_DEFAULT_Q: float = 1.41421356   # ~1-octave bandwidth

# Psychoacoustic Harmonic Bass Synthesizer
BASS_LPF_HZ: float = 110.0         # Crossover to isolate fundamental sub-bass
BASS_HARMONIC_LOW_HZ: float = 100.0
BASS_HARMONIC_HIGH_HZ: float = 220.0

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
        eq_gains_db=(5.5, 5.0, 3.0, 0.5, -1.5, -0.5, 1.0, 2.5, 3.0, 2.0),
        bass_drive=0.72,
        spatial_width=0.58,
        vocal_clarity=0.35,
        compression_amount=0.45,
        description="Punchy sub-harmonic lift, tight mono bass, scooped low-mids.",
    ),
    AudioProfile(
        name="Pop / Electronic",
        eq_gains_db=(2.5, 3.0, 1.5, 0.0, -0.5, 0.5, 1.5, 2.5, 3.0, 2.5),
        bass_drive=0.48,
        spatial_width=0.62,
        vocal_clarity=0.55,
        compression_amount=0.50,
        description="Balanced commercial smile curve with crisp top-end air.",
    ),
    AudioProfile(
        name="Jazz / Acoustic / Classical",
        eq_gains_db=(1.0, 1.2, 0.5, 0.5, 0.0, 0.5, 1.0, 1.2, 1.8, 2.2),
        bass_drive=0.18,
        spatial_width=0.74,
        vocal_clarity=0.42,
        compression_amount=0.15,
        description="Natural dynamic headroom, wide acoustic stage, delicate air.",
    ),
    AudioProfile(
        name="Rock / Metal",
        eq_gains_db=(3.0, 2.5, 1.5, -1.0, -2.0, 0.5, 2.5, 3.0, 2.0, 1.0),
        bass_drive=0.42,
        spatial_width=0.55,
        vocal_clarity=0.60,
        compression_amount=0.55,
        description="Forward guitar bite, controlled low-mid mud, punchy snare.",
    ),
    AudioProfile(
        name="Speech / Podcast / Dialogue",
        eq_gains_db=(-4.0, -3.5, -1.5, -0.5, 1.0, 3.5, 4.0, 2.5, 0.5, -1.0),
        bass_drive=0.05,
        spatial_width=0.12,
        vocal_clarity=0.92,
        compression_amount=0.68,
        description="Isolated center voice boost with steady, hiss-free clarity.",
    ),
    AudioProfile(
        name="Movie / Cinematic",
        eq_gains_db=(4.5, 4.0, 2.0, 0.0, -1.0, 1.5, 2.5, 2.0, 2.5, 2.0),
        bass_drive=0.64,
        spatial_width=0.82,
        vocal_clarity=0.78,
        compression_amount=0.58,
        description="Dolby-style surround width with strong center dialogue lock.",
    ),
)


@dataclass
class UserControls:
    """Thread-safe snapshot of user-facing control parameters."""

    listening_mode: str = "music"     # "music" or "movie_atmos"
    auto_mode: bool = True
    manual_profile_index: int = 0
    bass_punch: float = 0.62          # 0.0 - 1.0 slider
    spatial_width: float = 0.58       # 0.0 - 1.0 slider
    vocal_clarity: float = 0.50       # 0.0 - 1.0 slider
    dolby_dialogue: bool = False      # Center-channel series opto leveler & warm presence
    loudness_boost_db: float = 0.0    # 0.0 - 18.0 dB quiet-movie loudness boost
    night_mode: bool = False          # Automatic upward AGC / quiet-dialogue leveler
    headphone_crossfeed: bool = False
    bypass: bool = False              # Instant A/B loudness-matched bypass
    eq_user_offset_db: List[float] = field(default_factory=lambda: [0.0] * 10)
    output_device_index: int | None = None

    def to_dict(self) -> Dict[str, object]:
        return {
            "listening_mode": self.listening_mode,
            "auto_mode": self.auto_mode,
            "manual_profile_index": self.manual_profile_index,
            "bass_punch": round(self.bass_punch, 4),
            "spatial_width": round(self.spatial_width, 4),
            "vocal_clarity": round(self.vocal_clarity, 4),
            "dolby_dialogue": self.dolby_dialogue,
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
        self.auto_mode = bool(data.get("auto_mode", self.auto_mode))
        self.manual_profile_index = int(data.get("manual_profile_index", 0)) % len(PROFILES)
        self.bass_punch = float(min(1.0, max(0.0, data.get("bass_punch", self.bass_punch))))
        self.spatial_width = float(min(1.0, max(0.0, data.get("spatial_width", self.spatial_width))))
        self.vocal_clarity = float(min(1.0, max(0.0, data.get("vocal_clarity", self.vocal_clarity))))
        self.dolby_dialogue = bool(data.get("dolby_dialogue", self.dolby_dialogue))
        self.loudness_boost_db = float(min(18.0, max(0.0, data.get("loudness_boost_db", self.loudness_boost_db))))
        self.night_mode = bool(data.get("night_mode", self.night_mode))
        self.headphone_crossfeed = bool(data.get("headphone_crossfeed", self.headphone_crossfeed))
        self.bypass = bool(data.get("bypass", False))
        offsets = data.get("eq_user_offset_db", self.eq_user_offset_db)
        if isinstance(offsets, list) and len(offsets) == len(EQ_BANDS_HZ):
            self.eq_user_offset_db = [float(min(12.0, max(-12.0, v))) for v in offsets]
