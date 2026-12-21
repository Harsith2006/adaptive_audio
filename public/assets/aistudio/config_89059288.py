"""Configuration: UserControls, profiles, output profiles, AutoEQ parser."""
from dataclasses import dataclass, field, asdict
from pathlib import Path
import json, re

@dataclass
class Profile:
    name: str
    description: str
    eq_offsets: list
    bass: float
    vocal: float

PROFILES = [
    Profile('Bass / Hip-Hop / EDM', 'Deep low-end punch with crisp modern highs',
            [6, 5, 3, 0, -1, 0, 1, 2, 3, 2], 0.80, 0.40),
    Profile('Pop / Electronic', 'Balanced bright contemporary sound',
            [3, 2, 1, 0, 0, 1, 2, 3, 3, 3], 0.45, 0.20),
    Profile('Jazz / Acoustic / Classical', 'Natural warm detail and air',
            [1, 1, 0, 0, 0, 1, 1, 1, 2, 2], 0.20, 0.10),
    Profile('Rock / Metal', 'Guitar-forward with bite and edge',
            [3, 3, 1, -1, -1, 1, 3, 3, 2, 1], 0.35, 0.20),
    Profile('Speech / Podcast', 'Clear vocal focus, controlled lows',
            [-6, -4, -2, 0, 2, 4, 4, 1, -1, -2], 0.05, 0.80),
    Profile('Movie / Cinematic', 'Wide soundstage with dialogue-forward mix',
            [5, 4, 2, 0, -1, 0, 2, 2, 3, 3], 0.60, 0.30),
]
PROFILE_NAMES = [p.name for p in PROFILES]

OUTPUT_PROFILES = {
    'laptop':     {'name': 'Laptop Speakers',   'eq_bias': [2, 2, 1, 0, 0, 0, -1, -1, -2, -2]},
    'headphones': {'name': 'Headphones / IEMs', 'eq_bias': [1, 1, 0, 0, 0, 0,  0,  0,  1,  1]},
    'speakers':   {'name': 'External Speakers', 'eq_bias': [0, 0, 0, 0, 0, 0,  0,  0,  0,  0]},
}

@dataclass
class UserControls:
    auto_mode: bool = True
    manual_profile_index: int = 0
    listening_mode: str = 'music'
    bass_punch: float = 0.0
    spatial_width: float = 0.0
    vocal_clarity: float = 0.0
    loudness_boost_db: float = 0.0
    air_clarity: float = 0.0
    dynamics: float = 0.0
    genre_eq_amount: float = 0.0
    bypass: bool = False
    match_level: bool = False
    night_mode: bool = False
    dolby_dialogue: bool = False
    headphone_crossfeed: bool = False
    dynamic_loudness: bool = False
    fast_deess: bool = False
    eq_user_offset_db: list = field(default_factory=lambda: [0.0] * 10)
    output_profile: str = 'speakers'

    def to_dict(s): return asdict(s)
    def save_json(s, path): Path(path).write_text(json.dumps(s.to_dict(), indent=2))
    def load_json(s, path):
        d = json.loads(Path(path).read_text())
        for k, v in d.items():
            if hasattr(s, k): setattr(s, k, v)

def parse_autoeq_to_10band_offsets(text):
    pattern = re.compile(
        r'Filter\s+\d+:.*?(?:PK|LS|HS).*?Fc\s+([\d.]+)\s+Hz.*?Gain\s+([-\d.]+)\s+dB',
        re.DOTALL | re.IGNORECASE)
    matches = pattern.findall(text)
    if not matches:
        return None
    bands = [31, 62, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]
    offsets = [0.0] * 10
    for freq, gain in matches:
        idx = min(range(10), key=lambda i: abs(bands[i] - float(freq)))
        offsets[idx] += float(gain)
    return offsets, len(matches), 'AutoEQ'