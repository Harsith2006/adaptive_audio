"""Configuration: UserControls, profiles, output acoustic compensation, AutoEQ parser."""
from dataclasses import dataclass, field, asdict
from pathlib import Path
import json, re

@dataclass
class Profile:
    name: str
    short_name: str
    icon: str
    description: str
    eq_offsets: list
    bass: float
    vocal: float

PROFILES = [
    Profile('Bass / Hip-Hop / EDM', 'Bass / EDM', '◎',
            'Deep sub-bass punch, tight kick & crisp highs',
            [4.5, 3.5, 1.8, 0.0, -0.8, 0.0, 0.8, 1.2, 1.5, 1.0], 0.85, 0.30),
    Profile('Pop / Electronic', 'Pop / Elec', '♫',
            'Balanced bright vocals with modern electronic punch',
            [2.2, 1.8, 0.8, 0.0, 0.0, 0.8, 1.2, 1.5, 1.5, 1.0], 0.45, 0.45),
    Profile('Jazz / Acoustic / Classical', 'Jazz / Acoustic', '🎧',
            'Natural warm detail, wide air & acoustic clarity',
            [0.8, 0.8, 0.0, 0.0, 0.4, 0.8, 0.8, 0.8, 1.0, 1.0], 0.15, 0.25),
    Profile('Rock / Metal', 'Rock / Metal', '⚡',
            'Guitar-forward mids with bite and controlled lows',
            [2.2, 2.2, 0.8, -0.8, 0.0, 0.8, 1.5, 1.5, 1.2, 0.8], 0.35, 0.35),
    Profile('Speech / Podcast', 'Podcast / Speech', '🎙',
            'Clear center dialogue, de-mudded lows',
            [-4.5, -3.0, -1.2, 0.0, 1.8, 3.0, 2.5, 0.8, -0.5, -1.2], 0.05, 0.85),
    Profile('Movie / Cinematic', 'Movie / Cinema', '🎬',
            'Spatial wraparound reflections, center lock & quiet-scene lift',
            [3.5, 3.0, 1.2, 0.0, -0.5, 0.4, 1.2, 1.5, 1.8, 1.5], 0.65, 0.60),
]
PROFILE_NAMES = [p.name for p in PROFILES]

OUTPUT_PROFILES = {
    'laptop': {
        'name': 'Laptop',
        'eq_bias': [4.5, 3.0, 1.2, 0.0, 0.4, 1.2, 1.2, 0.0, -2.5, -3.5],
        'width_scale': 1.15,
        'bass_comp': 1.10,
        'comp_boost': 0.10,
        'dialogue_boost': 0.15,
    },
    'speakers': {
        'name': 'Speakers',
        'eq_bias': [1.2, 0.8, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        'width_scale': 1.10,
        'bass_comp': 1.00,
        'comp_boost': 0.05,
        'dialogue_boost': 0.00,
    },
    'headphones': {
        'name': 'Headphones',
        'eq_bias': [2.2, 1.2, 0.0, -0.8, 0.0, 0.0, 0.4, 0.0, -1.5, -2.5],
        'width_scale': 0.88,
        'bass_comp': 0.90,
        'comp_boost': 0.00,
        'dialogue_boost': 0.08,
    },
}

@dataclass
class UserControls:
    auto_mode: bool = True
    manual_profile_index: int = 0
    listening_mode: str = 'music'

    bass_punch: float = 0.55
    spatial_width: float = 0.55
    vocal_clarity: float = 0.50
    loudness_boost_db: float = 3.0
    air_clarity: float = 0.40
    dynamics: float = 0.35
    genre_eq_amount: float = 0.65

    bypass: bool = False
    match_level: bool = False
    night_mode: bool = False
    dolby_dialogue: bool = False
    headphone_crossfeed: bool = False
    dynamic_loudness: bool = True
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
    if not matches: return None
    bands = [31, 62, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]
    offsets = [0.0] * 10
    for freq, gain in matches:
        idx = min(range(10), key=lambda i: abs(bands[i] - float(freq)))
        offsets[idx] += float(gain)
    return offsets, len(matches), 'AutoEQ'