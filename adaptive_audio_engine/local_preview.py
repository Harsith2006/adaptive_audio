"""
Standalone Graphical Preview Window for Adaptive Audio Engine (Zero VB-Cable Needed).

Gives you a live dark-mode desktop preview right on your laptop before setting up
VB-Cable:
  - Load any .wav song (or use the built-in 6s quiet->loud->sibilant demo track)
  - Tune Boost, Bass Punch, Spatial Width, Vocal Clarity, Output Profile & toggles
  - Compare BEFORE vs AFTER visually (32-band spectrum) and aurally (Play / Stop)
  - Verify peak ceiling (<= -0.5 dBFS), K-weighted LUFS, DC removal, crest scaling,
    de-esser/limiter reduction, and real-time CPU headroom.
"""

from __future__ import annotations

import math
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import List, Optional, Tuple

import numpy as np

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
from local_check import (
    generate_demo_track,
    read_audio_stereo_float32,
    write_wav_stereo_int16,
)

try:
    import winsound  # type: ignore

    _HAS_WINSOUND = True
except ImportError:
    _HAS_WINSOUND = False

try:
    import customtkinter as ctk  # type: ignore
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # type: ignore
    from matplotlib.figure import Figure  # type: ignore

    _HAS_GUI = True
except ImportError:
    _HAS_GUI = False


def compute_spectrum_32(stereo: np.ndarray, sr: int = SAMPLE_RATE, n_bands: int = 32) -> np.ndarray:
    """Compute log-spaced 32-band magnitude spectrum (dB) matching the main dashboard."""
    mono = stereo.mean(axis=1).astype(np.float32)
    win_len = min(len(mono), 16384)
    if win_len < 512:
        return np.full(n_bands, -75.0, dtype=np.float32)
    seg = mono[:win_len] * np.hanning(win_len).astype(np.float32)
    mag = np.abs(np.fft.rfft(seg)) / (win_len * 0.25)
    freqs = np.fft.rfftfreq(win_len, 1.0 / sr)
    edges = np.geomspace(25.0, 19500.0, n_bands + 1)
    out = np.full(n_bands, -75.0, dtype=np.float32)
    for i in range(n_bands):
        mask = (freqs >= edges[i]) & (freqs < edges[i + 1])
        if np.any(mask):
            val = float(np.sqrt(np.mean(mag[mask] * mag[mask]) + 1e-12))
            out[i] = max(-75.0, min(0.0, 20.0 * math.log10(val + 1e-9)))
    return out


def process_preview(
    dry: np.ndarray,
    *,
    boost_db: float,
    bass_punch: float,
    spatial_width: float,
    vocal_clarity: float,
    output_profile: str,
    dynamic_loudness: bool,
    fast_deess: bool,
    night_mode: bool,
    dolby_dialogue: bool,
    crossfeed: bool,
    atmos_enabled: bool,
) -> Tuple[np.ndarray, dict]:
    eq = TenBandParametricEQ(SAMPLE_RATE)
    bass = HarmonicBassEnhancer(SAMPLE_RATE, BLOCK_SIZE)
    spatial = Spatializer(SAMPLE_RATE)
    dynamics = DynamicsProcessor(SAMPLE_RATE)

    is_laptop = output_profile == "laptop"
    eq.set_output_profile(output_profile)
    probs = np.array([0.25, 0.35, 0.05, 0.05, 0.10, 0.20], dtype=np.float32)
    blended = blend_profiles(probs)
    eq_gains = list(blended.eq_gains_db)
    if is_laptop:
        eq_gains[0] = min(eq_gains[0], -4.0)
        eq_gains[1] = min(eq_gains[1], -1.0)
        eq_gains[2] = min(eq_gains[2], 2.2)
        eq_gains[6] -= 1.2
        eq_gains[7] -= 2.2
        eq_gains[8] -= 1.8
        eq_gains[9] -= 1.2
    eq.set_gains_db(eq_gains)
    bass.set_amount(bass_punch, laptop_mode=is_laptop)
    spatial.set_params(
        width=spatial_width,
        vocal_clarity=vocal_clarity,
        crossfeed=crossfeed and not is_laptop,
        dolby_dialogue=dolby_dialogue,
        atmos_enabled=atmos_enabled,
        laptop_mode=is_laptop,
    )
    dynamics.set_params(
        compression_amount=0.45,
        night_mode=night_mode,
        boost_db=boost_db,
        dynamic_loudness=dynamic_loudness,
        fast_deess=fast_deess,
        laptop_mode=is_laptop,
    )

    n_total = (len(dry) // BLOCK_SIZE) * BLOCK_SIZE
    wet = dry[:n_total].copy()
    dry_trim = dry[:n_total]

    min_lim_gr = 0.0
    min_deess_gr = 0.0
    auto_scales: list[float] = []
    block_times_ms: list[float] = []
    lufs_end = -70.0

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
        lufs_end = dynamics.lufs_i

    dry_rms = float(np.sqrt(np.mean(dry_trim * dry_trim) + 1e-12))
    wet_rms = float(np.sqrt(np.mean(wet * wet) + 1e-12))
    dry_peak = float(np.max(np.abs(dry_trim)))
    wet_peak = float(np.max(np.abs(wet)))
    dry_dc = float(np.mean(dry_trim[-min(len(dry_trim), int(SAMPLE_RATE * 1.5)) :]))
    wet_dc = float(np.mean(wet[-min(len(wet), int(SAMPLE_RATE * 1.5)) :]))

    return wet, {
        "dry_spec": compute_spectrum_32(dry_trim),
        "wet_spec": compute_spectrum_32(wet),
        "dry_peak_db": 20.0 * math.log10(max(dry_peak, 1e-9)),
        "wet_peak_db": 20.0 * math.log10(max(wet_peak, 1e-9)),
        "wet_peak_lin": wet_peak,
        "dry_rms_db": 20.0 * math.log10(max(dry_rms, 1e-9)),
        "wet_rms_db": 20.0 * math.log10(max(wet_rms, 1e-9)),
        "lufs_end": lufs_end,
        "dry_dc": dry_dc,
        "wet_dc": wet_dc,
        "clipped": int(np.sum(np.abs(wet) >= 0.9999)),
        "min_lim_gr_db": min_lim_gr,
        "min_deess_gr_db": min_deess_gr,
        "auto_scale_min": min(auto_scales) if auto_scales else 1.0,
        "auto_scale_max": max(auto_scales) if auto_scales else 1.0,
        "avg_block_ms": sum(block_times_ms) / max(1, len(block_times_ms)),
        "duration_sec": n_total / SAMPLE_RATE,
    }


class LocalPreviewApp:
    def __init__(self, initial_wav: Optional[Path] = None) -> None:
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("dark-blue")

        self.root = ctk.CTk()
        self.root.title("Adaptive Audio Engine — Local Preview")
        self.root.geometry("1180x740")
        self.root.minsize(980, 660)
        self.root.configure(fg_color="#080A10")
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._tmp_dir = Path(tempfile.mkdtemp(prefix="aae_preview_"))
        self._play_gen = 0
        self._before_wav = self._tmp_dir / "preview_before_0.wav"
        self._after_wav = self._tmp_dir / "preview_after_0.wav"
        self._busy = False
        self._playing = False
        self._output_devices: List[Tuple[int, str, float]] = []
        self._selected_dev_map: dict[str, Tuple[int, float]] = {}
        self._source_name = "Built-in 6s Musical Demo (Am7 -> Fmaj7 + kick -> Cmaj7)"
        self._dry: np.ndarray = generate_demo_track(6.0, SAMPLE_RATE)
        self._wet: Optional[np.ndarray] = None

        if initial_wav and initial_wav.is_file():
            try:
                loaded = read_audio_stereo_float32(initial_wav, SAMPLE_RATE)
                max_samples = SAMPLE_RATE * 60
                if len(loaded) > max_samples:
                    self._dry = loaded[:max_samples].copy()
                    self._source_name = f"{initial_wav.name} (first 60s)"
                else:
                    self._dry = loaded
                    self._source_name = initial_wav.name
            except Exception as exc:
                messagebox.showwarning("Audio Load Warning", f"Using built-in demo instead:\n{exc}")

        self._build_ui()
        self._refresh_devices()
        self._run_process_async()

    def _build_ui(self) -> None:
        self.root.grid_columnconfigure(0, weight=0, minsize=310)
        self.root.grid_columnconfigure(1, weight=1)
        self.root.grid_rowconfigure(0, weight=1)

        # Left control rail
        rail = ctk.CTkScrollableFrame(self.root, fg_color="#0B0E16", corner_radius=0)
        rail.grid(row=0, column=0, sticky="nsew")

        ctk.CTkLabel(
            rail,
            text="Adaptive Audio",
            font=ctk.CTkFont(family="Segoe UI", size=22, weight="bold"),
            text_color="#F8FAFC",
            anchor="w",
        ).pack(fill="x", padx=20, pady=(18, 0))
        ctk.CTkLabel(
            rail,
            text="Local Pre-Setup Preview  •  No VB-Cable",
            font=ctk.CTkFont(family="Segoe UI", size=12),
            text_color="#38BDF8",
            anchor="w",
        ).pack(fill="x", padx=20, pady=(2, 14))

        # Audio Source buttons
        src_card = ctk.CTkFrame(rail, fg_color="#111622", corner_radius=12)
        src_card.pack(fill="x", padx=16, pady=(0, 12))
        ctk.CTkLabel(
            src_card, text="TEST AUDIO", font=ctk.CTkFont(size=11, weight="bold"), text_color="#64748B", anchor="w"
        ).pack(fill="x", padx=14, pady=(10, 4))
        self.src_label = ctk.CTkLabel(
            src_card,
            text=self._source_name,
            font=ctk.CTkFont(size=12),
            text_color="#E2E8F0",
            anchor="w",
            wraplength=240,
            justify="left",
        )
        self.src_label.pack(fill="x", padx=14, pady=(0, 8))
        row_src = ctk.CTkFrame(src_card, fg_color="transparent")
        row_src.pack(fill="x", padx=14, pady=(0, 12))
        ctk.CTkButton(row_src, text="Open MP3/WAV", height=32, fg_color="#1E293B", hover_color="#334155", command=self._pick_wav).pack(side="left", expand=True, fill="x", padx=(0, 4))
        ctk.CTkButton(row_src, text="Demo Track", height=32, fg_color="#1E293B", hover_color="#334155", command=self._use_demo).pack(side="left", expand=True, fill="x", padx=(4, 0))

        # Output Tuning selector
        out_card = ctk.CTkFrame(rail, fg_color="#111622", corner_radius=12)
        out_card.pack(fill="x", padx=16, pady=(0, 12))
        ctk.CTkLabel(
            out_card, text="OUTPUT TUNING", font=ctk.CTkFont(size=11, weight="bold"), text_color="#64748B", anchor="w"
        ).pack(fill="x", padx=14, pady=(10, 6))
        self.var_output = ctk.StringVar(value="laptop")
        ctk.CTkSegmentedButton(
            out_card,
            values=["laptop", "headphones", "speakers"],
            variable=self.var_output,
            selected_color="#0EA5E9",
            selected_hover_color="#38BDF8",
            height=32,
        ).pack(fill="x", padx=14, pady=(0, 12))

        # Sliders card
        sl_card = ctk.CTkFrame(rail, fg_color="#111622", corner_radius=12)
        sl_card.pack(fill="x", padx=16, pady=(0, 12))
        ctk.CTkLabel(
            sl_card, text="DSP CONTROLS", font=ctk.CTkFont(size=11, weight="bold"), text_color="#64748B", anchor="w"
        ).pack(fill="x", padx=14, pady=(10, 6))

        self.var_boost = self._add_slider(sl_card, "Loudness Boost", 0.0, 18.0, 8.0, "{:.1f} dB", "#38BDF8")
        self.var_bass = self._add_slider(sl_card, "Bass Punch", 0.0, 1.0, 0.72, "{:.0%}", "#818CF8", scale=100)
        self.var_width = self._add_slider(sl_card, "Spatial Width", 0.0, 1.0, 0.68, "{:.0%}", "#34D399", scale=100)
        self.var_vocal = self._add_slider(sl_card, "Vocal Clarity", 0.0, 1.0, 0.62, "{:.0%}", "#FBBF24", scale=100)

        # Toggles card
        tg_card = ctk.CTkFrame(rail, fg_color="#111622", corner_radius=12)
        tg_card.pack(fill="x", padx=16, pady=(0, 12))
        ctk.CTkLabel(
            tg_card, text="PROTECTION & MODES", font=ctk.CTkFont(size=11, weight="bold"), text_color="#64748B", anchor="w"
        ).pack(fill="x", padx=14, pady=(10, 6))

        self.var_dyn_loud = self._add_switch(tg_card, "Dynamic Loudness (ISO 226)", True)
        self.var_deess = self._add_switch(tg_card, "De-Esser & Resonance Tamer", True)
        self.var_night = self._add_switch(tg_card, "Quiet AGC / Night Leveler", True)
        self.var_dolby = self._add_switch(tg_card, "Dolby-Style Dialogue Focus", True)
        self.var_atmos = self._add_switch(tg_card, "Movie Atmos-Style Sheen", False)
        self.var_cf = self._add_switch(tg_card, "Headphone Crossfeed", False)

        self.btn_process = ctk.CTkButton(
            rail,
            text="Apply & Re-Preview",
            height=40,
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color="#0284C7",
            hover_color="#0EA5E9",
            command=self._run_process_async,
        )
        self.btn_process.pack(fill="x", padx=16, pady=(2, 18))

        # Main Preview Panel
        main = ctk.CTkFrame(self.root, fg_color="transparent")
        main.grid(row=0, column=1, sticky="nsew", padx=20, pady=18)
        main.grid_columnconfigure(0, weight=1)
        main.grid_rowconfigure(2, weight=1)

        # Hero status + A/B Playback Bar
        hero = ctk.CTkFrame(main, fg_color="#111622", corner_radius=16, border_width=1, border_color="#1E293B")
        hero.grid(row=0, column=0, sticky="ew", pady=(0, 14))
        hero_top = ctk.CTkFrame(hero, fg_color="transparent")
        hero_top.pack(fill="x", padx=18, pady=(14, 10))
        left_h = ctk.CTkFrame(hero_top, fg_color="transparent")
        left_h.pack(side="left", fill="x", expand=True)
        ctk.CTkLabel(
            left_h,
            text="Smart Auto-AI Active",
            font=ctk.CTkFont(family="Segoe UI", size=20, weight="bold"),
            text_color="#F8FAFC",
            anchor="w",
        ).pack(anchor="w")
        self.status_label = ctk.CTkLabel(
            left_h,
            text="48 kHz  •  Crest-Scaled Boost  •  4x True-Peak Limiter (-0.5 dBFS)",
            font=ctk.CTkFont(size=12),
            text_color="#94A3B8",
            anchor="w",
        )
        left_h_sub = self.status_label
        left_h_sub.pack(anchor="w", pady=(2, 0))

        self.badge_label = ctk.CTkLabel(
            hero_top,
            text="READY",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color="#34D399",
            fg_color="#064E3B",
            corner_radius=8,
            padx=12,
            pady=4,
        )
        self.badge_label.pack(side="right", padx=(10, 0))

        play_row = ctk.CTkFrame(hero, fg_color="transparent")
        play_row.pack(fill="x", padx=18, pady=(0, 8))
        self.btn_before = ctk.CTkButton(
            play_row, text="Play BEFORE (Original)", height=36, fg_color="#1E293B", hover_color="#334155",
            command=lambda: self._play_array(self._dry[: len(self._wet)] if self._wet is not None else self._dry, self._before_wav, "BEFORE (original)")
        )
        self.btn_before.pack(side="left", padx=(0, 8))
        self.btn_after = ctk.CTkButton(
            play_row, text="Play AFTER (Boosted)", height=36, fg_color="#059669", hover_color="#10B981",
            command=lambda: self._play_array(self._wet, self._after_wav, "AFTER (boosted)")
        )
        self.btn_after.pack(side="left", padx=(0, 8))
        ctk.CTkButton(
            play_row, text="Stop", width=76, height=36, fg_color="#7F1D1D", hover_color="#991B1B",
            command=self._stop_audio
        ).pack(side="left", padx=(0, 8))
        ctk.CTkButton(
            play_row, text="Save After WAV...", width=136, height=36, fg_color="#312E81", hover_color="#4338CA",
            command=self._save_wav
        ).pack(side="right")

        dev_row = ctk.CTkFrame(hero, fg_color="transparent")
        dev_row.pack(fill="x", padx=18, pady=(0, 14))
        ctk.CTkLabel(
            dev_row, text="Output Device:", font=ctk.CTkFont(size=12, weight="bold"), text_color="#94A3B8"
        ).pack(side="left", padx=(0, 8))
        self.var_device = ctk.StringVar(value="System Default")
        self.device_menu = ctk.CTkOptionMenu(
            dev_row,
            variable=self.var_device,
            values=["System Default"],
            fg_color="#1E293B",
            button_color="#334155",
            button_hover_color="#475569",
            height=30,
        )
        self.device_menu.pack(side="left", fill="x", expand=True, padx=(0, 8))
        ctk.CTkButton(
            dev_row, text="Test L/R", width=80, height=30, fg_color="#0284C7", hover_color="#0EA5E9",
            command=self._play_test_beep
        ).pack(side="left", padx=(0, 8))
        ctk.CTkButton(
            dev_row, text="Refresh", width=76, height=30, fg_color="#1E293B", hover_color="#334155",
            command=self._refresh_devices
        ).pack(side="right")

        # Metrics row (4 clean cards)
        m_grid = ctk.CTkFrame(main, fg_color="transparent")
        m_grid.grid(row=1, column=0, sticky="ew", pady=(0, 14))
        for c in range(4):
            m_grid.grid_columnconfigure(c, weight=1, uniform="m")

        self.card_peak = self._make_metric_card(m_grid, 0, "PEAK CEILING", "—", "Target ≤ -0.5 dBFS", "#34D399")
        self.card_loud = self._make_metric_card(m_grid, 1, "LOUDNESS (RMS / LUFS)", "—", "K-weighted sidechain", "#38BDF8")
        self.card_prot = self._make_metric_card(m_grid, 2, "ANTI-NOISE PROTECTION", "—", "Limiter / De-Esser / DC", "#818CF8")
        self.card_cpu = self._make_metric_card(m_grid, 3, "REAL-TIME SPEED", "—", "Budget: 10.67 ms / block", "#FBBF24")

        # Spectrum card
        spec_card = ctk.CTkFrame(main, fg_color="#111622", corner_radius=16, border_width=1, border_color="#1E293B")
        spec_card.grid(row=2, column=0, sticky="nsew")
        spec_hdr = ctk.CTkFrame(spec_card, fg_color="transparent")
        spec_hdr.pack(fill="x", padx=18, pady=(12, 2))
        ctk.CTkLabel(
            spec_hdr,
            text="Before vs After 32-Band Spectrum",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#F8FAFC",
        ).pack(side="left")
        ctk.CTkLabel(
            spec_hdr,
            text="● Original   ● Boosted & Protected",
            font=ctk.CTkFont(size=11),
            text_color="#94A3B8",
        ).pack(side="right")

        self.fig = Figure(figsize=(8, 3.6), dpi=100, facecolor="#111622")
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor("#0B0E16")
        self.ax.tick_params(colors="#64748B", labelsize=8)
        for sp in ("top", "right"):
            self.ax.spines[sp].set_visible(False)
        for sp in ("bottom", "left"):
            self.ax.spines[sp].set_color("#1E293B")
        self.ax.set_ylim(-75, 0)
        self.ax.set_xlim(-0.5, 31.5)
        self.ax.set_ylabel("dBFS", color="#64748B", fontsize=8)
        self.ax.grid(axis="y", color="#1E293B", linewidth=0.6)
        self.fig.tight_layout(pad=1.4)

        self.canvas = FigureCanvasTkAgg(self.fig, master=spec_card)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=12, pady=(4, 12))

    def _add_slider(self, parent, label: str, lo: float, hi: float, default: float, fmt: str, color: str, scale: float = 1.0):
        hdr = ctk.CTkFrame(parent, fg_color="transparent")
        hdr.pack(fill="x", padx=14, pady=(6, 0))
        ctk.CTkLabel(hdr, text=label, font=ctk.CTkFont(size=12), text_color="#CBD5E1").pack(side="left")
        val_lbl = ctk.CTkLabel(hdr, text=fmt.format(default * scale), font=ctk.CTkFont(size=12, weight="bold"), text_color=color)
        val_lbl.pack(side="right")
        var = ctk.DoubleVar(value=default)

        def on_chg(v):
            val_lbl.configure(text=fmt.format(float(v) * scale))

        ctk.CTkSlider(
            parent, from_=lo, to=hi, variable=var, command=on_chg,
            progress_color=color, button_color="#F8FAFC", button_hover_color=color, height=16
        ).pack(fill="x", padx=14, pady=(2, 6))
        return var

    def _add_switch(self, parent, label: str, default: bool):
        var = ctk.BooleanVar(value=default)
        ctk.CTkSwitch(
            parent, text=label, variable=var, font=ctk.CTkFont(size=12),
            text_color="#CBD5E1", progress_color="#0EA5E9"
        ).pack(fill="x", padx=14, pady=4)
        return var

    def _make_metric_card(self, parent, col: int, title: str, value: str, sub: str, accent: str):
        card = ctk.CTkFrame(parent, fg_color="#111622", corner_radius=12, border_width=1, border_color="#1E293B")
        card.grid(row=0, column=col, sticky="nsew", padx=(0 if col == 0 else 5, 0 if col == 3 else 5))
        ctk.CTkLabel(card, text=title, font=ctk.CTkFont(size=10, weight="bold"), text_color="#64748B", anchor="w").pack(fill="x", padx=12, pady=(10, 2))
        v_lbl = ctk.CTkLabel(card, text=value, font=ctk.CTkFont(size=16, weight="bold"), text_color=accent, anchor="w")
        v_lbl.pack(fill="x", padx=12)
        s_lbl = ctk.CTkLabel(card, text=sub, font=ctk.CTkFont(size=11), text_color="#94A3B8", anchor="w")
        s_lbl.pack(fill="x", padx=12, pady=(0, 10))
        return v_lbl, s_lbl

    def _pick_wav(self) -> None:
        path = filedialog.askopenfilename(
            title="Choose an MP3, WAV, FLAC, OGG, or M4A file to preview",
            filetypes=[
                ("Audio Files (MP3, WAV, FLAC, OGG, M4A)", "*.mp3 *.wav *.flac *.ogg *.m4a *.aac"),
                ("MP3 Audio", "*.mp3"),
                ("WAV Audio", "*.wav"),
                ("All Files", "*.*"),
            ],
        )
        if not path:
            return
        try:
            self._stop_audio()
            loaded = read_audio_stereo_float32(Path(path), SAMPLE_RATE)
            max_samples = SAMPLE_RATE * 60
            if len(loaded) > max_samples:
                self._dry = loaded[:max_samples].copy()
                self._source_name = f"{Path(path).name} (first 60s)"
            else:
                self._dry = loaded
                self._source_name = Path(path).name
            self.src_label.configure(text=self._source_name)
            self._run_process_async()
        except Exception as exc:
            messagebox.showerror("Cannot Load Audio File", str(exc))

    def _use_demo(self) -> None:
        self._stop_audio()
        self._dry = generate_demo_track(6.0, SAMPLE_RATE)
        self._source_name = "Built-in 6s Musical Demo (Am7 -> Fmaj7 + kick -> Cmaj7)"
        self.src_label.configure(text=self._source_name)
        self._run_process_async()

    def _run_process_async(self) -> None:
        if self._busy:
            return
        self._busy = True
        self._stop_audio()
        self.btn_process.configure(state="disabled", text="Processing...")
        self.badge_label.configure(text="PROCESSING", text_color="#FBBF24", fg_color="#451A03")

        params = dict(
            boost_db=float(self.var_boost.get()),
            bass_punch=float(self.var_bass.get()),
            spatial_width=float(self.var_width.get()),
            vocal_clarity=float(self.var_vocal.get()),
            output_profile=self.var_output.get(),
            dynamic_loudness=bool(self.var_dyn_loud.get()),
            fast_deess=bool(self.var_deess.get()),
            night_mode=bool(self.var_night.get()),
            dolby_dialogue=bool(self.var_dolby.get()),
            crossfeed=bool(self.var_cf.get()),
            atmos_enabled=bool(self.var_atmos.get()),
        )
        dry_copy = self._dry.copy()

        def worker():
            try:
                wet, metrics = process_preview(dry_copy, **params)
                n_trim = len(wet)
                self._play_gen += 1
                old_before, old_after = self._before_wav, self._after_wav
                new_before = self._tmp_dir / f"preview_before_{self._play_gen}.wav"
                new_after = self._tmp_dir / f"preview_after_{self._play_gen}.wav"
                write_wav_stereo_int16(new_before, dry_copy[:n_trim], SAMPLE_RATE)
                write_wav_stereo_int16(new_after, wet, SAMPLE_RATE)
                self._before_wav, self._after_wav = new_before, new_after
                for old_f in (old_before, old_after):
                    try:
                        if old_f.exists():
                            old_f.unlink()
                    except Exception:
                        pass
                self.root.after(0, lambda: self._on_process_done(wet, metrics))
            except Exception as exc:
                self.root.after(0, lambda: self._on_process_error(str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _on_process_done(self, wet: np.ndarray, m: dict) -> None:
        self._wet = wet
        self._busy = False
        self.btn_process.configure(state="normal", text="Apply & Re-Preview")

        ceil_ok = m["wet_peak_lin"] <= LIMITER_CEILING_LINEAR + 1e-4
        self.badge_label.configure(
            text="ZERO CLIPPING" if ceil_ok else "CHECK CEILING",
            text_color="#34D399" if ceil_ok else "#FB7185",
            fg_color="#064E3B" if ceil_ok else "#4C0519",
        )
        self.status_label.configure(
            text=f"{m['duration_sec']:.1f}s preview ready  •  Crest auto-scale: {m['auto_scale_min']*100:.0f}%–{m['auto_scale_max']*100:.0f}%  •  Output: {self.var_output.get().title()}"
        )

        self.card_peak[0].configure(text=f"{m['wet_peak_db']:+.2f} dBFS")
        self.card_peak[1].configure(text=f"From {m['dry_peak_db']:+.2f} • {m['clipped']} clips")

        self.card_loud[0].configure(text=f"{m['dry_rms_db']:+.1f} → {m['wet_rms_db']:+.1f} dB")
        self.card_loud[1].configure(text=f"K-weighted: {m['lufs_end']:.1f} LUFS")

        self.card_prot[0].configure(text=f"Lim {m['min_lim_gr_db']:.1f} / DeE {m['min_deess_gr_db']:.1f} dB")
        self.card_prot[1].configure(text=f"DC: {m['dry_dc']:+.3f} → {m['wet_dc']:+.4f}")

        budget_ms = (BLOCK_SIZE / SAMPLE_RATE) * 1000.0
        pct = (m["avg_block_ms"] / budget_ms) * 100.0
        self.card_cpu[0].configure(text=f"{m['avg_block_ms']:.2f} ms")
        self.card_cpu[1].configure(text=f"{pct:.0f}% of {budget_ms:.2f} ms budget")

        self._draw_spectrum(m["dry_spec"], m["wet_spec"])

    def _on_process_error(self, msg: str) -> None:
        self._busy = False
        self.btn_process.configure(state="normal", text="Apply & Re-Preview")
        self.badge_label.configure(text="ERROR", text_color="#FB7185", fg_color="#4C0519")
        messagebox.showerror("Processing Error", msg)

    def _draw_spectrum(self, pre: np.ndarray, post: np.ndarray) -> None:
        self.ax.clear()
        self.ax.set_facecolor("#0B0E16")
        x = np.arange(len(pre))
        self.ax.bar(x - 0.18, pre + 75.0, width=0.36, bottom=-75.0, color="#334155", alpha=0.85, label="Original")
        self.ax.bar(x + 0.18, post + 75.0, width=0.36, bottom=-75.0, color="#38BDF8", alpha=0.9, label="Boosted")
        self.ax.set_ylim(-75, 0)
        self.ax.set_xlim(-0.8, len(pre) - 0.2)
        ticks = [0, 6, 12, 18, 24, 31]
        labels = ["30", "120", "450", "1.6k", "6k", "18k"]
        self.ax.set_xticks(ticks)
        self.ax.set_xticklabels(labels, color="#64748B", fontsize=8)
        self.ax.tick_params(axis="y", colors="#64748B", labelsize=8)
        self.ax.set_ylabel("dBFS", color="#64748B", fontsize=8)
        self.ax.grid(axis="y", color="#1E293B", linewidth=0.6)
        for sp in ("top", "right"):
            self.ax.spines[sp].set_visible(False)
        for sp in ("bottom", "left"):
            self.ax.spines[sp].set_color("#1E293B")
        self.fig.tight_layout(pad=1.2)
        self.canvas.draw_idle()

    def _refresh_devices(self) -> None:
        self._selected_dev_map.clear()
        labels: List[str] = ["System Default"]
        try:
            import sounddevice as sd

            devices = sd.query_devices()
            hostapis = sd.query_hostapis()
            default_out = sd.default.device[1] if isinstance(sd.default.device, (list, tuple)) else sd.default.device
            entries: List[Tuple[int, int, str, int, float]] = []
            for idx, dev in enumerate(devices):
                if int(dev.get("max_output_channels", 0)) <= 0:
                    continue
                name = str(dev.get("name", f"Output {idx}"))
                if "cable" in name.lower():
                    continue
                api_name = ""
                try:
                    api_name = str(hostapis[int(dev["hostapi"])].get("name", ""))
                except Exception:
                    pass
                api_lo = api_name.lower()
                # Skip WDM-KS (commonly rejects shared playback on Windows laptops & headsets)
                if "wdm-ks" in api_lo:
                    continue
                # Prefer MME & DirectSound first (most reliable for wired, USB & Bluetooth headphones)
                if "mme" in api_lo:
                    rank = 0
                elif "directsound" in api_lo:
                    rank = 1
                elif "wasapi" in api_lo:
                    rank = 2
                else:
                    rank = 3
                sr = float(dev.get("default_samplerate", SAMPLE_RATE))
                prefix = "★ " if idx == default_out else ""
                tag = f" [{api_name}]" if api_name else ""
                label = f"{prefix}{name}{tag} (#{idx})"
                entries.append((0 if idx == default_out else 1, rank, label, idx, sr))

            entries.sort(key=lambda item: (item[0], item[1], item[2]))
            for _, _, label, idx, sr in entries:
                if label not in self._selected_dev_map:
                    self._selected_dev_map[label] = (idx, sr)
                    labels.append(label)

            default_label = next(
                (lbl for lbl, (i, _) in self._selected_dev_map.items() if i == default_out),
                labels[1] if len(labels) > 1 else "System Default",
            )
            self.device_menu.configure(values=labels)
            current = self.var_device.get()
            if current in labels and current != "System Default":
                self.var_device.set(current)
            else:
                self.var_device.set(default_label)
        except Exception:
            self.device_menu.configure(values=["System Default (winsound fallback)"])
            self.var_device.set("System Default (winsound fallback)")

    @staticmethod
    def _resample_for_device(stereo: np.ndarray, target_sr: int) -> np.ndarray:
        if target_sr == SAMPLE_RATE or len(stereo) < 2:
            return np.ascontiguousarray(stereo, dtype=np.float32)
        new_len = int(round(len(stereo) * target_sr / SAMPLE_RATE))
        old_x = np.linspace(0.0, 1.0, len(stereo), dtype=np.float64)
        new_x = np.linspace(0.0, 1.0, new_len, dtype=np.float64)
        l = np.interp(new_x, old_x, stereo[:, 0]).astype(np.float32)
        r = np.interp(new_x, old_x, stereo[:, 1]).astype(np.float32)
        return np.ascontiguousarray(np.stack([l, r], axis=1), dtype=np.float32)

    def _play_test_beep(self) -> None:
        """Play a loud, clear Left -> Right -> Center chime on the selected output device."""
        dur = 1.05
        n = int(SAMPLE_RATE * dur)
        t = np.arange(n, dtype=np.float32) / SAMPLE_RATE
        out = np.zeros((n, 2), dtype=np.float32)
        # Left beep (0.00-0.30s, 523 Hz)
        m1 = t < 0.30
        e1 = np.sin(math.pi * t[m1] / 0.30)
        out[m1, 0] = 0.55 * np.sin(2.0 * math.pi * 523.25 * t[m1]) * e1
        # Right beep (0.35-0.65s, 659 Hz)
        m2 = (t >= 0.35) & (t < 0.65)
        e2 = np.sin(math.pi * (t[m2] - 0.35) / 0.30)
        out[m2, 1] = 0.55 * np.sin(2.0 * math.pi * 659.25 * (t[m2] - 0.35)) * e2
        # Both beep (0.70-1.00s, 784 Hz)
        m3 = (t >= 0.70) & (t < 1.00)
        e3 = np.sin(math.pi * (t[m3] - 0.70) / 0.30)
        s3 = 0.45 * np.sin(2.0 * math.pi * 783.99 * (t[m3] - 0.70)) * e3
        out[m3, 0] = s3
        out[m3, 1] = s3

        beep_wav = self._tmp_dir / "test_beep_lr.wav"
        try:
            write_wav_stereo_int16(beep_wav, out, SAMPLE_RATE)
        except Exception:
            pass
        self._play_array(out, beep_wav, "TEST CHIME (Left → Right → Both)")

    def _play_array(self, data: Optional[np.ndarray], fallback_wav: Path, label: str) -> None:
        if data is None or len(data) == 0:
            self.status_label.configure(text="Still processing — wait a second and try again.")
            return
        self._stop_audio()
        # 1) Prefer sounddevice straight from RAM with 3-step fallback (48k -> device rate -> default)
        errors: List[str] = []
        try:
            import sounddevice as sd

            choice = self.var_device.get()
            dev_info = self._selected_dev_map.get(choice)
            dev_idx: Optional[int] = dev_info[0] if dev_info else None
            dev_sr = int(round(dev_info[1])) if dev_info else SAMPLE_RATE
            attempts: List[Tuple[Optional[int], int, str]] = [(dev_idx, SAMPLE_RATE, choice)]
            if dev_sr != SAMPLE_RATE and dev_sr >= 8000:
                attempts.append((dev_idx, dev_sr, f"{choice} [native {dev_sr} Hz]"))
            if dev_idx is not None:
                attempts.append((None, SAMPLE_RATE, "System Default"))
            for try_dev, try_sr, desc in attempts:
                try:
                    audio = self._resample_for_device(data, try_sr)
                    sd.play(audio, try_sr, device=try_dev, blocking=False)
                    self._playing = True
                    pk = float(np.max(np.abs(audio)))
                    self.status_label.configure(text=f"Playing {label} on {desc} @ {try_sr} Hz (peak {pk:.2f})")
                    return
                except Exception as exc:
                    errors.append(f"{desc} @ {try_sr}: {exc}")
        except Exception as sd_exc:
            errors.append(f"sounddevice: {sd_exc}")

        # 2) Fallback to built-in Windows winsound using the saved WAV file
        if _HAS_WINSOUND and fallback_wav.is_file():
            try:
                winsound.PlaySound(str(fallback_wav), winsound.SND_FILENAME | winsound.SND_ASYNC)
                self._playing = True
                self.status_label.configure(text=f"Playing {label} via Windows default output (winsound)")
                return
            except Exception as ws_exc:
                errors.append(f"winsound: {ws_exc}")

        messagebox.showerror(
            "Playback Failed",
            "Could not play audio on any device.\n\n"
            + "\n".join(errors[-4:])
            + "\n\nClick Refresh, choose an [MME] or [Windows DirectSound] device for your Headphones/Speakers, or use 'Save After WAV...'.",
        )

    def _stop_audio(self) -> None:
        try:
            import sounddevice as sd

            sd.stop()
        except Exception:
            pass
        if _HAS_WINSOUND:
            try:
                winsound.PlaySound(None, winsound.SND_PURGE)
            except Exception:
                pass
        self._playing = False

    def _save_wav(self) -> None:
        if self._wet is None:
            return
        dest = filedialog.asksaveasfilename(
            title="Save Boosted Preview WAV",
            defaultextension=".wav",
            initialfile="adaptive_audio_after.wav",
            filetypes=[("WAV Audio", "*.wav")],
        )
        if dest:
            write_wav_stereo_int16(Path(dest), self._wet, SAMPLE_RATE)
            self.status_label.configure(text=f"Saved boosted WAV to {Path(dest).name}")

    def _on_close(self) -> None:
        self._stop_audio()
        for f in self._tmp_dir.glob("preview_*.wav"):
            try:
                f.unlink()
            except Exception:
                pass
        try:
            self._tmp_dir.rmdir()
        except Exception:
            pass
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    if not _HAS_GUI:
        print("Missing GUI packages. Run: pip install numpy customtkinter matplotlib")
        sys.exit(1)
    wav_arg = Path(sys.argv[1]).expanduser().resolve() if len(sys.argv) > 1 else None
    LocalPreviewApp(wav_arg).run()


if __name__ == "__main__":
    main()
