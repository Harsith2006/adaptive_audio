"""
Modern Nahimic-inspired dark desktop control dashboard using CustomTkinter.

Features:
  - Slim left navigation rail with Audio / Equalizer / Settings views feel.
  - Hero active sound profile card + 6 clickable profile tiles with live AI bars.
  - Modern rounded enhancer cards: Bass Boost, Surround Sound, Voice Clarity,
    Night Leveler, and Headphone Crossfeed toggles + sliders.
  - Live 32-band FFT spectrum visualizer (Pre-DSP vs Post-DSP).
  - Instant A/B Compare toggle, Output Device dropdown, and JSON preset Save/Load.
"""

from __future__ import annotations

from pathlib import Path
from tkinter import filedialog
from typing import Callable, List
import numpy as np

from config import OUTPUT_PROFILES, PROFILE_NAMES, PROFILES, UserControls, parse_autoeq_to_10band_offsets

try:
    import customtkinter as ctk  # type: ignore
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # type: ignore
    from matplotlib.figure import Figure  # type: ignore

    _HAS_GUI = True
except ImportError:
    _HAS_GUI = False


PROFILE_ACCENTS = ("#38BDF8", "#818CF8", "#34D399", "#FB7185", "#FBBF24", "#A78BFA")


class AdaptiveAudioDashboard:
    """Modern Nahimic-style CustomTkinter dashboard synchronized with the DSP engine."""

    def __init__(
        self,
        controls: UserControls,
        output_devices: List[dict],
        get_telemetry: Callable[[], dict],
        on_output_change: Callable[[int], None],
        on_close: Callable[[], None],
    ) -> None:
        if not _HAS_GUI:
            raise RuntimeError("Install customtkinter and matplotlib to launch the GUI dashboard.")

        self.controls = controls
        self.output_devices = output_devices
        self.get_telemetry = get_telemetry
        self.on_output_change = on_output_change
        self.on_close = on_close

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("dark-blue")

        self.root = ctk.CTk()
        self.root.title("Adaptive Audio Engine")
        self.root.geometry("1320x820")
        self.root.configure(fg_color="#080A10")
        self.root.protocol("WM_DELETE_WINDOW", self._handle_close)

        self._profile_cards: List[ctk.CTkFrame] = []
        self._profile_bars: List[ctk.CTkProgressBar] = []
        self._profile_pcts: List[ctk.CTkLabel] = []

        self._build_layout()
        self._schedule_refresh()

    def _build_layout(self) -> None:
        self.root.grid_columnconfigure(0, weight=0, minsize=230)
        self.root.grid_columnconfigure(1, weight=1)
        self.root.grid_rowconfigure(0, weight=1)

        # Slim Left Sidebar Rail
        sidebar = ctk.CTkFrame(self.root, fg_color="#0B0E16", corner_radius=0)
        sidebar.grid(row=0, column=0, sticky="nsew")

        ctk.CTkLabel(
            sidebar,
            text="Adaptive Audio",
            font=ctk.CTkFont(family="Segoe UI", size=20, weight="bold"),
            text_color="#F8FAFC",
            anchor="w",
        ).pack(fill="x", padx=22, pady=(26, 2))
        ctk.CTkLabel(
            sidebar,
            text="48 kHz Studio Engine",
            font=ctk.CTkFont(family="Segoe UI", size=12),
            text_color="#64748B",
            anchor="w",
        ).pack(fill="x", padx=22, pady=(0, 24))

        ctk.CTkLabel(sidebar, text="Output Device", text_color="#94A3B8", anchor="w", font=ctk.CTkFont(size=12)).pack(
            fill="x", padx=22, pady=(6, 4)
        )
        dev_names = [f"[{d['index']}] {d['name'][:26]}" for d in self.output_devices] or ["Default Output"]
        self.device_menu = ctk.CTkOptionMenu(
            sidebar,
            values=dev_names,
            command=self._select_device,
            fg_color="#131926",
            button_color="#1F2940",
            corner_radius=10,
        )
        self.device_menu.pack(fill="x", padx=20, pady=(0, 20))

        self.auto_switch = ctk.CTkSwitch(
            sidebar,
            text="Smart Auto-AI Mode",
            command=self._on_auto_toggle,
            progress_color="#38BDF8",
            font=ctk.CTkFont(size=13, weight="bold"),
        )
        if self.controls.auto_mode:
            self.auto_switch.select()
        self.auto_switch.pack(fill="x", padx=22, pady=(0, 14))

        self.dolby_var = ctk.BooleanVar(value=self.controls.dolby_dialogue)
        ctk.CTkSwitch(
            sidebar,
            text="Dolby-Style Voice Boost",
            variable=self.dolby_var,
            progress_color="#34D399",
            command=lambda: setattr(self.controls, "dolby_dialogue", bool(self.dolby_var.get())),
        ).pack(fill="x", padx=22, pady=8)

        self.night_var = ctk.BooleanVar(value=self.controls.night_mode)
        ctk.CTkSwitch(
            sidebar,
            text="Night Leveler",
            variable=self.night_var,
            progress_color="#F59E0B",
            command=lambda: setattr(self.controls, "night_mode", bool(self.night_var.get())),
        ).pack(fill="x", padx=22, pady=8)

        self.cf_var = ctk.BooleanVar(value=self.controls.headphone_crossfeed)
        ctk.CTkSwitch(
            sidebar,
            text="Headphone Crossfeed",
            variable=self.cf_var,
            progress_color="#818CF8",
            command=lambda: setattr(self.controls, "headphone_crossfeed", bool(self.cf_var.get())),
        ).pack(fill="x", padx=22, pady=8)

        self.fm_var = ctk.BooleanVar(value=self.controls.dynamic_loudness)
        ctk.CTkSwitch(
            sidebar,
            text="Smart Loudness (F–M)",
            variable=self.fm_var,
            progress_color="#A78BFA",
            command=lambda: setattr(self.controls, "dynamic_loudness", bool(self.fm_var.get())),
        ).pack(fill="x", padx=22, pady=8)

        self.deess_var = ctk.BooleanVar(value=self.controls.fast_deess)
        ctk.CTkSwitch(
            sidebar,
            text="Fast De-Ess & Tamer",
            variable=self.deess_var,
            progress_color="#34D399",
            command=lambda: setattr(self.controls, "fast_deess", bool(self.deess_var.get())),
        ).pack(fill="x", padx=22, pady=8)

        ctk.CTkLabel(
            sidebar, text="Output Tuning", text_color="#94A3B8", anchor="w", font=ctk.CTkFont(size=12)
        ).pack(fill="x", padx=22, pady=(12, 4))
        self._out_profile_map = {
            "Laptop Speakers": "laptop",
            "Headphones / IEMs": "headphones",
            "External Speakers": "speakers",
        }
        self._out_profile_rev = {v: k for k, v in self._out_profile_map.items()}
        self.output_tuning_menu = ctk.CTkOptionMenu(
            sidebar,
            values=list(self._out_profile_map.keys()),
            command=self._select_output_profile,
            fg_color="#131926",
            button_color="#1F2940",
            corner_radius=10,
        )
        self.output_tuning_menu.set(self._out_profile_rev.get(self.controls.output_profile, "External Speakers"))
        self.output_tuning_menu.pack(fill="x", padx=20, pady=(0, 8))

        ctk.CTkButton(
            sidebar,
            text="Import AutoEQ (.txt)",
            command=self._import_autoeq,
            fg_color="#131926",
            hover_color="#1D2942",
            corner_radius=10,
            height=30,
        ).pack(fill="x", padx=20, pady=(0, 6))

        # Bottom preset & bypass controls
        bottom = ctk.CTkFrame(sidebar, fg_color="transparent")
        bottom.pack(side="bottom", fill="x", padx=20, pady=22)

        self.bypass_btn = ctk.CTkButton(
            bottom,
            text="Compare: Enhanced ON",
            command=self._toggle_bypass,
            fg_color="#141C2E",
            hover_color="#1D2942",
            border_width=1,
            border_color="#38BDF8",
            corner_radius=12,
            height=38,
        )
        self.bypass_btn.pack(fill="x", pady=(0, 10))

        ctk.CTkButton(
            bottom, text="Save Preset JSON", command=self._save_preset, fg_color="#131926", corner_radius=10
        ).pack(fill="x", pady=4)
        ctk.CTkButton(
            bottom, text="Load Preset JSON", command=self._load_preset, fg_color="#131926", corner_radius=10
        ).pack(fill="x", pady=4)

        # Main Stage Area
        main = ctk.CTkScrollableFrame(self.root, fg_color="#080A10", corner_radius=0)
        main.grid(row=0, column=1, sticky="nsew", padx=20, pady=16)

        # 2 Primary Mode Buttons: Music vs Movie · Atmos-Style 3D
        mode_row = ctk.CTkFrame(main, fg_color="transparent")
        mode_row.pack(fill="x", pady=(0, 14))
        mode_row.grid_columnconfigure(0, weight=1, uniform="mode")
        mode_row.grid_columnconfigure(1, weight=1, uniform="mode")

        self.music_mode_btn = ctk.CTkButton(
            mode_row,
            text="Music Mode  ·  Natural Hi-Fi Stereo",
            height=44,
            corner_radius=14,
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color="#121928" if self.controls.listening_mode == "music" else "#0F131D",
            border_width=2,
            border_color="#38BDF8" if self.controls.listening_mode == "music" else "#1D2536",
            command=lambda: self._select_listening_mode("music"),
        )
        self.music_mode_btn.grid(row=0, column=0, sticky="ew", padx=(0, 6))

        self.movie_mode_btn = ctk.CTkButton(
            mode_row,
            text="Movie · Atmos-Style 3D  ·  Surround + Dialogue",
            height=44,
            corner_radius=14,
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color="#171429" if self.controls.listening_mode == "movie_atmos" else "#0F131D",
            border_width=2,
            border_color="#A78BFA" if self.controls.listening_mode == "movie_atmos" else "#1D2536",
            command=lambda: self._select_listening_mode("movie_atmos"),
        )
        self.movie_mode_btn.grid(row=0, column=1, sticky="ew", padx=(6, 0))

        # Hero Active Profile Card
        hero = ctk.CTkFrame(main, fg_color="#0F131D", border_width=1, border_color="#1F2940", corner_radius=18)
        hero.pack(fill="x", pady=(0, 16))

        self.hero_kicker = ctk.CTkLabel(
            hero,
            text="Smart Auto-AI Active  ·  48 kHz Stereo  ·  4× True-Peak Limiter",
            text_color="#94A3B8",
            font=ctk.CTkFont(size=12),
            anchor="w",
        )
        self.hero_kicker.pack(fill="x", padx=24, pady=(18, 2))

        self.hero_title = ctk.CTkLabel(
            hero,
            text=PROFILES[0].name,
            text_color="#F8FAFC",
            font=ctk.CTkFont(family="Segoe UI", size=28, weight="bold"),
            anchor="w",
        )
        self.hero_title.pack(fill="x", padx=24, pady=(0, 2))

        self.hero_desc = ctk.CTkLabel(
            hero,
            text=PROFILES[0].description,
            text_color="#CBD5E1",
            font=ctk.CTkFont(size=13),
            anchor="w",
        )
        self.hero_desc.pack(fill="x", padx=24, pady=(0, 18))

        # 6 Clickable Profile Preset Tiles
        tiles_row = ctk.CTkFrame(main, fg_color="transparent")
        tiles_row.pack(fill="x", pady=(0, 16))
        for i in range(6):
            tiles_row.grid_columnconfigure(i, weight=1, uniform="prof")

        for idx, prof in enumerate(PROFILES):
            accent = PROFILE_ACCENTS[idx]
            card = ctk.CTkFrame(
                tiles_row, fg_color="#0F131D", border_width=1, border_color="#1D2536", corner_radius=14
            )
            card.grid(row=0, column=idx, sticky="nsew", padx=(0 if idx == 0 else 5, 0 if idx == 5 else 5))

            btn = ctk.CTkButton(
                card,
                text=prof.name.split("/")[0].strip(),
                fg_color="transparent",
                hover_color="#171F31",
                text_color="#F1F5F9",
                font=ctk.CTkFont(size=13, weight="bold"),
                height=34,
                command=lambda i=idx: self._select_manual_profile(i),
            )
            btn.pack(fill="x", padx=8, pady=(10, 4))

            bar = ctk.CTkProgressBar(card, height=6, progress_color=accent, fg_color="#1D2536")
            bar.set(0.0)
            bar.pack(fill="x", padx=12, pady=(2, 4))

            pct = ctk.CTkLabel(card, text="0%", font=ctk.CTkFont(family="Consolas", size=11), text_color="#94A3B8")
            pct.pack(pady=(0, 10))

            self._profile_cards.append(card)
            self._profile_bars.append(bar)
            self._profile_pcts.append(pct)

        # Enhancer Cards (Bass, Surround, Voice Clarity, Volume Boost)
        enh_row = ctk.CTkFrame(main, fg_color="transparent")
        enh_row.pack(fill="x", pady=(0, 16))
        for i in range(4):
            enh_row.grid_columnconfigure(i, weight=1, uniform="enh")

        self.bass_slider, self.bass_lbl = self._make_enhancer_card(
            enh_row, 0, "Bass Boost", "Harmonic sub-bass punch", "#38BDF8",
            self.controls.bass_punch * 100.0, self._on_bass_change,
        )
        self.width_slider, self.width_lbl = self._make_enhancer_card(
            enh_row, 1, "Surround Sound", "3D stereo width above 150 Hz", "#818CF8",
            self.controls.spatial_width * 100.0, self._on_width_change,
        )
        self.vocal_slider, self.vocal_lbl = self._make_enhancer_card(
            enh_row, 2, "Voice Clarity", "Natural center dialogue & warmth", "#34D399",
            self.controls.vocal_clarity * 100.0, self._on_vocal_change,
        )
        self.boost_slider, self.boost_lbl = self._make_enhancer_card(
            enh_row, 3, "Volume Boost", "Up to +18 dB quiet movie lift", "#F59E0B",
            (self.controls.loudness_boost_db / 18.0) * 100.0, self._on_boost_change,
        )
        self.boost_lbl.configure(text=f"+{self.controls.loudness_boost_db:.1f} dB")

        # Live Spectrum Card
        fft_card = ctk.CTkFrame(main, fg_color="#0F131D", border_width=1, border_color="#1F2940", corner_radius=18)
        fft_card.pack(fill="both", expand=True)

        self.metrics_lbl = ctk.CTkLabel(
            fft_card,
            text="Live Acoustic Response  ·  Block: 0.00 ms  ·  Crest: 12.0 dB  ·  Limiter GR: 0.0 dB",
            text_color="#94A3B8",
            font=ctk.CTkFont(family="Consolas", size=11),
            anchor="w",
        )
        self.metrics_lbl.pack(fill="x", padx=20, pady=(14, 4))

        self.fig = Figure(figsize=(8.6, 3.0), dpi=100, facecolor="#0F131D")
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor("#0F131D")
        self.ax.set_ylim(-75, 0)
        self.ax.set_xlim(-0.6, 31.6)
        self.ax.axis("off")

        x = np.arange(32)
        self.bars_pre = self.ax.bar(x, np.full(32, 2.0), width=0.68, color="#1D273B", bottom=-75.0)
        self.bars_post = self.ax.bar(x, np.full(32, 2.0), width=0.68, color="#38BDF8", bottom=-75.0, alpha=0.92)
        self.fig.tight_layout(pad=0.6)

        self.canvas = FigureCanvasTkAgg(self.fig, master=fft_card)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=14, pady=(0, 14))

    def _make_enhancer_card(self, parent, col: int, title: str, subtitle: str, accent: str, init_val: float, cmd):
        card = ctk.CTkFrame(parent, fg_color="#0F131D", border_width=1, border_color="#1F2940", corner_radius=16)
        card.grid(row=0, column=col, sticky="nsew", padx=(0 if col == 0 else 5, 0 if col == 3 else 5))

        top = ctk.CTkFrame(card, fg_color="transparent")
        top.pack(fill="x", padx=18, pady=(16, 2))
        ctk.CTkLabel(top, text=title, font=ctk.CTkFont(size=15, weight="bold"), text_color="#F8FAFC").pack(side="left")
        val_lbl = ctk.CTkLabel(
            top, text=f"{int(init_val)}%", font=ctk.CTkFont(family="Consolas", size=16, weight="bold"), text_color=accent
        )
        val_lbl.pack(side="right")

        ctk.CTkLabel(card, text=subtitle, text_color="#94A3B8", font=ctk.CTkFont(size=12), anchor="w").pack(
            fill="x", padx=18, pady=(0, 14)
        )
        slider = ctk.CTkSlider(
            card, from_=0, to=100, command=cmd, progress_color=accent, button_color="#F8FAFC", height=16
        )
        slider.set(init_val)
        slider.pack(fill="x", padx=18, pady=(0, 18))
        return slider, val_lbl

    def _on_bass_change(self, val: float) -> None:
        self.controls.bass_punch = float(val) / 100.0
        self.bass_lbl.configure(text=f"{int(val)}%")

    def _on_width_change(self, val: float) -> None:
        self.controls.spatial_width = float(val) / 100.0
        self.width_lbl.configure(text=f"{int(val)}%")

    def _on_vocal_change(self, val: float) -> None:
        self.controls.vocal_clarity = float(val) / 100.0
        self.vocal_lbl.configure(text=f"{int(val)}%")

    def _on_boost_change(self, val: float) -> None:
        db = (float(val) / 100.0) * 18.0
        self.controls.loudness_boost_db = db
        self.boost_lbl.configure(text=f"+{db:.1f} dB")

    def _select_listening_mode(self, mode: str) -> None:
        self.controls.listening_mode = mode
        if mode == "music":
            self.controls.auto_mode = True
            self.controls.bass_punch = 0.62
            self.controls.spatial_width = 0.58
            self.controls.vocal_clarity = 0.50
            self.controls.dolby_dialogue = False
            self.auto_switch.select()
            self.music_mode_btn.configure(fg_color="#121928", border_color="#38BDF8")
            self.movie_mode_btn.configure(fg_color="#0F131D", border_color="#1D2536")
        else:
            self.controls.auto_mode = False
            self.controls.manual_profile_index = 5
            self.controls.bass_punch = 0.68
            self.controls.spatial_width = 0.85
            self.controls.vocal_clarity = 0.72
            self.controls.dolby_dialogue = True
            self.controls.night_mode = True
            self.controls.loudness_boost_db = max(self.controls.loudness_boost_db, 6.0)
            self.auto_switch.deselect()
            self.music_mode_btn.configure(fg_color="#0F131D", border_color="#1D2536")
            self.movie_mode_btn.configure(fg_color="#171429", border_color="#A78BFA")

        self.bass_slider.set(self.controls.bass_punch * 100.0)
        self.bass_lbl.configure(text=f"{int(self.controls.bass_punch * 100)}%")
        self.width_slider.set(self.controls.spatial_width * 100.0)
        self.width_lbl.configure(text=f"{int(self.controls.spatial_width * 100)}%")
        self.vocal_slider.set(self.controls.vocal_clarity * 100.0)
        self.vocal_lbl.configure(text=f"{int(self.controls.vocal_clarity * 100)}%")
        self.boost_slider.set((self.controls.loudness_boost_db / 18.0) * 100.0)
        self.boost_lbl.configure(text=f"+{self.controls.loudness_boost_db:.1f} dB")
        self.dolby_var.set(self.controls.dolby_dialogue)
        self.night_var.set(self.controls.night_mode)

    def _on_auto_toggle(self) -> None:
        self.controls.auto_mode = bool(self.auto_switch.get())

    def _select_manual_profile(self, idx: int) -> None:
        self.controls.auto_mode = False
        self.controls.manual_profile_index = idx
        self.auto_switch.deselect()

    def _toggle_bypass(self) -> None:
        self.controls.bypass = not self.controls.bypass
        if self.controls.bypass:
            self.bypass_btn.configure(text="Compare: Original Raw", border_color="#F59E0B", text_color="#FBBF24")
        else:
            self.bypass_btn.configure(text="Compare: Enhanced ON", border_color="#38BDF8", text_color="#F8FAFC")

    def _select_device(self, choice: str) -> None:
        try:
            idx = int(choice.split("]")[0].lstrip("["))
            self.on_output_change(idx)
        except Exception:
            pass

    def _select_output_profile(self, choice: str) -> None:
        key = self._out_profile_map.get(choice, "speakers")
        self.controls.output_profile = key
        if key == "laptop":
            self.controls.headphone_crossfeed = False
            self.cf_var.set(False)

    def _import_autoeq(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("AutoEQ / Text", "*.txt *.csv"), ("All Files", "*.*")])
        if not path:
            return
        try:
            raw = Path(path).read_text(encoding="utf-8", errors="ignore")
            parsed = parse_autoeq_to_10band_offsets(raw)
            if parsed is not None:
                offsets, _cnt, _label = parsed
                self.controls.eq_user_offset_db = offsets
        except Exception:
            pass

    def _save_preset(self) -> None:
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON Preset", "*.json")])
        if path:
            self.controls.save_json(path)

    def _load_preset(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("JSON Preset", "*.json")])
        if path:
            self.controls.load_json(path)
            self.bass_slider.set(self.controls.bass_punch * 100.0)
            self.bass_lbl.configure(text=f"{int(self.controls.bass_punch * 100)}%")
            self.width_slider.set(self.controls.spatial_width * 100.0)
            self.width_lbl.configure(text=f"{int(self.controls.spatial_width * 100)}%")
            self.vocal_slider.set(self.controls.vocal_clarity * 100.0)
            self.vocal_lbl.configure(text=f"{int(self.controls.vocal_clarity * 100)}%")
            self.boost_slider.set((self.controls.loudness_boost_db / 18.0) * 100.0)
            self.boost_lbl.configure(text=f"+{self.controls.loudness_boost_db:.1f} dB")
            self.dolby_var.set(self.controls.dolby_dialogue)
            self.night_var.set(self.controls.night_mode)
            self.cf_var.set(self.controls.headphone_crossfeed)
            self.fm_var.set(self.controls.dynamic_loudness)
            self.deess_var.set(self.controls.fast_deess)
            if self.controls.output_profile in OUTPUT_PROFILES:
                self.output_tuning_menu.set(
                    self._out_profile_rev.get(self.controls.output_profile, "External Speakers")
                )
            is_movie = self.controls.listening_mode == "movie_atmos"
            self.music_mode_btn.configure(
                fg_color="#0F131D" if is_movie else "#121928",
                border_color="#1D2536" if is_movie else "#38BDF8",
            )
            self.movie_mode_btn.configure(
                fg_color="#171429" if is_movie else "#0F131D",
                border_color="#A78BFA" if is_movie else "#1D2536",
            )
            if self.controls.auto_mode:
                self.auto_switch.select()
            else:
                self.auto_switch.deselect()

    def _schedule_refresh(self) -> None:
        data = self.get_telemetry()
        pre_spec = data.get("pre_spectrum_db")
        post_spec = data.get("post_spectrum_db")
        if pre_spec is not None and post_spec is not None:
            for b, v in zip(self.bars_pre, pre_spec):
                b.set_height(max(2.0, float(v) + 75.0))
            for b, v in zip(self.bars_post, post_spec):
                b.set_height(max(2.0, float(v) + 75.0))
            self.canvas.draw_idle()

        probs = data.get("probabilities", [0.0] * len(PROFILE_NAMES))
        dom_idx = int(data.get("dominant_index", 0))
        prof = PROFILES[dom_idx]
        mode_lbl = "Smart Auto-AI Active" if self.controls.auto_mode else "Custom Manual Profile"
        self.hero_kicker.configure(text=f"{mode_lbl}  ·  48 kHz Stereo  ·  4× True-Peak Limiter")
        self.hero_title.configure(text=prof.name)
        self.hero_desc.configure(text=prof.description)

        for idx, (card, bar, pct) in enumerate(zip(self._profile_cards, self._profile_bars, self._profile_pcts)):
            val = float(probs[idx]) if self.controls.auto_mode else (1.0 if idx == dom_idx else 0.0)
            bar.set(val)
            pct.configure(text=f"{val * 100.0:.0f}%")
            card.configure(border_color=PROFILE_ACCENTS[idx] if idx == dom_idx else "#1D2536")

        self.metrics_lbl.configure(
            text=(
                f"Live Acoustic Response  ·  "
                f"Block: {data.get('block_ms', 0.0):.2f} ms  ·  "
                f"Crest: {data.get('crest_db', 0.0):.1f} dB  ·  "
                f"De-Ess: {data.get('deess_gr_db', 0.0):.1f} dB  ·  "
                f"Limiter GR: {data.get('limiter_gr_db', 0.0):.1f} dB"
            )
        )
        self.root.after(75, self._schedule_refresh)

    def _handle_close(self) -> None:
        self.on_close()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()
