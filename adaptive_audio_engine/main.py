"""
Adaptive Audio Engine - Real-Time Entry Point.

Intercepts stereo 48 kHz system audio from VB-Cable ("CABLE Output"), executes
the zero-allocation fixed-point-ready DSP chain on a lock-free audio callback,
runs 500 ms AI profile inference on a background thread, and launches the
dark-mode CustomTkinter control dashboard.
"""

from __future__ import annotations

import sys
import time
import numpy as np

from ai.classifier import AudioClassifierWorker, LockFreeStereoRingBuffer
from check_devices import discover_devices
from config import BLOCK_SIZE, CHANNELS, PROFILES, SAMPLE_RATE, UserControls
from dsp.bass_enhancer import HarmonicBassEnhancer
from dsp.biquad import TenBandParametricEQ
from dsp.dynamics import DynamicsProcessor
from dsp.spatializer import Spatializer

try:
    import sounddevice as sd
except ImportError:
    sd = None


class RealTimeAudioEngine:
    """
    Coordinates the lock-free audio callback thread and background AI worker.

    Audio Callback Contract:
      - Zero heap allocations
      - Zero file I/O
      - Zero locks / mutexes
    """

    def __init__(self, controls: UserControls, input_idx: int, output_idx: int) -> None:
        self.controls = controls
        self.input_idx = input_idx
        self.output_idx = output_idx

        # DSP modules (golden reference chain)
        self.eq = TenBandParametricEQ(SAMPLE_RATE)
        self.bass = HarmonicBassEnhancer(SAMPLE_RATE, BLOCK_SIZE)
        self.spatial = Spatializer(SAMPLE_RATE)
        self.dynamics = DynamicsProcessor(SAMPLE_RATE)

        # AI ring buffer & background worker (500 ms inference)
        self.ring_buffer = LockFreeStereoRingBuffer()
        self.classifier = AudioClassifierWorker(self.ring_buffer, SAMPLE_RATE)

        # Pre-allocated scratch buffers for zero-allocation callback
        self._work_buf = np.zeros((BLOCK_SIZE, CHANNELS), dtype=np.float32)
        self._pre_vis_buf = np.zeros((BLOCK_SIZE, CHANNELS), dtype=np.float32)
        self._post_vis_buf = np.zeros((BLOCK_SIZE, CHANNELS), dtype=np.float32)
        self._eq_buf = np.zeros(10, dtype=np.float32)
        self._hann = np.hanning(BLOCK_SIZE).astype(np.float32)

        # Precomputed log-spaced 32-band FFT bin edges
        freqs = np.fft.rfftfreq(BLOCK_SIZE, d=1.0 / SAMPLE_RATE)
        edges = np.geomspace(30.0, 20_000.0, 33)
        self._band_masks = [
            np.where((freqs >= edges[i]) & (freqs < edges[i + 1]))[0] for i in range(32)
        ]

        # Lightweight loudness matcher for honest A/B Bypass comparison
        self._pre_rms = 0.05
        self._post_rms = 0.05
        self.last_block_ms = 0.0
        self.xrun_count = 0
        self._stream = None

    def _compute_32_band_db(self, stereo_buf: np.ndarray) -> np.ndarray:
        """Run outside the audio callback (UI thread) to avoid callback overhead."""
        mono = 0.5 * (stereo_buf[:, 0] + stereo_buf[:, 1]) * self._hann
        mag = np.abs(np.fft.rfft(mono)) / (BLOCK_SIZE * 0.5)
        out = np.full(32, -75.0, dtype=np.float32)
        for i, idxs in enumerate(self._band_masks):
            if len(idxs) > 0:
                val = float(np.mean(mag[idxs]))
                out[i] = max(-75.0, min(0.0, 20.0 * np.log10(val + 1e-6)))
        return out

    def audio_callback(self, indata: np.ndarray, outdata: np.ndarray, frames: int, time_info, status) -> None:
        """Zero-allocation, lock-free real-time audio processing callback."""
        t0 = time.perf_counter()
        if status:
            self.xrun_count += 1

        n = min(frames, BLOCK_SIZE)
        work = self._work_buf
        work[:n, :] = indata[:n, :]

        # Push raw audio into SPSC ring buffer for the background AI thread
        self.ring_buffer.push_block(work, n)
        self._pre_vis_buf[:n, :] = work[:n, :]

        # Compute target DSP parameters (atomic attribute read, no lock)
        ctrl = self.controls
        if ctrl.auto_mode:
            blended = self.classifier.latest
            target_eq = blended.eq_gains_db
            bass_amt = blended.bass_drive * (0.4 + 1.2 * ctrl.bass_punch)
            width_amt = blended.spatial_width * (0.4 + 1.2 * ctrl.spatial_width)
            clarity_amt = blended.vocal_clarity * (0.4 + 1.2 * ctrl.vocal_clarity)
            comp_amt = blended.compression_amount
        else:
            prof = PROFILES[ctrl.manual_profile_index]
            target_eq = prof.eq_gains_db
            bass_amt = prof.bass_drive * (0.4 + 1.2 * ctrl.bass_punch)
            width_amt = prof.spatial_width * (0.4 + 1.2 * ctrl.spatial_width)
            clarity_amt = prof.vocal_clarity * (0.4 + 1.2 * ctrl.vocal_clarity)
            comp_amt = prof.compression_amount

        # Merge profile EQ + user trims + Dolby-style voice clarity + anti-hiss / de-esser ("sss" suppression)
        eq_buf = self._eq_buf
        clarity = max(0.0, min(1.0, float(ctrl.vocal_clarity)))
        eff_clarity = min(1.25, clarity + (0.25 if ctrl.dolby_dialogue else 0.0))
        boost_norm = max(0.0, min(1.0, float(ctrl.loudness_boost_db) / 18.0))
        # Estimate dynamic sibilance from the AI thread's 6-band ratios (presence + air)
        ai_feat = self.classifier.latest.features
        sib_cut = 0.0
        if ai_feat is not None:
            air_e = float(ai_feat.band_ratios[5])
            if air_e > 0.16:
                sib_cut = min(2.5, (air_e - 0.16) * 10.0)

        genre_eq_amt = max(0.0, min(1.0, float(ctrl.genre_eq_amount)))
        user_dyn = max(0.0, min(1.0, float(ctrl.dynamics)))
        eff_comp = min(1.0, max(user_dyn, comp_amt * (0.45 + 0.55 * user_dyn)))
        for i in range(10):
            g = float(target_eq[i]) * genre_eq_amt + float(ctrl.eq_user_offset_db[i])
            if i == 3:       # 250 Hz clean mud trim lets vocals pop
                g -= 2.2 * eff_clarity
            elif i == 4:     # 500 Hz boxiness cleanup
                g -= 0.8 * eff_clarity
            elif i == 5:     # 1 kHz warm vocal body
                g += 1.6 * eff_clarity
            elif i == 6:     # 2 kHz crisp Tamil lyric clarity
                g += 1.3 * eff_clarity
            elif i == 7:     # 4 kHz strictly tames shout/squeak
                g -= 1.2 * boost_norm + 1.2 * eff_clarity
            elif i == 8:     # 8 kHz gentle sibilance polish
                g -= 1.0 * boost_norm + 0.4 * sib_cut
            elif i == 9:     # 16 kHz preserve open air
                g -= 0.7 * boost_norm + 0.25 * sib_cut
            is_laptop = ctrl.output_profile == "laptop"
            if is_laptop:
                if i == 0:
                    g = min(g, -4.5)
                elif i == 1:
                    g = min(g, -1.5)
                elif i == 2:
                    g = min(g, 1.8)
                elif i == 6:
                    g -= 0.4
                elif i == 7:
                    g -= 1.8
                elif i == 8:
                    g -= 1.4
                elif i == 9:
                    g -= 0.8
            eq_buf[i] = max(-15.0, min(15.0, g))

        is_laptop = ctrl.output_profile == "laptop"
        self.eq.set_output_profile(ctrl.output_profile)
        self.eq.set_gains_db(eq_buf)
        self.bass.set_amount(bass_amt, laptop_mode=is_laptop)
        self.spatial.set_params(
            width_amt,
            clarity_amt,
            ctrl.headphone_crossfeed and not is_laptop,
            ctrl.dolby_dialogue,
            ctrl.listening_mode == "movie_atmos",
            laptop_mode=is_laptop,
            air_clarity=ctrl.air_clarity,
            boost_db=ctrl.loudness_boost_db,
        )
        self.dynamics.set_params(
            eff_comp,
            ctrl.night_mode,
            ctrl.loudness_boost_db,
            sib_cut,
            ctrl.dynamic_loudness,
            ctrl.fast_deess,
            laptop_mode=is_laptop,
        )

        # Always run DSP pipeline to keep delay lines warm (click-free A/B toggle)
        self.eq.process_inplace(work, n)
        self.bass.process_inplace(work, n)
        self.spatial.process_inplace(work, n)
        self.dynamics.process_inplace(work, n)

        # Track RMS for optional loudness-matched A/B Bypass
        pre_rms = float(np.sqrt(np.mean(self._pre_vis_buf[:n] ** 2) + 1e-10))
        post_rms = float(np.sqrt(np.mean(work[:n] ** 2) + 1e-10))
        self._pre_rms = 0.96 * self._pre_rms + 0.04 * pre_rms
        self._post_rms = 0.96 * self._post_rms + 0.04 * post_rms

        if ctrl.bypass:
            match_gain = min(2.0, self._post_rms / max(self._pre_rms, 1e-5)) if ctrl.match_level else 1.0
            outdata[:n, :] = np.clip(self._pre_vis_buf[:n, :] * match_gain, -0.944, 0.944)
        else:
            outdata[:n, :] = work[:n, :]

        if frames > n:
            outdata[n:, :] = 0.0

        self._post_vis_buf[:n, :] = outdata[:n, :]
        self.last_block_ms = (time.perf_counter() - t0) * 1000.0

    def get_telemetry(self) -> dict:
        ai_state = self.classifier.latest
        dom_idx = ai_state.dominant_index if self.controls.auto_mode else self.controls.manual_profile_index
        return {
            "pre_spectrum_db": self._compute_32_band_db(self._pre_vis_buf),
            "post_spectrum_db": self._compute_32_band_db(self._post_vis_buf),
            "probabilities": ai_state.probabilities,
            "dominant_index": dom_idx,
            "block_ms": self.last_block_ms,
            "crest_db": self.dynamics.current_crest_db,
            "deess_gr_db": min(self.dynamics.deess_gr_db, self.dynamics.res_tamer_gr_db),
            "limiter_gr_db": self.dynamics.limiter_gr_db,
            "xruns": self.xrun_count,
        }

    def start(self) -> None:
        if sd is None:
            raise RuntimeError("sounddevice is not installed.")
        self.classifier.start()
        self._stream = sd.Stream(
            device=(self.input_idx, self.output_idx),
            samplerate=SAMPLE_RATE,
            blocksize=BLOCK_SIZE,
            dtype="float32",
            channels=CHANNELS,
            latency="low",
            callback=self.audio_callback,
        )
        self._stream.start()

    def switch_output_device(self, new_output_idx: int) -> None:
        self.stop_stream()
        self.output_idx = new_output_idx
        self.start()

    def stop_stream(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    def shutdown(self) -> None:
        self.stop_stream()
        self.classifier.stop()


def print_routing_instructions() -> None:
    print("\n" + "=" * 72)
    print("WINDOWS AUDIO ROUTING SETUP")
    print("=" * 72)
    print("1. Open Windows Sound Settings -> Output -> select:")
    print("   'CABLE Input (VB-Audio Virtual Cable)'")
    print("2. Confirm both 'CABLE Input' & 'CABLE Output' are set to:")
    print("   24-bit, 48000 Hz (Stereo)")
    print("3. This engine captures 'CABLE Output' and outputs enhanced stereo")
    print("   audio directly to your physical speakers/headphones.")
    print("=" * 72 + "\n")


def main() -> None:
    print_routing_instructions()
    info = discover_devices()
    cable = info["cable_input"]
    phys_out = info["physical_output"]

    if cable is None or phys_out is None:
        print("[ERROR] Required 48 kHz stereo devices were not found.")
        print("        Run `python check_devices.py` to inspect available indices.")
        sys.exit(1)

    controls = UserControls(output_device_index=phys_out["index"])
    engine = RealTimeAudioEngine(controls, cable["index"], phys_out["index"])

    print(f"[INFO] Starting stream: [{cable['index']}] {cable['name']} -> [{phys_out['index']}] {phys_out['name']}")
    engine.start()

    try:
        from ui.dashboard import AdaptiveAudioDashboard

        gui = AdaptiveAudioDashboard(
            controls=controls,
            output_devices=info["all_outputs"],
            get_telemetry=engine.get_telemetry,
            on_output_change=engine.switch_output_device,
            on_close=engine.shutdown,
        )
        gui.run()
    except KeyboardInterrupt:
        pass
    finally:
        engine.shutdown()
        print("[INFO] Adaptive Audio Engine stopped cleanly.")


if __name__ == "__main__":
    main()
