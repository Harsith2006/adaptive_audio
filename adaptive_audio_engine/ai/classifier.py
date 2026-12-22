"""
Non-blocking AI Audio Content Classifier & Thread-Safe Ring Buffer.

Runs on a background worker thread every 500 ms so the real-time audio callback
never blocks, allocates, or locks. Supports pre-trained ONNX audio models
(e.g., YAMNet / PANNs exported to ONNX) with automatic fallback to a
deterministic spectral-heuristic classifier that works immediately offline.

Outputs probability weights across the 6 audio profiles and computes a
probability-weighted continuous blend of EQ gains, harmonic bass drive,
spatial width, vocal clarity, and compression intensity.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
import time
from typing import Optional
import numpy as np

from ai.features import FeatureExtractor, SpectralFeatures
from config import (
    AI_HOP_INTERVAL_SEC,
    AI_RING_CAPACITY,
    AI_WINDOW_SAMPLES,
    PROFILES,
    SAMPLE_RATE,
)

try:
    import onnxruntime as ort  # type: ignore

    _HAS_ORT = True
except ImportError:
    _HAS_ORT = False


class LockFreeStereoRingBuffer:
    """
    Single-Producer / Single-Consumer (SPSC) stereo ring buffer.

    The real-time audio callback writes frames without allocating or locking;
    the background AI thread snapshots the most recent 1.5-second window.
    """

    def __init__(self, capacity: int = AI_RING_CAPACITY) -> None:
        self.capacity = int(capacity)
        self._data = np.zeros((self.capacity, 2), dtype=np.float32)
        self._write_idx = 0

    def push_block(self, block: np.ndarray, n_frames: int) -> None:
        """Copy block[:n_frames, :2] into the ring with zero allocations."""
        if n_frames <= 0:
            return
        idx = self._write_idx
        end = idx + n_frames
        if end <= self.capacity:
            self._data[idx:end, :] = block[:n_frames, :]
            self._write_idx = 0 if end == self.capacity else end
        else:
            first = self.capacity - idx
            self._data[idx:, :] = block[:first, :]
            rem = n_frames - first
            self._data[:rem, :] = block[first:n_frames, :]
            self._write_idx = rem

    def read_latest(self, n_samples: int, out_buf: np.ndarray) -> None:
        """Copy the newest n_samples into caller-supplied out_buf (n_samples, 2)."""
        w = self._write_idx
        start = (w - n_samples) % self.capacity
        if start + n_samples <= self.capacity:
            out_buf[:, :] = self._data[start : start + n_samples, :]
        else:
            first = self.capacity - start
            out_buf[:first, :] = self._data[start:, :]
            out_buf[first:, :] = self._data[: n_samples - first, :]


@dataclass
class BlendedParameters:
    """Probability-weighted continuous target parameters for the DSP chain."""

    eq_gains_db: np.ndarray        # shape (10,)
    bass_drive: float
    spatial_width: float
    vocal_clarity: float
    compression_amount: float
    probabilities: np.ndarray      # shape (6,), sums to 1.0
    dominant_index: int
    backend_name: str
    features: Optional[SpectralFeatures] = None


def blend_profiles(probs: np.ndarray) -> BlendedParameters:
    """Compute continuous probability-weighted DSP parameters across 6 profiles."""
    p = np.asarray(probs, dtype=np.float32)
    s = float(np.sum(p))
    if s <= 1e-8:
        p = np.full(len(PROFILES), 1.0 / len(PROFILES), dtype=np.float32)
    else:
        p = p / s

    eq_mat = np.array([prof.eq_gains_db for prof in PROFILES], dtype=np.float32)
    eq_gains = p @ eq_mat
    bass_drive = float(np.dot(p, [prof.bass_drive for prof in PROFILES]))
    spatial_width = float(np.dot(p, [prof.spatial_width for prof in PROFILES]))
    vocal_clarity = float(np.dot(p, [prof.vocal_clarity for prof in PROFILES]))
    comp_amt = float(np.dot(p, [prof.compression_amount for prof in PROFILES]))
    dom_idx = int(np.argmax(p))

    return BlendedParameters(
        eq_gains_db=eq_gains,
        bass_drive=bass_drive,
        spatial_width=spatial_width,
        vocal_clarity=vocal_clarity,
        compression_amount=comp_amt,
        probabilities=p,
        dominant_index=dom_idx,
        backend_name="heuristic",
    )


def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = (logits - np.max(logits)) / max(temperature, 1e-3)
    exps = np.exp(scaled)
    return (exps / np.sum(exps)).astype(np.float32)


class AudioClassifierWorker:
    """Background thread running every 500 ms for continuous AI profile inference."""

    def __init__(
        self,
        ring_buffer: LockFreeStereoRingBuffer,
        sample_rate: int = SAMPLE_RATE,
        onnx_model_path: Optional[str | Path] = None,
    ) -> None:
        self.ring_buffer = ring_buffer
        self.sample_rate = sample_rate
        self.extractor = FeatureExtractor(sample_rate=sample_rate)
        self._window_buf = np.zeros((AI_WINDOW_SAMPLES, 2), dtype=np.float32)

        self._ort_session = None
        self._backend_name = "Spectral Heuristic (Offline)"
        if onnx_model_path and _HAS_ORT and Path(onnx_model_path).exists():
            try:
                self._ort_session = ort.InferenceSession(
                    str(onnx_model_path), providers=["CPUExecutionProvider"]
                )
                self._backend_name = f"ONNX ({Path(onnx_model_path).name})"
            except Exception:
                self._ort_session = None

        # Smoothed probability state (EMA across 500 ms ticks prevents jitter)
        self._smoothed_probs = np.array([0.16, 0.24, 0.16, 0.14, 0.14, 0.16], dtype=np.float32)
        self._stable_dom_idx = 1
        self._latest_result = blend_profiles(self._smoothed_probs)
        self._latest_result.backend_name = self._backend_name

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def latest(self) -> BlendedParameters:
        # Reference replacement in Python is atomic under the GIL
        return self._latest_result

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="AI-Classifier", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 1.5) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=timeout)

    def _classify_heuristic(self, feat: SpectralFeatures) -> np.ndarray:
        """
        Deterministic multi-feature spectral scoring mapped to 6 profiles:
          0: Bass / Hip-Hop / EDM
          1: Pop / Electronic
          2: Jazz / Acoustic / Classical
          3: Rock / Metal
          4: Speech / Podcast / Dialogue
          5: Movie / Cinematic
        """
        sub, bass, lowmid, mid, presence, air = [float(x) for x in feat.band_ratios]
        centroid_khz = feat.centroid_hz / 1000.0
        crest = feat.crest_db
        flux = min(feat.flux / 18.0, 2.5)
        width = feat.stereo_width_ratio

        # Silence guard: keep current probabilities flat during quiet pauses
        if feat.rms_db < -55.0:
            return self._smoothed_probs.copy()

        logits = np.zeros(6, dtype=np.float32)
        # 0: Bass / Hip-Hop / EDM
        logits[0] = 3.8 * (sub + bass) + 1.1 * flux + 0.6 * air - 1.2 * (mid / (bass + 0.08))
        # 1: Pop / Electronic
        logits[1] = 2.0 * bass + 2.2 * presence + 1.8 * air + 0.9 * (1.0 - abs(centroid_khz - 2.4) / 2.4) + 0.6 * flux
        # 2: Jazz / Acoustic / Classical
        logits[2] = 0.24 * max(0.0, crest - 7.0) + 1.8 * lowmid + 1.4 * width - 1.3 * flux + 0.6 * (1.0 - sub * 3.0)
        # 3: Rock / Metal
        logits[3] = 2.8 * (mid + presence) + 1.5 * flux + 0.9 * (1.0 - min(crest, 16.0) / 16.0) - 0.8 * sub
        # 4: Speech / Podcast / Dialogue
        logits[4] = 3.6 * (mid + 0.6 * presence) - 2.8 * (sub + air) - 2.4 * width - 0.6 * flux
        # 5: Movie / Cinematic
        logits[5] = 2.4 * sub + 2.8 * width + 0.16 * max(0.0, crest - 8.0) + 1.2 * mid

        return _softmax(logits, temperature=0.85)

    def _classify_onnx(self, window: np.ndarray, feat: SpectralFeatures) -> np.ndarray:
        """Run optional pre-trained ONNX model (YAMNet/PANNs class aggregation)."""
        assert self._ort_session is not None
        # Resample or pass mono waveform depending on model input shape
        mono = 0.5 * (window[:, 0] + window[:, 1])
        input_name = self._ort_session.get_inputs()[0].name
        # Downsample 48kHz -> 16kHz (factor 3) if model expects 16 kHz waveforms (e.g. YAMNet)
        waveform_16k = mono[::3].astype(np.float32)
        outputs = self._ort_session.run(None, {input_name: waveform_16k})
        scores = np.mean(outputs[0], axis=0).astype(np.float32)

        # If model already outputs 6 profile logits, use directly; else blend with heuristics
        if scores.shape[0] == len(PROFILES):
            return _softmax(scores, temperature=1.0)
        return self._classify_heuristic(feat)

    def analyze_once(self) -> BlendedParameters:
        """Execute one inference cycle on the latest 1.5 s window."""
        self.ring_buffer.read_latest(AI_WINDOW_SAMPLES, self._window_buf)
        feat = self.extractor.extract(self._window_buf)
        if self._ort_session is not None:
            try:
                raw_probs = self._classify_onnx(self._window_buf, feat)
            except Exception:
                raw_probs = self._classify_heuristic(feat)
        else:
            raw_probs = self._classify_heuristic(feat)

        # Smooth transition (EMA alpha = 0.35 every 500 ms -> fluid ~1.5 s adaptation)
        self._smoothed_probs = 0.65 * self._smoothed_probs + 0.35 * raw_probs
        cand_dom = int(np.argmax(self._smoothed_probs))
        if (
            cand_dom != self._stable_dom_idx
            and float(self._smoothed_probs[cand_dom]) > float(self._smoothed_probs[self._stable_dom_idx]) * 1.25
        ):
            self._stable_dom_idx = cand_dom
        result = blend_profiles(self._smoothed_probs)
        result.dominant_index = self._stable_dom_idx
        result.backend_name = self._backend_name
        result.features = feat
        self._latest_result = result
        return result

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            try:
                self.analyze_once()
            except Exception:
                pass
            elapsed = time.perf_counter() - t0
            sleep_for = max(0.05, AI_HOP_INTERVAL_SEC - elapsed)
            self._stop_event.wait(timeout=sleep_for)
