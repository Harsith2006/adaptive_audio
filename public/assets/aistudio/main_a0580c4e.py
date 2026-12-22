"""Entry point: audio I/O controller + preview + dashboard wiring.
   - Streams open without WasapiSettings override so Realtek shared works
   - Callback errors surface to console + UI
   - source_kind is a mutable state; file mode guaranteed before start()
"""
import sys, queue, traceback, time
import numpy as np
import sounddevice as sd

import matplotlib
matplotlib.use('TkAgg')

from config import UserControls
from engine import Engine
from audio_io import load_audio
from dashboard import AdaptiveAudioDashboard

FS, NB = 48000, 256


def _wasapi_hostapi_idx():
    for i, h in enumerate(sd.query_hostapis()):
        if 'WASAPI' in h['name']:
            return i
    return None


def _wasapi_outputs():
    ha = _wasapi_hostapi_idx()
    if ha is None: return []
    devs = sd.query_devices()
    out = []
    for i, d in enumerate(devs):
        if d['hostapi'] != ha or d['max_output_channels'] < 1: continue
        nm = d['name'].lower()
        if 'cable' in nm or 'vb-audio' in nm: continue
        out.append({'index': i, 'name': d['name'], 'channels': d['max_output_channels']})
    return out


def _wasapi_default_output():
    ha = _wasapi_hostapi_idx()
    if ha is None: return None
    try:
        d = sd.query_hostapis(ha).get('default_output_device', -1)
        if d is not None and d >= 0: return int(d)
    except Exception:
        pass
    return None


def _wasapi_inputs():
    ha = _wasapi_hostapi_idx()
    if ha is None: return []
    devs = sd.query_devices()
    out = []
    for i, d in enumerate(devs):
        if d['hostapi'] != ha or d['max_input_channels'] < 1: continue
        if 'cable output' in d['name'].lower():
            out.append({'index': i, 'name': d['name'], 'channels': d['max_input_channels']})
    return out


def list_output_devices():
    outs = _wasapi_outputs()
    def_idx = _wasapi_default_output()
    if def_idx is not None:
        for d in outs:
            if d['index'] == def_idx:
                d['name'] = f"System Default — {d['name']}"
                d['default'] = True
                outs.remove(d); outs.insert(0, d)
                break
    return outs


def list_input_devices():
    return _wasapi_inputs()


def build_preview_audio(fs=FS, seconds=6.0):
    n = int(fs * seconds); t = np.arange(n) / fs
    chords = [
        [261.63, 329.63, 392.00, 523.25],
        [220.00, 261.63, 329.63, 440.00],
        [174.61, 220.00, 261.63, 349.23],
        [196.00, 246.94, 293.66, 392.00],
    ]
    out = np.zeros((n, 2), np.float64); seg = n // len(chords)
    for ci, chord in enumerate(chords):
        a, b = ci * seg, (ci + 1) * seg if ci < len(chords) - 1 else n
        ts = t[a:b] - t[a]
        env = np.minimum(1.0, ts / 0.08) * np.minimum(1.0, (ts[-1] - ts + 0.15) / 0.15)
        env = np.clip(env, 0, 1)
        for fi, freq in enumerate(chord):
            pan = 0.25 + 0.5 * (fi / max(1, len(chord) - 1))
            sig = (0.12 * np.sin(2 * np.pi * freq * ts)
                   + 0.025 * np.sin(2 * np.pi * freq * 3 * ts))
            out[a:b, 0] += sig * (1 - pan) * env
            out[a:b, 1] += sig * pan * env
    beat = 0.5
    for k in range(int(seconds / beat)):
        a = int(k * beat * fs); b = min(n, a + int(0.18 * fs))
        if a >= n: break
        tb = np.arange(b - a) / fs
        f0 = 55.0 if k % 4 != 3 else 73.42
        bass = 0.28 * np.sin(2 * np.pi * f0 * tb) * np.exp(-tb * 9)
        out[a:b, 0] += bass; out[a:b, 1] += bass
    peak = np.abs(out).max() + 1e-9
    return np.ascontiguousarray((out / peak * 0.72).astype(np.float32))


class AudioController:
    def __init__(self, controls, engine):
        self.controls = controls
        self.engine = engine
        self.si = self.so = None
        self.q = queue.Queue(8)
        self.running = False
        self.input_idx = self.output_idx = None
        self.file_data = None
        self.file_pos = [0]
        self.source_kind = "none"
        self.last_error = None
        self.preview_data = None
        self._cb_error_printed = False

    def load_file(self, path):
        try:
            data = load_audio(path, FS)
            if data is None or len(data) < NB:
                return False, "File too short or empty."
            self.file_data = data
            self.file_pos[0] = 0
            self.source_kind = "file"
            return True, None
        except Exception as e:
            self.file_data = None
            self.source_kind = "none"
            return False, f"{type(e).__name__}: {e}"

    def load_preview(self):
        if self.preview_data is None:
            self.preview_data = build_preview_audio(FS)
        self.file_data = self.preview_data
        self.file_pos[0] = 0
        self.source_kind = "file"

    def clear_file(self):
        self.file_data = None
        self.source_kind = "none"
        self.file_pos[0] = 0

    def start(self, input_idx=None, output_idx=None, source_kind=None):
        self.stop()
        self.last_error = None
        self._cb_error_printed = False
        self.input_idx = input_idx
        self.output_idx = output_idx
        if source_kind is not None:
            self.source_kind = source_kind

        use_file = (self.source_kind == "file" and self.file_data is not None)
        if self.source_kind == "file" and self.file_data is None:
            self.last_error = "No file/preview loaded."
            return False
        if output_idx is None:
            output_idx = _wasapi_default_output()
            self.output_idx = output_idx
        if output_idx is None:
            self.last_error = "No valid WASAPI output device available."
            return False

        self.q = queue.Queue(8)
        q = self.q
        last = np.zeros((NB, 2), np.float32)
        pre = [True]
        engine, controls = self.engine, self.controls
        fd = self.file_data
        fp = self.file_pos
        use_file_flag = [use_file]
        # Mutable ref so load_file mid-stream is picked up
        self._use_file_ref = use_file_flag
        self._fd_ref = [fd]
        self._fp_ref = fp

        print(f"START source_kind={self.source_kind} use_file={use_file} out={output_idx} "
              f"fd_len={len(fd) if fd is not None else 0}")

        def icb(x, f, t, st):
            try: q.put_nowait(x.copy())
            except queue.Full:
                try: q.get_nowait()
                except queue.Empty: pass
                try: q.put_nowait(x.copy())
                except queue.Full: pass

        def ocb(y, f, t, st):
            try:
                if self._use_file_ref[0] and self._fd_ref[0] is not None:
                    fdata = self._fd_ref[0]
                    idx = (fp[0] + np.arange(NB)) % len(fdata)
                    block = fdata[idx]
                    fp[0] = (fp[0] + NB) % len(fdata)
                    out = engine.process(block, controls)
                    y[:] = out
                    return
                if pre[0]:
                    if q.qsize() < 2: y.fill(0); return
                    pre[0] = False
                while q.qsize() > 2: q.get_nowait()
                try: last[:] = q.get_nowait()
                except queue.Empty: pass
                y[:] = engine.process(last, controls)
            except Exception as e:
                y.fill(0)
                self.last_error = f"callback: {type(e).__name__}: {e}"
                if not self._cb_error_printed:
                    self._cb_error_printed = True
                    print(f"CALLBACK ERROR: {type(e).__name__}: {e}")
                    traceback.print_exc()

        kw = dict(samplerate=FS, channels=2, blocksize=NB, dtype='float32', latency='low')
        try:
            if not use_file and input_idx is not None:
                self.si = sd.InputStream(device=input_idx, callback=icb, **kw)
            self.so = sd.OutputStream(device=output_idx, callback=ocb, **kw)
            if self.si: self.si.start()
            self.so.start()
            self.running = True
            print(f"STREAM OK — running={self.running}, latency={self.so.latency*1000:.1f} ms")
            return True
        except Exception as e:
            self.last_error = f"{type(e).__name__}: {e}"
            print(f"STREAM FAIL: {self.last_error}")
            self.stop()
            return False

    def test_tone(self, output_idx):
        try:
            if output_idx is None:
                output_idx = _wasapi_default_output()
            if output_idx is None:
                return False, "No output device"
            dur = int(FS * 1.5)
            t = np.arange(dur) / FS
            tone = (0.15 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
            sd.play(np.column_stack([tone, tone]), samplerate=FS, device=output_idx)
            sd.wait()
            return True, None
        except Exception as e:
            return False, f"{type(e).__name__}: {e}"

    def stop(self):
        for s in (self.si, self.so):
            try: s and (s.stop(), s.close())
            except Exception: pass
        self.si = self.so = None
        self.running = False


def main():
    if '--devices' in sys.argv:
        ha = _wasapi_hostapi_idx()
        print(f"WASAPI hostapi index: {ha}")
        print(f"WASAPI default output: {_wasapi_default_output()}")
        for d in list_output_devices():
            print(f"  OUT [{d['index']}] {d['name']} ({d['channels']} ch)")
        for d in list_input_devices():
            print(f"  IN  [{d['index']}] {d['name']} ({d['channels']} ch)")
        return

    controls = UserControls()
    engine = Engine(NB, FS)
    ctrl = AudioController(controls, engine)
    out_devs = list_output_devices()
    in_devs = list_input_devices()
    state = {
        'out_idx': (_wasapi_default_output()
                    if _wasapi_default_output() is not None
                    else (out_devs[0]['index'] if out_devs else None)),
        'in_idx': in_devs[0]['index'] if in_devs else None,
    }

    def on_start():
        if state['out_idx'] is None: return False, "No WASAPI output device."
        if ctrl.source_kind == "file" and ctrl.file_data is not None:
            ctrl.file_pos[0] = 0
            ok = ctrl.start(None, state['out_idx'], source_kind="file")
            return ok, ctrl.last_error
        if state['in_idx'] is None: return False, "No VB-Cable input found."
        ok = ctrl.start(state['in_idx'], state['out_idx'], source_kind="live")
        return ok, ctrl.last_error

    def on_stop(): ctrl.stop()

    def on_output_change(idx):
        state['out_idx'] = idx
        if ctrl.running:
            if ctrl.source_kind == "file" and ctrl.file_data is not None:
                ctrl.file_pos[0] = 0
                ctrl.start(None, idx, source_kind="file")
            elif state['in_idx'] is not None:
                ctrl.start(state['in_idx'], idx, source_kind="live")

    def on_input_change(idx):
        state['in_idx'] = idx
        if ctrl.running and ctrl.source_kind != "file":
            ctrl.start(idx, state['out_idx'], source_kind="live")

    def on_refresh_devices():
        nonlocal out_devs, in_devs
        out_devs = list_output_devices(); in_devs = list_input_devices()
        if out_devs and (state['out_idx'] is None or
                         not any(d['index'] == state['out_idx'] for d in out_devs)):
            state['out_idx'] = out_devs[0]['index']
        if in_devs and state['in_idx'] is None:
            state['in_idx'] = in_devs[0]['index']
        return out_devs, in_devs

    def on_file_test(path):
        ctrl.stop()
        ok, err = ctrl.load_file(path)
        if not ok: return False, f"File load failed: {err}"
        if state['out_idx'] is None: state['out_idx'] = _wasapi_default_output()
        if state['out_idx'] is None: return False, "No WASAPI output device."
        ok = ctrl.start(None, state['out_idx'], source_kind="file")
        if not ok: return False, f"Playback failed: {ctrl.last_error}"
        return True, None

    def on_preview():
        ctrl.stop()
        ctrl.load_preview()
        if state['out_idx'] is None: state['out_idx'] = _wasapi_default_output()
        if state['out_idx'] is None: return False, "No WASAPI output device."
        ok = ctrl.start(None, state['out_idx'], source_kind="file")
        if not ok: return False, f"Preview failed: {ctrl.last_error}"
        return True, None

    def on_test_tone():
        return ctrl.test_tone(state['out_idx'])

    try:
        dash = AdaptiveAudioDashboard(
            controls=controls, output_devices=out_devs, input_devices=in_devs,
            get_telemetry=engine.get_telemetry,
            on_output_change=on_output_change, on_input_change=on_input_change,
            on_start=on_start, on_stop=on_stop,
            on_file_test=on_file_test, on_preview=on_preview,
            on_test_tone=on_test_tone,
            on_refresh_devices=on_refresh_devices,
            on_close=on_stop)
        dash.run()
    except Exception:
        traceback.print_exc()
        print("\n--- Adaptive Audio Engine failed to launch ---")
        input("Press Enter to close...")


if __name__ == '__main__':
    main()