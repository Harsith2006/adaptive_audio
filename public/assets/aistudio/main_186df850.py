"""Entry point: audio I/O controller + dashboard wiring."""
import sys, queue
import numpy as np
import sounddevice as sd
from config import UserControls
from engine import Engine
from audio_io import load_audio
from dashboard import AdaptiveAudioDashboard

FS, NB = 48000, 256


def list_output_devices():
    ha = next((i for i, h in enumerate(sd.query_hostapis()) if 'WASAPI' in h['name']), None)
    out = []
    for i, d in enumerate(sd.query_devices()):
        if (ha is None or d['hostapi'] == ha) and d['max_output_channels'] > 0:
            nm = d['name'].lower()
            if 'cable' not in nm and 'vb-audio' not in nm:
                out.append({'index': i, 'name': d['name'], 'channels': d['max_output_channels']})
    return out


def list_input_devices():
    ha = next((i for i, h in enumerate(sd.query_hostapis()) if 'WASAPI' in h['name']), None)
    out = []
    for i, d in enumerate(sd.query_devices()):
        if (ha is None or d['hostapi'] == ha) and d['max_input_channels'] > 0:
            if 'cable output' in d['name'].lower():
                out.append({'index': i, 'name': d['name'], 'channels': d['max_input_channels']})
    return out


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
        self.use_file = False
        self.last_error = None

    def _make_settings(self):
        for kw in (dict(exclusive=True, auto_convert=True),
                   dict(auto_convert=True), {}):
            try: return sd.WasapiSettings(**kw)
            except Exception: continue
        return None

    def load_file(self, path):
        try:
            data = load_audio(path, FS)
            if data is None or len(data) < NB:
                return False, "File too short or empty."
            self.file_data = data
            self.file_pos[0] = 0
            self.use_file = True
            return True, None
        except Exception as e:
            self.file_data = None
            self.use_file = False
            return False, f"{type(e).__name__}: {e}"

    def clear_file(self):
        self.file_data = None
        self.use_file = False
        self.file_pos[0] = 0

    def start(self, input_idx=None, output_idx=None, use_file=False):
        self.stop()
        self.last_error = None
        self.input_idx = input_idx
        self.output_idx = output_idx
        self.use_file = use_file

        if use_file and self.file_data is None:
            self.last_error = "No file loaded."
            return False

        ex = self._make_settings()
        self.q = queue.Queue(8)
        q = self.q
        last = np.zeros((NB, 2), np.float32)
        pre = [True]
        engine, controls = self.engine, self.controls
        fd = self.file_data
        fp = self.file_pos

        def icb(x, f, t, st):
            try: q.put_nowait(x.copy())
            except queue.Full:
                try: q.get_nowait()
                except queue.Empty: pass
                try: q.put_nowait(x.copy())
                except queue.Full: pass

        def ocb(y, f, t, st):
            if use_file and fd is not None:
                idx = (fp[0] + np.arange(NB)) % len(fd)
                block = fd[idx]
                fp[0] = (fp[0] + NB) % len(fd)
                try:
                    y[:] = engine.process(block, controls)
                except Exception as e:
                    y.fill(0); self.last_error = f"engine: {e}"
                return
            if pre[0]:
                if q.qsize() < 2: y.fill(0); return
                pre[0] = False
            while q.qsize() > 2: q.get_nowait()
            try: last[:] = q.get_nowait()
            except queue.Empty: pass
            try:
                y[:] = engine.process(last, controls)
            except Exception as e:
                y.fill(0); self.last_error = f"engine: {e}"

        kw = dict(samplerate=FS, channels=2, blocksize=NB, dtype='float32',
                  latency='low', extra_settings=ex)

        try:
            if not use_file and input_idx is not None:
                self.si = sd.InputStream(device=input_idx, callback=icb, **kw)
            self.so = sd.OutputStream(device=output_idx, callback=ocb, **kw)
            if self.si: self.si.start()
            self.so.start()
            self.running = True
            return True
        except Exception as e:
            self.last_error = f"{type(e).__name__}: {e}"
            self.stop()
            return False

    def stop(self):
        for s in (self.si, self.so):
            try: s and (s.stop(), s.close())
            except Exception: pass
        self.si = self.so = None
        self.running = False


def main():
    controls = UserControls()
    engine = Engine(NB, FS)
    ctrl = AudioController(controls, engine)
    out_devs = list_output_devices()
    in_devs = list_input_devices()

    state = {
        'out_idx': out_devs[0]['index'] if out_devs else None,
        'in_idx': in_devs[0]['index'] if in_devs else None,
    }

    def on_start():
        if state['out_idx'] is None:
            return False, "No output device found."
        if ctrl.file_data is not None and ctrl.use_file:
            ctrl.file_pos[0] = 0
            ok = ctrl.start(None, state['out_idx'], use_file=True)
            return ok, ctrl.last_error
        if state['in_idx'] is None:
            return False, "No VB-Cable input found. Use 'Test with music file' instead."
        ok = ctrl.start(state['in_idx'], state['out_idx'], use_file=False)
        return ok, ctrl.last_error

    def on_stop():
        ctrl.stop()

    def on_output_change(idx):
        state['out_idx'] = idx
        if ctrl.running:
            if ctrl.use_file:
                ctrl.file_pos[0] = 0
                ctrl.start(None, idx, use_file=True)
            else:
                ctrl.start(state['in_idx'], idx, use_file=False)

    def on_input_change(idx):
        state['in_idx'] = idx
        if ctrl.running and not ctrl.use_file:
            ctrl.start(idx, state['out_idx'], use_file=False)

    def on_file_test(path):
        ctrl.stop()
        ok, err = ctrl.load_file(path)
        if not ok:
            return False, f"File load failed: {err}"
        if state['out_idx'] is None:
            return False, "No output device found."
        ok = ctrl.start(None, state['out_idx'], use_file=True)
        if not ok:
            return False, f"Playback failed: {ctrl.last_error}"
        return True, None

    dash = AdaptiveAudioDashboard(
        controls=controls,
        output_devices=out_devs,
        input_devices=in_devs,
        get_telemetry=engine.get_telemetry,
        on_output_change=on_output_change,
        on_input_change=on_input_change,
        on_start=on_start,
        on_stop=on_stop,
        on_file_test=on_file_test,
        on_close=on_stop,
    )
    dash.run()


if __name__ == '__main__':
    main()