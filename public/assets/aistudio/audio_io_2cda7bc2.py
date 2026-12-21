"""Load any wav/flac/ogg/mp3 file as float32 stereo at the engine sample rate."""
import os
import numpy as np
from scipy.signal import resample_poly

def load_audio(fn, fs=48000):
    if not os.path.isfile(fn): raise FileNotFoundError('File not found: %s' % fn)
    errs = []
    try:
        import soundfile as sf
        d, r = sf.read(fn, dtype='float32', always_2d=True)
    except Exception as e:
        errs.append('soundfile: %s' % e); d = None
    if d is None:
        try:
            import miniaudio
            o = miniaudio.decode_file(fn, output_format=miniaudio.SampleFormat.FLOAT32,
                                      nchannels=2, sample_rate=fs)
            d = np.frombuffer(o.samples, dtype=np.float32).reshape(-1, 2).copy(); r = fs
        except Exception as e:
            errs.append('miniaudio: %s' % e)
            raise RuntimeError(
                'Cannot decode this file (use wav, mp3, flac or ogg; run: pip install -r requirements.txt).\n'
                + '\n'.join(errs))
    d = d[:, :2] if d.shape[1] > 1 else np.repeat(d, 2, 1)
    if r != fs:
        g = int(np.gcd(int(r), fs)); d = resample_poly(d, fs // g, int(r) // g, axis=0)
    if len(d) < 1024: raise RuntimeError('File is empty or too short.')
    return np.ascontiguousarray(np.clip(d, -1, 1), np.float32)