"""Adaptive audio DSP engine — kuthu-safe, artifact-free."""
import numpy as np
import collections
from scipy.signal import sosfilt, lfilter
from numpy.lib.stride_tricks import sliding_window_view as swv
from config import PROFILES, OUTPUT_PROFILES


def bq(t, f, q, g=0.0, fs=48000):
    A = 10 ** (g / 40); w = 2 * np.pi * f / fs
    s, c = np.sin(w), np.cos(w); al = s / (2 * q); sq = 2 * np.sqrt(A) * al
    if t == 'lp': b = [(1-c)/2, 1-c, (1-c)/2]; a = [1+al, -2*c, 1-al]
    elif t == 'hp': b = [(1+c)/2, -1-c, (1+c)/2]; a = [1+al, -2*c, 1-al]
    elif t == 'pk': b = [1+al*A, -2*c, 1-al*A]; a = [1+al/A, -2*c, 1-al/A]
    elif t == 'ls':
        b = [A*(A+1-(A-1)*c+sq), 2*A*(A-1-(A+1)*c), A*(A+1-(A-1)*c-sq)]
        a = [A+1+(A-1)*c+sq, -2*(A-1+(A+1)*c), A+1+(A-1)*c-sq]
    else:
        b = [A*(A+1+(A-1)*c+sq), -2*A*(A-1+(A+1)*c), A*(A+1+(A-1)*c-sq)]
        a = [A+1-(A-1)*c+sq, 2*(A-1-(A+1)*c), A+1-(A-1)*c-sq]
    return np.r_[np.array(b) / a[0], np.array(a) / a[0]]


class Sec:
    def __init__(s, sos, shape=()):
        s.sos = np.atleast_2d(sos)
        s.zi = np.zeros((len(s.sos),) + shape + (2,))
    def __call__(s, x, sos=None):
        if sos is not None: s.sos = np.atleast_2d(sos)
        y, s.zi = sosfilt(s.sos, x, zi=s.zi, axis=0)
        return y


class OnePole:
    def __init__(s, tau, fs=48000, ch=1):
        s.a = float(np.exp(-1.0 / (fs * tau)))
        s.b = [1.0 - s.a]; s.a_coef = [1.0, -s.a]
        s.zi = np.zeros((1, ch)); s.ch = ch
    def __call__(s, x):
        x = np.asarray(x, np.float64)
        if x.ndim == 1: x = x[:, None]
        y, s.zi = lfilter(s.b, s.a_coef, x, axis=0, zi=s.zi)
        return y if s.ch > 1 else y[:, 0]


class Engine:
    F = [31, 62, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]
    TH = [-10.0, -12.0, -6.0]
    RT = [2.0, 2.0, 1.8]
    TA = [0.15, 0.20, 0.20]
    TR = [0.30, 0.40, 0.40]

    def __init__(s, n=256, fs=48000, N=64):
        s.n, s.fs, s.N = n, fs, N
        z = (2,)
        lr = lambda t, f: np.vstack([bq(t, f, 0.7071, 0, fs)] * 2)

        s.eqT = np.zeros(10); s.eqG = np.zeros(10)
        s.eq = Sec(s._eq(), z)
        s.vm = Sec(np.vstack([bq('pk', 1200, 0.9), bq('pk', 3000, 1.4)]))
        s.sh = Sec(bq('hp', 150, 0.71))
        s.lb = Sec(np.vstack([bq('lp', 110, 0.71)] * 2))
        s.bh = Sec(np.vstack([bq('hp', 100, 0.71), bq('lp', 260, 0.71)]))
        s.ar = Sec(bq('hs', 9000, 0.71), z)
        s.lo = Sec(lr('lp', 180), z); s.rs = Sec(lr('hp', 180), z)
        s.mi = Sec(lr('lp', 3000), z); s.hi = Sec(lr('hp', 3000), z)
        kw = lambda: Sec(np.vstack([bq('hs', 1681, 0.71, 4), bq('hp', 38, 0.5)]), z)
        s.kI, s.kO = kw(), kw()

        s.dolby = Sec(np.vstack([bq('pk', 1500, 1.0), bq('pk', 3000, 1.2)]))
        s.deess_hp = Sec(bq('hp', 5000, 0.71))
        s.deess_env = OnePole(0.005, fs, 1)
        s.dyn_ls = Sec(np.vstack([bq('ls', 100, 0.71)] * 2), z)
        s.dyn_hs = Sec(np.vstack([bq('hs', 10000, 0.71)] * 2), z)
        s.cf_delay = int(0.0003 * fs)

        s.mI = s.mF = s.mO = 0.0
        s.g = 0.0; s.gc = 1.0; s.gla = 1.0
        s.gs = np.zeros(3); s.mbp = np.ones(3)
        s.hw = np.zeros((N, 2)); s.hd = np.zeros((N, 2))
        s.rel = 1.0; s.gsm = 1.0
        s.ab = 0.0; s.nt = 1.0; s.dg = 1.0
        s.dc_zi = np.zeros((1, 2))
        s.ri = np.zeros(4096); s.ro = np.zeros(4096)
        s.meter = (-70.0, -70.0, 0.0, 0.0)
        s.last_deess_gr = 0.0; s.last_limiter_gr = 0.0
        s.probabilities = np.ones(6) / 6; s.dominant_index = 0
        s.classif_hist = collections.deque(maxlen=140)
        s.classif_pp = None; s.classif_counter = 0
        s.crest_smooth = 8.0
        s.auto_scale = 1.0

    def _eq(s):
        return np.vstack([
            bq('ls' if i == 0 else 'hs' if i == 9 else 'pk', f,
               0.71 if i in (0, 9) else 1.1, s.eqG[i])
            for i, f in enumerate(s.F)])

    def process(s, x, controls):
        P = controls
        n, fs, N = s.n, s.fs, s.N
        x = np.asarray(x, np.float64)
        if x.ndim == 1: x = np.repeat(x[:, None], 2, 1)
        if x.shape[1] == 1: x = np.repeat(x, 2, 1)
        if x.shape[1] > 2: x = x[:, :2]
        ex = lambda t: 1 - np.exp(-n / (fs * t))
        cl = 10 ** (-0.5 / 20)

        prof = PROFILES[s.dominant_index] if P.auto_mode else PROFILES[P.manual_profile_index]
        base = np.array(prof.eq_offsets) * float(P.genre_eq_amount)
        out_bias = (np.array(OUTPUT_PROFILES[P.output_profile]['eq_bias'])
                    if P.output_profile in OUTPUT_PROFILES else np.zeros(10))
        s.eqT = base + np.array(P.eq_user_offset_db) + out_bias
        diff = s.eqT - s.eqG
        if np.max(np.abs(diff)) > 0.5:
            s.eqG += diff * 0.1

        ms = (s.kI(x) ** 2).mean(0).sum()
        s.mI += ex(0.4) * (ms - s.mI); s.mF += ex(0.1) * (ms - s.mF)
        Li = -0.691 + 10 * np.log10(s.mI + 1e-12)
        Lf = -0.691 + 10 * np.log10(s.mF + 1e-12)
        Lo = -0.691 + 10 * np.log10(s.mO + 1e-12)

        peak_cur = np.abs(x).max()
        rms_cur = np.sqrt((x ** 2).mean()) + 1e-9
        crest_cur = 20 * np.log10((peak_cur + 1e-9) / rms_cur)
        s.crest_smooth += ex(2.0) * (crest_cur - s.crest_smooth)
        s.auto_scale = min(1.0, max(0.4, (s.crest_smooth - 1.0) / 8.0))

        desired = min(float(P.loudness_boost_db), 8.0) * s.auto_scale
        if P.night_mode: desired = max(desired, 6.0)
        gt = desired if desired > 0 else 0.0
        s.g += (gt - s.g) * ex(0.1 if gt < s.g else 0.3)
        gT = 10 ** (s.g / 20)
        y = x * np.linspace(s.gc, gT, n)[:, None]; s.gc = gT

        y = s.eq(y, s._eq())
        m = (y[:, 0] + y[:, 1]) / 2; sd = (y[:, 0] - y[:, 1]) / 2

        vocal = float(P.vocal_clarity)
        if P.dolby_dialogue: vocal = min(1.0, vocal + 0.3)
        m = s.vm(m, np.vstack([bq('pk', 1200, 0.9, vocal * 6),
                               bq('pk', 3000, 1.4, vocal * 5)]))

        if P.dolby_dialogue:
            m = s.dolby(m, np.vstack([bq('pk', 1500, 1.0, 3), bq('pk', 3000, 1.2, 2)]))

        sd = sd + s.sh(sd) * 1.2 * float(P.spatial_width)

        bass = float(P.bass_punch)
        if bass > 0.01:
            lb = s.lb(m)
            sat = np.tanh(2.0 * lb)
            m = m + s.bh(sat) * bass * 0.3

        air = float(P.air_clarity)
        z = s.ar(np.c_[m + sd, m - sd], bq('hs', 9000, 0.71, air * 8))

        if P.dynamic_loudness and Li < -14:
            bf = max(0, min(1, (-14 - Li) / 26))
            z = s.dyn_ls(z, np.vstack([bq('ls', 100, 0.71, 6 * bf)] * 2))
            z = s.dyn_hs(z, np.vstack([bq('hs', 10000, 0.71, 4 * bf)] * 2))

        dyn = float(P.dynamics)
        if dyn > 0.001 or P.night_mode:
            dyn = max(dyn, 0.7 if P.night_mode else 0.0)
            rs = s.rs(z); B = [s.lo(z), s.mi(rs), s.hi(rs)]
            out = np.zeros_like(z)
            for j in range(3):
                rms = np.sqrt((B[j] ** 2).mean() + 1e-12)
                d = 20 * np.log10(rms + 1e-9)
                th = s.TH[j] - (10 if P.night_mode else 0)
                rt = s.RT[j] * (1.8 if P.night_mode else 1.0)
                gr = -(d - th) * (1 - 1 / rt) * dyn if d > th else 0.0
                s.gs[j] += ex(s.TA[j] if gr < s.gs[j] else s.TR[j]) * (gr - s.gs[j])
                gn = 10 ** (s.gs[j] / 20)
                out += B[j] * np.linspace(s.mbp[j], gn, n)[:, None]
                s.mbp[j] = gn
            z = out

        if P.fast_deess:
            hf = s.deess_hp(z)
            env = s.deess_env(np.abs(hf).mean(1))
            env_db = 20 * np.log10(np.mean(env) + 1e-9)
            gr = max(-12, min(0, -env_db - 20)) if env_db > -20 else 0
            if gr < 0: z = z + s.deess_hp(z) * (10 ** (gr / 20) - 1)
            s.last_deess_gr = gr

        if P.headphone_crossfeed:
            cf = np.zeros_like(z); d = s.cf_delay
            if n > d: cf[d:] = z[:n-d]
            z = np.c_[z[:, 0] + 0.3 * cf[:, 1], z[:, 1] + 0.3 * cf[:, 0]]

        neu = not (P.bass_punch > 0.01 or P.vocal_clarity > 0.01 or P.spatial_width > 0.01
                   or P.loudness_boost_db > 0.01 or P.air_clarity > 0.01 or P.dynamics > 0.01
                   or P.night_mode or P.dolby_dialogue or P.headphone_crossfeed
                   or P.dynamic_loudness or P.fast_deess)
        cat = np.vstack([s.hw, z]); cd = np.vstack([s.hd, x])
        s.hw, s.hd = cat[n:], cd[n:]
        req = np.minimum(1.0, cl / np.maximum(np.abs(cat).max(1), 1e-9))
        g = swv(req, N + 1).min(1)

        ga = float(np.exp(-1.0 / (fs * 0.15)))
        gg = np.empty(n); prev = s.gsm
        for i in range(n):
            prev = ga * prev + (1.0 - ga) * g[i]
            gg[i] = prev
        s.gsm = prev
        gain = np.minimum(g, gg)
        wet = cat[:n] * gain[:, None]
        s.last_limiter_gr = 20 * np.log10(gain.min() + 1e-12)

        ab = s.ab + (int(P.bypass) - s.ab) * 0.1
        nt = s.nt + ((1.0 if neu else 0.0) - s.nt) * 0.1
        X = np.linspace(max(s.ab, s.nt), max(ab, nt), n)[:, None]
        s.ab, s.nt = ab, nt
        if P.match_level:
            s.dg += ((10 ** (np.clip(Lo - Li, -12, 24) / 20)) - s.dg) * 0.05
        else:
            s.dg += (1.0 - s.dg) * 0.05
        o = wet * (1 - X) + cd[:n] * (1 + (s.dg - 1) * ab) * X

        R = 1.0 - 2 * np.pi * 20.0 / s.fs
        o, s.dc_zi = lfilter([1.0, -1.0], [1.0, -R], o, axis=0, zi=s.dc_zi)

        ax = np.abs(o); th, ceil = 0.99, 0.998
        o = np.where(ax <= th, o, np.sign(o) * (th + (ceil - th) * np.tanh((ax - th) / (ceil - th))))

        s.gla += ex(1) * (gain.mean() - s.gla)
        s.mO += ex(0.4) * ((s.kO(o) ** 2).mean(0).sum() - s.mO)
        s.meter = (Li, Lo, s.g, s.last_limiter_gr)
        s.ri = np.r_[s.ri[n:], x.mean(1)]; s.ro = np.r_[s.ro[n:], o.mean(1)]

        s.classif_hist.append(x.mean(1)); s.classif_counter += 1
        if s.classif_counter >= 100 and len(s.classif_hist) >= 70:
            s._classify(); s.classif_counter = 0
        return o.astype(np.float32)

    def _classify(s):
        x = np.concatenate(list(s.classif_hist))[-32768:]
        if len(x) < 32768: return
        w = np.abs(np.fft.rfft(x * np.hanning(len(x)))) + 1e-12
        f = np.fft.rfftfreq(len(x), 1 / s.fs); p = w ** 2; t = p.sum()
        if t < 1e-9: return
        lr = p[f < 150].sum() / t; mr = p[(f >= 300) & (f < 3000)].sum() / t
        hr = p[f >= 5000].sum() / t; cen = (f * p).sum() / t
        fl = 0 if s.classif_pp is None else min(1, np.maximum(0, w - s.classif_pp).sum() / w.sum())
        s.classif_pp = w
        cr = np.abs(x).max() / (np.sqrt((x ** 2).mean()) + 1e-9)
        sc = np.array([
            5*lr-1,
            (1.2 if lr > .25 else 0)+3*hr+.3,
            1.6-3*lr-2*fl+(.5 if cr > 3.5 else 0),
            (1.5 if cen > 2200 else 0)+2*fl+1.5*mr-.5,
            4*mr-3*hr-2.5*lr+(.8 if 500 < cen < 1800 else 0)-1,
            (1.5 if cr > 4 else 0)+(6*lr if mr > .4 else 0)+1.2*(1-fl)-.5])
        e = np.exp((sc - sc.max()) * 3)
        new_prob = s.probabilities * 0.7 + e / e.sum() * 0.3
        new_dom = int(np.argmax(new_prob))
        if new_dom != s.dominant_index and new_prob[new_dom] > new_prob[s.dominant_index] * 1.3:
            s.dominant_index = new_dom
        s.probabilities = new_prob

    def get_telemetry(s):
        pre = s._spectrum(s.ri); post = s._spectrum(s.ro)
        crest = 20 * np.log10(
            np.abs(s.ro[-s.n:]).max() / (np.sqrt((s.ro[-s.n:] ** 2).mean()) + 1e-9) + 1e-9)
        return {
            'pre_spectrum_db': pre, 'post_spectrum_db': post,
            'probabilities': s.probabilities.tolist(),
            'dominant_index': s.dominant_index,
            'block_ms': s.n / s.fs * 1000,
            'crest_db': float(crest),
            'deess_gr_db': float(s.last_deess_gr),
            'limiter_gr_db': float(s.last_limiter_gr),
        }

    def _spectrum(s, buf, nb=32):
        w = np.hanning(len(buf)); m = np.abs(np.fft.rfft(buf * w))
        f = np.fft.rfftfreq(len(buf), 1 / s.fs); edges = np.geomspace(20, 20000, nb + 1)
        out = np.zeros(nb)
        for i in range(nb):
            idx = (f >= edges[i]) & (f < edges[i + 1])
            if idx.any(): out[i] = 20 * np.log10(m[idx].max() / len(buf) + 1e-9)
        return out.tolist()