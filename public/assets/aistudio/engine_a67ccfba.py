"""
Adaptive audio DSP engine — squeak-free.
Design rule: no filter SOS changes during streaming.
All dynamic behavior is applied as gain multiplication on
already-filtered (static SOS) bands.
"""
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
        if shape == ():
            s.zi = np.zeros((len(s.sos), 2))
        else:
            s.zi = np.zeros((len(s.sos), 2, shape[0]))
    def __call__(s, x):
        y, s.zi = sosfilt(s.sos, x, zi=s.zi, axis=0)
        return y
    def reset(s):
        s.zi.fill(0)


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
    TH = [-9.0, -11.0, -3.0]
    RT = [2.0, 2.0, 1.8]
    TA = [0.20, 0.25, 0.35]
    TR = [0.40, 0.55, 0.65]

    def __init__(s, n=256, fs=48000, N=64):
        s.n, s.fs, s.N = n, fs, N
        s.reset()

    def reset(s):
        n, fs, N = s.n, s.fs, s.N
        z = (2,)

        # STATIC filters — never rebuilt during streaming
        s.f_bass_lo = Sec(np.vstack([bq('lp', 85, 0.707, 0, fs)] * 2), ())
        s.f_bass_hi = Sec(np.vstack([
            bq('hp', 100, 0.707, 0, fs),
            bq('lp', 210, 0.707, 0, fs)]), ())
        s.f_vocal_lo = Sec(np.vstack([bq('pk', 1200, 0.707, 0, fs)]), ())
        s.f_vocal_hi = Sec(np.vstack([bq('pk', 3000, 0.85, 0, fs)]), ())
        s.f_side_hp = Sec(bq('hp', 160, 0.707, 0, fs), ())
        s.f_hf_band = Sec(np.vstack([
            bq('hp', 5500, 0.707, 0, fs),
            bq('lp', 11000, 0.707, 0, fs)]), z)
        s.f_deess_hp = Sec(bq('hp', 5500, 0.707, 0, fs), z)
        s.f_kI = Sec(np.vstack([bq('hs', 1681, 0.707, 4), bq('hp', 38, 0.5)]), z)
        s.f_kO = Sec(np.vstack([bq('hs', 1681, 0.707, 4), bq('hp', 38, 0.5)]), z)
        s.f_lo = Sec(np.vstack([bq('lp', 180, 0.707, 0, fs)] * 2), z)
        s.f_rs = Sec(np.vstack([bq('hp', 180, 0.707, 0, fs)] * 2), z)
        s.f_mi = Sec(np.vstack([bq('lp', 3000, 0.707, 0, fs)] * 2), z)
        s.f_hi = Sec(np.vstack([bq('hp', 3000, 0.707, 0, fs)] * 2), z)
        s.f_eq_b1 = Sec(bq('ls', 31, 0.707, 0, fs), z)
        s.f_eq_b10 = Sec(bq('hs', 16000, 0.707, 0, fs), z)
        s.f_eq_pk = [Sec(bq('pk', f, 0.85, 0, fs), z) for f in s.F[1:9]]

        s.deess_env = OnePole(0.010, fs, 1)
        s.hf_env = OnePole(0.015, fs, 1)

        # Gains / state
        s.eqT = np.zeros(10); s.eqG = np.zeros(10)
        s.mI = s.mF = s.mO = 0.0
        s.g = 0.0; s.gc = 1.0; s.gla = 1.0
        s.gs = np.zeros(3); s.mbp = np.ones(3)
        s.deharsh_gr = 0.0
        s.hf_safety_gr = 0.0

        s.N4 = N
        s.hw = np.zeros((s.N4, 2))
        s.hd = np.zeros((s.N4, 2))
        s.gsm = 1.0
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
        s.cf_delay = int(0.0003 * fs)
        s._first = True

    # Helper to apply 10-band EQ as gain on static parallel bands
    def _apply_eq(s, y, targets):
        """Apply 10-band EQ as sum of static-band gains — NO filter coefficient changes."""
        out = y.copy()
        gains = targets
        if abs(gains[0]) > 0.01:
            out = out + s.f_eq_b1(y) * (10 ** (gains[0] / 20) - 1.0)
        for i, f in enumerate(s.F[1:9]):
            if abs(gains[i + 1]) > 0.01:
                out = out + s.f_eq_pk[i](y) * (10 ** (gains[i + 1] / 20) - 1.0)
        if abs(gains[9]) > 0.01:
            out = out + s.f_eq_b10(y) * (10 ** (gains[9] / 20) - 1.0)
        return out

    def process(s, x, controls):
        P = controls
        n, fs, N = s.n, s.fs, s.N
        x = np.asarray(x, np.float64)
        if x.ndim == 1: x = np.repeat(x[:, None], 2, 1)
        if x.shape[1] == 1: x = np.repeat(x, 2, 1)
        if x.shape[1] > 2: x = x[:, :2]
        if len(x) < n:
            x = np.vstack([x, np.zeros((n - len(x), 2))])
        elif len(x) > n:
            x = x[:n]

        ex = lambda t: 1 - np.exp(-n / (fs * t))
        ceiling_lin = 10 ** (-1.0 / 20)

        out_cfg = OUTPUT_PROFILES.get(P.output_profile, OUTPUT_PROFILES['speakers'])
        prof = PROFILES[s.dominant_index] if P.auto_mode else PROFILES[P.manual_profile_index]
        base = np.array(prof.eq_offsets) * float(P.genre_eq_amount)
        out_bias = np.array(out_cfg['eq_bias'])
        bias_scale = 0.35 + 0.65 * float(P.genre_eq_amount)
        s.eqT = base + np.array(P.eq_user_offset_db) + out_bias * bias_scale

        # First block: snap eqG directly to eqT — no ramp
        if s._first:
            s.eqG = s.eqT.copy()
            s._first = False
        else:
            s.eqG += (s.eqT - s.eqG) * 0.15

        # K-meter
        ms = (s.f_kI(x) ** 2).mean(0).sum()
        s.mI += ex(0.4) * (ms - s.mI); s.mF += ex(0.1) * (ms - s.mF)
        Li = -0.691 + 10 * np.log10(s.mI + 1e-12)
        Lf = -0.691 + 10 * np.log10(s.mF + 1e-12)
        Lo = -0.691 + 10 * np.log10(s.mO + 1e-12)

        peak_cur = np.abs(x).max()
        rms_cur = np.sqrt((x ** 2).mean()) + 1e-9
        crest_cur = 20 * np.log10((peak_cur + 1e-9) / rms_cur)
        s.crest_smooth += ex(1.5) * (crest_cur - s.crest_smooth)
        s.auto_scale = min(1.0, max(0.55, 0.55 + (s.crest_smooth - 3.0) / 7.0))

        desired = min(float(P.loudness_boost_db), 9.0) * s.auto_scale
        if P.night_mode: desired = max(desired, 6.0)
        gt = desired if desired > 0 else 0.0
        s.g += (gt - s.g) * ex(0.12 if gt < s.g else 0.35)
        gT = 10 ** (s.g / 20)
        y = x * np.linspace(s.gc, gT, n)[:, None]; s.gc = gT

        # EQ — applied as gains on parallel static bands
        if np.max(np.abs(s.eqG)) > 0.01:
            y = s._apply_eq(y, s.eqG)

        m = (y[:, 0] + y[:, 1]) / 2
        sd = (y[:, 0] - y[:, 1]) / 2

        vocal = float(P.vocal_clarity)
        vocal += out_cfg.get('dialogue_boost', 0.0) * float(P.genre_eq_amount)
        if P.dolby_dialogue: vocal = min(1.0, vocal + 0.20)
        vocal = min(1.0, vocal)
        if vocal > 0.01:
            m = m + s.f_vocal_lo(m) * vocal * 3.0
            m = m + s.f_vocal_hi(m) * vocal * 2.0

        width_eff = float(np.clip(float(P.spatial_width) * out_cfg.get('width_scale', 1.0), 0, 1.20))
        sd = sd + s.f_side_hp(sd) * 0.90 * width_eff

        bass_eff = min(1.15, float(P.bass_punch) * out_cfg.get('bass_comp', 1.0))
        if bass_eff > 0.01:
            lb = s.f_bass_lo(m)
            sat = np.tanh(0.75 * lb)
            m = m + s.f_bass_hi(sat) * bass_eff * 0.32

        z = np.c_[m + sd, m - sd]

        # Air clarity — gain on HF band residue
        air = float(P.air_clarity)
        if air > 0.01:
            hf = s.f_hf_band(z)
            z = z + hf * air * 2.5

        # Dynamic loudness — static EQ via gain (no new filters)
        if P.dynamic_loudness and Li < -14:
            bf = max(0, min(1, (-14 - Li) / 26))
            z = z + (z * bf * 0.15)

        # De-Harsh — gain on static 5.5–11 kHz band
        hf_band = s.f_hf_band(z)
        env = s.hf_env(np.abs(hf_band).mean(1))
        env_db = 20 * np.log10(np.mean(env) + 1e-9)
        excess = env_db - (-22.0)
        target_gr = -min(4.0, max(0.0, excess * 0.6)) if excess > 0 else 0.0
        s.deharsh_gr += ex(0.02 if target_gr < s.deharsh_gr else 0.15) * (target_gr - s.deharsh_gr)
        if s.deharsh_gr < -0.05:
            z = z + (hf_band * (10 ** (s.deharsh_gr / 20.0) - 1.0))

        # HF safety shelf — simple gain multiply on z, applied smoothly
        if s.crest_smooth < 7.0:
            dense = (7.0 - s.crest_smooth) / 4.0
            target_hf = -min(2.5, dense * 2.5)
            s.hf_safety_gr += ex(0.25) * (target_hf - s.hf_safety_gr)
        else:
            s.hf_safety_gr += ex(0.25) * (0.0 - s.hf_safety_gr)
        if s.hf_safety_gr < -0.05:
            z = z * (10 ** (s.hf_safety_gr / 20.0))

        # Dynamics — 3-band static-filter compressor
        dyn = float(P.dynamics) + out_cfg.get('comp_boost', 0.0) * float(P.genre_eq_amount)
        dyn = float(np.clip(dyn, 0.0, 1.0))
        if dyn > 0.001 or P.night_mode:
            dyn = max(dyn, 0.65 if P.night_mode else 0.0)
            rs = s.f_rs(z); B = [s.f_lo(z), s.f_mi(rs), s.f_hi(rs)]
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

        # Fast de-ess
        if P.fast_deess:
            hf = s.f_deess_hp(z)
            env = s.deess_env(np.abs(hf).mean(1))
            env_db = 20 * np.log10(np.mean(env) + 1e-9)
            gr = max(-10, min(0, -env_db - 20)) if env_db > -20 else 0
            if gr < 0: z = z + hf * (10 ** (gr / 20) - 1)
            s.last_deess_gr = gr

        # Crossfeed
        if P.headphone_crossfeed or P.output_profile == 'headphones':
            cf = np.zeros_like(z); d = s.cf_delay
            if n > d: cf[d:] = z[:n-d]
            mix = 0.24 if P.headphone_crossfeed else 0.12
            z = np.c_[z[:, 0] + mix * cf[:, 1], z[:, 1] + mix * cf[:, 0]]

        neu = not (P.bass_punch > 0.01 or P.vocal_clarity > 0.01 or P.spatial_width > 0.01
                   or P.loudness_boost_db > 0.01 or P.air_clarity > 0.01 or P.dynamics > 0.01
                   or P.night_mode or P.dolby_dialogue or P.headphone_crossfeed
                   or P.dynamic_loudness or P.fast_deess or P.genre_eq_amount > 0.01)

        # ============ LOOK-AHEAD LIMITER (1x) ============
        cat = np.vstack([s.hw, z]); cd = np.vstack([s.hd, x])
        s.hw, s.hd = cat[n:], cd[n:]
        padded_cat = np.vstack([np.zeros((3, 2)), cat])
        padded_cd = np.vstack([np.zeros((3, 2)), cd])
        req = np.minimum(1.0, ceiling_lin / np.maximum(np.abs(padded_cat).max(1), 1e-9))
        g = swv(req, s.N4 + 1).min(1)
        if len(g) != n:
            g = np.pad(g, (0, max(0, n - len(g))))[:n]
        ga = float(np.exp(-1.0 / (fs * 0.025)))
        gg = np.empty(n); prev = s.gsm
        for i in range(n):
            prev = ga * prev + (1.0 - ga) * g[i]
            gg[i] = prev
        s.gsm = prev
        gain = np.minimum(g, gg)
        wet = padded_cat[:n] * gain[:, None]
        s.last_limiter_gr = 20 * np.log10(gain.min() + 1e-12)

        ab = s.ab + (int(P.bypass) - s.ab) * 0.1
        nt = s.nt + ((1.0 if neu else 0.0) - s.nt) * 0.1
        X = np.linspace(max(s.ab, s.nt), max(ab, nt), n)[:, None]
        s.ab, s.nt = ab, nt
        if P.match_level:
            s.dg += ((10 ** (np.clip(Lo - Li, -12, 24) / 20)) - s.dg) * 0.05
        else:
            s.dg += (1.0 - s.dg) * 0.05
        o = wet * (1 - X) + padded_cd[:n] * (1 + (s.dg - 1) * ab) * X

        R = 1.0 - 2 * np.pi * 20.0 / s.fs
        o, s.dc_zi = lfilter([1.0, -1.0], [1.0, -R], o, axis=0, zi=s.dc_zi)

        th, ceil = 0.97, 0.995
        ax = np.abs(o)
        o = np.where(ax <= th, o,
                     np.sign(o) * (th + (ceil - th) * np.tanh((ax - th) / (ceil - th))))

        s.gla += ex(1) * (gain.mean() - s.gla)
        s.mO += ex(0.4) * ((s.f_kO(o) ** 2).mean(0).sum() - s.mO)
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
        if new_dom != s.dominant_index and new_prob[new_dom] > s.probabilities[s.dominant_index] * 1.35:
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