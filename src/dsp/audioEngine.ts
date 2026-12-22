import {
  BASS_LPF_HZ,
  EQ_BANDS_HZ,
  EQ_DEFAULT_Q,
  HPF_CUTOFF_HZ,
  HPF_Q,
  LIMITER_CEILING_LINEAR,
  OUTPUT_PROFILES,
  PROFILES,
  SAMPLE_RATE,
  SPATIAL_MONO_HZ,
  UserControls,
  blendProfileParams,
} from './profiles';

export type AudioSourceKind =
  | 'synth_edm'
  | 'synth_speech'
  | 'synth_jazz'
  | 'synth_cinema'
  | 'synth_rock'
  | 'file'
  | 'mic'
  | 'device';

export interface ScannedAudioDevices {
  inputs: MediaDeviceInfo[];
  outputs: MediaDeviceInfo[];
  detectedCableInputId: string;
  detectedSpeakerOutputId: string;
  supportsSinkId: boolean;
}

export async function scanAudioDevices(requestPermission = false): Promise<ScannedAudioDevices> {
  if (!navigator.mediaDevices?.enumerateDevices) {
    return { inputs: [], outputs: [], detectedCableInputId: '', detectedSpeakerOutputId: '', supportsSinkId: false };
  }
  let all = await navigator.mediaDevices.enumerateDevices();
  const hasLabels = all.some((d) => Boolean(d.label));
  if (requestPermission && !hasLabels && navigator.mediaDevices.getUserMedia) {
    try {
      const tmp = await navigator.mediaDevices.getUserMedia({ audio: true });
      tmp.getTracks().forEach((t) => t.stop());
      all = await navigator.mediaDevices.enumerateDevices();
    } catch {
      // Proceed to enumerate whatever labels the browser already allows
    }
  }
  const inputs = all.filter(
    (d) => d.kind === 'audioinput' && d.deviceId !== 'default' && d.deviceId !== 'communications',
  );
  const outputs = all.filter(
    (d) => d.kind === 'audiooutput' && d.deviceId !== 'default' && d.deviceId !== 'communications',
  );
  const cableIn = inputs.find((d) => /cable output/i.test(d.label));
  const realOut = outputs.find((d) => d.deviceId && !/cable/i.test(d.label));
  const supportsSinkId =
    typeof AudioContext !== 'undefined' &&
    'setSinkId' in (AudioContext.prototype as unknown as Record<string, unknown>);
  return {
    inputs,
    outputs,
    detectedCableInputId: cableIn?.deviceId ?? '',
    detectedSpeakerOutputId: realOut?.deviceId ?? '',
    supportsSinkId,
  };
}

export interface LiveTelemetry {
  preSpectrumDb: Float32Array; // 32 log-spaced bands
  postSpectrumDb: Float32Array; // 32 log-spaced bands
  probabilities: number[]; // 6 profiles
  dominantIndex: number;
  blendedEqDb: number[]; // 10 bands
  effectiveBass: number;
  effectiveWidth: number;
  effectiveClarity: number;
  rmsDb: number;
  crestDb: number;
  centroidHz: number;
  rolloffHz: number;
  spectralFlux: number;
  limiterGrDb: number;
  compressorGrDb: number;
  deEssGrDb: number;
  resTamerGrDb: number;
  blockLatencyMs: number;
  postRmsDb: number;
  ctxState: string;
  ctxSampleRate: number;
}

function makeAsymmetricBassCurve(drive: number): Float32Array<ArrayBuffer> {
  const n = 1024;
  const buffer = new ArrayBuffer(n * 4);
  const curve = new Float32Array(buffer);
  for (let i = 0; i < n; i++) {
    const x = (i / (n - 1)) * 2 - 1;
    const driven = x * (1.0 + drive * 1.4);
    const odd = Math.tanh(driven);
    const even = (0.08 * (driven * driven)) / (1 + Math.abs(driven));
    curve[i] = Math.max(-1, Math.min(1, odd + even));
  }
  return curve;
}

function makeMicroCeilingCurve(): Float32Array<ArrayBuffer> {
  const n = 2048;
  const buffer = new ArrayBuffer(n * 4);
  const curve = new Float32Array(buffer);
  const ceil = LIMITER_CEILING_LINEAR; // ~0.94406 (-0.5 dBFS)
  const knee = ceil * 0.9;
  const span = Math.max(1e-6, ceil - knee);
  for (let i = 0; i < n; i++) {
    const x = (i / (n - 1)) * 2 - 1;
    const a = Math.abs(x);
    if (a <= knee) {
      curve[i] = x;
    } else {
      curve[i] = (x >= 0 ? 1 : -1) * (knee + span * Math.tanh((a - knee) / span));
    }
  }
  return curve;
}

function softmax(logits: number[], temp = 0.85): number[] {
  const maxL = Math.max(...logits);
  const exps = logits.map((v) => Math.exp((v - maxL) / temp));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

const TRUE_PEAK_LIMITER_WORKLET_CODE = `
class TruePeakLimiterProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ceiling = ${LIMITER_CEILING_LINEAR.toFixed(6)};
    this.delayLen = Math.max(16, Math.round(0.003 * sampleRate));
    this.bufL = new Float32Array(this.delayLen);
    this.bufR = new Float32Array(this.delayLen);
    this.reqRing = new Float32Array(this.delayLen);
    this.reqRing.fill(1.0);
    this.wp = 0;
    this.p0L = 0; this.p1L = 0; this.p2L = 0; this.p3L = 0;
    this.p0R = 0; this.p1R = 0; this.p2R = 0; this.p3R = 0;
    this.minReqG = 1.0;
    this.minAge = 0;
    this.limG = 1.0;
    this.att = Math.exp(-1.0 / (0.0007 * sampleRate));
    this.rel = Math.exp(-1.0 / (0.150 * sampleRate));
    // 20 Hz 1-pole DC blocker eliminates subsonic offset pops/buzz
    this.dcR = 1.0 - (2.0 * Math.PI * 20.0) / sampleRate;
    this.dcX1L = 0; this.dcY1L = 0;
    this.dcX1R = 0; this.dcY1R = 0;
    this.reportMinG = 1.0;
    this.framesSinceReport = 0;
    this.announcedAlive = false;
  }

  _maxInterSample(p0, p1, p2, p3) {
    let m = Math.max(Math.abs(p1), Math.abs(p2));
    const c0 = -0.5 * p0 + 1.5 * p1 - 1.5 * p2 + 0.5 * p3;
    const c1 = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3;
    const c2 = -0.5 * p0 + 0.5 * p2;
    const c3 = p1;
    let v = Math.abs(((c0 * 0.25 + c1) * 0.25 + c2) * 0.25 + c3);
    if (v > m) m = v;
    v = Math.abs(((c0 * 0.5 + c1) * 0.5 + c2) * 0.5 + c3);
    if (v > m) m = v;
    v = Math.abs(((c0 * 0.75 + c1) * 0.75 + c2) * 0.75 + c3);
    if (v > m) m = v;
    return m;
  }

  process(inputs, outputs) {
    const input = inputs[0];
    const output = outputs[0];
    if (!output || output.length === 0) return true;
    const outL = output[0];
    const outR = output.length > 1 ? output[1] : null;
    const inL = input && input.length > 0 ? input[0] : null;
    const inR = input && input.length > 1 ? input[1] : inL;
    const n = outL.length;
    if (!this.announcedAlive && inL) {
      this.announcedAlive = true;
      this.port.postMessage({ alive: true });
    }

    const bufL = this.bufL;
    const bufR = this.bufR;
    const reqRing = this.reqRing;
    const len = this.delayLen;
    const ceil = this.ceiling;
    const att = this.att;
    const rel = this.rel;
    let wp = this.wp;
    let limG = this.limG;
    let minReqG = this.minReqG;
    let minAge = this.minAge;
    let reportMinG = this.reportMinG;

    try {
      for (let i = 0; i < n; i++) {
        const xl = inL ? inL[i] : 0;
        const xr = inR ? inR[i] : 0;

        // Read delayed sample exiting 3ms lookahead buffer
        let dl = bufL[wp];
        let dr = bufR[wp];
        bufL[wp] = xl;
        bufR[wp] = xr;

        // Advance 4-tap Catmull-Rom history window
        this.p0L = this.p1L; this.p1L = this.p2L; this.p2L = this.p3L; this.p3L = xl;
        this.p0R = this.p1R; this.p1R = this.p2R; this.p2R = this.p3R; this.p3R = xr;

        const tpL = this._maxInterSample(this.p0L, this.p1L, this.p2L, this.p3L);
        const tpR = this._maxInterSample(this.p0R, this.p1R, this.p2R, this.p3R);
        const tp = tpL > tpR ? tpL : tpR;
        const reqG = tp > ceil ? ceil / tp : 1.0;

        reqRing[wp] = reqG;
        if (reqG <= minReqG) {
          minReqG = reqG;
          minAge = 0;
        } else {
          minAge++;
          if (minAge >= len) {
            let m = 1.0;
            let age = 0;
            for (let k = 0; k < len; k++) {
              const idx = (wp + 1 + k) % len;
              const g = reqRing[idx];
              if (g <= m) {
                m = g;
                age = len - 1 - k;
              }
            }
            minReqG = m;
            minAge = age;
          }
        }

        if (minReqG < limG) {
          limG = att * limG + (1.0 - att) * minReqG;
        } else {
          limG = rel * limG + (1.0 - rel) * minReqG;
        }
        // Anti-pump envelope: take instant safe ceiling or slower 150 ms recovery
        const effG = limG < minReqG ? limG : minReqG;
        if (effG < reportMinG) reportMinG = effG;

        dl *= effG;
        dr *= effG;

        // 20 Hz 1-pole DC blocker (kills offset buzz from bass harmonics/limiting)
        const dyL = dl - this.dcX1L + this.dcR * this.dcY1L;
        this.dcX1L = dl; this.dcY1L = dyL;
        const dyR = dr - this.dcX1R + this.dcR * this.dcY1R;
        this.dcX1R = dr; this.dcY1R = dyR;

        // Transparent top-sliver soft tanh micro-ceiling (0.96*ceil -> ceil)
        // Leaves 96% of waveform untouched bit-for-bit, eliminates hard-clip edges!
        const th = ceil * 0.96;
        const span = ceil - th;
        const aL = Math.abs(dyL);
        const aR = Math.abs(dyR);
        dl = aL <= th ? dyL : (dyL > 0 ? 1 : -1) * (th + span * Math.tanh((aL - th) / span));
        dr = aR <= th ? dyR : (dyR > 0 ? 1 : -1) * (th + span * Math.tanh((aR - th) / span));

        outL[i] = Number.isFinite(dl) ? dl : xl;
        if (outR) outR[i] = Number.isFinite(dr) ? dr : xr;

        wp++;
        if (wp >= len) wp = 0;
      }
    } catch {
      for (let i = 0; i < n; i++) {
        outL[i] = inL ? inL[i] : 0;
        if (outR) outR[i] = inR ? inR[i] : 0;
      }
    }

    this.wp = wp;
    this.limG = limG;
    this.minReqG = minReqG;
    this.minAge = minAge;
    this.framesSinceReport += n;
    if (this.framesSinceReport >= 2048) {
      const grDb = 20.0 * Math.log10(Math.max(1e-4, reportMinG));
      this.port.postMessage({ grDb });
      this.reportMinG = 1.0;
      this.framesSinceReport = 0;
    } else {
      this.reportMinG = reportMinG;
    }
    return true;
  }
}
registerProcessor('true-peak-limiter', TruePeakLimiterProcessor);
`;

export class WebAudioDspEngine {
  private ctx: AudioContext | null = null;
  private inputBus: GainNode | null = null;
  private preAnalyser: AnalyserNode | null = null;
  private postAnalyser: AnalyserNode | null = null;
  private hpf: BiquadFilterNode | null = null;
  private eqFilters: BiquadFilterNode[] = [];
  private outCompFilters: BiquadFilterNode[] = [];
  private bassDriveGain: GainNode | null = null;
  private bassBlendGain: GainNode | null = null;
  private bassBpLp: BiquadFilterNode | null = null;
  private midPresenceFilter: BiquadFilterNode | null = null;
  private midClarityFilter: BiquadFilterNode | null = null;
  private midGain: GainNode | null = null;
  private sideGain: GainNode | null = null;
  private airShelfFilter: BiquadFilterNode | null = null;
  private atmosWetGain: GainNode | null = null;
  private cfGainLR: GainNode | null = null;
  private cfGainRL: GainNode | null = null;
  private deEssFilter: BiquadFilterNode | null = null;
  private resTamerFilter: BiquadFilterNode | null = null;
  private deHarshFilter: BiquadFilterNode | null = null;
  private scFullAnalyser: AnalyserNode | null = null;
  private scDeEssAnalyser: AnalyserNode | null = null;
  private scResAnalyser: AnalyserNode | null = null;
  private scDeHarshAnalyser: AnalyserNode | null = null;
  private scKwAnalyser: AnalyserNode | null = null;
  private scTimerId: number | null = null;
  private scBuf = new Float32Array(512);
  private kwBuf = new Float32Array(1024);
  private kwMsI = 0;
  private fastDeEssDb = 0;
  private fastResDb = 0;
  private fastDeHarshDb = 0;
  private stableDominantIndex = 1;
  private compressor: DynamicsCompressorNode | null = null;
  private hissFilter: BiquadFilterNode | null = null;
  private fmLowShelf: BiquadFilterNode | null = null;
  private fmHighShelf: BiquadFilterNode | null = null;
  private boostGain: GainNode | null = null;
  private limiter: DynamicsCompressorNode | null = null;
  private truePeakWorklet: AudioWorkletNode | null = null;
  private usingTruePeakWorklet = false;
  private workletGrDb = 0;
  private activeSinkId = '';
  private bypassWet: GainNode | null = null;
  private bypassDry: GainNode | null = null;
  private masterGain: GainNode | null = null;

  private activeSourceCleanup: (() => void) | null = null;
  private fileEl: HTMLAudioElement | null = null;
  private fileNode: MediaElementAudioSourceNode | null = null;
  private micStream: MediaStream | null = null;
  private micNode: MediaStreamAudioSourceNode | null = null;

  private isRunning = false;
  private prevMag: Float32Array | null = null;
  private magBuf = new Float32Array(1024);
  private smoothedProbs = [0.16, 0.24, 0.16, 0.14, 0.14, 0.16];
  private agcGainDb = 0;
  private crestSmoothDb = 10;
  private boostAutoScale = 1.0;
  private effBoostDb = 0;
  private hissSuppressionDb = 0;
  private fmLowGainDb = 0;
  private fmHighGainDb = 0;
  private dryMatchGain = 1.0;
  private lastInferTime = 0;

  private preFreqBuf = new Float32Array(1024);
  private postFreqBuf = new Float32Array(1024);
  private timeBuf = new Float32Array(2048);
  private postTimeBuf = new Float32Array(2048);

  private currentControls: UserControls;
  private telemetry: LiveTelemetry = {
    preSpectrumDb: new Float32Array(32).fill(-75),
    postSpectrumDb: new Float32Array(32).fill(-75),
    probabilities: [0.16, 0.24, 0.16, 0.14, 0.14, 0.16],
    dominantIndex: 1,
    blendedEqDb: [...PROFILES[1].eqGainsDb],
    effectiveBass: 0.48,
    effectiveWidth: 0.62,
    effectiveClarity: 0.55,
    rmsDb: -75,
    crestDb: 12,
    centroidHz: 1850,
    rolloffHz: 4200,
    spectralFlux: 0,
    limiterGrDb: 0,
    compressorGrDb: 0,
    deEssGrDb: 0,
    resTamerGrDb: 0,
    blockLatencyMs: 10.67,
    postRmsDb: -75,
    ctxState: 'idle',
    ctxSampleRate: SAMPLE_RATE,
  };

  constructor(initialControls: UserControls) {
    this.currentControls = initialControls;
  }

  private ensureContext(): AudioContext {
    if (this.ctx) return this.ctx;
    const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    let ctx: AudioContext;
    try {
      ctx = new AudioCtx({ latencyHint: 'interactive' });
    } catch {
      ctx = new AudioCtx();
    }
    this.ctx = ctx;

    // Input bus & Pre-DSP analyser (explicit stereo prevents mono sources from leaking into Side!)
    const inputBus = ctx.createGain();
    inputBus.gain.value = 1.0;
    inputBus.channelCount = 2;
    inputBus.channelCountMode = 'explicit';
    inputBus.channelInterpretation = 'speakers';
    this.inputBus = inputBus;

    const preAnalyser = ctx.createAnalyser();
    preAnalyser.fftSize = 2048;
    preAnalyser.smoothingTimeConstant = 0.65;
    this.preAnalyser = preAnalyser;
    inputBus.connect(preAnalyser);

    // Dry bypass path
    const bypassDry = ctx.createGain();
    bypassDry.gain.value = this.currentControls.bypass ? 1 : 0;
    this.bypassDry = bypassDry;
    inputBus.connect(bypassDry);

    // 1. Subsonic protection HPF @ 35 Hz
    const hpf = ctx.createBiquadFilter();
    hpf.type = 'highpass';
    hpf.frequency.value = HPF_CUTOFF_HZ;
    hpf.Q.value = HPF_Q;
    this.hpf = hpf;
    inputBus.connect(hpf);

    // 2. 10-band DF2T EQ matching reference shapes (31 Hz lowshelf, 62-8k peaking Q=1.1, 16 kHz highshelf)
    let prev: AudioNode = hpf;
    this.eqFilters = EQ_BANDS_HZ.map((fc, idx) => {
      const f = ctx.createBiquadFilter();
      f.type = idx === 0 ? 'lowshelf' : idx === 9 ? 'highshelf' : 'peaking';
      f.frequency.value = fc;
      f.Q.value = idx === 0 || idx === 9 ? 0.71 : EQ_DEFAULT_Q;
      f.gain.value = 0;
      prev.connect(f);
      prev = f;
      return f;
    });

    // 2b. Output-specific speaker/headphone compensation (3 series peaking filters)
    const initOutCfg = OUTPUT_PROFILES[this.currentControls.outputProfile];
    this.outCompFilters = initOutCfg.compFilters.map((spec) => {
      const f = ctx.createBiquadFilter();
      f.type = 'peaking';
      f.frequency.value = spec.freqHz;
      f.Q.value = spec.q;
      f.gain.value = spec.gainDb;
      prev.connect(f);
      prev = f;
      return f;
    });

    // 3. Psychoacoustic Harmonic Bass Synthesizer (fixed smooth curve + click-free GainNode drive!)
    const bassBranchSum = ctx.createGain();
    bassBranchSum.channelCount = 2;
    bassBranchSum.channelCountMode = 'explicit';
    bassBranchSum.channelInterpretation = 'speakers';
    prev.connect(bassBranchSum);

    const lr1 = ctx.createBiquadFilter();
    lr1.type = 'lowpass';
    lr1.frequency.value = BASS_LPF_HZ;
    lr1.Q.value = 0.7071;
    const lr2 = ctx.createBiquadFilter();
    lr2.type = 'lowpass';
    lr2.frequency.value = BASS_LPF_HZ;
    lr2.Q.value = 0.7071;

    const bassDriveGain = ctx.createGain();
    bassDriveGain.gain.value = 1.0;
    this.bassDriveGain = bassDriveGain;

    const shaper = ctx.createWaveShaper();
    shaper.curve = makeAsymmetricBassCurve(0.45);
    shaper.oversample = '4x';

    const bpHp = ctx.createBiquadFilter();
    bpHp.type = 'highpass';
    bpHp.frequency.value = 100;
    bpHp.Q.value = 0.7071;
    const bpLp = ctx.createBiquadFilter();
    bpLp.type = 'lowpass';
    bpLp.frequency.value = this.currentControls.outputProfile === 'laptop' ? 210 : 260;
    bpLp.Q.value = 0.7071;
    this.bassBpLp = bpLp;

    const bassBlend = ctx.createGain();
    bassBlend.gain.value = 0.18;
    this.bassBlendGain = bassBlend;

    prev.connect(lr1);
    lr1.connect(lr2);
    lr2.connect(bassDriveGain);
    bassDriveGain.connect(shaper);
    shaper.connect(bpHp);
    bpHp.connect(bpLp);
    bpLp.connect(bassBlend);
    bassBlend.connect(bassBranchSum);

    // 4. Mid-Side Stereo Widener with <150 Hz Mono Bass Lock
    const splitter = ctx.createChannelSplitter(2);
    const merger = ctx.createChannelMerger(2);
    bassBranchSum.connect(splitter);

    const midSum = ctx.createGain();
    midSum.gain.value = 0.7071;
    const sideL = ctx.createGain();
    sideL.gain.value = 0.7071;
    const sideR = ctx.createGain();
    sideR.gain.value = -0.7071;

    splitter.connect(midSum, 0);
    splitter.connect(midSum, 1);
    splitter.connect(sideL, 0);
    splitter.connect(sideR, 1);

    const sideHighHp = ctx.createBiquadFilter();
    sideHighHp.type = 'highpass';
    sideHighHp.frequency.value = SPATIAL_MONO_HZ;
    sideHighHp.Q.value = 0.7071;
    sideL.connect(sideHighHp);
    sideR.connect(sideHighHp);

    // Dual-band reference Mid vocal presence (1.2 kHz body Q=0.9 + 3.0 kHz clarity Q=1.4)
    const midPresenceFilter = ctx.createBiquadFilter();
    midPresenceFilter.type = 'peaking';
    midPresenceFilter.frequency.value = 1200;
    midPresenceFilter.Q.value = 0.9;
    midPresenceFilter.gain.value = 0;
    this.midPresenceFilter = midPresenceFilter;

    const midClarityFilter = ctx.createBiquadFilter();
    midClarityFilter.type = 'peaking';
    midClarityFilter.frequency.value = 2300;
    midClarityFilter.Q.value = 1.6;
    midClarityFilter.gain.value = 0;
    this.midClarityFilter = midClarityFilter;

    const midGain = ctx.createGain();
    midGain.gain.value = 1.0;
    this.midGain = midGain;

    midSum.connect(midPresenceFilter);
    midPresenceFilter.connect(midClarityFilter);
    midClarityFilter.connect(midGain);

    const sideGain = ctx.createGain();
    sideGain.gain.value = 1.0;
    this.sideGain = sideGain;
    sideHighHp.connect(sideGain);

    // Subtle Atmos-style ambient Side reflection (single smooth 23ms LP @ 3.2 kHz — zero slap echo!)
    // Center Mid dialogue stays 100% dry, phase-locked & natural.
    const atmosDelay = ctx.createDelay(0.05);
    atmosDelay.delayTime.value = 0.023;
    const atmosLp = ctx.createBiquadFilter();
    atmosLp.type = 'lowpass';
    atmosLp.frequency.value = 3200;
    atmosLp.Q.value = 0.55;
    const atmosWetGain = ctx.createGain();
    atmosWetGain.gain.value = 0;
    this.atmosWetGain = atmosWetGain;

    sideGain.connect(atmosDelay);
    atmosDelay.connect(atmosLp);
    atmosLp.connect(atmosWetGain);

    const sideNeg = ctx.createGain();
    sideNeg.gain.value = -1;
    sideGain.connect(sideNeg);

    const atmosNeg = ctx.createGain();
    atmosNeg.gain.value = -1;
    atmosWetGain.connect(atmosNeg);

    const decodeScaleL = ctx.createGain();
    decodeScaleL.gain.value = 0.7071;
    const decodeScaleR = ctx.createGain();
    decodeScaleR.gain.value = 0.7071;
    midGain.connect(decodeScaleL);
    sideGain.connect(decodeScaleL);
    atmosWetGain.connect(decodeScaleL);
    midGain.connect(decodeScaleR);
    sideNeg.connect(decodeScaleR);
    atmosNeg.connect(decodeScaleR);

    // Optional Bauer-style Headphone Crossfeed
    const cfFilterL = ctx.createBiquadFilter();
    cfFilterL.type = 'lowpass';
    cfFilterL.frequency.value = 700;
    const cfFilterR = ctx.createBiquadFilter();
    cfFilterR.type = 'lowpass';
    cfFilterR.frequency.value = 700;
    const cfGainLR = ctx.createGain();
    cfGainLR.gain.value = 0;
    const cfGainRL = ctx.createGain();
    cfGainRL.gain.value = 0;
    this.cfGainLR = cfGainLR;
    this.cfGainRL = cfGainRL;

    decodeScaleL.connect(cfFilterL);
    cfFilterL.connect(cfGainLR);
    cfGainLR.connect(merger, 0, 1);

    decodeScaleR.connect(cfFilterR);
    cfFilterR.connect(cfGainRL);
    cfGainRL.connect(merger, 0, 0);

    decodeScaleL.connect(merger, 0, 0);
    decodeScaleR.connect(merger, 0, 1);

    // 5. Reference 9 kHz Air Clarity High-Shelf + Dynamic De-Esser (6.8 kHz) + Resonance Tamer (3.4 kHz)
    const airShelfFilter = ctx.createBiquadFilter();
    airShelfFilter.type = 'highshelf';
    airShelfFilter.frequency.value = 9000;
    airShelfFilter.Q.value = 0.71;
    airShelfFilter.gain.value = 0;
    this.airShelfFilter = airShelfFilter;
    merger.connect(airShelfFilter);

    const deEssFilter = ctx.createBiquadFilter();
    deEssFilter.type = 'peaking';
    deEssFilter.frequency.value = 6800;
    deEssFilter.Q.value = 1.8;
    deEssFilter.gain.value = 0;
    this.deEssFilter = deEssFilter;
    airShelfFilter.connect(deEssFilter);

    const resTamerFilter = ctx.createBiquadFilter();
    resTamerFilter.type = 'peaking';
    resTamerFilter.frequency.value = 3800;
    resTamerFilter.Q.value = 2.0;
    resTamerFilter.gain.value = 0;
    this.resTamerFilter = resTamerFilter;
    deEssFilter.connect(resTamerFilter);

    // Independent broad De-Harsh peaking notch (8.5 kHz, Q=1.1) smooths shimmer without dulling clarity
    const deHarshFilter = ctx.createBiquadFilter();
    deHarshFilter.type = 'peaking';
    deHarshFilter.frequency.value = 8500;
    deHarshFilter.Q.value = 1.1;
    deHarshFilter.gain.value = 0;
    this.deHarshFilter = deHarshFilter;
    resTamerFilter.connect(deHarshFilter);

    // Smoothed parallel sidechain taps (512-sample = 10.7 ms window, eliminates zipper/modulation squeaks!)
    const scFullAnalyser = ctx.createAnalyser();
    scFullAnalyser.fftSize = 512;
    scFullAnalyser.smoothingTimeConstant = 0.55;
    this.scFullAnalyser = scFullAnalyser;
    merger.connect(scFullAnalyser);

    const scDeEssBp = ctx.createBiquadFilter();
    scDeEssBp.type = 'bandpass';
    scDeEssBp.frequency.value = 6800;
    scDeEssBp.Q.value = 1.2;
    const scDeEssAnalyser = ctx.createAnalyser();
    scDeEssAnalyser.fftSize = 512;
    scDeEssAnalyser.smoothingTimeConstant = 0.55;
    this.scDeEssAnalyser = scDeEssAnalyser;
    merger.connect(scDeEssBp);
    scDeEssBp.connect(scDeEssAnalyser);

    const scResBp = ctx.createBiquadFilter();
    scResBp.type = 'bandpass';
    scResBp.frequency.value = 3800;
    scResBp.Q.value = 1.3;
    const scResAnalyser = ctx.createAnalyser();
    scResAnalyser.fftSize = 512;
    scResAnalyser.smoothingTimeConstant = 0.55;
    this.scResAnalyser = scResAnalyser;
    merger.connect(scResBp);
    scResBp.connect(scResAnalyser);

    const scDeHarshBp = ctx.createBiquadFilter();
    scDeHarshBp.type = 'bandpass';
    scDeHarshBp.frequency.value = 8200;
    scDeHarshBp.Q.value = 0.9;
    const scDeHarshAnalyser = ctx.createAnalyser();
    scDeHarshAnalyser.fftSize = 512;
    scDeHarshAnalyser.smoothingTimeConstant = 0.55;
    this.scDeHarshAnalyser = scDeHarshAnalyser;
    merger.connect(scDeHarshBp);
    scDeHarshBp.connect(scDeHarshAnalyser);

    const hissFilter = ctx.createBiquadFilter();
    hissFilter.type = 'lowpass';
    hissFilter.frequency.value = 17500;
    hissFilter.Q.value = 0.55;
    this.hissFilter = hissFilter;
    deHarshFilter.connect(hissFilter);

    // Fletcher-Munson ISO 226-inspired dynamic equal-loudness contour shelves (stereo series)
    const fmLowShelf = ctx.createBiquadFilter();
    fmLowShelf.type = 'lowshelf';
    fmLowShelf.frequency.value = 100;
    fmLowShelf.gain.value = 0;
    this.fmLowShelf = fmLowShelf;
    hissFilter.connect(fmLowShelf);

    const fmHighShelf = ctx.createBiquadFilter();
    fmHighShelf.type = 'highshelf';
    fmHighShelf.frequency.value = 10000;
    fmHighShelf.gain.value = 0;
    this.fmHighShelf = fmHighShelf;
    fmLowShelf.connect(fmHighShelf);

    const compressor = ctx.createDynamicsCompressor();
    compressor.threshold.value = -18;
    compressor.knee.value = 18;
    compressor.ratio.value = 2.2;
    compressor.attack.value = 0.012;
    compressor.release.value = 0.2;
    this.compressor = compressor;
    fmHighShelf.connect(compressor);

    // ITU-R BS.1770 K-weighted sidechain loudness tap (1681 Hz +4 dB shelf + 38 Hz HPF, never alters audio path)
    const kwHs = ctx.createBiquadFilter();
    kwHs.type = 'highshelf';
    kwHs.frequency.value = 1681;
    kwHs.gain.value = 4.0;
    kwHs.Q.value = 0.71;
    const kwHp = ctx.createBiquadFilter();
    kwHp.type = 'highpass';
    kwHp.frequency.value = 38;
    kwHp.Q.value = 0.5;
    const scKwAnalyser = ctx.createAnalyser();
    scKwAnalyser.fftSize = 1024;
    scKwAnalyser.smoothingTimeConstant = 0;
    this.scKwAnalyser = scKwAnalyser;
    fmHighShelf.connect(kwHs);
    kwHs.connect(kwHp);
    kwHp.connect(scKwAnalyser);

    const boostGain = ctx.createGain();
    boostGain.gain.value = 1.0;
    this.boostGain = boostGain;
    compressor.connect(boostGain);

    // Glitch-free brickwall-style DynamicsCompressor limiter + symmetric soft-tanh ceiling (-0.5 dBFS)
    // Avoids mid-playback AudioWorklet disconnect/swap clicks or sample-rate buzz on Bluetooth headsets.
    const limiter = ctx.createDynamicsCompressor();
    limiter.threshold.value = -2.0;
    limiter.knee.value = 4;
    limiter.ratio.value = 20;
    limiter.attack.value = 0.002;
    limiter.release.value = 0.15;
    this.limiter = limiter;
    boostGain.connect(limiter);

    const dcBlocker = ctx.createBiquadFilter();
    dcBlocker.type = 'highpass';
    dcBlocker.frequency.value = 20;
    dcBlocker.Q.value = 0.7071;
    limiter.connect(dcBlocker);

    const microCeiling = ctx.createWaveShaper();
    microCeiling.curve = makeMicroCeilingCurve();
    microCeiling.oversample = 'none';
    dcBlocker.connect(microCeiling);

    const bypassWet = ctx.createGain();
    bypassWet.gain.value = this.currentControls.bypass ? 0 : 1;
    this.bypassWet = bypassWet;
    microCeiling.connect(bypassWet);
    this.usingTruePeakWorklet = false;

    const masterGain = ctx.createGain();
    masterGain.gain.value = 1.0;
    masterGain.channelCount = 2;
    masterGain.channelCountMode = 'explicit';
    masterGain.channelInterpretation = 'speakers';
    this.masterGain = masterGain;

    bypassWet.connect(masterGain);
    bypassDry.connect(masterGain);

    const postAnalyser = ctx.createAnalyser();
    postAnalyser.fftSize = 2048;
    postAnalyser.smoothingTimeConstant = 0.65;
    this.postAnalyser = postAnalyser;

    masterGain.connect(postAnalyser);
    postAnalyser.connect(ctx.destination);

    this.applyControls(this.currentControls);
    this.startSidechainLoop();
    return ctx;
  }

  private computeBufRms(analyser: AnalyserNode): number {
    analyser.getFloatTimeDomainData(this.scBuf);
    let sum = 0;
    for (let i = 0; i < this.scBuf.length; i++) {
      const v = this.scBuf[i];
      sum += v * v;
    }
    return Math.sqrt(sum / this.scBuf.length + 1e-12);
  }

  private startSidechainLoop(): void {
    if (this.scTimerId !== null) return;
    // Optical-smooth 35 ms loop exclusively owns deEssFilter, resTamerFilter, and deHarshFilter.
    // Eliminates modulation squeaks/chirps while keeping clarity open through loud kuthu, rap & melody.
    this.scTimerId = window.setInterval(() => {
      if (!this.isRunning || !this.ctx || !this.scFullAnalyser || !this.scDeEssAnalyser || !this.scResAnalyser) {
        return;
      }
      if (!this.currentControls.fastDeess) {
        if (this.fastDeEssDb > 0.01 || this.fastResDb > 0.01 || this.fastDeHarshDb > 0.01) {
          this.fastDeEssDb = 0;
          this.fastResDb = 0;
          this.fastDeHarshDb = 0;
          this.telemetry.deEssGrDb = 0;
          this.telemetry.resTamerGrDb = 0;
          if (this.deEssFilter) this.deEssFilter.gain.setTargetAtTime(0, this.ctx.currentTime, 0.08);
          if (this.resTamerFilter) this.resTamerFilter.gain.setTargetAtTime(0, this.ctx.currentTime, 0.08);
          if (this.deHarshFilter) this.deHarshFilter.gain.setTargetAtTime(0, this.ctx.currentTime, 0.08);
        }
        return;
      }

      const fullRms = this.computeBufRms(this.scFullAnalyser);
      const fullDb = 20 * Math.log10(Math.max(fullRms, 1e-6));
      const boostNorm = Math.max(0, Math.min(1, this.currentControls.loudnessBoostDb / 18));
      const isLaptop = this.currentControls.outputProfile === 'laptop';
      const loudFactor = Math.max(0, Math.min(1, (fullDb + 20) / 14));
      let targetDeEss = 0;
      let targetRes = 0;
      let targetDeHarsh = 0;

      // Strict silence gate (-46 dBFS): keeps silent gaps & quiet melody intros dead clean
      if (fullDb > -46) {
        const deRms = this.computeBufRms(this.scDeEssAnalyser);
        const resRms = this.computeBufRms(this.scResAnalyser);
        const dhRms = this.scDeHarshAnalyser ? this.computeBufRms(this.scDeHarshAnalyser) : 0;
        const sibRatio = deRms / (fullRms + 1e-6);
        const resRatio = resRms / (fullRms + 1e-6);
        const dhRatio = dhRms / (fullRms + 1e-6);

        const maxDe = isLaptop ? 5.5 : 4.5;
        const maxRes = isLaptop ? 4.8 : 3.5;
        const maxDh = isLaptop ? 4.2 : 3.2;

        if (sibRatio > 0.28) {
          targetDeEss = Math.min(maxDe, (sibRatio - 0.28) * (13.0 + 4.0 * boostNorm));
        }
        if (fullDb > -40 && resRatio > 0.32) {
          targetRes = Math.min(maxRes, (resRatio - 0.32) * (11.0 + 3.5 * boostNorm));
        }
        if (dhRatio > 0.26) {
          targetDeHarsh = Math.min(maxDh, (dhRatio - 0.26) * (11.0 + 3.5 * boostNorm));
        }
        // Subtle protective floor only on laptop speakers when loud — never muddies clarity
        if (isLaptop && loudFactor > 0.3) {
          targetRes = Math.max(targetRes, loudFactor * (0.9 + 1.1 * boostNorm));
          targetDeEss = Math.max(targetDeEss, loudFactor * (0.8 + 1.0 * boostNorm));
        }
      }

      // Smooth optical ballistics (zero 18 ms zipper / chirp modulation!)
      const deCoeff = targetDeEss > this.fastDeEssDb ? 0.26 : 0.11;
      const resCoeff = targetRes > this.fastResDb ? 0.22 : 0.10;
      const dhCoeff = targetDeHarsh > this.fastDeHarshDb ? 0.22 : 0.10;
      this.fastDeEssDb += deCoeff * (targetDeEss - this.fastDeEssDb);
      this.fastResDb += resCoeff * (targetRes - this.fastResDb);
      this.fastDeHarshDb += dhCoeff * (targetDeHarsh - this.fastDeHarshDb);

      const now = this.ctx.currentTime;
      if (this.deEssFilter) {
        this.deEssFilter.gain.setTargetAtTime(-this.fastDeEssDb, now, 0.045);
      }
      if (this.resTamerFilter) {
        this.resTamerFilter.gain.setTargetAtTime(-this.fastResDb, now, 0.05);
      }
      if (this.deHarshFilter) {
        this.deHarshFilter.gain.setTargetAtTime(-this.fastDeHarshDb, now, 0.055);
      }
      this.telemetry.deEssGrDb = -Math.max(this.fastDeEssDb, this.fastDeHarshDb * 0.85);
      this.telemetry.resTamerGrDb = -this.fastResDb;
    }, 35);
  }

  private async installTruePeakWorklet(
    ctx: AudioContext,
    boostGain: GainNode,
    fallbackLimiter: DynamicsCompressorNode,
    bypassWet: GainNode,
  ): Promise<void> {
    if (!ctx.audioWorklet || typeof AudioWorkletNode === 'undefined') return;
    let blobUrl: string | null = null;
    try {
      const blob = new Blob([TRUE_PEAK_LIMITER_WORKLET_CODE], { type: 'application/javascript' });
      blobUrl = URL.createObjectURL(blob);
      await ctx.audioWorklet.addModule(blobUrl);
      if (this.ctx !== ctx) return;
      const worklet = new AudioWorkletNode(ctx, 'true-peak-limiter', {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        outputChannelCount: [2],
        channelCount: 2,
        channelCountMode: 'explicit',
        channelInterpretation: 'speakers',
      });
      const pullGain = ctx.createGain();
      pullGain.gain.value = 0;
      let swapped = false;
      worklet.port.onmessage = (ev: MessageEvent<{ grDb?: number; alive?: boolean }>) => {
        if (ev.data?.alive && !swapped && this.ctx === ctx) {
          swapped = true;
          try {
            worklet.disconnect(pullGain);
            pullGain.disconnect();
            worklet.connect(bypassWet);
            fallbackLimiter.disconnect(bypassWet);
            this.usingTruePeakWorklet = true;
          } catch {
            this.usingTruePeakWorklet = false;
          }
        }
        if (typeof ev.data?.grDb === 'number') {
          this.workletGrDb = ev.data.grDb;
        }
      };
      // Pull the worklet silently first; ONLY disconnect fallbackLimiter after it proves alive!
      boostGain.connect(worklet);
      worklet.connect(pullGain);
      pullGain.connect(ctx.destination);
      this.truePeakWorklet = worklet;
    } catch {
      // Seamlessly stay on the DynamicsCompressorNode fallback limiter
      this.usingTruePeakWorklet = false;
    } finally {
      if (blobUrl) URL.revokeObjectURL(blobUrl);
    }
  }

  public applyControls(controls: UserControls, immediate = true): void {
    this.currentControls = controls;
    if (!this.ctx) return;

    const now = this.ctx.currentTime;
    const blended = controls.autoMode
      ? blendProfileParams(this.smoothedProbs, controls.eqUserOffsetDb, controls.genreEqAmount)
      : blendProfileParams(
          PROFILES.map((_, i) => (i === controls.manualProfileIndex ? 1 : 0)),
          controls.eqUserOffsetDb,
          controls.genreEqAmount,
        );

    // Natural mastering-grade EQ curve (warm chest, unmistakable vocal clarity, zero megaphone/squeak)
    const isLaptop = controls.outputProfile === 'laptop';
    const clarity = Math.max(0, Math.min(1, controls.vocalClarity));
    const dolbyBoost = controls.dolbyDialogue ? 1.0 : 0.0;
    const boostNorm = Math.max(0, Math.min(1, controls.loudnessBoostDb / 18));
    const deEss = Math.min(2.5, this.hissSuppressionDb);
    this.eqFilters.forEach((f, idx) => {
      let g = blended.eqGainsDb[idx];
      if (idx === 3) g -= 2.2 * clarity;                                      // 250 Hz clean mud trim lets vocals pop
      else if (idx === 4) g -= 0.8 * clarity;                                 // 500 Hz boxiness cleanup
      else if (idx === 5) g += 1.6 * clarity;                                 // 1 kHz warm vocal body
      else if (idx === 6) g += 1.3 * clarity;                                 // 2 kHz crisp Tamil lyric clarity
      else if (idx === 7) g -= 1.2 * boostNorm + 1.2 * clarity;               // 4 kHz strictly tames shout/squeak
      else if (idx === 8) g -= 1.0 * boostNorm + 0.4 * deEss;                 // 8 kHz gentle sibilance polish
      else if (idx === 9) g -= 0.7 * boostNorm + 0.25 * deEss;                // 16 kHz preserve open air
      if (isLaptop) {
        // Prevent tiny laptop drivers from rattling ("kora kora") below 115 Hz or squeaking @ 4-8 kHz
        if (idx === 0) g = Math.min(g, -4.5);
        else if (idx === 1) g = Math.min(g, -1.5);
        else if (idx === 2) g = Math.min(g, 1.8);
        else if (idx === 6) g -= 0.4;
        else if (idx === 7) g -= 1.8;
        else if (idx === 8) g -= 1.4;
        else if (idx === 9) g -= 0.8;
      }
      f.gain.setTargetAtTime(Math.max(-15, Math.min(15, g)), now, 0.06);
    });

    if (this.hpf) {
      const outCfg = OUTPUT_PROFILES[controls.outputProfile];
      this.hpf.frequency.setTargetAtTime(outCfg.hpfHz, now, 0.05);
    }
    if (this.outCompFilters.length === 3) {
      const outCfg = OUTPUT_PROFILES[controls.outputProfile];
      outCfg.compFilters.forEach((spec, idx) => {
        const node = this.outCompFilters[idx];
        node.frequency.setTargetAtTime(spec.freqHz, now, 0.05);
        node.Q.setTargetAtTime(spec.q, now, 0.05);
        node.gain.setTargetAtTime(spec.gainDb, now, 0.05);
      });
    }

    // Only touch de-ess/res/de-harsh directly when fastDeess is OFF (sidechain loop exclusively owns them when ON)
    if (!controls.fastDeess) {
      if (this.deEssFilter) {
        this.deEssFilter.gain.setTargetAtTime(Math.max(-3.0, -(boostNorm * 0.6 + deEss * 0.45)), now, 0.06);
      }
      if (this.resTamerFilter) {
        this.resTamerFilter.gain.setTargetAtTime(Math.max(-2.5, -(boostNorm * 0.5)), now, 0.06);
      }
      if (this.deHarshFilter) {
        this.deHarshFilter.gain.setTargetAtTime(0, now, 0.06);
      }
    }

    // Slider-responsive blend: guarantees unmistakably rich punch, width, and vocal lift
    const bassAmt = Math.min(1, Math.max(controls.bassPunch * 0.65, blended.bassDrive * (0.45 + 1.15 * controls.bassPunch)));
    const widthAmt = Math.min(1, Math.max(controls.spatialWidth * 0.7, blended.spatialWidth * (0.5 + 1.1 * controls.spatialWidth)));
    const clarityAmt = Math.min(1, Math.max(clarity * 0.65, blended.vocalClarity * (0.45 + 1.15 * clarity)));

    if (this.bassBlendGain) {
      // Laptop: lighter warm upper-bass blend prevents cone rattle; Speakers/Headphones: full 0.35 reference punch
      this.bassBlendGain.gain.setTargetAtTime(bassAmt * (isLaptop ? 0.18 : 0.35), now, 0.04);
    }
    if (this.bassDriveGain) {
      this.bassDriveGain.gain.setTargetAtTime(isLaptop ? 0.72 + bassAmt * 0.6 : 1.1 + bassAmt * 1.4, now, 0.04);
    }
    if (this.bassBpLp) {
      this.bassBpLp.frequency.setTargetAtTime(isLaptop ? 210 : 260, now, 0.05);
    }
    if (this.sideGain) {
      // Dynamic mid-priority Side ducking makes vocals pop forward cleanly without boosting harsh treble
      const isMovie = controls.listeningMode === 'movie_atmos';
      const clarityDuck = Math.max(0, clarity - 0.3) * 0.22;
      const sideDuck = controls.dolbyDialogue ? 1.0 - 0.22 * clarity : 1.0 - clarityDuck;
      const baseWidth = isLaptop
        ? isMovie
          ? 1.05 + 0.85 * widthAmt
          : 1.0 + 0.65 * widthAmt
        : isMovie
          ? 1.15 + 1.35 * widthAmt
          : 1.0 + 1.2 * widthAmt;
      this.sideGain.gain.setTargetAtTime(baseWidth * sideDuck, now, 0.04);
    }
    if (this.atmosWetGain) {
      const isMovie = controls.listeningMode === 'movie_atmos';
      this.atmosWetGain.gain.setTargetAtTime(
        isMovie ? (isLaptop ? 0.06 + 0.06 * widthAmt : 0.1 + 0.1 * widthAmt) : 0,
        now,
        0.06,
      );
    }
    const effVocal = Math.min(1, clarity + (controls.dolbyDialogue ? 0.25 : 0));
    if (this.midPresenceFilter) {
      // Warm 1.2 kHz vocal body — strong unmistakable lift with zero harshness or rattle
      const vBody = isLaptop
        ? Math.min(4.6, effVocal * 4.2 + dolbyBoost * 0.4)
        : Math.min(5.6, effVocal * 5.0 + dolbyBoost * 0.6);
      this.midPresenceFilter.gain.setTargetAtTime(vBody, now, 0.04);
    }
    if (this.midClarityFilter) {
      // Focused 2.3 kHz lyric intelligibility (Q=1.6 keeps 3.8 kHz squeak band flat!)
      const vClar = isLaptop
        ? Math.min(3.4, effVocal * 3.0 + dolbyBoost * 0.4)
        : Math.min(4.4, effVocal * 3.8 + dolbyBoost * 0.6);
      this.midClarityFilter.gain.setTargetAtTime(vClar, now, 0.04);
    }
    if (this.midGain) {
      const midTarget =
        1.0 + (isLaptop ? 0.16 : 0.2) * clarity + dolbyBoost * (isLaptop ? 0.08 : 0.1);
      this.midGain.gain.setTargetAtTime(midTarget, now, 0.04);
    }
    if (this.airShelfFilter) {
      // Steady, silky 9 kHz air high-shelf (never fights sidechain loop!)
      const airAmt = Math.max(0, Math.min(1, controls.airClarity));
      const baseAir = isLaptop
        ? airAmt * 1.4 - boostNorm * 0.9
        : airAmt * 2.8 - boostNorm * 1.2;
      const clampedAir = Math.max(isLaptop ? -1.2 : -0.8, Math.min(isLaptop ? 1.4 : 2.8, baseAir));
      this.airShelfFilter.gain.setTargetAtTime(clampedAir, now, 0.12);
    }
    if (this.cfGainLR && this.cfGainRL) {
      const allowCf = !isLaptop;
      const cfLevel = allowCf && controls.headphoneCrossfeed ? 0.24 : 0;
      this.cfGainLR.gain.setTargetAtTime(cfLevel, now, 0.05);
      this.cfGainRL.gain.setTargetAtTime(cfLevel, now, 0.05);
    }
    if (this.fmLowShelf && this.fmHighShelf) {
      if (!controls.dynamicLoudness) {
        this.fmLowShelf.gain.setTargetAtTime(0, now, 0.08);
        this.fmHighShelf.gain.setTargetAtTime(0, now, 0.08);
      } else {
        this.fmLowShelf.gain.setTargetAtTime(isLaptop ? Math.min(2.0, this.fmLowGainDb * 0.35) : this.fmLowGainDb, now, 0.12);
        this.fmHighShelf.gain.setTargetAtTime(isLaptop ? Math.min(1.5, this.fmHighGainDb * 0.38) : this.fmHighGainDb, now, 0.12);
      }
    }
    if (this.compressor) {
      const userDyn = Math.max(0, Math.min(1, controls.dynamics));
      const effDyn = Math.min(1, Math.max(userDyn, blended.compressionAmount * (0.45 + 0.55 * userDyn)));
      if (controls.nightMode || controls.dolbyDialogue) {
        this.compressor.threshold.setTargetAtTime(isLaptop ? -22 : -20, now, 0.08);
        this.compressor.ratio.setTargetAtTime(controls.nightMode ? 2.4 + effDyn * 0.4 : 1.9 + effDyn * 0.4, now, 0.08);
      } else {
        this.compressor.threshold.setTargetAtTime(-14 - effDyn * 7, now, 0.08);
        this.compressor.ratio.setTargetAtTime(1.25 + effDyn * 1.6, now, 0.08);
      }
    }
    if (this.limiter) {
      // Smooth clean headroom ceiling (-2.8 laptop / -1.6 speakers) lets Boost feel loud without clipping or rattle
      this.limiter.threshold.setTargetAtTime(isLaptop ? -2.8 : -1.6, now, 0.05);
    }
    if (this.boostGain) {
      // Linear across full 0-100% slider (0..9 dB laptop / 0..12 dB speakers) — zero dead zone above 40%!
      const rawBoostDb = Math.max(0, Math.min(18, controls.loudnessBoostDb));
      const boostRatio = rawBoostDb / 18;
      const safeBoostDb = isLaptop
        ? boostRatio * 9.0 * this.boostAutoScale
        : boostRatio * 12.0 * this.boostAutoScale;
      const agcDb = controls.nightMode
        ? Math.min(isLaptop ? 2.5 : 4.5, this.agcGainDb) * this.boostAutoScale
        : 0;
      const maxTotalDb = isLaptop ? 10.5 : 14.0;
      const clampedTargetDb = Math.min(maxTotalDb, safeBoostDb + agcDb);
      if (immediate || !this.isRunning) {
        this.effBoostDb = clampedTargetDb;
      }
      const appliedDb = Math.min(maxTotalDb, immediate || !this.isRunning ? clampedTargetDb : this.effBoostDb);
      this.boostGain.gain.setTargetAtTime(Math.pow(10, appliedDb / 20), now, immediate ? 0.045 : 0.14);
    }
    if (this.bypassWet && this.bypassDry) {
      this.bypassWet.gain.setTargetAtTime(controls.bypass ? 0 : 1, now, 0.02);
      this.bypassDry.gain.setTargetAtTime(
        controls.bypass ? (controls.matchLevel ? this.dryMatchGain : 1.0) : 0,
        now,
        0.02,
      );
    }

    this.telemetry.blendedEqDb = blended.eqGainsDb;
    this.telemetry.effectiveBass = bassAmt;
    this.telemetry.effectiveWidth = widthAmt;
    this.telemetry.effectiveClarity = clarityAmt;
    this.telemetry.dominantIndex = controls.autoMode
      ? this.stableDominantIndex
      : controls.manualProfileIndex;
  }

  public stopSource(): void {
    if (this.activeSourceCleanup) {
      this.activeSourceCleanup();
      this.activeSourceCleanup = null;
    }
    if (this.fileEl) {
      this.fileEl.pause();
    }
    if (this.micStream) {
      this.micStream.getTracks().forEach((t) => t.stop());
      this.micStream = null;
    }
    if (this.micNode) {
      this.micNode.disconnect();
      this.micNode = null;
    }
    this.isRunning = false;
  }

  private async resumeWithTimeout(ctx: AudioContext, timeoutMs = 1200): Promise<void> {
    if (ctx.state !== 'suspended') return;
    try {
      await Promise.race([
        ctx.resume(),
        new Promise<never>((_, reject) =>
          window.setTimeout(() => reject(new Error('AudioContext resume timeout')), timeoutMs),
        ),
      ]);
    } catch {
      // Caller checks ctx.state and reports/falls back cleanly
    }
  }

  public async startSynth(kind: Exclude<AudioSourceKind, 'file' | 'mic'>, outputDeviceId?: string): Promise<void> {
    this.stopSource();
    const ctx = this.ensureContext();
    await this.resumeWithTimeout(ctx);
    if (outputDeviceId !== undefined) {
      await this.setOutputDevice(outputDeviceId);
    }
    await this.resumeWithTimeout(ctx);
    const dest = this.inputBus!;
    this.isRunning = true;

    const timers: number[] = [];
    const nodes: AudioNode[] = [];

    const makeStereoPanner = (pan: number) => {
      const p = ctx.createStereoPanner();
      p.pan.value = pan;
      p.connect(dest);
      return p;
    };

    const scheduleDisconnect = (osc: OscillatorNode | AudioBufferSourceNode, extra: AudioNode[], stopAfterSec: number) => {
      osc.onended = () => {
        try {
          osc.disconnect();
          extra.forEach((n) => n.disconnect());
        } catch {
          // Ignore already-disconnected nodes
        }
      };
      osc.stop(ctx.currentTime + stopAfterSec);
    };

    if (kind === 'synth_edm') {
      // Clean modern melodic electronic groove (pure sine kick + warm triangle chords + soft hat — ZERO sawtooth buzz!)
      const chords = [
        [220.0, 261.63, 329.63],   // Am
        [174.61, 220.0, 261.63],   // F
        [196.0, 246.94, 293.66],   // G
        [164.81, 196.0, 246.94],   // Em
      ];
      const bassNotes = [110.0, 87.31, 98.0, 82.41];
      let step = 0;
      const playBeat = () => {
        const now = ctx.currentTime;
        const bar = Math.floor(step / 4) % chords.length;

        // Clean punchy sine kick
        const kick = ctx.createOscillator();
        const kg = ctx.createGain();
        kick.type = 'sine';
        kick.frequency.setValueAtTime(112, now);
        kick.frequency.exponentialRampToValueAtTime(48, now + 0.12);
        kg.gain.setValueAtTime(0.001, now);
        kg.gain.linearRampToValueAtTime(0.32, now + 0.006);
        kg.gain.exponentialRampToValueAtTime(0.001, now + 0.24);
        kick.connect(kg).connect(dest);
        kick.start(now);
        scheduleDisconnect(kick, [kg], 0.26);

        // Warm clean sine sub bass on off-beat (zero sawtooth buzz!)
        const bass = ctx.createOscillator();
        const bg = ctx.createGain();
        bass.type = 'sine';
        bass.frequency.value = bassNotes[bar];
        bg.gain.setValueAtTime(0.001, now + 0.14);
        bg.gain.linearRampToValueAtTime(0.16, now + 0.16);
        bg.gain.exponentialRampToValueAtTime(0.001, now + 0.42);
        bass.connect(bg).connect(dest);
        bass.start(now + 0.14);
        scheduleDisconnect(bass, [bg], 0.45);

        // Melodic stereo triangle chord stab on beat 1 & 3
        if (step % 2 === 0) {
          chords[bar].forEach((f, idx) => {
            const osc = ctx.createOscillator();
            const lp = ctx.createBiquadFilter();
            const g = ctx.createGain();
            const pan = makeStereoPanner(idx === 0 ? -0.45 : idx === 1 ? 0.0 : 0.45);
            osc.type = 'triangle';
            osc.frequency.value = f;
            lp.type = 'lowpass';
            lp.frequency.value = 1800;
            g.gain.setValueAtTime(0.001, now);
            g.gain.linearRampToValueAtTime(0.075, now + 0.02);
            g.gain.exponentialRampToValueAtTime(0.001, now + 0.55);
            osc.connect(lp).connect(g).connect(pan);
            osc.start(now);
            scheduleDisconnect(osc, [lp, g, pan], 0.58);
          });
        }

        // Gentle airy hi-hat tick
        const bufSize = Math.floor(ctx.sampleRate * 0.03);
        const nb = ctx.createBuffer(1, bufSize, ctx.sampleRate);
        const d = nb.getChannelData(0);
        for (let i = 0; i < bufSize; i++) d[i] = (Math.random() * 2 - 1) * Math.exp(-i / (bufSize * 0.22));
        const hat = ctx.createBufferSource();
        hat.buffer = nb;
        const hp = ctx.createBiquadFilter();
        hp.type = 'highpass';
        hp.frequency.value = 8200;
        const hg = ctx.createGain();
        hg.gain.value = 0.055;
        const panH = makeStereoPanner(step % 2 === 0 ? -0.3 : 0.3);
        hat.connect(hp).connect(hg).connect(panH);
        hat.start(now + 0.24);
        scheduleDisconnect(hat, [hp, hg, panH], 0.3);

        step++;
      };
      playBeat();
      timers.push(window.setInterval(playBeat, 480));
    } else if (kind === 'synth_jazz') {
      const chords = [
        [220.0, 261.63, 329.63, 392.0],
        [174.61, 220.0, 261.63, 329.63],
        [196.0, 246.94, 293.66, 349.23],
        [164.81, 196.0, 246.94, 293.66],
      ];
      let idx = 0;
      const playChord = () => {
        const now = ctx.currentTime;
        const chord = chords[idx % chords.length];
        chord.forEach((f, i) => {
          const osc = ctx.createOscillator();
          osc.type = i === 0 ? 'triangle' : 'sine';
          osc.frequency.value = f;
          const g = ctx.createGain();
          const pan = makeStereoPanner(-0.5 + i * 0.33);
          g.gain.setValueAtTime(0.001, now);
          g.gain.linearRampToValueAtTime(0.095, now + 0.06);
          g.gain.exponentialRampToValueAtTime(0.0015, now + 1.5);
          osc.connect(g).connect(pan);
          osc.start(now);
          scheduleDisconnect(osc, [g, pan], 1.55);
        });
        idx++;
      };
      playChord();
      timers.push(window.setInterval(playChord, 1650));
    } else if (kind === 'synth_speech') {
      // Soft melodic vocal-range formant cadence (warm triangle, zero harsh sawtooth buzz!)
      const notes = [196.0, 220.0, 246.94, 220.0, 174.61, 196.0];
      let step = 0;
      const playSyllable = () => {
        const now = ctx.currentTime;
        const osc = ctx.createOscillator();
        osc.type = 'triangle';
        const f0 = notes[step % notes.length];
        osc.frequency.setValueAtTime(f0, now);
        osc.frequency.linearRampToValueAtTime(f0 * 1.03, now + 0.14);

        const lp = ctx.createBiquadFilter();
        lp.type = 'lowpass';
        lp.frequency.value = 1600 + (step % 3) * 400;

        const g = ctx.createGain();
        g.gain.setValueAtTime(0.001, now);
        g.gain.linearRampToValueAtTime(0.18, now + 0.03);
        g.gain.exponentialRampToValueAtTime(0.0015, now + 0.28);

        osc.connect(lp).connect(g).connect(dest);
        osc.start(now);
        scheduleDisconnect(osc, [lp, g], 0.32);
        step++;
      };
      playSyllable();
      timers.push(window.setInterval(playSyllable, 360));
    } else if (kind === 'synth_rock') {
      // Clean warm acoustic/electric plucked fifths + gentle kick (ZERO harsh waveshaper fuzz!)
      const roots = [110.0, 110.0, 130.81, 146.83, 110.0, 164.81, 146.83, 130.81];
      let step = 0;
      const playRiff = () => {
        const now = ctx.currentTime;
        const root = roots[step % roots.length];
        [root, root * 1.498, root * 2].forEach((f, i) => {
          const osc = ctx.createOscillator();
          osc.type = i === 0 ? 'triangle' : 'sine';
          osc.frequency.value = f;
          const lp = ctx.createBiquadFilter();
          lp.type = 'lowpass';
          lp.frequency.value = 2100;
          const g = ctx.createGain();
          const pan = makeStereoPanner(i === 1 ? 0.4 : -0.4);
          g.gain.setValueAtTime(0.001, now);
          g.gain.linearRampToValueAtTime(i === 0 ? 0.14 : 0.08, now + 0.015);
          g.gain.exponentialRampToValueAtTime(0.0015, now + 0.32);
          osc.connect(lp).connect(g).connect(pan);
          osc.start(now);
          scheduleDisconnect(osc, [lp, g, pan], 0.35);
        });
        step++;
      };
      playRiff();
      timers.push(window.setInterval(playRiff, 360));
    } else {
      // Movie / Cinematic warm stereo pad progression + gentle sub bloom (no harsh sawtooth buzz!)
      const chords = [
        [146.83, 220.0, 261.63, 329.63], // Dm9
        [116.54, 174.61, 220.0, 293.66], // Bbmaj7
        [130.81, 196.0, 246.94, 329.63], // Cmaj7
        [110.0, 164.81, 220.0, 261.63],  // Am7
      ];
      let idx = 0;
      const playCinemaChord = () => {
        const now = ctx.currentTime;
        const chord = chords[idx % chords.length];
        chord.forEach((f, i) => {
          const osc = ctx.createOscillator();
          osc.type = i === 0 ? 'sine' : 'triangle';
          osc.frequency.value = f;
          const lp = ctx.createBiquadFilter();
          lp.type = 'lowpass';
          lp.frequency.value = i === 0 ? 220 : 1200;
          const g = ctx.createGain();
          g.gain.setValueAtTime(0.001, now);
          g.gain.linearRampToValueAtTime(i === 0 ? 0.18 : 0.075, now + 0.35);
          g.gain.exponentialRampToValueAtTime(0.002, now + 2.3);
          const pan = makeStereoPanner(i === 0 ? 0 : -0.65 + (i - 1) * 0.65);
          osc.connect(lp).connect(g).connect(pan);
          osc.start(now);
          scheduleDisconnect(osc, [lp, g, pan], 2.35);
        });
        idx++;
      };
      playCinemaChord();
      timers.push(window.setInterval(playCinemaChord, 2200));
    }

    this.activeSourceCleanup = () => {
      timers.forEach((id) => window.clearInterval(id));
      nodes.forEach((n) => n.disconnect());
    };
  }

  public async startFile(file: File, outputDeviceId?: string): Promise<void> {
    this.stopSource();
    const ctx = this.ensureContext();
    await this.resumeWithTimeout(ctx);
    if (outputDeviceId !== undefined) {
      await this.setOutputDevice(outputDeviceId);
    }
    await this.resumeWithTimeout(ctx);
    const url = URL.createObjectURL(file);
    if (!this.fileEl) {
      this.fileEl = new Audio();
      this.fileEl.loop = true;
      this.fileNode = ctx.createMediaElementSource(this.fileEl);
      this.fileNode.connect(this.inputBus!);
    }
    this.fileEl.muted = false;
    this.fileEl.volume = 1.0;
    this.fileEl.src = url;
    await this.fileEl.play();
    this.isRunning = true;
    this.activeSourceCleanup = () => {
      if (this.fileEl) this.fileEl.pause();
      URL.revokeObjectURL(url);
    };
  }

  public async startMic(outputDeviceId?: string): Promise<void> {
    this.stopSource();
    const ctx = this.ensureContext();
    await this.resumeWithTimeout(ctx);
    if (outputDeviceId !== undefined) {
      await this.setOutputDevice(outputDeviceId);
    }
    await this.resumeWithTimeout(ctx);
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    this.micStream = stream;
    this.micNode = ctx.createMediaStreamSource(stream);
    this.micNode.connect(this.inputBus!);
    this.isRunning = true;
  }

  public async setOutputDevice(outputDeviceId: string): Promise<boolean> {
    const normalized = outputDeviceId || '';
    if (normalized === this.activeSinkId) return true;
    const ctx = this.ensureContext() as AudioContext & { setSinkId?: (id: string) => Promise<void> };
    if (typeof ctx.setSinkId !== 'function') return normalized === '';
    try {
      await Promise.race([
        ctx.setSinkId(normalized),
        new Promise<never>((_, reject) => window.setTimeout(() => reject(new Error('setSinkId timeout')), 1200)),
      ]);
      this.activeSinkId = normalized;
      await this.resumeWithTimeout(ctx);
      return true;
    } catch {
      // Never leave audio routed to a hung/rejected sink
      return false;
    }
  }

  private buildStereoChimeWavUrl(): string {
    const sr = 44100;
    const n = sr; // 1.0 second
    const buf = new ArrayBuffer(44 + n * 4);
    const view = new DataView(buf);
    const writeStr = (o: number, s: string) => {
      for (let i = 0; i < s.length; i++) view.setUint8(o + i, s.charCodeAt(i));
    };
    writeStr(0, 'RIFF');
    view.setUint32(4, 36 + n * 4, true);
    writeStr(8, 'WAVE');
    writeStr(12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 2, true);
    view.setUint32(24, sr, true);
    view.setUint32(28, sr * 4, true);
    view.setUint16(32, 4, true);
    view.setUint16(34, 16, true);
    writeStr(36, 'data');
    view.setUint32(40, n * 4, true);
    for (let i = 0; i < n; i++) {
      const t = i / sr;
      let l = 0;
      let r = 0;
      if (t < 0.3) {
        l = 0.5 * Math.sin(2 * Math.PI * 523.25 * t) * Math.sin((Math.PI * t) / 0.3);
      } else if (t >= 0.34 && t < 0.64) {
        const dt = t - 0.34;
        r = 0.5 * Math.sin(2 * Math.PI * 659.25 * dt) * Math.sin((Math.PI * dt) / 0.3);
      } else if (t >= 0.68 && t < 0.98) {
        const dt = t - 0.68;
        const v = 0.44 * Math.sin(2 * Math.PI * 783.99 * dt) * Math.sin((Math.PI * dt) / 0.3);
        l = v;
        r = v;
      }
      view.setInt16(44 + i * 4, Math.max(-1, Math.min(1, l)) * 32767, true);
      view.setInt16(44 + i * 4 + 2, Math.max(-1, Math.min(1, r)) * 32767, true);
    }
    return URL.createObjectURL(new Blob([buf], { type: 'audio/wav' }));
  }

  public async playDirectHtmlBeep(outputDeviceId?: string): Promise<{ ok: boolean; routed: boolean; error?: string }> {
    let url = '';
    try {
      url = this.buildStereoChimeWavUrl();
      const a = new Audio(url) as HTMLAudioElement & { setSinkId?: (id: string) => Promise<void> };
      a.volume = 1.0;
      a.muted = false;
      a.onended = () => URL.revokeObjectURL(url);
      a.onerror = () => URL.revokeObjectURL(url);
      let routed = true;
      if (outputDeviceId && typeof a.setSinkId === 'function') {
        try {
          await Promise.race([
            a.setSinkId(outputDeviceId),
            new Promise<never>((_, reject) => window.setTimeout(() => reject(new Error('setSinkId timeout')), 1200)),
          ]);
        } catch {
          routed = false;
        }
      }
      await a.play();
      return { ok: true, routed };
    } catch (err) {
      if (url) URL.revokeObjectURL(url);
      return { ok: false, routed: false, error: err instanceof Error ? err.message : 'Playback blocked' };
    }
  }

  public async playTestChime(outputDeviceId?: string): Promise<{ ok: boolean; routed: boolean; sampleRate: number; state: string; usedFallback?: boolean; error?: string }> {
    const ctx = this.ensureContext();
    await this.resumeWithTimeout(ctx);
    let routed = true;
    if (outputDeviceId !== undefined) {
      routed = await this.setOutputDevice(outputDeviceId);
    }
    await this.resumeWithTimeout(ctx);
    if (ctx.state !== 'running') {
      const fb = await this.playDirectHtmlBeep(outputDeviceId || undefined);
      return { ok: fb.ok, routed: fb.routed, sampleRate: ctx.sampleRate, state: ctx.state, usedFallback: true, error: fb.error };
    }
    // Direct L -> R -> Both stereo chime routed straight to ctx.destination
    // so you can confirm headphones/laptop speakers even if an enhancer is bypassed.
    const now = ctx.currentTime;
    const notes: Array<[number, number, number]> = [
      [0.0, 523.25, -1.0],  // Left: C5
      [0.32, 659.25, 1.0],  // Right: E5
      [0.64, 783.99, 0.0],  // Center: G5
    ];
    for (const [offset, freq, panVal] of notes) {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      const pan = ctx.createStereoPanner();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(freq, now + offset);
      pan.pan.value = panVal;
      gain.gain.setValueAtTime(0.0001, now + offset);
      gain.gain.exponentialRampToValueAtTime(0.36, now + offset + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + offset + 0.28);
      osc.connect(gain).connect(pan).connect(ctx.destination);
      osc.onended = () => {
        try {
          osc.disconnect();
          gain.disconnect();
          pan.disconnect();
        } catch {
          // Ignore already disconnected nodes
        }
      };
      osc.start(now + offset);
      osc.stop(now + offset + 0.3);
    }
    return { ok: true, routed, sampleRate: ctx.sampleRate, state: ctx.state };
  }

  public async startDeviceInput(inputDeviceId?: string, outputDeviceId?: string): Promise<void> {
    this.stopSource();
    const ctx = this.ensureContext();
    await this.resumeWithTimeout(ctx);
    if (outputDeviceId !== undefined) {
      await this.setOutputDevice(outputDeviceId);
    }
    await this.resumeWithTimeout(ctx);
    const audioConstraints: MediaTrackConstraints = {
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: false,
      channelCount: 2,
    };
    if (inputDeviceId) {
      audioConstraints.deviceId = { exact: inputDeviceId };
    }
    const stream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraints });
    this.micStream = stream;
    this.micNode = ctx.createMediaStreamSource(stream);
    this.micNode.connect(this.inputBus!);
    this.isRunning = true;
  }

  private downsample32Bands(freqDb: Float32Array, out: Float32Array): void {
    const nyquist = (this.ctx?.sampleRate || SAMPLE_RATE) * 0.5;
    const minHz = 30;
    const maxHz = 18000;
    const nBins = freqDb.length;
    for (let i = 0; i < 32; i++) {
      const f0 = minHz * Math.pow(maxHz / minHz, i / 32);
      const f1 = minHz * Math.pow(maxHz / minHz, (i + 1) / 32);
      const b0 = Math.max(0, Math.floor((f0 / nyquist) * nBins));
      const b1 = Math.min(nBins - 1, Math.max(b0 + 1, Math.floor((f1 / nyquist) * nBins)));
      let sum = 0;
      for (let b = b0; b <= b1; b++) sum += freqDb[b];
      const avg = sum / (b1 - b0 + 1);
      out[i] = Math.max(-75, Math.min(0, avg));
    }
  }

  public sampleTelemetry(): LiveTelemetry {
    if (this.ctx) {
      this.telemetry.ctxState = this.ctx.state;
      this.telemetry.ctxSampleRate = this.ctx.sampleRate;
    }
    if (!this.isRunning || !this.preAnalyser || !this.postAnalyser || !this.ctx) {
      return this.telemetry;
    }

    this.preAnalyser.getFloatFrequencyData(this.preFreqBuf);
    this.postAnalyser.getFloatFrequencyData(this.postFreqBuf);
    this.downsample32Bands(this.preFreqBuf, this.telemetry.preSpectrumDb);
    this.downsample32Bands(this.postFreqBuf, this.telemetry.postSpectrumDb);

    // Time-domain RMS & Crest Factor
    this.preAnalyser.getFloatTimeDomainData(this.timeBuf);
    let sumSq = 0;
    let peak = 0;
    for (let i = 0; i < this.timeBuf.length; i++) {
      const v = this.timeBuf[i];
      sumSq += v * v;
      if (Math.abs(v) > peak) peak = Math.abs(v);
    }
    const rms = Math.sqrt(sumSq / this.timeBuf.length + 1e-12);
    const rmsDb = 20 * Math.log10(Math.max(rms, 1e-6));
    const crestDb = 20 * Math.log10(Math.max(peak / rms, 1));
    this.postAnalyser.getFloatTimeDomainData(this.postTimeBuf);
    let postSumSq = 0;
    for (let i = 0; i < this.postTimeBuf.length; i++) {
      const v = this.postTimeBuf[i];
      postSumSq += v * v;
    }
    const postRms = Math.sqrt(postSumSq / this.postTimeBuf.length + 1e-12);
    const postRmsDb = 20 * Math.log10(Math.max(postRms, 1e-6));
    this.telemetry.rmsDb = rmsDb;
    this.telemetry.postRmsDb = postRmsDb;
    this.telemetry.ctxState = this.ctx.state;
    this.telemetry.ctxSampleRate = this.ctx.sampleRate;
    this.telemetry.crestDb = crestDb;
    this.telemetry.compressorGrDb = this.compressor ? this.compressor.reduction : 0;
    this.telemetry.limiterGrDb = this.usingTruePeakWorklet
      ? this.workletGrDb
      : this.limiter
        ? this.limiter.reduction
        : 0;

    // Optional loudness-matched A/B bypass (tracks post/pre RMS smoothly so tone comparison is fair)
    if (this.currentControls.matchLevel && rms > 1e-4 && postRms > 1e-4) {
      const targetMatch = Math.max(0.45, Math.min(2.0, postRms / rms));
      this.dryMatchGain += 0.12 * (targetMatch - this.dryMatchGain);
    } else {
      this.dryMatchGain += 0.2 * (1.0 - this.dryMatchGain);
    }
    if (this.currentControls.bypass && this.bypassDry && this.ctx) {
      this.bypassDry.gain.setTargetAtTime(
        this.currentControls.matchLevel ? this.dryMatchGain : 1.0,
        this.ctx.currentTime,
        0.04,
      );
    }

    // Run 500 ms AI spectral inference
    const nowMs = performance.now();
    if (nowMs - this.lastInferTime >= 500) {
      this.lastInferTime = nowMs;
      const nyquist = SAMPLE_RATE * 0.5;
      const nBins = this.preFreqBuf.length;
      const mag = this.magBuf;
      let magSum = 0;
      let weightedSum = 0;
      let flux = 0;

      for (let i = 0; i < nBins; i++) {
        const m = Math.pow(10, Math.max(-90, this.preFreqBuf[i]) / 20);
        mag[i] = m;
        magSum += m;
        weightedSum += m * (i / nBins) * nyquist;
        if (this.prevMag) {
          const diff = m - this.prevMag[i];
          if (diff > 0) flux += diff;
        }
      }
      if (!this.prevMag) this.prevMag = new Float32Array(nBins);
      this.prevMag.set(mag);
      const centroidHz = magSum > 1e-7 ? weightedSum / magSum : 1500;
      let acc = 0;
      let rolloffHz = 4000;
      const target = 0.85 * magSum;
      for (let i = 0; i < nBins; i++) {
        acc += mag[i];
        if (acc >= target) {
          rolloffHz = (i / nBins) * nyquist;
          break;
        }
      }

      const bandEnergy = (lo: number, hi: number) => {
        const b0 = Math.floor((lo / nyquist) * nBins);
        const b1 = Math.min(nBins - 1, Math.floor((hi / nyquist) * nBins));
        let e = 0;
        for (let b = b0; b <= b1; b++) e += mag[b] * mag[b];
        return e;
      };
      const sub = bandEnergy(20, 80);
      const bass = bandEnergy(80, 220);
      const lowmid = bandEnergy(220, 600);
      const mid = bandEnergy(600, 2200);
      const presence = bandEnergy(2200, 6500);
      const air = bandEnergy(6500, 18000);
      const total = Math.max(1e-12, sub + bass + lowmid + mid + presence + air);
      const r = [sub / total, bass / total, lowmid / total, mid / total, presence / total, air / total];

      this.telemetry.centroidHz = centroidHz;
      this.telemetry.rolloffHz = rolloffHz;
      this.telemetry.spectralFlux = flux * 20;

      if (rmsDb > -52) {
        const centroidKhz = centroidHz / 1000;
        const normFlux = Math.min(flux * 6, 2.5);
        const logits = [
          3.8 * (r[0] + r[1]) + 1.1 * normFlux + 0.6 * r[5] - 1.2 * (r[3] / (r[1] + 0.08)),
          2.0 * r[1] + 2.2 * r[4] + 1.8 * r[5] + 0.9 * (1 - Math.abs(centroidKhz - 2.4) / 2.4) + 0.6 * normFlux,
          0.24 * Math.max(0, crestDb - 7) + 1.9 * r[2] + 0.6 * (1 - r[0] * 3) - 1.1 * normFlux,
          2.8 * (r[3] + r[4]) + 1.5 * normFlux + 0.9 * (1 - Math.min(crestDb, 16) / 16) - 0.8 * r[0],
          3.9 * (r[3] + 0.6 * r[4]) - 2.8 * (r[0] + r[5]) - 0.6 * normFlux,
          2.5 * r[0] + 1.8 * r[2] + 0.16 * Math.max(0, crestDb - 8) + 1.2 * r[3],
        ];
        const rawProbs = softmax(logits, 0.85);
        this.smoothedProbs = this.smoothedProbs.map((oldP, i) => 0.62 * oldP + 0.38 * rawProbs[i]);
        // Hysteresis (1.25x) stops AI profile flickering during song breaks / kuthu transitions
        let candDom = 0;
        for (let i = 1; i < this.smoothedProbs.length; i++) {
          if (this.smoothedProbs[i] > this.smoothedProbs[candDom]) candDom = i;
        }
        if (
          candDom !== this.stableDominantIndex &&
          this.smoothedProbs[candDom] > this.smoothedProbs[this.stableDominantIndex] * 1.25
        ) {
          this.stableDominantIndex = candDom;
        }
        this.telemetry.probabilities = [...this.smoothedProbs];
        this.telemetry.dominantIndex = this.currentControls.autoMode
          ? this.stableDominantIndex
          : this.currentControls.manualProfileIndex;
        if (this.currentControls.autoMode) {
          this.applyControls(this.currentControls, false);
        }
      }
      // Dynamic sibilance / hiss detector capped gently (max 2.5 dB) so clarity stays bright to the end
      const prevHiss = this.hissSuppressionDb;
      const sibRatio = (bandEnergy(6000, 18000) + 1e-12) / (mid + lowmid + bass + 1e-12);
      const targetHissCut = rmsDb > -46 && sibRatio > 0.34 ? Math.min(2.5, (sibRatio - 0.34) * 8) : 0;
      this.hissSuppressionDb += 0.25 * (targetHissCut - this.hissSuppressionDb);
      if (!this.currentControls.autoMode && Math.abs(this.hissSuppressionDb - prevHiss) > 0.1) {
        this.applyControls(this.currentControls, false);
      }

      // Gentle auto-scale (floor 0.78): keeps loud Tamil kuthu & rap FULL & CLEAR without canceling Boost!
      const crestAlpha = 1 - Math.exp(-0.5 / 1.8);
      this.crestSmoothDb += crestAlpha * (crestDb - this.crestSmoothDb);
      const crestScale = Math.min(1.0, Math.max(0.78, (this.crestSmoothDb - 0.5) / 7.5));
      const loudTrackScale = Math.min(1.0, Math.max(0.78, (-2.0 - rmsDb) / 10.0));
      const autoScale = Math.min(crestScale, loudTrackScale);
      this.boostAutoScale = autoScale;

      // ITU-R BS.1770 K-weighted perceived loudness sensing (sidechain only)
      let senseDb = rmsDb;
      if (this.scKwAnalyser) {
        this.scKwAnalyser.getFloatTimeDomainData(this.kwBuf);
        let kwSq = 0;
        for (let i = 0; i < this.kwBuf.length; i++) {
          const v = this.kwBuf[i];
          kwSq += v * v;
        }
        const kwMs = kwSq / this.kwBuf.length;
        const kwAlpha = 1 - Math.exp(-0.5 / 0.5);
        this.kwMsI += kwAlpha * (kwMs - this.kwMsI);
        if (this.kwMsI > 1e-9) {
          senseDb = -0.691 + 10 * Math.log10(this.kwMsI);
        }
      }

      // Noise-gated quiet-melody upward AGC (strict -46 dBFS gate so silent parts stay dead quiet!)
      if (this.currentControls.nightMode && rmsDb > -46) {
        const targetAgc = Math.max(0, Math.min(9, -15 - senseDb));
        const coeff = targetAgc > this.agcGainDb ? 0.16 : 0.28;
        this.agcGainDb += coeff * (targetAgc - this.agcGainDb);
      } else {
        this.agcGainDb *= 0.5;
      }

      const isLaptop = this.currentControls.outputProfile === 'laptop';
      const rawBoostDb = Math.max(0, Math.min(18, this.currentControls.loudnessBoostDb));
      const boostRatio = rawBoostDb / 18;
      const safeBoostDb = isLaptop
        ? boostRatio * 9.0 * autoScale
        : boostRatio * 12.0 * autoScale;
      const agcDb = this.currentControls.nightMode
        ? Math.min(isLaptop ? 2.5 : 4.5, this.agcGainDb) * autoScale
        : 0;
      const maxTotalDb = isLaptop ? 10.5 : 14.0;
      const rawDesiredDb = Math.min(maxTotalDb, safeBoostDb + agcDb);
      // Single smooth owner for telemetry envelope — zero sudden drops or jumps
      const boostTau = rawDesiredDb < this.effBoostDb ? 0.38 : 0.32;
      const boostAlpha = 1 - Math.exp(-0.5 / boostTau);
      this.effBoostDb += boostAlpha * (rawDesiredDb - this.effBoostDb);

      if (this.boostGain && this.ctx) {
        this.boostGain.gain.setTargetAtTime(
          Math.pow(10, Math.min(maxTotalDb, this.effBoostDb) / 20),
          this.ctx.currentTime,
          0.12,
        );
      }
      if (this.hissFilter && this.ctx) {
        // Keep hissFilter open & silky (never drops to muffled 11 kHz!)
        const boostNorm = Math.max(0, Math.min(1, this.currentControls.loudnessBoostDb / 18));
        const cutoff = isLaptop
          ? 16000 - boostNorm * 2200 - this.hissSuppressionDb * 160
          : 18500 - boostNorm * 2600 - this.hissSuppressionDb * 160;
        this.hissFilter.frequency.setTargetAtTime(
          Math.max(isLaptop ? 13200 : 15200, Math.min(19000, cutoff)),
          this.ctx.currentTime,
          0.15,
        );
      }
      if (this.deEssFilter && this.ctx && !this.currentControls.fastDeess) {
        const boostNorm = Math.max(0, Math.min(1, this.currentControls.loudnessBoostDb / 18));
        const notchDb = -(boostNorm * 0.6 + this.hissSuppressionDb * 0.45);
        this.deEssFilter.gain.setTargetAtTime(Math.max(-3.0, notchDb), this.ctx.currentTime, 0.08);
      }
      // Fletcher-Munson dynamic equal-loudness contour (capped gently on Laptop to prevent rattle & squeak)
      if (this.currentControls.dynamicLoudness && rmsDb > -44) {
        const norm = Math.max(0, Math.min(1, (-14 - rmsDb) / 26));
        this.fmLowGainDb += 0.3 * (6.0 * norm - this.fmLowGainDb);
        this.fmHighGainDb += 0.3 * (4.0 * norm - this.fmHighGainDb);
      } else {
        this.fmLowGainDb *= 0.65;
        this.fmHighGainDb *= 0.65;
      }
      if (this.fmLowShelf && this.fmHighShelf && this.ctx) {
        const lowTarget = this.currentControls.dynamicLoudness
          ? (isLaptop ? Math.min(2.0, this.fmLowGainDb * 0.35) : this.fmLowGainDb)
          : 0;
        const highTarget = this.currentControls.dynamicLoudness
          ? (isLaptop ? Math.min(1.5, this.fmHighGainDb * 0.38) : this.fmHighGainDb)
          : 0;
        this.fmLowShelf.gain.setTargetAtTime(lowTarget, this.ctx.currentTime, 0.12);
        this.fmHighShelf.gain.setTargetAtTime(highTarget, this.ctx.currentTime, 0.12);
      }
      this.telemetry.limiterGrDb = this.usingTruePeakWorklet
        ? this.workletGrDb
        : this.limiter
          ? this.limiter.reduction
          : 0;
    }

    return this.telemetry;
  }

  public dispose(): void {
    this.stopSource();
    if (this.scTimerId !== null) {
      window.clearInterval(this.scTimerId);
      this.scTimerId = null;
    }
    if (this.truePeakWorklet) {
      this.truePeakWorklet.port.onmessage = null;
      this.truePeakWorklet.disconnect();
      this.truePeakWorklet = null;
      this.usingTruePeakWorklet = false;
    }
    if (this.ctx) {
      this.ctx.close().catch(() => {});
      this.ctx = null;
    }
  }
}
