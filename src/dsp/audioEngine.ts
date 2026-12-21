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
  if (requestPermission && navigator.mediaDevices.getUserMedia) {
    try {
      const tmp = await navigator.mediaDevices.getUserMedia({ audio: true });
      tmp.getTracks().forEach((t) => t.stop());
    } catch {
      // Proceed to enumerate whatever labels the browser already allows
    }
  }
  const all = await navigator.mediaDevices.enumerateDevices();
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
}

function makeAsymmetricBassCurve(drive: number): Float32Array<ArrayBuffer> {
  const n = 1024;
  const buffer = new ArrayBuffer(n * 4);
  const curve = new Float32Array(buffer);
  for (let i = 0; i < n; i++) {
    const x = (i / (n - 1)) * 2 - 1;
    const driven = x * (1.1 + drive * 1.8);
    const odd = Math.tanh(driven);
    const even = (0.14 * (driven * driven)) / (1 + Math.abs(driven));
    curve[i] = Math.max(-1, Math.min(1, odd + even));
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

      outL[i] = dl;
      if (outR) outR[i] = dr;

      wp++;
      if (wp >= len) wp = 0;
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
  private midPresenceFilter: BiquadFilterNode | null = null;
  private midGain: GainNode | null = null;
  private sideGain: GainNode | null = null;
  private atmosWetGain: GainNode | null = null;
  private cfGainLR: GainNode | null = null;
  private cfGainRL: GainNode | null = null;
  private deEssFilter: BiquadFilterNode | null = null;
  private resTamerFilter: BiquadFilterNode | null = null;
  private scFullAnalyser: AnalyserNode | null = null;
  private scDeEssAnalyser: AnalyserNode | null = null;
  private scResAnalyser: AnalyserNode | null = null;
  private scKwAnalyser: AnalyserNode | null = null;
  private scTimerId: number | null = null;
  private scBuf = new Float32Array(256);
  private kwBuf = new Float32Array(1024);
  private kwMsI = 0;
  private fastDeEssDb = 0;
  private fastResDb = 0;
  private compressor: DynamicsCompressorNode | null = null;
  private hissFilter: BiquadFilterNode | null = null;
  private fmLowShelf: BiquadFilterNode | null = null;
  private fmHighShelf: BiquadFilterNode | null = null;
  private boostGain: GainNode | null = null;
  private limiter: DynamicsCompressorNode | null = null;
  private truePeakWorklet: AudioWorkletNode | null = null;
  private usingTruePeakWorklet = false;
  private workletGrDb = 0;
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
  };

  constructor(initialControls: UserControls) {
    this.currentControls = initialControls;
  }

  private ensureContext(): AudioContext {
    if (this.ctx) return this.ctx;
    const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    const ctx = new AudioCtx({ sampleRate: SAMPLE_RATE, latencyHint: 'interactive' });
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

    // 2. 10-band DF2T parametric peaking EQ
    let prev: AudioNode = hpf;
    this.eqFilters = EQ_BANDS_HZ.map((fc) => {
      const f = ctx.createBiquadFilter();
      f.type = 'peaking';
      f.frequency.value = fc;
      f.Q.value = EQ_DEFAULT_Q;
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
    bpHp.frequency.value = 95;
    bpHp.Q.value = 0.7071;
    const bpLp = ctx.createBiquadFilter();
    bpLp.type = 'lowpass';
    bpLp.frequency.value = 210;
    bpLp.Q.value = 0.7071;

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

    // ZERO-DELAY-MISMATCH Mid path (removed 6ms DynamicsCompressorNode that caused metallic comb-filtering!)
    const midPresenceFilter = ctx.createBiquadFilter();
    midPresenceFilter.type = 'peaking';
    midPresenceFilter.frequency.value = 1800;
    midPresenceFilter.Q.value = 0.7;
    midPresenceFilter.gain.value = 0;
    this.midPresenceFilter = midPresenceFilter;

    const midGain = ctx.createGain();
    midGain.gain.value = 1.0;
    this.midGain = midGain;

    midSum.connect(midPresenceFilter);
    midPresenceFilter.connect(midGain);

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

    // 5. Fast Dynamic De-Esser (6.8 kHz) + Resonance Tamer (3.4 kHz) + Airy Anti-Hiss LP + Compressor
    const deEssFilter = ctx.createBiquadFilter();
    deEssFilter.type = 'peaking';
    deEssFilter.frequency.value = 6800;
    deEssFilter.Q.value = 3.0;
    deEssFilter.gain.value = 0;
    this.deEssFilter = deEssFilter;
    merger.connect(deEssFilter);

    const resTamerFilter = ctx.createBiquadFilter();
    resTamerFilter.type = 'peaking';
    resTamerFilter.frequency.value = 3400;
    resTamerFilter.Q.value = 2.8;
    resTamerFilter.gain.value = 0;
    this.resTamerFilter = resTamerFilter;
    deEssFilter.connect(resTamerFilter);

    // Lightweight parallel sidechain taps (256-sample = 5.3 ms window, zero impact on audio path!)
    const scFullAnalyser = ctx.createAnalyser();
    scFullAnalyser.fftSize = 256;
    scFullAnalyser.smoothingTimeConstant = 0;
    this.scFullAnalyser = scFullAnalyser;
    merger.connect(scFullAnalyser);

    const scDeEssBp = ctx.createBiquadFilter();
    scDeEssBp.type = 'bandpass';
    scDeEssBp.frequency.value = 6800;
    scDeEssBp.Q.value = 1.4;
    const scDeEssAnalyser = ctx.createAnalyser();
    scDeEssAnalyser.fftSize = 256;
    scDeEssAnalyser.smoothingTimeConstant = 0;
    this.scDeEssAnalyser = scDeEssAnalyser;
    merger.connect(scDeEssBp);
    scDeEssBp.connect(scDeEssAnalyser);

    const scResBp = ctx.createBiquadFilter();
    scResBp.type = 'bandpass';
    scResBp.frequency.value = 3400;
    scResBp.Q.value = 1.4;
    const scResAnalyser = ctx.createAnalyser();
    scResAnalyser.fftSize = 256;
    scResAnalyser.smoothingTimeConstant = 0;
    this.scResAnalyser = scResAnalyser;
    merger.connect(scResBp);
    scResBp.connect(scResAnalyser);

    const hissFilter = ctx.createBiquadFilter();
    hissFilter.type = 'lowpass';
    hissFilter.frequency.value = 17500;
    hissFilter.Q.value = 0.55;
    this.hissFilter = hissFilter;
    resTamerFilter.connect(hissFilter);

    // Fletcher-Munson ISO 226-inspired dynamic equal-loudness contour shelves (stereo series)
    const fmLowShelf = ctx.createBiquadFilter();
    fmLowShelf.type = 'lowshelf';
    fmLowShelf.frequency.value = 85;
    fmLowShelf.gain.value = 0;
    this.fmLowShelf = fmLowShelf;
    hissFilter.connect(fmLowShelf);

    const fmHighShelf = ctx.createBiquadFilter();
    fmHighShelf.type = 'highshelf';
    fmHighShelf.frequency.value = 9000;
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

    // Fallback soft limiter runs immediately until the 4x True-Peak AudioWorklet swaps in seamlessly
    const limiter = ctx.createDynamicsCompressor();
    limiter.threshold.value = -1.0;
    limiter.knee.value = 6;
    limiter.ratio.value = 12;
    limiter.attack.value = 0.003;
    limiter.release.value = 0.12;
    this.limiter = limiter;
    boostGain.connect(limiter);

    const bypassWet = ctx.createGain();
    bypassWet.gain.value = this.currentControls.bypass ? 0 : 1;
    this.bypassWet = bypassWet;
    limiter.connect(bypassWet);

    // Upgrade limiter path asynchronously to 4x Catmull-Rom True-Peak Lookahead AudioWorklet (3 ms)
    void this.installTruePeakWorklet(ctx, boostGain, limiter, bypassWet);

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
    this.scTimerId = window.setInterval(() => {
      if (!this.isRunning || !this.ctx || !this.scFullAnalyser || !this.scDeEssAnalyser || !this.scResAnalyser) {
        return;
      }
      if (!this.currentControls.fastDeess) {
        if (this.fastDeEssDb > 0.01 || this.fastResDb > 0.01) {
          this.fastDeEssDb = 0;
          this.fastResDb = 0;
          this.telemetry.deEssGrDb = 0;
          this.telemetry.resTamerGrDb = 0;
          if (this.resTamerFilter) this.resTamerFilter.gain.setTargetAtTime(0, this.ctx.currentTime, 0.03);
        }
        return;
      }

      const fullRms = this.computeBufRms(this.scFullAnalyser);
      const fullDb = 20 * Math.log10(Math.max(fullRms, 1e-6));
      let targetDeEss = 0;
      let targetRes = 0;

      if (fullDb > -46) {
        const deRms = this.computeBufRms(this.scDeEssAnalyser);
        const resRms = this.computeBufRms(this.scResAnalyser);
        const sibRatio = deRms / (fullRms + 1e-6);
        const resRatio = resRms / (fullRms + 1e-6);
        if (sibRatio > 0.30) {
          targetDeEss = Math.min(7.5, (sibRatio - 0.30) * 18.0);
        }
        if (fullDb > -44 && resRatio > 0.42) {
          targetRes = Math.min(5.0, (resRatio - 0.42) * 14.0);
        }
      }

      // Fast attack / smooth release (~18 ms polling cadence -> crisp transient tracking)
      const deCoeff = targetDeEss > this.fastDeEssDb ? 0.65 : 0.22;
      const resCoeff = targetRes > this.fastResDb ? 0.50 : 0.16;
      this.fastDeEssDb += deCoeff * (targetDeEss - this.fastDeEssDb);
      this.fastResDb += resCoeff * (targetRes - this.fastResDb);

      const now = this.ctx.currentTime;
      const boostNorm = Math.max(0, Math.min(1, this.currentControls.loudnessBoostDb / 18));
      if (this.deEssFilter) {
        const notchDb = -(boostNorm * 1.4 + this.fastDeEssDb);
        this.deEssFilter.gain.setTargetAtTime(Math.max(-8.5, notchDb), now, 0.008);
      }
      if (this.resTamerFilter) {
        this.resTamerFilter.gain.setTargetAtTime(Math.max(-5.5, -this.fastResDb), now, 0.012);
      }
      this.telemetry.deEssGrDb = -this.fastDeEssDb;
      this.telemetry.resTamerGrDb = -this.fastResDb;
    }, 18);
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
      worklet.port.onmessage = (ev: MessageEvent<{ grDb?: number }>) => {
        if (typeof ev.data?.grDb === 'number') {
          this.workletGrDb = ev.data.grDb;
        }
      };
      boostGain.connect(worklet);
      worklet.connect(bypassWet);
      try {
        fallbackLimiter.disconnect(bypassWet);
      } catch {
        // noop
      }
      this.truePeakWorklet = worklet;
      this.usingTruePeakWorklet = true;
    } catch {
      // Seamlessly stay on the DynamicsCompressorNode fallback limiter
      this.usingTruePeakWorklet = false;
    } finally {
      if (blobUrl) URL.revokeObjectURL(blobUrl);
    }
  }

  public applyControls(controls: UserControls): void {
    this.currentControls = controls;
    if (!this.ctx) return;

    const now = this.ctx.currentTime;
    const blended = controls.autoMode
      ? blendProfileParams(this.smoothedProbs, controls.eqUserOffsetDb)
      : blendProfileParams(
          PROFILES.map((_, i) => (i === controls.manualProfileIndex ? 1 : 0)),
          controls.eqUserOffsetDb,
        );

    // Natural mastering-grade EQ curve (warm chest, broad vocal clarity, zero megaphone honk)
    const clarity = Math.max(0, Math.min(1, controls.vocalClarity));
    const dolbyBoost = controls.dolbyDialogue ? 1.0 : 0.0;
    const boostNorm = Math.max(0, Math.min(1, controls.loudnessBoostDb / 18));
    const deEss = this.hissSuppressionDb;
    this.eqFilters.forEach((f, idx) => {
      let g = blended.eqGainsDb[idx];
      if (idx === 3) g -= 1.2 * clarity;                           // 250 Hz light mud trim (keep chest warmth!)
      else if (idx === 4) g -= 0.6 * clarity;                      // 500 Hz gentle boxiness cleanup
      else if (idx === 5) g += 1.0 * clarity;                      // 1 kHz natural vocal body
      else if (idx === 6) g += 1.6 * clarity;                      // 2 kHz smooth articulation
      else if (idx === 7) g += 0.8 * clarity - 1.2 * boostNorm;    // 4 kHz open presence
      else if (idx === 8) g -= 1.4 * boostNorm + 0.55 * deEss;     // 8 kHz gentle sibilance polish
      else if (idx === 9) g -= 1.6 * boostNorm + 0.45 * deEss;     // 16 kHz preserve natural air!
      f.gain.setTargetAtTime(Math.max(-15, Math.min(15, g)), now, 0.045);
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

    if (this.deEssFilter) {
      // Base boost trim; fast 18 ms sidechain handles live "sss" spikes dynamically
      const notchDb = -(boostNorm * 1.4 + (controls.fastDeess ? this.fastDeEssDb : deEss * 0.9));
      this.deEssFilter.gain.setTargetAtTime(Math.max(-8.0, notchDb), now, 0.015);
    }
    if (this.resTamerFilter) {
      const resDb = controls.fastDeess ? -this.fastResDb : 0;
      this.resTamerFilter.gain.setTargetAtTime(Math.max(-5.5, resDb), now, 0.02);
    }

    if (this.hissFilter) {
      // Stay airy & realistic (17.5 kHz down to 12.5 kHz max, never underwater 8.5 kHz!)
      const cutoff = 17500 - boostNorm * 3200 - deEss * 220;
      this.hissFilter.frequency.setTargetAtTime(Math.max(12500, Math.min(18500, cutoff)), now, 0.06);
    }

    const bassAmt = Math.min(1, blended.bassDrive * (0.4 + 1.2 * controls.bassPunch));
    const widthAmt = Math.min(1, blended.spatialWidth * (0.4 + 1.2 * controls.spatialWidth));
    const clarityAmt = Math.min(1, blended.vocalClarity * (0.4 + 1.2 * clarity));

    if (this.bassBlendGain) {
      this.bassBlendGain.gain.setTargetAtTime(bassAmt * 0.22, now, 0.04);
    }
    if (this.bassDriveGain) {
      // Smooth gain scaling into fixed WaveShaper curve -> ZERO zipper clicks!
      this.bassDriveGain.gain.setTargetAtTime(0.65 + bassAmt * 0.85, now, 0.04);
    }
    if (this.sideGain) {
      // Clean stereo width in Music Mode; spacious wraparound in Movie Atmos-Style mode
      const isMovie = controls.listeningMode === 'movie_atmos';
      const sideDuck = controls.dolbyDialogue ? 1.0 - 0.08 * clarity : 1.0;
      const baseWidth = isMovie ? 0.96 + 0.42 * widthAmt : 0.88 + 0.36 * widthAmt;
      this.sideGain.gain.setTargetAtTime(baseWidth * sideDuck, now, 0.04);
    }
    if (this.atmosWetGain) {
      // Subtle ambient sheen strictly in Movie Atmos-Style mode (zero slap echo!)
      const isMovie = controls.listeningMode === 'movie_atmos';
      this.atmosWetGain.gain.setTargetAtTime(isMovie ? 0.06 + 0.06 * widthAmt : 0, now, 0.06);
    }
    if (this.midPresenceFilter) {
      // Single musical wide-Q presence bell @ 1.8 kHz (+0 to +2.8 dB)
      const bellDb = Math.min(2.8, 1.8 * clarity + 1.0 * dolbyBoost);
      this.midPresenceFilter.gain.setTargetAtTime(bellDb, now, 0.05);
    }
    if (this.midGain) {
      // Gentle, natural center focus (+0 to +2.2 dB) — zero hollowness!
      const midTarget = 1.0 + 0.14 * clarityAmt + dolbyBoost * 0.14;
      this.midGain.gain.setTargetAtTime(midTarget, now, 0.04);
    }
    if (this.cfGainLR && this.cfGainRL) {
      const allowCf = controls.outputProfile !== 'laptop';
      const cfLevel = allowCf && controls.headphoneCrossfeed ? 0.14 : 0;
      this.cfGainLR.gain.setTargetAtTime(cfLevel, now, 0.04);
      this.cfGainRL.gain.setTargetAtTime(cfLevel, now, 0.04);
    }
    if (this.fmLowShelf && this.fmHighShelf) {
      if (!controls.dynamicLoudness) {
        this.fmLowShelf.gain.setTargetAtTime(0, now, 0.06);
        this.fmHighShelf.gain.setTargetAtTime(0, now, 0.06);
      } else {
        this.fmLowShelf.gain.setTargetAtTime(this.fmLowGainDb, now, 0.08);
        this.fmHighShelf.gain.setTargetAtTime(this.fmHighGainDb, now, 0.08);
      }
    }
    if (this.compressor) {
      // Single stereo phase-locked compressor handles all dynamic leveling cleanly!
      if (controls.nightMode || controls.dolbyDialogue) {
        this.compressor.threshold.setTargetAtTime(-20, now, 0.06);
        this.compressor.ratio.setTargetAtTime(controls.nightMode ? 2.5 : 2.0, now, 0.06);
      } else {
        this.compressor.threshold.setTargetAtTime(-16 + (1 - blended.compressionAmount) * 6, now, 0.06);
        this.compressor.ratio.setTargetAtTime(1.3 + blended.compressionAmount * 1.6, now, 0.06);
      }
    }
    if (this.boostGain) {
      const scaledTargetDb =
        Math.max(0, Math.min(18, controls.loudnessBoostDb)) * this.boostAutoScale +
        (controls.nightMode ? this.agcGainDb * this.boostAutoScale : 0);
      const clampedTargetDb = Math.min(18, scaledTargetDb);
      const isDucking = clampedTargetDb < this.effBoostDb;
      this.effBoostDb = isDucking
        ? this.effBoostDb * 0.55 + clampedTargetDb * 0.45
        : this.effBoostDb * 0.78 + clampedTargetDb * 0.22;
      const linearBoost = Math.pow(10, Math.min(18, this.effBoostDb) / 20);
      this.boostGain.gain.setTargetAtTime(linearBoost, now, isDucking ? 0.045 : 0.09);
    }
    if (this.bypassWet && this.bypassDry) {
      this.bypassWet.gain.setTargetAtTime(controls.bypass ? 0 : 1, now, 0.02);
      this.bypassDry.gain.setTargetAtTime(controls.bypass ? this.dryMatchGain : 0, now, 0.02);
    }

    this.telemetry.blendedEqDb = blended.eqGainsDb;
    this.telemetry.effectiveBass = bassAmt;
    this.telemetry.effectiveWidth = widthAmt;
    this.telemetry.effectiveClarity = clarityAmt;
    this.telemetry.dominantIndex = controls.autoMode
      ? blended.dominantIndex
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

  public async startSynth(kind: Exclude<AudioSourceKind, 'file' | 'mic'>): Promise<void> {
    this.stopSource();
    const ctx = this.ensureContext();
    if (ctx.state === 'suspended') {
      await ctx.resume();
    }
    const dest = this.inputBus!;
    this.isRunning = true;

    const timers: number[] = [];
    const nodes: AudioNode[] = [];

    const makeStereoPanner = (pan: number) => {
      const p = ctx.createStereoPanner();
      p.pan.value = pan;
      p.connect(dest);
      nodes.push(p);
      return p;
    };

    if (kind === 'synth_edm') {
      let step = 0;
      const playBeat = () => {
        const now = ctx.currentTime;
        // Punchy sub kick
        const osc = ctx.createOscillator();
        const g = ctx.createGain();
        osc.type = 'sine';
        osc.frequency.setValueAtTime(step % 4 === 0 ? 118 : 96, now);
        osc.frequency.exponentialRampToValueAtTime(38, now + 0.14);
        g.gain.setValueAtTime(0.62, now);
        g.gain.exponentialRampToValueAtTime(0.001, now + 0.28);
        osc.connect(g).connect(dest);
        osc.start(now);
        osc.stop(now + 0.3);

        // Off-beat sub bass note
        const bass = ctx.createOscillator();
        const bg = ctx.createGain();
        const bFreqs = [41.2, 41.2, 49.0, 55.0];
        bass.type = 'sawtooth';
        bass.frequency.value = bFreqs[Math.floor(step / 2) % bFreqs.length];
        const lpf = ctx.createBiquadFilter();
        lpf.type = 'lowpass';
        lpf.frequency.value = 180;
        bg.gain.setValueAtTime(0.24, now + 0.12);
        bg.gain.exponentialRampToValueAtTime(0.001, now + 0.34);
        bass.connect(lpf).connect(bg).connect(dest);
        bass.start(now + 0.12);
        bass.stop(now + 0.36);

        // Crisp hi-hat tick
        const bufSize = Math.floor(ctx.sampleRate * 0.045);
        const nb = ctx.createBuffer(1, bufSize, ctx.sampleRate);
        const d = nb.getChannelData(0);
        for (let i = 0; i < bufSize; i++) d[i] = (Math.random() * 2 - 1) * Math.exp(-i / (bufSize * 0.2));
        const noise = ctx.createBufferSource();
        noise.buffer = nb;
        const hp = ctx.createBiquadFilter();
        hp.type = 'highpass';
        hp.frequency.value = 7200;
        const hg = ctx.createGain();
        hg.gain.value = 0.22;
        noise.connect(hp).connect(hg).connect(makeStereoPanner(step % 2 === 0 ? -0.35 : 0.35));
        noise.start(now + 0.22);

        step++;
      };
      playBeat();
      timers.push(window.setInterval(playBeat, 460));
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
          g.gain.setValueAtTime(0.001, now);
          g.gain.linearRampToValueAtTime(0.11, now + 0.08);
          g.gain.exponentialRampToValueAtTime(0.002, now + 1.5);
          osc.connect(g).connect(makeStereoPanner(-0.5 + i * 0.33));
          osc.start(now);
          osc.stop(now + 1.55);
        });
        idx++;
      };
      playChord();
      timers.push(window.setInterval(playChord, 1650));
    } else if (kind === 'synth_speech') {
      let step = 0;
      const playSyllable = () => {
        const now = ctx.currentTime;
        const osc = ctx.createOscillator();
        osc.type = 'sawtooth';
        const f0 = 132 + Math.sin(step * 0.9) * 24;
        osc.frequency.setValueAtTime(f0, now);
        osc.frequency.linearRampToValueAtTime(f0 * 1.06, now + 0.12);

        const f1 = ctx.createBiquadFilter();
        f1.type = 'bandpass';
        f1.frequency.value = 650 + (step % 3) * 180;
        f1.Q.value = 3.2;

        const f2 = ctx.createBiquadFilter();
        f2.type = 'bandpass';
        f2.frequency.value = 1850 + (step % 4) * 240;
        f2.Q.value = 4.0;

        const g = ctx.createGain();
        g.gain.setValueAtTime(0.001, now);
        g.gain.linearRampToValueAtTime(0.28, now + 0.03);
        g.gain.exponentialRampToValueAtTime(0.002, now + 0.21);

        osc.connect(f1).connect(g);
        osc.connect(f2).connect(g);
        g.connect(dest);
        osc.start(now);
        osc.stop(now + 0.23);
        step++;
      };
      playSyllable();
      timers.push(window.setInterval(playSyllable, 280));
    } else if (kind === 'synth_rock') {
      const notes = [82.41, 82.41, 98.0, 110.0, 82.41, 123.47, 110.0, 98.0];
      let step = 0;
      const playRiff = () => {
        const now = ctx.currentTime;
        const root = notes[step % notes.length];
        [root, root * 1.498, root * 2].forEach((f, i) => {
          const osc = ctx.createOscillator();
          osc.type = 'sawtooth';
          osc.frequency.value = f;
          const ws = ctx.createWaveShaper();
          ws.curve = makeAsymmetricBassCurve(0.8);
          const bp = ctx.createBiquadFilter();
          bp.type = 'bandpass';
          bp.frequency.value = 1400;
          bp.Q.value = 0.85;
          const g = ctx.createGain();
          g.gain.setValueAtTime(0.11, now);
          g.gain.exponentialRampToValueAtTime(0.001, now + 0.26);
          osc.connect(ws).connect(bp).connect(g).connect(makeStereoPanner(i === 1 ? 0.5 : -0.5));
          osc.start(now);
          osc.stop(now + 0.28);
        });
        step++;
      };
      playRiff();
      timers.push(window.setInterval(playRiff, 310));
    } else {
      // Movie / Cinematic wide drone + sub pulse
      const droneL = ctx.createOscillator();
      const droneR = ctx.createOscillator();
      droneL.type = 'sawtooth';
      droneR.type = 'sawtooth';
      droneL.frequency.value = 55.0;
      droneR.frequency.value = 55.35;
      const lp = ctx.createBiquadFilter();
      lp.type = 'lowpass';
      lp.frequency.value = 320;
      const gl = ctx.createGain();
      const gr = ctx.createGain();
      gl.gain.value = 0.16;
      gr.gain.value = 0.16;
      droneL.connect(lp).connect(gl).connect(makeStereoPanner(-0.85));
      droneR.connect(lp).connect(gr).connect(makeStereoPanner(0.85));
      droneL.start();
      droneR.start();

      const playImpact = () => {
        const now = ctx.currentTime;
        const sub = ctx.createOscillator();
        sub.type = 'sine';
        sub.frequency.setValueAtTime(92, now);
        sub.frequency.exponentialRampToValueAtTime(34, now + 0.8);
        const sg = ctx.createGain();
        sg.gain.setValueAtTime(0.45, now);
        sg.gain.exponentialRampToValueAtTime(0.001, now + 1.1);
        sub.connect(sg).connect(dest);
        sub.start(now);
        sub.stop(now + 1.15);
      };
      playImpact();
      timers.push(window.setInterval(playImpact, 2200));

      this.activeSourceCleanup = () => {
        timers.forEach((id) => window.clearInterval(id));
        try { droneL.stop(); droneR.stop(); } catch { /* noop */ }
        nodes.forEach((n) => n.disconnect());
      };
      return;
    }

    this.activeSourceCleanup = () => {
      timers.forEach((id) => window.clearInterval(id));
      nodes.forEach((n) => n.disconnect());
    };
  }

  public async startFile(file: File): Promise<void> {
    this.stopSource();
    const ctx = this.ensureContext();
    if (ctx.state === 'suspended') {
      await ctx.resume();
    }
    const url = URL.createObjectURL(file);
    if (!this.fileEl) {
      this.fileEl = new Audio();
      this.fileEl.crossOrigin = 'anonymous';
      this.fileEl.loop = true;
      this.fileNode = ctx.createMediaElementSource(this.fileEl);
      this.fileNode.connect(this.inputBus!);
    }
    this.fileEl.src = url;
    await this.fileEl.play();
    this.isRunning = true;
    this.activeSourceCleanup = () => {
      if (this.fileEl) this.fileEl.pause();
      URL.revokeObjectURL(url);
    };
  }

  public async startMic(): Promise<void> {
    this.stopSource();
    const ctx = this.ensureContext();
    if (ctx.state === 'suspended') {
      await ctx.resume();
    }
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    this.micStream = stream;
    this.micNode = ctx.createMediaStreamSource(stream);
    this.micNode.connect(this.inputBus!);
    this.isRunning = true;
  }

  public async setOutputDevice(outputDeviceId: string): Promise<boolean> {
    const ctx = this.ensureContext() as AudioContext & { setSinkId?: (id: string) => Promise<void> };
    if (typeof ctx.setSinkId !== 'function') return false;
    try {
      await ctx.setSinkId(outputDeviceId || '');
      return true;
    } catch {
      return false;
    }
  }

  public async startDeviceInput(inputDeviceId?: string, outputDeviceId?: string): Promise<void> {
    this.stopSource();
    const ctx = this.ensureContext();
    if (ctx.state === 'suspended') {
      await ctx.resume();
    }
    if (outputDeviceId !== undefined) {
      await this.setOutputDevice(outputDeviceId);
    }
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
    const nyquist = SAMPLE_RATE * 0.5;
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
    this.telemetry.rmsDb = rmsDb;
    this.telemetry.crestDb = crestDb;
    this.telemetry.compressorGrDb = this.compressor ? this.compressor.reduction : 0;
    this.telemetry.limiterGrDb = this.usingTruePeakWorklet
      ? this.workletGrDb
      : this.limiter
        ? this.limiter.reduction
        : 0;

    // Loudness-match dry bypass path to enhanced output RMS for honest A/B testing
    if (!this.currentControls.bypass && rms > 1e-4) {
      this.postAnalyser.getFloatTimeDomainData(this.postTimeBuf);
      let postSq = 0;
      for (let i = 0; i < this.postTimeBuf.length; i++) postSq += this.postTimeBuf[i] * this.postTimeBuf[i];
      const postRms = Math.sqrt(postSq / this.postTimeBuf.length + 1e-12);
      const ratio = Math.min(3.0, Math.max(0.3, postRms / rms));
      this.dryMatchGain = this.dryMatchGain * 0.92 + 0.08 * ratio;
    } else if (this.currentControls.bypass && this.bypassDry && this.ctx) {
      this.bypassDry.gain.setTargetAtTime(this.dryMatchGain, this.ctx.currentTime, 0.04);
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
        this.telemetry.probabilities = [...this.smoothedProbs];
        if (this.currentControls.autoMode) {
          this.applyControls(this.currentControls);
        }
      }
      // Dynamic sibilance / hiss detector (6-18 kHz vs mid voice energy)
      const prevHiss = this.hissSuppressionDb;
      const sibRatio = (bandEnergy(6000, 18000) + 1e-12) / (mid + lowmid + bass + 1e-12);
      const targetHissCut = sibRatio > 0.28 ? Math.min(5.5, (sibRatio - 0.28) * 14) : 0;
      this.hissSuppressionDb += 0.35 * (targetHissCut - this.hissSuppressionDb);
      if (!this.currentControls.autoMode && Math.abs(this.hissSuppressionDb - prevHiss) > 0.05) {
        this.applyControls(this.currentControls);
      }

      // Slow 2-second crest-factor auto-scale: protects already-loud ("kuthu"/EDM) tracks
      // from slamming into limiter buzz while still giving quiet movies full clean lift!
      const crestAlpha = 1 - Math.exp(-0.5 / 2.0);
      this.crestSmoothDb += crestAlpha * (crestDb - this.crestSmoothDb);
      const autoScale = Math.min(1.0, Math.max(0.4, (this.crestSmoothDb - 1.0) / 8.0));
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
        const kwAlpha = 1 - Math.exp(-0.5 / 0.4);
        this.kwMsI += kwAlpha * (kwMs - this.kwMsI);
        if (this.kwMsI > 1e-9) {
          senseDb = -0.691 + 10 * Math.log10(this.kwMsI);
        }
      }

      // Noise-gated quiet-audio upward AGC (gate at -42 dBFS so hiss/room noise is NEVER boosted!)
      if (this.currentControls.nightMode && rmsDb > -42) {
        const targetAgc = Math.max(0, Math.min(9, -15 - senseDb));
        const coeff = targetAgc > this.agcGainDb ? 0.18 : 0.45;
        this.agcGainDb += coeff * (targetAgc - this.agcGainDb);
      } else {
        // Smoothly pull AGC down to 0 during silence/hiss gaps
        this.agcGainDb *= 0.45;
      }

      const rawDesiredDb =
        Math.max(0, Math.min(18, this.currentControls.loudnessBoostDb)) * autoScale +
        (this.currentControls.nightMode ? this.agcGainDb * autoScale : 0);
      // Asymmetric boost smoothing: fast ducking (~100 ms) when loud hits, gentle lift (~300 ms)
      const boostTau = rawDesiredDb < this.effBoostDb ? 0.1 : 0.3;
      const boostAlpha = 1 - Math.exp(-0.5 / boostTau);
      this.effBoostDb += boostAlpha * (Math.min(18, rawDesiredDb) - this.effBoostDb);

      if (this.boostGain && this.ctx) {
        this.boostGain.gain.setTargetAtTime(
          Math.pow(10, Math.min(18, this.effBoostDb) / 20),
          this.ctx.currentTime,
          rawDesiredDb < this.effBoostDb ? 0.045 : 0.09,
        );
      }
      if (this.hissFilter && this.ctx) {
        const boostNorm = Math.max(0, Math.min(1, this.currentControls.loudnessBoostDb / 18));
        const cutoff = 17500 - boostNorm * 3200 - this.hissSuppressionDb * 220;
        this.hissFilter.frequency.setTargetAtTime(Math.max(12500, Math.min(18500, cutoff)), this.ctx.currentTime, 0.06);
      }
      if (this.deEssFilter && this.ctx && !this.currentControls.fastDeess) {
        const boostNorm = Math.max(0, Math.min(1, this.currentControls.loudnessBoostDb / 18));
        const notchDb = -(boostNorm * 1.4 + this.hissSuppressionDb * 0.9);
        this.deEssFilter.gain.setTargetAtTime(Math.max(-6.5, notchDb), this.ctx.currentTime, 0.035);
      }
      // Fletcher-Munson dynamic equal-loudness contour (noise-gated @ -44 dBFS)
      if (this.currentControls.dynamicLoudness && rmsDb > -44) {
        const norm = Math.max(0, Math.min(1, (-14 - rmsDb) / 26));
        this.fmLowGainDb += 0.25 * (4.2 * norm - this.fmLowGainDb);
        this.fmHighGainDb += 0.25 * (2.2 * norm - this.fmHighGainDb);
      } else {
        this.fmLowGainDb *= 0.65;
        this.fmHighGainDb *= 0.65;
      }
      if (this.fmLowShelf && this.fmHighShelf && this.ctx) {
        const lowTarget = this.currentControls.dynamicLoudness ? this.fmLowGainDb : 0;
        const highTarget = this.currentControls.dynamicLoudness ? this.fmHighGainDb : 0;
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
