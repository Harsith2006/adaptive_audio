import {
  BASS_LPF_HZ,
  EQ_BANDS_HZ,
  EQ_DEFAULT_Q,
  HPF_CUTOFF_HZ,
  HPF_Q,
  PROFILES,
  SAMPLE_RATE,
  SPATIAL_MONO_HZ,
  UserControls,
  blendProfileParams,
} from './profiles';

export type AudioSourceKind = 'synth_edm' | 'synth_speech' | 'synth_jazz' | 'synth_cinema' | 'synth_rock' | 'file' | 'mic';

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
  blockLatencyMs: number;
}

function makeAsymmetricBassCurve(drive: number): Float32Array<ArrayBuffer> {
  const n = 1024;
  const buffer = new ArrayBuffer(n * 4);
  const curve = new Float32Array(buffer);
  for (let i = 0; i < n; i++) {
    const x = (i / (n - 1)) * 2 - 1;
    const driven = x * (1.6 + drive * 3.4);
    const odd = Math.tanh(driven);
    const even = (0.22 * (driven * driven)) / (1 + Math.abs(driven));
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

export class WebAudioDspEngine {
  private ctx: AudioContext | null = null;
  private inputBus: GainNode | null = null;
  private preAnalyser: AnalyserNode | null = null;
  private postAnalyser: AnalyserNode | null = null;
  private hpf: BiquadFilterNode | null = null;
  private eqFilters: BiquadFilterNode[] = [];
  private bassDriveNode: WaveShaperNode | null = null;
  private bassBlendGain: GainNode | null = null;
  private midGain: GainNode | null = null;
  private voxComp: DynamicsCompressorNode | null = null;
  private voxGain: GainNode | null = null;
  private sideGain: GainNode | null = null;
  private cfGainLR: GainNode | null = null;
  private cfGainRL: GainNode | null = null;
  private compressor: DynamicsCompressorNode | null = null;
  private hissFilter: BiquadFilterNode | null = null;
  private boostGain: GainNode | null = null;
  private limiter: DynamicsCompressorNode | null = null;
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
  private smoothedProbs = [0.16, 0.24, 0.16, 0.14, 0.14, 0.16];
  private agcGainDb = 0;
  private hissSuppressionDb = 0;
  private lastInferTime = 0;

  private preFreqBuf = new Float32Array(1024);
  private postFreqBuf = new Float32Array(1024);
  private timeBuf = new Float32Array(2048);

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

    // Input bus & Pre-DSP analyser
    const inputBus = ctx.createGain();
    inputBus.gain.value = 1.0;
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

    // 3. Psychoacoustic Harmonic Bass Synthesizer (MaxxBass-style)
    const bassBranchSum = ctx.createGain();
    prev.connect(bassBranchSum);

    const lr1 = ctx.createBiquadFilter();
    lr1.type = 'lowpass';
    lr1.frequency.value = BASS_LPF_HZ;
    lr1.Q.value = 0.7071;
    const lr2 = ctx.createBiquadFilter();
    lr2.type = 'lowpass';
    lr2.frequency.value = BASS_LPF_HZ;
    lr2.Q.value = 0.7071;

    const shaper = ctx.createWaveShaper();
    shaper.curve = makeAsymmetricBassCurve(0.5);
    shaper.oversample = '2x';
    this.bassDriveNode = shaper;

    const bpHp = ctx.createBiquadFilter();
    bpHp.type = 'highpass';
    bpHp.frequency.value = 100;
    bpHp.Q.value = 0.7071;
    const bpLp = ctx.createBiquadFilter();
    bpLp.type = 'lowpass';
    bpLp.frequency.value = 220;
    bpLp.Q.value = 0.7071;

    const bassBlend = ctx.createGain();
    bassBlend.gain.value = 0.25;
    this.bassBlendGain = bassBlend;

    prev.connect(lr1);
    lr1.connect(lr2);
    lr2.connect(shaper);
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

    const midGain = ctx.createGain();
    midGain.gain.value = 1.15;
    this.midGain = midGain;
    midSum.connect(midGain);

    // Dolby-style Center-Channel Dialogue Extractor & Fast Vocal Leveler (280 Hz – 3.8 kHz)
    // Physically excludes sub-bass rumble (<280 Hz) AND "sss"/hiss (>3.8 kHz)!
    const voxHp = ctx.createBiquadFilter();
    voxHp.type = 'highpass';
    voxHp.frequency.value = 280;
    voxHp.Q.value = 0.7071;
    const voxLp = ctx.createBiquadFilter();
    voxLp.type = 'lowpass';
    voxLp.frequency.value = 3800;
    voxLp.Q.value = 0.7071;

    const voxComp = ctx.createDynamicsCompressor();
    voxComp.threshold.value = -24;
    voxComp.knee.value = 12;
    voxComp.ratio.value = 3.6;
    voxComp.attack.value = 0.004;
    voxComp.release.value = 0.11;
    this.voxComp = voxComp;

    const voxGain = ctx.createGain();
    voxGain.gain.value = 0.9;
    this.voxGain = voxGain;

    midSum.connect(voxHp);
    voxHp.connect(voxLp);
    voxLp.connect(voxComp);
    voxComp.connect(voxGain);

    const sideGain = ctx.createGain();
    sideGain.gain.value = 1.1;
    this.sideGain = sideGain;
    sideHighHp.connect(sideGain);

    const sideNeg = ctx.createGain();
    sideNeg.gain.value = -1;
    sideGain.connect(sideNeg);

    const decodeScaleL = ctx.createGain();
    decodeScaleL.gain.value = 0.7071;
    const decodeScaleR = ctx.createGain();
    decodeScaleR.gain.value = 0.7071;
    midGain.connect(decodeScaleL);
    voxGain.connect(decodeScaleL);
    sideGain.connect(decodeScaleL);
    midGain.connect(decodeScaleR);
    voxGain.connect(decodeScaleR);
    sideNeg.connect(decodeScaleR);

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

    // 5. Anti-Hiss Low-Pass + Crest-aware Compressor + Boost + Clean Brickwall Limiter
    //    (Replaces static WaveShaper tanh clipping so boosted music has zero fizz/hiss distortion)
    const hissFilter = ctx.createBiquadFilter();
    hissFilter.type = 'lowpass';
    hissFilter.frequency.value = 16500;
    hissFilter.Q.value = 0.6;
    this.hissFilter = hissFilter;
    merger.connect(hissFilter);

    const compressor = ctx.createDynamicsCompressor();
    compressor.threshold.value = -16;
    compressor.knee.value = 14;
    compressor.ratio.value = 2.6;
    compressor.attack.value = 0.008;
    compressor.release.value = 0.16;
    this.compressor = compressor;
    hissFilter.connect(compressor);

    const boostGain = ctx.createGain();
    boostGain.gain.value = 1.0;
    this.boostGain = boostGain;
    compressor.connect(boostGain);

    const limiter = ctx.createDynamicsCompressor();
    limiter.threshold.value = -1.2;
    limiter.knee.value = 2;
    limiter.ratio.value = 20;
    limiter.attack.value = 0.002;
    limiter.release.value = 0.085;
    this.limiter = limiter;
    boostGain.connect(limiter);

    const bypassWet = ctx.createGain();
    bypassWet.gain.value = this.currentControls.bypass ? 0 : 1;
    this.bypassWet = bypassWet;
    limiter.connect(bypassWet);

    const masterGain = ctx.createGain();
    masterGain.gain.value = 1.0;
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
    return ctx;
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

    // Dolby-style Clarity + Anti-Hiss EQ tuning:
    //  - Cut 250-500 Hz mud so voices sit forward clearly
    //  - Strong 1-2 kHz vocal body & consonant articulation
    //  - Dynamically tame 8-16 kHz sibilance ("sss") & hiss when boosted
    const clarity = Math.max(0, Math.min(1, controls.vocalClarity));
    const dolbyBoost = controls.dolbyDialogue ? 1.0 : 0.0;
    const effClarity = Math.min(1.25, clarity + dolbyBoost * 0.25);
    const boostNorm = Math.max(0, Math.min(1, controls.loudnessBoostDb / 18));
    const deEss = this.hissSuppressionDb;
    this.eqFilters.forEach((f, idx) => {
      let g = blended.eqGainsDb[idx];
      if (idx === 3) g -= 2.8 * effClarity;                        // 250 Hz de-mud
      else if (idx === 4) g -= 1.4 * effClarity;                   // 500 Hz de-box
      else if (idx === 5) g += 2.4 * effClarity;                   // 1 kHz vocal body
      else if (idx === 6) g += 3.2 * effClarity;                   // 2 kHz crisp articulation
      else if (idx === 7) g += 0.9 * effClarity - 1.6 * boostNorm; // 4 kHz presence / ear-comfort
      else if (idx === 8) g -= 2.8 * boostNorm + deEss;            // 8 kHz "sss" de-esser
      else if (idx === 9) g -= 4.0 * boostNorm + deEss * 1.15;     // 16 kHz hiss killer
      f.gain.setTargetAtTime(Math.max(-15, Math.min(15, g)), now, 0.045);
    });

    if (this.hissFilter) {
      // Gently roll off harsh digital hiss above 11.5 kHz as boost increases
      const cutoff = 16500 - boostNorm * 4500 - deEss * 350;
      this.hissFilter.frequency.setTargetAtTime(Math.max(8500, Math.min(18000, cutoff)), now, 0.06);
    }

    const bassAmt = Math.min(1, blended.bassDrive * (0.4 + 1.2 * controls.bassPunch));
    const widthAmt = Math.min(1, blended.spatialWidth * (0.4 + 1.2 * controls.spatialWidth));
    const clarityAmt = Math.min(1, blended.vocalClarity * (0.4 + 1.2 * clarity));

    if (this.bassBlendGain) {
      this.bassBlendGain.gain.setTargetAtTime(bassAmt * 0.42, now, 0.04);
    }
    if (this.bassDriveNode) {
      this.bassDriveNode.curve = makeAsymmetricBassCurve(bassAmt);
    }
    if (this.sideGain) {
      // Wide Dolby surround stage, softly tucked by up to 16% when Dialogue Boost is active
      const sideDuck = controls.dolbyDialogue ? 1.0 - 0.16 * clarity : 1.0;
      this.sideGain.gain.setTargetAtTime((0.75 + 0.9 * widthAmt) * sideDuck, now, 0.04);
    }
    if (this.midGain) {
      // Stronger center focus (+0 to +4.8 dB) so voices stay anchored dead-center
      const midTarget = 1.0 + 0.35 * clarityAmt + dolbyBoost * 0.28;
      this.midGain.gain.setTargetAtTime(midTarget, now, 0.04);
    }
    if (this.voxGain) {
      // Isolated 280 Hz–3.8 kHz compressed center dialogue injection (hiss-free & punchy!)
      const voxTarget = controls.dolbyDialogue
        ? Math.min(2.15, 0.55 + 1.6 * clarity)
        : clarity * 0.95;
      this.voxGain.gain.setTargetAtTime(voxTarget, now, 0.04);
    }
    if (this.voxComp) {
      // More assertive dialogue leveling when Dolby Dialogue mode is enabled
      this.voxComp.threshold.setTargetAtTime(controls.dolbyDialogue ? -26 : -20, now, 0.05);
      this.voxComp.ratio.setTargetAtTime(controls.dolbyDialogue ? 4.0 : 2.6, now, 0.05);
    }
    if (this.cfGainLR && this.cfGainRL) {
      const cfLevel = controls.headphoneCrossfeed ? 0.16 : 0;
      this.cfGainLR.gain.setTargetAtTime(cfLevel, now, 0.04);
      this.cfGainRL.gain.setTargetAtTime(cfLevel, now, 0.04);
    }
    if (this.compressor) {
      if (controls.nightMode) {
        this.compressor.threshold.setTargetAtTime(-16, now, 0.05);
        this.compressor.ratio.setTargetAtTime(2.6, now, 0.05);
      } else {
        this.compressor.threshold.setTargetAtTime(-14 + (1 - blended.compressionAmount) * 6, now, 0.05);
        this.compressor.ratio.setTargetAtTime(1.4 + blended.compressionAmount * 2.2, now, 0.05);
      }
    }
    if (this.boostGain) {
      const totalDb = Math.max(0, Math.min(18, controls.loudnessBoostDb)) + (controls.nightMode ? this.agcGainDb : 0);
      const linearBoost = Math.pow(10, Math.min(20, totalDb) / 20);
      this.boostGain.gain.setTargetAtTime(linearBoost, now, 0.05);
    }
    if (this.bypassWet && this.bypassDry) {
      this.bypassWet.gain.setTargetAtTime(controls.bypass ? 0 : 1, now, 0.02);
      this.bypassDry.gain.setTargetAtTime(controls.bypass ? 1.0 : 0, now, 0.02);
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
    this.telemetry.limiterGrDb = this.limiter ? this.limiter.reduction : 0;

    // Run 500 ms AI spectral inference
    const nowMs = performance.now();
    if (nowMs - this.lastInferTime >= 500) {
      this.lastInferTime = nowMs;
      const nyquist = SAMPLE_RATE * 0.5;
      const nBins = this.preFreqBuf.length;
      const mag = new Float32Array(nBins);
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
      this.prevMag = mag;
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

      // Noise-gated quiet-audio upward AGC (gate at -42 dBFS so hiss/room noise is NEVER boosted!)
      if (this.currentControls.nightMode && rmsDb > -42) {
        const targetAgc = Math.max(0, Math.min(9, -15 - rmsDb));
        const coeff = targetAgc > this.agcGainDb ? 0.18 : 0.45;
        this.agcGainDb += coeff * (targetAgc - this.agcGainDb);
      } else {
        // Smoothly pull AGC down to 0 during silence/hiss gaps
        this.agcGainDb *= 0.45;
      }

      if (this.boostGain && this.ctx) {
        const totalDb =
          Math.max(0, Math.min(18, this.currentControls.loudnessBoostDb)) +
          (this.currentControls.nightMode ? this.agcGainDb : 0);
        this.boostGain.gain.setTargetAtTime(Math.pow(10, Math.min(20, totalDb) / 20), this.ctx.currentTime, 0.08);
      }
      if (this.hissFilter && this.ctx) {
        const boostNorm = Math.max(0, Math.min(1, this.currentControls.loudnessBoostDb / 18));
        const cutoff = 16500 - boostNorm * 4500 - this.hissSuppressionDb * 350;
        this.hissFilter.frequency.setTargetAtTime(Math.max(8500, Math.min(18000, cutoff)), this.ctx.currentTime, 0.06);
      }
      this.telemetry.limiterGrDb = this.limiter ? this.limiter.reduction : 0;
    }

    return this.telemetry;
  }

  public dispose(): void {
    this.stopSource();
    if (this.ctx) {
      this.ctx.close().catch(() => {});
      this.ctx = null;
    }
  }
}
