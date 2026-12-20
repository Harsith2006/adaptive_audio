export const SAMPLE_RATE = 48000;
export const BLOCK_SIZE = 512;
export const HPF_CUTOFF_HZ = 35.0;
export const HPF_Q = 0.70710678;
export const EQ_DEFAULT_Q = 1.41421356;
export const BASS_LPF_HZ = 110.0;
export const SPATIAL_MONO_HZ = 150.0;
export const LIMITER_CEILING_DBFS = -0.5;
export const LIMITER_CEILING_LINEAR = Math.pow(10, LIMITER_CEILING_DBFS / 20); // ~0.94406

export const EQ_BANDS_HZ = [
  31, 62, 125, 250, 500, 1000, 2000, 4000, 8000, 16000,
] as const;

export const EQ_BAND_LABELS = [
  '31', '62', '125', '250', '500', '1k', '2k', '4k', '8k', '16k',
] as const;

export interface AudioProfile {
  id: string;
  name: string;
  shortName: string;
  eqGainsDb: number[]; // 10 bands
  bassDrive: number; // 0..1
  spatialWidth: number; // 0..1
  vocalClarity: number; // 0..1
  compressionAmount: number; // 0..1
  description: string;
}

export const PROFILES: AudioProfile[] = [
  {
    id: 'bass',
    name: 'Bass / Hip-Hop / EDM',
    shortName: 'Bass / EDM',
    eqGainsDb: [5.5, 5.0, 3.0, 0.5, -1.5, -0.5, 1.0, 2.5, 3.0, 2.0],
    bassDrive: 0.72,
    spatialWidth: 0.58,
    vocalClarity: 0.35,
    compressionAmount: 0.45,
    description: 'Punchy sub-harmonic lift, tight mono bass, scooped low-mids.',
  },
  {
    id: 'pop',
    name: 'Pop / Electronic',
    shortName: 'Pop / Elec',
    eqGainsDb: [2.5, 3.0, 1.5, 0.0, -0.5, 0.5, 1.5, 2.5, 3.0, 2.5],
    bassDrive: 0.48,
    spatialWidth: 0.62,
    vocalClarity: 0.55,
    compressionAmount: 0.5,
    description: 'Balanced commercial smile curve with crisp top-end air.',
  },
  {
    id: 'jazz',
    name: 'Jazz / Acoustic / Classical',
    shortName: 'Jazz / Acoustic',
    eqGainsDb: [1.0, 1.2, 0.5, 0.5, 0.0, 0.5, 1.0, 1.2, 1.8, 2.2],
    bassDrive: 0.18,
    spatialWidth: 0.74,
    vocalClarity: 0.42,
    compressionAmount: 0.15,
    description: 'Natural dynamic headroom, wide acoustic stage, delicate air.',
  },
  {
    id: 'rock',
    name: 'Rock / Metal',
    shortName: 'Rock / Metal',
    eqGainsDb: [3.0, 2.5, 1.5, -1.0, -2.0, 0.5, 2.5, 3.0, 2.0, 1.0],
    bassDrive: 0.42,
    spatialWidth: 0.55,
    vocalClarity: 0.6,
    compressionAmount: 0.55,
    description: 'Forward guitar bite, controlled low-mid mud, punchy snare.',
  },
  {
    id: 'speech',
    name: 'Speech / Podcast / Dialogue',
    shortName: 'Speech / Pod',
    eqGainsDb: [-4.0, -3.5, -1.5, -0.5, 1.0, 3.5, 4.0, 2.5, 0.5, -1.0],
    bassDrive: 0.05,
    spatialWidth: 0.12,
    vocalClarity: 0.92,
    compressionAmount: 0.68,
    description: 'Isolated center voice boost with steady, hiss-free clarity.',
  },
  {
    id: 'movie',
    name: 'Movie / Cinematic',
    shortName: 'Cinematic',
    eqGainsDb: [4.5, 4.0, 2.0, 0.0, -1.0, 1.5, 2.5, 2.0, 2.5, 2.0],
    bassDrive: 0.64,
    spatialWidth: 0.82,
    vocalClarity: 0.78,
    compressionAmount: 0.58,
    description: 'Dolby-style surround width with strong center dialogue lock.',
  },
];

export type ListeningMode = 'music' | 'movie_atmos';

export interface UserControls {
  listeningMode: ListeningMode;
  autoMode: boolean;
  manualProfileIndex: number;
  bassPunch: number; // 0..1
  spatialWidth: number; // 0..1
  vocalClarity: number; // 0..1
  dolbyDialogue: boolean; // Center-channel series opto leveler & warm presence
  loudnessBoostDb: number; // 0..18 dB quiet-movie makeup boost
  nightMode: boolean;
  headphoneCrossfeed: boolean;
  bypass: boolean;
  eqUserOffsetDb: number[]; // length 10
}

export const DEFAULT_CONTROLS: UserControls = {
  listeningMode: 'music',
  autoMode: true,
  manualProfileIndex: 0,
  bassPunch: 0.62,
  spatialWidth: 0.58,
  vocalClarity: 0.5,
  dolbyDialogue: false,
  loudnessBoostDb: 0,
  nightMode: false,
  headphoneCrossfeed: false,
  bypass: false,
  eqUserOffsetDb: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
};

export interface BiquadCoeffs {
  b0: number;
  b1: number;
  b2: number;
  a1: number;
  a2: number;
}

export function computePeakingCoeffs(
  freqHz: number,
  gainDb: number,
  q: number = EQ_DEFAULT_Q,
  sr: number = SAMPLE_RATE,
): BiquadCoeffs {
  const A = Math.pow(10, gainDb / 40);
  const w0 = (2 * Math.PI * freqHz) / sr;
  const cosW0 = Math.cos(w0);
  const sinW0 = Math.sin(w0);
  const alpha = sinW0 / (2 * q);

  const b0 = 1 + alpha * A;
  const b1 = -2 * cosW0;
  const b2 = 1 - alpha * A;
  const a0 = 1 + alpha / A;
  const a1 = -2 * cosW0;
  const a2 = 1 - alpha / A;

  const invA0 = 1 / a0;
  return {
    b0: b0 * invA0,
    b1: b1 * invA0,
    b2: b2 * invA0,
    a1: a1 * invA0,
    a2: a2 * invA0,
  };
}

export function computeHighpassCoeffs(
  freqHz: number,
  q: number = HPF_Q,
  sr: number = SAMPLE_RATE,
): BiquadCoeffs {
  const w0 = (2 * Math.PI * freqHz) / sr;
  const cosW0 = Math.cos(w0);
  const sinW0 = Math.sin(w0);
  const alpha = sinW0 / (2 * q);

  const b0 = (1 + cosW0) * 0.5;
  const b1 = -(1 + cosW0);
  const b2 = (1 + cosW0) * 0.5;
  const a0 = 1 + alpha;
  const a1 = -2 * cosW0;
  const a2 = 1 - alpha;

  const invA0 = 1 / a0;
  return {
    b0: b0 * invA0,
    b1: b1 * invA0,
    b2: b2 * invA0,
    a1: a1 * invA0,
    a2: a2 * invA0,
  };
}

export function evalBiquadMagnitudeDb(c: BiquadCoeffs, freqHz: number, sr: number = SAMPLE_RATE): number {
  const w = (2 * Math.PI * freqHz) / sr;
  const cos1 = Math.cos(w);
  const sin1 = Math.sin(w);
  const cos2 = Math.cos(2 * w);
  const sin2 = Math.sin(2 * w);

  const numRe = c.b0 + c.b1 * cos1 + c.b2 * cos2;
  const numIm = -(c.b1 * sin1 + c.b2 * sin2);
  const denRe = 1 + c.a1 * cos1 + c.a2 * cos2;
  const denIm = -(c.a1 * sin1 + c.a2 * sin2);

  const numMagSq = numRe * numRe + numIm * numIm;
  const denMagSq = Math.max(1e-18, denRe * denRe + denIm * denIm);
  return 10 * Math.log10(Math.max(1e-12, numMagSq / denMagSq));
}

export function toQ230(value: number): { signedInt: number; hex: string } {
  const scale = Math.pow(2, 30);
  const maxInt = 2147483647;
  const minInt = -2147483648;
  const signedInt = Math.max(minInt, Math.min(maxInt, Math.round(value * scale)));
  const unsigned = signedInt < 0 ? signedInt + 0x100000000 : signedInt;
  return {
    signedInt,
    hex: `32'sh${unsigned.toString(16).toUpperCase().padStart(8, '0')}`,
  };
}

export interface FpgaStageRow {
  stage: string;
  freqHz: number;
  gainDb: number;
  coeffs: BiquadCoeffs;
  b0Hex: string;
  b1Hex: string;
  b2Hex: string;
  a1Hex: string;
  a2Hex: string;
  maxQuantError: number;
}

export function buildFpgaCoefficientTable(eqGainsDb: number[]): FpgaStageRow[] {
  const scale = Math.pow(2, 30);
  const makeRow = (stage: string, freqHz: number, gainDb: number, coeffs: BiquadCoeffs): FpgaStageRow => {
    const b0 = toQ230(coeffs.b0);
    const b1 = toQ230(coeffs.b1);
    const b2 = toQ230(coeffs.b2);
    const a1 = toQ230(coeffs.a1);
    const a2 = toQ230(coeffs.a2);
    const err = Math.max(
      Math.abs(coeffs.b0 - b0.signedInt / scale),
      Math.abs(coeffs.b1 - b1.signedInt / scale),
      Math.abs(coeffs.b2 - b2.signedInt / scale),
      Math.abs(coeffs.a1 - a1.signedInt / scale),
      Math.abs(coeffs.a2 - a2.signedInt / scale),
    );
    return {
      stage,
      freqHz,
      gainDb,
      coeffs,
      b0Hex: b0.hex,
      b1Hex: b1.hex,
      b2Hex: b2.hex,
      a1Hex: a1.hex,
      a2Hex: a2.hex,
      maxQuantError: err,
    };
  };

  const rows: FpgaStageRow[] = [
    makeRow('HPF_35Hz', HPF_CUTOFF_HZ, 0, computeHighpassCoeffs(HPF_CUTOFF_HZ)),
  ];
  EQ_BANDS_HZ.forEach((fc, idx) => {
    const g = eqGainsDb[idx] ?? 0;
    rows.push(makeRow(`EQ_${fc}Hz`, fc, g, computePeakingCoeffs(fc, g)));
  });
  return rows;
}

export function generateVerilogCoeffHeader(rows: FpgaStageRow[]): string {
  const lines = [
    '// Auto-generated Q2.30 Direct-Form II Transposed Biquad Coefficients',
    '// Sample Rate: 48,000 Hz | Format: signed Q2.30 (int32)',
    `localparam integer NUM_BIQUAD_STAGES = ${rows.length};`,
    '',
  ];
  rows.forEach((row, i) => {
    lines.push(`// Stage ${i}: ${row.stage} (${row.freqHz} Hz, ${row.gainDb >= 0 ? '+' : ''}${row.gainDb.toFixed(2)} dB)`);
    lines.push(`localparam signed [31:0] B0_${i} = ${row.b0Hex};`);
    lines.push(`localparam signed [31:0] B1_${i} = ${row.b1Hex};`);
    lines.push(`localparam signed [31:0] B2_${i} = ${row.b2Hex};`);
    lines.push(`localparam signed [31:0] A1_${i} = ${row.a1Hex};`);
    lines.push(`localparam signed [31:0] A2_${i} = ${row.a2Hex};`);
    lines.push('');
  });
  return lines.join('\n');
}

export function blendProfileParams(probs: number[], userOffsets: number[] = []) {
  const sum = probs.reduce((a, b) => a + b, 0);
  const p = sum > 1e-8 ? probs.map((v) => v / sum) : PROFILES.map(() => 1 / PROFILES.length);

  const eqGainsDb = EQ_BANDS_HZ.map((_, bandIdx) => {
    let acc = 0;
    PROFILES.forEach((prof, profIdx) => {
      acc += p[profIdx] * prof.eqGainsDb[bandIdx];
    });
    const offset = userOffsets[bandIdx] ?? 0;
    return Math.max(-15, Math.min(15, acc + offset));
  });

  const bassDrive = PROFILES.reduce((acc, prof, i) => acc + p[i] * prof.bassDrive, 0);
  const spatialWidth = PROFILES.reduce((acc, prof, i) => acc + p[i] * prof.spatialWidth, 0);
  const vocalClarity = PROFILES.reduce((acc, prof, i) => acc + p[i] * prof.vocalClarity, 0);
  const compressionAmount = PROFILES.reduce((acc, prof, i) => acc + p[i] * prof.compressionAmount, 0);

  let dominantIndex = 0;
  for (let i = 1; i < p.length; i++) {
    if (p[i] > p[dominantIndex]) dominantIndex = i;
  }

  return {
    eqGainsDb,
    bassDrive,
    spatialWidth,
    vocalClarity,
    compressionAmount,
    probabilities: p,
    dominantIndex,
  };
}
