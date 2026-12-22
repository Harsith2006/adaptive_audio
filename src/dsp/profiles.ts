export const SAMPLE_RATE = 48000;
export const BLOCK_SIZE = 512;
export const HPF_CUTOFF_HZ = 35.0;
export const HPF_Q = 0.70710678;
export const EQ_DEFAULT_Q = 1.1;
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
    eqGainsDb: [6.0, 5.0, 3.0, 0.0, -1.0, 0.0, 1.0, 1.6, 1.8, 1.2],
    bassDrive: 0.8,
    spatialWidth: 0.72,
    vocalClarity: 0.45,
    compressionAmount: 0.42,
    description: 'Deep punchy low-end with smooth silky highs and full headroom protection.',
  },
  {
    id: 'pop',
    name: 'Pop / Electronic',
    shortName: 'Pop / Elec',
    eqGainsDb: [3.0, 2.0, 1.0, 0.0, 0.0, 1.0, 1.6, 1.8, 1.8, 1.5],
    bassDrive: 0.55,
    spatialWidth: 0.7,
    vocalClarity: 0.55,
    compressionAmount: 0.42,
    description: 'Balanced warm studio clarity with punchy lows and smooth air.',
  },
  {
    id: 'jazz',
    name: 'Jazz / Acoustic / Classical',
    shortName: 'Jazz / Acoustic',
    eqGainsDb: [1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.2, 1.2],
    bassDrive: 0.25,
    spatialWidth: 0.76,
    vocalClarity: 0.45,
    compressionAmount: 0.2,
    description: 'Open natural headroom, warm acoustic detail, and airy stereo stage.',
  },
  {
    id: 'rock',
    name: 'Rock / Metal',
    shortName: 'Rock / Metal',
    eqGainsDb: [3.0, 3.0, 1.0, -1.0, -0.5, 1.0, 2.0, 1.8, 1.4, 0.8],
    bassDrive: 0.45,
    spatialWidth: 0.65,
    vocalClarity: 0.55,
    compressionAmount: 0.46,
    description: 'Guitar-forward energy, tight low-mids, and controlled snare punch.',
  },
  {
    id: 'speech',
    name: 'Speech / Podcast / Dialogue',
    shortName: 'Speech / Pod',
    eqGainsDb: [-6.0, -4.0, -2.0, 0.0, 2.0, 3.5, 3.2, 0.8, -0.8, -1.5],
    bassDrive: 0.05,
    spatialWidth: 0.2,
    vocalClarity: 0.9,
    compressionAmount: 0.58,
    description: 'Clear forward center voice with rumble cut and controlled highs.',
  },
  {
    id: 'movie',
    name: 'Movie / Cinematic',
    shortName: 'Cinematic',
    eqGainsDb: [5.0, 4.0, 2.0, 0.0, -0.8, 0.2, 1.5, 1.6, 1.8, 1.5],
    bassDrive: 0.68,
    spatialWidth: 0.88,
    vocalClarity: 0.72,
    compressionAmount: 0.5,
    description: 'Wide Atmos-style 3D soundstage with locked, forward dialogue.',
  },
];

export type ListeningMode = 'music' | 'movie_atmos';
export type OutputProfile = 'laptop' | 'headphones' | 'speakers';

export interface OutputProfileConfig {
  id: OutputProfile;
  label: string;
  shortLabel: string;
  hpfHz: number;
  description: string;
  /** Three subtle series compensation peaking filters (Hz, Q, gain dB) */
  compFilters: [
    { freqHz: number; q: number; gainDb: number },
    { freqHz: number; q: number; gainDb: number },
    { freqHz: number; q: number; gainDb: number },
  ];
}

export const OUTPUT_PROFILES: Record<OutputProfile, OutputProfileConfig> = {
  laptop: {
    id: 'laptop',
    label: 'Laptop Speakers',
    shortLabel: 'Laptop',
    hpfHz: 115.0,
    description: 'Cuts sub-bass rattle below 115 Hz and smooths 680 Hz boxiness / 3.8 kHz squeak.',
    compFilters: [
      { freqHz: 160, q: 1.0, gainDb: 1.8 },
      { freqHz: 680, q: 1.6, gainDb: -3.2 },
      { freqHz: 3800, q: 1.6, gainDb: -4.5 },
    ],
  },
  headphones: {
    id: 'headphones',
    label: 'Headphones / IEMs',
    shortLabel: 'Headphones',
    hpfHz: 30.0,
    description: 'Full 30 Hz sub extension with gentle 3.5 kHz ear-canal fatigue polish.',
    compFilters: [
      { freqHz: 55, q: 0.9, gainDb: 0.8 },
      { freqHz: 1000, q: 1.0, gainDb: 0.0 },
      { freqHz: 3500, q: 1.6, gainDb: -1.2 },
    ],
  },
  speakers: {
    id: 'speakers',
    label: 'External Speakers',
    shortLabel: 'Speakers',
    hpfHz: 35.0,
    description: 'Flat neutral studio reference for desktop monitors and external speakers.',
    compFilters: [
      { freqHz: 100, q: 1.0, gainDb: 0.0 },
      { freqHz: 800, q: 1.0, gainDb: 0.0 },
      { freqHz: 3000, q: 1.0, gainDb: 0.0 },
    ],
  },
};

export interface UserControls {
  listeningMode: ListeningMode;
  outputProfile: OutputProfile;
  autoMode: boolean;
  manualProfileIndex: number;
  bassPunch: number; // 0..1
  spatialWidth: number; // 0..1
  vocalClarity: number; // 0..1
  airClarity: number; // 0..1 (squeak-free 9 kHz air high-shelf)
  dynamics: number; // 0..1 (multiband glue / punch control)
  genreEqAmount: number; // 0..1 (scales AI/manual profile EQ depth)
  matchLevel: boolean; // loudness-matched A/B bypass comparison
  dolbyDialogue: boolean; // Center-channel series opto leveler & warm presence
  dynamicLoudness: boolean; // Fletcher-Munson ISO 226 dynamic equal-loudness contour
  fastDeess: boolean; // Fast per-block dynamic 6.8 kHz de-esser, 3.2 kHz resonance & 8.2 kHz de-harsh
  loudnessBoostDb: number; // 0..18 dB quiet-movie makeup boost
  nightMode: boolean;
  headphoneCrossfeed: boolean;
  bypass: boolean;
  eqUserOffsetDb: number[]; // length 10
}

export const DEFAULT_CONTROLS: UserControls = {
  listeningMode: 'music',
  outputProfile: 'speakers',
  autoMode: true,
  manualProfileIndex: 0,
  bassPunch: 0.75,
  spatialWidth: 0.72,
  vocalClarity: 0.6,
  airClarity: 0.38,
  dynamics: 0.4,
  genreEqAmount: 0.8,
  matchLevel: false,
  dolbyDialogue: false,
  dynamicLoudness: true,
  fastDeess: true,
  loudnessBoostDb: 6.0,
  nightMode: false,
  headphoneCrossfeed: false,
  bypass: false,
  eqUserOffsetDb: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
};

/**
 * Parses AutoEQ / Equalizer APO text files into 10 ISO octave EQ band offsets (dB).
 * Supports:
 *   1. `GraphicEQ: 20 -2.1; 25 -1.8; ...`
 *   2. `Filter N: ON PK Fc 1200 Hz Gain -2.5 dB Q 1.41`
 *   3. Plain `freq gain` pairs (space, tab, or comma separated)
 */
export function parseAutoEqTo10BandOffsets(
  rawText: string,
): { offsetsDb: number[]; pointsCount: number; sourceLabel: string } | null {
  const text = rawText.trim();
  if (!text) return null;

  // Case 1: GraphicEQ: f1 g1; f2 g2; ...
  const graphicMatch = text.match(/GraphicEQ:\s*([^\r\n]+)/i);
  if (graphicMatch) {
    const pts: Array<{ f: number; g: number }> = [];
    for (const seg of graphicMatch[1].split(';')) {
      const m = seg.trim().match(/^([0-9.]+)\s+([-+]?[0-9.]+)$/);
      if (m) {
        const f = parseFloat(m[1]);
        const g = parseFloat(m[2]);
        if (Number.isFinite(f) && f > 0 && Number.isFinite(g)) pts.push({ f, g });
      }
    }
    if (pts.length >= 2) {
      pts.sort((a, b) => a.f - b.f);
      const offsetsDb = EQ_BANDS_HZ.map((fc) => {
        const logFc = Math.log10(fc);
        if (fc <= pts[0].f) return Math.max(-12, Math.min(12, Number(pts[0].g.toFixed(1))));
        const last = pts[pts.length - 1];
        if (fc >= last.f) return Math.max(-12, Math.min(12, Number(last.g.toFixed(1))));
        for (let i = 0; i < pts.length - 1; i++) {
          if (fc >= pts[i].f && fc <= pts[i + 1].f) {
            const x0 = Math.log10(pts[i].f);
            const x1 = Math.log10(pts[i + 1].f);
            const t = x1 > x0 ? (logFc - x0) / (x1 - x0) : 0;
            const val = pts[i].g + t * (pts[i + 1].g - pts[i].g);
            return Math.max(-12, Math.min(12, Number(val.toFixed(1))));
          }
        }
        return 0;
      });
      return { offsetsDb, pointsCount: pts.length, sourceLabel: 'GraphicEQ' };
    }
  }

  // Case 2: Equalizer APO parametric Filter lines
  const filterRegex = /Filter\s+\d+:\s*ON\s+(PK|LS|HS|LP|HP|PEAKING|LSC|HSC)\s+Fc\s+([0-9.]+)\s*Hz\s+Gain\s+([-+]?[0-9.]+)\s*dB(?:\s+Q\s+([0-9.]+))?/gi;
  const filters: Array<{ f: number; g: number; q: number }> = [];
  let fm: RegExpExecArray | null;
  while ((fm = filterRegex.exec(text)) !== null) {
    const f = parseFloat(fm[2]);
    const g = parseFloat(fm[3]);
    const q = fm[4] ? Math.max(0.25, parseFloat(fm[4])) : EQ_DEFAULT_Q;
    if (Number.isFinite(f) && f > 0 && Number.isFinite(g)) {
      filters.push({ f, g, q });
    }
  }
  if (filters.length > 0) {
    const offsetsDb = EQ_BANDS_HZ.map((fc) => {
      let sum = 0;
      for (const flt of filters) {
        const coeffs = computePeakingCoeffs(flt.f, flt.g, flt.q, SAMPLE_RATE);
        sum += evalBiquadMagnitudeDb(coeffs, fc, SAMPLE_RATE);
      }
      return Math.max(-12, Math.min(12, Number(sum.toFixed(1))));
    });
    return { offsetsDb, pointsCount: filters.length, sourceLabel: 'Parametric EQ' };
  }

  // Case 3: Plain freq,gain lines
  const pts: Array<{ f: number; g: number }> = [];
  for (const line of text.split(/\r?\n/)) {
    const clean = line.trim();
    if (!clean || clean.startsWith('#') || clean.startsWith('//')) continue;
    const m = clean.match(/^([0-9.]+)[\s,;]+([-+]?[0-9.]+)$/);
    if (m) {
      const f = parseFloat(m[1]);
      const g = parseFloat(m[2]);
      if (Number.isFinite(f) && f >= 10 && f <= 24000 && Number.isFinite(g)) {
        pts.push({ f, g });
      }
    }
  }
  if (pts.length >= 2) {
    pts.sort((a, b) => a.f - b.f);
    const offsetsDb = EQ_BANDS_HZ.map((fc) => {
      const logFc = Math.log10(fc);
      if (fc <= pts[0].f) return Math.max(-12, Math.min(12, Number(pts[0].g.toFixed(1))));
      const last = pts[pts.length - 1];
      if (fc >= last.f) return Math.max(-12, Math.min(12, Number(last.g.toFixed(1))));
      for (let i = 0; i < pts.length - 1; i++) {
        if (fc >= pts[i].f && fc <= pts[i + 1].f) {
          const x0 = Math.log10(pts[i].f);
          const x1 = Math.log10(pts[i + 1].f);
          const t = x1 > x0 ? (logFc - x0) / (x1 - x0) : 0;
          return Math.max(-12, Math.min(12, Number((pts[i].g + t * (pts[i + 1].g - pts[i].g)).toFixed(1))));
        }
      }
      return 0;
    });
    return { offsetsDb, pointsCount: pts.length, sourceLabel: 'Frequency Table' };
  }

  return null;
}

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

export function blendProfileParams(
  probs: number[],
  userOffsets: number[] = [],
  genreEqAmount: number = 1.0,
) {
  const sum = probs.reduce((a, b) => a + b, 0);
  const p = sum > 1e-8 ? probs.map((v) => v / sum) : PROFILES.map(() => 1 / PROFILES.length);
  const amt = Math.max(0, Math.min(1, genreEqAmount));

  const eqGainsDb = EQ_BANDS_HZ.map((_, bandIdx) => {
    let acc = 0;
    PROFILES.forEach((prof, profIdx) => {
      acc += p[profIdx] * prof.eqGainsDb[bandIdx];
    });
    const offset = userOffsets[bandIdx] ?? 0;
    return Math.max(-15, Math.min(15, acc * amt + offset));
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
