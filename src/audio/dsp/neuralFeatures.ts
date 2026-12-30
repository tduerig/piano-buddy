import {
  CQT_BASE_MIDI,
  CQT_BINS_PER_OCTAVE,
  CQT_BINS_PER_SEMITONE,
  CQT_NUM_BINS,
  CqtAnalysisResult,
} from './logFreqCqt';

export const TIER1_NUM_PITCHES = 61; // C2 (36) .. C7 (96)
export const TIER1_MIN_MIDI = 36;
export const TIER1_IN_DIM = 28;

export const LOG_SCALE_REF = 0.002;
export const LOG_SCALE_GAIN = 0.25;
const NOMINAL_INHARMONICITY_B = 0.00018;

export interface NeuralBinTables {
  /** [61 * 8] CQT bin indices for harmonics n=1..8 (-1 if out of bounds) */
  hBinTable: Int16Array;
  /** [61 * 4] CQT bin indices for inter-harmonic valleys (n+0.5)*f0, n=1..4 */
  vBinTable: Int16Array;
  /** [61 * 6] CQT bin indices for [-12, -19, -24, +12, -1, +1] semitone offsets */
  relBinTable: Int16Array;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

export function buildNeuralBinTables(): NeuralBinTables {
  const hBinTable = new Int16Array(TIER1_NUM_PITCHES * 8);
  const vBinTable = new Int16Array(TIER1_NUM_PITCHES * 4);
  const relBinTable = new Int16Array(TIER1_NUM_PITCHES * 6);
  const relSemis = [-12, -19, -24, 12, -1, 1];

  for (let p = 0; p < TIER1_NUM_PITCHES; p++) {
    const midi = TIER1_MIN_MIDI + p;
    const c0 = (midi - CQT_BASE_MIDI) * CQT_BINS_PER_SEMITONE;

    for (let n = 1; n <= 8; n++) {
      const stretch = Math.sqrt(1 + NOMINAL_INHARMONICITY_B * n * n);
      const bin = Math.round(c0 + CQT_BINS_PER_OCTAVE * Math.log2(n * stretch));
      hBinTable[p * 8 + (n - 1)] = bin >= 0 && bin < CQT_NUM_BINS ? bin : -1;
    }

    for (let n = 1; n <= 4; n++) {
      const bin = Math.round(c0 + CQT_BINS_PER_OCTAVE * Math.log2(n + 0.5));
      vBinTable[p * 4 + (n - 1)] = bin >= 0 && bin < CQT_NUM_BINS ? bin : -1;
    }

    for (let r = 0; r < 6; r++) {
      const bin = (midi + relSemis[r] - CQT_BASE_MIDI) * CQT_BINS_PER_SEMITONE;
      relBinTable[p * 6 + r] = bin >= 0 && bin < CQT_NUM_BINS ? bin : -1;
    }
  }

  return { hBinTable, vBinTable, relBinTable };
}

export interface NeuralFeatureBuffers {
  logU: Float32Array; // length 243
  adaptedX: Float32Array; // length 243
  prevAdaptedX: Float32Array; // length 243
  xActiveMask: Uint8Array; // length 243
  curFastLog: Float32Array; // length 243
  prevFastLog: Float32Array; // length 243
  features: Float32Array; // length 61 * 28
}

export function createNeuralFeatureBuffers(): NeuralFeatureBuffers {
  return {
    logU: new Float32Array(CQT_NUM_BINS),
    adaptedX: new Float32Array(CQT_NUM_BINS),
    prevAdaptedX: new Float32Array(CQT_NUM_BINS),
    xActiveMask: new Uint8Array(CQT_NUM_BINS),
    curFastLog: new Float32Array(CQT_NUM_BINS),
    prevFastLog: new Float32Array(CQT_NUM_BINS),
    features: new Float32Array(TIER1_NUM_PITCHES * TIER1_IN_DIM),
  };
}

/**
 * Extracts the exact [61 x 28] pitch-equivariant feature tensor through Layer 0 (Linear Input Adapter).
 * Shared identically between offline dataset generation and real-time mobile inference -> zero train/eval skew!
 */
export function extractNeuralFeaturesInto(
  cqt: CqtAnalysisResult,
  tables: NeuralBinTables,
  bufs: NeuralFeatureBuffers,
  inputGain: Float32Array,
  inputBias: Float32Array,
  deSmearLeft: Float32Array,
  deSmearRight: Float32Array,
  hasPrevFrame: boolean,
): Float32Array {
  const raw = cqt.raw;
  const fast = cqt.fastPreview;
  const fluxDb = cqt.fluxDb;
  const snrDb = cqt.snrDb;
  const u = bufs.logU;
  const x = bufs.adaptedX;
  const prevX = bufs.prevAdaptedX;
  const mask = bufs.xActiveMask;
  const fastLog = bufs.curFastLog;
  const prevFast = bufs.prevFastLog;

  // Two-sided smooth frame-AGC log compression (~32 dB dynamic range invariance!):
  // - Quiet (-6 to -18 dB): scales down to agcScale = 0.14 (+17 dB boost)
  // - Loud (0 dB grand piano / Casio close-mic): scales up to agcScale = 6.0 so loud 2f0/reverb
  //   tails never saturate into false-positive note triggers while preserving full Layer 0 EQ-notch gradients!
  const agcScale = clamp(cqt.rms / 0.028, 0.14, 6.0);
  const invRef = 1 / (LOG_SCALE_REF * agcScale);
  for (let b = 0; b < CQT_NUM_BINS; b++) {
    const v = raw[b];
    u[b] = v > 0 ? Math.log(1 + v * invRef) * LOG_SCALE_GAIN : 0;
    const fv = fast[b];
    fastLog[b] = fv > 0 ? Math.log(1 + fv * invRef) * LOG_SCALE_GAIN : 0;
  }

  // Layer 0: Learnable per-bin EQ + 3-tap tridiagonal de-smear + bias
  for (let b = 0; b < CQT_NUM_BINS; b++) {
    let acc = inputGain[b] * u[b] + inputBias[b];
    if (b > 0) acc += deSmearLeft[b] * u[b - 1];
    if (b + 1 < CQT_NUM_BINS) acc += deSmearRight[b] * u[b + 1];
    if (acc > 0) {
      x[b] = acc;
      mask[b] = 1;
    } else {
      x[b] = 0;
      mask[b] = 0;
    }
  }

  const feat = bufs.features;
  const hBin = tables.hBinTable;
  const vBin = tables.vBinTable;
  const relBin = tables.relBinTable;
  const tonality = cqt.tonalityScore;
  const globalFluxNorm = clamp((cqt.globalFluxRatio - 1.0) / 3.0, -0.5, 2.0);
  const rmsDbNorm = clamp((cqt.rmsDb + 70) / 50, 0, 1);

  for (let p = 0; p < TIER1_NUM_PITCHES; p++) {
    const fOff = p * TIER1_IN_DIM;
    const hOff = p * 8;
    const vOff = p * 4;
    const rOff = p * 6;

    // 0..7: Adapted harmonic stack H_1..H_8
    for (let n = 0; n < 8; n++) {
      const b = hBin[hOff + n];
      feat[fOff + n] = b >= 0 ? x[b] : 0;
    }

    // 8..11: Inter-harmonic valley contrast (H_n - V_n) for n=1..4
    for (let n = 0; n < 4; n++) {
      const hb = hBin[hOff + n];
      const vb = vBin[vOff + n];
      const hv = hb >= 0 ? x[hb] : 0;
      const vv = vb >= 0 ? x[vb] : 0;
      feat[fOff + 8 + n] = hv - vv;
    }

    // 12..15: Subharmonic / octave parent fundamentals (-12, -19, -24, +12)
    for (let r = 0; r < 4; r++) {
      const rb = relBin[rOff + r];
      feat[fOff + 12 + r] = rb >= 0 ? x[rb] : 0;
    }

    // 16..17: Immediate semitone neighbor contrast (m vs m-1, m vs m+1)
    const b0 = hBin[hOff];
    const x0 = b0 >= 0 ? x[b0] : 0;
    const bMinus1 = relBin[rOff + 4];
    const bPlus1 = relBin[rOff + 5];
    feat[fOff + 16] = x0 - (bMinus1 >= 0 ? x[bMinus1] : 0);
    feat[fOff + 17] = x0 - (bPlus1 >= 0 ? x[bPlus1] : 0);

    // 18: 1f0 normalized spectral flux
    feat[fOff + 18] = b0 >= 0 ? clamp(fluxDb[b0] / 18, -1.0, 1.5) : 0;

    // 19: Mean upper-harmonic onset flux (H2..H4)
    let upperFlux = 0;
    let upperCnt = 0;
    for (let n = 1; n <= 3; n++) {
      const hb = hBin[hOff + n];
      if (hb >= 0) {
        upperFlux += fluxDb[hb];
        upperCnt++;
      }
    }
    feat[fOff + 19] = upperCnt > 0 ? clamp(upperFlux / (upperCnt * 18), -1.0, 1.5) : 0;

    // 20: Adapted log-energy temporal delta (differentiable through Layer 0!)
    feat[fOff + 20] = hasPrevFrame && b0 >= 0 ? clamp(x0 - prevX[b0], -1.2, 1.5) : 0;

    // 21: Normalized register (0 at C2, 1 at C7)
    feat[fOff + 21] = p / (TIER1_NUM_PITCHES - 1);

    // 22: Broadband tonality score
    feat[fOff + 22] = tonality;

    // 23: Clamped local SNR at 1f0
    feat[fOff + 23] = b0 >= 0 ? clamp(snrDb[b0] / 24, -0.5, 2.0) : -0.5;

    // 24: Fast-window (2048-sample) log energy at 1f0 — instant low-register onset visibility!
    const fl0 = b0 >= 0 ? fastLog[b0] : 0;
    feat[fOff + 24] = fl0;

    // 25: Fast-window temporal delta at 1f0 — sharp bass hammer transient before 8192 window fills!
    feat[fOff + 25] = hasPrevFrame && b0 >= 0 ? clamp(fl0 - prevFast[b0], -1.2, 1.5) : 0;

    // 26: Normalized broadband global flux ratio
    feat[fOff + 26] = globalFluxNorm;

    // 27: Normalized frame RMS level
    feat[fOff + 27] = rmsDbNorm;
  }

  return feat;
}
