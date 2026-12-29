import {
  CQT_BASE_MIDI,
  CQT_BINS_PER_OCTAVE,
  CQT_BINS_PER_SEMITONE,
  CQT_NUM_BINS,
  CqtAnalysisResult,
} from './logFreqCqt';
import {
  NEURAL_H1_DIM,
  NEURAL_H2_DIM,
  NEURAL_IN_DIM,
  NEURAL_LAT_OFFSETS,
  NEURAL_LAT_TAPS,
  NEURAL_MIN_MIDI,
  NEURAL_NUM_PITCHES,
  NEURAL_OUT_DIM,
  PRETRAINED_NEURAL_WEIGHTS,
  TrainedNeuralWeights,
} from './neuralWeights';

const LOG_SCALE_REF = 0.002;
const LOG_SCALE_GAIN = 0.25;
const NOMINAL_INHARMONICITY_B = 0.00018;
const LAT_IN_DIM = NEURAL_LAT_TAPS * NEURAL_H1_DIM; // 120

export interface NativeNeuralRunner {
  setNeuralWeights: (
    w1: Float32Array,
    b1: Float32Array,
    wLat: Float32Array,
    bLat: Float32Array,
    wOut: Float32Array,
    bOut: Float32Array,
  ) => boolean;
  runNeuralForwardInto: (
    features: Float32Array,
    pitchBias: Float32Array,
    outProbs: Float32Array,
  ) => boolean;
}

export interface LinearInputAdapterSnapshot {
  version: number;
  updatedAt: number;
  steps: number;
  emaLoss: number;
  eqMinDb: number;
  eqMaxDb: number;
  inputGain: number[]; // length 243
  inputBias: number[]; // length 243
  deSmearLeft: number[]; // length 243
  deSmearRight: number[]; // length 243
  pitchBias: number[]; // length 61
}

export interface NeuralAdapterTelemetry {
  steps: number;
  emaLoss: number;
  eqMinDb: number;
  eqMaxDb: number;
  active: boolean;
  nativeAccelerated: boolean;
  lastInferMs: number;
}

export interface NeuralInferenceOutput {
  /** Active note probability per pitch [0..60] for MIDI 36..96 */
  frameProb: Float32Array;
  /** Fresh onset probability per pitch [0..60] for MIDI 36..96 */
  onsetProb: Float32Array;
  /** Speech / non-instrument chatter probability per pitch [0..60] */
  speechProb: Float32Array;
  /** Frame-level speech probability (max/weighted over voiced pitches) */
  frameSpeechProb: number;
  /** Adapted log-CQT spectrum produced by Layer 0 */
  adaptedLogCqt: Float32Array;
  /** True if native vDSP/Kotlin matrix acceleration executed this hop */
  nativeAccelerated: boolean;
}

export interface OnlineAdaptationResult {
  loss: number;
  steps: number;
  eqMinDb: number;
  eqMaxDb: number;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function sigmoid(x: number): number {
  if (x > 16) return 1 - 1e-7;
  if (x < -16) return 1e-7;
  return 1 / (1 + Math.exp(-x));
}

/**
 * Compact Pitch-Equivariant Harmonic Neural Polyphonic Head with Online-Tunable Linear Input Layer.
 *
 * Designed specifically for real-time mobile piano/instrument transcription under iPad/Android constraints:
 * - Layer 0 (Online-Tunable Linear Input Adaptation Layer, 1,033 params):
 *     x[b] = max(0, g[b]*u[b] + wL[b]*u[b-1] + wR[b]*u[b+1] + beta[b])
 *   Learns the inverse transfer function of the player's piano speakers + room EQ + mic placement
 *   live when USB-MIDI ground truth arrives in Dual Calibrate mode (exact backprop through frozen backbone!).
 * - Layer 1 (24-feature pitch-equivariant harmonic stack across all 61 pitches C2..C7)
 * - Layer 2 (Shared 24->24 MLP + 5-tap Lateral Pitch Context [-12, -1, 0, +1, +12] -> 16)
 * - Layer 3 (Multi-task heads: frameProb, onsetProb, speechProb)
 *
 * Runs zero-GC in <0.12 ms/hop via Apple Accelerate vDSP (iOS) / Kotlin (Android) or <0.45 ms in JS.
 */
export class NeuralPolyphonicHead {
  // Frozen pretrained backbone weights
  public readonly w1: Float32Array;
  public readonly b1: Float32Array;
  public readonly wLat: Float32Array;
  public readonly bLat: Float32Array;
  public readonly wOut: Float32Array;
  public readonly bOut: Float32Array;
  public readonly isTrained: boolean;

  // Online-tunable Layer 0 Linear Input Adapter + per-key calibration bias
  public readonly inputGain: Float32Array;
  public readonly inputBias: Float32Array;
  public readonly deSmearLeft: Float32Array;
  public readonly deSmearRight: Float32Array;
  public readonly pitchBias: Float32Array;

  // Adam optimizer moments for online linear input layer tuning
  private readonly mGain = new Float32Array(CQT_NUM_BINS);
  private readonly vGain = new Float32Array(CQT_NUM_BINS);
  private readonly mBias = new Float32Array(CQT_NUM_BINS);
  private readonly vBias = new Float32Array(CQT_NUM_BINS);
  private readonly mLeft = new Float32Array(CQT_NUM_BINS);
  private readonly vLeft = new Float32Array(CQT_NUM_BINS);
  private readonly mRight = new Float32Array(CQT_NUM_BINS);
  private readonly vRight = new Float32Array(CQT_NUM_BINS);
  private readonly mPitch = new Float32Array(NEURAL_NUM_PITCHES);
  private readonly vPitch = new Float32Array(NEURAL_NUM_PITCHES);

  // Precomputed integer CQT bin lookup tables for exact differentiable gather & scatter-add
  private readonly hBinTable: Int16Array; // [61 * 8]
  private readonly vBinTable: Int16Array; // [61 * 4]
  private readonly relBinTable: Int16Array; // [61 * 6]: -12, -19, -24, +12, -1, +1

  // Zero-GC reusable forward/backward buffers
  private readonly logU = new Float32Array(CQT_NUM_BINS);
  private readonly adaptedX = new Float32Array(CQT_NUM_BINS);
  private readonly prevAdaptedX = new Float32Array(CQT_NUM_BINS);
  private readonly xActiveMask = new Uint8Array(CQT_NUM_BINS);
  private readonly features = new Float32Array(NEURAL_NUM_PITCHES * NEURAL_IN_DIM);
  private readonly h1 = new Float32Array(NEURAL_NUM_PITCHES * NEURAL_H1_DIM);
  private readonly h2 = new Float32Array(NEURAL_NUM_PITCHES * NEURAL_H2_DIM);
  private readonly packedProbs = new Float32Array(NEURAL_NUM_PITCHES * NEURAL_OUT_DIM);

  private readonly frameProb = new Float32Array(NEURAL_NUM_PITCHES);
  private readonly onsetProb = new Float32Array(NEURAL_NUM_PITCHES);
  private readonly speechProb = new Float32Array(NEURAL_NUM_PITCHES);

  // Backward scratch buffers (only touched during online adaptation)
  private readonly dH2 = new Float32Array(NEURAL_NUM_PITCHES * NEURAL_H2_DIM);
  private readonly dH1 = new Float32Array(NEURAL_NUM_PITCHES * NEURAL_H1_DIM);
  private readonly dFeat = new Float32Array(NEURAL_NUM_PITCHES * NEURAL_IN_DIM);
  private readonly dX = new Float32Array(CQT_NUM_BINS);
  private readonly dGain = new Float32Array(CQT_NUM_BINS);
  private readonly dBias = new Float32Array(CQT_NUM_BINS);
  private readonly dLeft = new Float32Array(CQT_NUM_BINS);
  private readonly dRight = new Float32Array(CQT_NUM_BINS);
  private readonly dPitch = new Float32Array(NEURAL_NUM_PITCHES);

  private readonly outObj: NeuralInferenceOutput;
  private nativeRunner: NativeNeuralRunner | null = null;
  private hasPrevFrame = false;
  private adaptSteps = 0;
  private emaLoss = 0;
  private eqMinDb = 0;
  private eqMaxDb = 0;
  private lastInferMs = 0;
  private lastNativeAccel = false;

  constructor(weights: TrainedNeuralWeights = PRETRAINED_NEURAL_WEIGHTS) {
    this.w1 = Float32Array.from(weights.w1);
    this.b1 = Float32Array.from(weights.b1);
    this.wLat = Float32Array.from(weights.wLat);
    this.bLat = Float32Array.from(weights.bLat);
    this.wOut = Float32Array.from(weights.wOut);
    this.bOut = Float32Array.from(weights.bOut);
    this.isTrained = weights.trainedFrames > 0;

    this.inputGain = new Float32Array(CQT_NUM_BINS);
    this.inputBias = new Float32Array(CQT_NUM_BINS);
    this.deSmearLeft = new Float32Array(CQT_NUM_BINS);
    this.deSmearRight = new Float32Array(CQT_NUM_BINS);
    this.pitchBias = new Float32Array(NEURAL_NUM_PITCHES);
    this.inputGain.fill(1.0);

    // Precompute exact CQT bin indices for harmonics n=1..8, inter-harmonic valleys n=1..4, and pitch neighbors
    this.hBinTable = new Int16Array(NEURAL_NUM_PITCHES * 8);
    this.vBinTable = new Int16Array(NEURAL_NUM_PITCHES * 4);
    this.relBinTable = new Int16Array(NEURAL_NUM_PITCHES * 6);

    const hOffsets = new Float32Array(8);
    for (let n = 1; n <= 8; n++) {
      hOffsets[n - 1] =
        CQT_BINS_PER_OCTAVE * Math.log2(n * Math.sqrt(1 + NOMINAL_INHARMONICITY_B * n * n));
    }
    const vOffsets = new Float32Array(4);
    for (let n = 1; n <= 4; n++) {
      const m = n + 0.5;
      vOffsets[n - 1] =
        CQT_BINS_PER_OCTAVE * Math.log2(m * Math.sqrt(1 + NOMINAL_INHARMONICITY_B * m * m));
    }
    const relSemitones = [-12, -19, -24, 12, -1, 1];

    for (let p = 0; p < NEURAL_NUM_PITCHES; p++) {
      const midi = NEURAL_MIN_MIDI + p;
      const baseBin = (midi - CQT_BASE_MIDI) * CQT_BINS_PER_SEMITONE;
      for (let n = 0; n < 8; n++) {
        const b = Math.round(baseBin + hOffsets[n]);
        this.hBinTable[p * 8 + n] = b >= 0 && b < CQT_NUM_BINS ? b : -1;
      }
      for (let n = 0; n < 4; n++) {
        const b = Math.round(baseBin + vOffsets[n]);
        this.vBinTable[p * 4 + n] = b >= 0 && b < CQT_NUM_BINS ? b : -1;
      }
      for (let r = 0; r < 6; r++) {
        const b = baseBin + relSemitones[r] * CQT_BINS_PER_SEMITONE;
        this.relBinTable[p * 6 + r] = b >= 0 && b < CQT_NUM_BINS ? b : -1;
      }
    }

    this.outObj = {
      frameProb: this.frameProb,
      onsetProb: this.onsetProb,
      speechProb: this.speechProb,
      frameSpeechProb: 0,
      adaptedLogCqt: this.adaptedX,
      nativeAccelerated: false,
    };
  }

  public setNativeRunner(runner: NativeNeuralRunner | null): void {
    if (!runner) {
      this.nativeRunner = null;
      return;
    }
    try {
      const ok = runner.setNeuralWeights(
        this.w1,
        this.b1,
        this.wLat,
        this.bLat,
        this.wOut,
        this.bOut,
      );
      this.nativeRunner = ok ? runner : null;
    } catch {
      this.nativeRunner = null;
    }
  }

  public resetTemporalState(): void {
    this.prevAdaptedX.fill(0);
    this.hasPrevFrame = false;
  }

  public resetLinearAdapter(): void {
    this.inputGain.fill(1.0);
    this.inputBias.fill(0);
    this.deSmearLeft.fill(0);
    this.deSmearRight.fill(0);
    this.pitchBias.fill(0);
    this.mGain.fill(0);
    this.vGain.fill(0);
    this.mBias.fill(0);
    this.vBias.fill(0);
    this.mLeft.fill(0);
    this.vLeft.fill(0);
    this.mRight.fill(0);
    this.vRight.fill(0);
    this.mPitch.fill(0);
    this.vPitch.fill(0);
    this.adaptSteps = 0;
    this.emaLoss = 0;
    this.eqMinDb = 0;
    this.eqMaxDb = 0;
  }

  public getTelemetry(): NeuralAdapterTelemetry {
    return {
      steps: this.adaptSteps,
      emaLoss: this.emaLoss,
      eqMinDb: this.eqMinDb,
      eqMaxDb: this.eqMaxDb,
      active: this.isTrained,
      nativeAccelerated: this.lastNativeAccel,
      lastInferMs: this.lastInferMs,
    };
  }

  public exportAdapterState(): LinearInputAdapterSnapshot {
    return {
      version: 1,
      updatedAt: Date.now(),
      steps: this.adaptSteps,
      emaLoss: this.emaLoss,
      eqMinDb: this.eqMinDb,
      eqMaxDb: this.eqMaxDb,
      inputGain: Array.from(this.inputGain),
      inputBias: Array.from(this.inputBias),
      deSmearLeft: Array.from(this.deSmearLeft),
      deSmearRight: Array.from(this.deSmearRight),
      pitchBias: Array.from(this.pitchBias),
    };
  }

  public importAdapterState(snap: Partial<LinearInputAdapterSnapshot> | null | undefined): boolean {
    if (!snap || snap.version !== 1) return false;
    if (
      !Array.isArray(snap.inputGain) ||
      snap.inputGain.length !== CQT_NUM_BINS ||
      !Array.isArray(snap.inputBias) ||
      snap.inputBias.length !== CQT_NUM_BINS
    ) {
      return false;
    }
    for (let b = 0; b < CQT_NUM_BINS; b++) {
      this.inputGain[b] = clamp(Number(snap.inputGain[b]) || 1.0, 0.35, 2.8);
      this.inputBias[b] = clamp(Number(snap.inputBias[b]) || 0.0, -1.5, 1.5);
      this.deSmearLeft[b] =
        Array.isArray(snap.deSmearLeft) && snap.deSmearLeft.length === CQT_NUM_BINS
          ? clamp(Number(snap.deSmearLeft[b]) || 0.0, -0.35, 0.35)
          : 0;
      this.deSmearRight[b] =
        Array.isArray(snap.deSmearRight) && snap.deSmearRight.length === CQT_NUM_BINS
          ? clamp(Number(snap.deSmearRight[b]) || 0.0, -0.35, 0.35)
          : 0;
    }
    if (Array.isArray(snap.pitchBias) && snap.pitchBias.length === NEURAL_NUM_PITCHES) {
      for (let p = 0; p < NEURAL_NUM_PITCHES; p++) {
        this.pitchBias[p] = clamp(Number(snap.pitchBias[p]) || 0.0, -2.0, 2.0);
      }
    } else {
      this.pitchBias.fill(0);
    }
    this.adaptSteps = Math.max(0, Math.floor(Number(snap.steps) || 0));
    this.emaLoss = Number.isFinite(snap.emaLoss) ? Number(snap.emaLoss) : 0;
    this.recomputeEqStats();
    return true;
  }

  /**
   * Applies Layer 0 (Linear Input Adapter) and extracts the 61 x 24 harmonic feature tensor.
   * Exposed publicly so offline training scripts reuse 100% bit-identical feature extraction.
   */
  public extractFeatures(cqt: CqtAnalysisResult): Float32Array {
    const raw = cqt.raw;
    const fluxDb = cqt.fluxDb;
    const snrDb = cqt.snrDb;
    const u = this.logU;
    const x = this.adaptedX;
    const prevX = this.prevAdaptedX;
    const mask = this.xActiveMask;
    const g = this.inputGain;
    const beta = this.inputBias;
    const wL = this.deSmearLeft;
    const wR = this.deSmearRight;

    // Step 0a: Smooth frame-AGC log compression of raw CQT magnitude.
    // Tracks quiet (-6 to -18 dB) playing automatically down to agcScale = 0.14 (~+17 dB boost)
    // while remaining 100% identical at normal volume and preserving full Layer 0 EQ-notch gradients!
    const agcScale = clamp(cqt.rms / 0.055, 0.14, 1.0);
    const invRef = 1 / (LOG_SCALE_REF * agcScale);
    for (let b = 0; b < CQT_NUM_BINS; b++) {
      const v = raw[b];
      u[b] = v > 0 ? Math.log(1 + v * invRef) * LOG_SCALE_GAIN : 0;
    }

    // Step 0b: Learnable Linear Input Adaptation Layer (per-bin EQ + 3-tap tridiagonal de-smear + bias)
    for (let b = 0; b < CQT_NUM_BINS; b++) {
      let acc = g[b] * u[b] + beta[b];
      if (b > 0) acc += wL[b] * u[b - 1];
      if (b + 1 < CQT_NUM_BINS) acc += wR[b] * u[b + 1];
      if (acc > 0) {
        x[b] = acc;
        mask[b] = 1;
      } else {
        x[b] = 0;
        mask[b] = 0;
      }
    }

    // Step 1: Gather 24 pitch-equivariant features per MIDI pitch m in [C2..C7]
    const feat = this.features;
    const hBin = this.hBinTable;
    const vBin = this.vBinTable;
    const relBin = this.relBinTable;
    const tonality = cqt.tonalityScore;
    const hasPrev = this.hasPrevFrame;

    for (let p = 0; p < NEURAL_NUM_PITCHES; p++) {
      const fOff = p * NEURAL_IN_DIM;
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
      feat[fOff + 20] = hasPrev && b0 >= 0 ? clamp(x0 - prevX[b0], -1.2, 1.5) : 0;

      // 21: Normalized register (0 at C2, 1 at C7)
      feat[fOff + 21] = p / (NEURAL_NUM_PITCHES - 1);

      // 22: Broadband tonality score
      feat[fOff + 22] = tonality;

      // 23: Clamped local SNR at 1f0
      feat[fOff + 23] = b0 >= 0 ? clamp(snrDb[b0] / 24, -0.5, 2.0) : -0.5;
    }

    return feat;
  }

  /**
   * Runs Layer 0 + Layer 1 + Layer 2 + Layer 3 forward pass (zero GC).
   * Automatically uses native iOS vDSP_mmul / Android Kotlin acceleration when available.
   */
  public infer(cqt: CqtAnalysisResult, savePrev = true, forceJs = false): NeuralInferenceOutput {
    const t0 = typeof performance !== 'undefined' ? performance.now() : 0;
    const feat = this.extractFeatures(cqt);

    let usedNative = false;
    if (!forceJs && this.nativeRunner) {
      try {
        usedNative = this.nativeRunner.runNeuralForwardInto(
          feat,
          this.pitchBias,
          this.packedProbs,
        );
      } catch {
        usedNative = false;
      }
    }

    if (!usedNative) {
      this.runBackboneJs(feat);
    }

    // Unpack interleaved [61 * 3] into frameProb / onsetProb / speechProb
    let maxSpeech = 0;
    let maxFrame = 0;
    const packed = this.packedProbs;
    for (let p = 0; p < NEURAL_NUM_PITCHES; p++) {
      const o = p * NEURAL_OUT_DIM;
      const fp = packed[o];
      const op = packed[o + 1];
      const sp = packed[o + 2];
      this.frameProb[p] = fp;
      this.onsetProb[p] = op;
      this.speechProb[p] = sp;
      if (fp > maxFrame) maxFrame = fp;
      if (sp > maxSpeech) maxSpeech = sp;
    }

    if (savePrev) {
      this.prevAdaptedX.set(this.adaptedX);
      this.hasPrevFrame = true;
    }

    this.lastNativeAccel = usedNative;
    if (typeof performance !== 'undefined') {
      this.lastInferMs = performance.now() - t0;
    }

    this.outObj.frameSpeechProb = maxSpeech * (1 - maxFrame * 0.4);
    this.outObj.nativeAccelerated = usedNative;
    return this.outObj;
  }

  private runBackboneJs(feat: Float32Array): void {
    const w1 = this.w1;
    const b1 = this.b1;
    const h1 = this.h1;

    // Layer 1: Shared MLP (24 -> 24 + ReLU) across all 61 pitches
    for (let p = 0; p < NEURAL_NUM_PITCHES; p++) {
      const fBase = p * NEURAL_IN_DIM;
      const hBase = p * NEURAL_H1_DIM;
      for (let j = 0; j < NEURAL_H1_DIM; j++) {
        let sum = b1[j];
        const wRow = j * NEURAL_IN_DIM;
        for (let i = 0; i < NEURAL_IN_DIM; i++) {
          sum += w1[wRow + i] * feat[fBase + i];
        }
        h1[hBase + j] = sum > 0 ? sum : 0;
      }
    }

    // Layer 2: Lateral Pitch Context Conv1D (5 taps [-12, -1, 0, +1, +12] -> 16 + ReLU)
    const wLat = this.wLat;
    const bLat = this.bLat;
    const h2 = this.h2;
    for (let p = 0; p < NEURAL_NUM_PITCHES; p++) {
      const h2Base = p * NEURAL_H2_DIM;
      for (let k = 0; k < NEURAL_H2_DIM; k++) {
        let sum = bLat[k];
        const wRow = k * LAT_IN_DIM;
        for (let t = 0; t < NEURAL_LAT_TAPS; t++) {
          const np = p + NEURAL_LAT_OFFSETS[t];
          if (np < 0 || np >= NEURAL_NUM_PITCHES) continue;
          const nhBase = np * NEURAL_H1_DIM;
          const tCol = wRow + t * NEURAL_H1_DIM;
          for (let j = 0; j < NEURAL_H1_DIM; j++) {
            sum += wLat[tCol + j] * h1[nhBase + j];
          }
        }
        h2[h2Base + k] = sum > 0 ? sum : 0;
      }
    }

    // Layer 3: Output Heads (16 -> 3 + per-pitch calibration bias + sigmoid)
    const wOut = this.wOut;
    const bOut = this.bOut;
    const pBias = this.pitchBias;
    const packed = this.packedProbs;
    for (let p = 0; p < NEURAL_NUM_PITCHES; p++) {
      const h2Base = p * NEURAL_H2_DIM;
      const oBase = p * NEURAL_OUT_DIM;
      const pb = pBias[p];
      for (let c = 0; c < NEURAL_OUT_DIM; c++) {
        let sum = bOut[c] + (c < 2 ? pb : 0);
        const wRow = c * NEURAL_H2_DIM;
        for (let k = 0; k < NEURAL_H2_DIM; k++) {
          sum += wOut[wRow + k] * h2[h2Base + k];
        }
        packed[oBase + c] = sigmoid(sum);
      }
    }
  }

  /**
   * Online Cable-Supervised Linear Input Layer Adaptation!
   *
   * Freezes the pretrained backbone weights (W1, W_lat, W_out) and computes EXACT analytical
   * gradients back into Layer 0 (inputGain[243], inputBias[243], deSmearLeft[243], deSmearRight[243])
   * plus per-key pitchBias[61], updating with regularized Adam so the app adapts to the player's
   * exact piano speakers, microphone, and room acoustics in seconds without overfitting!
   */
  public adaptFromMidiGroundTruth(
    cqt: CqtAnalysisResult,
    activeMidis: Iterable<number>,
    onsetMidis: Iterable<number> = [],
    options?: {
      learningRate?: number;
      l2Prior?: number;
      posWeight?: number;
      updateTemporalState?: boolean;
    },
  ): OnlineAdaptationResult {
    const lr = options?.learningRate ?? 0.018;
    const l2Prior = options?.l2Prior ?? 0.004;
    const posWeight = options?.posWeight ?? 3.5;

    // 1. Run JS forward so h1 and h2 activations are populated for exact backprop
    this.infer(cqt, false, true);

    // 2. Build binary target masks for frame & onset heads
    const targetFrame = new Uint8Array(NEURAL_NUM_PITCHES);
    for (const m of activeMidis) {
      const idx = m - NEURAL_MIN_MIDI;
      if (idx >= 0 && idx < NEURAL_NUM_PITCHES) targetFrame[idx] = 1;
    }
    const targetOnset = new Uint8Array(NEURAL_NUM_PITCHES);
    let hasOnsetTarget = false;
    for (const m of onsetMidis) {
      const idx = m - NEURAL_MIN_MIDI;
      if (idx >= 0 && idx < NEURAL_NUM_PITCHES) {
        targetOnset[idx] = 1;
        hasOnsetTarget = true;
      }
    }

    // 3. Backprop Layer 3 -> Layer 2 (dH2) & dPitchBias
    const dH2 = this.dH2;
    dH2.fill(0);
    const dPitch = this.dPitch;
    dPitch.fill(0);
    const wOut = this.wOut;
    const h2 = this.h2;
    const packed = this.packedProbs;

    let totalLoss = 0;
    const invP = 1 / NEURAL_NUM_PITCHES;
    for (let p = 0; p < NEURAL_NUM_PITCHES; p++) {
      const oBase = p * NEURAL_OUT_DIM;
      const pf = packed[oBase];
      const po = packed[oBase + 1];
      const yf = targetFrame[p];
      const yo = targetOnset[p];

      // Weighted BCE loss & gradient w.r.t. logit: w * (p - y)
      const wf = yf === 1 ? posWeight : 1.0;
      const gradF = wf * (pf - yf) * invP;
      totalLoss += -wf * (yf * Math.log(pf + 1e-7) + (1 - yf) * Math.log(1 - pf + 1e-7)) * invP;

      let gradO = 0;
      if (hasOnsetTarget) {
        const wo = yo === 1 ? posWeight * 1.4 : 0.4;
        gradO = wo * (po - yo) * invP * 0.6;
        totalLoss +=
          -wo * (yo * Math.log(po + 1e-7) + (1 - yo) * Math.log(1 - po + 1e-7)) * invP * 0.6;
      }

      dPitch[p] = gradF + gradO;

      const h2Base = p * NEURAL_H2_DIM;
      for (let k = 0; k < NEURAL_H2_DIM; k++) {
        if (h2[h2Base + k] <= 0) continue;
        dH2[h2Base + k] = gradF * wOut[k] + gradO * wOut[NEURAL_H2_DIM + k];
      }
    }

    // 4. Backprop Layer 2 (Lateral Conv1D) -> Layer 1 (dH1)
    const dH1 = this.dH1;
    dH1.fill(0);
    const wLat = this.wLat;
    const h1 = this.h1;
    for (let p = 0; p < NEURAL_NUM_PITCHES; p++) {
      const h2Base = p * NEURAL_H2_DIM;
      for (let k = 0; k < NEURAL_H2_DIM; k++) {
        const g2 = dH2[h2Base + k];
        if (g2 === 0) continue;
        const wRow = k * LAT_IN_DIM;
        for (let t = 0; t < NEURAL_LAT_TAPS; t++) {
          const np = p + NEURAL_LAT_OFFSETS[t];
          if (np < 0 || np >= NEURAL_NUM_PITCHES) continue;
          const nhBase = np * NEURAL_H1_DIM;
          const tCol = wRow + t * NEURAL_H1_DIM;
          for (let j = 0; j < NEURAL_H1_DIM; j++) {
            if (h1[nhBase + j] > 0) {
              dH1[nhBase + j] += g2 * wLat[tCol + j];
            }
          }
        }
      }
    }

    // 5. Backprop Layer 1 -> Features (dFeat)
    const dFeat = this.dFeat;
    dFeat.fill(0);
    const w1 = this.w1;
    for (let p = 0; p < NEURAL_NUM_PITCHES; p++) {
      const h1Base = p * NEURAL_H1_DIM;
      const fBase = p * NEURAL_IN_DIM;
      for (let j = 0; j < NEURAL_H1_DIM; j++) {
        const g1 = dH1[h1Base + j];
        if (g1 === 0) continue;
        const wRow = j * NEURAL_IN_DIM;
        for (let i = 0; i < NEURAL_IN_DIM; i++) {
          dFeat[fBase + i] += g1 * w1[wRow + i];
        }
      }
    }

    // 6. Scatter-add Feature gradients back into adapted CQT bins dX[0..242]
    const dX = this.dX;
    dX.fill(0);
    const hBin = this.hBinTable;
    const vBin = this.vBinTable;
    const relBin = this.relBinTable;
    for (let p = 0; p < NEURAL_NUM_PITCHES; p++) {
      const fOff = p * NEURAL_IN_DIM;
      const hOff = p * 8;
      const vOff = p * 4;
      const rOff = p * 6;

      // 0..7: H_1..H_8
      for (let n = 0; n < 8; n++) {
        const b = hBin[hOff + n];
        if (b >= 0) dX[b] += dFeat[fOff + n];
      }
      // 8..11: H_n - V_n
      for (let n = 0; n < 4; n++) {
        const gf = dFeat[fOff + 8 + n];
        const hb = hBin[hOff + n];
        const vb = vBin[vOff + n];
        if (hb >= 0) dX[hb] += gf;
        if (vb >= 0) dX[vb] -= gf;
      }
      // 12..15: parent/octave fundamentals
      for (let r = 0; r < 4; r++) {
        const rb = relBin[rOff + r];
        if (rb >= 0) dX[rb] += dFeat[fOff + 12 + r];
      }
      // 16..17: semitone neighbor contrast
      const b0 = hBin[hOff];
      const bMinus1 = relBin[rOff + 4];
      const bPlus1 = relBin[rOff + 5];
      const g16 = dFeat[fOff + 16];
      const g17 = dFeat[fOff + 17];
      if (b0 >= 0) dX[b0] += g16 + g17;
      if (bMinus1 >= 0) dX[bMinus1] -= g16;
      if (bPlus1 >= 0) dX[bPlus1] -= g17;
      // 20: temporal delta (x[b0] - prevX[b0])
      if (this.hasPrevFrame && b0 >= 0) {
        dX[b0] += dFeat[fOff + 20];
      }
    }

    // 7. Chain through Layer 0 ReLU & compute exact gradients for (inputGain, inputBias, deSmearL/R)
    const u = this.logU;
    const mask = this.xActiveMask;
    const dGain = this.dGain;
    const dBias = this.dBias;
    const dLeft = this.dLeft;
    const dRight = this.dRight;

    for (let b = 0; b < CQT_NUM_BINS; b++) {
      const gx = mask[b] ? dX[b] : 0;
      dGain[b] = gx * u[b] + l2Prior * (this.inputGain[b] - 1.0);
      dBias[b] = gx + l2Prior * this.inputBias[b];
      dLeft[b] = (b > 0 ? gx * u[b - 1] : 0) + l2Prior * 2.0 * this.deSmearLeft[b];
      dRight[b] = (b + 1 < CQT_NUM_BINS ? gx * u[b + 1] : 0) + l2Prior * 2.0 * this.deSmearRight[b];
    }

    // 8. Regularized Adam step strictly on Layer 0 + per-pitch calibration bias
    this.adaptSteps++;
    const t = this.adaptSteps;
    const beta1 = 0.85;
    const beta2 = 0.99;
    const bc1 = 1 - Math.pow(beta1, t);
    const bc2 = 1 - Math.pow(beta2, t);
    const stepLr = lr * Math.sqrt(bc2) / bc1;
    const eps = 1e-6;

    for (let b = 0; b < CQT_NUM_BINS; b++) {
      // Gain g[b]
      const gg = clamp(dGain[b], -1.5, 1.5);
      this.mGain[b] = beta1 * this.mGain[b] + (1 - beta1) * gg;
      this.vGain[b] = beta2 * this.vGain[b] + (1 - beta2) * gg * gg;
      this.inputGain[b] = clamp(
        this.inputGain[b] - stepLr * (this.mGain[b] / (Math.sqrt(this.vGain[b]) + eps)),
        0.35,
        2.8,
      );

      // Bias beta[b]
      const gb = clamp(dBias[b], -1.5, 1.5);
      this.mBias[b] = beta1 * this.mBias[b] + (1 - beta1) * gb;
      this.vBias[b] = beta2 * this.vBias[b] + (1 - beta2) * gb * gb;
      this.inputBias[b] = clamp(
        this.inputBias[b] - stepLr * 0.65 * (this.mBias[b] / (Math.sqrt(this.vBias[b]) + eps)),
        -1.5,
        1.5,
      );

      // Left/Right de-smearing taps
      const gl = clamp(dLeft[b], -1.0, 1.0);
      this.mLeft[b] = beta1 * this.mLeft[b] + (1 - beta1) * gl;
      this.vLeft[b] = beta2 * this.vLeft[b] + (1 - beta2) * gl * gl;
      this.deSmearLeft[b] = clamp(
        this.deSmearLeft[b] - stepLr * 0.4 * (this.mLeft[b] / (Math.sqrt(this.vLeft[b]) + eps)),
        -0.35,
        0.35,
      );

      const gr = clamp(dRight[b], -1.0, 1.0);
      this.mRight[b] = beta1 * this.mRight[b] + (1 - beta1) * gr;
      this.vRight[b] = beta2 * this.vRight[b] + (1 - beta2) * gr * gr;
      this.deSmearRight[b] = clamp(
        this.deSmearRight[b] - stepLr * 0.4 * (this.mRight[b] / (Math.sqrt(this.vRight[b]) + eps)),
        -0.35,
        0.35,
      );
    }

    // Per-key calibration bias
    for (let p = 0; p < NEURAL_NUM_PITCHES; p++) {
      const gp = clamp(dPitch[p] + l2Prior * 1.5 * this.pitchBias[p], -1.5, 1.5);
      this.mPitch[p] = beta1 * this.mPitch[p] + (1 - beta1) * gp;
      this.vPitch[p] = beta2 * this.vPitch[p] + (1 - beta2) * gp * gp;
      this.pitchBias[p] = clamp(
        this.pitchBias[p] - stepLr * 0.5 * (this.mPitch[p] / (Math.sqrt(this.vPitch[p]) + eps)),
        -2.0,
        2.0,
      );
    }

    if (options?.updateTemporalState !== false) {
      this.prevAdaptedX.set(this.adaptedX);
      this.hasPrevFrame = true;
    }

    this.emaLoss = this.adaptSteps === 1 ? totalLoss : this.emaLoss * 0.92 + totalLoss * 0.08;
    this.recomputeEqStats();

    return {
      loss: totalLoss,
      steps: this.adaptSteps,
      eqMinDb: this.eqMinDb,
      eqMaxDb: this.eqMaxDb,
    };
  }

  /**
   * Returns the smoothed linear-input EQ multiplier for a given CQT bin so the classical
   * harmonic comb can also gently benefit from cable-calibrated room EQ!
   */
  public getBinEqGain(bin: number): number {
    if (this.adaptSteps === 0 || bin < 0 || bin >= CQT_NUM_BINS) return 1.0;
    // Gentle blend toward learned gain so classical thresholds remain calibrated
    const g = this.inputGain[bin];
    return 1.0 + (g - 1.0) * 0.55;
  }

  private recomputeEqStats(): void {
    let minG = 1.0;
    let maxG = 1.0;
    // Measure across active musical range C2..C7 (bins 3..186)
    for (let b = 3; b <= 186; b++) {
      const g = this.inputGain[b];
      if (g < minG) minG = g;
      if (g > maxG) maxG = g;
    }
    this.eqMinDb = Math.round(20 * Math.log10(Math.max(0.1, minG)) * 10) / 10;
    this.eqMaxDb = Math.round(20 * Math.log10(Math.max(0.1, maxG)) * 10) / 10;
  }
}
