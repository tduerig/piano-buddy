import {
  CQT_NUM_BINS,
  CqtAnalysisResult,
} from './logFreqCqt';
import {
  buildNeuralBinTables,
  createNeuralFeatureBuffers,
  extractNeuralFeaturesInto,
  NeuralBinTables,
  NeuralFeatureBuffers,
} from './neuralFeatures';
import {
  NEURAL_GRU_DIM,
  NEURAL_H1_DIM,
  NEURAL_H2_DIM,
  NEURAL_H3_DIM,
  NEURAL_IN_DIM,
  NEURAL_LAT_OFFSETS,
  NEURAL_LAT_TAPS,
  NEURAL_MIN_MIDI,
  NEURAL_NUM_PITCHES,
  NEURAL_OUT_DIM,
  NEURAL_POST_OFFSETS,
  NEURAL_POST_TAPS,
  PRETRAINED_NEURAL_WEIGHTS,
  TrainedNeuralWeights,
} from './neuralWeights';

const LAT_IN_DIM = NEURAL_LAT_TAPS * NEURAL_H1_DIM; // 9 * 32 = 288
const POST_IN_DIM = NEURAL_POST_TAPS * NEURAL_GRU_DIM; // 6 * 32 = 192

export interface NativeNeuralRunner {
  setTier1NeuralWeights?: (packedWeights: Float32Array) => boolean;
  runTier1NeuralForwardInto?: (
    features: Float32Array,
    gruStateInOut: Float32Array,
    pitchBias: Float32Array,
    outProbs: Float32Array,
  ) => boolean;
}

export interface LinearInputAdapterSnapshot {
  version: number;
  modelVersion?: string;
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

function sigmoid(x: number): number {
  if (x > 16) return 1 - 1e-7;
  if (x < -16) return 1e-7;
  return 1 / (1 + Math.exp(-x));
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Piano Remora Tier 1 Causal Temporal Polyphonic Neural Transcriber (remora-tier1-v2.0)
 * with Online-Tunable Layer 0 Linear Input Adapter.
 *
 * Pipeline per hop (0 ms lookahead, strictly causal streaming, zero GC):
 *   Layer 0: Online-tunable per-bin EQ gain/bias + 3-tap tridiagonal de-smear (243 CQT bins) + smooth frame-AGC
 *   Layer 1: Shared per-pitch Harmonic Encoder (28 -> 32 + ReLU)
 *   Layer 2: 9-tap Harmonic Lateral Conv1D [-24,-19,-12,-2,-1,0,+1,+2,+12] (288 -> 32) + Residual + ReLU
 *   Layer 3: Causal per-pitch GRU (32 -> 32) tracking attack/decay/beating/glide envelopes across time
 *   Layer 4: 6-tap Post-GRU Cross-Pitch Context [-19,-12,-1,0,+1,+12] (192 -> 24 + ReLU)
 *   Layer 5: Multi-Task Output Head (24 -> 3) -> [frameProb, onsetProb, speechProb] + pitchBias
 */
export class NeuralPolyphonicHead {
  // Frozen pretrained Tier 1 backbone weights
  private readonly w1: Float32Array;
  private readonly b1: Float32Array;
  private readonly wLat: Float32Array;
  private readonly bLat: Float32Array;
  private readonly wGruX: Float32Array;
  private readonly bGruX: Float32Array;
  private readonly wGruH: Float32Array;
  private readonly bGruH: Float32Array;
  private readonly wPost: Float32Array;
  private readonly bPost: Float32Array;
  private readonly wOut: Float32Array;
  private readonly bOut: Float32Array;
  public readonly weightsVersion: string;
  public readonly isTrained: boolean;

  // Learnable Layer 0 Linear Input Adaptation Parameters (243 CQT bins + 61 pitch biases)
  public readonly inputGain = new Float32Array(CQT_NUM_BINS);
  public readonly inputBias = new Float32Array(CQT_NUM_BINS);
  public readonly deSmearLeft = new Float32Array(CQT_NUM_BINS);
  public readonly deSmearRight = new Float32Array(CQT_NUM_BINS);
  public readonly pitchBias = new Float32Array(NEURAL_NUM_PITCHES);

  // Adam optimizer moments strictly for Layer 0 + pitchBias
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

  private adaptSteps = 0;
  private emaLoss = 0;
  private eqMinDb = 0;
  private eqMaxDb = 0;
  private lastInferMs = 0;
  private lastNativeAccel = false;

  // Shared feature extraction tables & zero-GC scratch buffers
  private readonly tables: NeuralBinTables = buildNeuralBinTables();
  private readonly featBufs: NeuralFeatureBuffers = createNeuralFeatureBuffers();
  private hasPrevFrame = false;

  // Forward activations & recurrent GRU state (zero GC)
  private readonly h1 = new Float32Array(NEURAL_NUM_PITCHES * NEURAL_H1_DIM);
  private readonly h2 = new Float32Array(NEURAL_NUM_PITCHES * NEURAL_H2_DIM);
  private readonly gruH = new Float32Array(NEURAL_NUM_PITCHES * NEURAL_GRU_DIM);
  private readonly gruHPrev = new Float32Array(NEURAL_NUM_PITCHES * NEURAL_GRU_DIM);
  // Cached GRU gate values from current frame for exact 1-step online backprop into Layer 0
  private readonly gruR = new Float32Array(NEURAL_NUM_PITCHES * NEURAL_GRU_DIM);
  private readonly gruZ = new Float32Array(NEURAL_NUM_PITCHES * NEURAL_GRU_DIM);
  private readonly gruN = new Float32Array(NEURAL_NUM_PITCHES * NEURAL_GRU_DIM);
  private readonly gruNh = new Float32Array(NEURAL_NUM_PITCHES * NEURAL_GRU_DIM);
  private readonly h3 = new Float32Array(NEURAL_NUM_PITCHES * NEURAL_H3_DIM);
  private readonly packedProbs = new Float32Array(NEURAL_NUM_PITCHES * NEURAL_OUT_DIM);

  private readonly frameProb = new Float32Array(NEURAL_NUM_PITCHES);
  private readonly onsetProb = new Float32Array(NEURAL_NUM_PITCHES);
  private readonly speechProb = new Float32Array(NEURAL_NUM_PITCHES);
  private readonly outObj: NeuralInferenceOutput;

  // Backprop scratch buffers for online Layer 0 tuning (zero GC)
  private readonly dH3 = new Float32Array(NEURAL_NUM_PITCHES * NEURAL_H3_DIM);
  private readonly dGruOut = new Float32Array(NEURAL_NUM_PITCHES * NEURAL_GRU_DIM);
  private readonly dH2 = new Float32Array(NEURAL_NUM_PITCHES * NEURAL_H2_DIM);
  private readonly dH1 = new Float32Array(NEURAL_NUM_PITCHES * NEURAL_H1_DIM);
  private readonly dFeat = new Float32Array(NEURAL_NUM_PITCHES * NEURAL_IN_DIM);
  private readonly dX = new Float32Array(CQT_NUM_BINS);
  private readonly dGain = new Float32Array(CQT_NUM_BINS);
  private readonly dBias = new Float32Array(CQT_NUM_BINS);
  private readonly dLeft = new Float32Array(CQT_NUM_BINS);
  private readonly dRight = new Float32Array(CQT_NUM_BINS);
  private readonly dPitch = new Float32Array(NEURAL_NUM_PITCHES);

  private nativeRunner: NativeNeuralRunner | null = null;

  constructor(weights: TrainedNeuralWeights = PRETRAINED_NEURAL_WEIGHTS) {
    this.weightsVersion = weights.version;
    this.w1 = Float32Array.from(weights.w1);
    this.b1 = Float32Array.from(weights.b1);
    this.wLat = Float32Array.from(weights.wLat);
    this.bLat = Float32Array.from(weights.bLat);
    this.wGruX = Float32Array.from(weights.wGruX);
    this.bGruX = Float32Array.from(weights.bGruX);
    this.wGruH = Float32Array.from(weights.wGruH);
    this.bGruH = Float32Array.from(weights.bGruH);
    this.wPost = Float32Array.from(weights.wPost);
    this.bPost = Float32Array.from(weights.bPost);
    this.wOut = Float32Array.from(weights.wOut);
    this.bOut = Float32Array.from(weights.bOut);
    this.isTrained =
      this.w1.length === NEURAL_H1_DIM * NEURAL_IN_DIM &&
      this.wLat.length === NEURAL_H2_DIM * LAT_IN_DIM &&
      this.wGruX.length === 3 * NEURAL_GRU_DIM * NEURAL_H2_DIM &&
      this.wGruH.length === 3 * NEURAL_GRU_DIM * NEURAL_GRU_DIM &&
      this.wPost.length === NEURAL_H3_DIM * POST_IN_DIM &&
      this.wOut.length === NEURAL_OUT_DIM * NEURAL_H3_DIM;

    this.resetAdapter();

    this.outObj = {
      frameProb: this.frameProb,
      onsetProb: this.onsetProb,
      speechProb: this.speechProb,
      frameSpeechProb: 0,
      adaptedLogCqt: this.featBufs.adaptedX,
      nativeAccelerated: false,
    };
  }

  public setNativeRunner(runner: NativeNeuralRunner | null): boolean {
    return this.attachNativeRunner(runner);
  }

  public attachNativeRunner(runner: NativeNeuralRunner | null): boolean {
    if (
      !runner ||
      !this.isTrained ||
      typeof runner.setTier1NeuralWeights !== 'function' ||
      typeof runner.runTier1NeuralForwardInto !== 'function'
    ) {
      this.nativeRunner = null;
      return false;
    }
    try {
      const totalLen =
        this.w1.length +
        this.b1.length +
        this.wLat.length +
        this.bLat.length +
        this.wGruX.length +
        this.bGruX.length +
        this.wGruH.length +
        this.bGruH.length +
        this.wPost.length +
        this.bPost.length +
        this.wOut.length +
        this.bOut.length;
      const packed = new Float32Array(totalLen);
      let off = 0;
      for (const arr of [
        this.w1,
        this.b1,
        this.wLat,
        this.bLat,
        this.wGruX,
        this.bGruX,
        this.wGruH,
        this.bGruH,
        this.wPost,
        this.bPost,
        this.wOut,
        this.bOut,
      ]) {
        packed.set(arr, off);
        off += arr.length;
      }
      const ok = runner.setTier1NeuralWeights(packed);
      this.nativeRunner = ok ? runner : null;
      return ok;
    } catch {
      this.nativeRunner = null;
      return false;
    }
  }

  public resetTemporalState(): void {
    this.featBufs.prevAdaptedX.fill(0);
    this.featBufs.prevFastLog.fill(0);
    this.gruH.fill(0);
    this.gruHPrev.fill(0);
    this.hasPrevFrame = false;
  }

  public resetAdapter(): void {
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
    this.resetTemporalState();
  }

  public resetLinearAdapter(): void {
    this.resetAdapter();
  }

  public exportAdapterState(): LinearInputAdapterSnapshot {
    return this.exportAdapterSnapshot();
  }

  public importAdapterState(snap: Partial<LinearInputAdapterSnapshot> | null | undefined): boolean {
    if (!snap) return false;
    return this.loadAdapterSnapshot(snap as LinearInputAdapterSnapshot);
  }

  public exportAdapterSnapshot(): LinearInputAdapterSnapshot {
    return {
      version: 3,
      modelVersion: this.weightsVersion,
      updatedAt: Date.now(),
      steps: this.adaptSteps,
      emaLoss: Math.round(this.emaLoss * 10000) / 10000,
      eqMinDb: this.eqMinDb,
      eqMaxDb: this.eqMaxDb,
      inputGain: Array.from(this.inputGain, (v) => Math.round(v * 10000) / 10000),
      inputBias: Array.from(this.inputBias, (v) => Math.round(v * 10000) / 10000),
      deSmearLeft: Array.from(this.deSmearLeft, (v) => Math.round(v * 10000) / 10000),
      deSmearRight: Array.from(this.deSmearRight, (v) => Math.round(v * 10000) / 10000),
      pitchBias: Array.from(this.pitchBias, (v) => Math.round(v * 10000) / 10000),
    };
  }

  public loadAdapterSnapshot(snap: LinearInputAdapterSnapshot | null | undefined): boolean {
    if (
      !snap ||
      snap.modelVersion !== this.weightsVersion ||
      !Array.isArray(snap.inputGain) ||
      snap.inputGain.length !== CQT_NUM_BINS ||
      !Array.isArray(snap.inputBias) ||
      snap.inputBias.length !== CQT_NUM_BINS ||
      !Array.isArray(snap.deSmearLeft) ||
      snap.deSmearLeft.length !== CQT_NUM_BINS ||
      !Array.isArray(snap.deSmearRight) ||
      snap.deSmearRight.length !== CQT_NUM_BINS ||
      !Array.isArray(snap.pitchBias) ||
      snap.pitchBias.length !== NEURAL_NUM_PITCHES
    ) {
      return false;
    }
    for (let b = 0; b < CQT_NUM_BINS; b++) {
      this.inputGain[b] = clamp(snap.inputGain[b], 0.65, 1.85);
      this.inputBias[b] = clamp(snap.inputBias[b], -0.55, 0.55);
      this.deSmearLeft[b] = clamp(snap.deSmearLeft[b], -0.25, 0.25);
      this.deSmearRight[b] = clamp(snap.deSmearRight[b], -0.25, 0.25);
    }
    for (let p = 0; p < NEURAL_NUM_PITCHES; p++) {
      this.pitchBias[p] = clamp(snap.pitchBias[p], -0.55, 0.55);
    }
    this.adaptSteps = Math.max(0, snap.steps | 0);
    this.emaLoss = Number.isFinite(snap.emaLoss) ? snap.emaLoss : 0;
    this.recomputeEqStats();
    return true;
  }

  public getTelemetry(): NeuralAdapterTelemetry {
    return {
      steps: this.adaptSteps,
      emaLoss: this.emaLoss,
      eqMinDb: this.eqMinDb,
      eqMaxDb: this.eqMaxDb,
      active: this.adaptSteps > 0,
      nativeAccelerated: this.lastNativeAccel,
      lastInferMs: this.lastInferMs,
    };
  }

  /**
   * Applies Layer 0 (Linear Input Adapter) and extracts the 61 x 28 harmonic feature tensor.
   */
  public extractFeatures(cqt: CqtAnalysisResult): Float32Array {
    return extractNeuralFeaturesInto(
      cqt,
      this.tables,
      this.featBufs,
      this.inputGain,
      this.inputBias,
      this.deSmearLeft,
      this.deSmearRight,
      this.hasPrevFrame,
    );
  }

  /**
   * Runs Layer 0 -> Layer 1 -> Layer 2 (9-tap Lateral + Res) -> Layer 3 (Causal GRU)
   * -> Layer 4 (6-tap Post-GRU Conv) -> Layer 5 (Output Heads) with zero GC.
   */
  public infer(cqt: CqtAnalysisResult, savePrev = true, forceJs = false): NeuralInferenceOutput {
    const t0 = typeof performance !== 'undefined' ? performance.now() : 0;
    const feat = this.extractFeatures(cqt);

    // Save previous GRU hidden state before stepping (so adaptFromMidiGroundTruth or savePrev=false is exact!)
    this.gruHPrev.set(this.gruH);

    let usedNative = false;
    if (!forceJs && this.nativeRunner?.runTier1NeuralForwardInto) {
      try {
        usedNative = this.nativeRunner.runTier1NeuralForwardInto(
          feat,
          this.gruH,
          this.pitchBias,
          this.packedProbs,
        );
      } catch {
        usedNative = false;
        this.gruH.set(this.gruHPrev);
      }
    }

    if (!usedNative) {
      this.runBackboneJs(feat);
    }

    if (!savePrev) {
      // Restore GRU hidden state when running a non-advancing probe/adaptation pass
      this.gruH.set(this.gruHPrev);
    }

    let sumSpeech = 0;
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
      sumSpeech += sp;
    }
    const meanSpeech = sumSpeech / NEURAL_NUM_PITCHES;

    if (savePrev) {
      this.featBufs.prevAdaptedX.set(this.featBufs.adaptedX);
      this.featBufs.prevFastLog.set(this.featBufs.curFastLog);
      this.hasPrevFrame = true;
    }

    this.lastNativeAccel = usedNative;
    if (typeof performance !== 'undefined') {
      this.lastInferMs = performance.now() - t0;
    }

    this.outObj.frameSpeechProb = meanSpeech * (1 - maxFrame * 0.25);
    this.outObj.nativeAccelerated = usedNative;
    return this.outObj;
  }

  private runBackboneJs(feat: Float32Array): void {
    const w1 = this.w1;
    const b1 = this.b1;
    const h1 = this.h1;

    // Layer 1: Shared Harmonic Encoder (28 -> 32 + ReLU)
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

    // Layer 2: 9-Tap Harmonic Lateral Conv1D + Residual (288 -> 32 + ReLU)
    const wLat = this.wLat;
    const bLat = this.bLat;
    const h2 = this.h2;
    for (let p = 0; p < NEURAL_NUM_PITCHES; p++) {
      const h2Base = p * NEURAL_H2_DIM;
      const resBase = p * NEURAL_H1_DIM;
      for (let k = 0; k < NEURAL_H2_DIM; k++) {
        let sum = bLat[k] + h1[resBase + k];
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

    // Layer 3: Causal Per-Pitch GRU (32 -> 32, PyTorch [r, z, n] gate order)
    const wGruX = this.wGruX;
    const bGruX = this.bGruX;
    const wGruH = this.wGruH;
    const bGruH = this.bGruH;
    const gruH = this.gruH;
    const gruHPrev = this.gruHPrev;
    const gruR = this.gruR;
    const gruZ = this.gruZ;
    const gruN = this.gruN;
    const gruNh = this.gruNh;
    const H = NEURAL_GRU_DIM;

    for (let p = 0; p < NEURAL_NUM_PITCHES; p++) {
      const xBase = p * NEURAL_H2_DIM;
      const hBase = p * H;
      for (let j = 0; j < H; j++) {
        // r gate (row j)
        let rx = bGruX[j];
        let rh = bGruH[j];
        const rowR = j * H;
        // z gate (row H + j)
        const jZ = H + j;
        let zx = bGruX[jZ];
        let zh = bGruH[jZ];
        const rowZ = jZ * H;
        // n gate (row 2*H + j)
        const jN = 2 * H + j;
        let nx = bGruX[jN];
        let nh = bGruH[jN];
        const rowN = jN * H;

        for (let i = 0; i < H; i++) {
          const xi = h2[xBase + i];
          const hi = gruHPrev[hBase + i];
          rx += wGruX[rowR + i] * xi;
          rh += wGruH[rowR + i] * hi;
          zx += wGruX[rowZ + i] * xi;
          zh += wGruH[rowZ + i] * hi;
          nx += wGruX[rowN + i] * xi;
          nh += wGruH[rowN + i] * hi;
        }

        const r = sigmoid(rx + rh);
        const z = sigmoid(zx + zh);
        const n = Math.tanh(nx + r * nh);
        gruR[hBase + j] = r;
        gruZ[hBase + j] = z;
        gruN[hBase + j] = n;
        gruNh[hBase + j] = nh;
        gruH[hBase + j] = (1 - z) * n + z * gruHPrev[hBase + j];
      }
    }

    // Layer 4: 6-Tap Post-GRU Cross-Pitch Context Conv1D (192 -> 24 + ReLU)
    const wPost = this.wPost;
    const bPost = this.bPost;
    const h3 = this.h3;
    for (let p = 0; p < NEURAL_NUM_PITCHES; p++) {
      const h3Base = p * NEURAL_H3_DIM;
      for (let k = 0; k < NEURAL_H3_DIM; k++) {
        let sum = bPost[k];
        const wRow = k * POST_IN_DIM;
        for (let t = 0; t < NEURAL_POST_TAPS; t++) {
          const np = p + NEURAL_POST_OFFSETS[t];
          if (np < 0 || np >= NEURAL_NUM_PITCHES) continue;
          const ngBase = np * H;
          const tCol = wRow + t * H;
          for (let j = 0; j < H; j++) {
            sum += wPost[tCol + j] * gruH[ngBase + j];
          }
        }
        h3[h3Base + k] = sum > 0 ? sum : 0;
      }
    }

    // Layer 5: Multi-Task Output Heads (24 -> 3 + pitchBias + sigmoid)
    const wOut = this.wOut;
    const bOut = this.bOut;
    const pBias = this.pitchBias;
    const packed = this.packedProbs;
    for (let p = 0; p < NEURAL_NUM_PITCHES; p++) {
      const h3Base = p * NEURAL_H3_DIM;
      const oBase = p * NEURAL_OUT_DIM;
      const pb = pBias[p];
      for (let c = 0; c < NEURAL_OUT_DIM; c++) {
        let sum = bOut[c] + (c < 2 ? pb : 0);
        const wRow = c * NEURAL_H3_DIM;
        for (let k = 0; k < NEURAL_H3_DIM; k++) {
          sum += wOut[wRow + k] * h3[h3Base + k];
        }
        packed[oBase + c] = sigmoid(sum);
      }
    }
  }

  /**
   * Online Cable-Supervised Linear Input Layer Adaptation (1-step exact backprop through Tier 1 GRU!).
   *
   * Freezes all pretrained Tier 1 backbone weights and computes exact analytical gradients back into
   * Layer 0 (`inputGain[243]`, `inputBias[243]`, `deSmearLeft[243]`, `deSmearRight[243]`) + `pitchBias[61]`.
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

    // 1. Run JS forward so h1, h2, gru gates, and h3 are populated for exact backprop
    this.infer(cqt, options?.updateTemporalState !== false, true);

    // 2. Build binary target masks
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

    // 3. Backprop Layer 5 -> Layer 4 (dH3) & dPitchBias
    const dH3 = this.dH3;
    dH3.fill(0);
    const dPitch = this.dPitch;
    dPitch.fill(0);
    const wOut = this.wOut;
    const h3 = this.h3;
    const packed = this.packedProbs;

    let totalLoss = 0;
    const invP = 1 / NEURAL_NUM_PITCHES;
    for (let p = 0; p < NEURAL_NUM_PITCHES; p++) {
      const oBase = p * NEURAL_OUT_DIM;
      const pf = packed[oBase];
      const po = packed[oBase + 1];
      const yf = targetFrame[p];
      const yo = targetOnset[p];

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

      const h3Base = p * NEURAL_H3_DIM;
      for (let k = 0; k < NEURAL_H3_DIM; k++) {
        if (h3[h3Base + k] <= 0) continue;
        dH3[h3Base + k] = gradF * wOut[k] + gradO * wOut[NEURAL_H3_DIM + k];
      }
    }

    // 4. Backprop Layer 4 (6-Tap Post-GRU Conv) -> Layer 3 GRU output (dGruOut)
    const dGruOut = this.dGruOut;
    dGruOut.fill(0);
    const wPost = this.wPost;
    const H = NEURAL_GRU_DIM;
    for (let p = 0; p < NEURAL_NUM_PITCHES; p++) {
      const h3Base = p * NEURAL_H3_DIM;
      for (let k = 0; k < NEURAL_H3_DIM; k++) {
        const g3 = dH3[h3Base + k];
        if (g3 === 0) continue;
        const wRow = k * POST_IN_DIM;
        for (let t = 0; t < NEURAL_POST_TAPS; t++) {
          const np = p + NEURAL_POST_OFFSETS[t];
          if (np < 0 || np >= NEURAL_NUM_PITCHES) continue;
          const ngBase = np * H;
          const tCol = wRow + t * H;
          for (let j = 0; j < H; j++) {
            dGruOut[ngBase + j] += g3 * wPost[tCol + j];
          }
        }
      }
    }

    // 5. Backprop Layer 3 (1-Step Causal GRU) -> Layer 2 (dH2)
    const dH2 = this.dH2;
    dH2.fill(0);
    const wGruX = this.wGruX;
    const gruR = this.gruR;
    const gruZ = this.gruZ;
    const gruN = this.gruN;
    const gruNh = this.gruNh;
    const gruHPrev = this.gruHPrev;
    const h2 = this.h2;

    for (let p = 0; p < NEURAL_NUM_PITCHES; p++) {
      const hBase = p * H;
      const xBase = p * NEURAL_H2_DIM;
      for (let j = 0; j < H; j++) {
        const dh = dGruOut[hBase + j];
        if (dh === 0) continue;
        const r = gruR[hBase + j];
        const z = gruZ[hBase + j];
        const n = gruN[hBase + j];
        const nh = gruNh[hBase + j];
        const hp = gruHPrev[hBase + j];

        const dnPre = dh * (1 - z) * (1 - n * n);
        const dzPre = dh * (hp - n) * z * (1 - z);
        const drPre = dnPre * nh * r * (1 - r);

        const rowR = j * H;
        const rowZ = (H + j) * H;
        const rowN = (2 * H + j) * H;
        for (let i = 0; i < H; i++) {
          if (h2[xBase + i] > 0) {
            dH2[xBase + i] +=
              drPre * wGruX[rowR + i] + dzPre * wGruX[rowZ + i] + dnPre * wGruX[rowN + i];
          }
        }
      }
    }

    // 6. Backprop Layer 2 (9-Tap Lateral Conv1D + Residual) -> Layer 1 (dH1)
    const dH1 = this.dH1;
    dH1.fill(0);
    const wLat = this.wLat;
    const h1 = this.h1;
    for (let p = 0; p < NEURAL_NUM_PITCHES; p++) {
      const h2Base = p * NEURAL_H2_DIM;
      const resBase = p * NEURAL_H1_DIM;
      for (let k = 0; k < NEURAL_H2_DIM; k++) {
        const g2 = dH2[h2Base + k];
        if (g2 === 0) continue;
        // Residual gradient path
        if (h1[resBase + k] > 0) {
          dH1[resBase + k] += g2;
        }
        // Conv gradient path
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

    // 7. Backprop Layer 1 -> Features (dFeat)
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

    // 8. Scatter-add Feature gradients back into adapted CQT bins dX[0..242]
    const dX = this.dX;
    dX.fill(0);
    const hBin = this.tables.hBinTable;
    const vBin = this.tables.vBinTable;
    const relBin = this.tables.relBinTable;
    for (let p = 0; p < NEURAL_NUM_PITCHES; p++) {
      const fOff = p * NEURAL_IN_DIM;
      const hOff = p * 8;
      const vOff = p * 4;
      const rOff = p * 6;

      for (let n = 0; n < 8; n++) {
        const b = hBin[hOff + n];
        if (b >= 0) dX[b] += dFeat[fOff + n];
      }
      for (let n = 0; n < 4; n++) {
        const gf = dFeat[fOff + 8 + n];
        const hb = hBin[hOff + n];
        const vb = vBin[vOff + n];
        if (hb >= 0) dX[hb] += gf;
        if (vb >= 0) dX[vb] -= gf;
      }
      for (let r = 0; r < 4; r++) {
        const rb = relBin[rOff + r];
        if (rb >= 0) dX[rb] += dFeat[fOff + 12 + r];
      }
      const b0 = hBin[hOff];
      const bMinus1 = relBin[rOff + 4];
      const bPlus1 = relBin[rOff + 5];
      const g16 = dFeat[fOff + 16];
      const g17 = dFeat[fOff + 17];
      if (b0 >= 0) dX[b0] += g16 + g17;
      if (bMinus1 >= 0) dX[bMinus1] -= g16;
      if (bPlus1 >= 0) dX[bPlus1] -= g17;
      if (this.hasPrevFrame && b0 >= 0) {
        dX[b0] += dFeat[fOff + 20];
      }
    }

    // 9. Chain through Layer 0 ReLU & compute exact gradients for (inputGain, inputBias, deSmearL/R)
    const u = this.featBufs.logU;
    const mask = this.featBufs.xActiveMask;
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

    // 10. Regularized Adam step strictly on Layer 0 + per-pitch calibration bias
    this.adaptSteps++;
    const t = this.adaptSteps;
    const beta1 = 0.85;
    const beta2 = 0.99;
    const bc1 = 1 - Math.pow(beta1, t);
    const bc2 = 1 - Math.pow(beta2, t);
    const stepLr = (lr * Math.sqrt(bc2)) / bc1;
    const eps = 1e-6;

    for (let b = 0; b < CQT_NUM_BINS; b++) {
      const gg = clamp(dGain[b], -1.5, 1.5);
      this.mGain[b] = beta1 * this.mGain[b] + (1 - beta1) * gg;
      this.vGain[b] = beta2 * this.vGain[b] + (1 - beta2) * gg * gg;
      this.inputGain[b] = clamp(
        this.inputGain[b] - stepLr * (this.mGain[b] / (Math.sqrt(this.vGain[b]) + eps)),
        0.65,
        1.85,
      );

      const gb = clamp(dBias[b], -1.5, 1.5);
      this.mBias[b] = beta1 * this.mBias[b] + (1 - beta1) * gb;
      this.vBias[b] = beta2 * this.vBias[b] + (1 - beta2) * gb * gb;
      this.inputBias[b] = clamp(
        this.inputBias[b] - stepLr * 0.65 * (this.mBias[b] / (Math.sqrt(this.vBias[b]) + eps)),
        -0.55,
        0.55,
      );

      const gl = clamp(dLeft[b], -1.0, 1.0);
      this.mLeft[b] = beta1 * this.mLeft[b] + (1 - beta1) * gl;
      this.vLeft[b] = beta2 * this.vLeft[b] + (1 - beta2) * gl * gl;
      this.deSmearLeft[b] = clamp(
        this.deSmearLeft[b] - stepLr * 0.4 * (this.mLeft[b] / (Math.sqrt(this.vLeft[b]) + eps)),
        -0.25,
        0.25,
      );

      const gr = clamp(dRight[b], -1.0, 1.0);
      this.mRight[b] = beta1 * this.mRight[b] + (1 - beta1) * gr;
      this.vRight[b] = beta2 * this.vRight[b] + (1 - beta2) * gr * gr;
      this.deSmearRight[b] = clamp(
        this.deSmearRight[b] - stepLr * 0.4 * (this.mRight[b] / (Math.sqrt(this.vRight[b]) + eps)),
        -0.25,
        0.25,
      );
    }

    for (let p = 0; p < NEURAL_NUM_PITCHES; p++) {
      const gp = clamp(dPitch[p] + l2Prior * 2.0 * this.pitchBias[p], -1.5, 1.5);
      this.mPitch[p] = beta1 * this.mPitch[p] + (1 - beta1) * gp;
      this.vPitch[p] = beta2 * this.vPitch[p] + (1 - beta2) * gp * gp;
      this.pitchBias[p] = clamp(
        this.pitchBias[p] - stepLr * 0.5 * (this.mPitch[p] / (Math.sqrt(this.vPitch[p]) + eps)),
        -0.55,
        0.55,
      );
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

  public getBinEqGain(bin: number): number {
    if (this.adaptSteps === 0 || bin < 0 || bin >= CQT_NUM_BINS) return 1.0;
    const g = this.inputGain[bin];
    return 1.0 + (g - 1.0) * 0.55;
  }

  private recomputeEqStats(): void {
    let minG = 1.0;
    let maxG = 1.0;
    for (let b = 3; b <= 186; b++) {
      const g = this.inputGain[b];
      if (g < minG) minG = g;
      if (g > maxG) maxG = g;
    }
    this.eqMinDb = Math.round(20 * Math.log10(Math.max(0.1, minG)) * 10) / 10;
    this.eqMaxDb = Math.round(20 * Math.log10(Math.max(0.1, maxG)) * 10) / 10;
  }
}
