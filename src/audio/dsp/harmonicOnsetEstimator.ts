import {
  DEFAULT_ANALYSIS_MAX_MIDI,
  DEFAULT_ANALYSIS_MIN_MIDI,
  identifyChord,
  midiToFreq,
  midiToName,
} from '../../dsp/musicTheory';
import {
  CQT_BASE_MIDI,
  CQT_BINS_PER_OCTAVE,
  CQT_BINS_PER_SEMITONE,
  CQT_NUM_BINS,
  CqtAnalysisResult,
  LogFreqCqtAnalyzer,
} from './logFreqCqt';
import {
  MAX_SOLVER_CANDIDATES,
  SolverCandidateInput,
  SparseHarmonicSolver,
} from './sparseHarmonicSolver';
import {
  AcousticDebugCandidate,
  AcousticDebugFrame,
  ActiveDetectedNote,
  CqtFrameSnapshot,
  CqtHarmonicConfig,
  CqtVoiceNoteEvent,
  DetectedVoiceEvent,
  EchoGuardLevel,
  InstrumentLockProfile,
  VoiceFilterMode,
} from './types';
import { harmonicCosineSimilarity } from './instrumentProfile';
import {
  LinearInputAdapterSnapshot,
  NeuralAdapterTelemetry,
  NeuralInferenceOutput,
  NeuralPolyphonicHead,
  OnlineAdaptationResult,
} from './neuralPolyphonicHead';
import { NEURAL_MIN_MIDI, NEURAL_NUM_PITCHES } from './neuralWeights';
import { NeuralPrimaryDecoder } from './neuralPrimaryDecoder';
import { getNativePianoDspModule } from '../../../modules/piano-dsp';

const HARMONIC_WEIGHTS = [1.0, 0.78, 0.58, 0.42, 0.30, 0.22] as const;
const WEIGHT_SUM_INV_POW = new Float32Array(7);
{
  let acc = 0;
  WEIGHT_SUM_INV_POW[0] = 1;
  for (let n = 1; n <= 6; n++) {
    acc += HARMONIC_WEIGHTS[n - 1];
    WEIGHT_SUM_INV_POW[n] = 1 / Math.pow(acc, 0.72);
  }
}
const LOG_TO_DB = 20 / Math.LN10;
const CENTS_TO_RATIO = Math.LN2 / 1200; // ~0.00057762265
const MAX_PROFILE_HARMONICS = 8;
const HIGH_BAND_GAIN_COMP = 1.545; // Matches half-Hann² 2048/4096 vs full-Hann² 8192 gain ratio
const VOCAL_FUND_MIN_MIDI = 42; // F#2 (~92.5 Hz): below this (C2-F2, 65-87 Hz) is sub-bass piano, not conversational speech
const VOCAL_FUND_MAX_MIDI = 67; // G4 (~392 Hz): covers male, female & child conversational speech fundamentals
const NOMINAL_INHARMONICITY_B = 0.00018; // Centered in [0, 0.0004] -> ±25¢ covers piano, strings, guitar, winds
const HARMONIC_DELTAS_DOWN = [12, 19, 24, 28, 31, 34, 36] as const;
const SUB_DELTAS_OCT_TWELFTH = [12, 19] as const;
const ADJ_DELTAS = [-1, 1] as const;
const EMERGING_SUB_DELTAS = [12, 19, 24, 28, 31] as const;
const UPPER_PARENT_DELTAS = [12, 19, 24] as const;
const PHYS_CAP_BASS = [1.0, 1.45, 0.72, 0.36, 0.24, 0.16, 0.10, 0.06] as const;
const PHYS_CAP_TREBLE = [1.0, 0.85, 0.52, 0.32, 0.22, 0.14, 0.09, 0.05] as const;
// CQT bin bounds for broadband upper-partial hammer-transient check (1200 Hz .. 5000 Hz)
// CQT_BASE_MIDI = 35 (B1 = 61.735 Hz), 36 bins/octave: 1200 Hz ≈ bin 154, 5000 Hz ≈ bin 228
const BIN_1200_HZ = Math.round(CQT_BINS_PER_OCTAVE * Math.log2(1200 / 61.7354));
const BIN_5000_HZ = Math.min(CQT_NUM_BINS - 2, Math.round(CQT_BINS_PER_OCTAVE * Math.log2(5000 / 61.7354)));
const RESTRIKE_REFRACTORY_MS = 135;
const BEAT_SUSTAIN_HOLD_MS = 110;

interface RawCandidate {
  midi: number;
  idx: number;
  bExact: number;
  freqHz: number;
  centsOffset: number;
  f0Energy: number;
  f0Raw: number;
  f0SnrDb: number;
  fluxDb: number;
  salience: number;
  matchedHarmonics: number;
  oddEnergy: number;
  evenEnergy: number;
  /** Un-tilted same-window upper formant ratio (H4..H7)/(H1+H2); low on instruments, high on spoken vowels */
  formantRatio: number;
  /** Un-tilted max(H4..H7)/max(H1,H2); >0.95 indicates a strong vocal tract formant bulge */
  maxUpperOverBase: number;
  /** Peak-to-flank sharpness across ±2 CQT bins on 2f0/3f0 (high = stationary string/pipe, low = gliding speech chirp) */
  harmonicSharpness: number;
  /** Median peak-to-interharmonic-midpoint-valley contrast (dB) across n=1..4; >= 9 dB for instruments, low for vowels */
  peakToValleyContrastDb: number;
  /** Cosine similarity (0..1) of un-tilted harmonics vs the locked instrument profile */
  timbreSimilarity: number;
  partials: Float32Array; // length 8
  partialBins: Float32Array; // length 8
}

interface VoiceTracker {
  active: boolean;
  presentFrames: number;
  absentFrames: number;
  onsetTimeMs: number;
  lastOnsetMs: number;
  lastNoteOffMs: number;
  /** Peak-hold deadline (ms) bridging 40-80ms acoustic beating valleys on sustained chords */
  sustainHoldUntilMs: number;
  peakEnergy: number;
  minEnergySincePeak: number;
  peakF0: number;
  minF0SincePeak: number;
  peakRawF0: number;
  minRawF0SincePeak: number;
  prevF0: number;
  prev2F0: number;
  prevRawF0: number;
  prev2RawF0: number;
  prevSal: number;
  prev2Sal: number;
  /** 2nd+3rd partial sum tracking for out-of-phase hammer re-strikes when 1f0 cancels */
  peakP23: number;
  minP23SincePeak: number;
  prevP23: number;
  prev2P23: number;
  /** Consecutive rising frames while active (smooth 2-8Hz beating rises 5-9 frames; hammer strike spikes in <=3 frames) */
  activeRisingFrames: number;
  /** Timestamp (ms) of the last crisp upper-partial hammer transient impulse (bridges 2048-vs-8192 window lag) */
  recentHammerImpulseAtMs: number;
  lastBroadbandHammerDb: number;
  /** Fast 2048-window solo low-band percussive onset tracker (achieves <= 35ms latency on crisp C3 strikes) */
  fastLowFrames: number;
  fastLowPrevCents: number;
  fastLowStartFp: number;
  fastLowTriggered: boolean;
  /** Multi-frame pitch-stability & speech-glide tracking during pending onset confirmation */
  firstPendingCents: number;
  prevPendingCents: number;
  prev2PendingCents: number;
  pendingMaxStepCents: number;
  pendingOffGridFrames: number;
  pendingFirstSeenMs: number;
  pendingPeakFluxDb: number;
  pendingPeakHfFluxDb: number;
  pendingPrevFast: number;
  pendingSwellFrames: number;
  inAttack: boolean;
  hasDecayed: boolean;
  lastConfidence: number;
  lastCentsOffset: number;
  lastFreqHz: number;
  lastFluxDb: number;
  lastHarmonicProfile: [number, number, number, number, number, number, number, number];
}

/**
 * Modular Log-Frequency CQT + Joint KL-NMF Harmonic-Onset Polyphonic Estimator.
 *
 * Designed as an instrument-agnostic acoustic front-end (piano, guitar, strings, winds):
 * 1. Dual-window 8192/2048 -> 36-bin/octave Constant-Q representation with 15th-pct 1-octave whitening
 * 2. Inharmonicity-tolerant weighted harmonic summation S(f0) over n=1..6 (B in [0, 0.0004], ±25¢)
 * 3. Joint KL-divergence (β=1) Sparse Harmonic Decomposition (Mauch/Dixon + Dessein/Cont) +
 *    Benetos/Dixon uncollided-partial verification for simultaneous octaves (12st), twelfths (19st) & 7ths
 * 4. Weak-1f0 acceptance (SNR >= +6.8 dB even when E(2f0) > E(1f0)) + C2 subharmonic guard
 * 5. Universal speech-vs-instrument discrimination (pitch-glide/jitter guard, vocal F1/F2 formant bulge,
 *    harmonic chirp-smearing sharpness) + Learned Instrument Lock (timbre, attack, loudness & A4 grid)
 * 6. Differential-flux staggered chord detection (eliminates 20-70ms human hand-stagger dead zone)
 * 7. Raw-envelope + whitened per-note +4.5 dB re-strike detection for repeated chords & notes
 * 8. Emits structured DetectedVoiceEvent with 8-harmonic normalized timbre vector for future track separation
 */
export class AcousticPolyphonicEngine {
  public readonly sampleRate: number;
  public readonly hopSize: number;
  public readonly hopMs: number;
  public readonly minMidi: number;
  public readonly maxMidi: number;
  public readonly maxPolyphony: number;
  public readonly echoGuard: EchoGuardLevel;
  public voiceFilterMode: VoiceFilterMode;
  public readonly instrumentTrackId: string;

  private readonly cqt: LogFreqCqtAnalyzer;
  private readonly sparseSolver: SparseHarmonicSolver;
  private readonly neuralHead: NeuralPolyphonicHead;
  public neuralAssistEnabled: boolean;
  private lastCqt: CqtAnalysisResult | null = null;
  private readonly numNotes: number;
  private readonly a4Hz: number;
  private instrumentLock: InstrumentLockProfile | null = null;
  private lockA4CentsOffset = 0;

  // Ring buffer holding latest 8192 samples (for low-FFT 8192 + high-FFT 2048)
  private readonly ringBuf: Float32Array;
  private readonly linearBuf: Float32Array;
  private ringWrite = 0;
  private samplesSinceHop = 0;
  private totalSamples = 0;
  private frameIndex = 0;

  // Precomputed CQT bin offsets for harmonics n = 1..8 & inter-harmonic valleys (n+0.5) n = 1..4
  private readonly harmonicBinOffsets: Float32Array;
  private readonly valleyBinOffsets: Float32Array;
  private readonly valleyScratch: Float32Array;
  private readonly midiFreqs: Float32Array;

  // Reusable per-frame scratch buffers (zero GC per hop)
  private readonly residual: Float32Array;
  private readonly prevFastPreview: Float32Array;
  private readonly noteEnergies: Float32Array;
  private readonly rawNoteF0: Float32Array;
  private readonly rawNoteFluxDb: Float32Array;
  private readonly jointActivations: Float32Array;
  private readonly jointUncollided: Float32Array;
  private readonly envScratch: Float32Array;
  private readonly untiltScratch: Float32Array;
  private readonly prePartialPool: Float32Array[];
  private readonly preBinPool: Float32Array[];
  private readonly expectedMidiMask: Uint8Array;
  private readonly pickedMask: Uint8Array;
  private readonly pass0Mask: Uint8Array;
  private readonly pass0Indices: Int16Array;
  private readonly trackers: VoiceTracker[];
  private readonly partialScratchPool: Float32Array[];
  private readonly binScratchPool: Float32Array[];
  private readonly pass0CandPool: RawCandidate[];
  private readonly candPool: RawCandidate[];
  private readonly preCandPool: SolverCandidateInput[];
  private readonly preCandActive: SolverCandidateInput[];
  private readonly roundCandidates: Array<RawCandidate | null>;
  private readonly pickedByIdx: Array<RawCandidate | null>;
  private readonly pickedList: RawCandidate[] = [];

  private readonly neuralDecoder = new NeuralPrimaryDecoder();
  private decoderMode: 'hybrid_heuristic' | 'neural_primary' = 'hybrid_heuristic';
  private lastFrame: CqtFrameSnapshot | null = null;
  private lastBroadbandHfDb = 0;
  private lastMultiPartialFluxDb = 0;

  constructor(config: CqtHarmonicConfig) {
    this.sampleRate = config.sampleRate;
    this.hopSize =
      config.hopSize ?? (Math.round((config.sampleRate * 14) / 1000 / 256) * 256 || 512);
    this.hopMs = (this.hopSize / this.sampleRate) * 1000;
    this.minMidi = config.minMidi ?? DEFAULT_ANALYSIS_MIN_MIDI; // 36 (C2)
    this.maxMidi = config.maxMidi ?? DEFAULT_ANALYSIS_MAX_MIDI; // 96 (C7)
    this.maxPolyphony = config.maxPolyphony ?? 6;
    this.a4Hz = config.a4Hz ?? 440;
    this.echoGuard = config.echoGuard ?? 'standard';
    this.voiceFilterMode = config.voiceFilterMode ?? 'auto';
    this.neuralAssistEnabled = config.neuralAssist ?? true;
    this.decoderMode = config.decoderMode ?? 'hybrid_heuristic';
    this.instrumentTrackId = config.instrumentTrackId ?? 'piano-acoustic-0';

    this.cqt = new LogFreqCqtAnalyzer(this.sampleRate, this.a4Hz, this.hopSize);
    this.sparseSolver = new SparseHarmonicSolver();
    this.neuralHead = new NeuralPolyphonicHead();
    const nativeDsp = getNativePianoDspModule();
    if (nativeDsp) {
      this.neuralHead.setNativeRunner(nativeDsp);
    }
    this.numNotes = this.maxMidi - this.minMidi + 1;

    const ringLen = this.cqt.requiredLowSamples; // 8192
    this.ringBuf = new Float32Array(ringLen);
    this.linearBuf = new Float32Array(ringLen);

    this.harmonicBinOffsets = new Float32Array(MAX_PROFILE_HARMONICS);
    for (let n = 1; n <= MAX_PROFILE_HARMONICS; n++) {
      this.harmonicBinOffsets[n - 1] =
        CQT_BINS_PER_OCTAVE * Math.log2(n * Math.sqrt(1 + NOMINAL_INHARMONICITY_B * n * n));
    }
    this.valleyBinOffsets = new Float32Array(4);
    for (let n = 1; n <= 4; n++) {
      const m = n + 0.5;
      this.valleyBinOffsets[n - 1] =
        CQT_BINS_PER_OCTAVE * Math.log2(m * Math.sqrt(1 + NOMINAL_INHARMONICITY_B * m * m));
    }
    this.valleyScratch = new Float32Array(4);

    this.midiFreqs = new Float32Array(this.numNotes);
    for (let i = 0; i < this.numNotes; i++) {
      this.midiFreqs[i] = midiToFreq(this.minMidi + i, this.a4Hz);
    }

    this.residual = new Float32Array(CQT_NUM_BINS);
    this.prevFastPreview = new Float32Array(CQT_NUM_BINS);
    this.noteEnergies = new Float32Array(this.numNotes);
    this.rawNoteF0 = new Float32Array(this.numNotes);
    this.rawNoteFluxDb = new Float32Array(this.numNotes);
    this.jointActivations = new Float32Array(this.numNotes);
    this.jointUncollided = new Float32Array(this.numNotes);
    this.envScratch = new Float32Array(MAX_PROFILE_HARMONICS);
    this.untiltScratch = new Float32Array(MAX_PROFILE_HARMONICS);
    this.expectedMidiMask = new Uint8Array(this.numNotes);
    this.pickedMask = new Uint8Array(this.numNotes);
    this.pass0Mask = new Uint8Array(this.numNotes);
    this.pass0Indices = new Int16Array(this.numNotes);

    this.partialScratchPool = Array.from(
      { length: this.numNotes },
      () => new Float32Array(MAX_PROFILE_HARMONICS),
    );
    this.binScratchPool = Array.from(
      { length: this.numNotes },
      () => new Float32Array(MAX_PROFILE_HARMONICS),
    );
    this.prePartialPool = Array.from(
      { length: this.numNotes },
      () => new Float32Array(MAX_PROFILE_HARMONICS),
    );
    this.preBinPool = Array.from(
      { length: this.numNotes },
      () => new Float32Array(MAX_PROFILE_HARMONICS),
    );

    const makeRaw = (i: number, partials: Float32Array, partialBins: Float32Array): RawCandidate => ({
      midi: this.minMidi + i,
      idx: i,
      bExact: 0,
      freqHz: this.midiFreqs[i],
      centsOffset: 0,
      f0Energy: 0,
      f0Raw: 0,
      f0SnrDb: 0,
      fluxDb: 0,
      salience: 0,
      matchedHarmonics: 0,
      oddEnergy: 0,
      evenEnergy: 0,
      formantRatio: 0,
      maxUpperOverBase: 0,
      harmonicSharpness: 1,
      peakToValleyContrastDb: 18,
      timbreSimilarity: 1,
      partials,
      partialBins,
    });

    this.pass0CandPool = Array.from({ length: this.numNotes }, (_, i) =>
      makeRaw(i, this.prePartialPool[i], this.preBinPool[i]),
    );
    this.candPool = Array.from({ length: this.numNotes }, (_, i) =>
      makeRaw(i, this.partialScratchPool[i], this.binScratchPool[i]),
    );
    this.preCandPool = Array.from({ length: this.numNotes }, (_, i) => ({
      midi: this.minMidi + i,
      idx: i,
      initialSalience: 0,
      partialBins: this.preBinPool[i],
      partials: this.prePartialPool[i],
    }));
    this.preCandActive = new Array<SolverCandidateInput>(this.numNotes);
    this.roundCandidates = new Array<RawCandidate | null>(this.numNotes).fill(null);
    this.pickedByIdx = new Array<RawCandidate | null>(this.numNotes).fill(null);

    this.trackers = Array.from({ length: this.numNotes }, (_, i) =>
      this.createEmptyTracker(this.minMidi + i),
    );
  }

  private createEmptyTracker(midi: number): VoiceTracker {
    return {
      active: false,
      presentFrames: 0,
      absentFrames: 0,
      onsetTimeMs: 0,
      lastOnsetMs: -10000,
      lastNoteOffMs: -10000,
      sustainHoldUntilMs: -10000,
      peakEnergy: 0,
      minEnergySincePeak: 0,
      peakF0: 0,
      minF0SincePeak: 0,
      peakRawF0: 0,
      minRawF0SincePeak: 0,
      prevF0: 0,
      prev2F0: 0,
      prevRawF0: 0,
      prev2RawF0: 0,
      prevSal: 0,
      prev2Sal: 0,
      peakP23: 0,
      minP23SincePeak: 0,
      prevP23: 0,
      prev2P23: 0,
      activeRisingFrames: 0,
      recentHammerImpulseAtMs: -10000,
      lastBroadbandHammerDb: 0,
      fastLowFrames: 0,
      fastLowPrevCents: 0,
      fastLowStartFp: 0,
      fastLowTriggered: false,
      firstPendingCents: 0,
      prevPendingCents: 0,
      prev2PendingCents: 0,
      pendingMaxStepCents: 0,
      pendingOffGridFrames: 0,
      pendingFirstSeenMs: 0,
      pendingPeakFluxDb: 0,
      pendingPeakHfFluxDb: 0,
      pendingPrevFast: 0,
      pendingSwellFrames: 0,
      inAttack: false,
      hasDecayed: false,
      lastConfidence: 0,
      lastCentsOffset: 0,
      lastFreqHz: midiToFreq(midi, this.a4Hz),
      lastFluxDb: 0,
      lastHarmonicProfile: [1, 0, 0, 0, 0, 0, 0, 0],
    };
  }

  public setExpectedMidis(midis: Iterable<number>): void {
    this.expectedMidiMask.fill(0);
    for (const m of midis) {
      const idx = Math.round(m) - this.minMidi;
      if (idx >= 0 && idx < this.numNotes) {
        this.expectedMidiMask[idx] = 1;
      }
    }
  }

  /**
   * Adapts the KL-NMF chord dictionary gently toward the live instrument's measured harmonic profile.
   */
  public setLearnedTemplates(
    bass: readonly number[] | null,
    treble: readonly number[] | null,
    blend = 0.28,
  ): void {
    this.sparseSolver.setLearnedTemplates(bass, treble, blend);
  }

  /**
   * Locks detection onto the player's learned instrument (timbre, attack style, loudness & A4 grid)
   * so nearby talking voices and non-instrument chatter are filtered out cleanly.
   */
  public setInstrumentLock(lock: InstrumentLockProfile | null, mode?: VoiceFilterMode): void {
    this.instrumentLock = lock && lock.locked ? lock : null;
    if (this.instrumentLock) {
      this.lockA4CentsOffset = 1200 * Math.log2(this.instrumentLock.a4Hz / this.a4Hz);
    } else {
      this.lockA4CentsOffset = 0;
    }
    if (mode !== undefined) {
      this.voiceFilterMode = mode;
    }
  }

  public setVoiceFilterMode(mode: VoiceFilterMode): void {
    this.voiceFilterMode = mode;
  }

  public setNeuralAssistEnabled(enabled: boolean): void {
    this.neuralAssistEnabled = enabled;
  }

  public getBackendInfo(): { accelerated: boolean; backendName: string } {
    return {
      accelerated: this.cqt.isNativeAccelerated,
      backendName: this.cqt.backendName,
    };
  }

  public getNeuralTelemetry(): NeuralAdapterTelemetry {
    return this.neuralHead.getTelemetry();
  }

  public exportNeuralAdapter(): LinearInputAdapterSnapshot {
    return this.neuralHead.exportAdapterState();
  }

  public importNeuralAdapter(snap: Partial<LinearInputAdapterSnapshot> | null | undefined): boolean {
    return this.neuralHead.importAdapterState(snap);
  }

  public resetNeuralAdapter(): void {
    this.neuralHead.resetLinearAdapter();
  }

  /**
   * Online Cable-Supervised Linear Input Layer update on the latest analyzed CQT frame.
   * Called automatically during Dual Calibrate mode whenever ground-truth USB-MIDI is active!
   */
  public adaptNeuralInputLayer(
    activeMidis: Iterable<number>,
    onsetMidis: Iterable<number> = [],
    learningRate = 0.018,
  ): OnlineAdaptationResult | null {
    if (!this.lastCqt || !this.neuralHead.isTrained) return null;
    if (this.lastCqt.rmsDb < -70) return null;
    return this.neuralHead.adaptFromMidiGroundTruth(this.lastCqt, activeMidis, onsetMidis, {
      learningRate,
      updateTemporalState: false,
    });
  }

  public setDecoderMode(mode: 'hybrid_heuristic' | 'neural_primary'): void {
    this.decoderMode = mode;
    this.neuralDecoder.reset();
  }

  public reset(): void {
    this.ringBuf.fill(0);
    this.linearBuf.fill(0);
    this.ringWrite = 0;
    this.samplesSinceHop = 0;
    this.totalSamples = 0;
    this.frameIndex = 0;
    this.cqt.reset();
    this.neuralHead.resetTemporalState();
    this.neuralDecoder.reset();
    this.lastCqt = null;
    this.noteEnergies.fill(0);
    this.prevFastPreview.fill(0);
    this.rawNoteF0.fill(0);
    this.rawNoteFluxDb.fill(0);
    this.jointActivations.fill(0);
    this.jointUncollided.fill(0);
    this.pickedMask.fill(0);
    for (let i = 0; i < this.numNotes; i++) {
      this.trackers[i] = this.createEmptyTracker(this.minMidi + i);
    }
    this.lastFrame = null;
  }

  public getLastFrame(): CqtFrameSnapshot | null {
    return this.lastFrame;
  }

  /**
   * Streams arbitrary-length PCM Float32 chunks and emits one CqtFrameSnapshot per hop (~11-16ms).
   */
  public processSamples(samples: Float32Array): CqtFrameSnapshot[] {
    const frames: CqtFrameSnapshot[] = [];
    const ringLen = this.ringBuf.length;

    for (let i = 0; i < samples.length; i++) {
      this.ringBuf[this.ringWrite] = samples[i];
      this.ringWrite++;
      if (this.ringWrite >= ringLen) this.ringWrite = 0;
      this.totalSamples++;
      this.samplesSinceHop++;

      if (this.samplesSinceHop >= this.hopSize) {
        this.samplesSinceHop -= this.hopSize;
        frames.push(this.analyzeHop());
      }
    }

    return frames;
  }

  /**
   * Convenience wrapper matching single-hop test drivers.
   */
  public processChunk(chunk: Float32Array): CqtFrameSnapshot {
    const out = this.processSamples(chunk);
    if (out.length > 0) return out[out.length - 1];
    return this.lastFrame ?? this.analyzeHop();
  }

  /**
   * Evaluates a single candidate fundamental `midi` against the current residual CQT spectrum,
   * writing into `destPool[idx]` in place (zero per-hop allocations).
   */
  private scoreCandidate(
    midi: number,
    res: Float32Array,
    cqt: CqtAnalysisResult,
    isActive: boolean,
    destPool: RawCandidate[],
    relaxLowChordSnr = false,
    relaxNeuralLowSnr = false,
  ): RawCandidate | null {
    const idx = midi - this.minMidi;
    const c0 = (midi - CQT_BASE_MIDI) * CQT_BINS_PER_SEMITONE;
    if (c0 < 2 || c0 >= CQT_NUM_BINS - 2) return null;

    // Fast SNR pre-filter: skips ~85% of quiet MIDI keys in 3 float comparisons before peak/harmonic math
    const minSnrDb = isActive
      ? 4.8
      : relaxNeuralLowSnr && midi <= 59
        ? 5.0
        : relaxLowChordSnr && midi <= 59
          ? 5.6
          : 6.8;
    const snrDbArr = cqt.snrDb;
    if (snrDbArr[c0] < minSnrDb && snrDbArr[c0 - 1] < minSnrDb && snrDbArr[c0 + 1] < minSnrDb) {
      return null;
    }

    // 1. Strict local-maximum peak check near c0 (±1 CQT bin = ±33¢) on raw/residual CQT
    //    Prevents adjacent-semitone skirts (e.g. G2 bleeding into F#2/G#2) from scoring!
    let bestPeakBin = -1;
    let bestPeakVal = 0;
    const raw = cqt.raw;
    const isHighBand = c0 >= 104; // >= A#4 (466 Hz, above 450-456 Hz low/high crossover)
    const peakSrc = isHighBand ? cqt.fastPreview : raw;

    for (let b = c0 - 1; b <= c0 + 1; b++) {
      const v = peakSrc[b];
      if (v <= 0) continue;
      const l = peakSrc[b - 1];
      const r = peakSrc[b + 1];
      const isPeak =
        (v >= l && v > r) ||
        (v > l && v >= r) ||
        // Allow 2-bin flat top if clearly above flanking ±2 bins
        (v === l && v >= r && v > peakSrc[b - 2]) ||
        (v === r && v >= l && v > peakSrc[b + 2]);
      if (isPeak && raw[b] > bestPeakVal) {
        bestPeakVal = raw[b];
        bestPeakBin = b;
      }
    }

    let usedResidualPeak = false;
    const cqtQuietScale = Math.max(0.16, Math.min(1.0, cqt.rms / 0.030));
    if (bestPeakBin < 0) {
      // If note is already active and sustaining smoothly inside a chord, allow exact c0 bin if SNR >= +5 dB
      if (isActive && snrDbArr[c0] >= 5.0 && res[c0] > 0.0012 * cqtQuietScale) {
        bestPeakBin = c0;
        bestPeakVal = raw[c0];
      } else if (
        // Within the sharp 8192-FFT band above G3 (55 <= midi < 70), if an UNPICKED neighbor overtone
        // (e.g. 2*C3 = C4) was subtracted out of `res` (and neither ±1st neighbor is an already-picked
        // fundamental whose Hann skirt could form a shoulder), recover a real masked chord voice (B3 in Cmaj7)!
        midi >= 55 &&
        midi < 70 &&
        !(idx > 0 && this.pickedMask[idx - 1] === 1) &&
        !(idx + 1 < this.numNotes && this.pickedMask[idx + 1] === 1) &&
        res[c0] > 0.0020 * cqtQuietScale &&
        res[c0] >= raw[c0] * 0.60 &&
        snrDbArr[c0] >= 7.0 &&
        res[c0] > res[c0 - 1] &&
        res[c0] > res[c0 + 1] &&
        res[c0] > res[c0 - 2] &&
        res[c0] > res[c0 + 2]
      ) {
        bestPeakBin = c0;
        bestPeakVal = raw[c0];
        usedResidualPeak = true;
      } else {
        return null;
      }
    }

    // 2. Check 1f0 SNR & residual energy BEFORE parabolic log calls
    const f0SnrDb = snrDbArr[bestPeakBin];
    if (f0SnrDb < minSnrDb) return null;

    const resBest = res[bestPeakBin];
    const resC0Scaled = res[c0] * 0.85;
    const f0Energy = resBest > resC0Scaled ? resBest : resC0Scaled;
    if (f0Energy <= 0.0007 * cqtQuietScale) return null;

    // Parabolic log-magnitude peak refinement around bestPeakBin
    const eps = 1e-8;
    const refineSrc = usedResidualPeak ? res : raw;
    const lLog = Math.log(refineSrc[bestPeakBin - 1] + eps);
    const cLog = Math.log(refineSrc[bestPeakBin] + eps);
    const rLog = Math.log(refineSrc[bestPeakBin + 1] + eps);
    const denom = lLog - 2 * cLog + rLog;
    let delta = 0;
    if (denom < -1e-9) {
      delta = (0.5 * (lLog - rLog)) / denom;
      if (delta < -0.5) delta = -0.5;
      else if (delta > 0.5) delta = 0.5;
    }
    const bExact = bestPeakBin + delta;
    const centsOffset = (bExact - c0) * (100 / CQT_BINS_PER_SEMITONE);
    const maxCents = isActive ? 38 : 32;
    if (centsOffset > maxCents || centsOffset < -maxCents) return null;

    // 3. Inharmonicity-tolerant weighted harmonic summation S(f0) over n = 1..6 (store profile n = 1..8)
    const out = destPool[idx];
    const partials = out.partials;
    const partialBins = out.partialBins;
    partials[0] = f0Energy;
    partialBins[0] = bExact;
    for (let k = 1; k < MAX_PROFILE_HARMONICS; k++) {
      partials[k] = 0;
      partialBins[k] = 0;
    }

    let weightedSum = HARMONIC_WEIGHTS[0] * f0Energy;
    let activeHarmCount = 1;
    let matchedHarmonics = 1;
    let oddEnergy = f0Energy;
    let evenEnergy = 0;

    const maxBin = CQT_NUM_BINS - 2;
    const offsets = this.harmonicBinOffsets;
    for (let n = 2; n <= MAX_PROFILE_HARMONICS; n++) {
      const targetBin = bExact + offsets[n - 1];
      if (targetBin >= maxBin) break;
      const center = Math.round(targetBin);
      // Search ±1 CQT bin (±33¢, covering ±25¢ tolerance Δ_n and B ∈ [0, 0.0004] cleanly)
      let pVal = 0;
      let pBin = center;
      const bLo = center > 1 ? center - 1 : 1;
      const bHi = center < maxBin ? center + 1 : maxBin;
      for (let b = bLo; b <= bHi; b++) {
        const rv = res[b];
        if (rv > pVal) {
          pVal = rv;
          pBin = b;
        }
      }
      partials[n - 1] = pVal;
      partialBins[n - 1] = pBin;

      const isPresent = pVal > 0.0006 * cqtQuietScale && snrDbArr[pBin] >= 3.5;
      if (n <= 6) {
        activeHarmCount = n;
        if (isPresent) {
          weightedSum += HARMONIC_WEIGHTS[n - 1] * pVal;
          matchedHarmonics++;
        }
      }
      if ((n & 1) === 1) {
        oddEnergy += pVal;
      } else {
        evenEnergy += pVal;
      }
    }

    // Subharmonic & single-partial sidelobe guard:
    // Any genuine instrument note below C5 (< 523 Hz) radiates 2f0 and/or 3f0 (even clarinets have 3f0!).
    // In open chords (e.g. C3+G3+E4), 5*C3 (= 2*E4) and 5*G3 (= 3*E4) can erase E4's 2f0/3f0 from `res`,
    // so if an uncollided +10 dB fundamental STILL sits untouched in `res`, allow pre-subtraction 2f0/3f0 evidence!
    if (midi < 72 && !isActive) {
      const has2nd = partials[1] > 0.0008 * cqtQuietScale && snrDbArr[partialBins[1] | 0] >= 3.5;
      const has3rd = partials[2] > 0.0008 * cqtQuietScale && snrDbArr[partialBins[2] | 0] >= 3.5;
      const preP = this.prePartialPool[idx];
      const hasPreSharedSupport =
        f0SnrDb >= 10.0 &&
        f0Energy >= 0.0022 * cqtQuietScale &&
        (((preP[1] > 0.0020 * cqtQuietScale || preP[2] > 0.0018 * cqtQuietScale) &&
          (partials[3] > 0.0006 * cqtQuietScale || this.jointActivations[idx] >= 0.0035 * cqtQuietScale)) ||
          (f0SnrDb >= 14.0 &&
            f0Energy >= 0.0025 * cqtQuietScale &&
            f0Energy >= bestPeakVal * 0.90 &&
            preP[1] > 0.0022 * cqtQuietScale &&
            preP[2] > 0.0018 * cqtQuietScale));
      if ((!has2nd && !has3rd && !hasPreSharedSupport) || (matchedHarmonics < 2 && !hasPreSharedSupport)) {
        return null;
      }
    }
    if (midi <= 54 && !isActive) {
      const oddEven = oddEnergy + evenEnergy;
      const oddSupport = oddEnergy / (oddEven > 1e-6 ? oddEven : 1e-6);
      if (f0SnrDb < 11.0 && oddSupport < 0.16) return null;
    }

    // Upper-register guard: require either 2+ harmonics or clean high-SNR fundamental (>= +12 dB)
    // For extreme top octave (>= C#6 / 1109 Hz, where glass clinks live), require clean SNR & on-grid pitch!
    if (midi >= 72 && matchedHarmonics < 2 && f0SnrDb < 12.0) {
      return null;
    }
    if (midi >= 85 && !isActive && this.voiceFilterMode !== 'off') {
      if (f0SnrDb < 14.0 || Math.abs(centsOffset) > 20) return null;
    }

    // --- Speech-vs-Instrument Spectral Features (vocal fundamental zone C2..G4, zero GC) ---
    let formantRatio = 0;
    let maxUpperOverBase = 0;
    let harmonicSharpness = 1.0;
    let peakToValleyContrastDb = 18.0;
    let timbreSimilarity = 1.0;

    if (midi <= VOCAL_FUND_MAX_MIDI) {
      // Un-tilt partials using same-window 1f0 reference (max(f0Energy, fastPreview)) so
      // early bass piano attack frames NEVER look formant-bulgy before the 8192 window settles!
      const tiltArr = cqt.tiltComp;
      const b0Int = Math.round(bExact);
      const t0 =
        (b0Int >= 0 && b0Int < CQT_NUM_BINS ? Math.max(1e-6, tiltArr[b0Int]) : 1.0) /
        (b0Int >= 104 ? HIGH_BAND_GAIN_COMP : 1.0);
      const fastF0 = Math.max(
        cqt.fastPreview[c0 - 1],
        cqt.fastPreview[c0],
        cqt.fastPreview[c0 + 1],
      );
      // Compare low-band 1f0 against fastPreview (which uses the exact same 2048 window as high partials!)
      const ref1f0 = Math.max(f0Energy, fastF0 * 0.92) / t0;
      const invBase = ref1f0 > 1e-6 ? 1 / ref1f0 : 0;
      const u = this.untiltScratch;
      u[0] = 1.0;
      for (let k = 1; k < MAX_PROFILE_HARMONICS; k++) {
        const bk = Math.round(partialBins[k]);
        if (bk >= 1 && bk < CQT_NUM_BINS - 1 && partials[k] > 0) {
          const tk = Math.max(1e-6, tiltArr[bk]) / (bk >= 104 ? HIGH_BAND_GAIN_COMP : 1.0);
          u[k] = (partials[k] / tk) * invBase;
        } else {
          u[k] = 0;
        }
      }

      const base12 = 1.0 + u[1];
      const maxBase12 = u[1] > 1.0 ? u[1] : 1.0;
      // For female/child vocal pitches (F3..G4, 175-392 Hz), F1 (530-730 Hz) lands directly on H3 (u[2])!
      // Include excess H3 above normal instrument bounds (1.15) into formant anomaly detection.
      const h3Excess = midi >= 53 && u[2] > 1.15 ? u[2] - 0.85 : 0;
      const upperSum = u[3] + u[4] + u[5] + u[6] + h3Excess;
      const upperMax = Math.max(u[3], u[4], u[5], u[6], midi >= 53 ? u[2] * 0.82 : 0);
      formantRatio = upperSum / base12;
      maxUpperOverBase = upperMax / maxBase12;

      // Measure harmonic chirp-smearing sharpness on partials >= 225 Hz (hb >= 58, where ±2 CQT bins
      // exceeds the 8192 Hann mainlobe width so stationary bass notes like C2/D2 never look broad!)
      let sharpSum = 0;
      let sharpCount = 0;
      for (let hIdx = 1; hIdx <= 3; hIdx++) {
        const hb = Math.round(partialBins[hIdx]);
        if (hb >= 58 && hb + 2 < CQT_NUM_BINS && partials[hIdx] > 0.001 * cqtQuietScale) {
          const pk = raw[hb];
          if (pk > 1e-6) {
            const flank = 0.5 * (raw[hb - 2] + raw[hb + 2]);
            const sh = 1 - flank / pk;
            sharpSum += sh > 0 ? (sh < 1 ? sh : 1) : 0;
            sharpCount++;
          }
        }
      }
      if (sharpCount > 0) {
        harmonicSharpness = sharpSum / sharpCount;
      }

      // Measure Peak-to-Interharmonic-Valley Contrast (dB) across partials n = 1..4:
      // Stationary pitched instruments have deep quiet valleys at (n + 0.5) * f0 (>= 9..35 dB below peaks);
      // spoken vowels with broad F1/F2 formants & aspiration noise fill those interharmonic valleys!
      let vcCount = 0;
      const vScr = this.valleyScratch;
      const vOff = this.valleyBinOffsets;
      for (let nIdx = 0; nIdx < 4; nIdx++) {
        const hb = Math.round(partialBins[nIdx]);
        const vb = Math.round(bExact + vOff[nIdx]);
        if (
          hb >= 1 &&
          hb < CQT_NUM_BINS - 1 &&
          vb >= 1 &&
          vb < CQT_NUM_BINS - 1 &&
          partials[nIdx] > 0.0008 * cqtQuietScale
        ) {
          const pk = raw[hb];
          const vMid = (raw[vb - 1] + raw[vb] + raw[vb + 1]) * (1 / 3);
          const ratioDb = LOG_TO_DB * Math.log((pk + 1e-6) / (vMid + 1e-6));
          vScr[vcCount++] = ratioDb;
        }
      }
      if (vcCount > 0) {
        // Insertion sort small 1..4 array for exact median (zero GC)
        for (let a = 1; a < vcCount; a++) {
          const key = vScr[a];
          let b = a - 1;
          while (b >= 0 && vScr[b] > key) {
            vScr[b + 1] = vScr[b];
            b--;
          }
          vScr[b + 1] = key;
        }
        peakToValleyContrastDb =
          (vcCount & 1) === 1
            ? vScr[vcCount >> 1]
            : 0.5 * (vScr[(vcCount >> 1) - 1] + vScr[vcCount >> 1]);
      }

      // If locked onto an instrument, measure cosine similarity against that register's timbre!
      if (this.instrumentLock && this.instrumentLock.locked) {
        const refTmpl =
          midi <= 59 ? this.instrumentLock.bassHarmonics : this.instrumentLock.trebleHarmonics;
        timbreSimilarity = harmonicCosineSimilarity(u, refTmpl, 6);
      }
    }

    // Normalize harmonic summation gently so 6-harmonic true fundamentals beat 3-harmonic octaves,
    // while high notes (C5–C6 with 3–4 partials < 6 kHz) remain strong!
    const salience = weightedSum * WEIGHT_SUM_INV_POW[activeHarmCount];
    const freqHz = this.midiFreqs[idx] * (1 + centsOffset * CENTS_TO_RATIO);
    const fbBest = cqt.fluxDb[bestPeakBin];
    const fbC0 = cqt.fluxDb[c0];
    const fluxDb = fbBest > fbC0 ? fbBest : fbC0;

    out.midi = midi;
    out.idx = idx;
    out.bExact = bExact;
    out.freqHz = freqHz;
    out.centsOffset = centsOffset;
    out.f0Energy = f0Energy;
    out.f0Raw = bestPeakVal;
    out.f0SnrDb = f0SnrDb;
    out.fluxDb = fluxDb;
    out.salience = salience;
    out.matchedHarmonics = matchedHarmonics;
    out.oddEnergy = oddEnergy;
    out.evenEnergy = evenEnergy;
    out.formantRatio = formantRatio;
    out.maxUpperOverBase = maxUpperOverBase;
    out.harmonicSharpness = harmonicSharpness;
    out.peakToValleyContrastDb = peakToValleyContrastDb;
    out.timbreSimilarity = timbreSimilarity;
    return out;
  }

  /**
   * Benetos & Dixon (JSTSP) + Joint KL-NMF verification for whether an upper candidate `H`
   * coinciding with a lower note `L`'s harmonic (`12st`=2f0, `19st`=3f0, `24st`=4f0) is a
   * genuinely struck chord voice rather than an overtone of `L`.
   *
   * Zero false positives on solo bass notes (even with +6 dB 2f0 boost like weak-1f0 F3),
   * while cleanly passing two-hand octaves (C3+C4, F3+F4, G2+G3), twelfths (C3+G4, E3+B3),
   * and 5-note double-octaves (G2+G3+B3+D4+G4).
   */
  private isConfirmedHarmonicVoice(
    parentIdx: number,
    upperIdx: number,
    hDelta: number,
    cqt: CqtAnalysisResult,
    relaxed = false,
  ): boolean {
    if (parentIdx < 0 || upperIdx >= this.numNotes) return false;
    const pP = this.prePartialPool[parentIdx];
    const pBins = this.preBinPool[parentIdx];
    const uP = this.prePartialPool[upperIdx];
    const uBins = this.preBinPool[upperIdx];
    const pAct = this.jointActivations[parentIdx];
    const uAct = this.jointActivations[upperIdx];
    if (uP[0] <= 0.0008 || pAct <= 1e-6) return false;

    const uBin1 = Math.round(uBins[1]);
    const uBin2 = Math.round(uBins[2]);
    const snrH2 = uBin1 >= 1 && uBin1 < CQT_NUM_BINS - 1 ? cqt.snrDb[uBin1] : 0;
    const snrH3 = uBin2 >= 1 && uBin2 < CQT_NUM_BINS - 1 ? cqt.snrDb[uBin2] : 0;

    if (hDelta === 12) {
      // Octave H = 2*L: use SAME-WINDOW un-tilted ratio of 4*L (= 2*H) to L's true 1f0!
      // Compare 4*L against max(pP[0], fastPreview[1L]) so the faster 2048-sample window at 4*L (>450 Hz)
      // NEVER falsely looks taller than the slower 8192-sample window at 1*L (<450 Hz) during the first 60 ms.
      // When L itself sits on a lower bass note's 2f0 (e.g. G3 over G2 in G2+G3+B3+D4+G4), cap ref1L via
      // KL-NMF activation `pAct` so 2*G2 inflating G3's 1f0 doesn't suppress G4!
      const pBin0 = Math.round(pBins[0]);
      const pBin3 = Math.round(pBins[3]);
      if (pBin0 < 1 || pBin0 >= CQT_NUM_BINS - 1 || pBin3 < 1 || pBin3 >= CQT_NUM_BINS - 1) {
        return false;
      }
      const fast1L = Math.max(
        cqt.fastPreview[pBin0 - 1],
        cqt.fastPreview[pBin0],
        cqt.fastPreview[pBin0 + 1],
      );
      // Require 8192 low window to have substantially settled (>= 65% of fastPreview) before confirming an octave
      if (pP[0] < fast1L * 0.65) return false;
      const tilt0 = Math.max(1e-6, cqt.tiltComp[pBin0]);
      const tilt3 = Math.max(1e-6, cqt.tiltComp[pBin3]);
      const sameWindow1L = Math.max(pP[0], fast1L) / tilt0;
      const hasLowerOctave =
        parentIdx >= 12 && this.jointActivations[parentIdx - 12] >= pAct * 0.35;
      const ref1L =
        hasLowerOctave && pAct > 0.003
          ? Math.min(sameWindow1L, (pAct / tilt0) * 1.35)
          : sameWindow1L;
      const untilt4L = pP[3] / tilt3;
      const untilt4Over1 = ref1L > 1e-6 ? untilt4L / ref1L : 0;
      // Ensure 4*L (= 2*H) is a genuine peak and NOT monotonic 2048-FFT mainlobe spill from a loud
      // adjacent semitone partial (e.g. B4 = 2*B3 + 3*E3 spilling onto C5 = 4*C3 in Cmaj7!)
      const is4LPeak =
        pBin3 >= 2 &&
        pBin3 + 2 < CQT_NUM_BINS &&
        cqt.raw[pBin3] >= cqt.raw[pBin3 - 1] * 0.96 &&
        cqt.raw[pBin3] >= cqt.raw[pBin3 + 1] * 0.96 &&
        cqt.raw[pBin3] >= cqt.raw[pBin3 - 2] * 0.92 &&
        cqt.raw[pBin3] >= cqt.raw[pBin3 + 2] * 0.92;
      const strongH2 =
        is4LPeak && uP[1] > Math.max(ref1L * tilt0 * (relaxed ? 0.19 : 0.23), 0.0018) && snrH2 >= (relaxed ? 6.0 : 7.0);
      const strongJoint =
        uAct >= pAct * (relaxed ? 0.15 : 0.19) && uAct >= (relaxed ? 0.0022 : 0.0028);
      return untilt4Over1 >= (relaxed ? 0.31 : 0.36) && strongH2 && strongJoint;
    }

    if (hDelta === 19) {
      // Twelfth H = 3*L (e.g. G4 over C3, D4 over G2, E4 over A2):
      // Require parent 1L settled + real 2*H (6*L) AND 3*H (9*L, virtually absent on solo L!)
      const pBin0 = Math.round(pBins[0]);
      if (pBin0 >= 1 && pBin0 < CQT_NUM_BINS - 1) {
        const fast1L = Math.max(
          cqt.fastPreview[pBin0 - 1],
          cqt.fastPreview[pBin0],
          cqt.fastPreview[pBin0 + 1],
        );
        if (pP[0] < fast1L * 0.65) return false;
      }
      const hasH2 = uP[1] > Math.max(uP[0] * (relaxed ? 0.18 : 0.22), 0.0016) && snrH2 >= (relaxed ? 6.0 : 7.0);
      const hasH3 = uP[2] > Math.max(uP[0] * (relaxed ? 0.11 : 0.14), 0.0012) && snrH3 >= (relaxed ? 6.0 : 7.0);
      const strongJoint = uAct >= pAct * (relaxed ? 0.14 : 0.18) && uAct >= (relaxed ? 0.0022 : 0.0030);
      return hasH2 && hasH3 && strongJoint;
    }

    if (hDelta === 24) {
      // Double-octave H = 4*L (e.g. G4 over G2): 3*H = 12*L is absent on solo L!
      const pBin0 = Math.round(pBins[0]);
      if (pBin0 >= 1 && pBin0 < CQT_NUM_BINS - 1) {
        const fast1L = Math.max(
          cqt.fastPreview[pBin0 - 1],
          cqt.fastPreview[pBin0],
          cqt.fastPreview[pBin0 + 1],
        );
        if (pP[0] < fast1L * 0.65) return false;
      }
      const hasH2 = uP[1] > Math.max(uP[0] * (relaxed ? 0.16 : 0.20), 0.0016) && snrH2 >= (relaxed ? 6.0 : 7.0);
      const hasH3 = uP[2] > Math.max(uP[0] * (relaxed ? 0.10 : 0.13), 0.0012) && snrH3 >= (relaxed ? 6.0 : 7.0);
      const strongJoint = uAct >= pAct * (relaxed ? 0.14 : 0.18) && uAct >= (relaxed ? 0.0022 : 0.0030);
      return hasH2 && hasH3 && strongJoint;
    }

    return false;
  }

  /**
   * Smooth Spectral-Envelope Subtraction (Klapuri method) restricted strictly to ±25 cents
   * (±1 CQT bin around each partial center).
   *
   * - Single notes with strong 2f0 (up to +6 dB / 2.15× amplitude, e.g. real acoustic F3/C3/D3)
   *   have a smooth unimodal envelope from n=2..8 -> their overtones are 100% explained & erased.
   * - Confirmed simultaneous octaves (12st), twelfths (19st), fifths (7st), major-tenths (16st),
   *   and double-octaves (24st) cap subtracted partial energy to L's own tilt-aware physical template
   *   so collided partials (3*C3=2*G3, 5*C3=2*E4, 4*C3=2*C4) NEVER erase genuine chord voices!
   */
  private subtractKlapuriEnvelope(
    cand: RawCandidate,
    res: Float32Array,
    tiltComp: Float32Array,
    scale = 1.0,
    preserveOctave = false,
    preserveTwelfth = false,
    preserveDoubleOctave = false,
    preserveFifthSecond = false,
    preserveMajorTenth = false,
  ): void {
    const p = cand.partials;
    const bins = cand.partialBins;
    const b0 = Math.round(bins[0]);
    const tilt0 = b0 >= 0 && b0 < CQT_NUM_BINS ? Math.max(1e-6, tiltComp[b0]) : 1.0;

    // Detect saw-tooth even-partial excess characteristic of a genuine simultaneous octave (e.g. C3 + C4)
    const hasOctaveSawtooth =
      preserveOctave ||
      (p[2] > p[0] * 0.12 &&
        p[3] > p[2] * 1.25 &&
        p[3] > 0.003 &&
        (p[5] > p[4] * 1.20 || p[1] > p[0] * 1.40));

    const env = this.envScratch;
    env[0] = p[0];

    if (hasOctaveSawtooth) {
      // Cap L's own subtracted partials via tilt-aware physical decay template relative to L's 1f0
      // (NEVER sqrt(env[2]*env[4]), which explodes when G3 sits on 3*C3 and E4 sits on 5*C3!).
      // When preserveOctave is confirmed, also cap env[1] at 0.58 * p[1] so destructive phase interference
      // between 2*L and a staggered 1*H (e.g. C4 struck 28-40ms after C3!) NEVER wipes res[H] to zero!
      const physCap = cand.midi <= 59 ? PHYS_CAP_BASS : PHYS_CAP_TREBLE;
      const invTilt0 = 1 / tilt0;
      for (let n = 1; n < MAX_PROFILE_HARMONICS; n++) {
        const bn = Math.round(bins[n]);
        const tiltRatio = bn >= 0 && bn < CQT_NUM_BINS ? tiltComp[bn] * invTilt0 : 1.0;
        let cap = p[0] * physCap[n] * tiltRatio;
        if (n === 1 && preserveOctave) {
          const p1Cap = p[1] * 0.58;
          if (p1Cap < cap) cap = p1Cap;
        }
        env[n] = p[n] < cap ? p[n] : cap;
      }
    } else {
      // Smooth unimodal instrument envelope:
      // Allows bass body boost at 2f0 up to 2.25× 1f0 (+7 dB) & 3f0 up to 1.55× 1f0 (fixes weak-1f0 F3!),
      // and removes tilt-compensated unimodal upper partials cleanly so C6 (2*C5) doesn't ghost in C5-E5-G5.
      const refBase = p[0] > 1e-6 ? p[0] : 1e-6;
      const c1 = refBase * (cand.midi <= 60 ? 2.25 : 1.85);
      env[1] = p[1] < c1 ? p[1] : c1;
      const c2a = refBase * 1.55;
      const c2b = env[1] * 1.35;
      const c2 = c2a > c2b ? c2a : c2b;
      env[2] = p[2] < c2 ? p[2] : c2;
      for (let n = 3; n < MAX_PROFILE_HARMONICS; n++) {
        const prevScaled = env[n - 1] * 1.25;
        const pScaled = p[n] * 0.98;
        const lim = prevScaled > pScaled ? prevScaled : pScaled;
        env[n] = p[n] < lim ? p[n] : lim;
      }
    }

    // Preserve confirmed simultaneous twelfth (3*L, 6*L) via phase-invariant physical template cap
    if (preserveTwelfth) {
      const b2 = Math.round(bins[2]);
      const b5 = Math.round(bins[5]);
      const t2 = b2 >= 0 && b2 < CQT_NUM_BINS ? tiltComp[b2] / tilt0 : 1.0;
      const t5 = b5 >= 0 && b5 < CQT_NUM_BINS ? tiltComp[b5] / tilt0 : 1.0;
      env[2] = Math.min(env[2], p[0] * 0.65 * t2, p[2] * 0.58);
      env[5] = Math.min(env[5], p[0] * 0.16 * t5);
    } else if (preserveFifthSecond) {
      // Gently preserve 3*L = 2*(L+7) (e.g. G3's 2f0 in C3+G3+C4+E4, E4 over A3, E3->B3 in Cmaj7)
      const b2 = Math.round(bins[2]);
      const t2 = b2 >= 0 && b2 < CQT_NUM_BINS ? tiltComp[b2] / tilt0 : 1.0;
      env[2] = Math.min(env[2], p[0] * 0.72 * t2, p[2] * 0.58);
    }
    // Preserve confirmed simultaneous double-octave (4*L, 8*L) via phase-invariant physical template cap
    if (preserveDoubleOctave) {
      const b3 = Math.round(bins[3]);
      const b7 = Math.round(bins[7]);
      const t3 = b3 >= 0 && b3 < CQT_NUM_BINS ? tiltComp[b3] / tilt0 : 1.0;
      const t7 = b7 >= 0 && b7 < CQT_NUM_BINS ? tiltComp[b7] / tilt0 : 1.0;
      env[3] = Math.min(env[3], p[0] * 0.36 * t3, p[3] * 0.58);
      env[7] = Math.min(env[7], p[0] * 0.06 * t7);
    }
    // Preserve confirmed Major 10th / 3rd's 2f0 (5*L = 2*(L+16st), e.g. 5*C3 = 2*E4, 5*G2 = 2*B3)
    if (preserveMajorTenth) {
      const b4 = Math.round(bins[4]);
      const t4 = b4 >= 0 && b4 < CQT_NUM_BINS ? tiltComp[b4] / tilt0 : 1.0;
      env[4] = Math.min(env[4], p[0] * 0.24 * t4);
    }

    // Subtract strictly within ±25 cents (±1 CQT bin) of each partial center!
    for (let n = 0; n < MAX_PROFILE_HARMONICS; n++) {
      const subAmp = env[n] * scale;
      if (subAmp <= 0) continue;
      const center = Math.round(bins[n]);
      if (center < 1 || center >= CQT_NUM_BINS - 1) continue;

      const s0 = res[center] - subAmp * 1.05;
      res[center] = s0 > 0 ? s0 : 0;
      // Narrow ±1 CQT bin (±33¢) full peak removal — strictly zero at ±2 bins (±67¢) so semitones (±3 bins) are untouched!
      const side = subAmp * 1.02;
      const sl = res[center - 1] - side;
      res[center - 1] = sl > 0 ? sl : 0;
      const sr = res[center + 1] - side;
      res[center + 1] = sr > 0 ? sr : 0;
    }
  }

  /**
   * Builds normalized 8-harmonic timbre vector for DetectedVoiceEvent (zero string allocations).
   */
  private buildHarmonicProfile(
    partials: Float32Array,
  ): [number, number, number, number, number, number, number, number] {
    let maxVal = 1e-6;
    for (let i = 0; i < MAX_PROFILE_HARMONICS; i++) {
      if (partials[i] > maxVal) maxVal = partials[i];
    }
    const inv = 1000 / maxVal;
    return [
      Math.round(partials[0] * inv) * 0.001,
      Math.round(partials[1] * inv) * 0.001,
      Math.round(partials[2] * inv) * 0.001,
      Math.round(partials[3] * inv) * 0.001,
      Math.round(partials[4] * inv) * 0.001,
      Math.round(partials[5] * inv) * 0.001,
      Math.round(partials[6] * inv) * 0.001,
      Math.round(partials[7] * inv) * 0.001,
    ];
  }

  /**
   * Measures BOTH:
   * - `lastMultiPartialFluxDb`: 2nd-largest positive spectral flux across substantial upper partials
   *   (`n = 2..6` with `partials[k] > 0.0018`), immune to isolated tiny beating trough spikes.
   * - `lastBroadbandHfDb`: 4th-largest positive flux across `[max(3*f0, 1200 Hz) .. 5000 Hz]`,
   *   which fires strongly on real broadband felt-hammer impacts (exciting 20+ bins at once)
   *   while staying quiet on sinusoidal 2–8 Hz acoustic beating (zero allocations).
   */
  private computeUpperHammerFluxDb(cand: RawCandidate, cqt: CqtAnalysisResult): number {
    const flux = cqt.fluxDb;
    const raw = cqt.raw;
    const h3Bin = Math.round(cand.partialBins[2]);
    const loBin = h3Bin > BIN_1200_HZ ? h3Bin : BIN_1200_HZ;
    const hiBin = BIN_5000_HZ;

    // 1. Robust multi-partial upper flux (2nd-largest across substantial partials n = 2..6)
    let pTop1 = 0;
    let pTop2 = 0;
    for (let k = 1; k < 6; k++) {
      const bk = Math.round(cand.partialBins[k]);
      if (bk >= 2 && bk <= hiBin && cand.partials[k] > 0.0018) {
        const f = Math.max(flux[bk - 1], flux[bk], flux[bk + 1]);
        if (f > pTop1) {
          pTop2 = pTop1;
          pTop1 = f;
        } else if (f > pTop2) {
          pTop2 = f;
        }
      }
    }
    this.lastMultiPartialFluxDb = pTop2;

    // 2. Broadband HF hammer burst across [loBin .. hiBin] (1200..5000 Hz):
    //    Use 4th-largest bin (step 2) so 1-2 beating harmonic peaks can NEVER fake broadband impact!
    let b1 = 0;
    let b2 = 0;
    let b3 = 0;
    let b4 = 0;
    for (let b = loBin; b <= hiBin; b += 2) {
      if (raw[b] <= 0.0008) continue;
      const f = flux[b];
      if (f > b1) {
        b4 = b3;
        b3 = b2;
        b2 = b1;
        b1 = f;
      } else if (f > b2) {
        b4 = b3;
        b3 = b2;
        b2 = f;
      } else if (f > b3) {
        b4 = b3;
        b3 = f;
      } else if (f > b4) {
        b4 = f;
      }
    }
    this.lastBroadbandHfDb = b4;
    return pTop2 > b4 ? pTop2 : b4;
  }

  private analyzeHop(): CqtFrameSnapshot {
    this.frameIndex++;
    const timeMs = (this.totalSamples / this.sampleRate) * 1000;

    // Linearize ring buffer oldest -> newest (zero allocations)
    const ringLen = this.ringBuf.length;
    const w = this.ringWrite;
    const tailLen = ringLen - w;
    this.linearBuf.set(this.ringBuf.subarray(w), 0);
    if (w > 0) {
      this.linearBuf.set(this.ringBuf.subarray(0, w), tailLen);
    }

    const cqt = this.cqt.analyzeBuffer(this.linearBuf);
    this.lastCqt = cqt;
    const res = this.residual;
    res.set(cqt.whitened);

    // If the user has calibrated Layer 0 (Linear Input Adapter) with a USB-MIDI cable,
    // gently apply the learned room-notch EQ multiplier to the residual spectrum as well!
    const adapterSteps = this.neuralHead.getTelemetry().steps;
    if (adapterSteps > 0) {
      for (let b = 0; b < CQT_NUM_BINS; b++) {
        res[b] *= this.neuralHead.getBinEqGain(b);
      }
    }

    // Capture un-subtracted raw f0 energy & flux per MIDI for temporal ATTACK/DECAY & re-strike tracking
    const cqtRaw = cqt.raw;
    const cqtFlux = cqt.fluxDb;
    const numNotes = this.numNotes;
    const baseOffset = (this.minMidi - CQT_BASE_MIDI) * CQT_BINS_PER_SEMITONE;
    for (let i = 0; i < numNotes; i++) {
      const c0 = baseOffset + i * CQT_BINS_PER_SEMITONE;
      const r0 = cqtRaw[c0 - 1];
      const r1 = cqtRaw[c0];
      const r2 = cqtRaw[c0 + 1];
      this.rawNoteF0[i] = r0 > r1 ? (r0 > r2 ? r0 : r2) : (r1 > r2 ? r1 : r2);
      const f0 = cqtFlux[c0 - 1];
      const f1 = cqtFlux[c0];
      const f2 = cqtFlux[c0 + 1];
      this.rawNoteFluxDb[i] = f0 > f1 ? (f0 > f2 ? f0 : f2) : (f1 > f2 ? f1 : f2);
    }

    // Scale-invariant dynamic salience floor:
    // - At normal volume (rms >= 0.030): quietScale = 1.0 (100% identical to proven v1.19.0!)
    // - At quiet/distant volume (rms < 0.030, -6..-18 dB low notes): scales down cleanly to 0.18x (+15 dB)!
    let noiseFactor = (cqt.noiseFloorDb + 58) / 28;
    if (noiseFactor < 0) noiseFactor = 0;
    else if (noiseFactor > 1) noiseFactor = 1;
    const quietScale = Math.max(0.18, Math.min(1.0, cqt.rms / 0.030));
    const baseMinSalience =
      (this.echoGuard === 'strong' ? 0.0095 : 0.0072) * quietScale * (1 + noiseFactor * 1.15);

    this.pickedMask.fill(0);
    this.pass0Mask.fill(0);
    this.jointActivations.fill(0);
    this.jointUncollided.fill(0);
    const picked = this.pickedList;
    picked.length = 0;
    const pickedByIdx = this.pickedByIdx;
    pickedByIdx.fill(null);
    const roundCandidates = this.roundCandidates;
    const debugCandidates: AcousticDebugCandidate[] = [];

    // Guard against broadband chatter / unpitched noise frames
    const isSilentOrUnpitched =
      cqt.rmsDb < -70 || (cqt.tonalityScore < 0.14 && noiseFactor > 0.45 && cqt.globalFluxRatio < 1.35);

    // Hybrid Compact Neural Polyphonic Head (Layer 0 Linear Adapter -> Tier 1 Causal GRU -> Heads)
    let neuralOut: NeuralInferenceOutput | null = null;
    if (this.neuralAssistEnabled && this.neuralHead.isTrained && (!isSilentOrUnpitched || this.decoderMode === 'neural_primary')) {
      neuralOut = this.neuralHead.infer(cqt, true);
    }

    // Tier 1 Neural-Primary direct decoding path (zero heuristic sieve!)
    if (this.decoderMode === 'neural_primary' && neuralOut) {
      const dec = this.neuralDecoder.decodeFrame(cqt, neuralOut, timeMs, {
        voiceFilterMode: this.voiceFilterMode,
        instrumentLock: this.instrumentLock,
        expectedMidiMask: this.expectedMidiMask,
        minMidi: this.minMidi,
        maxMidi: this.maxMidi,
      });
      this.prevFastPreview.set(cqt.fastPreview);
      let peakConf = 0;
      const activeNotesOut: ActiveDetectedNote[] = [];
      for (let i = 0; i < dec.activeNotes.length; i++) {
        const midi = dec.activeNotes[i];
        const v = dec.activeVoices[i];
        const conf = v ? v.confidence : 0.7;
        if (conf > peakConf) peakConf = conf;
        activeNotesOut.push({
          midi,
          name: midiToName(midi),
          confidence: conf,
          energy: conf,
          centsOffset: 0,
          onsetTimeMs: timeMs,
        });
      }
      for (let i = 0; i < numNotes; i++) {
        const p = this.minMidi + i - NEURAL_MIN_MIDI;
        this.noteEnergies[i] = p >= 0 && p < NEURAL_NUM_PITCHES ? neuralOut.frameProb[p] : 0;
      }
      const neuralTel = this.neuralHead.getTelemetry();
      const snap: CqtFrameSnapshot = {
        timeMs,
        rms: cqt.rms,
        rmsDb: cqt.rmsDb,
        noiseFloorDb: cqt.noiseFloorDb,
        activeNotes: activeNotesOut,
        chord: identifyChord(dec.activeNotes),
        events: dec.events,
        noteEnergies: this.noteEnergies,
        minMidi: this.minMidi,
        maxMidi: this.maxMidi,
        estimatedA4Hz: this.a4Hz,
        tonalityScore: cqt.tonalityScore,
        voices: dec.activeVoices,
        debug: {
          timeMs,
          hopMs: Math.round(this.hopMs * 10) / 10,
          rmsDb: Math.round(cqt.rmsDb * 10) / 10,
          noiseFloorDb: Math.round(cqt.noiseFloorDb * 10) / 10,
          peakConfidence: Number(peakConf.toFixed(2)),
          instrumentLocked: Boolean(this.instrumentLock && this.instrumentLock.locked),
          voiceRejectedCount: 0,
          backendName: `${this.cqt.backendName} + Tier1 GRU`,
          nativeAccelerated: this.cqt.isNativeAccelerated || neuralTel.nativeAccelerated,
          neuralAssist: true,
          neuralSpeechProb: Number(neuralOut.frameSpeechProb.toFixed(2)),
          adapterSteps: neuralTel.steps,
          adapterEqMinDb: neuralTel.eqMinDb,
          adapterEqMaxDb: neuralTel.eqMaxDb,
          candidates: dec.debugCandidates,
        },
      };
      this.lastFrame = snap;
      return snap;
    }

    let jointMaxAct = 0;

    if (!isSilentOrUnpitched) {
      // --- Pass 0: Joint KL-Divergence (β = 1) Sparse Harmonic Decomposition (Mauch/Dixon + Dessein/Cont) ---
      // Solves all active chord voices simultaneously BEFORE greedy subtraction so shared partials
      // (2*C3=C4, 3*C3=2*G3=G4, 3*E3=B3) and softer fingers (-8 dB 3rd/7th) are apportioned accurately!
      // Writes directly into pass0CandPool / prePartialPool / preBinPool (zero copies, zero allocations).
      let pass0Count = 0;
      const preCandActive = this.preCandActive;
      const preCandPool = this.preCandPool;
      const pass0Indices = this.pass0Indices;
      const pass0CandPool = this.pass0CandPool;

      for (let i = 0; i < numNotes; i++) {
        const midi = this.minMidi + i;
        const tr = this.trackers[i];
        const nIdx0 = midi - NEURAL_MIN_MIDI;
        const relaxNeuralLow =
          midi <= 59 &&
          neuralOut !== null &&
          nIdx0 >= 0 &&
          nIdx0 < NEURAL_NUM_PITCHES &&
          neuralOut.frameSpeechProb < 0.45 &&
          neuralOut.speechProb[nIdx0] < 0.20 &&
          neuralOut.frameProb[nIdx0] >= 0.62;
        const cand = this.scoreCandidate(
          midi,
          cqt.whitened,
          cqt,
          tr.active,
          pass0CandPool,
          false,
          relaxNeuralLow,
        );
        if (!cand) {
          const pp = this.prePartialPool[i];
          pp[0] = 0;
          pp[1] = 0;
          pp[2] = 0;
          continue;
        }
        const preMin = tr.active ? baseMinSalience * 0.35 : baseMinSalience * 0.85;
        if (cand.salience < preMin) {
          const pp = this.prePartialPool[i];
          pp[0] = 0;
          pp[1] = 0;
          pp[2] = 0;
          continue;
        }

        this.pass0Mask[i] = 1;
        pass0Indices[pass0Count] = i;
        const pc = preCandPool[i];
        pc.initialSalience = cand.salience;
        preCandActive[pass0Count] = pc;
        pass0Count++;
      }

      if (pass0Count === 1) {
        const idx0 = preCandActive[0].idx;
        const a0 = preCandActive[0].initialSalience > 1e-4 ? preCandActive[0].initialSalience : 1e-4;
        this.jointActivations[idx0] = a0;
        this.jointUncollided[idx0] = 1;
        jointMaxAct = a0;
      } else if (pass0Count >= 2) {
        let solverCount = pass0Count;
        if (solverCount > MAX_SOLVER_CANDIDATES) {
          // Partial selection sort for top MAX_SOLVER_CANDIDATES by initialSalience (zero GC!)
          for (let a = 0; a < MAX_SOLVER_CANDIDATES; a++) {
            let maxIdx = a;
            let maxSal = preCandActive[a].initialSalience;
            for (let b = a + 1; b < pass0Count; b++) {
              const sb = preCandActive[b].initialSalience;
              if (sb > maxSal) {
                maxSal = sb;
                maxIdx = b;
              }
            }
            if (maxIdx !== a) {
              const tmp = preCandActive[a];
              preCandActive[a] = preCandActive[maxIdx];
              preCandActive[maxIdx] = tmp;
            }
          }
          solverCount = MAX_SOLVER_CANDIDATES;
        }
        const solved = this.sparseSolver.solve(
          cqt.whitened,
          preCandActive,
          12,
          0.05,
          cqt.tiltComp,
          solverCount,
        );
        jointMaxAct = solved.maxActivation;
        for (let k = 0; k < solverCount; k++) {
          const idx = preCandActive[k].idx;
          this.jointActivations[idx] = solved.activations[k];
          this.jointUncollided[idx] = solved.uncollidedRatio[k];
        }
      }

      const recoveryStartIdx = Math.max(0, 55 - this.minMidi);
      const recoveryEndIdx = Math.min(numNotes - 1, 69 - this.minMidi);

      for (let iter = 0; iter < this.maxPolyphony; iter++) {
        // On iter === 0, res === cqt.whitened so REUSE Pass 0's scored candidates directly!
        // On iter >= 1, rescore ONLY Pass 0 indices + unpicked 55..69 residual-peak recovery candidates!
        let best: RawCandidate | null = null;
        let hasRecentChordOnset = false;
        roundCandidates.fill(null);

        if (iter === 0) {
          for (let p = 0; p < pass0Count; p++) {
            const i = pass0Indices[p];
            const tr = this.trackers[i];
            const cand = pass0CandPool[i];
            const reqSal = tr.active ? baseMinSalience * 0.38 : baseMinSalience;
            if (cand.salience < reqSal) continue;

            roundCandidates[i] = cand;
            if (!best || cand.salience > best.salience) {
              best = cand;
            }
          }
        } else {
          // Relax per-voice peak-to-floor thresholds slightly for low chords (C2–B3) when >= 1 chord
          // member onset within the last 35 ms so chord members don't starve during 1-octave whitening!
          for (let pk = 0; pk < picked.length; pk++) {
            const pTr = this.trackers[picked[pk].idx];
            if (!pTr.active || timeMs - pTr.lastOnsetMs <= 35) {
              hasRecentChordOnset = true;
              break;
            }
          }

          for (let p = 0; p < pass0Count; p++) {
            const i = pass0Indices[p];
            if (this.pickedMask[i] !== 0) continue;
            const midi = this.minMidi + i;
            const tr = this.trackers[i];
            const relaxLow = hasRecentChordOnset && midi <= 59;
            const neuralIdx = midi - NEURAL_MIN_MIDI;
            const relaxNeuralLow =
              midi <= 59 &&
              neuralOut !== null &&
              neuralIdx >= 0 &&
              neuralIdx < NEURAL_NUM_PITCHES &&
              neuralOut.frameSpeechProb < 0.45 &&
              neuralOut.speechProb[neuralIdx] < 0.20 &&
              neuralOut.frameProb[neuralIdx] >= 0.62;
            const cand = this.scoreCandidate(
              midi,
              res,
              cqt,
              tr.active,
              this.candPool,
              relaxLow,
              relaxNeuralLow,
            );
            if (!cand) continue;

            const hasNeuralSupport =
              neuralOut !== null &&
              neuralIdx >= 0 &&
              neuralIdx < NEURAL_NUM_PITCHES &&
              neuralOut.frameProb[neuralIdx] >= 0.78 &&
              neuralOut.speechProb[neuralIdx] < 0.22;

            const reqSal = tr.active
              ? baseMinSalience * 0.36
              : hasNeuralSupport && (picked.length >= 2 || adapterSteps >= 10)
                ? baseMinSalience * 0.72
                : relaxLow
                  ? baseMinSalience * 0.85
                  : baseMinSalience;
            if (cand.salience < reqSal) continue;

            if (picked.length > 0 && !tr.active) {
              const hasJointSupport =
                (jointMaxAct > 0 && this.jointActivations[i] >= jointMaxAct * 0.11) ||
                hasNeuralSupport;
              const floorRatio = hasJointSupport
                ? midi >= 72
                  ? 0.09
                  : relaxLow
                    ? 0.085
                    : 0.10
                : midi >= 72
                  ? 0.14
                  : relaxLow
                    ? 0.13
                    : 0.18;
              if (cand.salience < picked[0].salience * floorRatio) continue;
            }

            roundCandidates[i] = cand;
            if (!best || cand.salience > best.salience) {
              best = cand;
            }
          }

          // Check masked residual-peak recovery band (G3..A4, e.g. B3 uncovered after 2*C3 subtracted in Cmaj7)
          for (let i = recoveryStartIdx; i <= recoveryEndIdx; i++) {
            if (this.pass0Mask[i] !== 0 || this.pickedMask[i] !== 0) continue;
            const c0 = baseOffset + i * CQT_BINS_PER_SEMITONE;
            const midi = this.minMidi + i;
            const neuralIdx = midi - NEURAL_MIN_MIDI;
            const hasNeuralRec =
              neuralOut !== null &&
              neuralIdx >= 0 &&
              neuralIdx < NEURAL_NUM_PITCHES &&
              neuralOut.frameProb[neuralIdx] >= 0.80 &&
              neuralOut.speechProb[neuralIdx] < 0.20;
            const minRecSnr = hasNeuralRec ? 5.0 : picked.length >= 2 ? 5.8 : 7.0;
            const minRecRes = (hasNeuralRec ? 0.0014 : 0.0018) * quietScale;
            if (res[c0] <= minRecRes || cqt.snrDb[c0] < minRecSnr) continue;
            const tr = this.trackers[i];
            const cand = this.scoreCandidate(midi, res, cqt, tr.active, this.candPool, picked.length >= 2 || hasNeuralRec);
            if (!cand) continue;

            const reqSal = tr.active
              ? baseMinSalience * 0.38
              : baseMinSalience * (hasNeuralRec ? 0.74 : picked.length >= 2 ? 0.88 : 1.0);
            if (cand.salience < reqSal) continue;

            if (picked.length > 0 && !tr.active) {
              const hasJointSupport =
                (jointMaxAct > 0 &&
                  this.jointActivations[i] >= jointMaxAct * (picked.length >= 2 ? 0.08 : 0.11)) ||
                hasNeuralRec;
              const floorRatio = hasJointSupport
                ? picked.length >= 2
                  ? 0.08
                  : 0.10
                : picked.length >= 2
                  ? 0.13
                  : 0.18;
              if (cand.salience < picked[0].salience * floorRatio) continue;
            }

            roundCandidates[i] = cand;
            if (!best || cand.salience > best.salience) {
              best = cand;
            }
          }
        }

        if (!best) break;

        // Bottom-up harmonic fundamental priority:
        // If a valid lower octave (midi - 12) or twelfth (midi - 19) is ALSO present in this round
        // with real 1f0 SNR >= +6 dB and solid harmonic support, evaluate the lower fundamental FIRST!
        // This guarantees weak-1f0 F3 (+6 dB 2f0!) ALWAYS wins over F4 and strips F4's partials cleanly!
        for (let sd = 0; sd < SUB_DELTAS_OCT_TWELFTH.length; sd++) {
          const subDelta = SUB_DELTAS_OCT_TWELFTH[sd];
          const subIdx = best.idx - subDelta;
          if (subIdx >= 0) {
            const subCand = roundCandidates[subIdx];
            if (
              subCand &&
              subCand.f0SnrDb >= 6.0 &&
              subCand.matchedHarmonics >= 3 &&
              subCand.salience >= best.salience * (subDelta === 12 ? 0.46 : 0.56)
            ) {
              best = subCand;
              break;
            }
          }
        }

        // Check if `best` sits on a harmonic (2f0..8f0) of an already-picked OR already-active lower note L
        let suppressedByMidi: number | undefined;
        let suppressReason = '';
        const isExpected = this.expectedMidiMask[best.idx] === 1;
        const trBest = this.trackers[best.idx];

        // Compute best's own fresh positive onset flux over 1–2 hops — INCLUDING fast 2048-window
        // flux for C3–A4 (midi >= 48) so notes below the 450 Hz crossover aren't blinded by the
        // 8192-sample Hann window's slow 60ms ramp when entering over a ringing bass note!
        const bestPrevMinRaw = Math.min(
          trBest.prevRawF0 > 0 ? trBest.prevRawF0 : best.f0Raw,
          trBest.prev2RawF0 > 0 ? trBest.prev2RawF0 : best.f0Raw,
        );
        const bestRawJumpDb =
          bestPrevMinRaw > 1e-6 ? LOG_TO_DB * Math.log((best.f0Raw + 1e-6) / (bestPrevMinRaw + 1e-6)) : 0;
        let bestFastFluxDb = 0;
        if (best.midi >= 48) {
          const bC0 = (best.midi - CQT_BASE_MIDI) * CQT_BINS_PER_SEMITONE;
          const bCurFast = Math.max(cqt.fastPreview[bC0 - 1], cqt.fastPreview[bC0], cqt.fastPreview[bC0 + 1]);
          const bPrevFast = Math.max(
            this.prevFastPreview[bC0 - 1],
            this.prevFastPreview[bC0],
            this.prevFastPreview[bC0 + 1],
          );
          if (bPrevFast > 1e-5 && bCurFast > 0.0022) {
            bestFastFluxDb = LOG_TO_DB * Math.log((bCurFast + 1e-5) / (bPrevFast + 1e-5));
          }
        }
        const bestFluxDb = Math.max(best.fluxDb, bestRawJumpDb, bestFastFluxDb);

        for (let hd = 0; hd < HARMONIC_DELTAS_DOWN.length; hd++) {
          const hDelta = HARMONIC_DELTAS_DOWN[hd];
          const pIdx = best.idx - hDelta;
          if (pIdx < 0) continue;
          const pTr = this.trackers[pIdx];
          const pPicked = pickedByIdx[pIdx];
          if (!pPicked && !pTr.active) continue;

          const parentMidi = this.minMidi + pIdx;
          const parentAgeMs = pTr.active ? timeMs - pTr.lastOnsetMs : 0;
          const pCurRaw = this.rawNoteF0[pIdx];
          const pPrevRaw = pTr.prevRawF0 > 0 ? pTr.prevRawF0 : pCurRaw;
          let pFluxDb =
            pPrevRaw > 1e-6 ? LOG_TO_DB * Math.log((pCurRaw + 1e-6) / (pPrevRaw + 1e-6)) : 0;
          if (parentMidi >= 48) {
            const pC0 = (parentMidi - CQT_BASE_MIDI) * CQT_BINS_PER_SEMITONE;
            const pCurF = Math.max(cqt.fastPreview[pC0 - 1], cqt.fastPreview[pC0], cqt.fastPreview[pC0 + 1]);
            const pPrevF = Math.max(
              this.prevFastPreview[pC0 - 1],
              this.prevFastPreview[pC0],
              this.prevFastPreview[pC0 + 1],
            );
            if (pPrevF > 1e-5) {
              const pFastFlux = LOG_TO_DB * Math.log((pCurF + 1e-5) / (pPrevF + 1e-5));
              if (pFastFlux > pFluxDb) pFluxDb = pFastFlux;
            }
          }
          const parentIsDecaying = pTr.active && parentAgeMs > 70 && pFluxDb <= 0.8;

          // DIFFERENTIAL ONSET OVERRIDE (Eliminates 20–70 ms Human Chord-Stagger Dead Zone!):
          // Even just 1 hop (16ms) after L struck, if H jumps >= +4.5 dB (or >= +3.2 dB when expected!)
          // while L is flat/falling, H is a genuine staggered chord note (e.g. RH landing after LH)!
          const minStaggerFlux = isExpected ? 3.2 : 4.5;
          const minStaggerDiff = isExpected ? 2.8 : 4.0;
          const isStaggeredIndependentOnset =
            pTr.active &&
            parentAgeMs >= Math.max(16, this.hopMs * 0.9) &&
            bestFluxDb >= minStaggerFlux &&
            bestFluxDb - pFluxDb >= minStaggerDiff;
          // Dying old-parent override: a piano note's upper partials decay faster than its 1f0,
          // so if L is >220 ms old & decaying while H rises (>1.8dB) and towers >1.65x above L's dying 1f0
          // (or >2.2x regardless of flux, e.g. new G3 over dying G2), or a brand-new chord just landed over
          // a >=350ms decaying previous-chord bass note (e.g. B3 in Cmaj7 after G7), H is a fresh chord tone!
          const pC0 = (parentMidi - CQT_BASE_MIDI) * CQT_BINS_PER_SEMITONE;
          const pCenterRaw = pC0 >= 0 && pC0 < CQT_NUM_BINS ? cqt.raw[pC0] : pCurRaw;
          const towersOverDyingParent =
            parentIsDecaying &&
            parentAgeMs >= 220 &&
            best.f0SnrDb >= 7.0 &&
            (best.f0Raw > pCurRaw * 2.2 ||
              (best.f0Raw > pCurRaw * 1.65 && (bestFluxDb >= 1.8 || trBest.presentFrames >= 1)) ||
              (parentAgeMs >= 350 &&
                hasRecentChordOnset &&
                picked.length >= 1 &&
                best.f0SnrDb >= 7.5 &&
                best.f0Raw > pCenterRaw * 1.25));
          if (
            isStaggeredIndependentOnset ||
            towersOverDyingParent ||
            (parentIsDecaying && bestFluxDb >= (isExpected ? 3.0 : 4.2))
          ) {
            continue;
          }

          // If H is already active (independently triggered earlier), keep sustaining!
          if (trBest.active) {
            continue;
          }

          // JOINT KL-NMF + BENETOS/DIXON VERIFICATION:
          // Uses relaxed acoustic bar when Score expects H, but NEVER passes a pure solo bass overtone
          // (prevents striking only low G3 from double-counting as mid G4 in two-hand pieces!).
          if (
            (hDelta === 12 || hDelta === 19 || hDelta === 24) &&
            this.isConfirmedHarmonicVoice(pIdx, best.idx, hDelta, cqt, isExpected)
          ) {
            continue;
          }

          // Simultaneous onset harmonic ghost check:
          // On a simultaneous strike (age_L <= 70ms), suppress H if it looks like L's overtone
          // even when Score expects H — real simultaneous octaves/twelfths pass isConfirmedHarmonicVoice above!
          const pSal = pPicked ? pPicked.salience : pTr.peakEnergy;
          const isSimultaneous = !pTr.active || parentAgeMs <= 70;
          const isPrimaryHarmonic = hDelta === 12 || hDelta === 19 || hDelta === 24;
          if (isSimultaneous && (isPrimaryHarmonic || !isExpected)) {
            const pF0 = pPicked ? pPicked.f0Raw : pTr.peakF0;
            const ampRatio = pF0 > 1e-6 ? best.f0Raw / pF0 : 0;
            const maxOvertoneRatio =
              hDelta === 12 ? 2.15 : hDelta === 19 ? 1.45 : hDelta === 24 ? 1.05 : 0.85;
            const hasStrongIndependentResidual =
              !isPrimaryHarmonic &&
              best.matchedHarmonics >= 3 &&
              best.salience >= pSal * 0.45 &&
              best.partials[1] > best.partials[0] * 0.25;

            if (ampRatio <= maxOvertoneRatio && !hasStrongIndependentResidual) {
              suppressedByMidi = parentMidi;
              suppressReason = `Harmonic (${hDelta}st) of ${midiToName(parentMidi)}`;
              break;
            }
          } else if (parentIsDecaying && bestFluxDb < (isExpected ? 3.0 : 4.2)) {
            // Decaying harmonic tail of L with NO fresh independent onset -> suppress (even if expected)!
            suppressedByMidi = parentMidi;
            suppressReason = `Decaying partial of ${midiToName(parentMidi)}`;
            break;
          } else if (!parentIsDecaying && (isPrimaryHarmonic || !isExpected) && best.salience < pSal * 0.35) {
            suppressedByMidi = parentMidi;
            suppressReason = `Sustained partial of ${midiToName(parentMidi)}`;
            break;
          }
        }

        // Harmonic-aware ±1 semitone sidelobe check:
        // ONLY compare against an actual picked/scored neighbor fundamental (NEVER against an unpicked
        // 2*f0 overtone like C4=2*C3 killing B3 in Cmaj7!), and check un-subtracted 2f0!
        if (suppressedByMidi === undefined && !trBest.active && !isExpected) {
          const preP = this.prePartialPool[best.idx];
          const hasIndependent2ndHarmonic =
            Math.max(best.partials[1], preP[1]) >= Math.max(best.f0Energy * 0.25, 0.0020) &&
            (best.matchedHarmonics >= 3 ||
              (this.jointActivations[best.idx] > 0.003 && this.jointUncollided[best.idx] >= 0.25));
          for (let ad = 0; ad < ADJ_DELTAS.length; ad++) {
            const aIdx = best.idx + ADJ_DELTAS[ad];
            if (aIdx < 0 || aIdx >= numNotes) continue;
            const aCand = pickedByIdx[aIdx] ?? roundCandidates[aIdx];
            if (
              aCand &&
              !hasIndependent2ndHarmonic &&
              (aCand.salience > best.salience * 2.8 || aCand.f0Raw > best.f0Raw * 2.6)
            ) {
              suppressedByMidi = this.minMidi + aIdx;
              suppressReason = `Sidelobe of ${midiToName(this.minMidi + aIdx)}`;
              break;
            }
          }
        }

        if (suppressedByMidi !== undefined) {
          this.pickedMask[best.idx] = 2; // mark skipped this frame
          this.subtractKlapuriEnvelope(best, res, cqt.tiltComp, 0.8, false, false, false, false, false);
          if (debugCandidates.length < 10) {
            debugCandidates.push({
              midi: best.midi,
              name: midiToName(best.midi),
              freqHz: Math.round(best.freqHz * 10) * 0.1,
              snrDb: Math.round(best.f0SnrDb * 10) * 0.1,
              salience: Math.round(best.salience * 10000) * 0.0001,
              onsetFluxDb: Math.round(bestFluxDb * 10) * 0.1,
              accepted: false,
              suppressedByMidi,
              reason: suppressReason,
            });
          }
          continue;
        }

        // Accept `best`!
        this.pickedMask[best.idx] = 1;
        picked.push(best);
        pickedByIdx[best.idx] = best;

        // Preserve any acoustically confirmed or already-active upper octave (12st), twelfth (19st),
        // double-octave (24st), fifth's 2f0 (7st), or major-tenth's 2f0 (16st)!
        // IMPORTANT: NEVER preserve 12/19/24 purely from `expectedMidiMask` without acoustic proof —
        // otherwise playing ONLY low G3 in a two-hand score leaks 2*G3 and double-counts as mid G4!
        const parentHeldForStagger = trBest.active && timeMs - trBest.lastOnsetMs >= 40;
        const bestRawFlux = this.rawNoteFluxDb[best.idx];

        const upperOctIdx = best.idx + 12;
        const expOctStaggered =
          upperOctIdx < numNotes &&
          this.expectedMidiMask[upperOctIdx] === 1 &&
          parentHeldForStagger &&
          this.rawNoteFluxDb[upperOctIdx] >= 3.5 &&
          this.rawNoteFluxDb[upperOctIdx] - bestRawFlux >= 2.8;
        const preserveOctave =
          upperOctIdx < numNotes &&
          (this.trackers[upperOctIdx].active ||
            expOctStaggered ||
            this.isConfirmedHarmonicVoice(
              best.idx,
              upperOctIdx,
              12,
              cqt,
              this.expectedMidiMask[upperOctIdx] === 1,
            ));

        const upperTwelfthIdx = best.idx + 19;
        const expTwelfthStaggered =
          upperTwelfthIdx < numNotes &&
          this.expectedMidiMask[upperTwelfthIdx] === 1 &&
          parentHeldForStagger &&
          this.rawNoteFluxDb[upperTwelfthIdx] >= 3.5 &&
          this.rawNoteFluxDb[upperTwelfthIdx] - bestRawFlux >= 2.8;
        const preserveTwelfth =
          upperTwelfthIdx < numNotes &&
          (this.trackers[upperTwelfthIdx].active ||
            expTwelfthStaggered ||
            this.isConfirmedHarmonicVoice(
              best.idx,
              upperTwelfthIdx,
              19,
              cqt,
              this.expectedMidiMask[upperTwelfthIdx] === 1,
            ));

        const upperDoubleOctIdx = best.idx + 24;
        const expDoubleStaggered =
          upperDoubleOctIdx < numNotes &&
          this.expectedMidiMask[upperDoubleOctIdx] === 1 &&
          parentHeldForStagger &&
          this.rawNoteFluxDb[upperDoubleOctIdx] >= 3.5 &&
          this.rawNoteFluxDb[upperDoubleOctIdx] - bestRawFlux >= 2.8;
        const preserveDoubleOctave =
          upperDoubleOctIdx < numNotes &&
          (this.trackers[upperDoubleOctIdx].active ||
            expDoubleStaggered ||
            this.isConfirmedHarmonicVoice(
              best.idx,
              upperDoubleOctIdx,
              24,
              cqt,
              this.expectedMidiMask[upperDoubleOctIdx] === 1,
            ));

        const upperFifthIdx = best.idx + 7;
        const preserveFifthSecond =
          upperFifthIdx < numNotes &&
          this.prePartialPool[upperFifthIdx][0] > 0.0022 &&
          (this.expectedMidiMask[upperFifthIdx] === 1 ||
            this.trackers[upperFifthIdx].active ||
            (jointMaxAct > 0 && this.jointActivations[upperFifthIdx] >= jointMaxAct * 0.16));

        const upperMaj10Idx = best.idx + 16;
        const preserveMajorTenth =
          upperMaj10Idx < numNotes &&
          this.prePartialPool[upperMaj10Idx][0] > 0.0020 &&
          (this.expectedMidiMask[upperMaj10Idx] === 1 ||
            this.trackers[upperMaj10Idx].active ||
            (jointMaxAct > 0 && this.jointActivations[upperMaj10Idx] >= jointMaxAct * 0.12));

        this.subtractKlapuriEnvelope(
          best,
          res,
          cqt.tiltComp,
          1.0,
          preserveOctave,
          preserveTwelfth,
          preserveDoubleOctave,
          preserveFifthSecond,
          preserveMajorTenth,
        );

        if (debugCandidates.length < 10) {
          debugCandidates.push({
            midi: best.midi,
            name: midiToName(best.midi),
            freqHz: Math.round(best.freqHz * 10) * 0.1,
            snrDb: Math.round(best.f0SnrDb * 10) * 0.1,
            salience: Math.round(best.salience * 10000) * 0.0001,
            onsetFluxDb: Math.round(bestFluxDb * 10) * 0.1,
            accepted: true,
            reason: trBest.active ? 'Sustain' : 'Detected',
          });
        }
      }
    }

    // Update noteEnergies visualizer array
    this.noteEnergies.fill(0);
    for (const c of picked) {
      this.noteEnergies[c.idx] = Math.min(1, c.salience * 10);
    }

    // --- Temporal State Machine: Confirmation, Fast Upper-Register Latch, Re-Strike & Release Grace ---
    const events: CqtVoiceNoteEvent[] = [];
    const activeNotes: ActiveDetectedNote[] = [];
    const voices: DetectedVoiceEvent[] = [];
    let peakConfidence = 0;
    let voiceRejectedCount = 0;

    // Release grace ~55ms (at least 3 frames) so fundamentals like F3 never flicker off while ringing
    const releaseGraceFrames = Math.max(3, Math.round(55 / this.hopMs));
    const voiceFilterOn = this.voiceFilterMode !== 'off';
    const isStrictVoice = this.voiceFilterMode === 'strict';
    const activeLock = voiceFilterOn && this.instrumentLock?.locked ? this.instrumentLock : null;
    let activeVoiceCountBefore = 0;
    for (let k = 0; k < this.numNotes; k++) {
      if (this.trackers[k].active) activeVoiceCountBefore++;
    }
    let steadyPickedCount = 0;
    for (let pk = 0; pk < picked.length; pk++) {
      const pc = picked[pk];
      if (pc.midi <= 71) {
        const ptr = this.trackers[pc.idx];
        if (
          ptr.active ||
          (ptr.presentFrames >= 2 && ptr.pendingMaxStepCents <= 6.0) ||
          (Math.abs(pc.centsOffset) <= 10.0 && pc.formantRatio <= 0.85)
        ) {
          steadyPickedCount++;
        }
      }
    }

    for (let i = 0; i < this.numNotes; i++) {
      const midi = this.minMidi + i;
      const tr = this.trackers[i];
      const cand = pickedByIdx[i];
      const curRawF0 = this.rawNoteF0[i];

      if (cand) {
        tr.presentFrames++;
        tr.absentFrames = 0;

        const conf = Math.max(
          0.1,
          Math.min(
            1.0,
            ((cand.f0SnrDb - 5) / 24) * 0.65 + (Math.min(5, cand.matchedHarmonics) / 5) * 0.35,
          ),
        );
        const profile = this.buildHarmonicProfile(cand.partials);
        tr.lastConfidence = conf;
        tr.lastCentsOffset = cand.centsOffset;
        tr.lastFreqHz = cand.freqHz;
        tr.lastFluxDb = cand.fluxDb;
        tr.lastHarmonicProfile = profile;

        // Check fast 2048-window bass/mid preview: if a lower harmonic parent (2f0..6f0) is ALREADY
        // ramping up or re-striking in fastPreview (before 8192 lowFft finishes filling), hold off
        // so the lower fundamental locks in first — UNLESS Joint KL-NMF + Benetos/Dixon already confirmed
        // this upper note as a genuine independent chord voice (or staggered attack)!
        let hasEmergingBassSub = false;
        const isExpectedSelf = this.expectedMidiMask[i] === 1;
        if (!tr.active && midi >= 48) {
          for (let sd = 0; sd < EMERGING_SUB_DELTAS.length; sd++) {
            const subDelta = EMERGING_SUB_DELTAS[sd];
            const subIdx = i - subDelta;
            if (subIdx < 0) continue;
            if (
              (subDelta === 12 || subDelta === 19 || subDelta === 24) &&
              this.isConfirmedHarmonicVoice(subIdx, i, subDelta, cqt, isExpectedSelf)
            ) {
              continue;
            }
            const subMidi = this.minMidi + subIdx;
            if (subMidi > 70) continue;
            const subC0 = (subMidi - CQT_BASE_MIDI) * CQT_BINS_PER_SEMITONE;
            if (subC0 < 1 || subC0 >= CQT_NUM_BINS - 1) continue;
            const subTr = this.trackers[subIdx];
            const rawSub = Math.max(cqt.raw[subC0 - 1], cqt.raw[subC0], cqt.raw[subC0 + 1]);
            const rawSubSnr = Math.max(cqt.snrDb[subC0 - 1], cqt.snrDb[subC0], cqt.snrDb[subC0 + 1]);
            const fp = Math.max(
              cqt.fastPreview[subC0 - 1],
              cqt.fastPreview[subC0],
              cqt.fastPreview[subC0 + 1],
              rawSub,
            );
            const prevFp = Math.max(
              this.prevFastPreview[subC0 - 1],
              this.prevFastPreview[subC0],
              this.prevFastPreview[subC0 + 1],
            );
            const med = cqt.localMedian[subC0];
            // If an adjacent ±1 semitone fundamental is ALREADY active (e.g. active C3 leaking onto
            // inactive B2 in Cmaj7!), verify subC0 is not sitting on its monotonic skirt before holding back B3.
            // On fresh chord attacks (no neighbor active yet), keep full rawSubSnr hold-off so frame-1
            // upper harmonics (D5, C6, F#5, B3, A5) wait cleanly for the bass/mid fundamentals!
            const adjSubActive =
              (subIdx > 0 && this.trackers[subIdx - 1].active) ||
              (subIdx + 1 < this.numNotes && this.trackers[subIdx + 1].active);
            const isRawNotSkirt =
              !adjSubActive ||
              (subC0 >= 2 &&
                subC0 + 2 < CQT_NUM_BINS &&
                rawSub >= cqt.raw[subC0 - 2] * 0.85 &&
                rawSub >= cqt.raw[subC0 + 2] * 0.85);
            const subFastPeakOk =
              subMidi >= 48 ||
              (subC0 >= 3 &&
                subC0 + 3 < CQT_NUM_BINS &&
                fp >= cqt.fastPreview[subC0 - 3] * 0.95 &&
                fp >= cqt.fastPreview[subC0 + 3] * 0.95);
            // Also catch fast mid-register alternating notes (e.g. Fur Elise E4 <-> D#4) where `fp` at D#4
            // is already loud from adjacent E4 skirt, so 2*D#4=D#5 & 3*D#4=A#5 MUST wait for D#4 in 8192!
            const strongMidFastPresent =
              (subDelta === 12 || subDelta === 19) &&
              subMidi >= 54 &&
              subMidi < 70 &&
              fp >= med * 3.5 &&
              fp >= 0.008 &&
              (rawSubSnr >= 2.0 || fp >= prevFp * 0.92);
            const subHasEvidence =
              (rawSubSnr >= 4.5 && isRawNotSkirt) ||
              (subFastPeakOk &&
                fp > prevFp * 1.08 &&
                ((fp > med * 2.0 && fp > 0.0018) ||
                  (fp > prevFp * 1.35 && fp > med * 1.65 && fp > 0.003))) ||
              strongMidFastPresent;
            const subNewlyAttacking =
              !subTr.active && subHasEvidence && fp > med * 1.65 && fp > 0.0014;
            const subRestriking =
              subTr.active &&
              subHasEvidence &&
              ((subFastPeakOk && fp > prevFp * 1.30) || strongMidFastPresent) &&
              fp > med * 2.2 &&
              fp > 0.0018;
            const subInEarlyAttack = subTr.active && timeMs - subTr.lastOnsetMs < 90;
            // Skip hold-off if this note is clearly a staggered RH attack (> +4.5 dB while sub is flat/falling)
            // Use max(8192 raw flux, 2048 fastPreview flux) for sub so a re-striking bass note (e.g. F3)
            // isn't misread as flat while its fast-band 3f0 (C5) jumps ahead of the 8192 window!
            const subFluxDb =
              subTr.prevRawF0 > 1e-6
                ? LOG_TO_DB * Math.log((this.rawNoteF0[subIdx] + 1e-6) / (subTr.prevRawF0 + 1e-6))
                : 0;
            const subFastFluxDb =
              prevFp > 1e-5 ? LOG_TO_DB * Math.log((fp + 1e-5) / (prevFp + 1e-5)) : 0;
            const effSubFlux = Math.max(subFluxDb, subFastFluxDb);
            const selfC0Sub = (midi - CQT_BASE_MIDI) * CQT_BINS_PER_SEMITONE;
            const selfFastCur = Math.max(
              cqt.fastPreview[selfC0Sub - 1],
              cqt.fastPreview[selfC0Sub],
              cqt.fastPreview[selfC0Sub + 1],
            );
            const selfFastPrev = Math.max(
              this.prevFastPreview[selfC0Sub - 1],
              this.prevFastPreview[selfC0Sub],
              this.prevFastPreview[selfC0Sub + 1],
            );
            const selfFastFlux =
              selfFastPrev > 1e-5 ? LOG_TO_DB * Math.log((selfFastCur + 1e-5) / (selfFastPrev + 1e-5)) : 0;
            const effCandFlux = Math.max(cand.fluxDb, selfFastFlux);
            const isStaggeredAboveSub =
              subTr.active &&
              timeMs - subTr.lastOnsetMs >= Math.max(16, this.hopMs * 0.9) &&
              effCandFlux >= (isExpectedSelf ? 3.5 : 4.5) &&
              effCandFlux - effSubFlux >= (isExpectedSelf ? 3.0 : 4.0) &&
              // Guard against a re-striking mid-register note (e.g. E4) leaking 2*E4=E5 before 8192 sees E4 rise
              (!strongMidFastPresent ||
                (cand.partials[1] > cand.f0Energy * 0.25 && effSubFlux <= 1.2));
            if (!isStaggeredAboveSub && (subNewlyAttacking || subRestriking || subInEarlyAttack)) {
              hasEmergingBassSub = true;
              break;
            }
          }
        }
        // Also hold weak low-band (< A#4) onsets ONLY if an adjacent ±1 semitone is FRESHLY attacking
        // (NEVER hold back a newly struck C3 because an old decaying B2 from the previous chord is still ringing,
        // and NEVER hold back a low bass note below C3 from 2048-FFT splash!)
        if (!hasEmergingBassSub && !tr.active && midi >= 48 && midi < 70 && cand.f0SnrDb < 14.0 && this.expectedMidiMask[i] === 0) {
          const selfC0 = (midi - CQT_BASE_MIDI) * CQT_BINS_PER_SEMITONE;
          const selfFp = cqt.fastPreview[selfC0];
          for (let ad = 0; ad < ADJ_DELTAS.length; ad++) {
            const adjDelta = ADJ_DELTAS[ad];
            const aIdx = i + adjDelta;
            if (aIdx < 0 || aIdx >= this.numNotes) continue;
            const aTr = this.trackers[aIdx];
            const neighborIsOldDecaying = aTr.active && timeMs - aTr.lastOnsetMs > 65;
            if (neighborIsOldDecaying) continue;
            const aC0 = (midi + adjDelta - CQT_BASE_MIDI) * CQT_BINS_PER_SEMITONE;
            if (
              aC0 >= 1 &&
              aC0 < CQT_NUM_BINS - 1 &&
              cqt.fastPreview[aC0] > selfFp * 1.15 &&
              cqt.fastPreview[aC0] > 0.004 &&
              (cqt.raw[aC0] > cqt.raw[selfC0] * 1.05 ||
                cqt.fastPreview[aC0] > this.prevFastPreview[aC0] * 1.15)
            ) {
              hasEmergingBassSub = true;
              break;
            }
          }
        }

        if (!tr.active) {
          // Track multi-frame pitch stability, envelope swell, and peak attack flux during pending confirmation!
          const c0Echo = (midi - CQT_BASE_MIDI) * CQT_BINS_PER_SEMITONE;
          const echoCurFast = Math.max(
            cqt.fastPreview[c0Echo - 1],
            cqt.fastPreview[c0Echo],
            cqt.fastPreview[c0Echo + 1],
          );
          const echoPrevFast = Math.max(
            this.prevFastPreview[c0Echo - 1],
            this.prevFastPreview[c0Echo],
            this.prevFastPreview[c0Echo + 1],
          );
          const echoFastFlux =
            echoPrevFast > 1e-5 ? LOG_TO_DB * Math.log((echoCurFast + 1e-5) / (echoPrevFast + 1e-5)) : 0;
          const curOnsetFlux = Math.max(cand.fluxDb, echoFastFlux);
          const curHfFluxDb = this.computeUpperHammerFluxDb(cand, cqt);
          const gridRefCents = activeLock ? this.lockA4CentsOffset : 0;
          const absGridOffsetCents = Math.abs(cand.centsOffset - gridRefCents);

          if (tr.presentFrames === 1) {
            tr.firstPendingCents = cand.centsOffset;
            tr.prevPendingCents = cand.centsOffset;
            tr.prev2PendingCents = cand.centsOffset;
            tr.pendingMaxStepCents = 0;
            tr.pendingOffGridFrames = absGridOffsetCents > 25 ? 1 : 0;
            tr.pendingFirstSeenMs = timeMs;
            tr.pendingPeakFluxDb = curOnsetFlux;
            tr.pendingPeakHfFluxDb = curHfFluxDb;
            tr.pendingPrevFast = echoCurFast;
            tr.pendingSwellFrames = 0;
          } else {
            // Real piano hammer attacks enter the 8192-sample Hann window on frame 1 mixed with broadband
            // impact noise / decaying neighbor skirts, causing a spurious 10-25¢ jump into frame 2 when
            // the true fundamental rises sharply. Re-anchor the glide baseline ONLY on sharp percussive
            // rising attacks (>1.8x f0 jump & >=6.5 dB flux) so slow gliding vocal vowels stay 100% caught!
            const isSharpRisingAttack =
              tr.presentFrames === 2 &&
              cand.f0Raw > tr.prevRawF0 * 1.8 &&
              curOnsetFlux >= 6.5 &&
              cand.f0SnrDb >= 17.0 &&
              absGridOffsetCents <= 14.0 &&
              cand.formantRatio <= (midi <= 55 ? 1.85 : 0.95);
            if (isSharpRisingAttack) {
              tr.firstPendingCents = cand.centsOffset;
              tr.prevPendingCents = cand.centsOffset;
              tr.prev2PendingCents = cand.centsOffset;
              tr.pendingMaxStepCents = 0;
            } else {
              const stepCents = Math.abs(cand.centsOffset - tr.prevPendingCents);
              if (stepCents > tr.pendingMaxStepCents) tr.pendingMaxStepCents = stepCents;
              tr.prev2PendingCents = tr.prevPendingCents;
              tr.prevPendingCents = cand.centsOffset;
            }
            if (absGridOffsetCents > 25) {
              tr.pendingOffGridFrames++;
            } else {
              tr.pendingOffGridFrames = 0;
            }
            if (curOnsetFlux > tr.pendingPeakFluxDb) tr.pendingPeakFluxDb = curOnsetFlux;
            if (curHfFluxDb > tr.pendingPeakHfFluxDb) tr.pendingPeakHfFluxDb = curHfFluxDb;
            // Only measure upward syllable swell AFTER frame 2 (>32ms, once the 42ms high Hann window
            // has already filled from a percussive strike!). Piano hammers are flat/falling by frame 3+;
            // rounded spoken syllables keep swelling upward across frames 3, 4, 5!
            if (tr.presentFrames >= 3 && echoCurFast > tr.pendingPrevFast * 1.12) {
              tr.pendingSwellFrames++;
            }
            tr.pendingPrevFast = echoCurFast;
          }

          // --- 3-Feature Universal Speech-vs-Instrument & Learned Instrument Lock Gate ---
          let blockedAsVoice = false;
          let voiceBlockReason = '';
          let extraVoiceFrames = 0;
          const isExpectedNote = this.expectedMidiMask[i] === 1;
          const isPolyChord = picked.length >= 2;
          // Only treat as true polyphony for loosening speech gates when another voice is ALREADY confirmed active
          // OR >= 3 simultaneous steady low/mid chord voices are present (prevents unconfirmed vocal F1/F2
          // formant harmonics in `picked` from disabling speech rejection!)
          const isConfirmedPoly = activeVoiceCountBefore >= 1 || steadyPickedCount >= 2;

          // Feature 1: Pitch Micro-Glide (|df0/dt| Stationarity) & Equal-Temperament Off-Grid Rejection
          // Applies across vocal fundamentals AND F1/F2 vowel formant harmonic band (F#2..B5 = MIDI 42..83).
          // Fixed-pitch instruments hold steady within ±12¢; conversational speech glides >28¢ over 3 frames
          // or sits consistently >25¢ off equal-temperament semitone centers.
          // Exempt clean low-formant notes converging on-grid beside an already-active ±1..2 semitone piano
          // neighbor (legato trills/melodies like Für Elise E4-D#4 where the decaying neighbor's Hann skirt
          // briefly pulls frame-1 parabolic cents by 10-20¢!).
          const hasActiveCloseNeighbor =
            (i >= 1 && this.trackers[i - 1].active) ||
            (i + 1 < this.numNotes && this.trackers[i + 1].active) ||
            (i >= 2 && this.trackers[i - 2].active) ||
            (i + 2 < this.numNotes && this.trackers[i + 2].active);
          const isCleanLegatoNeighborEntry =
            hasActiveCloseNeighbor &&
            Math.abs(cand.centsOffset) <= 12.0 &&
            cand.f0SnrDb >= 12.0 &&
            cand.formantRatio <= 0.70 &&
            cand.peakToValleyContrastDb >= 10.5 &&
            (!activeLock ||
              (cand.timbreSimilarity >= 0.78 &&
                cand.salience >= activeLock.typicalSalience * 0.42));

          // Real acoustic/sampled piano strikes (like Casio CDP-S360) exhibit sharp percussive attack flux
          // (>= 7 dB) + high SNR (>= 16 dB) + on-grid tuning (<= 14¢) alongside ±10-16¢ unison-string/room wobble.
          // Conversational speech lacks percussive hammer flux, swells slowly, carries high vocal formants,
          // and scores high on the neural speech detector!
          const neuralNotSpeech = neuralOut === null || neuralOut.frameSpeechProb < 0.45;
          const isStrongOnGridPiano =
            !isStrictVoice &&
            neuralNotSpeech &&
            cand.f0SnrDb >= 16.0 &&
            tr.pendingPeakFluxDb >= 7.0 &&
            tr.pendingSwellFrames === 0 &&
            absGridOffsetCents <= 12.0 &&
            cand.matchedHarmonics >= 3 &&
            cand.formantRatio <= (midi <= 55 ? 1.85 : 1.05) &&
            cand.peakToValleyContrastDb >= 6.5 &&
            (!activeLock || cand.timbreSimilarity >= 0.65);

          // Real polyphonic chords & rapid legato melodies (e.g. E4-G4-B4, F4-A4-C5) raise the 1-octave median
          // floor so individual chord members sit at +12..+18 dB SNR with brief frame-1 attack phase wobble (7-16¢)
          // and overlapping harmonic skirts (formantRatio <= 1.35). Strictly require neuralNotSpeech!
          const isOnGridPolyChordStrike =
            !isStrictVoice &&
            neuralNotSpeech &&
            (isPolyChord || isConfirmedPoly) &&
            cand.f0SnrDb >= 12.0 &&
            tr.pendingPeakFluxDb >= 4.5 &&
            tr.pendingSwellFrames === 0 &&
            absGridOffsetCents <= 11.0 &&
            cand.matchedHarmonics >= 2 &&
            cand.formantRatio <= 1.35 &&
            (!activeLock || cand.timbreSimilarity >= 0.65);

          // When the neural head explicitly confirms a clean non-speech piano pitch (frameSpeechProb < 0.22,
          // pitch speechProb < 0.10, and frameProb >= 0.55), allow natural room/unison-string phase wobble
          // (±22¢ step / 28¢ drift) so real piano block chords (E4-G4-B4, F4-A4-C5) aren't killed by Voice glide!
          const nIdxCand = midi - NEURAL_MIN_MIDI;
          const inNeuralCand = nIdxCand >= 0 && nIdxCand < NEURAL_NUM_PITCHES;
          const neuralPitchProb =
            neuralOut !== null && inNeuralCand ? neuralOut.frameProb[nIdxCand] : 0;
          const neuralPitchSpeechProb =
            neuralOut !== null && inNeuralCand ? neuralOut.speechProb[nIdxCand] : 0;
          const isNeuralConfirmedPiano =
            !isStrictVoice &&
            neuralOut !== null &&
            neuralOut.frameSpeechProb < 0.25 &&
            neuralPitchSpeechProb < 0.10 &&
            neuralPitchProb >= 0.55 &&
            cand.f0SnrDb >= 11.0 &&
            absGridOffsetCents <= 24.0 &&
            (!activeLock || cand.timbreSimilarity >= 0.75);

          const isVerifiedPianoAttack =
            isStrongOnGridPiano || isOnGridPolyChordStrike || isNeuralConfirmedPiano;

          if (
            voiceFilterOn &&
            midi >= VOCAL_FUND_MIN_MIDI &&
            midi <= 84 &&
            !isExpectedNote &&
            !isCleanLegatoNeighborEntry
          ) {
            const totalDrift = Math.abs(cand.centsOffset - tr.firstPendingCents);
            const threeFrameDrift =
              tr.presentFrames >= 3 ? Math.abs(cand.centsOffset - tr.prev2PendingCents) : totalDrift;
            const maxAllowedStep = isStrictVoice
              ? 5.2
              : isNeuralConfirmedPiano
                ? 22.0
                : isVerifiedPianoAttack
                  ? 16.0
                  : isConfirmedPoly
                    ? activeLock
                      ? 8.5
                      : 10.5
                    : 6.8;
            const maxAllowedDrift = isStrictVoice
              ? 7.5
              : isNeuralConfirmedPiano
                ? 28.0
                : isVerifiedPianoAttack
                  ? 22.0
                  : isConfirmedPoly
                    ? activeLock
                      ? 11.5
                      : 14.0
                    : 9.8;

            if (
              tr.presentFrames >= 2 &&
              (tr.pendingMaxStepCents > maxAllowedStep ||
                totalDrift > maxAllowedDrift ||
                (!isNeuralConfirmedPiano && threeFrameDrift > 28) ||
                (!isConfirmedPoly && !isPolyChord && tr.pendingOffGridFrames >= 2))
            ) {
              blockedAsVoice = true;
              voiceBlockReason =
                !isConfirmedPoly && !isPolyChord && tr.pendingOffGridFrames >= 2
                  ? `Voice off-grid (${Math.round(absGridOffsetCents)}¢)`
                  : `Voice glide (Δ${Math.round(Math.max(tr.pendingMaxStepCents, totalDrift, threeFrameDrift))}¢)`;
              tr.presentFrames = 1;
              tr.firstPendingCents = cand.centsOffset;
              tr.prevPendingCents = cand.centsOffset;
              tr.prev2PendingCents = cand.centsOffset;
              tr.pendingMaxStepCents = 0;
              tr.pendingOffGridFrames = absGridOffsetCents > 25 ? 1 : 0;
              tr.pendingFirstSeenMs = timeMs;
              tr.pendingSwellFrames = 0;
            }
          }

          if (
            !blockedAsVoice &&
            voiceFilterOn &&
            midi >= VOCAL_FUND_MIN_MIDI &&
            midi <= 84 &&
            !isExpectedNote &&
            !isCleanLegatoNeighborEntry &&
            !isVerifiedPianoAttack &&
            neuralOut !== null
          ) {
            const nIdx = midi - NEURAL_MIN_MIDI;
            const inNeuralRange = nIdx >= 0 && nIdx < NEURAL_NUM_PITCHES;
            const pitchFrameProb = inNeuralRange ? neuralOut.frameProb[nIdx] : 0;
            const pitchSpeechProb = inNeuralRange ? neuralOut.speechProb[nIdx] : 0;
            const perPitchSpeechVeto =
              inNeuralRange &&
              pitchSpeechProb >= 0.72 &&
              pitchFrameProb < 0.15 &&
              cand.fluxDb < 7.5;
            const frameSpeechVeto =
              neuralOut.frameSpeechProb >= 0.62 &&
              pitchFrameProb < 0.25 &&
              (midi > VOCAL_FUND_MAX_MIDI || !inNeuralRange || pitchSpeechProb >= 0.35) &&
              cand.fluxDb < 6.0 &&
              tr.pendingPeakFluxDb < 12.0;
            const isCleanLowBassPiano =
              midi <= 59 &&
              absGridOffsetCents <= 10.0 &&
              cand.peakToValleyContrastDb >= 10.5 &&
              cand.formantRatio <= 1.20 &&
              cand.matchedHarmonics >= 3 &&
              tr.pendingSwellFrames === 0 &&
              pitchSpeechProb < 0.15 &&
              pitchFrameProb >= 0.45 &&
              (!activeLock || cand.timbreSimilarity >= 0.80);
            const highSpeechFrameVeto =
              !isCleanLowBassPiano &&
              neuralOut.frameSpeechProb >= 0.82 &&
              pitchFrameProb < 0.45 &&
              cand.fluxDb < 5.0;
            if (perPitchSpeechVeto || frameSpeechVeto || highSpeechFrameVeto) {
              blockedAsVoice = true;
              voiceBlockReason = `Neural speech (${Math.round(Math.max(neuralOut.frameSpeechProb, pitchSpeechProb) * 100)}%)`;
            }
          }

          if (
            !blockedAsVoice &&
            voiceFilterOn &&
            midi >= VOCAL_FUND_MIN_MIDI &&
            midi <= VOCAL_FUND_MAX_MIDI &&
            !isExpectedNote
          ) {
            const totalDrift = Math.abs(cand.centsOffset - tr.firstPendingCents);
            const riseTimeMs = timeMs - tr.pendingFirstSeenMs;

            // Feature 2: Formant Envelope vs. Monotonic String Decay + Peak-to-Valley Harmonic Contrast
            // Spoken vowels exhibit broad F1/F2 formants with elevated interharmonic energy at (n+0.5)*f0;
            // require median Peak-to-Valley Contrast >= 9 dB across partials n = 1..4 on normal vocal-band onsets,
            // while allowing reverberant living-room decay tails (down to 4.0 dB) on crisp +21 dB percussive strikes!
            const minValleyDb =
              !isStrictVoice &&
              cand.f0SnrDb >= 21.0 &&
              tr.pendingPeakFluxDb >= 7.5 &&
              tr.pendingSwellFrames === 0 &&
              absGridOffsetCents <= 12.0 &&
              cand.matchedHarmonics >= 3 &&
              cand.formantRatio <= 0.95
                ? 4.0
                : 9.0;
            const lowValleyContrast = !isPolyChord && cand.peakToValleyContrastDb < minValleyDb;
            if (lowValleyContrast) {
              blockedAsVoice = true;
              voiceBlockReason = `Low harmonic contrast (${cand.peakToValleyContrastDb.toFixed(1)} dB)`;
              tr.presentFrames = 1;
              tr.firstPendingCents = cand.centsOffset;
              tr.prevPendingCents = cand.centsOffset;
              tr.prev2PendingCents = cand.centsOffset;
              tr.pendingMaxStepCents = 0;
              tr.pendingSwellFrames = 0;
            }

            const isStrongBassSoundboard =
              !isStrictVoice &&
              midi <= 55 &&
              cand.f0SnrDb >= 20.0 &&
              absGridOffsetCents <= 14.0 &&
              cand.matchedHarmonics >= 4 &&
              tr.pendingPeakFluxDb >= 7.0 &&
              tr.pendingSwellFrames === 0;
            const formantLim = isStrongBassSoundboard
              ? 1.95
              : isOnGridPolyChordStrike || isNeuralConfirmedPiano
                ? 1.35
                : isConfirmedPoly
                  ? isStrictVoice
                    ? 1.10
                    : activeLock
                      ? 1.18
                      : 1.50
                  : isStrictVoice
                    ? 0.72
                    : 0.88;
            const upperMaxLim = isStrongBassSoundboard
              ? 1.95
              : isOnGridPolyChordStrike || isNeuralConfirmedPiano
                ? 1.35
                : isConfirmedPoly
                  ? isStrictVoice
                    ? 1.05
                    : activeLock
                      ? 1.12
                      : 1.38
                  : isStrictVoice
                    ? 0.74
                    : 0.86;
            const isFormantBulge =
              cand.formantRatio > formantLim || cand.maxUpperOverBase > upperMaxLim;

            // Chirp-smeared / noisy harmonic flanks: only evaluate once the 8192 window has settled
            // (cand.f0Raw >= echoCurFast * 0.65) so a crisp piano bass attack never looks broadened!
            const windowSettled = cand.f0Raw >= echoCurFast * 0.65;
            const isSmearedVoice =
              !isConfirmedPoly &&
              windowSettled &&
              cand.harmonicSharpness < (isStrictVoice ? 0.54 : 0.45);

            // Feature 3: Percussive Onset Sharpness vs. Slow Vocal Vowel Swell (>70ms rise + drifting f0)
            const isSyllableSwell =
              !isConfirmedPoly &&
              !isNeuralConfirmedPiano &&
              tr.pendingPeakHfFluxDb < 9.0 &&
              (tr.pendingSwellFrames >= 2 ||
                (riseTimeMs > 70 &&
                  echoCurFast > tr.pendingPrevFast * 1.04 &&
                  tr.pendingPeakHfFluxDb < 4.0));

            if (
              !blockedAsVoice &&
              isSyllableSwell &&
              (totalDrift > 5.0 || tr.pendingMaxStepCents > 4.0 || tr.pendingPeakHfFluxDb < 3.5)
            ) {
              blockedAsVoice = true;
              voiceBlockReason = `Vocal swell (${Math.round(riseTimeMs)}ms, HF ${tr.pendingPeakHfFluxDb.toFixed(1)}dB)`;
              tr.presentFrames = 1;
              tr.firstPendingCents = cand.centsOffset;
              tr.prevPendingCents = cand.centsOffset;
              tr.prev2PendingCents = cand.centsOffset;
              tr.pendingMaxStepCents = 0;
              tr.pendingSwellFrames = 0;
            } else if (!blockedAsVoice && isFormantBulge) {
              // Strong vocal formant bulge: demand >= 80ms rock-steady hold!
              const formStepLim = isVerifiedPianoAttack ? 11.0 : 4.0;
              const formDriftLim = isVerifiedPianoAttack ? 15.0 : 5.5;
              extraVoiceFrames = Math.max(extraVoiceFrames, Math.max(5, Math.round(80 / this.hopMs)));
              if (tr.presentFrames >= 2 && (tr.pendingMaxStepCents > formStepLim || totalDrift > formDriftLim)) {
                blockedAsVoice = true;
                voiceBlockReason = `Voice formant (${cand.formantRatio.toFixed(2)})`;
                tr.presentFrames = 1;
                tr.firstPendingCents = cand.centsOffset;
                tr.prevPendingCents = cand.centsOffset;
                tr.prev2PendingCents = cand.centsOffset;
                tr.pendingMaxStepCents = 0;
                tr.pendingSwellFrames = 0;
              }
            } else if (!blockedAsVoice && isSmearedVoice) {
              extraVoiceFrames = Math.max(extraVoiceFrames, Math.max(4, Math.round(64 / this.hopMs)));
              if (tr.presentFrames >= 2 && (tr.pendingMaxStepCents > 4.2 || totalDrift > 5.5)) {
                blockedAsVoice = true;
                voiceBlockReason = `Broad speech peak (${cand.harmonicSharpness.toFixed(2)})`;
                tr.presentFrames = 1;
                tr.firstPendingCents = cand.centsOffset;
                tr.prevPendingCents = cand.centsOffset;
                tr.prev2PendingCents = cand.centsOffset;
                tr.pendingMaxStepCents = 0;
                tr.pendingSwellFrames = 0;
              }
            }

            // 5. Learned Instrument Lock ("Find the instrument once and stick to it!")
            if (!blockedAsVoice && activeLock) {
              const centsFromLockedGrid = Math.abs(cand.centsOffset - this.lockA4CentsOffset);
              const offLockedGrid = centsFromLockedGrid > (isStrictVoice ? 14 : 19);
              const simLim = isPolyChord
                ? isStrictVoice
                  ? 0.78
                  : 0.72
                : isStrictVoice
                  ? 0.85
                  : 0.78;
              const timbreMismatch = cand.timbreSimilarity < simLim;
              const swellVsPercussive = activeLock.isPercussive && isSyllableSwell;
              // Even when a piano note is ringing (picked.length === 2), reject quiet voices far below the piano!
              const quietVsInstrument =
                picked.length <= 2 &&
                activeLock.typicalSalience > 0.015 &&
                cand.salience < activeLock.typicalSalience * (isStrictVoice ? 0.36 : 0.28);

              const lockStrikes =
                (offLockedGrid ? 1 : 0) +
                (timbreMismatch ? 1 : 0) +
                (swellVsPercussive ? 1 : 0) +
                (quietVsInstrument ? 1 : 0) +
                (isFormantBulge ? 2 : 0) +
                (isSmearedVoice ? 1 : 0);

              if (lockStrikes >= 2) {
                extraVoiceFrames = Math.max(extraVoiceFrames, Math.max(6, Math.round(96 / this.hopMs)));
                if (
                  (isFormantBulge && timbreMismatch) ||
                  (lockStrikes >= 3 && (isFormantBulge || isSmearedVoice || offLockedGrid || quietVsInstrument)) ||
                  (tr.presentFrames >= 2 && (tr.pendingMaxStepCents > 3.5 || totalDrift > 4.8))
                ) {
                  blockedAsVoice = true;
                  voiceBlockReason = `Non-instrument (${activeLock.label} lock)`;
                  tr.presentFrames = 1;
                  tr.firstPendingCents = cand.centsOffset;
                  tr.prevPendingCents = cand.centsOffset;
                  tr.pendingMaxStepCents = 0;
                  tr.pendingSwellFrames = 0;
                }
              } else if (lockStrikes === 1 && picked.length <= 2) {
                extraVoiceFrames = Math.max(extraVoiceFrames, Math.max(4, Math.round(64 / this.hopMs)));
                if (tr.presentFrames >= 2 && (tr.pendingMaxStepCents > 4.2 || totalDrift > 5.8)) {
                  blockedAsVoice = true;
                  voiceBlockReason = `Voice drift (${activeLock.label} lock)`;
                  tr.presentFrames = 1;
                  tr.firstPendingCents = cand.centsOffset;
                  tr.prevPendingCents = cand.centsOffset;
                  tr.pendingMaxStepCents = 0;
                  tr.pendingSwellFrames = 0;
                }
              }
            } else if (!blockedAsVoice && !isPolyChord) {
              // Before instrument lock: require 4 steady frames (~64ms) for solo vocal-band notes
              // that sit off-grid (>16¢) or swell past frame 3, while crisp centered piano notes stay 2 frames!
              if (Math.abs(cand.centsOffset) > 16 || isSyllableSwell) {
                extraVoiceFrames = Math.max(extraVoiceFrames, Math.max(4, Math.round(64 / this.hopMs)));
              }
            }
          }

          if (blockedAsVoice) {
            voiceRejectedCount++;
            if (debugCandidates.length < 10) {
              debugCandidates.push({
                midi: cand.midi,
                name: midiToName(cand.midi),
                freqHz: Math.round(cand.freqHz * 10) * 0.1,
                snrDb: Math.round(cand.f0SnrDb * 10) * 0.1,
                salience: Math.round(cand.salience * 10000) * 0.0001,
                onsetFluxDb: Math.round(tr.pendingPeakFluxDb * 10) * 0.1,
                accepted: false,
                reason: voiceBlockReason || 'Voice rejected',
              });
            }
          }

          // Prevent an overtone (e.g. D3 = 2*D2, G4 = 2*G3, D6 = 3*G4) from confirming BEFORE its already-picked
          // lower fundamental finishes confirming (even when Score expects it, unless acoustically confirmed!)
          let hasUnconfirmedLowerParent = false;
          if (midi >= 48) {
            const maxUd = midi >= 79 ? UPPER_PARENT_DELTAS.length : 1; // check 12st octave for all notes; 12/19/24 for >= G5
            for (let ud = 0; ud < maxUd; ud++) {
              const subDelta = UPPER_PARENT_DELTAS[ud];
              const pIdx = i - subDelta;
              if (
                pIdx >= 0 &&
                ((pickedByIdx[pIdx] !== null && !this.trackers[pIdx].active) ||
                  (midi >= 79 && (pickedByIdx[pIdx] !== null || this.trackers[pIdx].active)))
              ) {
                if (!this.isConfirmedHarmonicVoice(pIdx, i, subDelta, cqt, isExpectedNote)) {
                  hasUnconfirmedLowerParent = true;
                  break;
                }
              }
            }
          }

          // Single-frame fast-transient latch for upper notes (C5–C6; >= C#6 requires 2 harmonics to reject glass clinks!).
          // When voiceFilterOn is active, require on-grid tuning (<= 12¢), percussive attack flux (>= 6.5 dB),
          // and non-speech neural gating so sweeping high-register human voices/whistles wait 1 hop (16 ms)
          // for Feature 1 pitch-glide verification instead of leaking on Frame 1!
          const upperNeuralIdx = midi - NEURAL_MIN_MIDI;
          const upperNeuralSpeechFlag =
            neuralOut !== null &&
            neuralOut.frameSpeechProb >= 0.60 &&
            (upperNeuralIdx < 0 ||
              upperNeuralIdx >= NEURAL_NUM_PITCHES ||
              neuralOut.frameProb[upperNeuralIdx] < 0.25);
          const upperVoiceSafe =
            !voiceFilterOn ||
            isExpectedNote ||
            (midi <= 84
              ? absGridOffsetCents <= 12.0 && cand.fluxDb >= 6.5 && !upperNeuralSpeechFlag
              : absGridOffsetCents <= 10.0 &&
                cand.fluxDb >= 8.5 &&
                cand.matchedHarmonics >= 2 &&
                !(neuralOut !== null && neuralOut.frameSpeechProb >= 0.45));
          const fastUpperLatch =
            !blockedAsVoice &&
            midi >= 72 &&
            upperVoiceSafe &&
            !hasEmergingBassSub &&
            !hasUnconfirmedLowerParent &&
            (midi <= 84
              ? (cand.f0SnrDb >= 14.0 && cand.matchedHarmonics >= 1) ||
                (cand.f0SnrDb >= 10.0 && cand.matchedHarmonics >= 2)
              : cand.f0SnrDb >= 12.0 && cand.matchedHarmonics >= 2);

          // Vocal-band notes (F#2..G4) & C2-D2 rumble zone MUST confirm across >= 2 frames when voiceFilterOn so pitch glide/sweep is checked!
          // Upper-mid notes (G#4..C6) also defer to 2-frame pitch-glide verification unless crisp, on-grid (<= 10¢), and non-speech!
          const fastCrispVoiceSafe =
            !voiceFilterOn ||
            isExpectedNote ||
            (midi > 38 && midi < VOCAL_FUND_MIN_MIDI) ||
            (midi > VOCAL_FUND_MAX_MIDI &&
              absGridOffsetCents <= 10.0 &&
              cand.fluxDb >= 9.0 &&
              !upperNeuralSpeechFlag);
          const fastCrispStrike =
            !blockedAsVoice &&
            fastCrispVoiceSafe &&
            !hasEmergingBassSub &&
            !hasUnconfirmedLowerParent &&
            cand.f0SnrDb >= 16.0 &&
            cand.matchedHarmonics >= 3 &&
            cand.fluxDb >= 5.0 &&
            Math.abs(cand.centsOffset) <= 18;

          const baseConfirmFrames =
            hasEmergingBassSub || hasUnconfirmedLowerParent
              ? Math.max(6, Math.round(96 / this.hopMs))
              : midi < 48 && cand.f0SnrDb < 14.0
                ? Math.max(3, Math.round(40 / this.hopMs))
                : Math.max(2, Math.round(24 / this.hopMs));
          const reqConfirmFrames =
            extraVoiceFrames > baseConfirmFrames ? extraVoiceFrames : baseConfirmFrames;

          // Guard against weak echo rebound shortly after noteOff
          const sinceOff = timeMs - tr.lastNoteOffMs;
          const isEchoRebound =
            sinceOff < (this.echoGuard === 'strong' ? 560 : 400) &&
            cand.salience <
              tr.peakEnergy *
                (this.echoGuard === 'strong' ? 0.62 : cand.f0SnrDb >= 7.5 ? 0.22 : 0.34) &&
            Math.max(cand.fluxDb, echoFastFlux) < 4.2;

          const lowSweepDrift = Math.abs(cand.centsOffset - tr.firstPendingCents);
          const isLowSweep =
            voiceFilterOn &&
            midi <= 38 &&
            !isExpectedNote &&
            tr.presentFrames >= 2 &&
            (tr.pendingMaxStepCents > 10.5 || lowSweepDrift > 14.0);
          if (isLowSweep) {
            tr.presentFrames = 1;
            tr.firstPendingCents = cand.centsOffset;
            tr.prevPendingCents = cand.centsOffset;
            tr.pendingMaxStepCents = 0;
            tr.pendingSwellFrames = 0;
          }
          const isLowRumbleThump =
            isLowSweep ||
            (voiceFilterOn &&
              midi <= 38 &&
              !isExpectedNote &&
              (cand.matchedHarmonics < 3 ||
                cand.f0SnrDb < 10.5 ||
                cand.formantRatio > 0.90 ||
                cand.maxUpperOverBase > 0.88));

          if (
            !blockedAsVoice &&
            !isLowRumbleThump &&
            !isEchoRebound &&
            (fastUpperLatch || fastCrispStrike || tr.presentFrames >= reqConfirmFrames)
          ) {
            const p23Init = cand.partials[1] + cand.partials[2];
            tr.active = true;
            tr.onsetTimeMs = timeMs;
            tr.lastOnsetMs = timeMs;
            tr.sustainHoldUntilMs = timeMs + BEAT_SUSTAIN_HOLD_MS;
            tr.peakEnergy = cand.salience;
            tr.minEnergySincePeak = cand.salience;
            tr.peakF0 = cand.f0Energy;
            tr.minF0SincePeak = cand.f0Energy;
            tr.peakRawF0 = curRawF0;
            tr.minRawF0SincePeak = curRawF0;
            tr.peakP23 = p23Init;
            tr.minP23SincePeak = p23Init;
            tr.prevP23 = p23Init;
            tr.prev2P23 = p23Init;
            tr.activeRisingFrames = 0;
            tr.recentHammerImpulseAtMs = -10000;
            tr.lastBroadbandHammerDb = 0;
            tr.fastLowFrames = 0;
            tr.fastLowTriggered = false;
            tr.inAttack = true;
            tr.hasDecayed = false;

            const voice: DetectedVoiceEvent = {
              midi,
              freqHz: cand.freqHz,
              confidence: conf,
              onsetFluxDb: Math.max(cand.fluxDb, tr.pendingPeakFluxDb),
              harmonicProfile: profile,
              instrumentTrackId: this.instrumentTrackId,
              salience: cand.salience,
              snrDb: cand.f0SnrDb,
            };
            events.push({
              type: 'noteOn',
              midi,
              name: midiToName(midi),
              timeMs,
              velocity: Math.min(1, Math.max(0.15, Math.sqrt(cand.salience * 4.2))),
              confidence: conf,
              centsOffset: cand.centsOffset,
              voice,
            });
          }
        } else {
          // Already active: update beat-proof 110ms peak-hold sustain follower & check true hammer re-strike!
          const curP23 = cand.partials[1] + cand.partials[2];
          if (
            cand.f0SnrDb >= (activeVoiceCountBefore >= 2 ? 7.0 : 8.0) &&
            curRawF0 >= tr.peakRawF0 * (activeVoiceCountBefore >= 2 ? 0.12 : 0.24)
          ) {
            tr.sustainHoldUntilMs = timeMs + BEAT_SUSTAIN_HOLD_MS;
          }
          const sinceLast = timeMs - tr.lastOnsetMs;
          // If this note entered via the fast 2048-window solo low-band onset path, let `inAttack`
          // track cleanly until the 8192 window catches up (~120 ms) before exiting attack phase.
          const maxAttackMs = tr.fastLowTriggered ? 130 : 85;
          if (tr.inAttack) {
            if (cand.f0Energy >= tr.peakF0 * 0.96 && sinceLast < maxAttackMs) {
              if (cand.f0Energy > tr.peakF0) tr.peakF0 = cand.f0Energy;
              tr.minF0SincePeak = tr.peakF0;
            } else {
              tr.inAttack = false;
              tr.fastLowTriggered = false;
              tr.minF0SincePeak = cand.f0Energy;
            }
            if (curRawF0 > tr.peakRawF0) tr.peakRawF0 = curRawF0;
            tr.minRawF0SincePeak = Math.min(tr.peakRawF0, curRawF0);
            if (cand.salience > tr.peakEnergy) tr.peakEnergy = cand.salience;
            tr.minEnergySincePeak = Math.min(tr.peakEnergy, cand.salience);
            if (curP23 > tr.peakP23) tr.peakP23 = curP23;
            tr.minP23SincePeak = Math.min(tr.peakP23, curP23);
            tr.activeRisingFrames = 0;
          } else {
            if (cand.f0Energy < tr.minF0SincePeak) tr.minF0SincePeak = cand.f0Energy;
            if (curRawF0 < tr.minRawF0SincePeak) tr.minRawF0SincePeak = curRawF0;
            if (cand.salience < tr.minEnergySincePeak) tr.minEnergySincePeak = cand.salience;
            if (curP23 < tr.minP23SincePeak) tr.minP23SincePeak = curP23;
            if (
              tr.minF0SincePeak < tr.peakF0 * 0.88 ||
              tr.minRawF0SincePeak < tr.peakRawF0 * 0.88 ||
              tr.minEnergySincePeak < tr.peakEnergy * 0.88 ||
              tr.minP23SincePeak < tr.peakP23 * 0.86
            ) {
              tr.hasDecayed = true;
            }

            const c0Self = (midi - CQT_BASE_MIDI) * CQT_BINS_PER_SEMITONE;
            const curFast = Math.max(
              cqt.fastPreview[c0Self - 1],
              cqt.fastPreview[c0Self],
              cqt.fastPreview[c0Self + 1],
            );
            const prevFast = Math.max(
              this.prevFastPreview[c0Self - 1],
              this.prevFastPreview[c0Self],
              this.prevFastPreview[c0Self + 1],
            );
            const fastJumpDb =
              prevFast > 1e-5 ? LOG_TO_DB * Math.log((curFast + 1e-5) / (prevFast + 1e-5)) : 0;

            // Track consecutive rising frames on the fast 2048-sample / salience envelope:
            // Smooth 2-8 Hz sinusoidal acoustic beating climbs for 5-9 consecutive frames, whereas a
            // crisp hammer re-strike spikes on broadband HF & upper partials within 1-4 frames!
            const prevRisingFrames = tr.activeRisingFrames;
            if (
              curFast > prevFast * 1.03 ||
              cand.salience > tr.prevSal * 1.03 ||
              curP23 > tr.prevP23 * 1.04
            ) {
              tr.activeRisingFrames++;
              if (tr.activeRisingFrames >= 5) {
                tr.recentHammerImpulseAtMs = -10000;
                tr.lastBroadbandHammerDb = 0;
              }
            } else {
              if (prevRisingFrames >= 5) {
                tr.recentHammerImpulseAtMs = -10000;
                tr.lastBroadbandHammerDb = 0;
              }
              tr.activeRisingFrames = 0;
            }

            // Check if a lower harmonic parent just struck (or a ±1st neighbor is active / attacking!)
            let neighborOrParentJustAttacked = false;
            let hasActiveSemitoneNeighbor = false;
            for (let hd = 0; hd < SUB_DELTAS_OCT_TWELFTH.length; hd++) {
              const hDelta = SUB_DELTAS_OCT_TWELFTH[hd];
              const pIdx = i - hDelta;
              if (pIdx >= 0) {
                const pTr = this.trackers[pIdx];
                if (
                  ((pTr.active && timeMs - pTr.lastOnsetMs <= Math.max(55, this.hopMs * 2)) ||
                    (pickedByIdx[pIdx] !== null && !pTr.active)) &&
                  !this.isConfirmedHarmonicVoice(pIdx, i, hDelta, cqt)
                ) {
                  neighborOrParentJustAttacked = true;
                  break;
                }
              }
            }
            for (let ad = 0; ad < ADJ_DELTAS.length; ad++) {
              const adjDelta = ADJ_DELTAS[ad];
              const aIdx = i + adjDelta;
              if (aIdx < 0 || aIdx >= this.numNotes) continue;
              const aTr = this.trackers[aIdx];
              const aC0 = (midi + adjDelta - CQT_BASE_MIDI) * CQT_BINS_PER_SEMITONE;
              const aCenterRaw = aC0 >= 1 && aC0 < CQT_NUM_BINS - 1 ? cqt.raw[aC0] : 0;
              const aCenterFast = aC0 >= 1 && aC0 < CQT_NUM_BINS - 1 ? cqt.fastPreview[aC0] : 0;
              const aIsPeak =
                aC0 >= 1 &&
                aC0 < CQT_NUM_BINS - 1 &&
                aCenterRaw >= cqt.raw[aC0 - 1] &&
                aCenterRaw >= cqt.raw[aC0 + 1];
              if (
                aTr.active ||
                (aIsPeak && aCenterRaw > curRawF0 * 0.72 && aCenterRaw > 0.0025) ||
                (aCenterFast > curFast * 0.92 && aCenterFast > 0.015)
              ) {
                hasActiveSemitoneNeighbor = true;
              } else if (
                !neighborOrParentJustAttacked &&
                pickedByIdx[aIdx] !== null &&
                pickedByIdx[aIdx]!.f0Raw > curRawF0 * 0.65 &&
                curRawF0 < tr.prevRawF0 * 1.45
              ) {
                neighborOrParentJustAttacked = true;
              }
            }

            const prevMinF0 = Math.min(
              tr.prevF0 > 0 ? tr.prevF0 : cand.f0Energy,
              tr.prev2F0 > 0 ? tr.prev2F0 : cand.f0Energy,
            );
            const prevMinRaw = Math.min(
              tr.prevRawF0 > 0 ? tr.prevRawF0 : curRawF0,
              tr.prev2RawF0 > 0 ? tr.prev2RawF0 : curRawF0,
            );
            const prevMinSal = Math.min(
              tr.prevSal > 0 ? tr.prevSal : cand.salience,
              tr.prev2Sal > 0 ? tr.prev2Sal : cand.salience,
            );
            const prevMinP23 = Math.min(
              tr.prevP23 > 0 ? tr.prevP23 : curP23,
              tr.prev2P23 > 0 ? tr.prev2P23 : curP23,
            );
            const f0JumpDb =
              prevMinF0 > 1e-6 ? LOG_TO_DB * Math.log((cand.f0Energy + 1e-6) / (prevMinF0 + 1e-6)) : 0;
            const rawJumpDb =
              prevMinRaw > 1e-6 ? LOG_TO_DB * Math.log((curRawF0 + 1e-6) / (prevMinRaw + 1e-6)) : 0;
            const rawValleyJumpDb =
              tr.minRawF0SincePeak > 1e-6
                ? LOG_TO_DB * Math.log((curRawF0 + 1e-6) / (tr.minRawF0SincePeak + 1e-6))
                : 0;
            const salJumpDb =
              prevMinSal > 1e-6 ? LOG_TO_DB * Math.log((cand.salience + 1e-6) / (prevMinSal + 1e-6)) : 0;
            const valleyJumpDb =
              tr.minF0SincePeak > 1e-6
                ? LOG_TO_DB * Math.log((cand.f0Energy + 1e-6) / (tr.minF0SincePeak + 1e-6))
                : 0;
            const salValleyJumpDb =
              tr.minEnergySincePeak > 1e-6
                ? LOG_TO_DB * Math.log((cand.salience + 1e-6) / (tr.minEnergySincePeak + 1e-6))
                : 0;
            const p23JumpDb =
              prevMinP23 > 1e-6 ? LOG_TO_DB * Math.log((curP23 + 1e-6) / (prevMinP23 + 1e-6)) : 0;
            const singleHopP23Db =
              tr.prevP23 > 1e-6 ? LOG_TO_DB * Math.log((curP23 + 1e-6) / (tr.prevP23 + 1e-6)) : 0;

            // Single-hop first-derivative dE/dt impulse + Broadband/Multi-Partial Hammer-Transient check:
            // Acoustic beating (2-8 Hz, ±5 dB) produces a smooth multi-frame cosine swell (<= 1.6 dB/hop
            // over 6-9 rising frames) with NO broadband 1.2-5kHz hammer click!
            // Note: for low-band polyphonic chords (< C4 with >=2 active voices), the 2048-sample
            // `fastPreview` mainlobe (47 Hz) overlaps chord thirds (e.g. C3+E3 = 34 Hz apart), so exclude
            // `fastJumpDb` from the hammer slope check on low chords!
            const singleHopRawDb =
              tr.prevRawF0 > 1e-6 ? LOG_TO_DB * Math.log((curRawF0 + 1e-6) / (tr.prevRawF0 + 1e-6)) : 0;
            const singleHopSalDb =
              tr.prevSal > 1e-6 ? LOG_TO_DB * Math.log((cand.salience + 1e-6) / (tr.prevSal + 1e-6)) : 0;
            const usableFastJumpDb = midi < 60 && activeVoiceCountBefore >= 2 ? 0 : fastJumpDb;
            const peakSingleHopDb = Math.max(
              singleHopRawDb,
              usableFastJumpDb,
              singleHopSalDb,
              singleHopP23Db,
            );
            const upperHammerFluxDb = this.computeUpperHammerFluxDb(cand, cqt);
            const broadbandHfDb = this.lastBroadbandHfDb;
            const multiPartialFluxDb = this.lastMultiPartialFluxDb;
            const hopScaleFactor = Math.max(1.0, this.hopMs / 10.67);
            const impulseSlopeMin = 2.8 * Math.min(1.25, hopScaleFactor);

            const strongHammerBurst =
              (multiPartialFluxDb >= 11.0 &&
                (broadbandHfDb >= 3.5 || cqt.globalFluxRatio >= 2.5)) ||
              (broadbandHfDb >= 6.5 && multiPartialFluxDb >= 5.5);
            const frameHasHammerImpulse =
              tr.activeRisingFrames <= 4 &&
              (strongHammerBurst ||
                (broadbandHfDb >= 5.5 && (peakSingleHopDb >= 2.0 || p23JumpDb >= 3.8)) ||
                (multiPartialFluxDb >= 4.0 && peakSingleHopDb >= impulseSlopeMin) ||
                (upperHammerFluxDb >= 4.2 && peakSingleHopDb >= 4.0));
            const bridgeWindowMs = tr.lastBroadbandHammerDb >= 6.5 ? 125 : 65;
            if (frameHasHammerImpulse) {
              tr.recentHammerImpulseAtMs = timeMs;
              const burstStrength = Math.max(broadbandHfDb, strongHammerBurst ? 7.0 : 0);
              if (burstStrength > tr.lastBroadbandHammerDb) {
                tr.lastBroadbandHammerDb = burstStrength;
              }
            } else if (timeMs - tr.recentHammerImpulseAtMs > bridgeWindowMs) {
              tr.lastBroadbandHammerDb = 0;
            }
            const hasHammerImpulse =
              tr.activeRisingFrames <= 4 &&
              (frameHasHammerImpulse || timeMs - tr.recentHammerImpulseAtMs <= bridgeWindowMs);

            // Require actual physical un-whitened raw energy growth over decay valley AND clean SNR
            // (or strong +4.5 dB raw 1f0 jump) so dying 800ms tails bumped by another chord's transient
            // NEVER hallucinate false re-strikes!
            const hasPhysicalRawRise =
              curRawF0 > tr.prevRawF0 * 1.03 &&
              curRawF0 >= tr.minRawF0SincePeak * 1.25 &&
              (cand.f0SnrDb >= 10.5 || rawJumpDb >= 4.5);

            // Physical piano repeated notes can strike ~180° out of phase with their own decaying tail,
            // flattening or dipping 1f0 while the felt-hammer broadband burst (1.2-5kHz) and upper
            // partials (2f0+3f0) explode sharply by >= +4.5 dB within 2 hops!
            const isOutOfPhaseRestrike =
              (cand.f0SnrDb >= 6.5 &&
                cand.salience > tr.prevSal * 1.08 &&
                cand.salience >= tr.peakEnergy * 0.36 &&
                (salJumpDb >= 7.5 || salValleyJumpDb >= 8.0)) ||
              (cand.f0SnrDb >= 8.0 &&
                tr.activeRisingFrames <= 4 &&
                (Math.max(broadbandHfDb, tr.lastBroadbandHammerDb) >= 6.0 ||
                  (multiPartialFluxDb >= 7.0 && (hasActiveSemitoneNeighbor || cqt.globalFluxRatio >= 1.8))) &&
                curP23 >= tr.peakP23 * 0.36 &&
                p23JumpDb >= 4.5);

            // When an adjacent ±1 semitone is simultaneously active or attacking (e.g. B2+C3 7.3 Hz beat,
            // OR legato Für Elise E4 <-> D#4 trill!), block slow 1f0 beating wobble while letting crisp
            // upper-partial hammer re-strikes (p23JumpDb >= 4.5 + multiPartialFluxDb >= 6.0) pass cleanly!
            const passesBeatingGuard =
              !hasActiveSemitoneNeighbor ||
              (rawJumpDb >= 5.5 && salJumpDb >= 4.5 && curRawF0 >= tr.peakRawF0 * 0.50) ||
              (hasHammerImpulse &&
                sinceLast >= 175 &&
                curP23 >= tr.peakP23 * 0.35 &&
                p23JumpDb >= 4.5 &&
                (multiPartialFluxDb >= 6.0 || Math.max(broadbandHfDb, tr.lastBroadbandHammerDb) >= 5.5));

            const restrikeNIdx = midi - NEURAL_MIN_MIDI;
            const neuralSpeechRestrikeBlocked =
              voiceFilterOn &&
              this.expectedMidiMask[i] !== 1 &&
              neuralOut !== null &&
              neuralOut.frameSpeechProb >= 0.70 &&
              (restrikeNIdx < 0 ||
                restrikeNIdx >= NEURAL_NUM_PITCHES ||
                neuralOut.frameProb[restrikeNIdx] < 0.25);

            const isEnvelopeRestrike =
              !neuralSpeechRestrikeBlocked &&
              !neighborOrParentJustAttacked &&
              passesBeatingGuard &&
              sinceLast >= RESTRIKE_REFRACTORY_MS &&
              hasHammerImpulse &&
              ((isOutOfPhaseRestrike && (tr.hasDecayed || sinceLast >= 175)) ||
                (tr.hasDecayed &&
                  hasPhysicalRawRise &&
                  ((cand.f0Energy > tr.prevF0 * 1.02 &&
                    cand.f0Energy >= tr.peakF0 * 0.34 &&
                    (f0JumpDb >= 4.5 ||
                      (valleyJumpDb >= 4.5 && salValleyJumpDb >= 3.2) ||
                      (fastJumpDb >= 4.5 && valleyJumpDb >= 2.2))) ||
                    (curRawF0 >= tr.peakRawF0 * 0.36 &&
                      cand.f0SnrDb >= 7.5 &&
                      (rawJumpDb >= 4.5 || (rawValleyJumpDb >= 4.5 && fastJumpDb >= 3.0))) ||
                    (cand.salience > tr.prevSal * 1.04 &&
                      cand.salience >= tr.peakEnergy * 0.38 &&
                      cand.f0SnrDb >= 8.0 &&
                      (rawJumpDb >= 3.8 || rawValleyJumpDb >= 4.2) &&
                      (salJumpDb >= 4.5 || salValleyJumpDb >= 4.8)))));

            if (isEnvelopeRestrike) {
              const heldDurationMs = Math.max(1, Math.round(timeMs - tr.onsetTimeMs));
              events.push({
                type: 'noteOff',
                midi,
                name: midiToName(midi),
                timeMs,
                velocity: 0,
                confidence: tr.lastConfidence,
                centsOffset: tr.lastCentsOffset,
                durationMs: heldDurationMs,
              });

              tr.onsetTimeMs = timeMs;
              tr.lastOnsetMs = timeMs;
              tr.sustainHoldUntilMs = timeMs + BEAT_SUSTAIN_HOLD_MS;
              tr.inAttack = true;
              tr.hasDecayed = false;
              tr.activeRisingFrames = 0;
              tr.recentHammerImpulseAtMs = -10000;
              tr.lastBroadbandHammerDb = 0;
              tr.peakF0 = cand.f0Energy;
              tr.minF0SincePeak = cand.f0Energy;
              tr.peakRawF0 = curRawF0;
              tr.minRawF0SincePeak = curRawF0;
              tr.peakEnergy = cand.salience;
              tr.minEnergySincePeak = cand.salience;
              tr.peakP23 = curP23;
              tr.minP23SincePeak = curP23;

              const voice: DetectedVoiceEvent = {
                midi,
                freqHz: cand.freqHz,
                confidence: conf,
                onsetFluxDb: Math.max(cand.fluxDb, f0JumpDb, upperHammerFluxDb),
                harmonicProfile: profile,
                instrumentTrackId: this.instrumentTrackId,
                salience: cand.salience,
                snrDb: cand.f0SnrDb,
              };
              events.push({
                type: 'noteOn',
                midi,
                name: midiToName(midi),
                timeMs,
                velocity: Math.min(1, Math.max(0.2, Math.sqrt(cand.salience * 4.2))),
                confidence: conf,
                centsOffset: cand.centsOffset,
                isReattack: true,
                voice,
              });
            }
          }
          tr.prev2P23 = tr.prevP23;
          tr.prevP23 = curP23;
        }

        tr.prev2F0 = tr.prevF0;
        tr.prevF0 = cand.f0Energy;
        tr.prev2Sal = tr.prevSal;
        tr.prevSal = cand.salience;
      } else {
        tr.presentFrames = 0;
        tr.activeRisingFrames = 0;

        // Fast 2048-window solo low-band percussive onset accelerator (A2..A4 = MIDI 45..69):
        // Bridges the 8192-sample window's ~60-85ms center lag so a crisp solo stationary piano strike
        // (like C3) triggers in <= 35ms (~27ms), while dense chords (G2-B2-D3, C3-E3-G3) and gliding
        // speech (high formantRatio / drifting p3-p4 cents) NEVER take this path!
        let onlyUpperOvertonesPicked = true;
        for (let pk = 0; pk < picked.length; pk++) {
          if (picked[pk].midi < midi + 12) {
            onlyUpperOvertonesPicked = false;
            break;
          }
        }
        if (
          !tr.active &&
          activeVoiceCountBefore === 0 &&
          onlyUpperOvertonesPicked &&
          midi >= 45 &&
          midi < 70 &&
          timeMs - tr.lastNoteOffMs > 400
        ) {
          const c0Fast = (midi - CQT_BASE_MIDI) * CQT_BINS_PER_SEMITONE;
          const fp = cqt.fastPreview;
          const fpVal = fp[c0Fast];
          const prevFpVal = this.prevFastPreview[c0Fast];
          const rawVal = cqt.raw[c0Fast];
          if (
            fpVal >= 0.022 &&
            fpVal > rawVal * 3.0 &&
            fpVal >= cqt.localMedian[c0Fast] * 10.0 &&
            c0Fast >= 6 &&
            c0Fast + 6 < CQT_NUM_BINS
          ) {
            // Confirm isolated dominant fundamental peak across ±6 bins (rejects adjacent semitones)
            // AND no lower sub-octave (midi - 12) active in fastPreview (rejects 2f0 overtones!)
            let isIsolatedPeak = true;
            for (let d = -6; d <= 6; d++) {
              if (d !== 0 && fp[c0Fast + d] > fpVal * 1.03) {
                isIsolatedPeak = false;
                break;
              }
            }
            if (isIsolatedPeak) {
              const subC0 = c0Fast - 36;
              if (subC0 >= 3 && fp[subC0] > fpVal * 0.45) {
                isIsolatedPeak = false;
              }
            }
            if (isIsolatedPeak) {
              // Reject multi-note chords (actual competing local-max peak 3..9 semitones away, excluding own Hann skirt)
              for (let d = 9; d <= 27; d++) {
                const hiB = c0Fast + d;
                if (
                  hiB + 1 < CQT_NUM_BINS &&
                  fp[hiB] > fpVal * 0.58 &&
                  fp[hiB] > fp[hiB - 1] &&
                  fp[hiB] >= fp[hiB + 1]
                ) {
                  isIsolatedPeak = false;
                  break;
                }
                const loB = c0Fast - d;
                if (
                  loB >= 3 &&
                  fp[loB] > fpVal * 0.58 &&
                  fp[loB] >= fp[loB - 1] &&
                  fp[loB] > fp[loB + 1]
                ) {
                  isIsolatedPeak = false;
                  break;
                }
              }
            }

            if (isIsolatedPeak) {
              const b2 = Math.round(c0Fast + this.harmonicBinOffsets[1]);
              const b3 = Math.round(c0Fast + this.harmonicBinOffsets[2]);
              const b4 = Math.round(c0Fast + this.harmonicBinOffsets[3]);
              const p2 = b2 < CQT_NUM_BINS - 2 ? Math.max(fp[b2 - 1], fp[b2], fp[b2 + 1]) : 0;
              const p3 = b3 < CQT_NUM_BINS - 2 ? Math.max(fp[b3 - 1], fp[b3], fp[b3 + 1]) : 0;
              const p4 = b4 < CQT_NUM_BINS - 2 ? Math.max(fp[b4 - 1], fp[b4], fp[b4 + 1]) : 0;
              const tiltArr = cqt.tiltComp;
              const u2 = p2 / Math.max(1e-6, tiltArr[b2] || 1);
              const u3 = p3 / Math.max(1e-6, tiltArr[b3] || 1);
              const u4 = p4 / Math.max(1e-6, tiltArr[b4] || 1);
              // Strict monotonic piano string decay (rejects vocal F1/F2 formant bulge where u3/u4 >> fpVal!)
              const isMonotonicPiano =
                p2 >= 0.005 &&
                p3 >= 0.003 &&
                p4 >= 0.0018 &&
                u4 < fpVal * 0.65 &&
                (u3 + u4) / (fpVal + u2) < 0.72;

              // Measure sub-3-cent stationary pitch on sharp high-band partial (b3 >= 450 Hz or b4 >= 450 Hz)
              const refBin = b3 >= 104 ? b3 : b4;
              if (isMonotonicPiano && refBin >= 2 && refBin < CQT_NUM_BINS - 2) {
                let pkBin = refBin;
                if (fp[refBin - 1] > fp[pkBin]) pkBin = refBin - 1;
                if (fp[refBin + 1] > fp[pkBin]) pkBin = refBin + 1;
                const lLog = Math.log(fp[pkBin - 1] + 1e-8);
                const cLog = Math.log(fp[pkBin] + 1e-8);
                const rLog = Math.log(fp[pkBin + 1] + 1e-8);
                const denom = lLog - 2 * cLog + rLog;
                let delta = 0;
                if (denom < -1e-9) {
                  delta = Math.max(-0.5, Math.min(0.5, (0.5 * (lLog - rLog)) / denom));
                }
                const targetExact = c0Fast + this.harmonicBinOffsets[refBin === b3 ? 2 : 3];
                const centsH = (pkBin + delta - targetExact) * (100 / CQT_BINS_PER_SEMITONE);
                const gridOffH = Math.abs(centsH - (activeLock ? this.lockA4CentsOffset : 0));

                // Also verify deep interharmonic valley between 1f0 and 2f0 (rejects broad speech vowels!)
                const vBin1 = Math.round(c0Fast + this.valleyBinOffsets[0]);
                const vVal1 = vBin1 < CQT_NUM_BINS - 1 ? fp[vBin1] : 0;
                const cleanValley = fpVal > vVal1 * 4.5;

                // Either 2 consecutive steady hops OR an unmistakable dead-center percussive hammer strike
                // (fpVal >= 0.045, +5 dB 1-hop attack jump, <= 12¢ on-grid, monotonic string decay, clean valley)
                const isCrispInstantStrike =
                  cleanValley &&
                  gridOffH <= 12.0 &&
                  fpVal >= 0.045 &&
                  fpVal >= cqt.localMedian[c0Fast] * 25.0 &&
                  fpVal >= prevFpVal * 1.80 &&
                  prevFpVal >= 0.008;

                if (gridOffH <= 18 && cleanValley) {
                  if (tr.fastLowFrames === 0) {
                    tr.fastLowFrames = 1;
                    tr.fastLowPrevCents = centsH;
                    tr.fastLowStartFp = fpVal;
                  } else {
                    const stepH = Math.abs(centsH - tr.fastLowPrevCents);
                    tr.fastLowPrevCents = centsH;
                    if (stepH <= 7.5 && fpVal >= tr.fastLowStartFp * 1.25) {
                      tr.fastLowFrames++;
                    } else {
                      tr.fastLowFrames = 0;
                    }
                  }
                  if (tr.fastLowFrames >= 2 || isCrispInstantStrike) {
                    const estSal = fpVal * 0.65;
                    const estProfile: [number, number, number, number, number, number, number, number] = [
                      1,
                      Math.min(1, Math.round((p2 / fpVal) * 1000) * 0.001),
                      Math.min(1, Math.round((p3 / fpVal) * 1000) * 0.001),
                      Math.min(1, Math.round((p4 / fpVal) * 1000) * 0.001),
                      0,
                      0,
                      0,
                      0,
                    ];
                    tr.active = true;
                    tr.fastLowTriggered = true;
                    tr.fastLowFrames = 0;
                    tr.onsetTimeMs = timeMs;
                    tr.lastOnsetMs = timeMs;
                    tr.sustainHoldUntilMs = timeMs + 160;
                    tr.peakEnergy = estSal;
                    tr.minEnergySincePeak = estSal;
                    tr.peakF0 = fpVal;
                    tr.minF0SincePeak = fpVal;
                    tr.peakRawF0 = 0;
                    tr.minRawF0SincePeak = 0;
                    tr.peakP23 = p2 + p3;
                    tr.minP23SincePeak = p2 + p3;
                    tr.prevP23 = p2 + p3;
                    tr.prev2P23 = p2 + p3;
                    tr.activeRisingFrames = 0;
                    tr.recentHammerImpulseAtMs = -10000;
                    tr.lastBroadbandHammerDb = 0;
                    tr.inAttack = true;
                    tr.hasDecayed = false;
                    tr.lastConfidence = 0.85;
                    tr.lastCentsOffset = centsH;
                    tr.lastFreqHz = this.midiFreqs[i] * (1 + centsH * CENTS_TO_RATIO);
                    tr.lastFluxDb = 12.0;
                    tr.lastHarmonicProfile = estProfile;

                    const voice: DetectedVoiceEvent = {
                      midi,
                      freqHz: tr.lastFreqHz,
                      confidence: 0.85,
                      onsetFluxDb: 12.0,
                      harmonicProfile: estProfile,
                      instrumentTrackId: this.instrumentTrackId,
                      salience: estSal,
                      snrDb: 18.0,
                    };
                    events.push({
                      type: 'noteOn',
                      midi,
                      name: midiToName(midi),
                      timeMs,
                      velocity: Math.min(1, Math.max(0.2, Math.sqrt(estSal * 4.2))),
                      confidence: 0.85,
                      centsOffset: centsH,
                      voice,
                    });
                  }
                } else {
                  tr.fastLowFrames = 0;
                }
              } else {
                tr.fastLowFrames = 0;
              }
            } else {
              tr.fastLowFrames = 0;
            }
          } else {
            tr.fastLowFrames = 0;
          }
        } else {
          tr.fastLowFrames = 0;
        }

        // Beat-proof Sustain Hysteresis: strictly bounded to the 110ms peak-hold window so
        // 40-80ms acoustic beating valleys NEVER drop active chord notes, while a true damper
        // release (rapid decay / past 110ms hold) still fires noteOff crisply!
        let holdAcrossBeatingValley = false;
        if (tr.active && tr.fastLowTriggered && timeMs - tr.lastOnsetMs <= 110) {
          const c0Handoff = (midi - CQT_BASE_MIDI) * CQT_BINS_PER_SEMITONE;
          if (cqt.fastPreview[c0Handoff] >= 0.015) {
            holdAcrossBeatingValley = true;
          }
        } else if (
          tr.active &&
          timeMs <= tr.sustainHoldUntilMs &&
          cqt.rmsDb > cqt.noiseFloorDb + 4.0 &&
          curRawF0 >= tr.prevRawF0 * 0.82
        ) {
          const c0Self = (midi - CQT_BASE_MIDI) * CQT_BINS_PER_SEMITONE;
          const b2 = Math.round(c0Self + this.harmonicBinOffsets[1]);
          const b3 = Math.round(c0Self + this.harmonicBinOffsets[2]);
          const snr2 = b2 >= 1 && b2 < CQT_NUM_BINS - 1 ? cqt.snrDb[b2] : -20;
          const snr3 = b3 >= 1 && b3 < CQT_NUM_BINS - 1 ? cqt.snrDb[b3] : -20;
          const upperPartialsAlive = snr2 >= (activeVoiceCountBefore >= 2 ? 4.5 : 6.0) || snr3 >= (activeVoiceCountBefore >= 2 ? 4.5 : 6.0);
          const strongRawRebounding =
            activeVoiceCountBefore >= 2 &&
            curRawF0 >= tr.peakRawF0 * 0.25 &&
            curRawF0 >= tr.prevRawF0 * 0.88 &&
            curRawF0 > 0.005 * quietScale;
          const rawStillAudible =
            curRawF0 >= tr.peakRawF0 * (activeVoiceCountBefore >= 2 ? 0.12 : 0.18) &&
            curRawF0 > 0.0014 * quietScale;
          if ((rawStillAudible && upperPartialsAlive) || strongRawRebounding) {
            holdAcrossBeatingValley = true;
          }
        }

        if (holdAcrossBeatingValley) {
          tr.absentFrames = Math.min(tr.absentFrames, releaseGraceFrames - 1);
        } else {
          tr.absentFrames++;
        }

        if (tr.active && tr.absentFrames >= releaseGraceFrames) {
          tr.active = false;
          tr.fastLowTriggered = false;
          tr.lastNoteOffMs = timeMs;
          const heldDurationMs = Math.max(1, Math.round(timeMs - tr.onsetTimeMs));
          events.push({
            type: 'noteOff',
            midi,
            name: midiToName(midi),
            timeMs,
            velocity: 0,
            confidence: tr.lastConfidence,
            centsOffset: tr.lastCentsOffset,
            durationMs: heldDurationMs,
          });
        }
        tr.prev2F0 = tr.prevF0;
        tr.prevF0 = 0;
        tr.prev2Sal = tr.prevSal;
        tr.prevSal = 0;
        tr.prev2P23 = tr.prevP23;
        tr.prevP23 = 0;
      }

      tr.prev2RawF0 = tr.prevRawF0;
      tr.prevRawF0 = curRawF0;

      if (tr.active) {
        if (tr.lastConfidence > peakConfidence) peakConfidence = tr.lastConfidence;
        activeNotes.push({
          midi,
          name: midiToName(midi),
          confidence: tr.lastConfidence,
          energy: cand ? cand.salience : tr.peakEnergy * 0.35,
          centsOffset: tr.lastCentsOffset,
          onsetTimeMs: tr.onsetTimeMs,
        });
        voices.push({
          midi,
          freqHz: tr.lastFreqHz,
          confidence: tr.lastConfidence,
          onsetFluxDb: tr.lastFluxDb,
          harmonicProfile: tr.lastHarmonicProfile,
          instrumentTrackId: this.instrumentTrackId,
          salience: cand ? cand.salience : tr.peakEnergy * 0.35,
          snrDb: cand ? cand.f0SnrDb : undefined,
        });
      }
    }

    this.prevFastPreview.set(cqt.fastPreview);

    const neuralTel = this.neuralHead.getTelemetry();
    const debug: AcousticDebugFrame = {
      timeMs,
      hopMs: Math.round(this.hopMs * 10) / 10,
      rmsDb: Math.round(cqt.rmsDb * 10) / 10,
      noiseFloorDb: Math.round(cqt.noiseFloorDb * 10) / 10,
      peakConfidence: Number(peakConfidence.toFixed(2)),
      instrumentLocked: Boolean(activeLock),
      voiceRejectedCount,
      backendName: this.cqt.backendName,
      nativeAccelerated: this.cqt.isNativeAccelerated || neuralTel.nativeAccelerated,
      neuralAssist: this.neuralAssistEnabled && this.neuralHead.isTrained,
      neuralSpeechProb: neuralOut ? Number(neuralOut.frameSpeechProb.toFixed(2)) : 0,
      adapterSteps: neuralTel.steps,
      adapterEqMinDb: neuralTel.eqMinDb,
      adapterEqMaxDb: neuralTel.eqMaxDb,
      candidates: debugCandidates,
    };

    const snapshot: CqtFrameSnapshot = {
      timeMs,
      rms: cqt.rms,
      rmsDb: cqt.rmsDb,
      noiseFloorDb: cqt.noiseFloorDb,
      activeNotes,
      chord: identifyChord(activeNotes.map((n) => n.midi)),
      events,
      noteEnergies: this.noteEnergies,
      minMidi: this.minMidi,
      maxMidi: this.maxMidi,
      estimatedA4Hz: this.a4Hz,
      tonalityScore: cqt.tonalityScore,
      voices,
      debug,
    };

    this.lastFrame = snapshot;
    return snapshot;
  }
}
