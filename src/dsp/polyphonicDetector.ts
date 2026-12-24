import { RealFFT, parabolicPeakBin } from './fft';
import {
  DEFAULT_ANALYSIS_MAX_MIDI,
  DEFAULT_ANALYSIS_MIN_MIDI,
  DetectedChord,
  identifyChord,
  midiToFreq,
  midiToName,
  pianoPartialFreq,
} from './musicTheory';

export interface ActiveDetectedNote {
  midi: number;
  name: string;
  confidence: number; // 0..1
  energy: number;
  centsOffset: number; // estimated tuning deviation in cents
  onsetTimeMs: number;
}

export interface MidiNoteEvent {
  type: 'noteOn' | 'noteOff';
  midi: number;
  name: string;
  timeMs: number;
  velocity: number; // 0..1
  confidence: number; // 0..1
  centsOffset: number;
  isReattack?: boolean;
  /** Actual measured note duration (onsetTimeMs -> noteOff timeMs) attached on noteOff events */
  durationMs?: number;
}

export interface DspFrameSnapshot {
  timeMs: number;
  rms: number;
  rmsDb: number;
  noiseFloorDb: number;
  activeNotes: ActiveDetectedNote[];
  chord: DetectedChord | null;
  events: MidiNoteEvent[];
  /** Normalized salience per MIDI note (indexed by midi - minMidi) for visualizers */
  noteEnergies: Float32Array;
  minMidi: number;
  maxMidi: number;
  estimatedA4Hz: number;
  /** Crystalline tonal-to-noise ratio (higher = cleaner piano signal over bar noise) */
  tonalityScore: number;
}

export type EchoGuardLevel = 'standard' | 'strong';

export interface PolyphonicDetectorConfig {
  sampleRate: number;
  fftSize?: number; // window size default 3072 zero-padded to 8192 (~32ms window center, 5.86 Hz/bin)
  hopSize?: number; // default 512 (~10.7ms hop @ 48kHz — 2x temporal resolution)
  minMidi?: number; // default 36 (C2)
  maxMidi?: number; // default 96 (C7)
  maxPolyphony?: number; // default 6 simultaneous piano notes
  minSalience?: number;
  minSnrRatio?: number;
  polyphonyRelativeFloor?: number;
  onsetConfirmFrames?: number;
  releaseHoldFrames?: number;
  minReattackMs?: number;
  reattackEnergyRatio?: number;
  detuneToleranceCents?: number;
  a4Hz?: number;
  echoGuard?: EchoGuardLevel;
}

const ENERGY_HIST_LEN = 8;

interface NoteTrackerState {
  active: boolean;
  presentFrames: number;
  absentFrames: number;
  onsetTimeMs: number;
  lastOnsetMs: number;
  lastNoteOffMs: number;
  lastPeakEnergy: number;
  smoothedEnergy: number;
  sustainLevel: number;
  prevEnergy: number;
  prev2Energy: number;
  prevFund: number;
  prev2Fund: number;
  /** Un-subtracted per-note raw f0 and salience history for temporal ATTACK/DECAY & re-strike detection */
  rawFundPrev1: number;
  rawFundPrev2: number;
  rawSalPrev1: number;
  rawSalPrev2: number;
  peakFund: number;
  minFundSincePeak: number;
  prevUpperHarm: number;
  peakUpperHarm: number;
  minUpperHarmSincePeak: number;
  inInitialAttack: boolean;
  hasDecayed: boolean;
  minEnergySincePeak: number;
  peakEnergy: number;
  lastConfidence: number;
  lastCentsOffset: number;
  pendingCents: number;
  firstPendingCents: number;
  // Damper-drop release & post-damper-tail re-arm state
  energyHist: Float32Array;
  fundHist: Float32Array;
  highHist: Float32Array;
  histWriteIdx: number;
  histCount: number;
  peakLowMag: number;
  sustainLowMag: number;
  lastLowDecayDb: number;
  damperDropFrames: number;
  dampingTailActive: boolean;
  minEnergySinceOff: number;
}

interface CandidateScore {
  midi: number;
  salience: number;
  fundamentalEnergy: number;
  secondHarmonicEnergy: number;
  f0Prominence: number;
  upperHarmonicEnergy: number;
  /** High-order partials (k >= 4): drop sharply with felt damper, stay steady across unison beating */
  highHarmonicEnergy: number;
  oddHarmonicRatio: number;
  matchedHarmonics: number;
  centsOffset: number;
  estimatedBaseAmp: number;
  /** Average peak-to-local-floor prominence of matched partials */
  meanProminence: number;
}

const MAX_PRECOMP_HARMONICS = 10;

/**
 * Polyphonic Acoustic Piano Audio-to-MIDI Detector ("Crystalline Bar Edition").
 *
 * Engineered to find crisp piano notes across C2–C6 on iPads, phones, and noisy rooms:
 * 1. Explicit hardware sample rate (44.1 / 48 / 96 kHz — never hardcoded).
 * 2. Multi-resolution dual Hann FFT on an 8192-bin grid (5.86 Hz/bin @ 48 kHz):
 *    - Full 8192-sample Hann window for < 400 Hz (resolving 5.8 Hz bass semitones like G2 vs G#2).
 *    - Fast 2048-sample Hann window (zero-padded to 8192) for >= 400 Hz (~21 ms transient response).
 * 3. Strict local-maximum peak picking + log-magnitude quadratic interpolation + ±35¢ gate.
 * 4. Temporal ATTACK vs DECAY harmonic sieve with simultaneous bass-overtone suppression and
 *    +6 dB/octave upper-register (>500 Hz) speaker roll-off compensation.
 * 5. Per-note +4.5 dB envelope re-strike detection (emitting noteOff + noteOn cleanly for repeated notes).
 * 6. Polyphonic median Auto-A4 tuning lock (420–462 Hz) & physics-based damper-drop release detection.
 */
export class PolyphonicPianoDetector {
  public readonly sampleRate: number;
  public readonly windowSize: number;
  public readonly highWindowSize: number;
  public readonly fftSize: number;
  public readonly hopSize: number;
  public readonly minMidi: number;
  public readonly maxMidi: number;
  private readonly numNotes: number;
  private readonly maxPolyphony: number;
  private readonly minSalience: number;
  private readonly minSnrRatio: number;
  private readonly polyphonyRelativeFloor: number;
  private readonly onsetConfirmFrames: number;
  private readonly releaseHoldFrames: number;
  private readonly minReattackMs: number;
  private readonly reattackEnergyRatio: number;
  private readonly detuneToleranceCents: number;
  public readonly echoGuard: EchoGuardLevel;
  private readonly hopSec: number;
  private readonly hopMs: number;
  private readonly hopScale: number;
  private readonly spectrumLimit: number;
  private readonly lowCrossoverBin: number;

  private readonly lowFft: RealFFT;
  private readonly highFft: RealFFT;
  private readonly ringBuffer: Float32Array;
  private readonly frameBuffer: Float32Array;
  private readonly highFrameBuffer: Float32Array;
  private readonly lowMagSpectrum: Float32Array;
  private readonly magSpectrum: Float32Array;
  private readonly prefixMag: Float32Array;
  private readonly prevMagSpectrum: Float32Array;
  private readonly tonalSpectrum: Float32Array;
  private readonly localFloor: Float32Array;
  private readonly residualSpectrum: Float32Array;
  private readonly noiseFloor: Float32Array;
  private readonly noteEnergies: Float32Array;
  private readonly rawNoteSalience: Float32Array;
  private readonly rawNoteFund: Float32Array;
  private readonly rawNoteUpper: Float32Array;
  private readonly rawNoteHigh: Float32Array;
  private readonly partialFreq440: Float64Array;
  private readonly partialWeight: Float32Array;
  private readonly partialExpectedGain: Float32Array;
  private readonly baseAmpScratch: Float64Array;
  private readonly candidatePool: CandidateScore[];
  private readonly pickedMask: Uint8Array;
  private readonly expectedMidiMask: Uint8Array;
  private readonly pickedByIdx: (CandidateScore | null)[];
  private readonly liveCandidateIndices: Int16Array;
  private readonly midiNames: string[];
  private readonly lowLobeWeights: number[];
  private readonly highLobeWeights: number[];
  private readonly noteStates: NoteTrackerState[];

  private ringWritePos = 0;
  private samplesSinceLastHop = 0;
  private totalSamplesProcessed = 0;
  private noiseInitialized = false;
  private noiseFrameCount = 0;
  private estimatedA4Hz: number;
  private a4UpdateCount = 0;
  private prevFrameRms = 0;
  private emaFlux = 0;
  private currentNoiseFloorDb = -80;
  private currentTimeMs = 0;

  constructor(config: PolyphonicDetectorConfig) {
    if (!config.sampleRate || config.sampleRate < 8000) {
      throw new Error(`Invalid sampleRate: ${config.sampleRate}`);
    }
    this.sampleRate = config.sampleRate;
    this.fftSize = Math.max(8192, config.fftSize ?? 8192);
    this.windowSize = this.fftSize; // 8192-sample ring buffer feeds both primary 3072 FFT & 8192 bass verifier
    this.highWindowSize = 3072; // 3072-sample Hann (~64ms, zero-padded to 8192) for tight lobes + crisp onset
    this.hopSize = config.hopSize ?? 512;
    this.hopSec = this.hopSize / this.sampleRate;
    this.hopMs = this.hopSec * 1000;
    this.hopScale = this.hopSec / (1024 / 48000);
    this.minMidi = config.minMidi ?? DEFAULT_ANALYSIS_MIN_MIDI;
    this.maxMidi = config.maxMidi ?? DEFAULT_ANALYSIS_MAX_MIDI;
    this.numNotes = this.maxMidi - this.minMidi + 1;
    this.maxPolyphony = config.maxPolyphony ?? 6;
    this.echoGuard = config.echoGuard ?? 'standard';
    const isStrongEcho = this.echoGuard === 'strong';
    this.minSalience = config.minSalience ?? (isStrongEcho ? 0.017 : 0.013);
    this.minSnrRatio = config.minSnrRatio ?? (isStrongEcho ? 4.1 : 3.6);
    this.polyphonyRelativeFloor = config.polyphonyRelativeFloor ?? (isStrongEcho ? 0.25 : 0.21);
    this.onsetConfirmFrames = config.onsetConfirmFrames ?? 2;
    this.releaseHoldFrames = config.releaseHoldFrames ?? 4;
    this.minReattackMs = config.minReattackMs ?? 150;
    this.reattackEnergyRatio = config.reattackEnergyRatio ?? 1.55;
    this.detuneToleranceCents = config.detuneToleranceCents ?? 46;
    this.estimatedA4Hz = config.a4Hz ?? 440;

    this.lowFft = new RealFFT(this.fftSize, this.windowSize);
    this.highFft = new RealFFT(this.fftSize, this.highWindowSize);
    const binHzInit = this.sampleRate / this.fftSize;
    // Extend cleanly to 7600 Hz so C6 (1046.5 Hz) retains 4-6 visible harmonics at 44.1/48 kHz
    this.spectrumLimit = Math.min(this.lowFft.halfSize, Math.ceil(7600 / binHzInit) + 18);
    // High-resolution 8192-sample bass verifier covers < 260 Hz (C2–B3, separating G2 vs F#2/G#2 cleanly)
    this.lowCrossoverBin = Math.min(this.spectrumLimit - 14, Math.ceil(260 / binHzInit));
    this.ringBuffer = new Float32Array(this.windowSize);
    this.frameBuffer = new Float32Array(this.windowSize);
    this.highFrameBuffer = new Float32Array(this.highWindowSize);
    this.lowMagSpectrum = new Float32Array(this.lowFft.halfSize);
    this.magSpectrum = new Float32Array(this.highFft.halfSize);
    this.prefixMag = new Float32Array(this.spectrumLimit + 2);
    this.prevMagSpectrum = new Float32Array(this.highFft.halfSize);
    this.tonalSpectrum = new Float32Array(this.highFft.halfSize);
    this.localFloor = new Float32Array(this.highFft.halfSize);
    this.residualSpectrum = new Float32Array(this.highFft.halfSize);
    this.noiseFloor = new Float32Array(this.highFft.halfSize);
    this.noteEnergies = new Float32Array(this.numNotes);
    this.rawNoteSalience = new Float32Array(this.numNotes);
    this.rawNoteFund = new Float32Array(this.numNotes);
    this.rawNoteUpper = new Float32Array(this.numNotes);
    this.rawNoteHigh = new Float32Array(this.numNotes);
    this.baseAmpScratch = new Float64Array(5);
    this.pickedMask = new Uint8Array(this.numNotes);
    this.expectedMidiMask = new Uint8Array(this.numNotes);
    this.pickedByIdx = new Array<CandidateScore | null>(this.numNotes).fill(null);
    this.liveCandidateIndices = new Int16Array(this.numNotes);
    this.midiNames = Array.from({ length: this.numNotes }, (_, idx) => midiToName(this.minMidi + idx));
    const makeEmptyCand = (midi: number): CandidateScore => ({
      midi,
      salience: 0,
      fundamentalEnergy: 0,
      secondHarmonicEnergy: 0,
      f0Prominence: 0,
      upperHarmonicEnergy: 0,
      highHarmonicEnergy: 0,
      oddHarmonicRatio: 0,
      matchedHarmonics: 0,
      centsOffset: 0,
      estimatedBaseAmp: 0,
      meanProminence: 0,
    });
    this.candidatePool = Array.from({ length: this.numNotes }, (_, idx) =>
      makeEmptyCand(this.minMidi + idx),
    );

    // Precompute harmonic tables at A4=440 Hz (exact linear scaling for live estimatedA4Hz)
    this.partialFreq440 = new Float64Array(this.numNotes * MAX_PRECOMP_HARMONICS);
    this.partialWeight = new Float32Array(this.numNotes * MAX_PRECOMP_HARMONICS);
    this.partialExpectedGain = new Float32Array(this.numNotes * MAX_PRECOMP_HARMONICS);
    for (let idx = 0; idx < this.numNotes; idx++) {
      const midi = this.minMidi + idx;
      const base = idx * MAX_PRECOMP_HARMONICS;
      for (let k = 1; k <= MAX_PRECOMP_HARMONICS; k++) {
        this.partialFreq440[base + k - 1] = pianoPartialFreq(midi, k, 440);
        let w = 1 / Math.pow(k, 0.65);
        if (midi < 48 && k === 1) w *= 0.65;
        if (midi < 48 && (k === 2 || k === 3)) w *= 1.15;
        this.partialWeight[base + k - 1] = w;
        this.partialExpectedGain[base + k - 1] = this.expectedPartialGain(midi, k);
      }
    }

    // Exact Hann main-lobe subtraction template for 3072-in-8192 zero-padded primary FFT (2.67x)
    this.lowLobeWeights = [0.22, 0.65, 1.0, 0.65, 0.22];
    this.highLobeWeights = [0.16, 0.40, 0.68, 0.91, 1.0, 0.91, 0.68, 0.40, 0.16];

    this.noteStates = Array.from({ length: this.numNotes }, () => ({
      active: false,
      presentFrames: 0,
      absentFrames: 0,
      onsetTimeMs: 0,
      lastOnsetMs: -1000,
      lastNoteOffMs: -2000,
      lastPeakEnergy: 0,
      smoothedEnergy: 0,
      sustainLevel: 0,
      prevEnergy: 0,
      prev2Energy: 0,
      prevFund: 0,
      prev2Fund: 0,
      rawFundPrev1: 0,
      rawFundPrev2: 0,
      rawSalPrev1: 0,
      rawSalPrev2: 0,
      peakFund: 0,
      minFundSincePeak: 0,
      prevUpperHarm: 0,
      peakUpperHarm: 0,
      minUpperHarmSincePeak: 0,
      inInitialAttack: false,
      hasDecayed: false,
      minEnergySincePeak: 0,
      peakEnergy: 0,
      lastConfidence: 0,
      lastCentsOffset: 0,
      pendingCents: 0,
      firstPendingCents: 0,
      energyHist: new Float32Array(ENERGY_HIST_LEN),
      fundHist: new Float32Array(ENERGY_HIST_LEN),
      highHist: new Float32Array(ENERGY_HIST_LEN),
      histWriteIdx: 0,
      histCount: 0,
      peakLowMag: 0,
      sustainLowMag: 0,
      lastLowDecayDb: 0,
      damperDropFrames: 0,
      dampingTailActive: false,
      minEnergySinceOff: 0,
    }));
  }

  public reset(): void {
    this.ringBuffer.fill(0);
    this.noiseFloor.fill(0);
    this.prevMagSpectrum.fill(0);
    this.noteEnergies.fill(0);
    this.ringWritePos = 0;
    this.samplesSinceLastHop = 0;
    this.totalSamplesProcessed = 0;
    this.noiseInitialized = false;
    this.noiseFrameCount = 0;
    this.a4UpdateCount = 0;
    this.prevFrameRms = 0;
    this.emaFlux = 0;
    for (const s of this.noteStates) {
      s.active = false;
      s.presentFrames = 0;
      s.absentFrames = 0;
      s.onsetTimeMs = 0;
      s.lastOnsetMs = -1000;
      s.lastNoteOffMs = -2000;
      s.lastPeakEnergy = 0;
      s.smoothedEnergy = 0;
      s.sustainLevel = 0;
      s.prevEnergy = 0;
      s.prev2Energy = 0;
      s.prevFund = 0;
      s.prev2Fund = 0;
      s.rawFundPrev1 = 0;
      s.rawFundPrev2 = 0;
      s.rawSalPrev1 = 0;
      s.rawSalPrev2 = 0;
      s.peakFund = 0;
      s.minFundSincePeak = 0;
      s.prevUpperHarm = 0;
      s.peakUpperHarm = 0;
      s.minUpperHarmSincePeak = 0;
      s.inInitialAttack = false;
      s.hasDecayed = false;
      s.minEnergySincePeak = 0;
      s.peakEnergy = 0;
      s.lastConfidence = 0;
      s.lastCentsOffset = 0;
      s.pendingCents = 0;
      s.firstPendingCents = 0;
      s.energyHist.fill(0);
      s.fundHist.fill(0);
      s.highHist.fill(0);
      s.histWriteIdx = 0;
      s.histCount = 0;
      s.peakLowMag = 0;
      s.sustainLowMag = 0;
      s.lastLowDecayDb = 0;
      s.damperDropFrames = 0;
      s.dampingTailActive = false;
      s.minEnergySinceOff = 0;
    }
  }

  /**
   * Optional Practice-Mode guidance: informs the harmonic sieve which MIDI pitches are
   * currently expected on the sheet so a legitimate melody note coinciding with a sustained
   * bass harmonic (e.g., C3 + E4 or C3 + G4) is never swallowed by harmonic subtraction.
   */
  public setExpectedMidis(midis: Iterable<number>): void {
    this.expectedMidiMask.fill(0);
    for (const m of midis) {
      const idx = m - this.minMidi;
      if (idx >= 0 && idx < this.numNotes) {
        this.expectedMidiMask[idx] = 1;
      }
    }
  }

  public processSamples(samples: Float32Array, externalTimeMs?: number): DspFrameSnapshot[] {
    const snapshots: DspFrameSnapshot[] = [];
    const W = this.windowSize;
    const hop = this.hopSize;
    const ring = this.ringBuffer;
    const invSrMs = 1000 / this.sampleRate;
    const totalLen = samples.length;
    let offset = 0;

    while (offset < totalLen) {
      const needed = hop - this.samplesSinceLastHop;
      const avail = totalLen - offset;
      const take = avail < needed ? avail : needed;

      const writePos = this.ringWritePos;
      const spaceToEnd = W - writePos;
      if (take <= spaceToEnd) {
        ring.set(samples.subarray(offset, offset + take), writePos);
        const nextPos = writePos + take;
        this.ringWritePos = nextPos === W ? 0 : nextPos;
      } else {
        ring.set(samples.subarray(offset, offset + spaceToEnd), writePos);
        const rem = take - spaceToEnd;
        ring.set(samples.subarray(offset + spaceToEnd, offset + take), 0);
        this.ringWritePos = rem;
      }

      offset += take;
      this.samplesSinceLastHop += take;
      this.totalSamplesProcessed += take;

      if (this.samplesSinceLastHop >= hop) {
        this.samplesSinceLastHop = 0;
        const streamTimeMs =
          externalTimeMs !== undefined
            ? externalTimeMs
            : this.totalSamplesProcessed * invSrMs;
        snapshots.push(this.analyzeCurrentRing(streamTimeMs));
      }
    }

    return snapshots;
  }

  public processInt16(int16: Int16Array, externalTimeMs?: number): DspFrameSnapshot[] {
    const floatBuf = new Float32Array(int16.length);
    for (let i = 0; i < int16.length; i++) {
      floatBuf[i] = int16[i] / 32768;
    }
    return this.processSamples(floatBuf, externalTimeMs);
  }

  private analyzeCurrentRing(timeMs: number): DspFrameSnapshot {
    const W = this.windowSize;
    const ring = this.ringBuffer;
    const frame = this.frameBuffer;
    const start = this.ringWritePos;

    const firstLen = W - start;
    frame.set(ring.subarray(start, W), 0);
    if (start > 0) {
      frame.set(ring.subarray(0, start), firstLen);
    }

    // DC offset removal on full 8192-sample low-band buffer
    let mean = 0;
    for (let i = 0; i < W; i++) mean += frame[i];
    mean /= W;
    for (let i = 0; i < W; i++) frame[i] -= mean;

    // Primary zero-skew 3072-sample Hann zero-padded to 8192 FFT (newest 64ms, 32ms center -> <=50ms onset latency)
    // PLUS high-resolution 8192-sample Hann bass verifier (<260 Hz) to resolve 5.8 Hz bass semitones (G2 vs F#2/G#2)!
    const specLimit = this.spectrumLimit;
    const highW = this.highWindowSize;
    const highFrame = this.highFrameBuffer;
    const highStart = W - highW;
    let highMean = 0;
    for (let i = 0; i < highW; i++) highMean += frame[highStart + i];
    highMean /= highW;
    for (let i = 0; i < highW; i++) highFrame[i] = frame[highStart + i] - highMean;

    const rmsWindow = Math.min(highW, Math.max(this.hopSize * 2, Math.round(this.sampleRate * 0.022)));
    const rmsStart = highW - rmsWindow;
    let sumSq = 0;
    for (let i = rmsStart; i < highW; i++) {
      sumSq += highFrame[i] * highFrame[i];
    }
    const rms = Math.sqrt(sumSq / rmsWindow);
    const rmsDb = 20 * Math.log10(Math.max(rms, 1e-6));

    this.highFft.computeMagnitude(highFrame, this.magSpectrum, specLimit);
    this.lowFft.computeMagnitude(frame, this.lowMagSpectrum, this.lowCrossoverBin + 6);

    this.updateNoiseFloor(rms);

    const binHz = this.sampleRate / this.fftSize;
    const invBinHz = 1 / binHz;
    const minFreqBin = Math.max(
      2,
      Math.floor((midiToFreq(this.minMidi, this.estimatedA4Hz) * 0.85) * invBinHz),
    );
    const maxFreqBin = Math.min(specLimit - 2, Math.ceil(6800 * invBinHz));

    // Positive high-mid spectral flux (distinguishes genuine felt hammer strikes from smooth beating!)
    let posFlux = 0;
    const fluxMinBin = Math.max(minFreqBin, Math.floor(240 * invBinHz));
    const fluxMaxBin = Math.min(maxFreqBin, Math.ceil(4200 * invBinHz));
    const mag = this.magSpectrum;
    const prevMag = this.prevMagSpectrum;
    for (let b = fluxMinBin; b <= fluxMaxBin; b++) {
      const diff = mag[b] - prevMag[b];
      if (diff > 0) posFlux += diff;
    }
    const fluxRatio = this.emaFlux > 1e-5 ? posFlux / this.emaFlux : 1.0;
    const fluxAlpha = 1 - Math.pow(1 - 0.18, this.hopScale);
    this.emaFlux = this.emaFlux === 0 ? posFlux : this.emaFlux * (1 - fluxAlpha) + posFlux * fluxAlpha;
    prevMag.set(mag.subarray(0, specLimit));

    // Compute local spectral baseline (flanking shelf ±6..±11) across musical band.
    const floor = this.noiseFloor;
    let avgNoiseBin = 0;
    for (let b = minFreqBin; b <= maxFreqBin; b++) {
      avgNoiseBin += floor[b];
    }
    avgNoiseBin /= Math.max(1, maxFreqBin - minFreqBin + 1);
    const noiseFloorDb = 20 * Math.log10(Math.max(avgNoiseBin, 1e-6));
    this.currentNoiseFloorDb = noiseFloorDb;
    this.currentTimeMs = timeMs;

    const tonal = this.tonalSpectrum;
    const locFloor = this.localFloor;
    const res = this.residualSpectrum;

    tonal.fill(0, 0, specLimit);
    locFloor.fill(0, 0, specLimit);
    res.fill(0, 0, specLimit);

    const shelfStart = Math.max(1, minFreqBin - 6);
    const prefixEnd = Math.min(specLimit, maxFreqBin + 19);
    const prefix = this.prefixMag;
    prefix[0] = 0;
    let runSum = 0;
    for (let b = 0; b < prefixEnd; b++) {
      runSum += mag[b];
      prefix[b + 1] = runSum;
    }

    let totalTonalEnergy = 0;
    let totalBandEnergy = 0;
    const lowChordGuardBin = Math.min(maxFreqBin, Math.ceil(460 * invBinHz));

    for (let b = shelfStart; b <= maxFreqBin; b++) {
      const m = mag[b];
      totalBandEnergy += m;

      const innerGap = 6;
      const outerGap = 11;

      // Left flank: bins [max(1, b - outerGap) .. b - innerGap]
      const lHi = b - innerGap;
      let leftAvg = 0;
      if (lHi >= 1) {
        const lLo = b - outerGap > 1 ? b - outerGap : 1;
        leftAvg = (prefix[lHi + 1] - prefix[lLo]) / (lHi - lLo + 1);
      }

      // Right flank: bins [b + innerGap .. min(prefixEnd - 1, b + outerGap)]
      const rLo = b + innerGap;
      let rightAvg = 0;
      if (rLo < prefixEnd) {
        const rHi = b + outerGap < prefixEnd - 1 ? b + outerGap : prefixEnd - 1;
        rightAvg = (prefix[rHi + 1] - prefix[rLo]) / (rHi - rLo + 1);
      }

      // In low/mid close-voiced triads (e.g. G2-B2-D3 or C3-E3-G3 where root & fifth sit
      // ±5.5 bins from the middle third), BOTH near flanks can be inflated simultaneously.
      let minFlank = leftAvg < rightAvg ? leftAvg : rightAvg;
      if (b <= lowChordGuardBin && avgNoiseBin < 0.004) {
        let farMin = minFlank;
        const flHi = b - (outerGap + 1);
        if (flHi >= 2) {
          const flLo = b - (outerGap + 7) > 1 ? b - (outerGap + 7) : 1;
          const farLeft = (prefix[flHi + 1] - prefix[flLo]) / (flHi - flLo + 1);
          if (farLeft < farMin) farMin = farLeft;
        }
        const frLo = b + (outerGap + 1);
        if (frLo < prefixEnd - 1) {
          const frHi = b + (outerGap + 7) < prefixEnd - 1 ? b + (outerGap + 7) : prefixEnd - 1;
          const farRight = (prefix[frHi + 1] - prefix[frLo]) / (frHi - frLo + 1);
          if (farRight < farMin) farMin = farRight;
        }
        if (minFlank > farMin * 2.8 && minFlank > m * 0.15) {
          minFlank = farMin;
        }
      }

      // Blend min-flank (safe near dense chords) with mean-flank (rejects broadband humps)
      const localShelf = minFlank * 0.65 + (leftAvg + rightAvg) * 0.175;
      locFloor[b] = localShelf;

      // Combine long-term room floor & instantaneous local spectral shelf subtraction!
      const f1 = floor[b] * 1.45;
      const f2 = localShelf * 1.15;
      const cleaned = m - (f1 > f2 ? f1 : f2);
      if (cleaned > 0) {
        tonal[b] = cleaned;
        res[b] = cleaned;
        totalTonalEnergy += cleaned;
      }
    }

    const tonalityScore = totalBandEnergy > 1e-6 ? Math.min(1, totalTonalEnergy / totalBandEnergy) : 0;

    // Frame-invariant candidate scoring constants (hoisted once per frame instead of 427x/frame!)
    const lockWarmup = Math.max(8, Math.round(8 / this.hopScale));
    const activeDetuneCents =
      this.a4UpdateCount < lockWarmup
        ? Math.max(this.detuneToleranceCents, 50)
        : this.detuneToleranceCents;
    const centFactor = Math.pow(2, activeDetuneCents / 1200) - 1;
    const a4Scale = this.estimatedA4Hz / 440;

    const rawNoteSalience = this.rawNoteSalience;
    const rawNoteFund = this.rawNoteFund;
    const rawNoteUpper = this.rawNoteUpper;
    const rawNoteHigh = this.rawNoteHigh;
    const pool = this.candidatePool;
    const pickedMask = this.pickedMask;
    const pickedByIdx = this.pickedByIdx;
    pickedMask.fill(0);
    pickedByIdx.fill(null);

    const hasSignal = rms > 0.0005;
    const requiredSalience = Math.max(this.minSalience, avgNoiseBin * this.minSnrRatio);
    const pruneThreshold = requiredSalience * 0.2;
    const liveIndices = this.liveCandidateIndices;
    let liveCount = 0;

    // Fast path: when silent AND no notes are currently active/pending, skip scoring all 61 notes!
    let anyNoteStateLive = false;
    if (!hasSignal) {
      for (let idx = 0; idx < this.numNotes; idx++) {
        const st = this.noteStates[idx];
        if (st.active || st.presentFrames > 0 || st.dampingTailActive || st.smoothedEnergy > 1e-4) {
          anyNoteStateLive = true;
          break;
        }
      }
    }

    let pass0Best: CandidateScore | null = null;
    if (hasSignal || anyNoteStateLive) {
      for (let idx = 0; idx < this.numNotes; idx++) {
        const c = pool[idx];
        this.scoreCandidateInto(
          this.minMidi + idx,
          idx,
          res,
          binHz,
          invBinHz,
          a4Scale,
          activeDetuneCents,
          centFactor,
          c,
        );
        rawNoteSalience[idx] = c.salience;
        rawNoteFund[idx] = c.fundamentalEnergy;
        rawNoteUpper[idx] = c.upperHarmonicEnergy;
        rawNoteHigh[idx] = c.highHarmonicEnergy;
        if (c.salience >= pruneThreshold || c.fundamentalEnergy >= pruneThreshold) {
          liveIndices[liveCount++] = idx;
          if (c.salience > 0 && (!pass0Best || c.salience > pass0Best.salience)) {
            pass0Best = c;
          }
        }
      }
    } else {
      rawNoteSalience.fill(0);
      rawNoteFund.fill(0);
      rawNoteUpper.fill(0);
      rawNoteHigh.fill(0);
    }

    // Iterative bottom-up envelope-bounded harmonic-subtraction extraction (Spectral Sieve)
    const pickedCandidates: CandidateScore[] = [];
    const frameAttackBoost = this.prevFrameRms > 1e-5 ? rms / this.prevFrameRms : 1.0;

    const hasPickedMidi = (midi: number): boolean => {
      const i = midi - this.minMidi;
      return i >= 0 && i < this.numNotes && pickedMask[i] === 1;
    };

    if (hasSignal && liveCount > 0) {
      let strongestSalience = 0;
      let resModified = false;

      for (let iter = 0; iter < this.maxPolyphony; iter++) {
        let best: CandidateScore | null = null;

        if (!resModified) {
          // Reuse pass-0 scores directly — res hasn't changed yet!
          best = pass0Best;
        } else {
          // Only re-score notes that had non-trivial energy before subtraction (skips ~80% of dead notes)
          for (let li = 0; li < liveCount; li++) {
            const idx = liveIndices[li];
            if (pickedMask[idx]) continue;
            const cand = pool[idx];
            this.scoreCandidateInto(
              this.minMidi + idx,
              idx,
              res,
              binHz,
              invBinHz,
              a4Scale,
              activeDetuneCents,
              centFactor,
              cand,
            );
            if (cand.salience <= 0) continue;
            if (!best || cand.salience > best.salience) {
              best = cand;
            }
          }
        }

        if (!best || best.salience < requiredSalience) break;

        // Bottom-up harmonic sieve priority: if a genuine lower fundamental whose harmonics
        // coincide with `best` (best - 12, -19, -24, -28) is also a clear un-picked candidate
        // with a real direct f0 peak, accept and subtract the LOWER fundamental first!
        // Remove HF speaker-rolloff compensation from `best` during comparison so 2f0/3f0
        // (e.g. G5/D6) can never outrank its own fundamental (G4) purely from +6 dB/oct boost.
        const bestF0Hz =
          this.partialFreq440[(best.midi - this.minMidi) * MAX_PRECOMP_HARMONICS] * a4Scale;
        const bestHfDiv =
          best.midi >= 72 && best.midi <= 87 && bestF0Hz > 500
            ? Math.min(2.2, bestF0Hz / 500)
            : 1.0;
        const bestUnboostedSal = best.salience / bestHfDiv;
        for (const lowerDelta of [28, 24, 19, 12]) {
          const lowerMidi = best.midi - lowerDelta;
          if (lowerMidi < this.minMidi || hasPickedMidi(lowerMidi)) continue;
          const lowerIdx = lowerMidi - this.minMidi;
          const lower = pool[lowerIdx];
          if (resModified) {
            this.scoreCandidateInto(
              lowerMidi,
              lowerIdx,
              res,
              binHz,
              invBinHz,
              a4Scale,
              activeDetuneCents,
              centFactor,
              lower,
            );
          }
          const isBassOctaveParent = lowerMidi <= 55 && lowerDelta === 12;
          const minLowerSalRatio = isBassOctaveParent ? 0.38 : 0.72;
          const minLowerFund = isBassOctaveParent
            ? Math.max(requiredSalience * 0.42, best.fundamentalEnergy * 0.45)
            : requiredSalience * 0.50;
          if (
            lower.salience >= requiredSalience &&
            lower.salience >= bestUnboostedSal * minLowerSalRatio &&
            lower.fundamentalEnergy >= minLowerFund &&
            lower.f0Prominence >= (lowerMidi < 48 ? 2.4 : 2.1) &&
            lower.oddHarmonicRatio >= (isBassOctaveParent ? 0.28 : 0.34) &&
            (!isBassOctaveParent || lower.matchedHarmonics >= 3)
          ) {
            best = lower;
            break;
          }
        }

        // Sub-octave ghost check (when a lower candidate has weak odd harmonics, prefer the octave above)
        const upperMidi = best.midi + 12;
        if (upperMidi <= this.maxMidi && !hasPickedMidi(upperMidi) && best.oddHarmonicRatio < 0.24) {
          const upperIdx = upperMidi - this.minMidi;
          const upper = pool[upperIdx];
          if (resModified) {
            this.scoreCandidateInto(
              upperMidi,
              upperIdx,
              res,
              binHz,
              invBinHz,
              a4Scale,
              activeDetuneCents,
              centFactor,
              upper,
            );
          }
          if (upper.salience >= best.salience * 0.7) {
            best = upper;
          }
        }

        // Crystalline prominence guard: in a noisy bar, genuine piano notes have sharp tonal needles
        if (best.meanProminence < 1.55 && best.salience < requiredSalience * 2.2) {
          this.subtractHarmonicTemplate(best, res, invBinHz, a4Scale, centFactor, 0.5);
          resModified = true;
          continue;
        }

        // Reject single-harmonic ultra-high bar glass clinks (>= E6) in noisy bar environments
        const preNoisyBar = Math.max(0, Math.min(1, (noiseFloorDb + 74) / 10));
        if (best.midi >= 88 && best.matchedHarmonics <= 1 && preNoisyBar > 0.40) {
          this.subtractHarmonicTemplate(best, res, invBinHz, a4Scale, centFactor, 0.80);
          resModified = true;
          continue;
        }

        // Difference-tone subharmonic guard (e.g. C3 + G3 triad spacing fabricating C2 at 65.4 Hz):
        // Never emit a bass subharmonic below an active/picked fifth (midi+12 & midi+19) unless direct
        // spectral peak energy at f0 itself is unmistakably strong and prominent!
        if (best.midi < 48) {
          const octUpIdx = best.midi + 12 - this.minMidi;
          const twelfthUpIdx = best.midi + 19 - this.minMidi;
          const hasOctUp =
            octUpIdx < this.numNotes && (pickedMask[octUpIdx] === 1 || this.noteStates[octUpIdx].active);
          const hasTwelfthUp =
            twelfthUpIdx < this.numNotes &&
            (pickedMask[twelfthUpIdx] === 1 || this.noteStates[twelfthUpIdx].active);
          if (
            hasOctUp &&
            hasTwelfthUp &&
            (best.fundamentalEnergy < requiredSalience * 0.85 || best.f0Prominence < 2.8)
          ) {
            this.subtractHarmonicTemplate(best, res, invBinHz, a4Scale, centFactor, 0.5);
            resModified = true;
            continue;
          }
        }

        const bestIdxCheck = best.midi - this.minMidi;
        const isExpectedNote = this.expectedMidiMask[bestIdxCheck] === 1;
        const bestStateCheck = this.noteStates[bestIdxCheck];
        const bestPrevFundMin = Math.min(bestStateCheck.rawFundPrev1, bestStateCheck.rawFundPrev2);
        const bestPrevSalMin = Math.min(bestStateCheck.rawSalPrev1, bestStateCheck.rawSalPrev2);
        const fundFloorRef = Math.max(bestPrevFundMin, this.minSalience * 0.35);
        const salFloorRef = Math.max(bestPrevSalMin, this.minSalience * 0.45);
        const bestIsFreshlyAttacking =
          (rawNoteFund[bestIdxCheck] > fundFloorRef * 1.5 &&
            rawNoteFund[bestIdxCheck] - bestPrevFundMin > this.minSalience * 0.55) ||
          (rawNoteSalience[bestIdxCheck] > salFloorRef * 1.5 &&
            rawNoteSalience[bestIdxCheck] - bestPrevSalMin > this.minSalience * 0.70);

        const isParentInDecay = (pIdx: number): boolean => {
          const pSt = this.noteStates[pIdx];
          return (
            pSt.active &&
            timeMs - pSt.onsetTimeMs > 80 &&
            rawNoteFund[pIdx] <= pSt.rawFundPrev1 * 1.05 &&
            rawNoteSalience[pIdx] <= pSt.rawSalPrev1 * 1.08
          );
        };

        // Decaying-tail harmonic overtone guard (runs on ALL iterations including iter=0!):
        // Suppress flat phone-AGC overtone echoes (e.g. G5 creeping up >250ms into G4's decay)
        // ONLY when the candidate is NOT freshly attacking (>1.5x jump) over a decaying parent!
        if (
          best.midi >= 70 &&
          !bestStateCheck.active &&
          !isExpectedNote &&
          !bestIsFreshlyAttacking &&
          frameAttackBoost < 1.055 &&
          fluxRatio < 1.35
        ) {
          let activeParentPeak = 0;
          let maxParentAgeMs = 0;
          for (const hDelta of [12, 19, 24, 28, 31]) {
            const pIdx = bestIdxCheck - hDelta;
            if (pIdx < 0) continue;
            const pState = this.noteStates[pIdx];
            if (pState.active) {
              const age = timeMs - pState.onsetTimeMs;
              if (age > maxParentAgeMs) maxParentAgeMs = age;
              if (pState.peakEnergy > activeParentPeak) activeParentPeak = pState.peakEnergy;
            } else if (pState.lastNoteOffMs >= 0 && timeMs - pState.lastNoteOffMs < 260) {
              const age = Math.max(300, timeMs - pState.onsetTimeMs);
              if (age > maxParentAgeMs) maxParentAgeMs = age;
              if (pState.lastPeakEnergy > activeParentPeak) activeParentPeak = pState.lastPeakEnergy;
            }
          }
          if (maxParentAgeMs > 250 && activeParentPeak > 0 && best.salience < activeParentPeak * 2.2) {
            this.subtractHarmonicTemplate(best, res, invBinHz, a4Scale, centFactor, 0.85, timeMs);
            resModified = true;
            continue;
          }
        }

        if (iter === 0) {
          strongestSalience = best.salience;
        } else {
          const isRichInnerChordNote =
            best.matchedHarmonics >= 4 &&
            best.upperHarmonicEnergy >= best.fundamentalEnergy * 0.35 &&
            best.meanProminence >= 4.0;
          const relFloor =
            isRichInnerChordNote || isExpectedNote || best.midi >= 72
              ? Math.min(this.polyphonyRelativeFloor, 0.14)
              : this.polyphonyRelativeFloor;
          if (best.salience < strongestSalience * relFloor) {
            break;
          }
          const leftIdx = bestIdxCheck - 1;
          const rightIdx = bestIdxCheck + 1;
          const leftFreshBlocking =
            leftIdx >= 0 &&
            !(bestIsFreshlyAttacking && isParentInDecay(leftIdx)) &&
            (pickedMask[leftIdx] === 1 ||
              (this.noteStates[leftIdx].active && rawNoteSalience[leftIdx] > best.salience * 1.9));
          const rightFreshBlocking =
            rightIdx < this.numNotes &&
            !(bestIsFreshlyAttacking && isParentInDecay(rightIdx)) &&
            (pickedMask[rightIdx] === 1 ||
              (this.noteStates[rightIdx].active &&
                rawNoteSalience[rightIdx] > best.salience * 1.9));
          const isAdjacentSkirt =
            (leftFreshBlocking || rightFreshBlocking) && best.salience < strongestSalience * 0.52;
          if (isAdjacentSkirt) {
            this.subtractHarmonicTemplate(best, res, invBinHz, a4Scale, centFactor, 0.5, timeMs);
            resModified = true;
            continue;
          }

          // Temporal ATTACK vs DECAY Harmonic Sieve:
          // 1) NEVER let a DECAYING lower note L (>80ms old, flat/falling) suppress a freshly
          //    struck upper note H showing >1.5x energy growth (fixes dropped G4, E5, G5 in scales!).
          // 2) On SIMULTANEOUS bass onsets (C2-B3, |t_H - t_L| <= 1-2 hops), suppress H up to
          //    1.8x (n=2), 1.2x (n=3), 0.8x (n=4..6) of L's fundamental unless Score expects {L, H}
          //    or H carries strong independent post-subtraction upper harmonics (genuine C3+C4 octave).
          let parentRefSalience = 0;
          let parentRefFund = 0;
          let combinedParentSalience = 0;
          let harmonicParentCount = 0;
          let parentAgeMs = 0;
          let matchedHigherHarmonic = false; // 4f0/5f0/6f0/7f0/8f0 (+24, +28, +31, +34, +36)
          let simultaneousBassGhost = false;

          const sieveDeltas = best.midi >= 80 ? [12, 19, 24, 28, 31, 34, 36] : [12, 19, 24, 28, 31];
          for (const hDelta of sieveDeltas) {
            const pIdx = best.midi - hDelta - this.minMidi;
            if (pIdx < 0) continue;
            const pPicked = pickedByIdx[pIdx];
            const pState = this.noteStates[pIdx];
            const pMidi = this.minMidi + pIdx;

            // Golden Rule: NEVER let a decaying lower note block a freshly struck upper note!
            if (bestIsFreshlyAttacking && isParentInDecay(pIdx)) {
              continue;
            }

            const pRaw =
              (hDelta === 12 || hDelta === 19) &&
              rawNoteSalience[pIdx] >= requiredSalience * 0.85 &&
              pool[pIdx].f0Prominence >= 2.2
                ? rawNoteSalience[pIdx] * 0.75
                : 0;
            const pCurSal = Math.max(
              pPicked?.salience ?? 0,
              pState.active ? pState.peakEnergy : 0,
              pRaw,
            );

            if (pCurSal > 0) {
              if (hDelta >= 24 && best.midi < 70 && !pPicked) continue;
              harmonicParentCount++;
              combinedParentSalience += pCurSal;
              const pFundNow = Math.max(pPicked?.fundamentalEnergy ?? 0, rawNoteFund[pIdx]);
              if (pCurSal > parentRefSalience) {
                parentRefSalience = pCurSal;
                parentRefFund = pFundNow;
              }
              if (hDelta >= 24 && best.midi >= 70) matchedHigherHarmonic = true;

              // Simultaneous bass-overtone guard (C2-B3): real pianos produce 2f0 up to 1.8x f0!
              // Scoped strictly to simultaneous onsets (or non-active sustained bass echoes) so
              // repeated RH chords over a held bass whole note (e.g. C4+E4+G4 over held C3) never block!
              const isSimultaneous =
                !pState.active || timeMs - pState.onsetTimeMs <= Math.max(85, this.hopMs * 2.5);
              const isUnstruckSustainedEcho = !bestStateCheck.active && !bestIsFreshlyAttacking;
              const scoreExpectsPair = isExpectedNote && this.expectedMidiMask[pIdx] === 1;
              if (
                pMidi <= 59 &&
                (isSimultaneous || isUnstruckSustainedEcho) &&
                !scoreExpectsPair &&
                !isExpectedNote &&
                pFundNow > this.minSalience * 0.45
              ) {
                const rawHFund = rawNoteFund[bestIdxCheck];
                const ratioLimit = hDelta === 12 ? 1.8 : hDelta === 19 ? 1.2 : 0.8;
                // A genuine simultaneous octave (C3+C4) or 12th chord tone (C3+G4 in C3+C4+E4+G4)
                // leaves >= 3 post-subtraction upper partials (f0 + 2f0 + 3f0) that solo bass k2Boost
                // or triad overtones (C4/E4 in C3+E3+G3) lack.
                const hasIndependentOctaveBody =
                  (hDelta === 12 &&
                    best.matchedHarmonics >= 3 &&
                    best.fundamentalEnergy > pFundNow * 0.30 &&
                    best.secondHarmonicEnergy > pFundNow * 0.14 &&
                    best.upperHarmonicEnergy > pFundNow * 0.18) ||
                  (hDelta === 19 &&
                    best.matchedHarmonics >= 3 &&
                    best.fundamentalEnergy > pFundNow * 0.22 &&
                    best.secondHarmonicEnergy > pFundNow * 0.12);
                if (rawHFund <= pFundNow * ratioLimit && !hasIndependentOctaveBody) {
                  simultaneousBassGhost = true;
                }
              }
            }
            if (pState.active) {
              const age = timeMs - pState.onsetTimeMs;
              if (age > parentAgeMs) parentAgeMs = age;
            }
          }

          if (simultaneousBassGhost) {
            this.subtractHarmonicTemplate(best, res, invBinHz, a4Scale, centFactor, 0.85, timeMs);
            resModified = true;
            continue;
          }

          if (parentRefSalience > 0) {
            const isAlreadyActive = bestStateCheck.active;
            const isLowOctaveDouble =
              harmonicParentCount === 1 && !matchedHigherHarmonic && best.midi <= 63;
            const hasRichIndependentHarmonics = isLowOctaveDouble
              ? best.matchedHarmonics >= 2 && best.upperHarmonicEnergy >= best.fundamentalEnergy * 0.25
              : best.matchedHarmonics >= 3 && best.upperHarmonicEnergy >= best.fundamentalEnergy * 0.35;
            const isHollowResidual =
              best.midi >= 60 &&
              ((best.secondHarmonicEnergy > 0 &&
                best.fundamentalEnergy < best.secondHarmonicEnergy * 0.38) ||
                (best.fundamentalEnergy > 0 &&
                  best.secondHarmonicEnergy < best.fundamentalEnergy * 0.12));
            const hasFreshOnsetFlux =
              !isAlreadyActive && (bestIsFreshlyAttacking || (fluxRatio >= 1.32 && frameAttackBoost >= 1.15));

            let ghostRatio: number;
            if (isExpectedNote) {
              ghostRatio = matchedHigherHarmonic ? 0.22 : 0.14;
            } else if (matchedHigherHarmonic) {
              ghostRatio = harmonicParentCount >= 2 ? 0.82 : 0.68;
            } else if (best.midi >= 72) {
              ghostRatio = harmonicParentCount >= 2 ? 0.88 : 0.64;
            } else if (best.midi >= 70) {
              ghostRatio = 0.56;
            } else if (harmonicParentCount >= 2 && best.midi >= 64) {
              ghostRatio = hasFreshOnsetFlux ? 0.34 : 0.44;
            } else {
              ghostRatio = 0.16;
            }

            if (isHollowResidual && !isExpectedNote) {
              ghostRatio = Math.max(ghostRatio, 0.85);
            } else if (!hasRichIndependentHarmonics && !isExpectedNote) {
              ghostRatio = Math.max(ghostRatio, 0.58);
            } else if (
              !isExpectedNote &&
              best.midi >= 60 &&
              best.secondHarmonicEnergy > 0 &&
              best.fundamentalEnergy < best.secondHarmonicEnergy * 1.05
            ) {
              ghostRatio = Math.max(ghostRatio, 0.30);
            } else if (
              !isExpectedNote &&
              preNoisyBar < 0.85 &&
              best.midi >= 65 &&
              parentRefFund > 0 &&
              best.fundamentalEnergy < parentRefFund * 0.60
            ) {
              ghostRatio = Math.max(ghostRatio, 0.31);
            }
            if (
              !isAlreadyActive &&
              !isExpectedNote &&
              !bestIsFreshlyAttacking &&
              parentAgeMs > 250 &&
              fluxRatio < 1.15 &&
              frameAttackBoost < 1.12
            ) {
              ghostRatio = Math.max(ghostRatio, 0.85);
            }
            const refEnergy =
              harmonicParentCount >= 2 && !isExpectedNote && best.midi >= 67
                ? Math.max(parentRefSalience, combinedParentSalience * 0.72)
                : parentRefSalience;
            if (best.salience < refEnergy * ghostRatio) {
              this.subtractHarmonicTemplate(best, res, invBinHz, a4Scale, centFactor, 0.85, timeMs);
              resModified = true;
              continue;
            }
          }

          // Reject sympathetic sub-octave echoes BELOW an already-picked OR currently-ringing note
          const upperOctIdx = best.midi + 12 - this.minMidi;
          const upper2OctIdx = best.midi + 24 - this.minMidi;
          const upperOct = upperOctIdx < this.numNotes ? pickedByIdx[upperOctIdx] : null;
          const upper2Oct = upper2OctIdx < this.numNotes ? pickedByIdx[upper2OctIdx] : null;
          const activeUpperOct =
            upperOctIdx < this.numNotes && this.noteStates[upperOctIdx].active
              ? this.noteStates[upperOctIdx]
              : null;
          const activeUpper2Oct =
            upper2OctIdx < this.numNotes && this.noteStates[upper2OctIdx].active
              ? this.noteStates[upper2OctIdx]
              : null;
          const upperRefSalience = Math.max(
            upperOct?.salience ?? 0,
            upper2Oct?.salience ?? 0,
            activeUpperOct ? activeUpperOct.peakEnergy : 0,
            activeUpper2Oct ? activeUpper2Oct.peakEnergy : 0,
          );
          if (upperRefSalience > 0) {
            const isAlreadyActive = this.noteStates[bestIdxCheck].active;
            let subGhostRatio = best.oddHarmonicRatio < 0.36 ? 0.52 : 0.35;
            const upperAgeMs = Math.max(
              activeUpperOct ? timeMs - activeUpperOct.onsetTimeMs : 0,
              activeUpper2Oct ? timeMs - activeUpper2Oct.onsetTimeMs : 0,
            );
            if (!isAlreadyActive && upperAgeMs > 250 && fluxRatio < 1.15 && frameAttackBoost < 1.12) {
              subGhostRatio = Math.max(subGhostRatio, 0.58);
            }
            if (best.salience < upperRefSalience * subGhostRatio) {
              this.subtractHarmonicTemplate(best, res, invBinHz, a4Scale, centFactor, 0.70, timeMs);
              resModified = true;
              continue;
            }
          }

          // Reject isolated ultra-high overtone / glass-clink spikes (>= E6) when lower piano notes dominate
          if (best.midi >= 88 && best.salience < strongestSalience * 0.55) {
            this.subtractHarmonicTemplate(best, res, invBinHz, a4Scale, centFactor, 0.80, timeMs);
            resModified = true;
            continue;
          }
        }

        const bestIdx = best.midi - this.minMidi;
        pickedCandidates.push(best);
        pickedMask[bestIdx] = 1;
        pickedByIdx[bestIdx] = best;

        this.subtractHarmonicTemplate(best, res, invBinHz, a4Scale, centFactor, 0.90, timeMs);
        resModified = true;
      }
    }

    // Polyphonic median Auto-A4 tuning tracker (works even during 4-note chords on a -32¢ bar piano!)
    const fastA4Updates = Math.max(12, Math.round(25 / this.hopScale));
    if (pickedCandidates.length >= 1 && pickedCandidates.length <= 4) {
      const validOffsets: number[] = [];
      for (let i = 0; i < pickedCandidates.length; i++) {
        const c = pickedCandidates[i];
        if (
          c.midi >= 48 &&
          c.midi <= 82 &&
          c.matchedHarmonics >= 2 &&
          c.meanProminence >= 2.0 &&
          Math.abs(c.centsOffset) <= 44
        ) {
          validOffsets.push(c.centsOffset);
        }
      }

      if (validOffsets.length > 0) {
        validOffsets.sort((a, b) => a - b);
        const medianCents = validOffsets[validOffsets.length >> 1];
        const alpha =
          this.a4UpdateCount < fastA4Updates
            ? 1 - Math.pow(1 - 0.14, this.hopScale)
            : 1 - Math.pow(1 - 0.035, this.hopScale);
        const targetA4 = this.estimatedA4Hz * Math.pow(2, medianCents / 1200);
        const clampedA4 = Math.max(420, Math.min(462, targetA4));
        this.estimatedA4Hz = this.estimatedA4Hz * (1 - alpha) + clampedA4 * alpha;
        this.a4UpdateCount++;
      }
    }

    // Normalize noteEnergies for UI display
    if (hasSignal || anyNoteStateLive) {
      let maxRaw = 0.05;
      for (let idx = 0; idx < this.numNotes; idx++) {
        if (rawNoteSalience[idx] > maxRaw) maxRaw = rawNoteSalience[idx];
      }
      const invMaxRaw = 1 / maxRaw;
      for (let idx = 0; idx < this.numNotes; idx++) {
        const v = rawNoteSalience[idx] * invMaxRaw;
        this.noteEnergies[idx] = v > 1 ? 1 : v;
      }
    } else {
      this.noteEnergies.fill(0);
    }

    const events: MidiNoteEvent[] = [];
    const activeNotes: ActiveDetectedNote[] = [];

    // Shared hop-invariant constants for this frame
    const noisyBarFactor = Math.max(0, Math.min(1, (noiseFloorDb + 74) / 10));
    const activeSmoothAlpha = 1 - Math.pow(1 - 0.4, this.hopScale);
    const absentSmoothAlpha = 1 - Math.pow(1 - 0.3, this.hopScale);
    const sustainFollowAlpha = 1 - Math.pow(1 - 0.035, this.hopScale);
    const perHopPitchTol = Math.max(10, 18 * Math.min(1, this.hopScale));
    const damperLookbackHops = Math.max(
      2,
      Math.min(ENERGY_HIST_LEN - 1, Math.round(42 / this.hopMs)),
    );
    const damperDtSec = damperLookbackHops * this.hopSec;

    const emitNoteOff = (st: NoteTrackerState, midi: number, curE: number) => {
      const durationMs = Math.max(0, timeMs - st.onsetTimeMs);
      st.active = false;
      st.absentFrames = 0;
      st.damperDropFrames = 0;
      st.lastNoteOffMs = timeMs;
      st.lastPeakEnergy = st.peakEnergy;
      st.dampingTailActive = curE > this.minSalience * 0.45;
      st.minEnergySinceOff = curE;
      st.inInitialAttack = false;
      st.hasDecayed = false;
      st.peakEnergy = 0;
      st.sustainLevel = 0;
      st.peakLowMag = 0;
      st.sustainLowMag = 0;
      st.lastLowDecayDb = 0;
      st.minEnergySincePeak = 0;
      st.peakFund = 0;
      st.minFundSincePeak = 0;
      st.peakUpperHarm = 0;
      st.minUpperHarmSincePeak = 0;
      st.histCount = 0;
      events.push({
        type: 'noteOff',
        midi,
        name: this.midiNames[midi - this.minMidi],
        timeMs,
        velocity: 0,
        confidence: st.lastConfidence,
        centsOffset: st.lastCentsOffset,
        durationMs,
      });
    };

    if (hasSignal || anyNoteStateLive)
    for (let idx = 0; idx < this.numNotes; idx++) {
      const midi = this.minMidi + idx;
      const st = this.noteStates[idx];
      const detected = pickedByIdx[idx];
      const rawEnergy = rawNoteSalience[idx];
      const curE = detected ? detected.salience : rawEnergy;
      const curFund = detected ? detected.fundamentalEnergy : rawNoteFund[idx];
      const curUpper = detected ? detected.upperHarmonicEnergy : rawNoteUpper[idx];

      // Track post-damper decaying tail so a freshly released note never re-triggers on its own
      // residual tail while still immediately re-arming on a genuine new hammer strike!
      if (!st.active && st.dampingTailActive) {
        if (curE < st.minEnergySinceOff) {
          st.minEnergySinceOff = curE;
        }
        const tailFaded = curE < this.minSalience * 0.65 || timeMs - st.lastNoteOffMs > 450;
        const reqTailFlux = 1.15 + noisyBarFactor * 0.16;
        const reqTailBoost = 1.12 + noisyBarFactor * 0.08;
        const freshStrikeRebound =
          detected !== null &&
          curE > st.minEnergySinceOff * (1.42 + noisyBarFactor * 0.15) &&
          curE > Math.min(st.prevEnergy, st.prev2Energy) * 1.18 &&
          (fluxRatio >= reqTailFlux || frameAttackBoost >= reqTailBoost || curE > st.lastPeakEnergy * 0.78);
        if (tailFaded || freshStrikeRebound) {
          st.dampingTailActive = false;
        }
      }

      if (detected) {
        const conf = Math.min(1, detected.salience / Math.max(this.minSalience * 4, 0.08));
        const isLowConfBar = noisyBarFactor > 0.35 && conf < 0.30;

        // Pitch stationarity check during confirmation: gliding human speech shifts rapidly across
        // hops, while razor-sharp high-confidence piano needles (prominence >= 5.0 & !isLowConfBar)
        // can shift ~20-30¢ on frame 1->2 solely from bass-octave lobe subtraction!
        const hopTol = isLowConfBar ? Math.min(perHopPitchTol, 7.0) : perHopPitchTol;
        const totalTol = isLowConfBar ? 11 : 22;
        const pitchStable =
          st.presentFrames === 0 ||
          (!isLowConfBar && detected.meanProminence >= 5.0) ||
          (Math.abs(detected.centsOffset - st.pendingCents) <= hopTol &&
            Math.abs(detected.centsOffset - st.firstPendingCents) <= totalTol);

        if (!st.active && !pitchStable) {
          st.presentFrames = 1;
          st.pendingCents = detected.centsOffset;
          st.firstPendingCents = detected.centsOffset;
        } else {
          if (st.presentFrames === 0) {
            st.firstPendingCents = detected.centsOffset;
          }
          st.presentFrames++;
          st.pendingCents = detected.centsOffset;
        }

        st.absentFrames = 0;
        st.lastConfidence = conf;
        st.lastCentsOffset = detected.centsOffset;

        if (!st.active) {
          const hasSubOctaveNeighbor =
            hasPickedMidi(midi + 12) ||
            hasPickedMidi(midi + 24) ||
            (midi + 12 <= this.maxMidi && this.noteStates[midi + 12 - this.minMidi].active);
          let hasUpperHarmonicParent = false;
          let hasEmergingLowerParent = false;
          let hasEmergingBassParent = false;
          let hasStrongEmergingBass = false;
          const emergingDeltas = midi >= 80 ? [12, 19, 24, 28, 31, 34, 36] : [12, 19, 24, 28, 31];
          for (const hDelta of emergingDeltas) {
            const pIdx = idx - hDelta;
            if (pIdx < 0) continue;
            const pMidi = this.minMidi + pIdx;
            const pState = this.noteStates[pIdx];
            const pRaw = rawNoteSalience[pIdx];
            if (pickedMask[pIdx] === 1 || pState.active || pRaw >= requiredSalience * 0.85) {
              hasUpperHarmonicParent = true;
            }
            if (
              noisyBarFactor < 0.60 &&
              !pState.active &&
              !(
                pState.lastNoteOffMs >= 0 &&
                pRaw < pState.lastPeakEnergy * 0.55 &&
                pRaw <= pState.prev2Energy * 1.05
              )
            ) {
              const pF0Bin = Math.round(
                this.partialFreq440[pIdx * MAX_PRECOMP_HARMONICS] * a4Scale * invBinHz,
              );
              const pBinPeak =
                pF0Bin >= 1 && pF0Bin < specLimit - 1
                  ? Math.max(mag[pF0Bin - 1], mag[pF0Bin], mag[pF0Bin + 1])
                  : 0;
              const pLocShelf =
                pF0Bin >= 1 && pF0Bin < specLimit - 1 ? Math.max(locFloor[pF0Bin], 1e-4) : 1;

              // Real emerging bass fundamental (C2-G3, <=55): hold its 2f0/3f0 overtones (+12/+19)
              // and high 5f0/7f0/8f0 overtones (>= D5) so G2/B2/D3/E3/F3/G3 settle before overtones fire!
              if (
                pMidi <= 55 &&
                (hDelta === 12 ||
                  hDelta === 19 ||
                  (midi >= 74 && (hDelta === 28 || hDelta === 34 || hDelta === 36))) &&
                pBinPeak > floor[pF0Bin] * 3.0 &&
                pBinPeak > pLocShelf * 1.85 &&
                pBinPeak > 0.015
              ) {
                hasEmergingBassParent = true;
                hasEmergingLowerParent = true;
                if (pBinPeak > 0.08) {
                  hasStrongEmergingBass = true;
                }
              } else if (
                (hDelta === 12 || hDelta === 19) &&
                midi >= 64 &&
                pRaw >= 0.002 &&
                !(detected.meanProminence >= 6.5 && rawNoteFund[pIdx] <= 0.0005) &&
                pBinPeak > floor[pF0Bin] * 2.6
              ) {
                hasEmergingLowerParent = true;
              }
            }
          }
          const richIndependent =
            detected.matchedHarmonics >= 3 &&
            detected.upperHarmonicEnergy >= detected.fundamentalEnergy * 0.35;
          const blockFastStrike =
            hasSubOctaveNeighbor ||
            hasUpperHarmonicParent ||
            hasEmergingLowerParent ||
            (noisyBarFactor > 0.45 && midi >= 86) ||
            isLowConfBar;

          let hasLowerHarmonicF0 = false;
          if (midi >= 72) {
            for (const hDelta of [12, 19, 24, 28, 31, 34, 36]) {
              const pIdx = idx - hDelta;
              if (pIdx < 0) continue;
              if (
                pickedMask[pIdx] === 1 ||
                this.noteStates[pIdx].active ||
                rawNoteFund[pIdx] > this.minSalience * 0.16 ||
                rawNoteSalience[pIdx] > this.minSalience * 0.40
              ) {
                hasLowerHarmonicF0 = true;
                break;
              }
              const pF0Bin = Math.round(
                this.partialFreq440[pIdx * MAX_PRECOMP_HARMONICS] * a4Scale * invBinHz,
              );
              if (pF0Bin >= 1 && pF0Bin < specLimit - 1) {
                const pBinPeak = Math.max(mag[pF0Bin - 1], mag[pF0Bin], mag[pF0Bin + 1]);
                const pLocShelf = Math.max(locFloor[pF0Bin], 1e-4);
                if (pBinPeak > floor[pF0Bin] * 3.0 && pBinPeak > pLocShelf * 1.8 && pBinPeak > 0.015) {
                  hasLowerHarmonicF0 = true;
                  break;
                }
              }
            }
          }
          const highRegisterFastLatch =
            midi >= 72 &&
            midi <= 84 &&
            !blockFastStrike &&
            !hasLowerHarmonicF0 &&
            !st.dampingTailActive &&
            noisyBarFactor < 0.30 &&
            detected.f0Prominence >= 6.0 &&
            detected.secondHarmonicEnergy > 0.0010;

          const upperRegisterPing =
            midi >= 72 &&
            midi <= 84 &&
            !blockFastStrike &&
            !hasLowerHarmonicF0 &&
            !st.dampingTailActive &&
            noisyBarFactor < 0.25 &&
            detected.f0Prominence >= 4.0 &&
            detected.meanProminence >= 3.5 &&
            detected.salience >= requiredSalience * 1.15 &&
            (detected.matchedHarmonics >= 2 || detected.f0Prominence >= 5.5) &&
            (frameAttackBoost >= 1.10 || fluxRatio >= 1.10);

          const fastStrike =
            highRegisterFastLatch ||
            upperRegisterPing ||
            (!blockFastStrike &&
              !st.dampingTailActive &&
              (Math.abs(detected.centsOffset) <= 14 ||
                detected.salience > this.minSalience * 4.0) &&
              detected.salience > this.minSalience * (2.5 + noisyBarFactor * 0.6) &&
              detected.matchedHarmonics >= 3 &&
              detected.meanProminence >= 2.6 + noisyBarFactor * 1.0 &&
              frameAttackBoost > 1.24);

          // At fine 512-hop cadence in noisy bars:
          // - Low-confidence bar candidates (conf < 0.30, typical vocal chest/vowel range) must hold
          //   rock-solid stationary pitch for ~43ms (5 hops @ 512) so gliding speech syllables fail!
          // - Non-independent harmonic neighbors & glass-clink register require ~32-42ms confirmation.
          // - Genuine piano strikes (conf >= 0.30) still confirm in 2 hops (~37-48ms onset latency)!
          const isBarRiskCandidate =
            isLowConfBar ||
            (hasUpperHarmonicParent && !richIndependent) ||
            hasSubOctaveNeighbor ||
            midi >= 86 ||
            (frameAttackBoost < 1.14 && fluxRatio < 1.22 && detected.meanProminence < 4.5);
          const barConfirmFrames = isLowConfBar
            ? Math.max(this.onsetConfirmFrames, Math.round(52 / this.hopMs))
            : midi >= 86
              ? Math.max(this.onsetConfirmFrames, Math.round(42 / this.hopMs))
              : Math.max(this.onsetConfirmFrames, Math.round(32 / this.hopMs));
          const isExpectedHint = this.expectedMidiMask[idx] === 1;
          // If a lower fundamental is visibly ramping up, hold the upper overtone candidate
          // so the lower fundamental settles and strips its harmonic comb before any overtone fires!
          const emergingConfirmFrames =
            hasStrongEmergingBass && !isExpectedHint
              ? this.onsetConfirmFrames + (this.hopMs < 15 ? 6 : 3)
              : hasEmergingBassParent && !isExpectedHint
                ? this.onsetConfirmFrames + (this.hopMs < 15 ? 4 : 3)
                : hasEmergingLowerParent && !isExpectedHint
                  ? this.onsetConfirmFrames + (this.hopMs < 15 ? 2 : 1)
                  : this.onsetConfirmFrames;
          const effectiveConfirmFrames =
            noisyBarFactor > 0.35 && isBarRiskCandidate
              ? Math.max(barConfirmFrames, emergingConfirmFrames)
              : emergingConfirmFrames;

          // Reject low-tonality, low-confidence broadband bar speech murmur when no piano dominates
          const isBarSpeechMurmur =
            noisyBarFactor > 0.45 &&
            conf < 0.28 &&
            tonalityScore < 0.42 &&
            detected.meanProminence < 3.6;

          // Guard against weak honky-tonk beating / resonant-room echo rebounds right after a noteOff:
          // - In all rooms, a weak decaying echo (<42% of peak, or <56% with Extra Echo Guard) within
          //   750ms of noteOff without a crisp hammer strike is a room/soundboard echo, not a fresh key!
          // - In noisy bars, slow bass beating cycles (C3 ~1.8s period) can dip and rebound weak tails
          //   550-900ms later while another hand spikes global fluxRatio.
          const sinceOff = timeMs - st.lastNoteOffMs;
          const isStrongEcho = this.echoGuard === 'strong';
          const roomEchoRatio = isStrongEcho ? 0.56 : 0.42;
          const isWeakBeatingRebound =
            (sinceOff < 550 &&
              detected.salience < st.lastPeakEnergy * (isStrongEcho ? 0.72 : 0.65) &&
              fluxRatio < 1.25 + noisyBarFactor * 0.12) ||
            (sinceOff < 750 &&
              detected.salience < st.lastPeakEnergy * roomEchoRatio &&
              fluxRatio < (isStrongEcho ? 1.45 : 1.32) &&
              frameAttackBoost < 1.22) ||
            (noisyBarFactor >= 0.35 &&
              sinceOff < 900 &&
              detected.salience < st.lastPeakEnergy * 0.48);

          if (
            !st.dampingTailActive &&
            !isBarSpeechMurmur &&
            (st.presentFrames >= effectiveConfirmFrames || fastStrike) &&
            !isWeakBeatingRebound
          ) {
            st.active = true;
            st.onsetTimeMs = timeMs;
            st.lastOnsetMs = timeMs;
            st.inInitialAttack = true;
            st.hasDecayed = false;
            st.peakEnergy = detected.salience;
            st.sustainLevel = detected.salience;
            st.peakLowMag = 0;
            st.sustainLowMag = 0;
            st.lastLowDecayDb = 0;
            st.minEnergySincePeak = detected.salience;
            st.peakFund = curFund;
            st.minFundSincePeak = curFund;
            st.peakUpperHarm = curUpper;
            st.minUpperHarmSincePeak = curUpper;
            st.damperDropFrames = 0;
            st.histWriteIdx = 0;
            st.histCount = 0;
            const velocity = Math.min(1, Math.max(0.15, Math.sqrt(detected.salience * 3.5)));
            events.push({
              type: 'noteOn',
              midi,
              name: midiToName(midi),
              timeMs,
              velocity,
              confidence: conf,
              centsOffset: detected.centsOffset,
            });
          }
        } else {
          // Track initial attack crest -> decay valley -> PER-NOTE ENVELOPE RE-STRIKE!
          const sinceLast = timeMs - st.lastOnsetMs;
          if (st.inInitialAttack) {
            if (curFund >= st.peakFund * 0.96 && sinceLast < 85) {
              if (curFund > st.peakFund) st.peakFund = curFund;
              st.minFundSincePeak = st.peakFund;
            } else {
              st.inInitialAttack = false;
              st.minFundSincePeak = curFund;
            }
            if (detected.salience > st.peakEnergy) {
              st.peakEnergy = detected.salience;
              st.sustainLevel = detected.salience;
            }
            if (curUpper > st.peakUpperHarm) st.peakUpperHarm = curUpper;
            st.minEnergySincePeak = Math.min(st.peakEnergy, detected.salience);
            st.minUpperHarmSincePeak = Math.min(st.peakUpperHarm, curUpper);
          }

          if (!st.inInitialAttack) {
            if (curFund < st.minFundSincePeak) st.minFundSincePeak = curFund;
            if (detected.salience < st.minEnergySincePeak) st.minEnergySincePeak = detected.salience;
            if (curUpper < st.minUpperHarmSincePeak) st.minUpperHarmSincePeak = curUpper;

            if (
              st.minFundSincePeak < st.peakFund * 0.88 ||
              st.minUpperHarmSincePeak < st.peakUpperHarm * 0.76
            ) {
              st.hasDecayed = true;
            }

            // Gently track slow natural string decay so sustainLevel reflects held energy even at 1200ms+
            if (detected.salience > st.sustainLevel) {
              st.sustainLevel = st.sustainLevel * 0.85 + detected.salience * 0.15;
            } else {
              st.sustainLevel =
                st.sustainLevel * (1 - sustainFollowAlpha) + detected.salience * sustainFollowAlpha;
            }

            const fundRatio = st.minFundSincePeak > 0 ? curFund / st.minFundSincePeak : 1;
            const salienceRatio =
              st.minEnergySincePeak > 0 ? detected.salience / st.minEnergySincePeak : 1;
            const upperRatio =
              st.minUpperHarmSincePeak > 0 ? curUpper / st.minUpperHarmSincePeak : 1;

            // 1) Per-Note Envelope Re-Strike Detection (Twinkle Twinkle C4-C4, G4-G4, A4-A4):
            // Even while note[m] is still active/decaying, a crisp >= +4.5 dB (~1.68x) positive
            // attack jump on POST-SUBTRACTION fundamental within 1-2 hops after >=60ms emits an
            // immediate noteOff(m) + fresh noteOn(m)! Using post-subtraction curFund prevents a
            // newly struck lower octave/twelfth (e.g. C3 under sustaining C4) from spoofing re-strike.
            const prevMinCurFund = Math.min(
              st.prevFund,
              st.prev2Fund > 0 ? st.prev2Fund : st.prevFund,
            );
            const prevMinCurSal = Math.min(
              st.prevEnergy,
              st.prev2Energy > 0 ? st.prev2Energy : st.prevEnergy,
            );
            let lowerParentJustAttacked = false;
            for (const hDelta of [12, 19]) {
              const pIdx = idx - hDelta;
              if (pIdx >= 0) {
                const pSt = this.noteStates[pIdx];
                if (
                  (pSt.active && timeMs - pSt.lastOnsetMs <= Math.max(55, this.hopMs * 2)) ||
                  (pickedMask[pIdx] === 1 && !pSt.active)
                ) {
                  lowerParentJustAttacked = true;
                  break;
                }
              }
            }
            const selfF0Hz = this.partialFreq440[idx * MAX_PRECOMP_HARMONICS] * a4Scale;
            const selfBin = Math.round(selfF0Hz * invBinHz);
            const selfBinMag = selfBin >= 1 && selfBin < specLimit - 1 ? mag[selfBin] : 0;
            const self3Bin = Math.round(
              this.partialFreq440[idx * MAX_PRECOMP_HARMONICS + 2] * a4Scale * invBinHz,
            );
            const self3Mag = self3Bin >= 1 && self3Bin < specLimit - 1 ? mag[self3Bin] : 0;
            let adjNeighborJustStruck = false;
            for (const adjDelta of [-1, 1]) {
              const aIdx = idx + adjDelta;
              if (aIdx >= 0 && aIdx < this.numNotes && !this.noteStates[aIdx].active) {
                const aBin = Math.round(
                  this.partialFreq440[aIdx * MAX_PRECOMP_HARMONICS] * a4Scale * invBinHz,
                );
                const a3Bin = Math.round(
                  this.partialFreq440[aIdx * MAX_PRECOMP_HARMONICS + 2] * a4Scale * invBinHz,
                );
                const a3Mag = a3Bin >= 1 && a3Bin < specLimit - 1 ? mag[a3Bin] : 0;
                if (
                  pickedMask[aIdx] === 1 ||
                  (aBin >= 1 &&
                    aBin < specLimit - 1 &&
                    mag[aBin] > 0.04 &&
                    (mag[aBin] > selfBinMag * 1.05 ||
                      (mag[aBin] >= selfBinMag * 0.65 &&
                        a3Mag > 0.012 &&
                        a3Mag > self3Mag * 0.75)))
                ) {
                  adjNeighborJustStruck = true;
                  break;
                }
              }
            }
            const fastEnvelopeRestrike =
              noisyBarFactor < 0.35 &&
              !lowerParentJustAttacked &&
              !adjNeighborJustStruck &&
              sinceLast >= 60 &&
              st.hasDecayed &&
              prevMinCurFund > 0 &&
              curFund > this.minSalience * 0.70 &&
              curFund > st.prevFund * 1.22 &&
              curFund >= st.peakFund * 0.50 &&
              (curFund >= prevMinCurFund * 1.68 ||
                (detected.salience >= prevMinCurSal * 1.68 && curFund >= prevMinCurFund * 1.40));

            // 2) Adaptive noise-aware hammer re-attack gate (also catches softer legato re-strikes
            //    while resisting phone-AGC creep & honky-tonk unison beating in noisy bars).
            const reqFlux = 1.12 + noisyBarFactor * 0.19;
            const reqFundPeak = 0.56 + noisyBarFactor * 0.12;
            const hasHammerFlux =
              fluxRatio >= reqFlux && (frameAttackBoost >= 1.05 || upperRatio >= 1.25);
            const recoveredNearPeak = curFund >= st.peakFund * reqFundPeak;
            const refPrevFund = Math.min(st.prevFund, st.prev2Fund > 0 ? st.prev2Fund : st.prevFund);
            const isTrueReattack =
              !adjNeighborJustStruck &&
              sinceLast >= this.minReattackMs &&
              st.hasDecayed &&
              recoveredNearPeak &&
              hasHammerFlux &&
              fundRatio >= 1.28 + noisyBarFactor * 0.10 &&
              salienceRatio >= 1.35 + noisyBarFactor * 0.10 &&
              curFund > st.prevFund * 1.01 &&
              curFund > refPrevFund * (1.12 + noisyBarFactor * 0.06) &&
              curFund - st.minFundSincePeak > this.minSalience * (0.75 + noisyBarFactor * 0.25);

            if (fastEnvelopeRestrike || isTrueReattack) {
              const prevDurationMs = Math.max(0, timeMs - st.onsetTimeMs);
              events.push({
                type: 'noteOff',
                midi,
                name: this.midiNames[idx],
                timeMs,
                velocity: 0,
                confidence: st.lastConfidence,
                centsOffset: st.lastCentsOffset,
                durationMs: prevDurationMs,
              });
              st.lastOnsetMs = timeMs;
              st.onsetTimeMs = timeMs;
              st.inInitialAttack = true;
              st.hasDecayed = false;
              st.peakEnergy = detected.salience;
              st.sustainLevel = detected.salience;
              st.peakLowMag = 0;
              st.sustainLowMag = 0;
              st.lastLowDecayDb = 0;
              st.minEnergySincePeak = detected.salience;
              st.peakFund = curFund;
              st.minFundSincePeak = curFund;
              st.peakUpperHarm = curUpper;
              st.minUpperHarmSincePeak = curUpper;
              st.damperDropFrames = 0;
              st.histWriteIdx = 0;
              st.histCount = 0;
              const velocity = Math.min(1, Math.max(0.2, Math.sqrt(detected.salience * 3.5)));
              events.push({
                type: 'noteOn',
                midi,
                name: this.midiNames[idx],
                timeMs,
                velocity,
                confidence: conf,
                centsOffset: detected.centsOffset,
                isReattack: true,
              });
            }
          }
        }
      } else {
        st.presentFrames = 0;
        if (st.active) {
          // Track decay while unpicked; in noisy honky-tonk bars use a deeper floor (0.34*minSalience)
          // and 140ms beat-trough bridge so held overlong notes survive 2nd/3rd beat troughs cleanly!
          const holdFloor = Math.max(
            this.minSalience * (noisyBarFactor >= 0.35 ? 0.34 : 0.48),
            Math.min(st.peakEnergy * 0.10, st.sustainLevel * 0.18),
          );
          const stillRinging = rawEnergy > holdFloor;
          if (stillRinging) {
            st.absentFrames = Math.max(0, st.absentFrames - 1);
            st.inInitialAttack = false;
            if (curFund < st.minFundSincePeak) {
              st.minFundSincePeak = curFund;
              if (st.minFundSincePeak < st.peakFund * 0.88) st.hasDecayed = true;
            }
            if (curUpper < st.minUpperHarmSincePeak) {
              st.minUpperHarmSincePeak = curUpper;
              if (st.minUpperHarmSincePeak < st.peakUpperHarm * 0.76) st.hasDecayed = true;
            }
            if (rawEnergy < st.minEnergySincePeak) {
              st.minEnergySincePeak = rawEnergy;
            }
          } else {
            st.absentFrames++;
            // Apply 60ms release grace to bass/low-mid fundamentals (midi < 58, e.g. F3) so they never
            // flicker off while harmonics ring, while keeping snappy 4-hop release for rapid mid/upper chords!
            const minGraceFrames =
              midi < 58
                ? Math.max(this.releaseHoldFrames, Math.ceil(60 / this.hopMs))
                : this.releaseHoldFrames;
            const beatBridgeFrames = Math.max(
              minGraceFrames,
              Math.round(140 / this.hopMs),
            );
            const effectiveReleaseFrames =
              noisyBarFactor >= 0.35 && st.damperDropFrames === 0
                ? beatBridgeFrames
                : minGraceFrames;
            if (st.absentFrames >= effectiveReleaseFrames) {
              emitNoteOff(st, midi, curE);
            }
          }
        }
      }

      // Physics-based Piano Damper-Drop Release Detection (evaluated on RAW un-shelved partials):
      // Reading raw magSpectrum at the locked pitch of the active note avoids false drops from bar
      // speech raising localShelf, while comparing k=1..3 (physLow) against k=4..6 (physHigh)
      // and bounding against the physical max unison-beating slope (~0.145 * f0 dB/s) cleanly
      // separates real felt-damper contact from honky-tonk string beating!
      if (st.active) {
        const phys = this.measureActivePartials(midi, st.lastCentsOffset, binHz);
        if (phys.lowMag > st.peakLowMag) {
          st.peakLowMag = phys.lowMag;
          if (st.inInitialAttack) st.sustainLowMag = phys.lowMag;
        }
        if (st.sustainLowMag === 0) {
          st.sustainLowMag = phys.lowMag;
        } else if (!st.inInitialAttack) {
          if (phys.lowMag > st.sustainLowMag) {
            st.sustainLowMag = st.sustainLowMag * 0.85 + phys.lowMag * 0.15;
          } else {
            st.sustainLowMag =
              st.sustainLowMag * (1 - sustainFollowAlpha) + phys.lowMag * sustainFollowAlpha;
          }
        }

        const w = st.histWriteIdx;
        st.energyHist[w] = curE;
        st.fundHist[w] = phys.lowMag;
        st.highHist[w] = phys.highMag;
        st.histWriteIdx = (w + 1) & (ENERGY_HIST_LEN - 1);
        if (st.histCount < ENERGY_HIST_LEN) st.histCount++;

        const noteAgeMs = timeMs - st.onsetTimeMs;
        // In polyphonic noisy-bar chords (2+ simultaneous honky-tonk voices), overlapping beating
        // partials across strings cause transient energy dips; defer release to the bridged floor path!
        const isNoisyBarChord = noisyBarFactor >= 0.35 && pickedCandidates.length >= 2;
        if (
          !isNoisyBarChord &&
          !st.inInitialAttack &&
          noteAgeMs >= 75 &&
          st.histCount > damperLookbackHops
        ) {
          const nw = st.histWriteIdx;
          const lowPrev1 = st.fundHist[(nw - 2) & (ENERGY_HIST_LEN - 1)];
          const lowPrev2 = st.fundHist[(nw - 3) & (ENERGY_HIST_LEN - 1)];
          const lowPrevK = st.fundHist[(nw - 1 - damperLookbackHops) & (ENERGY_HIST_LEN - 1)];
          const highPrevK = st.highHist[(nw - 1 - damperLookbackHops) & (ENERGY_HIST_LEN - 1)];
          const ePrev1 = st.energyHist[(nw - 2) & (ENERGY_HIST_LEN - 1)];
          const ePrevK = st.energyHist[(nw - 1 - damperLookbackHops) & (ENERGY_HIST_LEN - 1)];

          const lowDecayDbPerSec =
            lowPrevK > 1e-5 && phys.lowMag > 1e-6
              ? (20 * Math.log10(lowPrevK / phys.lowMag)) / damperDtSec
              : phys.lowMag <= 1e-6 && lowPrevK > 1e-4
                ? 200
                : 0;
          st.lastLowDecayDb = lowDecayDbPerSec;
          const salDecayDbPerSec =
            ePrevK > 1e-5 && curE > 1e-6
              ? (20 * Math.log10(ePrevK / curE)) / damperDtSec
              : curE <= 1e-6 && ePrevK > 1e-4
                ? 200
                : 0;
          const highDecayDbPerSec =
            highPrevK > 1e-5 && phys.highMag > 1e-6
              ? (20 * Math.log10(highPrevK / phys.highMag)) / damperDtSec
              : 0;

          // Pitch-dependent natural un-damped decay rate of high partials (k=4..6):
          // Bass (~14 dB/s), Mid (~24 dB/s), Treble (~42 dB/s). A real felt damper adds +55..105 dB/s
          // on top of natural decay, whereas honky-tonk unison beating leaves k=4..6 at natural decay!
          const naturalHighDb = midi < 52 ? 16 : midi < 72 ? 26 : 44;
          const highSnrNow = phys.highMag / Math.max(1e-5, phys.highFloor);
          const highSnrPrev = highPrevK / Math.max(1e-5, phys.highFloor);
          const highStillRingingSteady =
            phys.highCount > 0 && highSnrNow >= 1.50 && highDecayDbPerSec < naturalHighDb + 18;
          const highPartialsConfirmedDamp =
            phys.highCount > 0 &&
            highSnrPrev >= (noisyBarFactor >= 0.30 ? 1.32 : 1.40) &&
            highDecayDbPerSec >= naturalHighDb + 20;

          const isMonotonicLow = phys.lowMag < lowPrev1 * 0.985 && phys.lowMag < lowPrev2 * 0.935;
          const isNotReboundingSal = curE <= ePrev1 * 1.01 || curE < this.minSalience;
          const droppedEnough =
            phys.lowMag < st.peakLowMag * 0.68 && phys.lowMag < st.sustainLowMag * 0.74;

          // Physical upper bound on honky-tonk unison-beating downward slope (~0.145 * f0 dB/s for ~7-8¢ detune):
          // On C3 (131 Hz) beating <= 19 dB/s and on C4 (262 Hz) beating <= 38 dB/s, so a monotonic plunge
          // exceeding max(52, f0 * 0.145 + 18) dB/s cannot be unison beating — it is a genuine damper drop!
          const noteF0Hz = this.partialFreq440[(midi - this.minMidi) * MAX_PRECOMP_HARMONICS];
          const beyondPhysicalBeatSlope =
            lowDecayDbPerSec >= Math.max(52, noteF0Hz * 0.145 + 18) &&
            salDecayDbPerSec >= Math.max(48, noteF0Hz * 0.145 + 14) &&
            phys.lowMag < st.sustainLowMag * 0.66;

          let isDamperFrame = false;
          if (!highStillRingingSteady && isNotReboundingSal && droppedEnough) {
            if (noisyBarFactor < 0.30) {
              // Clean / living room: crisp monotonic plunge across partials (zero premature chord releases!)
              if (highPartialsConfirmedDamp) {
                isDamperFrame = isMonotonicLow && lowDecayDbPerSec >= 42 && salDecayDbPerSec >= 38;
              } else {
                isDamperFrame = isMonotonicLow && lowDecayDbPerSec >= 48 && salDecayDbPerSec >= 45;
              }
            } else if (highPartialsConfirmedDamp) {
              // Noisy honky-tonk bar: k=4..6 plunging far faster than natural decay confirms felt damper
              // even if unison beating on k=1..3 is mid-upswing and partially offsets k=1..3 slope!
              isDamperFrame =
                (isMonotonicLow && lowDecayDbPerSec >= 26 && salDecayDbPerSec >= 24) ||
                (lowDecayDbPerSec >= 36 && salDecayDbPerSec >= 32);
            } else if (isMonotonicLow && beyondPhysicalBeatSlope) {
              isDamperFrame = true;
            }
          }

          if (isDamperFrame) {
            st.damperDropFrames++;
          } else if (
            noisyBarFactor >= 0.30
              ? phys.lowMag > lowPrev1 * 1.05 && lowDecayDbPerSec < 12
              : phys.lowMag > lowPrev1 * 1.015
          ) {
            st.damperDropFrames = 0;
          } else {
            st.damperDropFrames = Math.max(0, st.damperDropFrames - 1);
          }

          const requiredDamperFrames = noisyBarFactor >= 0.30 ? 4 : 3;
          if (st.damperDropFrames >= requiredDamperFrames) {
            emitNoteOff(st, midi, curE);
          }
        }
      }

      st.prev2Energy = st.prevEnergy;
      st.prevEnergy = curE;
      st.prev2Fund = st.prevFund;
      st.prevFund = curFund;
      st.rawFundPrev2 = st.rawFundPrev1;
      st.rawFundPrev1 = rawNoteFund[idx];
      st.rawSalPrev2 = st.rawSalPrev1;
      st.rawSalPrev1 = rawEnergy;
      st.prevUpperHarm = curUpper;
      const smAlpha = detected ? activeSmoothAlpha : absentSmoothAlpha;
      st.smoothedEnergy = st.smoothedEnergy * (1 - smAlpha) + curE * smAlpha;

      if (st.active) {
        activeNotes.push({
          midi,
          name: midiToName(midi),
          confidence: st.lastConfidence,
          energy: st.smoothedEnergy,
          centsOffset: st.lastCentsOffset,
          onsetTimeMs: st.onsetTimeMs,
        });
      }
    } else {
      for (let idx = 0; idx < this.numNotes; idx++) {
        const st = this.noteStates[idx];
        st.rawFundPrev2 = st.rawFundPrev1;
        st.rawFundPrev1 = 0;
        st.rawSalPrev2 = st.rawSalPrev1;
        st.rawSalPrev1 = 0;
      }
    }

    this.prevFrameRms = rms;

    const chord = identifyChord(activeNotes.map((n) => n.midi));

    return {
      timeMs,
      rms,
      rmsDb,
      noiseFloorDb,
      activeNotes,
      chord,
      events,
      noteEnergies: new Float32Array(this.noteEnergies),
      minMidi: this.minMidi,
      maxMidi: this.maxMidi,
      estimatedA4Hz: this.estimatedA4Hz,
      tonalityScore,
    };
  }

  /**
   * Measures un-shelved raw FFT partial magnitudes for a currently active note at its locked
   * pitch. Separating low partials (k=1..3) from high partials (k=4..6) lets damper-drop
   * detection reject both bar speech localShelf spikes and honky-tonk unison string beating.
   */
  private measureActivePartials(
    midi: number,
    lastCentsOffset: number,
    binHz: number,
  ): { lowMag: number; lowFloor: number; highMag: number; highFloor: number; highCount: number } {
    const nyquistLimit = Math.min(this.sampleRate * 0.45, 6800);
    const clampedCents = Math.max(-46, Math.min(46, lastCentsOffset));
    const pitchScale = (this.estimatedA4Hz / 440) * Math.pow(2, clampedCents / 1200);
    const tableBase = (midi - this.minMidi) * MAX_PRECOMP_HARMONICS;
    const invBinHz = 1 / binHz;
    const mag = this.magSpectrum;
    const locFloor = this.localFloor;
    const maxBin = mag.length - 2;

    let lowMag = 0;
    let lowFloor = 0;
    let highMag = 0;
    let highFloor = 0;
    let highCount = 0;

    for (let k = 1; k <= 6; k++) {
      const expectedHz = this.partialFreq440[tableBase + k - 1] * pitchScale;
      if (expectedHz >= nyquistLimit) break;

      const centerBin = expectedHz * invBinHz;
      // Track stretched bar-upright stiffness without grabbing adjacent chord partials
      const span =
        k <= 2
          ? 2
          : Math.max(3, Math.min(5, Math.ceil((expectedHz * 0.012) * invBinHz)));
      const lo = Math.max(1, Math.floor(centerBin - span));
      const hi = Math.min(maxBin, Math.ceil(centerBin + span));

      let bestBin = lo;
      let bestVal = 0;
      for (let b = lo; b <= hi; b++) {
        if (mag[b] > bestVal) {
          bestVal = mag[b];
          bestBin = b;
        }
      }

      if (k <= 3) {
        const w = this.partialWeight[tableBase + k - 1];
        lowMag += bestVal * w;
        lowFloor += locFloor[bestBin] * w;
      } else {
        highMag += bestVal;
        highFloor += locFloor[bestBin];
        highCount++;
      }
    }

    return { lowMag, lowFloor, highMag, highFloor, highCount };
  }

  private updateNoiseFloor(rms: number): void {
    const mag = this.magSpectrum;
    const floor = this.noiseFloor;
    const limit = this.spectrumLimit;

    if (!this.noiseInitialized) {
      const cap = 0.012;
      const initFrames = Math.max(4, Math.round(0.085 / this.hopSec));
      const initAlpha = 1 - Math.pow(1 - 0.2, this.hopScale);
      const keep = 1 - initAlpha;
      const isFirst = this.noiseFrameCount === 0;
      for (let b = 0; b < limit; b++) {
        const m = mag[b];
        const sample = m < cap ? m : cap;
        floor[b] = isFirst ? sample : floor[b] * keep + sample * initAlpha;
      }
      this.noiseFrameCount++;
      if (this.noiseFrameCount >= initFrames) {
        this.noiseInitialized = true;
      }
      return;
    }

    const fastDrop = 1 - Math.pow(1 - 0.12, this.hopScale);
    const keepDrop = 1 - fastDrop;
    const slowRise = (rms < 0.03 ? 0.010 : 0.002) * this.hopScale;
    const keepRise = 1 - slowRise;
    for (let b = 0; b < limit; b++) {
      const m = mag[b];
      const f = floor[b];
      if (m < f) {
        floor[b] = f * keepDrop + m * fastDrop;
      } else {
        const capM = f * 2.5 + 0.002;
        floor[b] = f * keepRise + (m < capM ? m : capM) * slowRise;
      }
    }
  }

  private expectedPartialGain(midi: number, k: number): number {
    let g = 1 / Math.pow(k, 1.05);
    if (midi < 48 && k === 1) g *= 0.72;
    if (midi < 48 && k === 2) g *= 1.15;
    return g;
  }

  private scoreCandidateInto(
    midi: number,
    noteIdx: number,
    spectrum: Float32Array,
    binHz: number,
    invBinHz: number,
    a4Scale: number,
    activeDetuneCents: number,
    centFactor: number,
    out: CandidateScore,
  ): void {
    const isQuietRoom = this.currentNoiseFloorDb < -68;
    const maxHarmonics = midi < 48 ? 7 : midi < 72 ? 6 : isQuietRoom ? 3 : 5;
    const nyquistLimit = Math.min(this.sampleRate * 0.45, 7500);
    const tableBase = noteIdx * MAX_PRECOMP_HARMONICS;
    const maxSpecBin = this.spectrumLimit - 2;
    const pFreq440 = this.partialFreq440;
    const pWeight = this.partialWeight;
    const pExpGain = this.partialExpectedGain;
    const locFloor = this.localFloor;
    const magSpec = this.magSpectrum;

    let weightedSum = 0;
    let weightTotal = 0;
    let oddEnergy = 0;
    let evenEnergy = 0;
    let matchedHarmonics = 0;
    let fundamentalEnergy = 0;
    let secondHarmonicEnergy = 0;
    let f0Prominence = 0;
    let f0LocalFloor = 0;
    let upperHarmonicEnergy = 0;
    let highHarmonicEnergy = 0;
    let centsOffset = 0;
    let prominenceSum = 0;
    let prominenceCount = 0;
    let baseAmpCount = 0;
    const baseAmpScratch = this.baseAmpScratch;

    for (let k = 1; k <= maxHarmonics; k++) {
      const tIdx = tableBase + k - 1;
      const expectedHz = pFreq440[tIdx] * a4Scale;
      if (expectedHz >= nyquistLimit) break;

      const centerBin = expectedHz * invBinHz;
      let halfSpanBins = Math.ceil(expectedHz * centFactor * invBinHz);
      if (halfSpanBins < 1) halfSpanBins = 1;
      else if (halfSpanBins > 5) halfSpanBins = 5;
      let lo = Math.floor(centerBin - halfSpanBins);
      if (lo < 1) lo = 1;
      let hi = Math.ceil(centerBin + halfSpanBins);
      if (hi > maxSpecBin) hi = maxSpecBin;

      // Strict local-maximum peak picking on f0 (k === 1): NEVER maps broad Hann lobe shoulders
      // to adjacent semitones (eliminates F#2/G#2 & A#4 splatter!). For upper harmonics (k >= 2)
      // of an already peak-verified fundamental, allow 0.45x credit on rising/beating shoulders so
      // transient onset latency stays <= 50ms and -32c honky-tonk chords track cleanly.
      let bestBin = -1;
      let bestVal = 0;
      let bestIsPeak = false;
      for (let b = lo; b <= hi; b++) {
        const v = spectrum[b];
        if (v <= 0) continue;
        const left = spectrum[b - 1];
        const right = spectrum[b + 1];
        const isStrictLocalMax = (v > left && v >= right) || (v >= left && v > right);
        if (k === 1) {
          if (!isStrictLocalMax || v <= bestVal) continue;
          if (magSpec[b] < magSpec[b - 1] * 0.94 && magSpec[b] < magSpec[b + 1] * 0.94) {
            continue;
          }
          bestVal = v;
          bestBin = b;
          bestIsPeak = true;
        } else {
          if (isStrictLocalMax) {
            if (!bestIsPeak || v > bestVal) {
              bestVal = v;
              bestBin = b;
              bestIsPeak = true;
            }
          } else if (!bestIsPeak && v > bestVal) {
            bestVal = v;
            bestBin = b;
          }
        }
      }

      let partialMag = 0;
      let measuredCents = 0;

      if (bestBin >= 1 && bestVal > 0) {
        // Log-magnitude parabolic (quadratic) frequency interpolation on RAW un-clipped magSpec
        const m0 = magSpec[bestBin - 1];
        const m1 = magSpec[bestBin];
        const m2 = magSpec[bestBin + 1];
        let refinedBin = bestBin;
        if (m1 > 1e-7 && m0 > 1e-7 && m2 > 1e-7 && m1 >= m0 && m1 >= m2) {
          const lm0 = Math.log(m0);
          const lm1 = Math.log(m1);
          const lm2 = Math.log(m2);
          const lDenom = lm0 - 2 * lm1 + lm2;
          if (lDenom < -1e-12) {
            let delta = (0.5 * (lm0 - lm2)) / lDenom;
            if (delta > 0.5) delta = 0.5;
            else if (delta < -0.5) delta = -0.5;
            refinedBin = bestBin + delta;
          }
        }
        const y0 = spectrum[bestBin - 1];
        const y2 = spectrum[bestBin + 1];
        const denom = y0 - 2 * bestVal + y2;
        let peakMag = bestVal;
        if (denom < -1e-12) {
          let rDelta = (0.5 * (y0 - y2)) / denom;
          if (rDelta > 0.5) rDelta = 0.5;
          else if (rDelta < -0.5) rDelta = -0.5;
          const pm = bestVal - 0.25 * (y0 - y2) * rDelta;
          if (pm > peakMag) peakMag = pm;
          if (refinedBin === bestBin) refinedBin = bestBin + rDelta;
        }

        const measuredHz = refinedBin * binHz;
        const u = (measuredHz - expectedHz) / expectedHz;
        measuredCents =
          u > -0.035 && u < 0.035
            ? 1731.2340490667562 * u * (1 - u * (0.5 - u * 0.3333333333333333))
            : 1200 * Math.log2(measuredHz / expectedHz);
        const absCents = measuredCents < 0 ? -measuredCents : measuredCents;
        // Strict ±35¢ gate on f0 in quiet/normal rooms after A4 warmup; preserve 46¢ in detuned noisy bars
        const allowedCents =
          !isQuietRoom || activeDetuneCents > 46
            ? Math.min(48, activeDetuneCents + (k >= 3 ? 6 : 2))
            : k === 1
              ? 35
              : k === 2
                ? 38
                : 46;
        if (absCents <= allowedCents) {
          partialMag = bestIsPeak ? peakMag : bestVal * 0.45;
        }
      }

      const weight = pWeight[tIdx];

      weightedSum += partialMag * weight;
      // In quiet/digital-piano rooms, speakers roll off k >= 3 on upper keys (>= C5):
      // never dilute salience by adding missing rolled-off upper harmonics to weightTotal!
      if (!isQuietRoom || midi < 72 || k <= 2 || partialMag > 0) {
        weightTotal += weight;
      }

      if (k === 1) {
        fundamentalEnergy = partialMag;
        if (bestBin >= 1) {
          const lf = locFloor[bestBin];
          f0LocalFloor = lf;
          const shelf = lf > 1e-4 ? lf : 1e-4;
          f0Prominence = partialMag > 0 ? magSpec[bestBin] / shelf : 0;
        }
        if (partialMag > 0.0012) {
          centsOffset = measuredCents;
        }
      } else {
        if (k === 2) secondHarmonicEnergy = partialMag;
        if (k >= 2 && k <= 4) {
          upperHarmonicEnergy += partialMag * (k === 2 ? 0.55 : 0.85);
        }
      }
      if (k >= 4) {
        highHarmonicEnergy += partialMag;
      }

      if (partialMag > (midi >= 72 ? 0.0012 : 0.0022) && bestBin >= 1) {
        matchedHarmonics++;
        const lf = locFloor[bestBin];
        const shelf = lf > 1e-4 ? lf : 1e-4;
        prominenceSum += magSpec[bestBin] / shelf;
        prominenceCount++;
      }

      if (k <= 5 && partialMag > 0) {
        baseAmpScratch[baseAmpCount++] = partialMag / pExpGain[tIdx];
      }

      if ((k & 1) === 1) {
        oddEnergy += partialMag * weight;
      } else {
        evenEnergy += partialMag * weight;
      }
    }

    out.midi = midi;
    if (weightTotal <= 0) {
      out.salience = 0;
      out.fundamentalEnergy = 0;
      out.secondHarmonicEnergy = 0;
      out.f0Prominence = 0;
      out.upperHarmonicEnergy = 0;
      out.highHarmonicEnergy = 0;
      out.oddHarmonicRatio = 0;
      out.matchedHarmonics = 0;
      out.centsOffset = 0;
      out.estimatedBaseAmp = 0;
      out.meanProminence = 0;
      return;
    }

    let salience = weightedSum / weightTotal;
    const totalOE = oddEnergy + evenEnergy;
    const oddHarmonicRatio = oddEnergy / (totalOE > 1e-9 ? totalOE : 1e-9);
    const meanProminence = prominenceCount > 0 ? prominenceSum / prominenceCount : 0;

    if (midi >= 48) {
      if (fundamentalEnergy < salience * 0.22) {
        salience *= 0.25;
      }
    } else {
      // Strict direct-f0 bass guard: never fabricate a C2–B2 subharmonic purely from upper
      // chord harmonic spacing (e.g. G3 - C3 = 65.2 Hz) without a real spectral peak at f0!
      const minDirectF0 = Math.max(this.minSalience * 0.35, f0LocalFloor * 1.8);
      if (fundamentalEnergy < minDirectF0 || f0Prominence < 1.85) {
        salience = 0;
      } else {
        if (fundamentalEnergy < salience * 0.12) {
          salience *= 0.18;
        }
        if (secondHarmonicEnergy > 0 && fundamentalEnergy < secondHarmonicEnergy * 0.16) {
          salience *= 0.22;
        }
        if (oddHarmonicRatio < 0.34) {
          salience *= 0.35;
        }
      }
    }

    // High-resolution 8192-sample Hann bass fundamental resolver (C2–D3 rescue <=50; C2–G3 skirt check <=55):
    // A 3072-sample Hann main lobe (±5.3 bins) merges tight bass triads like G2-B2-D3 (only 4.4 bins apart!),
    // pulling G2's peak into G#2 and B2's peak into C3. The 8192-sample Hann spectrum resolves G2, B2, and D3
    // to ±0.5¢ while rejecting adjacent-semitone skirts (F#2, G#2, C3, F#3) cleanly!
    if (midi <= 55) {
      const f0HzBass = pFreq440[tableBase] * a4Scale;
      const bCenter = f0HzBass * invBinHz;
      const lowMag = this.lowMagSpectrum;
      const bandLo = Math.max(2, Math.floor(bCenter - 3));
      const bandHi = Math.min(this.lowCrossoverBin + 3, Math.ceil(bCenter + 3));
      let maxBand = 0;
      for (let b = bandLo; b <= bandHi; b++) {
        if (lowMag[b] > maxBand) maxBand = lowMag[b];
      }
      if (maxBand > 0.020) {
        const bLo = Math.max(2, Math.floor(bCenter - 1));
        const bHi = Math.min(this.lowCrossoverBin + 2, Math.ceil(bCenter + 1));
        let bestLowBin = -1;
        let bestLowVal = 0;
        for (let b = bLo; b <= bHi; b++) {
          const v = lowMag[b];
          const isLowMax =
            (v > lowMag[b - 1] && v >= lowMag[b + 1]) ||
            (v >= lowMag[b - 1] && v > lowMag[b + 1]);
          if (isLowMax && v >= maxBand * 0.14 && v > bestLowVal) {
            bestLowVal = v;
            bestLowBin = b;
          }
        }
        let verifiedLowF0 = 0;
        let verifiedCents = 0;
        if (bestLowBin >= 2 && bestLowVal > 0) {
          const lm0 = lowMag[bestLowBin - 1];
          const lm1 = lowMag[bestLowBin];
          const lm2 = lowMag[bestLowBin + 1];
          let refinedLowBin = bestLowBin;
          if (lm1 > 1e-7 && lm0 > 1e-7 && lm2 > 1e-7 && lm1 >= lm0 && lm1 >= lm2) {
            const l0 = Math.log(lm0);
            const l1 = Math.log(lm1);
            const l2 = Math.log(lm2);
            const lDenom = l0 - 2 * l1 + l2;
            if (lDenom < -1e-12) {
              let delta = (0.5 * (l0 - l2)) / lDenom;
              if (delta > 0.5) delta = 0.5;
              else if (delta < -0.5) delta = -0.5;
              refinedLowBin = bestLowBin + delta;
            }
          }
          const measHz = refinedLowBin * binHz;
          const u = (measHz - f0HzBass) / f0HzBass;
          verifiedCents =
            u > -0.035 && u < 0.035
              ? 1731.2340490667562 * u * (1 - u * (0.5 - u * 0.3333333333333333))
              : 1200 * Math.log2(measHz / f0HzBass);
          const bassAllowedCents = !isQuietRoom || activeDetuneCents > 46 ? 46 : 35;
          if (Math.abs(verifiedCents) <= bassAllowedCents) {
            const resNear = Math.max(
              spectrum[bestLowBin - 1],
              spectrum[bestLowBin],
              spectrum[bestLowBin + 1],
            );
            const lowerOctPicked = noteIdx >= 12 && this.pickedMask[noteIdx - 12] === 1;
            const cleanedLow = Math.max(0, bestLowVal - this.noiseFloor[bestLowBin] * 1.45);
            verifiedLowF0 = lowerOctPicked ? Math.min(cleanedLow, resNear) : cleanedLow;
          }
        }
        if (verifiedLowF0 <= 0) {
          const cBin = Math.max(2, Math.min(this.lowCrossoverBin + 2, Math.round(bCenter)));
          const leftSt = noteIdx > 0 ? this.noteStates[noteIdx - 1] : null;
          const rightSt = noteIdx + 1 < this.numNotes ? this.noteStates[noteIdx + 1] : null;
          const adjDecaying =
            (leftSt !== null &&
              leftSt.active &&
              this.currentTimeMs - leftSt.onsetTimeMs > 80 &&
              this.rawNoteFund[noteIdx - 1] <= leftSt.rawFundPrev1 * 1.05) ||
            (rightSt !== null &&
              rightSt.active &&
              this.currentTimeMs - rightSt.onsetTimeMs > 80 &&
              this.rawNoteFund[noteIdx + 1] <= rightSt.rawFundPrev1 * 1.05);
          const nearLowPeak = Math.max(
            lowMag[Math.max(1, cBin - 2)],
            lowMag[cBin - 1],
            lowMag[cBin + 1],
            lowMag[Math.min(this.lowCrossoverBin + 4, cBin + 2)],
          );
          const isLowMagSlopeSkirt =
            bestLowBin === -1 && !adjDecaying && nearLowPeak > lowMag[cBin] * 1.12;
          const isFreshRising3072 =
            fundamentalEnergy > 0 &&
            midi >= 48 &&
            !isLowMagSlopeSkirt &&
            magSpec[cBin] > this.prevMagSpectrum[cBin] * 1.04 &&
            magSpec[cBin] > 0.015;
          if ((isQuietRoom || midi < 48) && !isFreshRising3072) {
            fundamentalEnergy = 0;
            salience = 0;
          }
        } else if (midi <= 55 && fundamentalEnergy <= 0) {
          // Rescue tight bass triad fundamentals (G2, B2, D3) whose 3072-sample lobe was pulled by an adjacent voice!
          const f0Weight = pWeight[tableBase];
          fundamentalEnergy = verifiedLowF0;
          centsOffset = verifiedCents;
          const lowShelf = Math.max(
            1e-4,
            Math.min(lowMag[Math.max(1, bestLowBin - 3)], lowMag[Math.min(this.lowCrossoverBin + 4, bestLowBin + 3)]),
          );
          f0Prominence = bestLowVal / lowShelf;
          weightedSum += verifiedLowF0 * f0Weight;
          oddEnergy += verifiedLowF0 * f0Weight;
          salience = weightTotal > 0 ? weightedSum / weightTotal : 0;
          if (verifiedLowF0 > 0.0022) {
            matchedHarmonics++;
            prominenceSum += f0Prominence;
            prominenceCount++;
          }
          if (baseAmpCount < 5) {
            baseAmpScratch[baseAmpCount++] = verifiedLowF0 / pExpGain[tableBase];
          }
        }
      }
    }

    const finalParity = oddEnergy + evenEnergy;
    const finalOddHarmonicRatio = finalParity > 1e-6 ? oddEnergy / finalParity : 0;
    const finalMeanProminence = prominenceCount > 0 ? prominenceSum / prominenceCount : 0;

    if (matchedHarmonics >= 3) {
      salience *= 1.14;
    } else if (matchedHarmonics === 1 && midi < 72) {
      salience *= 0.42;
    } else if (matchedHarmonics === 1 && midi < 84 && finalMeanProminence < 3.5) {
      salience *= 0.65;
    }

    // +6 dB/octave digital-piano speaker roll-off compensation above 500 Hz (C5–C6, midi 72..84):
    // Keeps E5/G5/C6 strong both solo and in high triads (C5-E5-G5), while refusing to amplify
    // noisy-bar clinks/babble or overtones of lower chord fundamentals (including 7f0/8f0)!
    const f0Hz = pFreq440[tableBase] * a4Scale;
    if (
      midi >= 72 &&
      midi <= 84 &&
      f0Hz > 500 &&
      salience > 0 &&
      isQuietRoom &&
      f0Prominence >= 4.0 &&
      fundamentalEnergy > 0.0012 &&
      (secondHarmonicEnergy > 0.0010 || f0Prominence >= 5.5)
    ) {
      const selfSt = this.noteStates[noteIdx];
      const selfPrevMin = Math.min(selfSt.rawFundPrev1, selfSt.rawFundPrev2);
      const selfFreshAttack =
        fundamentalEnergy > Math.max(selfPrevMin, this.minSalience * 0.35) * 1.5 &&
        fundamentalEnergy - selfPrevMin > this.minSalience * 0.55;
      let hasNonDecayingLowerParent = false;
      for (const hDelta of [12, 19, 24, 28, 31, 34, 36]) {
        const pIdx = noteIdx - hDelta;
        if (pIdx < 0) continue;
        const pSt = this.noteStates[pIdx];
        const pDecaying =
          pSt.active &&
          this.currentTimeMs - pSt.onsetTimeMs > 80 &&
          this.rawNoteFund[pIdx] <= pSt.rawFundPrev1 * 1.05 &&
          this.rawNoteSalience[pIdx] <= pSt.rawSalPrev1 * 1.08;
        if (selfFreshAttack && pDecaying) continue;
        if (
          this.pickedMask[pIdx] === 1 ||
          pSt.active ||
          this.rawNoteSalience[pIdx] >= this.minSalience * 0.45 ||
          this.rawNoteFund[pIdx] >= this.minSalience * 0.16
        ) {
          hasNonDecayingLowerParent = true;
          break;
        }
      }
      if (!hasNonDecayingLowerParent) {
        const hfComp = Math.min(2.0, f0Hz / 500);
        salience *= hfComp;
      }
    }

    let estimatedBaseAmp = fundamentalEnergy;
    if (baseAmpCount >= 2) {
      for (let i = 1; i < baseAmpCount; i++) {
        const v = baseAmpScratch[i];
        let j = i - 1;
        while (j >= 0 && baseAmpScratch[j] > v) {
          baseAmpScratch[j + 1] = baseAmpScratch[j];
          j--;
        }
        baseAmpScratch[j + 1] = v;
      }
      const idx = Math.floor((baseAmpCount - 1) * 0.30);
      estimatedBaseAmp = baseAmpScratch[idx];
    }

    out.salience = salience;
    out.fundamentalEnergy = fundamentalEnergy;
    out.secondHarmonicEnergy = secondHarmonicEnergy;
    out.f0Prominence = f0Prominence;
    out.upperHarmonicEnergy = upperHarmonicEnergy;
    out.highHarmonicEnergy = highHarmonicEnergy;
    out.oddHarmonicRatio = finalOddHarmonicRatio;
    out.matchedHarmonics = matchedHarmonics;
    out.centsOffset = centsOffset;
    out.estimatedBaseAmp = estimatedBaseAmp;
    out.meanProminence = finalMeanProminence;
  }

  private subtractHarmonicTemplate(
    cand: CandidateScore,
    residual: Float32Array,
    invBinHz: number,
    a4Scale: number,
    centFactor: number,
    strength: number,
    timeMs = 0,
  ): void {
    const midi = cand.midi;
    const candIdx = midi - this.minMidi;
    const maxHarmonics = midi < 48 ? 10 : 8;
    const nyquistLimit = Math.min(this.sampleRate * 0.45, 7500);
    const tableBase = candIdx * MAX_PRECOMP_HARMONICS;
    const maxSpecBin = this.spectrumLimit - 2;

    // Check if this lower candidate is currently in DECAY (>80ms old, flat/falling) so we never
    // subtract away a freshly-struck upper note's attack energy on k=2..6 (e.g. G4 over decaying C3/G3)!
    const candSt = candIdx >= 0 && candIdx < this.numNotes ? this.noteStates[candIdx] : null;
    const candIsDecaying =
      candSt !== null &&
      candSt.active &&
      timeMs - candSt.onsetTimeMs > 80 &&
      this.rawNoteFund[candIdx] <= candSt.rawFundPrev1 * 1.05 &&
      this.rawNoteSalience[candIdx] <= candSt.rawSalPrev1 * 1.08;
    const harmonicSemitones = [0, 0, 12, 19, 24, 28, 31];

    for (let k = 1; k <= maxHarmonics; k++) {
      const tIdx = tableBase + k - 1;
      const expectedHz = this.partialFreq440[tIdx] * a4Scale;
      if (expectedHz >= nyquistLimit) break;

      const centerBin = expectedHz * invBinHz;
      // Widen search slightly on k>=3 so stretched bar-upright overtones (1.6x stiffness) are cleanly subtracted
      const kSpanMul = k >= 3 ? 1.45 : 1.0;
      const halfSpanBins = Math.max(1, Math.min(6, Math.ceil(expectedHz * centFactor * kSpanMul * invBinHz)));
      const lo = Math.max(1, Math.floor(centerBin - halfSpanBins));
      const hi = Math.min(maxSpecBin, Math.ceil(centerBin + halfSpanBins));

      let peakBin = lo;
      let peakVal = 0;
      for (let b = lo; b <= hi; b++) {
        if (residual[b] > peakVal) {
          peakVal = residual[b];
          peakBin = b;
        }
      }
      if (peakVal <= 0) continue;

      let subtractMag = peakVal * strength;
      if (k >= 2 && cand.estimatedBaseAmp > 0) {
        const capMul = midi >= 60 ? 1.55 : 1.05;
        const expectedPartialCap =
          cand.estimatedBaseAmp * this.partialExpectedGain[tIdx] * capMul;
        subtractMag = Math.min(subtractMag, expectedPartialCap);
      }

      // Decay-aware protection: if cand is DECAYING and a freshly-struck note H sits on k*f0,
      // subtract at most H's pre-attack floor so H's fresh attack peak stays completely intact!
      if (candIsDecaying && k >= 2 && k <= 6) {
        const hIdx = candIdx + harmonicSemitones[k];
        if (hIdx >= 0 && hIdx < this.numNotes) {
          const hSt = this.noteStates[hIdx];
          const hPrevMin = Math.min(hSt.rawFundPrev1, hSt.rawFundPrev2);
          if (this.rawNoteFund[hIdx] > hPrevMin * 1.5 && this.rawNoteFund[hIdx] > this.minSalience * 0.40) {
            subtractMag = Math.min(subtractMag, hPrevMin);
          }
        }
      }

      const lobeWeights = this.highLobeWeights;
      const halfLobe = (lobeWeights.length - 1) >> 1;
      for (let offset = -halfLobe; offset <= halfLobe; offset++) {
        const b = peakBin + offset;
        if (b >= 0 && b < residual.length) {
          residual[b] = Math.max(0, residual[b] - subtractMag * lobeWeights[offset + halfLobe]);
        }
      }
    }
  }
}
