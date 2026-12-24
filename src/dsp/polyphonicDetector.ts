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
 * Engineered to find crisp piano notes even when a phone/iPad is tossed onto a dirty,
 * out-of-tune honky-tonk piano in a noisy bar with people talking right over it:
 * 1. Explicit hardware sample rate (44.1 / 48 / 96 kHz — never hardcoded).
 * 2. 3072-sample Hann window zero-padded to 8192-pt FFT with 512-sample hop (~10.7ms @ 48kHz,
 *    32ms window center, 5.86 Hz/bin) for crisp low-latency toggle & bass clarity.
 * 3. Local Spectral Prominence filter (tonal-vs-noise separation): suppresses broad vowel
 *    formants, crowd roar, and bar babble while preserving razor-sharp steel string partials.
 * 4. Envelope-bounded iterative harmonic subtraction calibrated to piano stiffness B(m).
 * 5. Polyphonic median Auto-A4 tuning lock (420–462 Hz): rapidly snaps onto -32¢ flat or
 *    +24¢ sharp dive-bar pianos even when playing 4-note chords.
 * 6. Hammer-brightness + spectral-flux gated re-attack detection: cleanly catches repeated
 *    keys under sustain pedal while ignoring 1–5 Hz honky-tonk unison string beating!
 * 7. Physics-based Piano Damper-Drop Release Detection: tracks local log-energy decay rate
 *    across fundamental + high partials (k >= 4) to emit prompt `noteOff` (~55–85ms after
 *    damper contact) with measured `durationMs`, while resisting honky-tonk beating troughs.
 * 8. Frame-to-frame pitch stationarity gate: rejects gliding human speech syllables.
 */
export class PolyphonicPianoDetector {
  public readonly sampleRate: number;
  public readonly windowSize: number;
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

  private readonly fft: RealFFT;
  private readonly ringBuffer: Float32Array;
  private readonly frameBuffer: Float32Array;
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
  private readonly lobeWeights: number[];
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

  constructor(config: PolyphonicDetectorConfig) {
    if (!config.sampleRate || config.sampleRate < 8000) {
      throw new Error(`Invalid sampleRate: ${config.sampleRate}`);
    }
    this.sampleRate = config.sampleRate;
    this.windowSize = config.fftSize ?? 3072;
    this.fftSize = Math.max(8192, this.windowSize);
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
    this.minReattackMs = config.minReattackMs ?? 190;
    this.reattackEnergyRatio = config.reattackEnergyRatio ?? 1.55;
    this.detuneToleranceCents = config.detuneToleranceCents ?? 46;
    this.estimatedA4Hz = config.a4Hz ?? 440;

    this.fft = new RealFFT(this.fftSize, this.windowSize);
    const binHzInit = this.sampleRate / this.fftSize;
    // Extend cleanly to 7600 Hz so C6 (1046.5 Hz) retains 4-6 visible harmonics at 44.1/48 kHz
    this.spectrumLimit = Math.min(this.fft.halfSize, Math.ceil(7600 / binHzInit) + 18);
    this.ringBuffer = new Float32Array(this.windowSize);
    this.frameBuffer = new Float32Array(this.windowSize);
    this.magSpectrum = new Float32Array(this.fft.halfSize);
    this.prefixMag = new Float32Array(this.spectrumLimit + 2);
    this.prevMagSpectrum = new Float32Array(this.fft.halfSize);
    this.tonalSpectrum = new Float32Array(this.fft.halfSize);
    this.localFloor = new Float32Array(this.fft.halfSize);
    this.residualSpectrum = new Float32Array(this.fft.halfSize);
    this.noiseFloor = new Float32Array(this.fft.halfSize);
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

    // Calibrate Hann main-lobe subtraction template to exact zero-padding ratio (fftSize / windowSize)
    const padRatio = this.fftSize / this.windowSize;
    if (padRatio >= 2.5) {
      this.lobeWeights = [0.16, 0.40, 0.68, 0.91, 1.0, 0.91, 0.68, 0.40, 0.16];
    } else if (padRatio >= 2.15) {
      this.lobeWeights = [0.25, 0.58, 0.88, 1.0, 0.88, 0.58, 0.25];
    } else if (padRatio > 1.2) {
      this.lobeWeights = [0.18, 0.50, 0.85, 1.0, 0.85, 0.50, 0.18];
    } else {
      this.lobeWeights = [0.22, 0.65, 1.0, 0.65, 0.22];
    }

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

    // DC offset removal
    let mean = 0;
    for (let i = 0; i < W; i++) mean += frame[i];
    mean /= W;
    for (let i = 0; i < W; i++) frame[i] -= mean;

    const rmsWindow = Math.min(W, Math.max(this.hopSize * 2, Math.round(this.sampleRate * 0.022)));
    const rmsStart = W - rmsWindow;
    let sumSq = 0;
    for (let i = rmsStart; i < W; i++) {
      sumSq += frame[i] * frame[i];
    }
    const rms = Math.sqrt(sumSq / rmsWindow);
    const rmsDb = 20 * Math.log10(Math.max(rms, 1e-6));

    const specLimit = this.spectrumLimit;
    this.fft.computeMagnitude(frame, this.magSpectrum, specLimit);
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

    // Compute local spectral baseline (flanking shelf median-approximation) across musical band.
    // Uses an O(N) prefix sum for ±6..±11 flanking shelves (~6x faster than nested loop, identical math).
    const floor = this.noiseFloor;
    let avgNoiseBin = 0;
    for (let b = minFreqBin; b <= maxFreqBin; b++) {
      avgNoiseBin += floor[b];
    }
    avgNoiseBin /= Math.max(1, maxFreqBin - minFreqBin + 1);
    const noiseFloorDb = 20 * Math.log10(Math.max(avgNoiseBin, 1e-6));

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

      // Left flank: bins [max(1, b - 11) .. b - 6]
      const lHi = b - 6;
      let leftAvg = 0;
      if (lHi >= 1) {
        const lLo = b - 11 > 1 ? b - 11 : 1;
        leftAvg = (prefix[lHi + 1] - prefix[lLo]) / (lHi - lLo + 1);
      }

      // Right flank: bins [b + 6 .. min(prefixEnd - 1, b + 11)]
      const rLo = b + 6;
      let rightAvg = 0;
      if (rLo < prefixEnd) {
        const rHi = b + 11 < prefixEnd - 1 ? b + 11 : prefixEnd - 1;
        rightAvg = (prefix[rHi + 1] - prefix[rLo]) / (rHi - rLo + 1);
      }

      // In low/mid close-voiced triads (e.g. C3-E3-G3 at 48 kHz where root & fifth sit ±5.5 bins
      // from the middle third), BOTH near flanks are inflated simultaneously (>2.8x outer flanks).
      // Only fall back to outer flanks ±12..±18 when genuinely sandwiched so un-sandwiched bass
      // notes (like C3 in C3+C4+E4+G4) never inflate and over-subtract their upper octave!
      let minFlank = leftAvg < rightAvg ? leftAvg : rightAvg;
      if (b <= lowChordGuardBin && avgNoiseBin < 0.004) {
        let farMin = minFlank;
        const flHi = b - 12;
        if (flHi >= 2) {
          const flLo = b - 18 > 1 ? b - 18 : 1;
          const farLeft = (prefix[flHi + 1] - prefix[flLo]) / (flHi - flLo + 1);
          if (farLeft < farMin) farMin = farLeft;
        }
        const frLo = b + 12;
        if (frLo < prefixEnd - 1) {
          const frHi = b + 18 < prefixEnd - 1 ? b + 18 : prefixEnd - 1;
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
          if (
            lower.salience >= requiredSalience &&
            lower.salience >= best.salience * 0.82 &&
            lower.fundamentalEnergy >= requiredSalience * 0.55 &&
            lower.f0Prominence >= (lowerMidi < 48 ? 2.8 : 2.3) &&
            lower.oddHarmonicRatio >= 0.36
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

        // Decaying-tail harmonic overtone guard (runs on ALL iterations including iter=0!):
        // Never allow a brand-new upper-register 2f0..6f0 overtone (e.g. G5 during G4's phone-AGC decay tail)
        // to spawn >250ms into an already-ringing lower parent when total frame energy is flat!
        if (
          best.midi >= 70 &&
          !this.noteStates[bestIdxCheck].active &&
          !isExpectedNote &&
          frameAttackBoost < 1.035 &&
          fluxRatio < 1.30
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
            }
          }
          if (maxParentAgeMs > 250 && activeParentPeak > 0 && best.salience < activeParentPeak * 2.2) {
            this.subtractHarmonicTemplate(best, res, invBinHz, a4Scale, centFactor, 0.85);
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
            isRichInnerChordNote || isExpectedNote
              ? Math.min(this.polyphonyRelativeFloor, 0.15)
              : this.polyphonyRelativeFloor;
          if (best.salience < strongestSalience * relFloor) {
            break;
          }
          const isAdjacentSkirt =
            (hasPickedMidi(best.midi - 1) || hasPickedMidi(best.midi + 1)) &&
            best.salience < strongestSalience * 0.52;
          if (isAdjacentSkirt) {
            this.subtractHarmonicTemplate(best, res, invBinHz, a4Scale, centFactor, 0.5);
            resModified = true;
            continue;
          }

          // Reject harmonic overtone ghosts coinciding with 2f0, 3f0, 4f0, 5f0, 6f0
          // (+12, +19, +24, +28, +31 semitones) of ANY picked or active lower note,
          // while preserving genuine octaves (C3+C4 with independent energy) and expected melody notes!
          let parentRefSalience = 0;
          let parentRefFund = 0;
          let combinedParentSalience = 0;
          let harmonicParentCount = 0;
          let parentAgeMs = 0;
          let matchedHigherHarmonic = false; // 4f0/5f0/6f0 (+24, +28, +31)
          for (const hDelta of [12, 19, 24, 28, 31]) {
            const pIdx = best.midi - hDelta - this.minMidi;
            if (pIdx < 0) continue;
            const pPicked = pickedByIdx[pIdx];
            const pState = this.noteStates[pIdx];
            const pRaw =
              (hDelta === 12 || hDelta === 19) &&
              rawNoteSalience[pIdx] >= requiredSalience * 1.5 &&
              pool[pIdx].f0Prominence >= 2.5
                ? rawNoteSalience[pIdx] * 0.75
                : 0;
            const pSal = Math.max(
              pPicked?.salience ?? 0,
              pState.active ? pState.peakEnergy : 0,
              pRaw,
            );
            if (pSal > 0) {
              // Only count 4f0..6f0 (+24/+28/+31) as a harmonic parent when best is >= A#4 (70) or
              // when picked on this same frame, so held deep bass whole notes (G2, A2) never block
              // legitimate Beat-3 mid-register RH chord notes (G4, A4)!
              if (hDelta >= 24 && best.midi < 70 && !pPicked) continue;
              harmonicParentCount++;
              combinedParentSalience += pSal;
              if (pSal > parentRefSalience) {
                parentRefSalience = pSal;
                parentRefFund = Math.max(pPicked?.fundamentalEnergy ?? 0, rawNoteFund[pIdx]);
              }
              if (hDelta >= 24 && best.midi >= 70) matchedHigherHarmonic = true;
            }
            if (pState.active) {
              const age = timeMs - pState.onsetTimeMs;
              if (age > parentAgeMs) parentAgeMs = age;
            }
          }

          if (parentRefSalience > 0) {
            const isAlreadyActive = this.noteStates[bestIdxCheck].active;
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
              !isAlreadyActive && fluxRatio >= 1.32 && frameAttackBoost >= 1.15;

            let ghostRatio: number;
            if (isExpectedNote) {
              // Practice Mode: lower harmonic-suppression floor for the specific expected RH note
              ghostRatio = matchedHigherHarmonic ? 0.22 : 0.14;
            } else if (matchedHigherHarmonic) {
              ghostRatio = harmonicParentCount >= 2 ? 0.82 : 0.68;
            } else if (best.midi >= 72) {
              ghostRatio = harmonicParentCount >= 2 ? 0.88 : 0.64;
            } else if (best.midi >= 70) {
              ghostRatio = 0.56;
            } else if (harmonicParentCount >= 2 && best.midi >= 64) {
              // Overtone fed simultaneously by 2+ lower chord tones (e.g. G4 = 3*C3 & 2*G3)
              ghostRatio = hasFreshOnsetFlux ? 0.34 : 0.44;
            } else {
              // C4–A4 coinciding with 2f0/3f0 of bass/low-mid notes: preserves pop chords & genuine C3+C4 octaves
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
              // Real mid/treble piano fundamentals dominate their 2nd harmonic; when f0 <= k2
              // above a lower octave/twelfth parent, residual energy is typically a 2f0/4f0 leak!
              ghostRatio = Math.max(ghostRatio, 0.30);
            } else if (
              !isExpectedNote &&
              preNoisyBar < 0.85 &&
              best.midi >= 65 &&
              parentRefFund > 0 &&
              best.fundamentalEnergy < parentRefFund * 0.60
            ) {
              // Upper-mid octave residual (F4–A4) whose post-subtraction f0 is <60% of its parent's f0
              ghostRatio = Math.max(ghostRatio, 0.31);
            }
            if (
              !isAlreadyActive &&
              !isExpectedNote &&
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
              this.subtractHarmonicTemplate(best, res, invBinHz, a4Scale, centFactor, 0.85);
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
              this.subtractHarmonicTemplate(best, res, invBinHz, a4Scale, centFactor, 0.70);
              resModified = true;
              continue;
            }
          }

          // Reject isolated ultra-high overtone / glass-clink spikes (>= E6) when lower piano notes dominate
          if (best.midi >= 88 && best.salience < strongestSalience * 0.55) {
            this.subtractHarmonicTemplate(best, res, invBinHz, a4Scale, centFactor, 0.80);
            resModified = true;
            continue;
          }
        }

        const bestIdx = best.midi - this.minMidi;
        pickedCandidates.push(best);
        pickedMask[bestIdx] = 1;
        pickedByIdx[bestIdx] = best;

        this.subtractHarmonicTemplate(best, res, invBinHz, a4Scale, centFactor, 0.90);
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
          for (const hDelta of [12, 19, 24, 28, 31]) {
            const pIdx = idx - hDelta;
            if (pIdx < 0) continue;
            const pState = this.noteStates[pIdx];
            const pRaw = rawNoteSalience[pIdx];
            if (pickedMask[pIdx] === 1 || pState.active || pRaw >= requiredSalience * 0.85) {
              hasUpperHarmonicParent = true;
            }
            if (
              noisyBarFactor < 0.60 &&
              (hDelta === 12 || hDelta === 19) &&
              midi >= 64 &&
              !pState.active &&
              pRaw >= 0.002 &&
              !(
                pState.lastNoteOffMs >= 0 &&
                pRaw < pState.lastPeakEnergy * 0.55 &&
                pRaw <= pState.prev2Energy * 1.05
              )
            ) {
              const pF0Bin = Math.round(
                this.partialFreq440[pIdx * MAX_PRECOMP_HARMONICS] * a4Scale * invBinHz,
              );
              if (
                pF0Bin >= 1 &&
                pF0Bin < specLimit - 1 &&
                Math.max(mag[pF0Bin - 1], mag[pF0Bin], mag[pF0Bin + 1]) > floor[pF0Bin] * 2.6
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

          const upperRegisterPing =
            midi >= 74 &&
            midi <= 86 &&
            !blockFastStrike &&
            !st.dampingTailActive &&
            noisyBarFactor < 0.25 &&
            detected.f0Prominence >= 4.0 &&
            detected.meanProminence >= 3.5 &&
            detected.salience >= requiredSalience * 1.25 &&
            (detected.matchedHarmonics >= 2 || detected.f0Prominence >= 5.5) &&
            (frameAttackBoost >= 1.12 || fluxRatio >= 1.12);

          const fastStrike =
            upperRegisterPing ||
            (!blockFastStrike &&
              !st.dampingTailActive &&
              detected.salience > this.minSalience * (2.5 + noisyBarFactor * 0.6) &&
              detected.matchedHarmonics >= 3 &&
              detected.meanProminence >= 2.6 + noisyBarFactor * 1.0 &&
              frameAttackBoost > 1.32);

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
          // At fine 512-hop cadence, if a lower octave/twelfth fundamental already has clear
          // pre-subtraction f0 energy ramping up, hold the upper candidate 1 extra hop (~11ms)
          // so the lower fundamental settles and strips its comb before any overtone fires!
          const emergingConfirmFrames =
            hasEmergingLowerParent && !isExpectedHint && this.hopMs < 15
              ? this.onsetConfirmFrames + 2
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
          // Track initial attack crest -> decay valley -> TRUE HAMMER RE-ATTACK!
          if (st.inInitialAttack) {
            if (curFund >= st.peakFund * 0.96) {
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
          } else {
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

            const sinceLast = timeMs - st.lastOnsetMs;
            const fundRatio = st.minFundSincePeak > 0 ? curFund / st.minFundSincePeak : 1;
            const salienceRatio =
              st.minEnergySincePeak > 0 ? detected.salience / st.minEnergySincePeak : 1;
            const upperRatio =
              st.minUpperHarmSincePeak > 0 ? curUpper / st.minUpperHarmSincePeak : 1;

            // Adaptive noise-aware hammer re-attack gate (calibrated to measured 8192-pt FFT noiseFloorDb):
            // Quiet/living rooms (~-80 dB per-bin) stay at 0.0 (1.12 flux); noisy bars (-66..-63 dB)
            // engage 0.8-1.0 (1.31+ flux) so speech bursts + honky-tonk beating crests never re-trigger!
            const reqFlux = 1.12 + noisyBarFactor * 0.19;
            const reqFundPeak = 0.56 + noisyBarFactor * 0.12;
            const hasHammerFlux =
              fluxRatio >= reqFlux && (frameAttackBoost >= 1.05 || upperRatio >= 1.25);
            const recoveredNearPeak = curFund >= st.peakFund * reqFundPeak;
            const refPrevFund = Math.min(st.prevFund, st.prev2Fund > 0 ? st.prev2Fund : st.prevFund);
            const isTrueReattack =
              st.hasDecayed &&
              recoveredNearPeak &&
              hasHammerFlux &&
              fundRatio >= 1.28 + noisyBarFactor * 0.10 &&
              salienceRatio >= 1.35 + noisyBarFactor * 0.10 &&
              curFund > st.prevFund * 1.01 &&
              curFund > refPrevFund * (1.12 + noisyBarFactor * 0.06) &&
              curFund - st.minFundSincePeak > this.minSalience * (0.75 + noisyBarFactor * 0.25);

            if (sinceLast >= this.minReattackMs && isTrueReattack) {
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
                name: midiToName(midi),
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
    const maxHarmonics = midi < 48 ? 7 : midi < 72 ? 6 : 4;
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

      let bestBin = lo;
      let bestVal = 0;
      for (let b = lo; b <= hi; b++) {
        const v = spectrum[b];
        if (v > bestVal) {
          bestVal = v;
          bestBin = b;
        }
      }

      let partialMag = 0;
      let measuredCents = 0;

      if (bestVal > 0) {
        const y0 = spectrum[bestBin - 1];
        const y2 = spectrum[bestBin + 1];
        const isPeak = bestVal >= y0 * 0.88 && bestVal >= y2 * 0.88;

        // Inlined parabolic peak interpolation (zero heap allocations!)
        const denom = y0 - 2 * bestVal + y2;
        let refinedBin = bestBin;
        let peakMag = bestVal;
        if (denom > 1e-12 || denom < -1e-12) {
          let delta = (0.5 * (y0 - y2)) / denom;
          if (delta > 0.5) delta = 0.5;
          else if (delta < -0.5) delta = -0.5;
          refinedBin = bestBin + delta;
          const pm = bestVal - 0.25 * (y0 - y2) * delta;
          if (pm > peakMag) peakMag = pm;
        }

        const measuredHz = refinedBin * binHz;
        const u = (measuredHz - expectedHz) / expectedHz;
        measuredCents =
          u > -0.035 && u < 0.035
            ? 1731.2340490667562 * u * (1 - u * (0.5 - u * 0.3333333333333333))
            : 1200 * Math.log2(measuredHz / expectedHz);
        const absCents = measuredCents < 0 ? -measuredCents : measuredCents;
        const allowedCents = Math.min(48, activeDetuneCents + (k >= 3 ? 6 : 2));
        if (absCents <= allowedCents) {
          partialMag = isPeak ? peakMag : bestVal * 0.45;
        } else if (absCents <= 50 && isPeak) {
          partialMag = peakMag * 0.30;
        }
      }

      const weight = pWeight[tIdx];

      weightedSum += partialMag * weight;
      weightTotal += weight;

      if (k === 1) {
        fundamentalEnergy = partialMag;
        const lf = locFloor[bestBin];
        f0LocalFloor = lf;
        const shelf = lf > 1e-4 ? lf : 1e-4;
        f0Prominence = partialMag > 0 ? magSpec[bestBin] / shelf : 0;
        if (partialMag > 0.0015) {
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

      if (partialMag > (midi >= 74 ? 0.0018 : 0.0025)) {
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

    if (matchedHarmonics >= 3) {
      salience *= 1.14;
    } else if (matchedHarmonics === 1 && midi < 74) {
      salience *= 0.42;
    } else if (matchedHarmonics === 1 && midi < 84 && meanProminence < 3.5) {
      salience *= 0.65;
    }

    // High-frequency pre-emphasis / spectral-tilt compensation above D5 (midi >= 74):
    // Compensates for fast-decaying upper-register piano pings (D5–C6) ONLY on crisp solo
    // tonal needles (NOT overtones of lower chord fundamentals like C3/E4/G4)!
    if (
      midi >= 74 &&
      salience > 0 &&
      meanProminence >= 3.5 &&
      f0Prominence >= 4.0 &&
      fundamentalEnergy > 0.0020
    ) {
      let hasLowerParentSignal = false;
      for (const hDelta of [12, 19, 24, 28, 31]) {
        const pIdx = noteIdx - hDelta;
        if (pIdx < 0) continue;
        if (
          this.pickedMask[pIdx] === 1 ||
          this.noteStates[pIdx].active ||
          this.rawNoteSalience[pIdx] >= this.minSalience * 0.75
        ) {
          hasLowerParentSignal = true;
          break;
        }
      }
      if (!hasLowerParentSignal) {
        const hfTiltBoost = 1 + Math.min(0.45, (midi - 73) * 0.042);
        salience *= hfTiltBoost;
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
    out.oddHarmonicRatio = oddHarmonicRatio;
    out.matchedHarmonics = matchedHarmonics;
    out.centsOffset = centsOffset;
    out.estimatedBaseAmp = estimatedBaseAmp;
    out.meanProminence = meanProminence;
  }

  private subtractHarmonicTemplate(
    cand: CandidateScore,
    residual: Float32Array,
    invBinHz: number,
    a4Scale: number,
    centFactor: number,
    strength: number,
  ): void {
    const midi = cand.midi;
    const maxHarmonics = midi < 48 ? 10 : 8;
    const nyquistLimit = Math.min(this.sampleRate * 0.45, 7500);
    const tableBase = (midi - this.minMidi) * MAX_PRECOMP_HARMONICS;
    const lobeWeights = this.lobeWeights;
    const halfLobe = (lobeWeights.length - 1) >> 1;
    const maxSpecBin = this.spectrumLimit - 2;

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
        const capMul = midi >= 60 ? 1.55 : 1.02;
        const expectedPartialCap =
          cand.estimatedBaseAmp * this.partialExpectedGain[tIdx] * capMul;
        subtractMag = Math.min(subtractMag, expectedPartialCap);
      }

      for (let offset = -halfLobe; offset <= halfLobe; offset++) {
        const b = peakBin + offset;
        if (b >= 0 && b < residual.length) {
          residual[b] = Math.max(0, residual[b] - subtractMag * lobeWeights[offset + halfLobe]);
        }
      }
    }
  }
}
