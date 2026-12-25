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
  AcousticDebugCandidate,
  AcousticDebugFrame,
  ActiveDetectedNote,
  CqtFrameSnapshot,
  CqtHarmonicConfig,
  CqtVoiceNoteEvent,
  DetectedVoiceEvent,
  EchoGuardLevel,
} from './types';

const HARMONIC_WEIGHTS = [1.0, 0.78, 0.58, 0.42, 0.30, 0.22] as const;
const MAX_PROFILE_HARMONICS = 8;
const NOMINAL_INHARMONICITY_B = 0.00018; // Centered in [0, 0.0004] -> ±25¢ covers piano, strings, guitar, winds
const HARMONIC_DELTAS_DOWN = [12, 19, 24, 28, 31, 34, 36] as const;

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
  peakEnergy: number;
  minEnergySincePeak: number;
  peakF0: number;
  minF0SincePeak: number;
  prevF0: number;
  prev2F0: number;
  prevRawF0: number;
  prev2RawF0: number;
  prevSal: number;
  prev2Sal: number;
  inAttack: boolean;
  hasDecayed: boolean;
  lastConfidence: number;
  lastCentsOffset: number;
  lastFreqHz: number;
  lastFluxDb: number;
  lastHarmonicProfile: [number, number, number, number, number, number, number, number];
}

/**
 * Modular Log-Frequency CQT + Joint Harmonic-Onset Polyphonic Estimator.
 *
 * Designed as an instrument-agnostic acoustic front-end (piano, guitar, strings, winds):
 * 1. Dual-window 8192/2048 -> 36-bin/octave Constant-Q representation with 1-octave median whitening
 * 2. Inharmonicity-tolerant weighted harmonic summation S(f0) over n=1..6 (B in [0, 0.0004], ±25¢)
 * 3. Weak-1f0 acceptance (SNR >= +6 dB even when E(2f0) > E(1f0)) + C2 subharmonic guard
 * 4. Klapuri smooth spectral-envelope subtraction restricted strictly to ±25¢ per partial
 * 5. Temporal ATTACK/DECAY independent-onset override + per-note +4.5 dB envelope re-strike detection
 * 6. Emits structured DetectedVoiceEvent with 8-harmonic normalized timbre vector for future track separation
 */
export class AcousticPolyphonicEngine {
  public readonly sampleRate: number;
  public readonly hopSize: number;
  public readonly hopMs: number;
  public readonly minMidi: number;
  public readonly maxMidi: number;
  public readonly maxPolyphony: number;
  public readonly echoGuard: EchoGuardLevel;
  public readonly instrumentTrackId: string;

  private readonly cqt: LogFreqCqtAnalyzer;
  private readonly numNotes: number;
  private readonly a4Hz: number;

  // Ring buffer holding latest 8192 samples (for low-FFT 8192 + high-FFT 2048)
  private readonly ringBuf: Float32Array;
  private readonly linearBuf: Float32Array;
  private ringWrite = 0;
  private samplesSinceHop = 0;
  private totalSamples = 0;
  private frameIndex = 0;

  // Precomputed CQT bin offsets for harmonics n = 1..8 (in CQT bins)
  private readonly harmonicBinOffsets: Float32Array;

  // Reusable per-frame scratch buffers (zero GC per hop)
  private readonly residual: Float32Array;
  private readonly prevFastPreview: Float32Array;
  private readonly noteEnergies: Float32Array;
  private readonly rawNoteF0: Float32Array;
  private readonly rawNoteFluxDb: Float32Array;
  private readonly expectedMidiMask: Uint8Array;
  private readonly pickedMask: Uint8Array;
  private readonly trackers: VoiceTracker[];
  private readonly partialScratchPool: Float32Array[];
  private readonly binScratchPool: Float32Array[];

  private lastFrame: CqtFrameSnapshot | null = null;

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
    this.instrumentTrackId = config.instrumentTrackId ?? 'piano-acoustic-0';

    this.cqt = new LogFreqCqtAnalyzer(this.sampleRate, this.a4Hz, this.hopSize);
    this.numNotes = this.maxMidi - this.minMidi + 1;

    const ringLen = this.cqt.requiredLowSamples; // 8192
    this.ringBuf = new Float32Array(ringLen);
    this.linearBuf = new Float32Array(ringLen);

    this.harmonicBinOffsets = new Float32Array(MAX_PROFILE_HARMONICS);
    for (let n = 1; n <= MAX_PROFILE_HARMONICS; n++) {
      this.harmonicBinOffsets[n - 1] =
        CQT_BINS_PER_OCTAVE * Math.log2(n * Math.sqrt(1 + NOMINAL_INHARMONICITY_B * n * n));
    }

    this.residual = new Float32Array(CQT_NUM_BINS);
    this.prevFastPreview = new Float32Array(CQT_NUM_BINS);
    this.noteEnergies = new Float32Array(this.numNotes);
    this.rawNoteF0 = new Float32Array(this.numNotes);
    this.rawNoteFluxDb = new Float32Array(this.numNotes);
    this.expectedMidiMask = new Uint8Array(this.numNotes);
    this.pickedMask = new Uint8Array(this.numNotes);

    this.partialScratchPool = Array.from(
      { length: this.numNotes },
      () => new Float32Array(MAX_PROFILE_HARMONICS),
    );
    this.binScratchPool = Array.from(
      { length: this.numNotes },
      () => new Float32Array(MAX_PROFILE_HARMONICS),
    );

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
      peakEnergy: 0,
      minEnergySincePeak: 0,
      peakF0: 0,
      minF0SincePeak: 0,
      prevF0: 0,
      prev2F0: 0,
      prevRawF0: 0,
      prev2RawF0: 0,
      prevSal: 0,
      prev2Sal: 0,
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

  public reset(): void {
    this.ringBuf.fill(0);
    this.linearBuf.fill(0);
    this.ringWrite = 0;
    this.samplesSinceHop = 0;
    this.totalSamples = 0;
    this.frameIndex = 0;
    this.cqt.reset();
    this.noteEnergies.fill(0);
    this.prevFastPreview.fill(0);
    this.rawNoteF0.fill(0);
    this.rawNoteFluxDb.fill(0);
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
   * Evaluates a single candidate fundamental `midi` against the current residual CQT spectrum.
   */
  private scoreCandidate(
    midi: number,
    res: Float32Array,
    cqt: CqtAnalysisResult,
    isActive: boolean,
  ): RawCandidate | null {
    const idx = midi - this.minMidi;
    const c0 = (midi - CQT_BASE_MIDI) * CQT_BINS_PER_SEMITONE;
    if (c0 < 2 || c0 >= CQT_NUM_BINS - 2) return null;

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

    if (bestPeakBin < 0) {
      // If note is already active and sustaining smoothly inside a chord, allow exact c0 bin if SNR >= +5 dB
      if (isActive && cqt.snrDb[c0] >= 5.0 && res[c0] > 0.0012) {
        bestPeakBin = c0;
        bestPeakVal = raw[c0];
      } else {
        return null;
      }
    }

    // Parabolic log-magnitude peak refinement around bestPeakBin
    const eps = 1e-8;
    const lLog = Math.log(raw[bestPeakBin - 1] + eps);
    const cLog = Math.log(raw[bestPeakBin] + eps);
    const rLog = Math.log(raw[bestPeakBin + 1] + eps);
    const denom = lLog - 2 * cLog + rLog;
    let delta = 0;
    if (denom < -1e-9) {
      delta = Math.max(-0.5, Math.min(0.5, (0.5 * (lLog - rLog)) / denom));
    }
    const bExact = bestPeakBin + delta;
    const centsOffset = (bExact - c0) * (100 / CQT_BINS_PER_SEMITONE);
    const maxCents = isActive ? 38 : 32;
    if (Math.abs(centsOffset) > maxCents) return null;

    // 2. Check 1f0 SNR over local 1-octave median floor (Weak-1f0 accepted >= +6.8 dB, Subharmonic C2 rejected < +5 dB!)
    const f0SnrDb = cqt.snrDb[bestPeakBin];
    const minSnrDb = isActive ? 5.0 : 6.8;
    if (f0SnrDb < minSnrDb) return null;

    const f0Energy = Math.max(res[bestPeakBin], res[c0] * 0.85);
    if (f0Energy <= 0.0007) return null;

    // 3. Inharmonicity-tolerant weighted harmonic summation S(f0) over n = 1..6 (store profile n = 1..8)
    const partials = this.partialScratchPool[idx];
    const partialBins = this.binScratchPool[idx];
    partials.fill(0);
    partialBins.fill(0);

    partials[0] = f0Energy;
    partialBins[0] = bExact;

    let weightedSum = HARMONIC_WEIGHTS[0] * f0Energy;
    let activeWeightSum = HARMONIC_WEIGHTS[0];
    let matchedHarmonics = 1;
    let oddEnergy = f0Energy;
    let evenEnergy = 0;

    const maxBin = CQT_NUM_BINS - 2;
    for (let n = 2; n <= MAX_PROFILE_HARMONICS; n++) {
      const targetBin = bExact + this.harmonicBinOffsets[n - 1];
      if (targetBin >= maxBin) break;
      const center = Math.round(targetBin);
      // Search ±1 CQT bin (±33¢, covering ±25¢ tolerance Δ_n and B ∈ [0, 0.0004] cleanly)
      let pVal = 0;
      let pBin = center;
      for (let b = Math.max(1, center - 1); b <= Math.min(maxBin, center + 1); b++) {
        if (res[b] > pVal) {
          pVal = res[b];
          pBin = b;
        }
      }
      partials[n - 1] = pVal;
      partialBins[n - 1] = pBin;

      const isPresent = pVal > 0.0006 && cqt.snrDb[pBin] >= 3.5;
      if (n <= 6) {
        const w = HARMONIC_WEIGHTS[n - 1];
        activeWeightSum += w;
        if (isPresent) {
          weightedSum += w * pVal;
          matchedHarmonics++;
        }
      }
      if (n % 2 === 1) {
        oddEnergy += pVal;
      } else {
        evenEnergy += pVal;
      }
    }

    // Subharmonic & single-partial sidelobe guard:
    // Any genuine instrument note below C5 (< 523 Hz) radiates 2f0 and/or 3f0 (even clarinets have 3f0!);
    // requiring at least one of 2f0/3f0 eliminates transient Hann sidelobes like B2 beside C3!
    if (midi < 72 && !isActive) {
      const has2nd = partials[1] > 0.0008 && cqt.snrDb[Math.round(partialBins[1])] >= 3.5;
      const has3rd = partials[2] > 0.0008 && cqt.snrDb[Math.round(partialBins[2])] >= 3.5;
      if (matchedHarmonics < 2 || (!has2nd && !has3rd)) {
        return null;
      }
    }
    if (midi <= 54 && !isActive) {
      const oddSupport = oddEnergy / Math.max(1e-6, oddEnergy + evenEnergy);
      if (f0SnrDb < 11.0 && oddSupport < 0.16) return null;
    }

    // Upper-register guard: require either 2+ harmonics or clean high-SNR fundamental (>= +12 dB)
    if (midi >= 72 && matchedHarmonics < 2 && f0SnrDb < 12.0) {
      return null;
    }

    // Normalize harmonic summation gently so 6-harmonic true fundamentals beat 3-harmonic octaves,
    // while high notes (C5–C6 with 3–4 partials < 6 kHz) remain strong!
    const salience = weightedSum / Math.pow(activeWeightSum, 0.72);
    const freqHz = this.a4Hz * Math.pow(2, (midi + centsOffset / 100 - 69) / 12);
    const fluxDb = Math.max(cqt.fluxDb[bestPeakBin], cqt.fluxDb[c0]);

    return {
      midi,
      idx,
      bExact,
      freqHz,
      centsOffset,
      f0Energy,
      f0Raw: bestPeakVal,
      f0SnrDb,
      fluxDb,
      salience,
      matchedHarmonics,
      oddEnergy,
      evenEnergy,
      partials,
      partialBins,
    };
  }

  /**
   * Smooth Spectral-Envelope Subtraction (Klapuri method) restricted strictly to ±25 cents
   * (±1 CQT bin around each partial center).
   *
   * - Single notes with strong 2f0 (up to +6 dB / 2.15× amplitude, e.g. real acoustic F3/C3/D3)
   *   have a smooth unimodal envelope from n=2..8 -> their overtones are 100% explained & erased.
   * - Simultaneous octaves (C3 + C4) exhibit alternating saw-tooth peaks where even partials
   *   (n=4, 6) exceed preceding odd partials (n=3, 5) -> smooth interpolation through odd partials
   *   preserves C4's residual cleanly!
   * - Adjacent notes in triads (C3 vs E3 = 12 CQT bins, D3 vs F3 = 9 CQT bins, G2 vs B2 = 12 bins)
   *   are NEVER touched because subtraction is strictly zero beyond ±1 CQT bin (±33¢)!
   */
  private subtractKlapuriEnvelope(
    cand: RawCandidate,
    res: Float32Array,
    scale = 1.0,
    isSimultaneousExpectedOctave = false,
  ): void {
    const p = cand.partials;
    const bins = cand.partialBins;

    // Detect saw-tooth even-partial excess characteristic of a genuine simultaneous octave (e.g. C3 + C4):
    // Require p[2] (3f0) to actually be present (not already zeroed by a fifth like G5 erasing 2*G5 = 3*C5!)
    const hasOctaveSawtooth =
      isSimultaneousExpectedOctave ||
      (p[2] > p[0] * 0.12 &&
        p[3] > p[2] * 1.25 &&
        p[3] > 0.003 &&
        (p[5] > p[4] * 1.20 || p[1] > p[0] * 1.40));

    const env = new Float32Array(MAX_PROFILE_HARMONICS);
    env[0] = p[0];

    if (hasOctaveSawtooth) {
      // Interpolate smooth bass envelope across odd partials (n=1, 3, 5, 7) so C4's even partials survive!
      env[2] = p[2];
      env[4] = p[4];
      env[6] = p[6];
      env[1] = Math.min(p[1], Math.sqrt(Math.max(1e-8, env[0] * Math.max(env[2], env[0] * 0.25))) * 1.12);
      env[3] = Math.min(p[3], Math.sqrt(Math.max(1e-8, env[2] * Math.max(env[4], env[2] * 0.25))) * 1.08);
      env[5] = Math.min(p[5], Math.sqrt(Math.max(1e-8, env[4] * Math.max(env[6], env[4] * 0.25))) * 1.08);
      env[7] = Math.min(p[7], env[6] * 0.72);
    } else {
      // Smooth unimodal instrument envelope:
      // Allows bass body boost at 2f0 up to 2.25× 1f0 (+7 dB) & 3f0 up to 1.55× 1f0 (fixes weak-1f0 F3!),
      // and removes tilt-compensated unimodal upper partials cleanly so C6 (2*C5) doesn't ghost in C5-E5-G5.
      const refBase = Math.max(p[0], 1e-6);
      env[1] = Math.min(p[1], refBase * (cand.midi <= 60 ? 2.25 : 1.85));
      env[2] = Math.min(p[2], Math.max(refBase * 1.55, env[1] * 1.35));
      for (let n = 3; n < MAX_PROFILE_HARMONICS; n++) {
        env[n] = Math.min(p[n], Math.max(env[n - 1] * 1.25, p[n] * 0.98));
      }
    }

    // Subtract strictly within ±25 cents (±1 CQT bin) of each partial center!
    for (let n = 0; n < MAX_PROFILE_HARMONICS; n++) {
      const subAmp = env[n] * scale;
      if (subAmp <= 0) continue;
      const center = Math.round(bins[n]);
      if (center < 1 || center >= CQT_NUM_BINS - 1) continue;

      res[center] = Math.max(0, res[center] - subAmp * 1.05);
      // Narrow ±1 CQT bin (±33¢) full peak removal — strictly zero at ±2 bins (±67¢) so semitones (±3 bins) are untouched!
      res[center - 1] = Math.max(0, res[center - 1] - subAmp * 1.02);
      res[center + 1] = Math.max(0, res[center + 1] - subAmp * 1.02);
    }
  }

  /**
   * Builds normalized 8-harmonic timbre vector for DetectedVoiceEvent.
   */
  private buildHarmonicProfile(
    partials: Float32Array,
  ): [number, number, number, number, number, number, number, number] {
    let maxVal = 1e-6;
    for (let i = 0; i < MAX_PROFILE_HARMONICS; i++) {
      if (partials[i] > maxVal) maxVal = partials[i];
    }
    return [
      Number((partials[0] / maxVal).toFixed(3)),
      Number((partials[1] / maxVal).toFixed(3)),
      Number((partials[2] / maxVal).toFixed(3)),
      Number((partials[3] / maxVal).toFixed(3)),
      Number((partials[4] / maxVal).toFixed(3)),
      Number((partials[5] / maxVal).toFixed(3)),
      Number((partials[6] / maxVal).toFixed(3)),
      Number((partials[7] / maxVal).toFixed(3)),
    ];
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
    const res = this.residual;
    res.set(cqt.whitened);

    // Capture un-subtracted raw f0 energy & flux per MIDI for temporal ATTACK/DECAY & re-strike tracking
    for (let i = 0; i < this.numNotes; i++) {
      const c0 = (this.minMidi + i - CQT_BASE_MIDI) * CQT_BINS_PER_SEMITONE;
      this.rawNoteF0[i] = Math.max(cqt.raw[c0 - 1], cqt.raw[c0], cqt.raw[c0 + 1]);
      this.rawNoteFluxDb[i] = Math.max(cqt.fluxDb[c0 - 1], cqt.fluxDb[c0], cqt.fluxDb[c0 + 1]);
    }

    // Dynamic salience floor scales with room noise & echoGuard
    const noiseFactor = Math.max(0, Math.min(1, (cqt.noiseFloorDb + 58) / 28));
    const baseMinSalience =
      (this.echoGuard === 'strong' ? 0.0095 : 0.0072) * (1 + noiseFactor * 1.15);

    this.pickedMask.fill(0);
    const picked: RawCandidate[] = [];
    const pickedByIdx: Array<RawCandidate | null> = new Array(this.numNotes).fill(null);
    const debugCandidates: AcousticDebugCandidate[] = [];

    // Guard against broadband chatter / unpitched noise frames
    const isSilentOrUnpitched =
      cqt.rmsDb < -64 || (cqt.tonalityScore < 0.14 && noiseFactor > 0.45 && cqt.globalFluxRatio < 1.35);

    if (!isSilentOrUnpitched) {
      for (let iter = 0; iter < this.maxPolyphony; iter++) {
        // Score all remaining unpicked MIDI notes on current residual
        let best: RawCandidate | null = null;
        const roundCandidates: Array<RawCandidate | null> = new Array(this.numNotes).fill(null);

        for (let i = 0; i < this.numNotes; i++) {
          if (this.pickedMask[i] !== 0) continue;
          const midi = this.minMidi + i;
          const tr = this.trackers[i];
          const cand = this.scoreCandidate(midi, res, cqt, tr.active);
          if (!cand) continue;

          // Required salience threshold (hysteresis: lower to sustain active voice!)
          const reqSal = tr.active ? baseMinSalience * 0.38 : baseMinSalience;
          if (cand.salience < reqSal) continue;

          // Polyphony floor relative to strongest voice already picked this frame
          if (picked.length > 0 && !tr.active) {
            const polyFloor = picked[0].salience * (midi >= 72 ? 0.14 : 0.18);
            if (cand.salience < polyFloor) continue;
          }

          roundCandidates[i] = cand;
          if (!best || cand.salience > best.salience) {
            best = cand;
          }
        }

        if (!best) break;

        // Bottom-up harmonic fundamental priority:
        // If a valid lower octave (midi - 12) or twelfth (midi - 19) is ALSO present in this round
        // with real 1f0 SNR >= +6 dB and solid harmonic support, evaluate the lower fundamental FIRST!
        // This guarantees weak-1f0 F3 (+6 dB 2f0!) ALWAYS wins over F4 and strips F4's partials cleanly!
        for (const subDelta of [12, 19]) {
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

        // Compute best's own fresh positive onset flux over 1–2 hops
        const bestPrevMinRaw = Math.min(
          trBest.prevRawF0 > 0 ? trBest.prevRawF0 : best.f0Raw,
          trBest.prev2RawF0 > 0 ? trBest.prev2RawF0 : best.f0Raw,
        );
        const bestRawJumpDb =
          bestPrevMinRaw > 1e-6 ? 20 * Math.log10((best.f0Raw + 1e-6) / (bestPrevMinRaw + 1e-6)) : 0;
        const bestFluxDb = Math.max(best.fluxDb, bestRawJumpDb);

        for (const hDelta of HARMONIC_DELTAS_DOWN) {
          const pIdx = best.idx - hDelta;
          if (pIdx < 0) continue;
          const pTr = this.trackers[pIdx];
          const pPicked = pickedByIdx[pIdx];
          if (!pPicked && !pTr.active) continue;

          const parentMidi = this.minMidi + pIdx;
          const parentAgeMs = pTr.active ? timeMs - pTr.lastOnsetMs : 0;
          const pCurRaw = this.rawNoteF0[pIdx];
          const pPrevRaw = pTr.prevRawF0 > 0 ? pTr.prevRawF0 : pCurRaw;
          const pFluxDb =
            pPrevRaw > 1e-6 ? 20 * Math.log10((pCurRaw + 1e-6) / (pPrevRaw + 1e-6)) : 0;
          const parentIsDecaying = pTr.active && parentAgeMs > 70 && pFluxDb <= 0.5;

          // INDEPENDENT ONSET OVERRIDE:
          // If L is decaying (age > 70ms, dE_L/dt <= +0.5 dB) and H exhibits fresh positive flux (> +4.5 dB),
          // ALWAYS emit H as a genuine newly struck note!
          if (parentIsDecaying && bestFluxDb > 4.5) {
            continue;
          }

          // If H is already active (independently triggered earlier), keep sustaining!
          if (trBest.active) {
            continue;
          }

          // Simultaneous onset harmonic ghost check:
          // On a simultaneous strike (age_L <= 70ms), suppress H if it looks like L's overtone
          // UNLESS Score mode expects H OR H shows strong independent residual harmonics (like C3 + C4 octave)
          const pSal = pPicked ? pPicked.salience : pTr.peakEnergy;
          const isSimultaneous = !pTr.active || parentAgeMs <= 70;
          if (isSimultaneous && !isExpected) {
            const pF0 = pPicked ? pPicked.f0Raw : pTr.peakF0;
            const ampRatio = pF0 > 1e-6 ? best.f0Raw / pF0 : 0;
            const maxOvertoneRatio =
              hDelta === 12 ? 2.15 : hDelta === 19 ? 1.45 : hDelta === 24 ? 1.05 : 0.85;
            const hasStrongIndependentResidual =
              best.matchedHarmonics >= 3 &&
              best.salience >= pSal * (hDelta === 12 ? 0.55 : 0.45) &&
              best.partials[1] > best.partials[0] * 0.25;

            if (ampRatio <= maxOvertoneRatio && !hasStrongIndependentResidual) {
              suppressedByMidi = parentMidi;
              suppressReason = `Harmonic (${hDelta}st) of ${midiToName(parentMidi)}`;
              break;
            }
          } else if (parentIsDecaying && !isExpected && bestFluxDb <= 4.5) {
            // Decaying harmonic tail of L with NO fresh independent onset (> +4.5 dB) -> suppress!
            suppressedByMidi = parentMidi;
            suppressReason = `Decaying partial of ${midiToName(parentMidi)} (${bestFluxDb.toFixed(1)}dB)`;
            break;
          } else if (!parentIsDecaying && !isExpected && best.salience < pSal * 0.35) {
            suppressedByMidi = parentMidi;
            suppressReason = `Sustained partial of ${midiToName(parentMidi)}`;
            break;
          }
        }

        if (suppressedByMidi === undefined && !trBest.active && !isExpected) {
          for (const adjDelta of [-1, 1]) {
            const aIdx = best.idx + adjDelta;
            if (aIdx < 0 || aIdx >= this.numNotes) continue;
            const aCand = pickedByIdx[aIdx] ?? roundCandidates[aIdx];
            const aRawF0 = this.rawNoteF0[aIdx];
            if (
              (aCand &&
                (aCand.salience > best.salience * 2.8 ||
                  (aCand.f0Raw > best.f0Raw * 2.6 &&
                    best.partials[1] < Math.max(best.f0Energy * 0.28, 0.002)))) ||
              aRawF0 > best.f0Raw * 3.4
            ) {
              suppressedByMidi = this.minMidi + aIdx;
              suppressReason = `Sidelobe of ${midiToName(this.minMidi + aIdx)}`;
              break;
            }
          }
        }

        if (suppressedByMidi !== undefined) {
          this.pickedMask[best.idx] = 2; // mark skipped this frame
          this.subtractKlapuriEnvelope(best, res, 0.8, false);
          if (debugCandidates.length < 10) {
            debugCandidates.push({
              midi: best.midi,
              name: midiToName(best.midi),
              freqHz: Math.round(best.freqHz * 10) / 10,
              snrDb: Math.round(best.f0SnrDb * 10) / 10,
              salience: Number(best.salience.toFixed(4)),
              onsetFluxDb: Number(bestFluxDb.toFixed(1)),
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

        // Preserve an active or expected upper octave (e.g. C4 over decaying C3, F4 over decaying F3)
        // by using odd-partial smooth interpolation instead of full bass overtone subtraction!
        const upperOctIdx = best.idx + 12;
        const preserveOctaveAbove =
          upperOctIdx < this.numNotes &&
          (this.expectedMidiMask[upperOctIdx] === 1 || this.trackers[upperOctIdx].active);
        this.subtractKlapuriEnvelope(best, res, 1.0, preserveOctaveAbove);

        if (debugCandidates.length < 10) {
          debugCandidates.push({
            midi: best.midi,
            name: midiToName(best.midi),
            freqHz: Math.round(best.freqHz * 10) / 10,
            snrDb: Math.round(best.f0SnrDb * 10) / 10,
            salience: Number(best.salience.toFixed(4)),
            onsetFluxDb: Number(bestFluxDb.toFixed(1)),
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

    // Release grace ~55ms (at least 3 frames) so fundamentals like F3 never flicker off while ringing
    const releaseGraceFrames = Math.max(3, Math.round(55 / this.hopMs));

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

        // Check fast 2048-window bass preview: if a lower harmonic parent (2f0..6f0) is ALREADY
        // ramping up or re-striking in fastPreview (before 8192 lowFft finishes filling), hold off
        // so the bass note locks in first and strips its smooth envelope cleanly!
        let hasEmergingBassSub = false;
        if (!tr.active && midi >= 48 && this.expectedMidiMask[i] === 0) {
          for (const subDelta of [12, 19, 24, 28, 31]) {
            const subIdx = i - subDelta;
            if (subIdx < 0) continue;
            const subMidi = this.minMidi + subIdx;
            if (subMidi > 70) continue;
            const subC0 = (subMidi - CQT_BASE_MIDI) * CQT_BINS_PER_SEMITONE;
            if (subC0 < 1 || subC0 >= CQT_NUM_BINS - 1) continue;
            const fp = Math.max(
              cqt.fastPreview[subC0 - 1],
              cqt.fastPreview[subC0],
              cqt.fastPreview[subC0 + 1],
              cqt.raw[subC0 - 1],
              cqt.raw[subC0],
              cqt.raw[subC0 + 1],
            );
            const prevFp = Math.max(
              this.prevFastPreview[subC0 - 1],
              this.prevFastPreview[subC0],
              this.prevFastPreview[subC0 + 1],
            );
            const med = cqt.localMedian[subC0];
            const subTr = this.trackers[subIdx];
            const subNewlyAttacking = !subTr.active && fp > med * 1.9 && fp > 0.0014;
            const subRestriking = subTr.active && fp > prevFp * 1.30 && fp > med * 2.2 && fp > 0.0018;
            const subInEarlyAttack = subTr.active && timeMs - subTr.lastOnsetMs < 95;
            if (subNewlyAttacking || subRestriking || subInEarlyAttack) {
              hasEmergingBassSub = true;
              break;
            }
          }
        }
        // Also hold weak low-band (< A#4) onsets if an adjacent ±1 semitone is already stronger in fastPreview
        // (prevents transient 8192 window-edge pitch pull like B2 firing 48ms before C3 in C3-E3-G3!)
        if (!hasEmergingBassSub && !tr.active && midi < 70 && cand.f0SnrDb < 14.0 && this.expectedMidiMask[i] === 0) {
          const selfC0 = (midi - CQT_BASE_MIDI) * CQT_BINS_PER_SEMITONE;
          const selfFp = cqt.fastPreview[selfC0];
          for (const adjDelta of [-1, 1]) {
            const aIdx = i + adjDelta;
            if (aIdx < 0 || aIdx >= this.numNotes) continue;
            const aC0 = (midi + adjDelta - CQT_BASE_MIDI) * CQT_BINS_PER_SEMITONE;
            if (aC0 >= 1 && aC0 < CQT_NUM_BINS - 1 && cqt.fastPreview[aC0] > selfFp * 1.02 && cqt.fastPreview[aC0] > 0.004) {
              hasEmergingBassSub = true;
              break;
            }
          }
        }

        if (!tr.active) {
          // Single-frame fast-transient latch for upper notes (C5–C7) & strong crisp strikes!
          const fastUpperLatch =
            midi >= 72 &&
            !hasEmergingBassSub &&
            ((cand.f0SnrDb >= 14.0 && cand.matchedHarmonics >= 1) ||
              (cand.f0SnrDb >= 10.0 && cand.matchedHarmonics >= 2));

          const fastCrispStrike =
            !hasEmergingBassSub &&
            cand.f0SnrDb >= 16.0 &&
            cand.matchedHarmonics >= 3 &&
            cand.fluxDb >= 5.0 &&
            Math.abs(cand.centsOffset) <= 18;

          const reqConfirmFrames = hasEmergingBassSub
            ? Math.max(6, Math.round(96 / this.hopMs))
            : Math.max(2, Math.round(24 / this.hopMs));

          // Guard against weak echo rebound shortly after noteOff
          const sinceOff = timeMs - tr.lastNoteOffMs;
          const isEchoRebound =
            sinceOff < (this.echoGuard === 'strong' ? 560 : 400) &&
            cand.salience < tr.peakEnergy * (this.echoGuard === 'strong' ? 0.62 : 0.48) &&
            cand.fluxDb < 4.2;

          if (!isEchoRebound && (fastUpperLatch || fastCrispStrike || tr.presentFrames >= reqConfirmFrames)) {
            tr.active = true;
            tr.onsetTimeMs = timeMs;
            tr.lastOnsetMs = timeMs;
            tr.peakEnergy = cand.salience;
            tr.minEnergySincePeak = cand.salience;
            tr.peakF0 = cand.f0Energy;
            tr.minF0SincePeak = cand.f0Energy;
            tr.inAttack = true;
            tr.hasDecayed = false;

            const voice: DetectedVoiceEvent = {
              midi,
              freqHz: cand.freqHz,
              confidence: conf,
              onsetFluxDb: cand.fluxDb,
              harmonicProfile: profile,
              instrumentTrackId: this.instrumentTrackId,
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
          // Already active: track attack crest -> decay valley -> PER-NOTE +4.5 dB RE-STRIKE!
          const sinceLast = timeMs - tr.lastOnsetMs;
          if (tr.inAttack) {
            if (cand.f0Energy >= tr.peakF0 * 0.96 && sinceLast < 85) {
              if (cand.f0Energy > tr.peakF0) tr.peakF0 = cand.f0Energy;
              tr.minF0SincePeak = tr.peakF0;
            } else {
              tr.inAttack = false;
              tr.minF0SincePeak = cand.f0Energy;
            }
            if (cand.salience > tr.peakEnergy) tr.peakEnergy = cand.salience;
            tr.minEnergySincePeak = Math.min(tr.peakEnergy, cand.salience);
          } else {
            if (cand.f0Energy < tr.minF0SincePeak) tr.minF0SincePeak = cand.f0Energy;
            if (cand.salience < tr.minEnergySincePeak) tr.minEnergySincePeak = cand.salience;
            if (
              tr.minF0SincePeak < tr.peakF0 * 0.86 ||
              tr.minEnergySincePeak < tr.peakEnergy * 0.86
            ) {
              tr.hasDecayed = true;
            }

            // Check if a lower harmonic parent or adjacent ±1 semitone neighbor just struck
            let neighborOrParentJustAttacked = false;
            for (const hDelta of [12, 19]) {
              const pIdx = i - hDelta;
              if (pIdx >= 0) {
                const pTr = this.trackers[pIdx];
                if (
                  (pTr.active && timeMs - pTr.lastOnsetMs <= Math.max(55, this.hopMs * 2)) ||
                  (pickedByIdx[pIdx] !== null && !pTr.active)
                ) {
                  neighborOrParentJustAttacked = true;
                  break;
                }
              }
            }
            if (!neighborOrParentJustAttacked) {
              for (const adjDelta of [-1, 1]) {
                const aIdx = i + adjDelta;
                if (aIdx >= 0 && aIdx < this.numNotes && !this.trackers[aIdx].active) {
                  if (pickedByIdx[aIdx] !== null) {
                    neighborOrParentJustAttacked = true;
                    break;
                  }
                }
              }
            }

            const prevMinF0 = Math.min(
              tr.prevF0 > 0 ? tr.prevF0 : cand.f0Energy,
              tr.prev2F0 > 0 ? tr.prev2F0 : cand.f0Energy,
            );
            const prevMinSal = Math.min(
              tr.prevSal > 0 ? tr.prevSal : cand.salience,
              tr.prev2Sal > 0 ? tr.prev2Sal : cand.salience,
            );
            const f0JumpDb =
              prevMinF0 > 1e-6 ? 20 * Math.log10((cand.f0Energy + 1e-6) / (prevMinF0 + 1e-6)) : 0;
            const salJumpDb =
              prevMinSal > 1e-6 ? 20 * Math.log10((cand.salience + 1e-6) / (prevMinSal + 1e-6)) : 0;
            const valleyJumpDb =
              tr.minF0SincePeak > 1e-6
                ? 20 * Math.log10((cand.f0Energy + 1e-6) / (tr.minF0SincePeak + 1e-6))
                : 0;
            const salValleyJumpDb =
              tr.minEnergySincePeak > 1e-6
                ? 20 * Math.log10((cand.salience + 1e-6) / (tr.minEnergySincePeak + 1e-6))
                : 0;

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
              prevFast > 1e-5 ? 20 * Math.log10((curFast + 1e-5) / (prevFast + 1e-5)) : 0;

            const isEnvelopeRestrike =
              !neighborOrParentJustAttacked &&
              sinceLast >= 65 &&
              tr.hasDecayed &&
              ((cand.f0Energy > tr.prevF0 * 1.02 &&
                cand.f0Energy >= tr.peakF0 * 0.34 &&
                (f0JumpDb >= 4.5 ||
                  (valleyJumpDb >= 4.5 && salValleyJumpDb >= 3.2) ||
                  (fastJumpDb >= 4.5 && valleyJumpDb >= 2.2))) ||
                (cand.salience > tr.prevSal * 1.04 &&
                  cand.salience >= tr.peakEnergy * 0.38 &&
                  cand.f0SnrDb >= 8.0 &&
                  (salJumpDb >= 4.5 || salValleyJumpDb >= 4.8)));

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
              tr.inAttack = true;
              tr.hasDecayed = false;
              tr.peakF0 = cand.f0Energy;
              tr.minF0SincePeak = cand.f0Energy;
              tr.peakEnergy = cand.salience;
              tr.minEnergySincePeak = cand.salience;

              const voice: DetectedVoiceEvent = {
                midi,
                freqHz: cand.freqHz,
                confidence: conf,
                onsetFluxDb: Math.max(cand.fluxDb, f0JumpDb),
                harmonicProfile: profile,
                instrumentTrackId: this.instrumentTrackId,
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
        }

        tr.prev2F0 = tr.prevF0;
        tr.prevF0 = cand.f0Energy;
        tr.prev2Sal = tr.prevSal;
        tr.prevSal = cand.salience;
      } else {
        tr.presentFrames = 0;
        tr.absentFrames++;
        if (tr.active && tr.absentFrames >= releaseGraceFrames) {
          tr.active = false;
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
        });
      }
    }

    this.prevFastPreview.set(cqt.fastPreview);

    const debug: AcousticDebugFrame = {
      timeMs,
      hopMs: Math.round(this.hopMs * 10) / 10,
      rmsDb: Math.round(cqt.rmsDb * 10) / 10,
      noiseFloorDb: Math.round(cqt.noiseFloorDb * 10) / 10,
      peakConfidence: Number(peakConfidence.toFixed(2)),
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
