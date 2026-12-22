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

export interface PolyphonicDetectorConfig {
  sampleRate: number;
  fftSize?: number; // window size default 4096 zero-padded to 8192 (~54ms latency, 5.86 Hz/bin)
  hopSize?: number; // default 1024 (~21ms hop @ 48kHz)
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
}

interface NoteTrackerState {
  active: boolean;
  presentFrames: number;
  absentFrames: number;
  onsetTimeMs: number;
  lastOnsetMs: number;
  lastNoteOffMs: number;
  lastPeakEnergy: number;
  smoothedEnergy: number;
  prevEnergy: number;
  prevFund: number;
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
}

interface CandidateScore {
  midi: number;
  salience: number;
  fundamentalEnergy: number;
  upperHarmonicEnergy: number;
  oddHarmonicRatio: number;
  matchedHarmonics: number;
  centsOffset: number;
  estimatedBaseAmp: number;
  /** Average peak-to-local-floor prominence of matched partials */
  meanProminence: number;
}

/**
 * Polyphonic Acoustic Piano Audio-to-MIDI Detector ("Crystalline Bar Edition").
 *
 * Engineered to find crisp piano notes even when an iPad is tossed onto a dirty,
 * out-of-tune honky-tonk piano in a noisy bar with people talking right over it:
 * 1. Explicit hardware sample rate (44.1 / 48 / 96 kHz — never hardcoded).
 * 2. 4096-sample Hann window zero-padded to 8192-pt FFT (~55ms latency + 5.86 Hz/bin).
 * 3. Local Spectral Prominence filter (tonal-vs-noise separation): suppresses broad vowel
 *    formants, crowd roar, and bar babble while preserving razor-sharp steel string partials.
 * 4. Envelope-bounded iterative harmonic subtraction calibrated to piano stiffness B(m).
 * 5. Polyphonic median Auto-A4 tuning lock (420–462 Hz): rapidly snaps onto -32¢ flat or
 *    +24¢ sharp dive-bar pianos even when playing 4-note chords.
 * 6. Hammer-brightness + spectral-flux gated re-attack detection: cleanly catches repeated
 *    keys under sustain pedal while ignoring 2–5 Hz honky-tonk unison string beating!
 * 7. Frame-to-frame pitch stationarity gate: rejects gliding human speech syllables.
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

  private readonly fft: RealFFT;
  private readonly ringBuffer: Float32Array;
  private readonly frameBuffer: Float32Array;
  private readonly magSpectrum: Float32Array;
  private readonly prevMagSpectrum: Float32Array;
  private readonly tonalSpectrum: Float32Array;
  private readonly localFloor: Float32Array;
  private readonly residualSpectrum: Float32Array;
  private readonly noiseFloor: Float32Array;
  private readonly noteEnergies: Float32Array;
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
    this.windowSize = config.fftSize ?? 4096;
    this.fftSize = Math.max(8192, this.windowSize);
    this.hopSize = config.hopSize ?? 1024;
    this.minMidi = config.minMidi ?? DEFAULT_ANALYSIS_MIN_MIDI;
    this.maxMidi = config.maxMidi ?? DEFAULT_ANALYSIS_MAX_MIDI;
    this.numNotes = this.maxMidi - this.minMidi + 1;
    this.maxPolyphony = config.maxPolyphony ?? 6;
    this.minSalience = config.minSalience ?? 0.013;
    this.minSnrRatio = config.minSnrRatio ?? 3.6;
    this.polyphonyRelativeFloor = config.polyphonyRelativeFloor ?? 0.21;
    this.onsetConfirmFrames = config.onsetConfirmFrames ?? 2;
    this.releaseHoldFrames = config.releaseHoldFrames ?? 8;
    this.minReattackMs = config.minReattackMs ?? 190;
    this.reattackEnergyRatio = config.reattackEnergyRatio ?? 1.55;
    this.detuneToleranceCents = config.detuneToleranceCents ?? 46;
    this.estimatedA4Hz = config.a4Hz ?? 440;

    this.fft = new RealFFT(this.fftSize, this.windowSize);
    this.ringBuffer = new Float32Array(this.windowSize);
    this.frameBuffer = new Float32Array(this.windowSize);
    this.magSpectrum = new Float32Array(this.fft.halfSize);
    this.prevMagSpectrum = new Float32Array(this.fft.halfSize);
    this.tonalSpectrum = new Float32Array(this.fft.halfSize);
    this.localFloor = new Float32Array(this.fft.halfSize);
    this.residualSpectrum = new Float32Array(this.fft.halfSize);
    this.noiseFloor = new Float32Array(this.fft.halfSize);
    this.noteEnergies = new Float32Array(this.numNotes);

    this.noteStates = Array.from({ length: this.numNotes }, () => ({
      active: false,
      presentFrames: 0,
      absentFrames: 0,
      onsetTimeMs: 0,
      lastOnsetMs: -1000,
      lastNoteOffMs: -2000,
      lastPeakEnergy: 0,
      smoothedEnergy: 0,
      prevEnergy: 0,
      prevFund: 0,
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
      s.prevEnergy = 0;
      s.prevFund = 0;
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
    }
  }

  public processSamples(samples: Float32Array, externalTimeMs?: number): DspFrameSnapshot[] {
    const snapshots: DspFrameSnapshot[] = [];
    const W = this.windowSize;

    for (let i = 0; i < samples.length; i++) {
      this.ringBuffer[this.ringWritePos] = samples[i];
      this.ringWritePos = (this.ringWritePos + 1) & (W - 1);
      this.samplesSinceLastHop++;
      this.totalSamplesProcessed++;

      if (this.samplesSinceLastHop >= this.hopSize) {
        this.samplesSinceLastHop = 0;
        const streamTimeMs =
          externalTimeMs !== undefined
            ? externalTimeMs
            : (this.totalSamplesProcessed / this.sampleRate) * 1000;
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

    const rmsWindow = Math.min(W, this.hopSize * 2);
    const rmsStart = W - rmsWindow;
    let sumSq = 0;
    for (let i = rmsStart; i < W; i++) {
      sumSq += frame[i] * frame[i];
    }
    const rms = Math.sqrt(sumSq / rmsWindow);
    const rmsDb = 20 * Math.log10(Math.max(rms, 1e-6));

    this.fft.computeMagnitude(frame, this.magSpectrum);
    this.updateNoiseFloor(rms);

    const binHz = this.sampleRate / this.fftSize;
    const minFreqBin = Math.max(
      2,
      Math.floor((midiToFreq(this.minMidi, this.estimatedA4Hz) * 0.85) / binHz),
    );
    const maxFreqBin = Math.min(this.fft.halfSize - 2, Math.ceil(6800 / binHz));

    // Positive high-mid spectral flux (distinguishes genuine felt hammer strikes from smooth beating!)
    let posFlux = 0;
    const fluxMinBin = Math.max(minFreqBin, Math.floor(240 / binHz));
    const fluxMaxBin = Math.min(maxFreqBin, Math.ceil(4200 / binHz));
    const mag = this.magSpectrum;
    const prevMag = this.prevMagSpectrum;
    for (let b = fluxMinBin; b <= fluxMaxBin; b++) {
      const diff = mag[b] - prevMag[b];
      if (diff > 0) posFlux += diff;
    }
    const fluxRatio = this.emaFlux > 1e-5 ? posFlux / this.emaFlux : 1.0;
    this.emaFlux = this.emaFlux === 0 ? posFlux : this.emaFlux * 0.82 + posFlux * 0.18;
    prevMag.set(mag);

    // Compute local spectral baseline (flanking shelf median-approximation) across musical band.
    // Broadband bar chatter & vowel formants elevate wide shelves; crystalline piano partials
    // are razor-sharp spikes that pierce far above their flanking bins (±5..±12 bins)!
    let avgNoiseBin = 0;
    for (let b = minFreqBin; b <= maxFreqBin; b++) {
      avgNoiseBin += this.noiseFloor[b];
    }
    avgNoiseBin /= Math.max(1, maxFreqBin - minFreqBin + 1);
    const noiseFloorDb = 20 * Math.log10(Math.max(avgNoiseBin, 1e-6));

    const floor = this.noiseFloor;
    const tonal = this.tonalSpectrum;
    const locFloor = this.localFloor;
    const res = this.residualSpectrum;

    tonal.fill(0);
    locFloor.fill(0);
    res.fill(0);

    let totalTonalEnergy = 0;
    let totalBandEnergy = 0;

    for (let b = Math.max(1, minFreqBin - 6); b <= maxFreqBin; b++) {
      const m = mag[b];
      totalBandEnergy += m;

      // Estimate local surrounding noise/formant shelf from left & right flanks (bins ±6..±11)
      // taking the lower of left/right flank averages so an adjacent chord note on one side
      // doesn't artificially raise the local floor!
      let leftSum = 0;
      let leftCnt = 0;
      let rightSum = 0;
      let rightCnt = 0;
      for (let d = 6; d <= 11; d++) {
        if (b - d >= 1) {
          leftSum += mag[b - d];
          leftCnt++;
        }
        if (b + d < this.fft.halfSize) {
          rightSum += mag[b + d];
          rightCnt++;
        }
      }
      const leftAvg = leftCnt > 0 ? leftSum / leftCnt : 0;
      const rightAvg = rightCnt > 0 ? rightSum / rightCnt : 0;
      // Blend min-flank (safe near dense chords) with mean-flank (rejects broadband humps)
      const localShelf = Math.min(leftAvg, rightAvg) * 0.65 + ((leftAvg + rightAvg) * 0.5) * 0.35;
      locFloor[b] = localShelf;

      // Combine long-term room floor & instantaneous local spectral shelf subtraction!
      const combinedFloor = Math.max(floor[b] * 1.45, localShelf * 1.15);
      const cleaned = m - combinedFloor;
      if (cleaned > 0) {
        tonal[b] = cleaned;
        res[b] = cleaned;
        totalTonalEnergy += cleaned;
      }
    }

    const tonalityScore = totalBandEnergy > 1e-6 ? Math.min(1, totalTonalEnergy / totalBandEnergy) : 0;

    // Snapshot raw note salience & fundamental & upper harmonic energies
    const rawNoteSalience = new Float32Array(this.numNotes);
    const rawNoteFund = new Float32Array(this.numNotes);
    const rawNoteUpper = new Float32Array(this.numNotes);
    for (let idx = 0; idx < this.numNotes; idx++) {
      const c = this.scoreCandidate(this.minMidi + idx, res, binHz);
      rawNoteSalience[idx] = c.salience;
      rawNoteFund[idx] = c.fundamentalEnergy;
      rawNoteUpper[idx] = c.upperHarmonicEnergy;
    }

    // Iterative envelope-bounded harmonic-subtraction extraction
    const pickedCandidates: CandidateScore[] = [];
    const pickedMidiSet = new Set<number>();
    const frameAttackBoost = this.prevFrameRms > 1e-5 ? rms / this.prevFrameRms : 1.0;

    if (rms > 0.0025) {
      let strongestSalience = 0;
      const requiredSalience = Math.max(this.minSalience, avgNoiseBin * this.minSnrRatio);

      for (let iter = 0; iter < this.maxPolyphony; iter++) {
        let best: CandidateScore | null = null;

        for (let idx = 0; idx < this.numNotes; idx++) {
          const midi = this.minMidi + idx;
          if (pickedMidiSet.has(midi)) continue;

          const cand = this.scoreCandidate(midi, res, binHz);
          if (cand.salience <= 0) continue;

          if (!best || cand.salience > best.salience) {
            best = cand;
          }
        }

        if (!best || best.salience < requiredSalience) break;

        // Sub-octave ghost check
        if (
          best.midi + 12 <= this.maxMidi &&
          !pickedMidiSet.has(best.midi + 12) &&
          best.oddHarmonicRatio < 0.24
        ) {
          const upper = this.scoreCandidate(best.midi + 12, res, binHz);
          if (upper.salience >= best.salience * 0.7) {
            best = upper;
          }
        }

        // Crystalline prominence guard: in a noisy bar, genuine piano notes have sharp tonal needles
        if (best.meanProminence < 1.55 && best.salience < requiredSalience * 2.2) {
          this.subtractHarmonicTemplate(best, res, binHz, 0.5);
          continue;
        }

        if (iter === 0) {
          strongestSalience = best.salience;
        } else {
          const isRichInnerChordNote =
            best.matchedHarmonics >= 4 &&
            best.upperHarmonicEnergy >= best.fundamentalEnergy * 0.35 &&
            best.meanProminence >= 4.0;
          const relFloor = isRichInnerChordNote
            ? Math.min(this.polyphonyRelativeFloor, 0.15)
            : this.polyphonyRelativeFloor;
          if (best.salience < strongestSalience * relFloor) {
            break;
          }
          const isAdjacentSkirt =
            (pickedMidiSet.has(best.midi - 1) || pickedMidiSet.has(best.midi + 1)) &&
            best.salience < strongestSalience * 0.52;
          if (isAdjacentSkirt) {
            this.subtractHarmonicTemplate(best, res, binHz, 0.5);
            continue;
          }
          const isHighHarmonicGhost =
            (pickedMidiSet.has(best.midi - 24) || pickedMidiSet.has(best.midi - 28)) &&
            best.salience < strongestSalience * 0.65;
          if (isHighHarmonicGhost) {
            this.subtractHarmonicTemplate(best, res, binHz, 0.75);
            continue;
          }
          // Reject 2nd/3rd harmonic residual ghosts ABOVE an already-picked OR currently-ringing note,
          // while preserving genuine Bass+Treble simultaneous octaves (e.g. C3+C4, G3+G4)!
          const parentOct = pickedCandidates.find((c) => c.midi === best!.midi - 12);
          const parentTwelfth = pickedCandidates.find((c) => c.midi === best!.midi - 19);
          const harmonicParent = parentOct ?? parentTwelfth;
          const activeOctIdx = best.midi - 12 - this.minMidi;
          const activeTwelfthIdx = best.midi - 19 - this.minMidi;
          const activeOctState = activeOctIdx >= 0 ? this.noteStates[activeOctIdx] : null;
          const activeTwelfthState = activeTwelfthIdx >= 0 ? this.noteStates[activeTwelfthIdx] : null;
          const ringingParentPeak = Math.max(
            activeOctState?.active ? activeOctState.peakEnergy : 0,
            activeTwelfthState?.active ? activeTwelfthState.peakEnergy : 0,
          );
          const parentRefSalience = Math.max(harmonicParent?.salience ?? 0, ringingParentPeak);
          if (parentRefSalience > 0) {
            // Genuine simultaneous octaves (e.g. C3+C4, G3+G4) retain rich independent upper harmonics
            // (k=2,3,4 of the upper note) after the bass note is subtracted; a bright upright's k=2
            // leak is dominated by a single residual peak at 2*f0 with tiny upper harmonics!
            const isAlreadyActive = this.noteStates[best.midi - this.minMidi].active;
            const hasRichIndependentHarmonics =
              best.matchedHarmonics >= 3 &&
              best.upperHarmonicEnergy >= best.fundamentalEnergy * 0.35;
            let ghostRatio = best.midi >= 72 ? 0.64 : best.midi >= 70 ? 0.56 : 0.16;
            if (!hasRichIndependentHarmonics) {
              ghostRatio = Math.max(ghostRatio, 0.58);
            }
            // Only treat as a delayed decaying-tail / AGC-pumped echo if the parent has ALREADY
            // been ringing >250ms and there is no fresh hammer strike flux!
            const parentAgeMs = Math.max(
              activeOctState?.active ? timeMs - activeOctState.onsetTimeMs : 0,
              activeTwelfthState?.active ? timeMs - activeTwelfthState.onsetTimeMs : 0,
            );
            if (!isAlreadyActive && parentAgeMs > 250 && fluxRatio < 1.15 && frameAttackBoost < 1.12) {
              ghostRatio = Math.max(ghostRatio, 0.55);
            }
            if (best.salience < parentRefSalience * ghostRatio) {
              this.subtractHarmonicTemplate(best, res, binHz, 0.85);
              continue;
            }
          }

          // Reject sympathetic sub-octave echoes BELOW an already-picked OR currently-ringing note
          // (e.g. playing C4/E4/A3 loudly excites sympathetic C3/E3/A2 soundboard resonance).
          // Genuine two-hand octaves (C3+C4) have strong bass salience + real odd harmonics (k=3, k=5).
          const upperOct = pickedCandidates.find((c) => c.midi === best!.midi + 12);
          const upper2Oct = pickedCandidates.find((c) => c.midi === best!.midi + 24);
          const upperOctIdx = best.midi + 12 - this.minMidi;
          const upper2OctIdx = best.midi + 24 - this.minMidi;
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
            const isAlreadyActive = this.noteStates[best.midi - this.minMidi].active;
            let subGhostRatio = best.oddHarmonicRatio < 0.36 ? 0.52 : 0.35;
            const upperAgeMs = Math.max(
              activeUpperOct ? timeMs - activeUpperOct.onsetTimeMs : 0,
              activeUpper2Oct ? timeMs - activeUpper2Oct.onsetTimeMs : 0,
            );
            // Delayed sub-octave bloom on a dying tail (e.g. phone AGC pumping room resonance)
            if (!isAlreadyActive && upperAgeMs > 250 && fluxRatio < 1.15 && frameAttackBoost < 1.12) {
              subGhostRatio = Math.max(subGhostRatio, 0.58);
            }
            if (best.salience < upperRefSalience * subGhostRatio) {
              this.subtractHarmonicTemplate(best, res, binHz, 0.70);
              continue;
            }
          }

          // Reject isolated ultra-high overtone / glass-clink spikes (>= E6) when lower piano notes dominate
          if (best.midi >= 88 && best.salience < strongestSalience * 0.55) {
            this.subtractHarmonicTemplate(best, res, binHz, 0.80);
            continue;
          }
        }

        pickedCandidates.push(best);
        pickedMidiSet.add(best.midi);

        this.subtractHarmonicTemplate(best, res, binHz, 0.90);
      }
    }

    // Polyphonic median Auto-A4 tuning tracker (works even during 4-note chords on a -32¢ bar piano!)
    if (pickedCandidates.length >= 1 && pickedCandidates.length <= 4) {
      const validOffsets = pickedCandidates
        .filter(
          (c) =>
            c.midi >= 48 &&
            c.midi <= 82 &&
            c.matchedHarmonics >= 2 &&
            c.meanProminence >= 2.0 &&
            Math.abs(c.centsOffset) <= 44,
        )
        .map((c) => c.centsOffset);

      if (validOffsets.length > 0) {
        validOffsets.sort((a, b) => a - b);
        const medianCents = validOffsets[validOffsets.length >> 1];
        // Fast initial lock onto dirty bar piano tuning, then calm smooth tracking
        const alpha = this.a4UpdateCount < 25 ? 0.14 : 0.035;
        const targetA4 = this.estimatedA4Hz * Math.pow(2, medianCents / 1200);
        const clampedA4 = Math.max(420, Math.min(462, targetA4));
        this.estimatedA4Hz = this.estimatedA4Hz * (1 - alpha) + clampedA4 * alpha;
        this.a4UpdateCount++;
      }
    }

    // Normalize noteEnergies for UI display
    let maxRaw = 0.05;
    for (let idx = 0; idx < this.numNotes; idx++) {
      if (rawNoteSalience[idx] > maxRaw) maxRaw = rawNoteSalience[idx];
    }
    for (let idx = 0; idx < this.numNotes; idx++) {
      this.noteEnergies[idx] = Math.min(1, rawNoteSalience[idx] / maxRaw);
    }

    const pickedMap = new Map<number, CandidateScore>();
    for (const p of pickedCandidates) {
      pickedMap.set(p.midi, p);
    }

    const events: MidiNoteEvent[] = [];
    const activeNotes: ActiveDetectedNote[] = [];

    for (let idx = 0; idx < this.numNotes; idx++) {
      const midi = this.minMidi + idx;
      const st = this.noteStates[idx];
      const detected = pickedMap.get(midi);
      const rawEnergy = rawNoteSalience[idx];
      const curFund = detected ? detected.fundamentalEnergy : rawNoteFund[idx];
      const curUpper = detected ? detected.upperHarmonicEnergy : rawNoteUpper[idx];

      if (detected) {
        // Pitch stationarity check during confirmation: gliding human speech (low-to-moderate
        // prominence) shifts >18¢ per hop, while razor-sharp piano needles (prominence >= 5.0)
        // can shift ~20-30¢ on frame 1->2 solely from bass-octave lobe subtraction!
        const pitchStable =
          st.presentFrames === 0 ||
          detected.meanProminence >= 5.0 ||
          Math.abs(detected.centsOffset - st.pendingCents) <= 18;

        if (!st.active && !pitchStable) {
          st.presentFrames = 1;
          st.pendingCents = detected.centsOffset;
        } else {
          st.presentFrames++;
          st.pendingCents = detected.centsOffset;
        }

        st.absentFrames = 0;
        const conf = Math.min(1, detected.salience / Math.max(this.minSalience * 4, 0.08));
        st.lastConfidence = conf;
        st.lastCentsOffset = detected.centsOffset;

        if (!st.active) {
          // Block 1-frame fastStrike on sub-octave neighbors or on upper harmonic neighbors that lack
          // rich independent upper harmonics (stops 1-frame hammer overtone ghosts while keeping crisp
          // simultaneous 4-note chords like C3+C4+E4+G4!).
          const hasSubOctaveNeighbor =
            pickedMidiSet.has(midi + 12) ||
            pickedMidiSet.has(midi + 24) ||
            (midi + 12 <= this.maxMidi && this.noteStates[midi + 12 - this.minMidi].active);
          const hasUpperHarmonicParent =
            pickedMidiSet.has(midi - 12) ||
            pickedMidiSet.has(midi - 19) ||
            pickedMidiSet.has(midi - 24) ||
            (midi - 12 >= this.minMidi && this.noteStates[midi - 12 - this.minMidi].active) ||
            (midi - 19 >= this.minMidi && this.noteStates[midi - 19 - this.minMidi].active);
          const richIndependent =
            detected.matchedHarmonics >= 3 &&
            detected.upperHarmonicEnergy >= detected.fundamentalEnergy * 0.35;
          const blockFastStrike =
            hasSubOctaveNeighbor || (hasUpperHarmonicParent && !richIndependent);

          const fastStrike =
            !blockFastStrike &&
            detected.salience > this.minSalience * 2.6 &&
            detected.matchedHarmonics >= 3 &&
            detected.meanProminence >= 2.6 &&
            frameAttackBoost > 1.35;
          // Guard against weak honky-tonk beating rebound right after a noteOff dropout:
          // if the exact same key just faded out <500ms ago, require strong fresh strike energy!
          const recentlyEnded = timeMs - st.lastNoteOffMs < 500;
          const isWeakBeatingRebound =
            recentlyEnded &&
            detected.salience < st.lastPeakEnergy * 0.62 &&
            fluxRatio < 1.25;

          if ((st.presentFrames >= this.onsetConfirmFrames || fastStrike) && !isWeakBeatingRebound) {
            st.active = true;
            st.onsetTimeMs = timeMs;
            st.lastOnsetMs = timeMs;
            st.inInitialAttack = true;
            st.hasDecayed = false;
            st.peakEnergy = detected.salience;
            st.minEnergySincePeak = detected.salience;
            st.peakFund = curFund;
            st.minFundSincePeak = curFund;
            st.peakUpperHarm = curUpper;
            st.minUpperHarmSincePeak = curUpper;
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
            if (detected.salience > st.peakEnergy) st.peakEnergy = detected.salience;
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

            const sinceLast = timeMs - st.lastOnsetMs;
            const fundRatio = st.minFundSincePeak > 0 ? curFund / st.minFundSincePeak : 1;
            const salienceRatio =
              st.minEnergySincePeak > 0 ? detected.salience / st.minEnergySincePeak : 1;
            const upperRatio =
              st.minUpperHarmSincePeak > 0 ? curUpper / st.minUpperHarmSincePeak : 1;

            // Adaptive noise-aware hammer re-attack gate (calibrated to measured 8192-pt FFT noiseFloorDb):
            // Quiet/living rooms (~-80 dB per-bin) stay at 0.0 (1.12 flux); noisy bars (-66..-63 dB)
            // engage 0.8-1.0 (1.30+ flux) so speech bursts + honky-tonk beating crests never re-trigger!
            const noisyBarFactor = Math.max(0, Math.min(1, (noiseFloorDb + 74) / 10));
            const reqFlux = 1.12 + noisyBarFactor * 0.19;
            const reqFundPeak = 0.56 + noisyBarFactor * 0.12;
            const hasHammerFlux =
              fluxRatio >= reqFlux && (frameAttackBoost >= 1.05 || upperRatio >= 1.25);
            const recoveredNearPeak = curFund >= st.peakFund * reqFundPeak;
            const isTrueReattack =
              st.hasDecayed &&
              recoveredNearPeak &&
              hasHammerFlux &&
              fundRatio >= 1.28 + noisyBarFactor * 0.10 &&
              salienceRatio >= 1.35 + noisyBarFactor * 0.10 &&
              curFund > st.prevFund * (1.12 + noisyBarFactor * 0.06) &&
              curFund - st.minFundSincePeak > this.minSalience * (0.75 + noisyBarFactor * 0.25);

            if (sinceLast >= this.minReattackMs && isTrueReattack) {
              st.lastOnsetMs = timeMs;
              st.onsetTimeMs = timeMs;
              st.inInitialAttack = true;
              st.hasDecayed = false;
              st.peakEnergy = detected.salience;
              st.minEnergySincePeak = detected.salience;
              st.peakFund = curFund;
              st.minFundSincePeak = curFund;
              st.peakUpperHarm = curUpper;
              st.minUpperHarmSincePeak = curUpper;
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

        st.prevEnergy = detected.salience;
        st.prevFund = curFund;
        st.prevUpperHarm = curUpper;
        st.smoothedEnergy = st.smoothedEnergy * 0.6 + detected.salience * 0.4;
      } else {
        st.presentFrames = 0;
        if (st.active) {
          const stillRinging = rawEnergy > Math.max(this.minSalience * 0.48, st.peakEnergy * 0.14);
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
            if (st.absentFrames >= this.releaseHoldFrames) {
              st.active = false;
              st.absentFrames = 0;
              st.lastNoteOffMs = timeMs;
              st.lastPeakEnergy = st.peakEnergy;
              st.inInitialAttack = false;
              st.hasDecayed = false;
              st.peakEnergy = 0;
              st.minEnergySincePeak = 0;
              st.peakFund = 0;
              st.minFundSincePeak = 0;
              st.peakUpperHarm = 0;
              st.minUpperHarmSincePeak = 0;
              events.push({
                type: 'noteOff',
                midi,
                name: midiToName(midi),
                timeMs,
                velocity: 0,
                confidence: st.lastConfidence,
                centsOffset: st.lastCentsOffset,
              });
            }
          }
        }
        st.prevEnergy = rawEnergy;
        st.prevFund = curFund;
        st.prevUpperHarm = curUpper;
        st.smoothedEnergy = st.smoothedEnergy * 0.7 + rawEnergy * 0.3;
      }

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

  private updateNoiseFloor(rms: number): void {
    const mag = this.magSpectrum;
    const floor = this.noiseFloor;

    if (!this.noiseInitialized) {
      const cap = 0.012;
      for (let b = 0; b < floor.length; b++) {
        const sample = Math.min(mag[b], cap);
        floor[b] = this.noiseFrameCount === 0 ? sample : floor[b] * 0.8 + sample * 0.2;
      }
      this.noiseFrameCount++;
      if (this.noiseFrameCount >= 4) {
        this.noiseInitialized = true;
      }
      return;
    }

    const fastDrop = 0.12;
    const slowRise = rms < 0.03 ? 0.010 : 0.002;
    for (let b = 0; b < floor.length; b++) {
      const m = mag[b];
      if (m < floor[b]) {
        floor[b] = floor[b] * (1 - fastDrop) + m * fastDrop;
      } else {
        floor[b] = floor[b] * (1 - slowRise) + Math.min(m, floor[b] * 2.5 + 0.002) * slowRise;
      }
    }
  }

  private expectedPartialGain(midi: number, k: number): number {
    let g = 1 / Math.pow(k, 1.05);
    if (midi < 48 && k === 1) g *= 0.72;
    if (midi < 48 && k === 2) g *= 1.15;
    return g;
  }

  private scoreCandidate(midi: number, spectrum: Float32Array, binHz: number): CandidateScore {
    const maxHarmonics = midi < 48 ? 7 : midi < 72 ? 6 : 4;
    const nyquistLimit = Math.min(this.sampleRate * 0.45, 7200);
    // Allow slightly wider detune search before auto-A4 locks (handles -32¢ bar pianos from note #1!)
    const activeDetuneCents = this.a4UpdateCount < 8 ? Math.max(this.detuneToleranceCents, 50) : this.detuneToleranceCents;
    const centFactor = Math.pow(2, activeDetuneCents / 1200) - 1;

    let weightedSum = 0;
    let weightTotal = 0;
    let oddEnergy = 0;
    let evenEnergy = 0;
    let matchedHarmonics = 0;
    let fundamentalEnergy = 0;
    let upperHarmonicEnergy = 0;
    let centsOffset = 0;
    let prominenceSum = 0;
    let prominenceCount = 0;
    const baseAmpEstimates: number[] = [];

    for (let k = 1; k <= maxHarmonics; k++) {
      const expectedHz = pianoPartialFreq(midi, k, this.estimatedA4Hz);
      if (expectedHz >= nyquistLimit) break;

      const centerBin = expectedHz / binHz;
      const halfSpanBins = Math.max(1, Math.min(5, Math.ceil((expectedHz * centFactor) / binHz)));
      const lo = Math.max(1, Math.floor(centerBin - halfSpanBins));
      const hi = Math.min(spectrum.length - 2, Math.ceil(centerBin + halfSpanBins));

      let bestBin = lo;
      let bestVal = 0;
      for (let b = lo; b <= hi; b++) {
        if (spectrum[b] > bestVal) {
          bestVal = spectrum[b];
          bestBin = b;
        }
      }

      const isPeak =
        bestVal > 0 &&
        bestVal >= spectrum[bestBin - 1] * 0.88 &&
        bestVal >= spectrum[bestBin + 1] * 0.88;

      let partialMag = 0;
      let measuredCents = 0;

      if (bestVal > 0) {
        const { refinedBin, peakMag } = parabolicPeakBin(spectrum, bestBin);
        const measuredHz = refinedBin * binHz;
        measuredCents = 1200 * Math.log2(measuredHz / expectedHz);
        // Clamp search gate strictly under ±49¢ so notes NEVER cross the ±50¢ semitone midpoint!
        const allowedCents = Math.min(48, activeDetuneCents + (k >= 3 ? 6 : 2));
        if (Math.abs(measuredCents) <= allowedCents) {
          partialMag = isPeak ? peakMag : bestVal * 0.45;
        } else if (Math.abs(measuredCents) <= 50 && isPeak) {
          partialMag = peakMag * 0.30;
        }
      }

      let weight = 1 / Math.pow(k, 0.65);
      if (midi < 48 && k === 1) weight *= 0.65;
      if (midi < 48 && (k === 2 || k === 3)) weight *= 1.15;

      weightedSum += partialMag * weight;
      weightTotal += weight;

      if (k === 1) {
        fundamentalEnergy = partialMag;
        if (partialMag > 0.002) {
          centsOffset = measuredCents;
        }
      } else if (k >= 2 && k <= 4) {
        upperHarmonicEnergy += partialMag * (k === 2 ? 0.55 : 0.85);
      }

      if (partialMag > 0.0025) {
        matchedHarmonics++;
        const shelf = Math.max(1e-4, this.localFloor[bestBin]);
        prominenceSum += this.magSpectrum[bestBin] / shelf;
        prominenceCount++;
      }

      if (k <= 5 && partialMag > 0) {
        const expectedRel = this.expectedPartialGain(midi, k);
        baseAmpEstimates.push(partialMag / expectedRel);
      }

      if (k % 2 === 1) {
        oddEnergy += partialMag * weight;
      } else {
        evenEnergy += partialMag * weight;
      }
    }

    if (weightTotal <= 0) {
      return {
        midi,
        salience: 0,
        fundamentalEnergy: 0,
        upperHarmonicEnergy: 0,
        oddHarmonicRatio: 0,
        matchedHarmonics: 0,
        centsOffset: 0,
        estimatedBaseAmp: 0,
        meanProminence: 0,
      };
    }

    let salience = weightedSum / weightTotal;
    const oddHarmonicRatio = oddEnergy / Math.max(1e-9, oddEnergy + evenEnergy);
    const meanProminence = prominenceCount > 0 ? prominenceSum / prominenceCount : 0;

    if (midi >= 48) {
      if (fundamentalEnergy < salience * 0.22) {
        salience *= 0.25;
      }
    } else {
      if (fundamentalEnergy < salience * 0.08) {
        salience *= 0.18;
      }
      if (oddHarmonicRatio < 0.34) {
        salience *= 0.35;
      }
    }

    if (matchedHarmonics >= 3) {
      salience *= 1.14;
    } else if (matchedHarmonics === 1 && midi < 84) {
      salience *= 0.42;
    }

    let estimatedBaseAmp = fundamentalEnergy;
    if (baseAmpEstimates.length >= 2) {
      baseAmpEstimates.sort((a, b) => a - b);
      const idx = Math.floor((baseAmpEstimates.length - 1) * 0.30);
      estimatedBaseAmp = baseAmpEstimates[idx];
    }

    return {
      midi,
      salience,
      fundamentalEnergy,
      upperHarmonicEnergy,
      oddHarmonicRatio,
      matchedHarmonics,
      centsOffset,
      estimatedBaseAmp,
      meanProminence,
    };
  }

  private subtractHarmonicTemplate(
    cand: CandidateScore,
    residual: Float32Array,
    binHz: number,
    strength: number,
  ): void {
    const midi = cand.midi;
    const maxHarmonics = midi < 48 ? 10 : 8;
    const nyquistLimit = Math.min(this.sampleRate * 0.45, 7200);
    const activeDetuneCents = this.a4UpdateCount < 8 ? Math.max(this.detuneToleranceCents, 50) : this.detuneToleranceCents;
    const centFactor = Math.pow(2, activeDetuneCents / 1200) - 1;

    for (let k = 1; k <= maxHarmonics; k++) {
      const expectedHz = pianoPartialFreq(midi, k, this.estimatedA4Hz);
      if (expectedHz >= nyquistLimit) break;

      const centerBin = expectedHz / binHz;
      // Widen search slightly on k>=3 so stretched bar-upright overtones (1.6x stiffness) are cleanly subtracted
      const kSpanMul = k >= 3 ? 1.45 : 1.0;
      const halfSpanBins = Math.max(1, Math.min(6, Math.ceil((expectedHz * centFactor * kSpanMul) / binHz)));
      const lo = Math.max(1, Math.floor(centerBin - halfSpanBins));
      const hi = Math.min(residual.length - 2, Math.ceil(centerBin + halfSpanBins));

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
          cand.estimatedBaseAmp * this.expectedPartialGain(midi, k) * capMul;
        subtractMag = Math.min(subtractMag, expectedPartialCap);
      }

      const isZeroPadded = this.fftSize > this.windowSize;
      const lobeWeights = isZeroPadded
        ? [0.18, 0.50, 0.85, 1.0, 0.85, 0.50, 0.18]
        : [0.22, 0.65, 1.0, 0.65, 0.22];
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
