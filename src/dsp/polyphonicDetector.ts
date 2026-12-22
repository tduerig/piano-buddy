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
}

export interface PolyphonicDetectorConfig {
  sampleRate: number;
  fftSize?: number; // default 4096 (~42ms latency @ 48kHz)
  hopSize?: number; // default 1024 (~21ms hop @ 48kHz)
  minMidi?: number; // default 36 (C2)
  maxMidi?: number; // default 96 (C7)
  maxPolyphony?: number; // default 6 simultaneous piano notes
  /** Minimum absolute salience threshold above noise floor */
  minSalience?: number;
  /** Minimum SNR ratio over adaptive noise floor */
  minSnrRatio?: number;
  /** Ratio of secondary chord note salience relative to loudest note in frame */
  polyphonyRelativeFloor?: number;
  /** Consecutive frames required to confirm a new note onset (reduces noise spikes) */
  onsetConfirmFrames?: number;
  /** Frames a note must stay absent before emitting noteOff */
  releaseHoldFrames?: number;
  /** Minimum ms between repeated attacks of the exact same key */
  minReattackMs?: number;
  /** Multiplicative energy jump from decayed valley to trigger a repeated-note onset */
  reattackEnergyRatio?: number;
  /** Max semitone/cent detune tolerance for old acoustic pianos (in cents) */
  detuneToleranceCents?: number;
  /** Reference tuning (Hz) */
  a4Hz?: number;
}

interface NoteTrackerState {
  active: boolean;
  presentFrames: number;
  absentFrames: number;
  onsetTimeMs: number;
  lastOnsetMs: number;
  smoothedEnergy: number;
  prevEnergy: number;
  prevFund: number;
  peakFund: number;
  minFundSincePeak: number;
  /** True while note energy is still climbing to its initial hammer attack peak */
  inInitialAttack: boolean;
  /** True once energy has meaningfully dipped below initial peak (eligible for re-attack) */
  hasDecayed: boolean;
  minEnergySincePeak: number;
  peakEnergy: number;
  lastConfidence: number;
  lastCentsOffset: number;
}

interface CandidateScore {
  midi: number;
  salience: number;
  fundamentalEnergy: number;
  oddHarmonicRatio: number;
  matchedHarmonics: number;
  centsOffset: number;
  /** Robust estimate of note's base partial amplitude (used for bounded harmonic subtraction) */
  estimatedBaseAmp: number;
}

/**
 * Polyphonic Acoustic Piano Audio-to-MIDI Detector.
 *
 * Key properties designed for real acoustic pianos on iPad/Android/Web:
 * 1. Explicit true hardware sample rate (44.1kHz / 48kHz / 96kHz — never hardcoded).
 * 2. 4096-sample Hann window zero-padded to 8192-point FFT (~42ms latency + 5.86 Hz/bin resolution)
 *    with parabolic interpolation and strict cent-window gating so adjacent bass keys never bleed.
 * 3. Piano-inharmonicity-aware harmonic comb scoring with ENVELOPE-BOUNDED iterative
 *    spectral subtraction — cleanly detects simultaneous octaves (C3+C4), fifths/twelfths
 *    (C3+G4), and 4-note chords without wiping out upper notes or creating ghost harmonics.
 * 4. Odd-vs-even harmonic balance guard to suppress sub-octave hallucinations.
 * 5. Adaptive per-bin noise floor tracking so rooms with HVAC / chatter auto-calibrate.
 * 6. Fundamental-energy-gated re-attack onset detection so repeated identical notes (C4 -> C4)
 *    fire cleanly even under sustain pedal, without triggering false re-attacks on lower bass notes.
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
  private prevFrameRms = 0;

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
    this.minSalience = config.minSalience ?? 0.014;
    this.minSnrRatio = config.minSnrRatio ?? 3.8;
    this.polyphonyRelativeFloor = config.polyphonyRelativeFloor ?? 0.21;
    this.onsetConfirmFrames = config.onsetConfirmFrames ?? 2;
    this.releaseHoldFrames = config.releaseHoldFrames ?? 4;
    this.minReattackMs = config.minReattackMs ?? 175;
    this.reattackEnergyRatio = config.reattackEnergyRatio ?? 1.45;
    this.detuneToleranceCents = config.detuneToleranceCents ?? 42;
    this.estimatedA4Hz = config.a4Hz ?? 440;

    this.fft = new RealFFT(this.fftSize, this.windowSize);
    this.ringBuffer = new Float32Array(this.windowSize);
    this.frameBuffer = new Float32Array(this.windowSize);
    this.magSpectrum = new Float32Array(this.fft.halfSize);
    this.residualSpectrum = new Float32Array(this.fft.halfSize);
    this.noiseFloor = new Float32Array(this.fft.halfSize);
    this.noteEnergies = new Float32Array(this.numNotes);

    this.noteStates = Array.from({ length: this.numNotes }, () => ({
      active: false,
      presentFrames: 0,
      absentFrames: 0,
      onsetTimeMs: 0,
      lastOnsetMs: -1000,
      smoothedEnergy: 0,
      prevEnergy: 0,
      prevFund: 0,
      peakFund: 0,
      minFundSincePeak: 0,
      inInitialAttack: false,
      hasDecayed: false,
      minEnergySincePeak: 0,
      peakEnergy: 0,
      lastConfidence: 0,
      lastCentsOffset: 0,
    }));
  }

  public reset(): void {
    this.ringBuffer.fill(0);
    this.noiseFloor.fill(0);
    this.noteEnergies.fill(0);
    this.ringWritePos = 0;
    this.samplesSinceLastHop = 0;
    this.totalSamplesProcessed = 0;
    this.noiseInitialized = false;
    this.noiseFrameCount = 0;
    this.prevFrameRms = 0;
    for (const s of this.noteStates) {
      s.active = false;
      s.presentFrames = 0;
      s.absentFrames = 0;
      s.onsetTimeMs = 0;
      s.lastOnsetMs = -1000;
      s.smoothedEnergy = 0;
      s.prevEnergy = 0;
      s.prevFund = 0;
      s.peakFund = 0;
      s.minFundSincePeak = 0;
      s.inInitialAttack = false;
      s.hasDecayed = false;
      s.minEnergySincePeak = 0;
      s.peakEnergy = 0;
      s.lastConfidence = 0;
      s.lastCentsOffset = 0;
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

    // Unwrap ring buffer chronologically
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

    // Measure recent hop RMS (last hopSize*2 samples) for responsive attack/silence gating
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
      Math.floor((midiToFreq(this.minMidi, this.estimatedA4Hz) * 0.9) / binHz),
    );
    const maxFreqBin = Math.min(this.fft.halfSize - 2, Math.ceil(6500 / binHz));

    let avgNoiseBin = 0;
    for (let b = minFreqBin; b <= maxFreqBin; b++) {
      avgNoiseBin += this.noiseFloor[b];
    }
    avgNoiseBin /= Math.max(1, maxFreqBin - minFreqBin + 1);
    const noiseFloorDb = 20 * Math.log10(Math.max(avgNoiseBin, 1e-6));

    // Soft spectral noise subtraction
    const mag = this.magSpectrum;
    const res = this.residualSpectrum;
    const floor = this.noiseFloor;
    for (let b = 0; b < res.length; b++) {
      const cleaned = mag[b] - floor[b] * 1.5;
      res[b] = cleaned > 0 ? cleaned : 0;
    }

    // Snapshot raw note salience for UI visualizers & sustain tracking
    const rawNoteSalience = new Float32Array(this.numNotes);
    const rawNoteFund = new Float32Array(this.numNotes);
    for (let idx = 0; idx < this.numNotes; idx++) {
      const c = this.scoreCandidate(this.minMidi + idx, res, binHz);
      rawNoteSalience[idx] = c.salience;
      rawNoteFund[idx] = c.fundamentalEnergy;
    }

    // Iterative envelope-bounded harmonic-subtraction extraction
    const pickedCandidates: CandidateScore[] = [];
    const pickedMidiSet = new Set<number>();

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

        // Sub-octave ghost check: if nearly all energy is in even harmonics (2,4,6),
        // prefer the octave above (midi+12) before accepting.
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

        if (iter === 0) {
          strongestSalience = best.salience;
        } else {
          if (best.salience < strongestSalience * this.polyphonyRelativeFloor) {
            break;
          }
          // Reject immediate ±1 semitone spectral leakage skirts next to a loud picked note
          const isAdjacentSkirt =
            (pickedMidiSet.has(best.midi - 1) || pickedMidiSet.has(best.midi + 1)) &&
            best.salience < strongestSalience * 0.50;
          if (isAdjacentSkirt) {
            this.subtractHarmonicTemplate(best, res, binHz, 0.5);
            continue;
          }
          // Reject weak 2-octave / high-harmonic residue above an already-picked bass note
          const isHighHarmonicGhost =
            (pickedMidiSet.has(best.midi - 24) || pickedMidiSet.has(best.midi - 28)) &&
            best.salience < strongestSalience * 0.42;
          if (isHighHarmonicGhost) {
            this.subtractHarmonicTemplate(best, res, binHz, 0.65);
            continue;
          }
        }

        pickedCandidates.push(best);
        pickedMidiSet.add(best.midi);

        // Envelope-bounded subtraction removes `best`'s own harmonic series while preserving
        // simultaneous octaves (m+12) and twelfths (m+19) that exceed `best`'s natural overtone curve!
        this.subtractHarmonicTemplate(best, res, binHz, 0.90);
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
    const frameAttackBoost = this.prevFrameRms > 1e-5 ? rms / this.prevFrameRms : 1.0;

    for (let idx = 0; idx < this.numNotes; idx++) {
      const midi = this.minMidi + idx;
      const st = this.noteStates[idx];
      const detected = pickedMap.get(midi);
      const rawEnergy = rawNoteSalience[idx];
      const curFund = detected ? detected.fundamentalEnergy : rawNoteFund[idx];

      if (detected) {
        st.presentFrames++;
        st.absentFrames = 0;
        const conf = Math.min(1, detected.salience / Math.max(this.minSalience * 4, 0.08));
        st.lastConfidence = conf;
        st.lastCentsOffset = detected.centsOffset;

        if (!st.active) {
          const fastStrike =
            detected.salience > this.minSalience * 2.4 &&
            detected.matchedHarmonics >= 2 &&
            frameAttackBoost > 1.3;
          if (st.presentFrames >= this.onsetConfirmFrames || fastStrike) {
            st.active = true;
            st.onsetTimeMs = timeMs;
            st.lastOnsetMs = timeMs;
            st.inInitialAttack = true;
            st.hasDecayed = false;
            st.peakEnergy = detected.salience;
            st.minEnergySincePeak = detected.salience;
            st.peakFund = curFund;
            st.minFundSincePeak = curFund;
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
          // Gently auto-adapt reference A4 tuning for old slightly flat/sharp acoustic pianos
          if (
            pickedCandidates.length <= 2 &&
            conf > 0.65 &&
            Math.abs(detected.centsOffset) <= 35 &&
            midi >= 48 &&
            midi <= 79
          ) {
            const targetA4 = this.estimatedA4Hz * Math.pow(2, detected.centsOffset / 1200);
            const clampedA4 = Math.max(428, Math.min(452, targetA4));
            this.estimatedA4Hz = this.estimatedA4Hz * 0.96 + clampedA4 * 0.04;
          }

          // Track FUNDAMENTAL attack crest -> decay valley -> true repeated-key re-attack!
          // Gating on fundamentalEnergy prevents a re-struck upper octave (e.g. C4) from
          // falsely re-triggering a sustaining bass note (C3) via C3's 2nd harmonic!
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
            }
            st.minEnergySincePeak = Math.min(st.peakEnergy, detected.salience);
          } else {
            if (curFund < st.minFundSincePeak) {
              st.minFundSincePeak = curFund;
            }
            if (detected.salience < st.minEnergySincePeak) {
              st.minEnergySincePeak = detected.salience;
            }
            if (st.minFundSincePeak < st.peakFund * 0.88) {
              st.hasDecayed = true;
            }

            const sinceLast = timeMs - st.lastOnsetMs;
            const fundJumped =
              st.hasDecayed &&
              st.minFundSincePeak > 0 &&
              st.minEnergySincePeak > 0 &&
              curFund / st.minFundSincePeak >= 1.26 &&
              detected.salience / st.minEnergySincePeak >= 1.35 &&
              curFund > st.prevFund * 1.12 &&
              curFund - st.minFundSincePeak > this.minSalience * 0.7;

            if (sinceLast >= this.minReattackMs && fundJumped) {
              st.lastOnsetMs = timeMs;
              st.onsetTimeMs = timeMs;
              st.inInitialAttack = true;
              st.hasDecayed = false;
              st.peakEnergy = detected.salience;
              st.minEnergySincePeak = detected.salience;
              st.peakFund = curFund;
              st.minFundSincePeak = curFund;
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
        st.smoothedEnergy = st.smoothedEnergy * 0.6 + detected.salience * 0.4;
      } else {
        st.presentFrames = 0;
        if (st.active) {
          const stillRinging = rawEnergy > Math.max(this.minSalience * 0.65, st.peakEnergy * 0.18);
          if (stillRinging) {
            st.absentFrames = Math.max(0, st.absentFrames - 1);
            st.inInitialAttack = false;
            if (curFund < st.minFundSincePeak) {
              st.minFundSincePeak = curFund;
              if (st.minFundSincePeak < st.peakFund * 0.80) {
                st.hasDecayed = true;
              }
            }
            if (rawEnergy < st.minEnergySincePeak) {
              st.minEnergySincePeak = rawEnergy;
            }
          } else {
            st.absentFrames++;
            if (st.absentFrames >= this.releaseHoldFrames) {
              st.active = false;
              st.absentFrames = 0;
              st.inInitialAttack = false;
              st.hasDecayed = false;
              st.peakEnergy = 0;
              st.minEnergySincePeak = 0;
              st.peakFund = 0;
              st.minFundSincePeak = 0;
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
    };
  }

  private updateNoiseFloor(rms: number): void {
    const mag = this.magSpectrum;
    const floor = this.noiseFloor;

    if (!this.noiseInitialized) {
      const cap = 0.008;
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
    const slowRise = rms < 0.025 ? 0.008 : 0.0015;
    for (let b = 0; b < floor.length; b++) {
      const m = mag[b];
      if (m < floor[b]) {
        floor[b] = floor[b] * (1 - fastDrop) + m * fastDrop;
      } else {
        floor[b] = floor[b] * (1 - slowRise) + Math.min(m, floor[b] * 2.5 + 0.002) * slowRise;
      }
    }
  }

  /**
   * Expected relative amplitude of piano harmonic k (normalized to k=1 -> 1.0).
   */
  private expectedPartialGain(midi: number, k: number): number {
    let g = 1 / Math.pow(k, 1.05);
    if (midi < 48 && k === 1) g *= 0.72;
    if (midi < 48 && k === 2) g *= 1.15;
    return g;
  }

  private scoreCandidate(midi: number, spectrum: Float32Array, binHz: number): CandidateScore {
    const maxHarmonics = midi < 48 ? 7 : midi < 72 ? 6 : 4;
    const nyquistLimit = Math.min(this.sampleRate * 0.45, 7200);
    const centFactor = Math.pow(2, this.detuneToleranceCents / 1200) - 1;

    let weightedSum = 0;
    let weightTotal = 0;
    let oddEnergy = 0;
    let evenEnergy = 0;
    let matchedHarmonics = 0;
    let fundamentalEnergy = 0;
    let centsOffset = 0;
    const baseAmpEstimates: number[] = [];

    for (let k = 1; k <= maxHarmonics; k++) {
      const expectedHz = pianoPartialFreq(midi, k, this.estimatedA4Hz);
      if (expectedHz >= nyquistLimit) break;

      const centerBin = expectedHz / binHz;
      const halfSpanBins = Math.max(1, Math.min(4, Math.ceil((expectedHz * centFactor) / binHz)));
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
        bestVal >= spectrum[bestBin - 1] * 0.90 &&
        bestVal >= spectrum[bestBin + 1] * 0.90;

      let partialMag = 0;
      let measuredCents = 0;

      if (bestVal > 0) {
        const { refinedBin, peakMag } = parabolicPeakBin(spectrum, bestBin);
        const measuredHz = refinedBin * binHz;
        measuredCents = 1200 * Math.log2(measuredHz / expectedHz);
        // Strict cent-window gate: prevents adjacent bass keys (e.g. C3 -> B2 or C#3)
        // from stealing each other's spectral bins!
        const allowedCents = this.detuneToleranceCents + (k >= 3 ? 12 : 4);
        if (Math.abs(measuredCents) <= allowedCents) {
          partialMag = isPeak ? peakMag : bestVal * 0.45;
        } else if (Math.abs(measuredCents) <= allowedCents * 1.25 && isPeak) {
          partialMag = peakMag * 0.35;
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
      }

      if (partialMag > 0.0025) {
        matchedHarmonics++;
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
        oddHarmonicRatio: 0,
        matchedHarmonics: 0,
        centsOffset: 0,
        estimatedBaseAmp: 0,
      };
    }

    let salience = weightedSum / weightTotal;
    const oddHarmonicRatio = oddEnergy / Math.max(1e-9, oddEnergy + evenEnergy);

    // Require clear fundamental presence (blocks sub-octave bass hallucinations like B2 from B3!)
    if (midi >= 48) {
      if (fundamentalEnergy < salience * 0.22) {
        salience *= 0.25;
      }
    } else {
      // Bass notes (< C3) can have rolled-off fundamentals on tablet mics, but NEVER near-zero!
      if (fundamentalEnergy < salience * 0.08) {
        salience *= 0.18;
      }
      // Sub-octave ghosts of chord notes have weak odd harmonics (k=1,3,5) compared to even (k=2,4,6)
      if (oddHarmonicRatio < 0.34) {
        salience *= 0.35;
      }
    }

    if (matchedHarmonics >= 3) {
      salience *= 1.12;
    } else if (matchedHarmonics === 1 && midi < 84) {
      salience *= 0.45;
    }

    // Robustly estimate this note's true base amplitude using the lower-median of partial estimates:
    // If another note overlaps harmonic k=2 (e.g. C3 + C4 played together), k=1,3,5 give C3's true
    // amplitude so we NEVER over-subtract C4!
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
      oddHarmonicRatio,
      matchedHarmonics,
      centsOffset,
      estimatedBaseAmp,
    };
  }

  /**
   * Envelope-bounded harmonic template subtraction:
   * - At k=1 (fundamental), subtracts up to `strength * peakVal` (removes the note's own fundamental).
   * - At k>=2 (overtones), caps subtraction at `estimatedBaseAmp * expectedPartialGain(k) * 0.92`
   *   so any simultaneous upper octave (C3+C4) or twelfth (C3+G4) retains its own energy!
   */
  private subtractHarmonicTemplate(
    cand: CandidateScore,
    residual: Float32Array,
    binHz: number,
    strength: number,
  ): void {
    const midi = cand.midi;
    const maxHarmonics = midi < 48 ? 10 : 8;
    const nyquistLimit = Math.min(this.sampleRate * 0.45, 7200);
    const centFactor = Math.pow(2, this.detuneToleranceCents / 1200) - 1;

    for (let k = 1; k <= maxHarmonics; k++) {
      const expectedHz = pianoPartialFreq(midi, k, this.estimatedA4Hz);
      if (expectedHz >= nyquistLimit) break;

      const centerBin = expectedHz / binHz;
      const halfSpanBins = Math.max(1, Math.min(3, Math.ceil((expectedHz * centFactor) / binHz)));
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
        const expectedPartialCap =
          cand.estimatedBaseAmp * this.expectedPartialGain(midi, k) * 1.02;
        subtractMag = Math.min(subtractMag, expectedPartialCap);
      }

      // Exact mainlobe profile for 2x zero-padded Hann window (W = fftSize / 2)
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
