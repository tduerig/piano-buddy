/**
 * Tier 1 Neural-Primary Polyphonic Note Decoder.
 *
 * Converts causal streaming probabilities `[frameProb, onsetProb, speechProb]` from
 * `NeuralPolyphonicHead` (remora-tier1-v2.0 Temporal GRU) directly into crisp, zero-lookahead
 * `noteOn` / `noteOff` events with exact CQT parabolic pitch refinement, 8-harmonic timbre
 * extraction, onset-conditioned re-articulation, and optional Instrument Lock verification.
 */

import { midiToFreq, midiToName } from '../../dsp/musicTheory';
import {
  CQT_BASE_MIDI,
  CQT_BINS_PER_SEMITONE,
  CQT_NUM_BINS,
  CqtAnalysisResult,
} from './logFreqCqt';
import {
  buildNeuralBinTables,
  NeuralBinTables,
  TIER1_MIN_MIDI,
  TIER1_NUM_PITCHES,
} from './neuralFeatures';
import { NeuralInferenceOutput } from './neuralPolyphonicHead';
import { harmonicCosineSimilarity } from './instrumentProfile';
import type {
  AcousticDebugCandidate,
  CqtVoiceNoteEvent,
  DetectedVoiceEvent,
  InstrumentLockProfile,
  VoiceFilterMode,
} from './types';

const CENTS_TO_RATIO = Math.LN2 / 1200;

export interface NeuralDecoderConfig {
  onsetThreshold?: number;
  frameConfirmThreshold?: number;
  softFrameThreshold?: number;
  restrikeOnsetThreshold?: number;
  restrikeDipThreshold?: number;
  restrikeMinIntervalMs?: number;
  releaseFrameThreshold?: number;
  releaseHoldFrames?: number;
  speechPitchVeto?: number;
  speechFrameVeto?: number;
}

interface PitchTrackState {
  active: boolean;
  lastOnsetMs: number;
  onsetDipSeen: boolean;
  prevOnsetProb: number;
  belowReleaseFrames: number;
  softConfirmFrames: number;
  lastVoice: DetectedVoiceEvent | null;
}

export class NeuralPrimaryDecoder {
  private readonly minMidi = TIER1_MIN_MIDI;
  private readonly numPitches = TIER1_NUM_PITCHES;
  private readonly tables: NeuralBinTables = buildNeuralBinTables();
  private readonly states: PitchTrackState[];
  private readonly midiFreqs: Float32Array;
  private readonly harmScratch = new Float32Array(8);

  private readonly localPeakFlag = new Uint8Array(TIER1_NUM_PITCHES);
  private readonly maxHarmFlux = new Float32Array(TIER1_NUM_PITCHES);
  private readonly pitchCents = new Float32Array(TIER1_NUM_PITCHES);
  private readonly pitchSnr = new Float32Array(TIER1_NUM_PITCHES);
  private readonly pitchFlux = new Float32Array(TIER1_NUM_PITCHES);

  // Tunable operating thresholds (validated against real Casio + FluidSynth + bar chatter + chord suites)
  public onsetThreshold: number;
  public frameConfirmThreshold: number;
  public softFrameThreshold: number;
  public restrikeOnsetThreshold: number;
  public restrikeDipThreshold: number;
  public restrikeMinIntervalMs: number;
  public releaseFrameThreshold: number;
  public releaseHoldFrames: number;
  public speechPitchVeto: number;
  public speechFrameVeto: number;

  constructor(config?: NeuralDecoderConfig) {
    this.onsetThreshold = config?.onsetThreshold ?? 0.56;
    this.frameConfirmThreshold = config?.frameConfirmThreshold ?? 0.44;
    this.softFrameThreshold = config?.softFrameThreshold ?? 0.96;
    this.restrikeOnsetThreshold = config?.restrikeOnsetThreshold ?? 0.64;
    this.restrikeDipThreshold = config?.restrikeDipThreshold ?? 0.22;
    this.restrikeMinIntervalMs = config?.restrikeMinIntervalMs ?? 115;
    this.releaseFrameThreshold = config?.releaseFrameThreshold ?? 0.22;
    this.releaseHoldFrames = config?.releaseHoldFrames ?? 3;
    this.speechPitchVeto = config?.speechPitchVeto ?? 0.32;
    this.speechFrameVeto = config?.speechFrameVeto ?? 0.68;

    this.midiFreqs = new Float32Array(this.numPitches);
    this.states = [];
    for (let p = 0; p < this.numPitches; p++) {
      this.midiFreqs[p] = midiToFreq(this.minMidi + p, 440);
      this.states.push({
        active: false,
        lastOnsetMs: -1e9,
        onsetDipSeen: true,
        prevOnsetProb: 0,
        belowReleaseFrames: 0,
        softConfirmFrames: 0,
        lastVoice: null,
      });
    }
  }

  public reset(): void {
    for (let p = 0; p < this.numPitches; p++) {
      const st = this.states[p];
      st.active = false;
      st.lastOnsetMs = -1e9;
      st.onsetDipSeen = true;
      st.prevOnsetProb = 0;
      st.belowReleaseFrames = 0;
      st.softConfirmFrames = 0;
      st.lastVoice = null;
    }
  }

  public decodeFrame(
    cqt: CqtAnalysisResult,
    neuralOut: NeuralInferenceOutput,
    timeMs: number,
    opts: {
      voiceFilterMode: VoiceFilterMode;
      instrumentLock: InstrumentLockProfile | null;
      expectedMidiMask?: Uint8Array;
      minMidi?: number;
      maxMidi?: number;
    },
  ): {
    events: CqtVoiceNoteEvent[];
    activeNotes: number[];
    activeVoices: DetectedVoiceEvent[];
    debugCandidates: AcousticDebugCandidate[];
  } {
    const events: CqtVoiceNoteEvent[] = [];
    const activeNotes: number[] = [];
    const activeVoices: DetectedVoiceEvent[] = [];
    const debugCandidates: AcousticDebugCandidate[] = [];

    const frameProb = neuralOut.frameProb;
    const onsetProb = neuralOut.onsetProb;
    const speechProb = neuralOut.speechProb;
    const frameSpeech = neuralOut.frameSpeechProb;
    const isSilent = cqt.rmsDb < -70;
    const minMidi = opts.minMidi ?? this.minMidi;
    const maxMidi = opts.maxMidi ?? this.minMidi + this.numPitches - 1;
    const vf = opts.voiceFilterMode;
    const lock = opts.instrumentLock && opts.instrumentLock.locked ? opts.instrumentLock : null;

    // Frame-level speech check (only suppresses weak attacks; strong crisp piano onsets punch through!)
    const globalSpeechActive = vf !== 'off' && frameSpeech >= this.speechFrameVeto;
    const raw = cqt.raw;
    const fluxArr = cqt.fluxDb;

    // Pass 0 (Zero-GC acoustic pre-scan): check tonal local spectral peak, cents offset, and 1f0/2f0/3f0 flux
    // for every active or candidate pitch so cross-pitch NMS & overtone gating have exact physical context.
    for (let p = 0; p < this.numPitches; p++) {
      this.localPeakFlag[p] = 0;
      this.maxHarmFlux[p] = -10;
      this.pitchCents[p] = 0;
      this.pitchSnr[p] = -20;
      this.pitchFlux[p] = 0;

      if (isSilent) continue;
      if (!this.states[p].active && frameProb[p] < 0.25 && onsetProb[p] < 0.25) continue;

      const midi = this.minMidi + p;
      const c0 = (midi - CQT_BASE_MIDI) * CQT_BINS_PER_SEMITONE;
      if (c0 < 2 || c0 >= CQT_NUM_BINS - 2) continue;

      let bestB = c0;
      if (raw[c0 - 1] > raw[bestB]) bestB = c0 - 1;
      if (raw[c0 + 1] > raw[bestB]) bestB = c0 + 1;

      // Strict tonal peak check within +-1/3 semitone (c0-1..c0+1): rejects monotonic skirt / hammer-thump slopes!
      const isPeakAtBest = raw[bestB] > raw[bestB - 1] && raw[bestB] >= raw[bestB + 1];
      const isPeakAtCenter = raw[c0] > raw[c0 - 1] && raw[c0] >= raw[c0 + 1];
      this.localPeakFlag[p] = isPeakAtBest || isPeakAtCenter ? 1 : 0;

      const eps = 1e-8;
      const lLog = Math.log(raw[bestB - 1] + eps);
      const cLog = Math.log(raw[bestB] + eps);
      const rLog = Math.log(raw[bestB + 1] + eps);
      const denom = lLog - 2 * cLog + rLog;
      let delta = 0;
      if (denom < -1e-9) {
        delta = (0.5 * (lLog - rLog)) / denom;
        if (delta < -0.5) delta = -0.5;
        else if (delta > 0.5) delta = 0.5;
      }
      let cents = (bestB + delta - c0) * (100 / CQT_BINS_PER_SEMITONE);
      if (cents > 45) cents = 45;
      else if (cents < -45) cents = -45;

      this.pitchCents[p] = cents;
      this.pitchSnr[p] = cqt.snrDb[bestB];
      const f0Fl = fluxArr[bestB] ?? 0;
      this.pitchFlux[p] = f0Fl;

      // Track peak positive flux across 1f0, 2f0, 3f0 (distinguishes genuine hammer re-strikes from beating bounces!)
      let mFl = f0Fl;
      const hOff = p * 8;
      for (let h = 1; h < 3; h++) {
        const hb = this.tables.hBinTable[hOff + h];
        if (hb >= 1 && hb < CQT_NUM_BINS - 1) {
          const fl = Math.max(fluxArr[hb] ?? 0, fluxArr[hb - 1] ?? 0, fluxArr[hb + 1] ?? 0);
          if (fl > mFl) mFl = fl;
        }
      }
      this.maxHarmFlux[p] = mFl;
    }

    for (let p = 0; p < this.numPitches; p++) {
      const midi = this.minMidi + p;
      const st = this.states[p];
      if (midi < minMidi || midi > maxMidi) {
        if (st.active) {
          st.active = false;
          events.push({
            type: 'noteOff',
            midi,
            name: midiToName(midi),
            velocity: 0,
            centsOffset: 0,
            confidence: 0,
            timeMs,
          });
        }
        continue;
      }

      const fp = isSilent ? 0 : frameProb[p];
      const op = isSilent ? 0 : onsetProb[p];
      const sp = isSilent ? 0 : speechProb[p];
      const isExpected = opts.expectedMidiMask ? opts.expectedMidiMask[p] === 1 : false;

      if (st.active && op < this.restrikeDipThreshold) {
        st.onsetDipSeen = true;
      }

      const strictBump = vf === 'strict' ? 0.08 : 0;
      const expectedRelax = isExpected ? -0.07 : 0;
      let effOnsetThresh = Math.max(0.28, this.onsetThreshold + strictBump + expectedRelax);
      let effFrameConfirm = Math.max(0.24, this.frameConfirmThreshold + expectedRelax * 0.5);
      const effSpeechVeto = vf === 'off' ? 0.99 : vf === 'strict' ? this.speechPitchVeto - 0.12 : this.speechPitchVeto;

      const hasPeak = this.localPeakFlag[p] === 1;
      const centsOffset = this.pitchCents[p];
      const snrDb = this.pitchSnr[p];
      const onsetFluxDb = this.pitchFlux[p];
      const harmFlux = this.maxHarmFlux[p];

      // 1. Cross-pitch semitone shoulder NMS (p-1 / p+1):
      // Kills spectral-skirt shoulders while preserving real close-2nd clusters that have crisp local peaks!
      const leftOp = p > 0 ? onsetProb[p - 1] : 0;
      const rightOp = p + 1 < this.numPitches ? onsetProb[p + 1] : 0;
      const leftStrong = p > 0 ? Math.max(leftOp, frameProb[p - 1]) : 0;
      const rightStrong = p + 1 < this.numPitches ? Math.max(rightOp, frameProb[p + 1]) : 0;
      const myStrong = Math.max(op, fp);
      const strongAdjNeighbor =
        (leftOp >= 0.55 && leftStrong > myStrong + 0.14) ||
        (rightOp >= 0.55 && rightStrong > myStrong + 0.14);
      const isShoulderLeak =
        !isExpected &&
        ((op < 0.74 && ((leftOp > op + 0.22 && leftOp > 0.62) || (rightOp > op + 0.22 && rightOp > 0.62))) ||
          (strongAdjNeighbor && (!hasPeak || Math.abs(centsOffset) > 24)));

      // 2. Subharmonic & un-peaked broadband hammer-thump guard:
      // Real tonal notes (even weak-f0 F3 or quiet Casio notes) form a local CQT peak within +-33 cents;
      // subharmonic ghosts (p-12) and low broadband hammer-thump skirts are monotonic slopes (!hasPeak).
      const octUpActiveOrOnset =
        p + 12 < this.numPitches &&
        (this.states[p + 12].active || onsetProb[p + 12] >= 0.45 || frameProb[p + 12] >= 0.55);
      const fifthUpActiveOrOnset =
        p + 7 < this.numPitches &&
        (this.states[p + 7].active || onsetProb[p + 7] >= 0.55 || frameProb[p + 7] >= 0.65);
      const isSubharmonicGhost =
        !isExpected &&
        !hasPeak &&
        (octUpActiveOrOnset || (fifthUpActiveOrOnset && midi < 56 && op < 0.85));
      const isUnpeakedThump =
        !isExpected &&
        !hasPeak &&
        Math.abs(centsOffset) >= 30 &&
        (midi < 56 ? op < 0.90 : op < 0.84);

      // 3. Simultaneous +12 (2f0) & +19 (3f0) overtone-onset gate:
      // When a lower note is simultaneously onsetting or freshly struck (<65ms), require stronger neural
      // certainty on its 2f0/3f0 overtone (genuine two-hand octaves score op>=0.82, ghosts score 0.56..0.78).
      if (!isExpected && p >= 12) {
        const l12 = p - 12;
        const lowerOctSimultaneous =
          onsetProb[l12] >= 0.45 ||
          (this.states[l12].active && timeMs - this.states[l12].lastOnsetMs <= 65) ||
          (frameProb[l12] >= 0.52 && onsetProb[l12] >= 0.25);
        if (lowerOctSimultaneous) {
          effOnsetThresh = Math.min(0.82, effOnsetThresh + 0.18);
          effFrameConfirm = Math.max(effFrameConfirm, 0.56);
        }
      }
      if (!isExpected && p >= 19) {
        const l19 = p - 19;
        const lower12thSimultaneous =
          onsetProb[l19] >= 0.55 ||
          (this.states[l19].active && timeMs - this.states[l19].lastOnsetMs <= 50);
        if (lower12thSimultaneous) {
          effOnsetThresh = Math.min(0.80, effOnsetThresh + 0.10);
        }
      }

      const blockedBySpeech =
        vf !== 'off' &&
        (sp >= effSpeechVeto ||
          (globalSpeechActive && (op < 0.62 || sp >= 0.28)));

      let voice: DetectedVoiceEvent | null = null;
      let timbreSim = 1.0;
      const freqHz = this.midiFreqs[p] * (1 + centsOffset * CENTS_TO_RATIO);

      const wantInspect = st.active || fp >= 0.30 || op >= 0.30;
      if (wantInspect && !isSilent) {
        const c0 = (midi - CQT_BASE_MIDI) * CQT_BINS_PER_SEMITONE;
        if (c0 >= 1 && c0 < CQT_NUM_BINS - 1) {
          const hOff = p * 8;
          let maxH = 1e-7;
          for (let h = 0; h < 8; h++) {
            const hb = this.tables.hBinTable[hOff + h];
            const hv = hb >= 0 ? raw[hb] : 0;
            this.harmScratch[h] = hv;
            if (hv > maxH) maxH = hv;
          }
          const invH = 1 / maxH;
          for (let h = 0; h < 8; h++) {
            this.harmScratch[h] *= invH;
          }
          const profile: [number, number, number, number, number, number, number, number] = [
            Math.round(this.harmScratch[0] * 1000) * 0.001,
            Math.round(this.harmScratch[1] * 1000) * 0.001,
            Math.round(this.harmScratch[2] * 1000) * 0.001,
            Math.round(this.harmScratch[3] * 1000) * 0.001,
            Math.round(this.harmScratch[4] * 1000) * 0.001,
            Math.round(this.harmScratch[5] * 1000) * 0.001,
            Math.round(this.harmScratch[6] * 1000) * 0.001,
            Math.round(this.harmScratch[7] * 1000) * 0.001,
          ];

          if (lock) {
            const refTmpl = midi <= 59 ? lock.bassHarmonics : lock.trebleHarmonics;
            timbreSim = harmonicCosineSimilarity(this.harmScratch, refTmpl, 6);
          }

          voice = {
            midi,
            freqHz,
            confidence: Math.max(fp, op),
            onsetFluxDb,
            harmonicProfile: profile,
            instrumentTrackId: 'track-0',
            salience: op,
            snrDb,
          };
        }
      }

      const blockedByLock =
        lock !== null &&
        vf !== 'off' &&
        ((vf === 'strict' && timbreSim < 0.62 && op < 0.78) ||
          (vf === 'auto' && timbreSim < 0.48 && sp >= 0.18 && op < 0.72));

      const blockedByPeakOrHarm = isShoulderLeak || isSubharmonicGhost || isUnpeakedThump;

      if (!st.active) {
        const crispOnset =
          !isSilent &&
          !blockedByPeakOrHarm &&
          !blockedBySpeech &&
          !blockedByLock &&
          op >= effOnsetThresh &&
          fp >= effFrameConfirm &&
          timeMs - st.lastOnsetMs >= this.restrikeMinIntervalMs;

        if (!isSilent && !blockedByPeakOrHarm && !blockedBySpeech && !blockedByLock && fp >= this.softFrameThreshold && op >= 0.16 && sp < 0.22 && hasPeak) {
          st.softConfirmFrames++;
        } else {
          st.softConfirmFrames = 0;
        }
        const softOnset =
          st.softConfirmFrames >= 2 &&
          timeMs - st.lastOnsetMs >= 160;

        if (crispOnset || softOnset) {
          st.active = true;
          st.lastOnsetMs = timeMs;
          st.onsetDipSeen = false;
          st.belowReleaseFrames = 0;
          st.softConfirmFrames = 0;
          st.lastVoice = voice;
          events.push({
            type: 'noteOn',
            midi,
            name: midiToName(midi),
            velocity: Math.min(1, Math.max(0.2, Math.max(op, fp))),
            centsOffset,
            confidence: Math.max(op, fp),
            timeMs,
            voice: voice ?? undefined,
          });
          if (debugCandidates.length < 16) {
            debugCandidates.push({
              midi,
              name: midiToName(midi),
              freqHz,
              snrDb,
              salience: op,
              onsetFluxDb,
              accepted: true,
              reason: crispOnset ? `tier1-onset(${op.toFixed(2)},f=${fp.toFixed(2)})` : `tier1-soft(f=${fp.toFixed(2)})`,
            });
          }
        } else if ((op >= 0.30 || fp >= 0.45) && debugCandidates.length < 16) {
          debugCandidates.push({
            midi,
            name: midiToName(midi),
            freqHz,
            snrDb,
            salience: op,
            onsetFluxDb,
            accepted: false,
            reason: blockedBySpeech
              ? `tier1-speech(sp=${sp.toFixed(2)},g=${frameSpeech.toFixed(2)})`
              : blockedByLock
                ? `tier1-lock(sim=${timbreSim.toFixed(2)})`
                : isSubharmonicGhost
                  ? 'tier1-subharm-nonpeak'
                  : isUnpeakedThump
                    ? 'tier1-unpeaked-thump'
                    : isShoulderLeak
                      ? 'tier1-shoulder-nms'
                      : `tier1-wait(o=${op.toFixed(2)},f=${fp.toFixed(2)})`,
          });
        }
      } else {
        // Already active: check for fast re-articulation OR note release.
        // Require positive harmonic attack flux (or global onset spike) so decaying-tail acoustic beating never bounces!
        const hasFreshAttackFlux = harmFlux >= 0.8 || cqt.globalFluxRatio >= 1.28;
        const canRestrike =
          !isSilent &&
          !blockedByPeakOrHarm &&
          !blockedBySpeech &&
          !blockedByLock &&
          st.onsetDipSeen &&
          hasFreshAttackFlux &&
          timeMs - st.lastOnsetMs >= this.restrikeMinIntervalMs &&
          op >= Math.max(0.42, this.restrikeOnsetThreshold + expectedRelax) &&
          fp >= effFrameConfirm &&
          op >= st.prevOnsetProb - 0.04;

        if (canRestrike) {
          events.push({
            type: 'noteOff',
            midi,
            name: midiToName(midi),
            velocity: 0,
            centsOffset,
            confidence: fp,
            timeMs,
          });
          events.push({
            type: 'noteOn',
            midi,
            name: midiToName(midi),
            velocity: Math.min(1, Math.max(0.2, Math.max(op, fp))),
            centsOffset,
            confidence: Math.max(op, fp),
            timeMs,
            voice: voice ?? undefined,
          });
          st.lastOnsetMs = timeMs;
          st.onsetDipSeen = false;
          st.belowReleaseFrames = 0;
          st.lastVoice = voice;
        } else {
          // Check release hysteresis
          if (fp < this.releaseFrameThreshold || isSilent) {
            st.belowReleaseFrames++;
          } else {
            st.belowReleaseFrames = 0;
            if (voice) st.lastVoice = voice;
          }
          const neededHold = fp < 0.10 || isSilent ? Math.max(1, this.releaseHoldFrames - 1) : this.releaseHoldFrames;
          if (st.belowReleaseFrames >= neededHold) {
            st.active = false;
            st.onsetDipSeen = true;
            st.belowReleaseFrames = 0;
            events.push({
              type: 'noteOff',
              midi,
              name: midiToName(midi),
              velocity: 0,
              centsOffset,
              confidence: fp,
              timeMs,
            });
          }
        }
      }

      st.prevOnsetProb = op;
      if (st.active) {
        activeNotes.push(midi);
        if (st.lastVoice) activeVoices.push(st.lastVoice);
      }
    }

    return { events, activeNotes, activeVoices, debugCandidates };
  }
}
