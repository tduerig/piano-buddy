import { DetectedChord } from '../../dsp/musicTheory';
import {
  ActiveDetectedNote,
  DspFrameSnapshot,
  EchoGuardLevel,
  MidiNoteEvent,
} from '../../dsp/polyphonicDetector';

/**
 * Future multi-instrument voice event contract.
 * Carries an 8-harmonic normalized timbre vector (`harmonicProfile`) and track ID
 * so upcoming multi-instrument timbre clustering / track separation plugs straight in
 * without changing downstream UI or scoring consumers.
 */
export interface DetectedVoiceEvent {
  midi: number;
  freqHz: number;
  confidence: number; // 0..1
  onsetFluxDb: number;
  harmonicProfile: [number, number, number, number, number, number, number, number];
  instrumentTrackId: string;
}

export interface AcousticDebugCandidate {
  midi: number;
  name: string;
  freqHz: number;
  snrDb: number;
  salience: number;
  onsetFluxDb: number;
  accepted: boolean;
  suppressedByMidi?: number;
  reason: string;
}

export interface AcousticDebugFrame {
  timeMs: number;
  hopMs: number;
  rmsDb: number;
  noiseFloorDb: number;
  peakConfidence: number;
  candidates: AcousticDebugCandidate[];
}

export interface CqtHarmonicConfig {
  sampleRate: number;
  /** Hop size in samples (default ~12-16ms: 512 @ 48kHz = 10.7ms, 768 @ 48kHz = 16ms) */
  hopSize?: number;
  minMidi?: number; // default 36 (C2)
  maxMidi?: number; // default 96 (C7)
  maxPolyphony?: number; // default 6
  a4Hz?: number; // default 440
  echoGuard?: EchoGuardLevel;
  /** Default instrument track ID emitted on DetectedVoiceEvent */
  instrumentTrackId?: string;
}

export interface CqtFrameSnapshot extends DspFrameSnapshot {
  events: CqtVoiceNoteEvent[];
  voices: DetectedVoiceEvent[];
  debug: AcousticDebugFrame;
}

export interface CqtVoiceNoteEvent extends MidiNoteEvent {
  voice?: DetectedVoiceEvent;
}

export type { ActiveDetectedNote, DspFrameSnapshot, EchoGuardLevel, MidiNoteEvent };
