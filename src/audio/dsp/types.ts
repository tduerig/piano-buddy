import { DetectedChord } from '../../dsp/musicTheory';
import {
  ActiveDetectedNote,
  DspFrameSnapshot,
  EchoGuardLevel,
  MidiNoteEvent,
} from '../../dsp/polyphonicDetector';

export type VoiceFilterMode = 'auto' | 'strict' | 'off';

/**
 * Snapshot of the learned instrument's acoustic fingerprint passed into
 * AcousticPolyphonicEngine to lock onto the player's instrument and reject nearby talking voices.
 */
export interface InstrumentLockProfile {
  /** True once >= 3 clean solo instrument notes have been learned */
  locked: boolean;
  /** Number of clean instrument samples backing this lock */
  sampleCount: number;
  /** Learned bass (<= B3) physical harmonic ratios (h1 = 1.0) */
  bassHarmonics: [number, number, number, number, number, number, number, number];
  /** Learned treble (>= C4) physical harmonic ratios (h1 = 1.0) */
  trebleHarmonics: [number, number, number, number, number, number, number, number];
  /** Learned attack ramp duration in seconds (~0.006s percussive piano vs ~0.035s wind) */
  attackSec: number;
  /** True when the locked instrument is percussive (piano, guitar, harp, Rhodes) */
  isPercussive: boolean;
  /** Learned concert A4 tuning in Hz */
  a4Hz: number;
  /** Typical clean-note salience EMA on this instrument */
  typicalSalience: number;
  /** Typical clean-note 1f0 SNR in dB */
  typicalSnrDb: number;
  /** Friendly instrument label */
  label: string;
}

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
  /** Harmonic salience at detection time (for instrument loudness lock) */
  salience?: number;
  /** 1f0 local SNR in dB at detection time */
  snrDb?: number;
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
  instrumentLocked?: boolean;
  voiceRejectedCount?: number;
  backendName?: string;
  nativeAccelerated?: boolean;
  neuralAssist?: boolean;
  neuralSpeechProb?: number;
  adapterSteps?: number;
  adapterEqMinDb?: number;
  adapterEqMaxDb?: number;
  candidates: AcousticDebugCandidate[];
}

export type AcousticDecoderMode = 'hybrid_heuristic' | 'neural_primary';

export interface CqtHarmonicConfig {
  sampleRate: number;
  /** Hop size in samples (default ~12-16ms: 512 @ 48kHz = 10.7ms, 768 @ 48kHz = 16ms) */
  hopSize?: number;
  minMidi?: number; // default 36 (C2)
  maxMidi?: number; // default 96 (C7)
  maxPolyphony?: number; // default 6
  a4Hz?: number; // default 440
  echoGuard?: EchoGuardLevel;
  voiceFilterMode?: VoiceFilterMode;
  /** Enable hybrid pitch-equivariant neural polyphonic head + linear input layer (default true) */
  neuralAssist?: boolean;
  /** Decoder architecture: 'hybrid_heuristic' (default) or 'neural_primary' (Tier 1 Causal GRU direct decoding) */
  decoderMode?: AcousticDecoderMode;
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
