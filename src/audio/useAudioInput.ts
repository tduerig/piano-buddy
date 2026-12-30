import { useCallback, useEffect, useRef, useState } from 'react';
import { AppState, Platform, Share } from 'react-native';
import AsyncStorage from '@react-native-async-storage/async-storage';
import { AudioStudioModule } from '@siteed/audio-studio';
import { LegacyEventEmitter, type EventSubscription } from 'expo-modules-core';
import { DetectedChord, identifyChord, midiToName } from '../dsp/musicTheory';
import {
  AcousticDebugFrame,
  AcousticDecoderMode,
  AcousticPolyphonicEngine,
  BackgroundAutoGainController,
  CqtFrameSnapshot,
  DEFAULT_CLASSIC_PIANO_SYNTH,
  EchoGuardLevel,
  InstrumentProfileLearner,
  LearnedInstrumentProfile,
  LinearInputAdapterSnapshot,
  MidiNoteEvent,
  NeuralAdapterTelemetry,
  PRETRAINED_NEURAL_WEIGHTS,
  QaClipExportOutcome,
  QaSessionRecorder,
  VoiceFilterMode,
  createDefaultInstrumentProfile,
} from './dsp';
import {
  AcousticEnvironmentPreset,
  renderAcousticPianoAudio,
  songToSimEvents,
} from '../sim/acousticPianoSim';
import { SheetSong } from '../songs/types';
import { webPianoSynth } from './pianoSynth';
import {
  MidiSustainState,
  NativeMidiDiagnostics,
  addNativeMidiDevicesListener,
  addNativeMidiMessageListener,
  getConnectedMidiDevices,
  getNativeMidiDiagnostics,
  isNativePianoMidiAvailable,
  rescanNativeMidiDevices,
  startNativeMidiListening,
  stopNativeMidiListening,
} from '../../modules/piano-midi';
import { NativeDspBackendInfo, getNativeDspBackendInfo } from '../../modules/piano-dsp';

export type InputSourceMode = 'idle' | 'mic' | 'sim' | 'midi' | 'dual';
export type InputPreference = 'mic' | 'midi' | 'dual';

const STORAGE_KEY_AUDIO_CAL = 'piano_remora_audio_cal_v2';
const STORAGE_KEY_INSTRUMENT_PROFILE = 'piano_remora_instrument_profile_v1';
const STORAGE_KEY_NEURAL_ADAPTER = `piano_remora_neural_adapter_${PRETRAINED_NEURAL_WEIGHTS.version}`;
const DEFAULT_GAIN_BY_PLATFORM = Platform.OS === 'ios' ? 4.0 : 1.0;

/**
 * Multi-rate Constant-Q hop size (~11-16ms):
 * - iOS / Android: 768 samples (~16.0 ms @ 48 kHz) — fast low-latency onset response while
 *   keeping CPU minimal (and <2% with Apple Accelerate vDSP / Native Kotlin!).
 * - Web (V8/JSC JIT): 512 samples (~10.7 ms @ 48 kHz).
 */
const LIVE_HOP_SIZE = Platform.OS === 'web' ? 512 : 768;

export interface AudioCalibrationSettings {
  inputGain: number; // 0.5 .. 12.0
  echoGuard: EchoGuardLevel;
  voiceFilterMode?: VoiceFilterMode;
  a4Hz: number; // 420 .. 462
  autoGainEnabled?: boolean;
  matchInstrumentPlayback?: boolean;
  neuralAssistEnabled?: boolean;
  cableAutoTuneEnabled?: boolean;
}

/**
 * Live Mic-vs-MIDI Shadow Benchmark telemetry emitted during Dual Calibrate mode.
 * Scores real-time microphone acoustic DSP recall/precision/F1 against ground-truth hardware MIDI!
 */
export interface ShadowBenchmarkStats {
  tp: number;
  fp: number;
  fn: number;
  precisionPct: number;
  recallPct: number;
  f1Pct: number;
  recentMissed: string[];
  recentFalsePositives: string[];
}

export const EMPTY_SHADOW_STATS: ShadowBenchmarkStats = {
  tp: 0,
  fp: 0,
  fn: 0,
  precisionPct: 100,
  recallPct: 100,
  f1Pct: 100,
  recentMissed: [],
  recentFalsePositives: [],
};

export interface MidiDiagnosticsSnapshot {
  platform: string;
  available: boolean;
  listening: boolean;
  connectedDevices: string[];
  allEndpoints: string[];
  notifyCount: number;
  lastNotify: string;
  messageCount: number;
  lastPacket: string | null;
  lastScanAt: number;
}

export const INITIAL_MIDI_DIAGNOSTICS: MidiDiagnosticsSnapshot = {
  platform: Platform.OS === 'web' ? 'web-midi' : Platform.OS === 'ios' ? 'ios-coremidi' : 'android-midi',
  available: Platform.OS === 'web' || isNativePianoMidiAvailable(),
  listening: false,
  connectedDevices: [],
  allEndpoints: [],
  notifyCount: 0,
  lastNotify: 'none',
  messageCount: 0,
  lastPacket: null,
  lastScanAt: 0,
};

/**
 * High-frequency live audio meter, confidence, debug & shadow benchmark telemetry.
 * Delivered via imperative pub/sub so 30fps VU meters & Debug Overlay NEVER re-render the Grand Staff!
 */
export interface AudioTelemetry {
  rmsDb: number;
  rawRmsDb: number;
  rawPeak: number;
  chunksReceived: number;
  noiseFloorDb: number;
  estimatedA4Hz: number;
  dspLoadPct: number;
  peakConfidence: number; // 0..1
  debugFrame: AcousticDebugFrame | null;
  shadowStats: ShadowBenchmarkStats;
  midiDiag: MidiDiagnosticsSnapshot;
  instrumentProfile: LearnedInstrumentProfile;
  backendInfo: NativeDspBackendInfo;
  neuralTelemetry: NeuralAdapterTelemetry;
}

export const INITIAL_NEURAL_TELEMETRY: NeuralAdapterTelemetry = {
  steps: 0,
  emaLoss: 0,
  eqMinDb: 0,
  eqMaxDb: 0,
  active: true,
  nativeAccelerated: false,
  lastInferMs: 0,
};

export const INITIAL_AUDIO_TELEMETRY: AudioTelemetry = {
  rmsDb: -72,
  rawRmsDb: -72,
  rawPeak: 0,
  chunksReceived: 0,
  noiseFloorDb: -72,
  estimatedA4Hz: 440,
  dspLoadPct: 0,
  peakConfidence: 0,
  debugFrame: null,
  shadowStats: { ...EMPTY_SHADOW_STATS },
  midiDiag: { ...INITIAL_MIDI_DIAGNOSTICS },
  instrumentProfile: createDefaultInstrumentProfile(440),
  backendInfo: getNativeDspBackendInfo(),
  neuralTelemetry: { ...INITIAL_NEURAL_TELEMETRY },
};

export type TelemetryListener = (telemetry: AudioTelemetry) => void;

export interface UseAudioInputOptions {
  onNoteOn: (event: MidiNoteEvent) => void;
  onNoteOff: (event: MidiNoteEvent) => void;
  onFrame?: (frame: CqtFrameSnapshot) => void;
}

export interface AudioInputState {
  sourceMode: InputSourceMode;
  inputPreference: InputPreference;
  micStatus: string;
  micError: string | null;
  sampleRate: number;
  inputGain: number;
  autoGainEnabled: boolean;
  matchInstrumentPlayback: boolean;
  neuralAssistEnabled: boolean;
  decoderMode: AcousticDecoderMode;
  cableAutoTuneEnabled: boolean;
  qaSessionRecording: boolean;
  lastQaExportStatus: string | null;
  instrumentProfile: LearnedInstrumentProfile;
  echoGuard: EchoGuardLevel;
  voiceFilterMode: VoiceFilterMode;
  activeMidis: number[];
  activeConfidences: Record<number, number>;
  liveChord: DetectedChord | null;
  midiDeviceName: string | null;
  midiDiagSummary: string;
  sustainPedalDown: boolean;
  getTelemetry: () => AudioTelemetry;
  subscribeTelemetry: (listener: TelemetryListener) => () => void;
  startMic: () => Promise<void>;
  stopAll: () => Promise<void>;
  setInputPreference: (pref: InputPreference) => Promise<void>;
  rescanMidi: () => Promise<void>;
  resetShadowBenchmark: () => void;
  setInputGain: (gain: number) => void;
  setAutoGainEnabled: (enabled: boolean) => void;
  setMatchInstrumentPlayback: (enabled: boolean) => void;
  setNeuralAssistEnabled: (enabled: boolean) => void;
  setDecoderMode: (mode: AcousticDecoderMode) => void;
  setCableAutoTuneEnabled: (enabled: boolean) => void;
  resetNeuralAdapter: () => void;
  saveRollingQaClip: (songTitle?: string) => Promise<QaClipExportOutcome | null>;
  toggleQaSessionRecording: (songTitle?: string) => Promise<QaClipExportOutcome | null>;
  resetInstrumentProfile: () => void;
  setEchoGuard: (level: EchoGuardLevel) => void;
  setVoiceFilterMode: (mode: VoiceFilterMode) => void;
  setExpectedMidis: (midis: Iterable<number>) => void;
  applyCalibration: (settings: Partial<AudioCalibrationSettings>) => void;
  resetCalibration: () => void;
  startLiveSim: (
    song: SheetSong,
    env: AcousticEnvironmentPreset,
    bpm: number,
    audible?: boolean,
    onSimStarted?: () => void,
  ) => void;
  injectManualNoteOn: (midi: number) => void;
  injectManualNoteOff: (midi: number) => void;
}

/**
 * Subscribes a lightweight UI component (e.g. LiveSignalMeter, AcousticDebugOverlay, CalibratorModal)
 * to 30fps telemetry without triggering parent tree re-renders.
 */
export function useAudioTelemetry(
  getTelemetry: () => AudioTelemetry,
  subscribeTelemetry: (listener: TelemetryListener) => () => void,
  enabled = true,
): AudioTelemetry {
  const [telemetry, setTelemetry] = useState<AudioTelemetry>(() => getTelemetry());

  useEffect(() => {
    if (!enabled) return;
    setTelemetry(getTelemetry());
    return subscribeTelemetry((next) => {
      setTelemetry(next);
    });
  }, [enabled, getTelemetry, subscribeTelemetry]);

  return telemetry;
}

function clampGain(g: number): number {
  if (!Number.isFinite(g)) return DEFAULT_GAIN_BY_PLATFORM;
  return Math.round(Math.max(0.5, Math.min(12, g)) * 10) / 10;
}

function clampA4(hz: number): number {
  if (!Number.isFinite(hz)) return 440;
  return Math.round(Math.max(420, Math.min(462, hz)) * 10) / 10;
}

function arraysEqual(a: number[], b: number[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

// Fast lookup table for zero-string Base64 -> Int16LE -> Float32 decoding in Hermes
const B64_LUT = new Int8Array(128).fill(-1);
{
  const chars = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
  for (let i = 0; i < chars.length; i++) {
    B64_LUT[chars.charCodeAt(i)] = i;
  }
}

function decodeBase64Pcm16Into(base64: string, scratch: Float32Array): { out: Float32Array; length: number } {
  const len = base64.length;
  let pad = 0;
  if (len > 0 && base64.charCodeAt(len - 1) === 61) pad++;
  if (len > 1 && base64.charCodeAt(len - 2) === 61) pad++;
  const byteLen = ((len * 3) >> 2) - pad;
  const sampleCount = byteLen >> 1;
  if (sampleCount <= 0) {
    return { out: scratch, length: 0 };
  }

  const out = scratch.length >= sampleCount ? scratch : new Float32Array(sampleCount);
  const inv32768 = 1 / 32768;

  let outIdx = 0;
  let hasCarry = false;
  let carryByte = 0;

  let i = 0;
  const limit = len - 3;
  while (i < limit) {
    const c0 = base64.charCodeAt(i++);
    const c1 = base64.charCodeAt(i++);
    const c2 = base64.charCodeAt(i++);
    const c3 = base64.charCodeAt(i++);
    const v0 = c0 < 128 ? B64_LUT[c0] : -1;
    const v1 = c1 < 128 ? B64_LUT[c1] : -1;
    if (v0 < 0 || v1 < 0) continue;

    const v2 = c2 < 128 ? B64_LUT[c2] : -1;
    const v3 = c3 < 128 ? B64_LUT[c3] : -1;

    const b0 = (v0 << 2) | (v1 >> 4);
    if (hasCarry) {
      let s = (b0 << 8) | carryByte;
      if (s >= 0x8000) s -= 0x10000;
      if (outIdx < sampleCount) out[outIdx++] = s * inv32768;
      hasCarry = false;
    } else {
      carryByte = b0;
      hasCarry = true;
    }

    if (v2 >= 0) {
      const b1 = ((v1 & 15) << 4) | (v2 >> 2);
      if (hasCarry) {
        let s = (b1 << 8) | carryByte;
        if (s >= 0x8000) s -= 0x10000;
        if (outIdx < sampleCount) out[outIdx++] = s * inv32768;
        hasCarry = false;
      } else {
        carryByte = b1;
        hasCarry = true;
      }

      if (v3 >= 0) {
        const b2 = ((v2 & 3) << 6) | v3;
        if (hasCarry) {
          let s = (b2 << 8) | carryByte;
          if (s >= 0x8000) s -= 0x10000;
          if (outIdx < sampleCount) out[outIdx++] = s * inv32768;
          hasCarry = false;
        } else {
          carryByte = b2;
          hasCarry = true;
        }
      }
    }
  }

  return { out, length: outIdx };
}

function applyGainInto(
  samples: Float32Array,
  sampleLen: number,
  gain: number,
  scratch: Float32Array,
): { buf: Float32Array; view: Float32Array } {
  if (Math.abs(gain - 1.0) < 0.01) {
    return { buf: scratch, view: sampleLen === samples.length ? samples : samples.subarray(0, sampleLen) };
  }
  const buf = scratch.length >= sampleLen ? scratch : new Float32Array(sampleLen);
  for (let i = 0; i < sampleLen; i++) {
    const v = samples[i] * gain;
    const absV = v < 0 ? -v : v;
    if (absV <= 0.85) {
      buf[i] = v;
    } else {
      const sign = v < 0 ? -1 : 1;
      buf[i] = sign * (0.85 + 0.13 * Math.tanh((absV - 0.85) / 0.13));
    }
  }
  return { buf, view: buf.subarray(0, sampleLen) };
}

function computeShadowStats(
  tp: number,
  fp: number,
  fn: number,
  recentMissed: string[],
  recentFalsePositives: string[],
): ShadowBenchmarkStats {
  const precisionPct = tp + fp > 0 ? Math.round((tp / (tp + fp)) * 100) : 100;
  const recallPct = tp + fn > 0 ? Math.round((tp / (tp + fn)) * 100) : 100;
  const f1Pct =
    precisionPct + recallPct > 0
      ? Math.round((2 * precisionPct * recallPct) / (precisionPct + recallPct))
      : 0;
  return {
    tp,
    fp,
    fn,
    precisionPct,
    recallPct,
    f1Pct,
    recentMissed: [...recentMissed],
    recentFalsePositives: [...recentFalsePositives],
  };
}

interface NativeAudioDataPayload {
  encoded?: string;
  pcmFloat32?: Float32Array | number[];
  deltaSize?: number;
}

/**
 * Universal low-latency acoustic DSP & MIDI input hook for Piano Remora:
 * - Primary Mission: Real-world acoustic instrument capture via Log-Frequency CQT + Joint
 *   Harmonic-Onset Estimator (`src/audio/dsp/`) using iOS `.playAndRecord` + `.measurement`
 *   mode and dynamic hardware `sampleRate` (44.1 / 48 kHz).
 * - Auxiliary USB-C / BLE MIDI (`modules/piano-midi`): Supports 3-way input switching when
 *   connected (`🎤 Mic` default, `🎹 MIDI`, and `🔬 Dual Calibrate` live Mic-vs-MIDI F1 benchmark).
 */
export function useAudioInput({
  onNoteOn,
  onNoteOff,
  onFrame,
}: UseAudioInputOptions): AudioInputState {
  const [sourceMode, setSourceMode] = useState<InputSourceMode>('idle');
  const [inputPreference, setInputPreferenceState] = useState<InputPreference>('mic');
  const [micStatus, setMicStatus] = useState<string>('Standby');
  const [micError, setMicError] = useState<string | null>(null);
  const [sampleRate, setSampleRate] = useState<number>(48000);
  const [inputGain, setInputGainState] = useState<number>(DEFAULT_GAIN_BY_PLATFORM);
  const [autoGainEnabled, setAutoGainEnabledState] = useState<boolean>(true);
  const [matchInstrumentPlayback, setMatchInstrumentPlaybackState] = useState<boolean>(true);
  const [neuralAssistEnabled, setNeuralAssistEnabledState] = useState<boolean>(true);
  const [decoderMode, setDecoderModeState] = useState<AcousticDecoderMode>('neural_primary');
  const [cableAutoTuneEnabled, setCableAutoTuneEnabledState] = useState<boolean>(true);
  const [qaSessionRecording, setQaSessionRecording] = useState<boolean>(false);
  const [lastQaExportStatus, setLastQaExportStatus] = useState<string | null>(null);
  const [instrumentProfile, setInstrumentProfileState] = useState<LearnedInstrumentProfile>(() =>
    createDefaultInstrumentProfile(440),
  );
  const [echoGuard, setEchoGuardState] = useState<EchoGuardLevel>('standard');
  const [voiceFilterMode, setVoiceFilterModeState] = useState<VoiceFilterMode>('auto');
  const [activeMidis, setActiveMidis] = useState<number[]>([]);
  const [activeConfidences, setActiveConfidences] = useState<Record<number, number>>({});
  const [liveChord, setLiveChord] = useState<DetectedChord | null>(null);
  const [midiDeviceName, setMidiDeviceName] = useState<string | null>(null);
  const [midiDiagSummary, setMidiDiagSummary] = useState<string>('');
  const [sustainPedalDown, setSustainPedalDown] = useState<boolean>(false);

  const onNoteOnRef = useRef(onNoteOn);
  const onNoteOffRef = useRef(onNoteOff);
  const onFrameRef = useRef(onFrame);
  const inputGainRef = useRef(inputGain);
  const autoGainEnabledRef = useRef<boolean>(autoGainEnabled);
  const matchInstrumentPlaybackRef = useRef<boolean>(matchInstrumentPlayback);
  const neuralAssistEnabledRef = useRef<boolean>(neuralAssistEnabled);
  const decoderModeRef = useRef<AcousticDecoderMode>(decoderMode);
  const cableAutoTuneEnabledRef = useRef<boolean>(cableAutoTuneEnabled);
  const echoGuardRef = useRef<EchoGuardLevel>(echoGuard);
  const voiceFilterModeRef = useRef<VoiceFilterMode>(voiceFilterMode);
  const calibratedA4Ref = useRef<number>(440);
  const midiDeviceNameRef = useRef<string | null>(midiDeviceName);
  const sourceModeRef = useRef<InputSourceMode>(sourceMode);
  const inputPrefRef = useRef<InputPreference>(inputPreference);
  const expectedMidisRef = useRef<number[]>([]);

  useEffect(() => {
    onNoteOnRef.current = onNoteOn;
    onNoteOffRef.current = onNoteOff;
    onFrameRef.current = onFrame;
    midiDeviceNameRef.current = midiDeviceName;
    sourceModeRef.current = sourceMode;
    inputPrefRef.current = inputPreference;
  });

  const detectorRef = useRef<AcousticPolyphonicEngine | null>(null);
  const autoGainRef = useRef<BackgroundAutoGainController>(new BackgroundAutoGainController());
  const instrumentLearnerRef = useRef<InstrumentProfileLearner>(new InstrumentProfileLearner());
  const qaRecorderRef = useRef<QaSessionRecorder>(new QaSessionRecorder());
  const savedNeuralAdapterRef = useRef<LinearInputAdapterSnapshot | null>(null);
  // 48 ms (3-hop) acoustic-delay alignment buffers for Dual Calibrate online neural adaptation:
  // USB-MIDI packets arrive ~48-60 ms BEFORE the piano hammer wave peaks inside the 8192-sample CQT window.
  const midiStateHistoryForAdaptRef = useRef<Array<{ tMs: number; active: number[] }>>([]);
  const midiOnsetLogForAdaptRef = useRef<Array<{ tMs: number; midi: number }>>([]);
  const lastAdapterStepWallRef = useRef<number>(0);
  const lastAdapterPersistWallRef = useRef<number>(0);
  const lastAutoPersistWallRef = useRef<number>(0);
  const lastProfilePersistWallRef = useRef<number>(0);
  const lastProfileLabelRef = useRef<string>('Listening…');
  const webCleanupRef = useRef<(() => void) | null>(null);
  const nativeSubRef = useRef<EventSubscription | null>(null);
  const isNativeRecordingRef = useRef<boolean>(false);
  const activeNativeSrRef = useRef<number>(48000);
  const startInFlightRef = useRef<boolean>(false);
  const simTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const simAudioStopRef = useRef<(() => void) | null>(null);
  const manualMidisRef = useRef<Set<number>>(new Set());
  const midiMidisRef = useRef<Set<number>>(new Set());
  const dspMidisRef = useRef<Set<number>>(new Set());
  const confidenceByMidiRef = useRef<Record<number, number>>({});
  const prevActiveMidisRef = useRef<number[]>([]);
  const midiSustainRef = useRef<MidiSustainState>(new MidiSustainState());

  // Shadow benchmark state for Dual Calibrate mode (MIDI ground-truth vs live Mic DSP!)
  const shadowRef = useRef<{
    tp: number;
    fp: number;
    fn: number;
    recentMissed: string[];
    recentFalsePositives: string[];
    pendingMidi: Array<{ midi: number; ts: number; matched: boolean }>;
    pendingMic: Array<{ midi: number; ts: number; matched: boolean }>;
  }>({
    tp: 0,
    fp: 0,
    fn: 0,
    recentMissed: [],
    recentFalsePositives: [],
    pendingMidi: [],
    pendingMic: [],
  });

  // Reusable zero-GC scratch buffers for Base64 decode & software gain
  const decodeScratchRef = useRef<Float32Array>(new Float32Array(8192));
  const gainScratchRef = useRef<Float32Array>(new Float32Array(8192));
  // Real-time native RN bridge backpressure state (prevents multi-second lag / Jetsam OOM spiral)
  const nativeSkipUntilWallRef = useRef<number>(0);
  const nativeLastFinishWallRef = useRef<number>(0);
  const nativeConsecutiveBusyRef = useRef<number>(0);

  // Imperative 30fps telemetry store (never triggers PianoBuddyApp re-renders!)
  const telemetryRef = useRef<AudioTelemetry>({ ...INITIAL_AUDIO_TELEMETRY });
  const telemetryListenersRef = useRef<Set<TelemetryListener>>(new Set());
  const lastTelemetryEmitRef = useRef<number>(0);

  const getTelemetry = useCallback(() => telemetryRef.current, []);

  const subscribeTelemetry = useCallback((listener: TelemetryListener) => {
    telemetryListenersRef.current.add(listener);
    return () => {
      telemetryListenersRef.current.delete(listener);
    };
  }, []);

  const emitTelemetry = useCallback((force = false) => {
    const now = Date.now();
    if (!force && now - lastTelemetryEmitRef.current < 33) return;
    lastTelemetryEmitRef.current = now;
    const snap = { ...telemetryRef.current };
    telemetryRef.current = snap;
    telemetryListenersRef.current.forEach((cb) => {
      try {
        cb(snap);
      } catch {
        // isolate subscriber errors
      }
    });
  }, []);

  const flushShadowWindow = useCallback(
    (nowMs: number) => {
      const sh = shadowRef.current;
      const WINDOW_MS = 160;
      let changed = false;

      // Any MIDI note older than WINDOW_MS that Mic DSP never matched = False Negative (missed!)
      while (sh.pendingMidi.length > 0 && nowMs - sh.pendingMidi[0].ts > WINDOW_MS) {
        const item = sh.pendingMidi.shift()!;
        if (!item.matched) {
          sh.fn += 1;
          sh.recentMissed = [...sh.recentMissed.slice(-5), midiToName(item.midi)];
          changed = true;
        }
      }
      // Any Mic DSP note older than WINDOW_MS that had no MIDI ground truth = False Positive!
      while (sh.pendingMic.length > 0 && nowMs - sh.pendingMic[0].ts > WINDOW_MS) {
        const item = sh.pendingMic.shift()!;
        if (!item.matched) {
          sh.fp += 1;
          sh.recentFalsePositives = [...sh.recentFalsePositives.slice(-5), midiToName(item.midi)];
          changed = true;
        }
      }
      if (changed) {
        telemetryRef.current = {
          ...telemetryRef.current,
          shadowStats: computeShadowStats(
            sh.tp,
            sh.fp,
            sh.fn,
            sh.recentMissed,
            sh.recentFalsePositives,
          ),
        };
        emitTelemetry(true);
      }
    },
    [emitTelemetry],
  );

  const recordShadowMidiOn = useCallback(
    (midi: number, nowMs: number) => {
      const sh = shadowRef.current;
      flushShadowWindow(nowMs);
      const micIdx = sh.pendingMic.findIndex(
        (m) => !m.matched && m.midi === midi && Math.abs(nowMs - m.ts) <= 160,
      );
      if (micIdx >= 0) {
        sh.pendingMic[micIdx].matched = true;
        sh.tp += 1;
        telemetryRef.current = {
          ...telemetryRef.current,
          shadowStats: computeShadowStats(
            sh.tp,
            sh.fp,
            sh.fn,
            sh.recentMissed,
            sh.recentFalsePositives,
          ),
        };
        emitTelemetry(true);
      } else {
        sh.pendingMidi.push({ midi, ts: nowMs, matched: false });
      }
    },
    [emitTelemetry, flushShadowWindow],
  );

  const recordShadowMicOn = useCallback(
    (midi: number, nowMs: number) => {
      const sh = shadowRef.current;
      flushShadowWindow(nowMs);
      const midiIdx = sh.pendingMidi.findIndex(
        (m) => !m.matched && m.midi === midi && Math.abs(nowMs - m.ts) <= 160,
      );
      if (midiIdx >= 0) {
        sh.pendingMidi[midiIdx].matched = true;
        sh.tp += 1;
        telemetryRef.current = {
          ...telemetryRef.current,
          shadowStats: computeShadowStats(
            sh.tp,
            sh.fp,
            sh.fn,
            sh.recentMissed,
            sh.recentFalsePositives,
          ),
        };
        emitTelemetry(true);
      } else {
        sh.pendingMic.push({ midi, ts: nowMs, matched: false });
      }
    },
    [emitTelemetry, flushShadowWindow],
  );

  const resetShadowBenchmark = useCallback(() => {
    shadowRef.current = {
      tp: 0,
      fp: 0,
      fn: 0,
      recentMissed: [],
      recentFalsePositives: [],
      pendingMidi: [],
      pendingMic: [],
    };
    telemetryRef.current = {
      ...telemetryRef.current,
      shadowStats: { ...EMPTY_SHADOW_STATS },
    };
    emitTelemetry(true);
  }, [emitTelemetry]);

  const persistCalibration = useCallback((next: AudioCalibrationSettings) => {
    AsyncStorage.setItem(STORAGE_KEY_AUDIO_CAL, JSON.stringify(next)).catch(() => {});
  }, []);

  const syncSynthTimbre = useCallback((useLearned: boolean) => {
    if (useLearned) {
      webPianoSynth.setTimbreProfile(instrumentLearnerRef.current.toSynthParams());
    } else {
      webPianoSynth.setTimbreProfile({
        ...DEFAULT_CLASSIC_PIANO_SYNTH,
        a4Hz: calibratedA4Ref.current,
      });
    }
  }, []);

  const syncDetectorTemplates = useCallback((det: AcousticPolyphonicEngine | null) => {
    if (!det) return;
    const p = instrumentLearnerRef.current.getProfile();
    if (p.sampleCount >= 4) {
      const blend = Math.min(0.28, (p.sampleCount - 3) * 0.045);
      det.setLearnedTemplates(
        p.bassSamples >= 2 ? p.bassHarmonics : null,
        p.trebleSamples >= 2 ? p.trebleHarmonics : null,
        blend,
      );
    } else {
      det.setLearnedTemplates(null, null, 0);
    }
    det.setInstrumentLock(instrumentLearnerRef.current.toLockProfile(), voiceFilterModeRef.current);
  }, []);

  // Load saved device mic gain / echo guard / voice filter / A4 / auto-gain / learned instrument profile on mount
  useEffect(() => {
    AsyncStorage.getItem(STORAGE_KEY_AUDIO_CAL)
      .then((raw) => {
        if (!raw) return;
        const parsed = JSON.parse(raw) as Partial<AudioCalibrationSettings>;
        const g = clampGain(parsed.inputGain ?? DEFAULT_GAIN_BY_PLATFORM);
        const eg: EchoGuardLevel = parsed.echoGuard === 'strong' ? 'strong' : 'standard';
        const vf: VoiceFilterMode =
          parsed.voiceFilterMode === 'strict' || parsed.voiceFilterMode === 'off'
            ? parsed.voiceFilterMode
            : 'auto';
        const a4 = clampA4(parsed.a4Hz ?? 440);
        const autoG = parsed.autoGainEnabled !== false;
        const matchInst = parsed.matchInstrumentPlayback !== false;
        const neuralOn = parsed.neuralAssistEnabled !== false;
        const cableTuneOn = parsed.cableAutoTuneEnabled !== false;
        inputGainRef.current = g;
        echoGuardRef.current = eg;
        voiceFilterModeRef.current = vf;
        calibratedA4Ref.current = a4;
        autoGainEnabledRef.current = autoG;
        matchInstrumentPlaybackRef.current = matchInst;
        neuralAssistEnabledRef.current = neuralOn;
        cableAutoTuneEnabledRef.current = cableTuneOn;
        telemetryRef.current = { ...telemetryRef.current, estimatedA4Hz: a4 };
        setInputGainState(g);
        setEchoGuardState(eg);
        setVoiceFilterModeState(vf);
        setAutoGainEnabledState(autoG);
        setMatchInstrumentPlaybackState(matchInst);
        setNeuralAssistEnabledState(neuralOn);
        setCableAutoTuneEnabledState(cableTuneOn);
        detectorRef.current?.setVoiceFilterMode(vf);
        detectorRef.current?.setNeuralAssistEnabled(neuralOn);
        emitTelemetry(true);
      })
      .catch(() => {});

    AsyncStorage.getItem(STORAGE_KEY_INSTRUMENT_PROFILE)
      .then((raw) => {
        if (!raw) return;
        const parsed = JSON.parse(raw) as Partial<LearnedInstrumentProfile>;
        if (!parsed || typeof parsed.sampleCount !== 'number') return;
        instrumentLearnerRef.current = new InstrumentProfileLearner(parsed);
        const loaded = instrumentLearnerRef.current.getProfile();
        lastProfileLabelRef.current = loaded.label;
        setInstrumentProfileState(loaded);
        telemetryRef.current = { ...telemetryRef.current, instrumentProfile: loaded };
        syncSynthTimbre(matchInstrumentPlaybackRef.current);
        syncDetectorTemplates(detectorRef.current);
        emitTelemetry(true);
      })
      .catch(() => {});

    AsyncStorage.getItem(STORAGE_KEY_NEURAL_ADAPTER)
      .then((raw) => {
        if (!raw) return;
        const parsed = JSON.parse(raw) as Partial<LinearInputAdapterSnapshot>;
        if (!parsed || parsed.modelVersion !== PRETRAINED_NEURAL_WEIGHTS.version) return;
        savedNeuralAdapterRef.current = parsed as LinearInputAdapterSnapshot;
        if (detectorRef.current?.importNeuralAdapter(parsed)) {
          telemetryRef.current = {
            ...telemetryRef.current,
            neuralTelemetry: detectorRef.current.getNeuralTelemetry(),
          };
          emitTelemetry(true);
        }
      })
      .catch(() => {});
  }, [emitTelemetry, syncDetectorTemplates, syncSynthTimbre]);

  const createDetector = useCallback(
    (sr: number, useCalibratedEchoGuard = true) => {
      const det = new AcousticPolyphonicEngine({
        sampleRate: sr,
        hopSize: useCalibratedEchoGuard ? LIVE_HOP_SIZE : 512,
        echoGuard: useCalibratedEchoGuard ? echoGuardRef.current : 'standard',
        voiceFilterMode: useCalibratedEchoGuard ? voiceFilterModeRef.current : 'auto',
        neuralAssist: neuralAssistEnabledRef.current,
        decoderMode: decoderModeRef.current,
        a4Hz: useCalibratedEchoGuard ? calibratedA4Ref.current : 440,
      });
      if (expectedMidisRef.current.length > 0) {
        det.setExpectedMidis(expectedMidisRef.current);
      }
      if (useCalibratedEchoGuard) {
        syncDetectorTemplates(det);
        if (savedNeuralAdapterRef.current) {
          det.importNeuralAdapter(savedNeuralAdapterRef.current);
        }
      }
      return det;
    },
    [syncDetectorTemplates],
  );

  const setExpectedMidis = useCallback((midis: Iterable<number>) => {
    const list = Array.from(midis);
    expectedMidisRef.current = list;
    detectorRef.current?.setExpectedMidis(list);
  }, []);

  const setInputGain = useCallback(
    (gain: number) => {
      const next = clampGain(gain);
      inputGainRef.current = next;
      setInputGainState(next);
      // Respect manual user gain adjustments for 25s before background auto-gain resumes
      autoGainRef.current.pauseForManualOverride(Date.now(), 25000);
      persistCalibration({
        inputGain: next,
        echoGuard: echoGuardRef.current,
        voiceFilterMode: voiceFilterModeRef.current,
        a4Hz: calibratedA4Ref.current,
        autoGainEnabled: autoGainEnabledRef.current,
        matchInstrumentPlayback: matchInstrumentPlaybackRef.current,
      });
    },
    [persistCalibration],
  );

  const setAutoGainEnabled = useCallback(
    (enabled: boolean) => {
      autoGainEnabledRef.current = enabled;
      setAutoGainEnabledState(enabled);
      if (enabled) {
        autoGainRef.current.reset();
      }
      persistCalibration({
        inputGain: inputGainRef.current,
        echoGuard: echoGuardRef.current,
        voiceFilterMode: voiceFilterModeRef.current,
        a4Hz: calibratedA4Ref.current,
        autoGainEnabled: enabled,
        matchInstrumentPlayback: matchInstrumentPlaybackRef.current,
      });
    },
    [persistCalibration],
  );

  const setMatchInstrumentPlayback = useCallback(
    (enabled: boolean) => {
      matchInstrumentPlaybackRef.current = enabled;
      setMatchInstrumentPlaybackState(enabled);
      syncSynthTimbre(enabled);
      persistCalibration({
        inputGain: inputGainRef.current,
        echoGuard: echoGuardRef.current,
        voiceFilterMode: voiceFilterModeRef.current,
        a4Hz: calibratedA4Ref.current,
        autoGainEnabled: autoGainEnabledRef.current,
        matchInstrumentPlayback: enabled,
      });
    },
    [persistCalibration, syncSynthTimbre],
  );

  const resetInstrumentProfile = useCallback(() => {
    const fresh = instrumentLearnerRef.current.reset(calibratedA4Ref.current);
    lastProfileLabelRef.current = fresh.label;
    setInstrumentProfileState(fresh);
    telemetryRef.current = { ...telemetryRef.current, instrumentProfile: fresh };
    syncSynthTimbre(matchInstrumentPlaybackRef.current);
    syncDetectorTemplates(detectorRef.current);
    AsyncStorage.removeItem(STORAGE_KEY_INSTRUMENT_PROFILE).catch(() => {});
    emitTelemetry(true);
  }, [emitTelemetry, syncDetectorTemplates, syncSynthTimbre]);

  const setEchoGuard = useCallback(
    (level: EchoGuardLevel) => {
      echoGuardRef.current = level;
      setEchoGuardState(level);
      if (detectorRef.current) {
        detectorRef.current = createDetector(detectorRef.current.sampleRate, true);
      }
      persistCalibration({
        inputGain: inputGainRef.current,
        echoGuard: level,
        voiceFilterMode: voiceFilterModeRef.current,
        a4Hz: calibratedA4Ref.current,
        autoGainEnabled: autoGainEnabledRef.current,
        matchInstrumentPlayback: matchInstrumentPlaybackRef.current,
      });
    },
    [createDetector, persistCalibration],
  );

  const setDecoderMode = useCallback((mode: AcousticDecoderMode) => {
    decoderModeRef.current = mode;
    setDecoderModeState(mode);
    detectorRef.current?.setDecoderMode(mode);
  }, []);

  const setVoiceFilterMode = useCallback(
    (mode: VoiceFilterMode) => {
      voiceFilterModeRef.current = mode;
      setVoiceFilterModeState(mode);
      detectorRef.current?.setVoiceFilterMode(mode);
      persistCalibration({
        inputGain: inputGainRef.current,
        echoGuard: echoGuardRef.current,
        voiceFilterMode: mode,
        a4Hz: calibratedA4Ref.current,
        autoGainEnabled: autoGainEnabledRef.current,
        matchInstrumentPlayback: matchInstrumentPlaybackRef.current,
        neuralAssistEnabled: neuralAssistEnabledRef.current,
        cableAutoTuneEnabled: cableAutoTuneEnabledRef.current,
      });
    },
    [persistCalibration],
  );

  const setNeuralAssistEnabled = useCallback(
    (enabled: boolean) => {
      neuralAssistEnabledRef.current = enabled;
      setNeuralAssistEnabledState(enabled);
      detectorRef.current?.setNeuralAssistEnabled(enabled);
      persistCalibration({
        inputGain: inputGainRef.current,
        echoGuard: echoGuardRef.current,
        voiceFilterMode: voiceFilterModeRef.current,
        a4Hz: calibratedA4Ref.current,
        autoGainEnabled: autoGainEnabledRef.current,
        matchInstrumentPlayback: matchInstrumentPlaybackRef.current,
        neuralAssistEnabled: enabled,
        cableAutoTuneEnabled: cableAutoTuneEnabledRef.current,
      });
    },
    [persistCalibration],
  );

  const setCableAutoTuneEnabled = useCallback(
    (enabled: boolean) => {
      cableAutoTuneEnabledRef.current = enabled;
      setCableAutoTuneEnabledState(enabled);
      persistCalibration({
        inputGain: inputGainRef.current,
        echoGuard: echoGuardRef.current,
        voiceFilterMode: voiceFilterModeRef.current,
        a4Hz: calibratedA4Ref.current,
        autoGainEnabled: autoGainEnabledRef.current,
        matchInstrumentPlayback: matchInstrumentPlaybackRef.current,
        neuralAssistEnabled: neuralAssistEnabledRef.current,
        cableAutoTuneEnabled: enabled,
      });
    },
    [persistCalibration],
  );

  const resetNeuralAdapter = useCallback(() => {
    savedNeuralAdapterRef.current = null;
    detectorRef.current?.resetNeuralAdapter();
    AsyncStorage.removeItem(STORAGE_KEY_NEURAL_ADAPTER).catch(() => {});
    telemetryRef.current = {
      ...telemetryRef.current,
      neuralTelemetry: detectorRef.current
        ? detectorRef.current.getNeuralTelemetry()
        : { ...INITIAL_NEURAL_TELEMETRY },
    };
    emitTelemetry(true);
  }, [emitTelemetry]);

  const shareQaExport = useCallback(async (res: QaClipExportOutcome, label: string) => {
    const durLabel = `${res.durationSec.toFixed(1)}s @ ${(res.sampleRate / 1000).toFixed(1)}kHz`;
    setLastQaExportStatus(`Saved ${label} (${durLabel})`);
    try {
      if (Platform.OS === 'ios' && res.wavPath) {
        // Share ONLY the WAV URL: synchronized MIDI+DSP+Neural JSON is embedded directly inside
        // the WAV's standard RIFF `JDAT` chunk, so Google Drive / Files saves ONE clean file
        // (no stray `text.txt` or dropped sidecar!).
        await Share.share({
          url: res.wavPath,
        });
      } else if (Platform.OS === 'android' && res.wavPath) {
        await Share.share({
          title: `Piano Remora ${label}`,
          message: `Piano Remora ${label} (${durLabel})\nWAV: ${res.wavPath}\nJSON: ${res.jsonPath ?? ''}\n\n${res.metadataJson.slice(0, 1200)}`,
        });
      } else if (Platform.OS === 'web' && res.wavBytes && typeof document !== 'undefined') {
        const blob = new Blob([res.wavBytes.buffer as ArrayBuffer], { type: 'audio/wav' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `piano-remora-${Date.now()}.wav`;
        a.click();
        setTimeout(() => URL.revokeObjectURL(url), 4000);
      }
    } catch {
      // User dismissed share sheet — clip is still saved
    }
  }, []);

  const saveRollingQaClip = useCallback(
    async (songTitle?: string): Promise<QaClipExportOutcome | null> => {
      try {
        const outcome = await qaRecorderRef.current.exportClip({
          seconds: 12,
          useSessionBuffer: false,
          songTitle,
          neuralTelemetry: detectorRef.current?.getNeuralTelemetry() ?? telemetryRef.current.neuralTelemetry,
          adapterSnapshot: detectorRef.current?.exportNeuralAdapter() ?? savedNeuralAdapterRef.current,
        });
        await shareQaExport(outcome, '12s QA Clip');
        return outcome;
      } catch (err) {
        setLastQaExportStatus(err instanceof Error ? err.message : 'QA clip export failed');
        return null;
      }
    },
    [shareQaExport],
  );

  const toggleQaSessionRecording = useCallback(
    async (songTitle?: string): Promise<QaClipExportOutcome | null> => {
      if (!qaRecorderRef.current.isSessionRecording) {
        qaRecorderRef.current.startSession(activeNativeSrRef.current || sampleRate || 48000);
        setQaSessionRecording(true);
        setLastQaExportStatus('Recording Dual MIDI+WAV Session…');
        return null;
      }
      setQaSessionRecording(false);
      try {
        const outcome = await qaRecorderRef.current.exportClip({
          useSessionBuffer: true,
          songTitle,
          neuralTelemetry: detectorRef.current?.getNeuralTelemetry() ?? telemetryRef.current.neuralTelemetry,
          adapterSnapshot: detectorRef.current?.exportNeuralAdapter() ?? savedNeuralAdapterRef.current,
        });
        await shareQaExport(outcome, 'Dual Session WAV+MIDI');
        return outcome;
      } catch (err) {
        setLastQaExportStatus(err instanceof Error ? err.message : 'Session export failed');
        return null;
      }
    },
    [sampleRate, shareQaExport],
  );

  const applyCalibration = useCallback(
    (settings: Partial<AudioCalibrationSettings>) => {
      const g =
        settings.inputGain !== undefined ? clampGain(settings.inputGain) : inputGainRef.current;
      const eg = settings.echoGuard ?? echoGuardRef.current;
      const vf = settings.voiceFilterMode ?? voiceFilterModeRef.current;
      const a4 = settings.a4Hz !== undefined ? clampA4(settings.a4Hz) : calibratedA4Ref.current;
      const autoG =
        settings.autoGainEnabled !== undefined
          ? settings.autoGainEnabled
          : autoGainEnabledRef.current;
      const matchInst =
        settings.matchInstrumentPlayback !== undefined
          ? settings.matchInstrumentPlayback
          : matchInstrumentPlaybackRef.current;
      const neuralOn =
        settings.neuralAssistEnabled !== undefined
          ? settings.neuralAssistEnabled
          : neuralAssistEnabledRef.current;
      const cableTuneOn =
        settings.cableAutoTuneEnabled !== undefined
          ? settings.cableAutoTuneEnabled
          : cableAutoTuneEnabledRef.current;
      inputGainRef.current = g;
      echoGuardRef.current = eg;
      voiceFilterModeRef.current = vf;
      calibratedA4Ref.current = a4;
      autoGainEnabledRef.current = autoG;
      matchInstrumentPlaybackRef.current = matchInst;
      neuralAssistEnabledRef.current = neuralOn;
      cableAutoTuneEnabledRef.current = cableTuneOn;
      setInputGainState(g);
      setEchoGuardState(eg);
      setVoiceFilterModeState(vf);
      setAutoGainEnabledState(autoG);
      setMatchInstrumentPlaybackState(matchInst);
      setNeuralAssistEnabledState(neuralOn);
      setCableAutoTuneEnabledState(cableTuneOn);
      telemetryRef.current = { ...telemetryRef.current, estimatedA4Hz: a4 };
      emitTelemetry(true);
      if (detectorRef.current) {
        const det = new AcousticPolyphonicEngine({
          sampleRate: detectorRef.current.sampleRate,
          hopSize: LIVE_HOP_SIZE,
          echoGuard: eg,
          voiceFilterMode: vf,
          neuralAssist: neuralOn,
          a4Hz: a4,
        });
        if (expectedMidisRef.current.length > 0) {
          det.setExpectedMidis(expectedMidisRef.current);
        }
        syncDetectorTemplates(det);
        if (savedNeuralAdapterRef.current) {
          det.importNeuralAdapter(savedNeuralAdapterRef.current);
        }
        detectorRef.current = det;
      }
      syncSynthTimbre(matchInst);
      persistCalibration({
        inputGain: g,
        echoGuard: eg,
        voiceFilterMode: vf,
        a4Hz: a4,
        autoGainEnabled: autoG,
        matchInstrumentPlayback: matchInst,
        neuralAssistEnabled: neuralOn,
        cableAutoTuneEnabled: cableTuneOn,
      });
    },
    [emitTelemetry, persistCalibration, syncDetectorTemplates, syncSynthTimbre],
  );

  const resetCalibration = useCallback(() => {
    autoGainRef.current.reset();
    resetInstrumentProfile();
    applyCalibration({
      inputGain: DEFAULT_GAIN_BY_PLATFORM,
      echoGuard: 'standard',
      voiceFilterMode: 'auto',
      a4Hz: 440,
      autoGainEnabled: true,
      matchInstrumentPlayback: true,
    });
  }, [applyCalibration, resetInstrumentProfile]);

  const syncCombinedActive = useCallback(() => {
    const pref = inputPrefRef.current;
    const merged = new Set<number>([...manualMidisRef.current]);
    if (pref === 'midi' || pref === 'dual') {
      midiMidisRef.current.forEach((m) => merged.add(m));
    }
    if (pref === 'mic' || sourceModeRef.current === 'sim') {
      dspMidisRef.current.forEach((m) => merged.add(m));
    }
    const list = [...merged].sort((a, b) => a - b);
    if (arraysEqual(prevActiveMidisRef.current, list)) {
      return;
    }
    prevActiveMidisRef.current = list;
    setActiveMidis(list);
    setActiveConfidences({ ...confidenceByMidiRef.current });
    setLiveChord(identifyChord(list));
  }, []);

  const feedFloatPcm = useCallback(
    (
      samples: Float32Array,
      sr: number,
      applyMicGain = true,
      sampleLen = samples.length,
      alreadyRecordedInQa = false,
    ) => {
      if (sampleLen <= 0) return;

      // Always capture continuous untrimmed audio for QA WAV recording before any backlog trimming!
      if (applyMicGain && !alreadyRecordedInQa) {
        const qaGained = applyGainInto(samples, sampleLen, inputGainRef.current, gainScratchRef.current);
        gainScratchRef.current = qaGained.buf;
        qaRecorderRef.current.appendPcm(qaGained.view, qaGained.view.length, sr);
      }

      // Real-time backlog guard for live mic: if an OS stall queued >250ms in one burst,
      // skip stale audio and analyze only the freshest ~140ms so detection never falls behind!
      let workSamples = samples;
      let workLen = sampleLen;
      let backlogTrimmed = false;
      if (applyMicGain && workLen > sr * 0.25) {
        const keep = Math.round(sr * 0.14);
        workSamples = samples.subarray(workLen - keep, workLen);
        workLen = keep;
        backlogTrimmed = true;
      }

      let peak = 0;
      let sumSq = 0;
      const stride = workLen > 2048 ? 2 : 1;
      let count = 0;
      for (let i = 0; i < workLen; i += stride) {
        const s = workSamples[i];
        const a = s < 0 ? -s : s;
        if (a > peak) peak = a;
        sumSq += s * s;
        count++;
      }
      const chunkRawRms = Math.sqrt(sumSq / Math.max(1, count));
      const chunkRawRmsDb = 20 * Math.log10(Math.max(chunkRawRms, 1e-6));

      if (!detectorRef.current || detectorRef.current.sampleRate !== sr) {
        detectorRef.current = createDetector(sr, applyMicGain);
        setSampleRate(sr);
      }

      const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
      let processedView: Float32Array;
      if (applyMicGain) {
        const gained = applyGainInto(workSamples, workLen, inputGainRef.current, gainScratchRef.current);
        gainScratchRef.current = gained.buf;
        processedView = gained.view;
      } else {
        processedView =
          workLen === workSamples.length ? workSamples : workSamples.subarray(0, workLen);
      }

      const frames = detectorRef.current.processSamples(processedView);
      const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
      const chunkAudioMs = (workLen / sr) * 1000;
      const instLoadPct = chunkAudioMs > 0 ? Math.min(200, ((t1 - t0) / chunkAudioMs) * 100) : 0;

      const curTel = telemetryRef.current;
      const nextChunks = curTel.chunksReceived + 1;
      const smoothedLoad =
        curTel.dspLoadPct === 0 ? instLoadPct : curTel.dspLoadPct * 0.8 + instLoadPct * 0.2;

      const nowWall = Date.now();
      if (inputPrefRef.current === 'dual') {
        flushShadowWindow(nowWall);
      }

      if (frames.length === 0) {
        const estBoostedRms = Math.min(0.98, chunkRawRms * (applyMicGain ? inputGainRef.current : 1));
        const estBoostedDb = 20 * Math.log10(Math.max(estBoostedRms, 1e-6));
        telemetryRef.current = {
          ...curTel,
          rmsDb: estBoostedDb,
          rawRmsDb: chunkRawRmsDb,
          rawPeak: peak,
          chunksReceived: nextChunks,
          dspLoadPct: smoothedLoad,
        };
        emitTelemetry(false);
        return;
      }

      const isDualShadow = applyMicGain && inputPrefRef.current === 'dual';
      const routeMicToScore = !applyMicGain || inputPrefRef.current === 'mic';

      // Online Cable-Supervised Linear Input Layer Tuning (Dual Calibrate mode):
      // As the user plays their Casio/USB-MIDI piano alongside the live mic, backprop strictly
      // into Layer 0 (243-bin spectral EQ + de-smear + per-key bias) in <0.4ms!
      // Delay MIDI supervision by 48 ms (~3 hops) so MIDI note states align with the acoustic wave
      // peaking inside the 8192-sample CQT window (cuts online adaptation loss by ~8x!).
      let adapterUpdated = false;
      if (isDualShadow && cableAutoTuneEnabledRef.current && detectorRef.current && !backlogTrimmed) {
        const ADAPT_ACOUSTIC_DELAY_MS = 48;
        const hist = midiStateHistoryForAdaptRef.current;
        const onsetLog = midiOnsetLogForAdaptRef.current;
        const curActiveArr = Array.from(midiMidisRef.current);
        hist.push({ tMs: nowWall, active: curActiveArr });
        // Prune old snapshots beyond 400 ms (keep at least 1 anchor before targetWall)
        const pruneBefore = nowWall - 400;
        while (hist.length > 2 && hist[1].tMs < pruneBefore) {
          hist.shift();
        }
        const targetWall = nowWall - ADAPT_ACOUSTIC_DELAY_MS;
        let alignedActive: number[] = [];
        for (let hi = hist.length - 1; hi >= 0; hi--) {
          if (hist[hi].tMs <= targetWall) {
            alignedActive = hist[hi].active;
            break;
          }
        }
        const alignedOnsets: number[] = [];
        let remainingStart = 0;
        while (remainingStart < onsetLog.length && onsetLog[remainingStart].tMs <= targetWall) {
          // Ignore stale onsets older than 300 ms
          if (targetWall - onsetLog[remainingStart].tMs <= 300) {
            alignedOnsets.push(onsetLog[remainingStart].midi);
          }
          remainingStart++;
        }
        if (remainingStart > 0) {
          onsetLog.splice(0, remainingStart);
        }
        if (
          (alignedActive.length > 0 || alignedOnsets.length > 0) &&
          nowWall - lastAdapterStepWallRef.current >= 120
        ) {
          lastAdapterStepWallRef.current = nowWall;
          const adaptRes = detectorRef.current.adaptNeuralInputLayer(alignedActive, alignedOnsets);
          if (adaptRes) {
            adapterUpdated = true;
            if (nowWall - lastAdapterPersistWallRef.current >= 5000) {
              lastAdapterPersistWallRef.current = nowWall;
              const snap = detectorRef.current.exportNeuralAdapter();
              savedNeuralAdapterRef.current = snap;
              AsyncStorage.setItem(STORAGE_KEY_NEURAL_ADAPTER, JSON.stringify(snap)).catch(() => {});
            }
          }
        }
      }

      let hadEvent = false;
      let hadNoteOn = false;
      let profileChanged = false;
      for (let fi = 0; fi < frames.length; fi++) {
        const frame = frames[fi];
        const activeCount = frame.activeNotes.length;
        for (let ei = 0; ei < frame.events.length; ei++) {
          const ev = frame.events[ei];
          hadEvent = true;
          if (applyMicGain) {
            qaRecorderRef.current.logEvent({
              source: 'dsp',
              type: ev.type,
              midi: ev.midi,
              velocity: ev.velocity,
              confidence: ev.confidence,
            });
          }
          if (ev.type === 'noteOn') {
            hadNoteOn = true;
            dspMidisRef.current.add(ev.midi);
            confidenceByMidiRef.current[ev.midi] = ev.confidence;
            if (applyMicGain && ev.voice) {
              if (
                instrumentLearnerRef.current.observeSoloNoteOn(
                  ev.voice,
                  ev.centsOffset,
                  ev.timeMs,
                  activeCount,
                )
              ) {
                profileChanged = true;
              }
            }
            if (isDualShadow) {
              recordShadowMicOn(ev.midi, nowWall);
            }
            if (routeMicToScore) {
              onNoteOnRef.current(ev);
            }
          } else {
            dspMidisRef.current.delete(ev.midi);
            delete confidenceByMidiRef.current[ev.midi];
            if (applyMicGain) {
              if (instrumentLearnerRef.current.observeSoloNoteOff(ev.midi, ev.durationMs)) {
                profileChanged = true;
              }
            }
            if (routeMicToScore) {
              onNoteOffRef.current(ev);
            }
          }
        }
        // Sample clean solo sustain frames (~100ms settled timbre + ~270ms brightness decay)
        if (applyMicGain && frame.voices.length === 1 && activeCount === 1) {
          if (
            instrumentLearnerRef.current.observeSoloSustain(frame.voices[0], frame.timeMs, activeCount)
          ) {
            profileChanged = true;
          }
        }
        onFrameRef.current?.(frame);
      }

      const latest = frames[frames.length - 1];

      // Background Auto-Gain: continuously balances loud/quiet rooms & instruments during normal play
      if (applyMicGain && autoGainEnabledRef.current) {
        const decision = autoGainRef.current.observeChunk({
          rawPeak: peak,
          currentGain: inputGainRef.current,
          hasActiveNotes: latest.activeNotes.length > 0,
          hadNoteOn,
          tonalityScore: latest.tonalityScore,
          nowWallMs: nowWall,
        });
        if (decision.nextGain !== null && decision.nextGain !== inputGainRef.current) {
          inputGainRef.current = decision.nextGain;
          setInputGainState(decision.nextGain);
          if (nowWall - lastAutoPersistWallRef.current >= 5000) {
            lastAutoPersistWallRef.current = nowWall;
            persistCalibration({
              inputGain: decision.nextGain,
              echoGuard: echoGuardRef.current,
              voiceFilterMode: voiceFilterModeRef.current,
              a4Hz: calibratedA4Ref.current,
              autoGainEnabled: autoGainEnabledRef.current,
              matchInstrumentPlayback: matchInstrumentPlaybackRef.current,
              neuralAssistEnabled: neuralAssistEnabledRef.current,
              cableAutoTuneEnabled: cableAutoTuneEnabledRef.current,
            });
          }
        }
      }

      let nextProfile = curTel.instrumentProfile;
      if (profileChanged) {
        nextProfile = instrumentLearnerRef.current.getProfile();
        // Feed learned overtone fingerprint gently back into KL-NMF & live re-synthesis playback!
        syncDetectorTemplates(detectorRef.current);
        if (matchInstrumentPlaybackRef.current) {
          syncSynthTimbre(true);
        }
        const n = nextProfile.sampleCount;
        const hitMilestone =
          nextProfile.label !== lastProfileLabelRef.current ||
          n <= 4 ||
          n === 6 ||
          n === 10 ||
          n % 10 === 0;
        if (hitMilestone) {
          lastProfileLabelRef.current = nextProfile.label;
          setInstrumentProfileState(nextProfile);
        }
        if (nowWall - lastProfilePersistWallRef.current >= 6000) {
          lastProfilePersistWallRef.current = nowWall;
          AsyncStorage.setItem(STORAGE_KEY_INSTRUMENT_PROFILE, JSON.stringify(nextProfile)).catch(
            () => {},
          );
        }
      }

      const nextNeuralTel = detectorRef.current
        ? detectorRef.current.getNeuralTelemetry()
        : curTel.neuralTelemetry;

      telemetryRef.current = {
        ...curTel,
        rmsDb: latest.rmsDb,
        rawRmsDb: chunkRawRmsDb,
        rawPeak: peak,
        chunksReceived: nextChunks,
        noiseFloorDb: latest.noiseFloorDb,
        estimatedA4Hz: latest.estimatedA4Hz,
        dspLoadPct: smoothedLoad,
        peakConfidence: latest.debug.peakConfidence,
        debugFrame: latest.debug,
        instrumentProfile: nextProfile,
        neuralTelemetry: nextNeuralTel,
      };
      emitTelemetry(hadEvent || profileChanged || adapterUpdated);

      if (routeMicToScore) {
        const activeNotes = latest.activeNotes;
        let changed = activeNotes.length !== dspMidisRef.current.size;
        if (!changed) {
          for (let i = 0; i < activeNotes.length; i++) {
            if (!dspMidisRef.current.has(activeNotes[i].midi)) {
              changed = true;
              break;
            }
          }
        }
        if (changed || hadEvent) {
          const nextSet = new Set<number>();
          for (let i = 0; i < activeNotes.length; i++) {
            nextSet.add(activeNotes[i].midi);
            confidenceByMidiRef.current[activeNotes[i].midi] = activeNotes[i].confidence;
          }
          dspMidisRef.current = nextSet;
          syncCombinedActive();
        }
      }
    },
    [
      createDetector,
      emitTelemetry,
      flushShadowWindow,
      persistCalibration,
      recordShadowMicOn,
      syncCombinedActive,
      syncDetectorTemplates,
      syncSynthTimbre,
    ],
  );

  const stopSim = useCallback(() => {
    if (simTimerRef.current) {
      clearInterval(simTimerRef.current);
      simTimerRef.current = null;
    }
    if (simAudioStopRef.current) {
      simAudioStopRef.current();
      simAudioStopRef.current = null;
    }
  }, []);

  const stopMicStreamOnly = useCallback(async () => {
    stopSim();
    if (webCleanupRef.current) {
      webCleanupRef.current();
      webCleanupRef.current = null;
    }
    if (nativeSubRef.current) {
      nativeSubRef.current.remove();
      nativeSubRef.current = null;
    }
    if (Platform.OS !== 'web' && isNativeRecordingRef.current) {
      isNativeRecordingRef.current = false;
      try {
        await AudioStudioModule.stopRecording();
      } catch {
        // ignore stop errors when already stopped
      }
    }
    dspMidisRef.current.clear();
    detectorRef.current?.reset();
    nativeSkipUntilWallRef.current = 0;
    nativeLastFinishWallRef.current = 0;
    nativeConsecutiveBusyRef.current = 0;
  }, [stopSim]);

  const stopAll = useCallback(async () => {
    await stopMicStreamOnly();
    syncCombinedActive();
    const midiName = midiDeviceNameRef.current;
    const pref = inputPrefRef.current;
    if (midiName && pref === 'midi') {
      setSourceMode('midi');
      setMicStatus(`MIDI (${midiName})`);
    } else {
      setSourceMode('idle');
      setMicStatus('Standby');
    }
    telemetryRef.current = {
      ...telemetryRef.current,
      rmsDb: -72,
      rawRmsDb: -72,
      rawPeak: 0,
      dspLoadPct: 0,
      peakConfidence: 0,
    };
    emitTelemetry(true);
  }, [emitTelemetry, stopMicStreamOnly, syncCombinedActive]);

  const startMic = useCallback(async () => {
    if (startInFlightRef.current) return;
    startInFlightRef.current = true;
    try {
      await stopMicStreamOnly();
      setMicError(null);
      telemetryRef.current = {
        ...telemetryRef.current,
        chunksReceived: 0,
        rmsDb: -72,
        rawRmsDb: -72,
        rawPeak: 0,
      };
      emitTelemetry(true);

      const isDual = inputPrefRef.current === 'dual' && Boolean(midiDeviceNameRef.current);

      if (Platform.OS === 'web') {
        try {
          if (typeof navigator === 'undefined' || !navigator.mediaDevices?.getUserMedia) {
            throw new Error('Microphone API not available in this browser context.');
          }
          const stream = await navigator.mediaDevices.getUserMedia({
            audio: {
              echoCancellation: false,
              noiseSuppression: false,
              autoGainControl: false,
            },
          });
          const AC =
            window.AudioContext ||
            (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
          const ctx = new AC();
          if (ctx.state === 'suspended') {
            await ctx.resume();
          }
          const realSr = ctx.sampleRate;
          setSampleRate(realSr);
          detectorRef.current = createDetector(realSr, true);

          const source = ctx.createMediaStreamSource(stream);
          const processor = ctx.createScriptProcessor(1024, 1, 1);
          const silentGain = ctx.createGain();
          silentGain.gain.value = 0;

          processor.onaudioprocess = (ev) => {
            const input = ev.inputBuffer.getChannelData(0);
            feedFloatPcm(input, realSr, true);
          };

          source.connect(processor);
          processor.connect(silentGain);
          silentGain.connect(ctx.destination);

          webCleanupRef.current = () => {
            try {
              processor.disconnect();
              source.disconnect();
              silentGain.disconnect();
              stream.getTracks().forEach((t) => t.stop());
              ctx.close().catch(() => {});
            } catch {
              // ignore
            }
          };

          setSourceMode(isDual ? 'dual' : 'mic');
          setMicStatus(
            isDual
              ? `Dual Calibrate (${realSr / 1000} kHz)`
              : `Web Mic (${realSr / 1000} kHz)`,
          );
        } catch (err) {
          const msg = err instanceof Error ? err.message : 'Unable to access microphone.';
          setMicError(msg);
          setMicStatus('Mic Blocked');
        }
        return;
      }

      // Direct Native iPad / iOS / Android PCM stream via AudioStudioModule
      try {
        const perm = await AudioStudioModule.requestPermissionsAsync();
        if (!perm.granted) {
          setMicError('Microphone permission was denied. Enable it in Settings to hear your piano.');
          setMicStatus('Permission Denied');
          return;
        }

        const targetSr = 48000;
        activeNativeSrRef.current = targetSr;
        detectorRef.current = createDetector(targetSr, true);
        setSampleRate(targetSr);

        const emitter = new LegacyEventEmitter(AudioStudioModule);
        nativeSubRef.current = emitter.addListener<NativeAudioDataPayload>('AudioData', (payload) => {
          if (!payload || payload.deltaSize === 0) return;

          const sr = activeNativeSrRef.current;
          let floatChunk: Float32Array | null = null;
          let floatLen = 0;

          if (payload.pcmFloat32 != null) {
            floatChunk =
              payload.pcmFloat32 instanceof Float32Array
                ? payload.pcmFloat32
                : Float32Array.from(payload.pcmFloat32);
            floatLen = floatChunk.length;
          } else if (typeof payload.encoded === 'string' && payload.encoded.length > 0) {
            const decoded = decodeBase64Pcm16Into(payload.encoded, decodeScratchRef.current);
            decodeScratchRef.current = decoded.out;
            if (decoded.length > 0) {
              floatChunk = decoded.out;
              floatLen = decoded.length;
            }
          }
          if (!floatChunk || floatLen <= 0) return;

          // Always record continuous untrimmed PCM into QaSessionRecorder BEFORE any backpressure skip
          // so Dual WAV+MIDI sessions never drop audio chunks or suffer sample-clock vs MIDI-clock drift!
          const qaGained = applyGainInto(floatChunk, floatLen, inputGainRef.current, gainScratchRef.current);
          gainScratchRef.current = qaGained.buf;
          qaRecorderRef.current.appendPcm(qaGained.view, qaGained.view.length, sr);

          const startWall = typeof performance !== 'undefined' ? performance.now() : Date.now();
          if (startWall < nativeSkipUntilWallRef.current) {
            return;
          }

          feedFloatPcm(floatChunk, sr, true, floatLen, true);

          // Real-time RN bridge queue backpressure: if chunks arrive back-to-back (<4ms gap)
          // while processing takes >22ms, shed stale queued packets briefly so latency stays <50ms!
          const endWall = typeof performance !== 'undefined' ? performance.now() : Date.now();
          const procMs = endWall - startWall;
          const gapSincePrev = startWall - nativeLastFinishWallRef.current;
          nativeLastFinishWallRef.current = endWall;
          if (gapSincePrev >= 0 && gapSincePrev < 4 && procMs > 22) {
            nativeConsecutiveBusyRef.current += 1;
            if (nativeConsecutiveBusyRef.current >= 2) {
              nativeSkipUntilWallRef.current = endWall + Math.min(64, procMs);
              nativeConsecutiveBusyRef.current = 0;
            }
          } else {
            nativeConsecutiveBusyRef.current = 0;
          }
        });

        const result = await AudioStudioModule.startRecording({
          sampleRate: targetSr,
          channels: 1,
          encoding: 'pcm_16bit',
          streamFormat: Platform.OS === 'android' ? 'float32' : 'raw',
          interval: Platform.OS === 'ios' ? 32 : 24,
          keepAwake: false,
          enableProcessing: false,
          output: {
            primary: { enabled: false },
          },
          ios: {
            audioSession: {
              category: 'PlayAndRecord',
              // Measurement mode disables OS speech noise suppression & AGC so raw percussive
              // instrument transients pass cleanly (44.1 / 48 kHz read dynamically below).
              mode: 'Measurement',
              categoryOptions: ['DefaultToSpeaker', 'AllowBluetoothA2DP', 'MixWithOthers'],
            },
          },
          android: {
            audioFocusStrategy: 'interactive',
          },
        });

        isNativeRecordingRef.current = true;
        const resolvedSr = result?.sampleRate || targetSr;
        activeNativeSrRef.current = resolvedSr;
        if (detectorRef.current && detectorRef.current.sampleRate !== resolvedSr) {
          detectorRef.current = createDetector(resolvedSr, true);
        }
        setSampleRate(resolvedSr);
        setSourceMode(isDual ? 'dual' : 'mic');
        setMicStatus(
          isDual
            ? `Dual Calibrate (${resolvedSr / 1000} kHz)`
            : `Native Mic (${resolvedSr / 1000} kHz)`,
        );
      } catch (err) {
        if (nativeSubRef.current) {
          nativeSubRef.current.remove();
          nativeSubRef.current = null;
        }
        isNativeRecordingRef.current = false;
        const msg = err instanceof Error ? err.message : 'Native microphone failed to start.';
        setMicError(msg);
        setMicStatus('Mic Error');
      }
    } finally {
      startInFlightRef.current = false;
    }
  }, [createDetector, emitTelemetry, feedFloatPcm, stopMicStreamOnly]);

  const setInputPreference = useCallback(
    async (pref: InputPreference) => {
      inputPrefRef.current = pref;
      setInputPreferenceState(pref);

      if (pref === 'midi') {
        await stopMicStreamOnly();
        setSourceMode('midi');
        setMicStatus(`MIDI (${midiDeviceNameRef.current ?? 'Piano'})`);
        syncCombinedActive();
      } else if (pref === 'dual') {
        resetShadowBenchmark();
        await startMic();
        setSourceMode('dual');
        setMicStatus(`Dual Calibrate (${activeNativeSrRef.current / 1000} kHz)`);
        syncCombinedActive();
      } else {
        // 'mic' — default real-world acoustic instrument mode!
        if (sourceModeRef.current === 'midi' || sourceModeRef.current === 'idle') {
          await startMic();
        } else {
          setSourceMode('mic');
          setMicStatus(`Mic (${sampleRate / 1000} kHz)`);
        }
        syncCombinedActive();
      }
    },
    [resetShadowBenchmark, sampleRate, startMic, stopMicStreamOnly, syncCombinedActive],
  );

  const applyNativeDiag = useCallback(
    (diag: NativeMidiDiagnostics | null, fallbackDevices?: string[]) => {
      const prev = telemetryRef.current.midiDiag;
      const next: MidiDiagnosticsSnapshot = diag
        ? {
            platform: diag.platform,
            available: true,
            listening: diag.listening,
            connectedDevices: diag.connectedDevices ?? [],
            allEndpoints: diag.allEndpoints ?? [],
            notifyCount: diag.notifyCount ?? 0,
            lastNotify: diag.lastNotify ?? 'none',
            messageCount: Math.max(prev.messageCount, diag.messageCount ?? 0),
            lastPacket: prev.lastPacket,
            lastScanAt: Date.now(),
          }
        : {
            ...prev,
            connectedDevices: fallbackDevices ?? prev.connectedDevices,
            lastScanAt: Date.now(),
          };
      telemetryRef.current = { ...telemetryRef.current, midiDiag: next };
      const epList =
        next.allEndpoints.length > 0
          ? next.allEndpoints.join(', ')
          : `${next.connectedDevices.length} endpoints`;
      setMidiDiagSummary(
        `${next.platform} • ${next.listening ? 'Listening' : 'Idle'} • ${epList} • ${next.messageCount} msgs`,
      );
      emitTelemetry(true);
    },
    [emitTelemetry],
  );

  // Shared handler for incoming MIDI bytes (iOS CoreMIDI, Android MidiManager, Web MIDI)
  const handleRawMidiBytes = useCallback(
    (status: number, data1: number, data2: number, deviceName: string) => {
      const nowMs = typeof performance !== 'undefined' ? performance.now() : Date.now();
      const nowWall = Date.now();
      const cmd = status & 0xF0;
      const packetLabel =
        cmd === 0x90 && data2 > 0
          ? `NoteOn ${midiToName(data1)} v${data2}`
          : cmd === 0x80 || (cmd === 0x90 && data2 === 0)
            ? `NoteOff ${midiToName(data1)}`
            : cmd === 0xB0 && data1 === 64
              ? `CC64 Sustain ${data2 >= 64 ? 'DN' : 'UP'}`
              : `0x${status.toString(16)} ${data1} ${data2}`;
      const prevDiag = telemetryRef.current.midiDiag;
      telemetryRef.current = {
        ...telemetryRef.current,
        midiDiag: {
          ...prevDiag,
          listening: true,
          messageCount: prevDiag.messageCount + 1,
          lastPacket: packetLabel,
        },
      };
      emitTelemetry(false);

      const parsedEvents = midiSustainRef.current.processMessage(status, data1, data2);
      setSustainPedalDown(midiSustainRef.current.isSustainPedalDown());

      if (deviceName && midiDeviceNameRef.current !== deviceName) {
        setMidiDeviceName(deviceName);
      }

      const pref = inputPrefRef.current;
      for (const pe of parsedEvents) {
        qaRecorderRef.current.logEvent({
          source: 'midi',
          type: pe.type,
          midi: pe.midi,
          velocity: pe.velocity,
        });
        if (pe.type === 'noteOn') {
          midiMidisRef.current.add(pe.midi);
          confidenceByMidiRef.current[pe.midi] = 1;
          if (pref === 'dual') {
            recordShadowMidiOn(pe.midi, nowWall);
            midiOnsetLogForAdaptRef.current.push({ tMs: nowWall, midi: pe.midi });
            midiStateHistoryForAdaptRef.current.push({
              tMs: nowWall,
              active: Array.from(midiMidisRef.current),
            });
          }
          // Only route MIDI to score when user chose MIDI or Dual Calibrate (Mic stays sovereign in 'mic'!)
          if (pref === 'midi' || pref === 'dual') {
            syncCombinedActive();
            onNoteOnRef.current({
              type: 'noteOn',
              midi: pe.midi,
              name: midiToName(pe.midi),
              timeMs: nowMs,
              velocity: pe.velocity,
              confidence: 1,
              centsOffset: 0,
            });
          }
        } else {
          midiMidisRef.current.delete(pe.midi);
          if (pref === 'dual') {
            midiStateHistoryForAdaptRef.current.push({
              tMs: nowWall,
              active: Array.from(midiMidisRef.current),
            });
          }
          if (pref === 'midi' || pref === 'dual') {
            syncCombinedActive();
            onNoteOffRef.current({
              type: 'noteOff',
              midi: pe.midi,
              name: midiToName(pe.midi),
              timeMs: nowMs,
              velocity: 0,
              confidence: 1,
              centsOffset: 0,
            });
          }
        }
      }
    },
    [emitTelemetry, recordShadowMidiOn, syncCombinedActive],
  );

  const webMidiRescanRef = useRef<(() => void) | null>(null);

  const rescanMidi = useCallback(async () => {
    if (Platform.OS === 'web') {
      webMidiRescanRef.current?.();
      return;
    }
    if (!isNativePianoMidiAvailable()) {
      telemetryRef.current = {
        ...telemetryRef.current,
        midiDiag: {
          ...telemetryRef.current.midiDiag,
          available: false,
          listening: false,
          lastScanAt: Date.now(),
        },
      };
      emitTelemetry(true);
      return;
    }
    const devices = await rescanNativeMidiDevices();
    const first = devices.length > 0 ? devices[0] : null;
    setMidiDeviceName(first);
    const diag = await getNativeMidiDiagnostics();
    applyNativeDiag(diag, devices);
  }, [applyNativeDiag, emitTelemetry]);

  const startLiveSim = useCallback(
    (
      song: SheetSong,
      env: AcousticEnvironmentPreset,
      bpm: number,
      audible = true,
      onSimStarted?: () => void,
    ) => {
      stopAll().then(() => {
        const sr = env.sampleRate;
        const simEvents = songToSimEvents(song, bpm);
        const pcm = renderAcousticPianoAudio(simEvents, env, {
          leadInSec: 0.35,
          tailPadSec: 0.7,
          seed: 2026,
        });

        detectorRef.current = createDetector(sr, false);
        setSampleRate(sr);
        setSourceMode('sim');
        setMicStatus(`Sim: ${env.name}`);

        if (audible && Platform.OS === 'web') {
          simAudioStopRef.current = webPianoSynth.playPcmBuffer(pcm, sr);
        }

        const chunkMs = 20;
        const samplesPerTick = Math.round((sr * chunkMs) / 1000);
        let cursor = 0;

        onSimStarted?.();

        simTimerRef.current = setInterval(() => {
          if (cursor >= pcm.length) {
            stopSim();
            dspMidisRef.current.clear();
            syncCombinedActive();
            setSourceMode('idle');
            setMicStatus('Sim Finished');
            return;
          }
          const end = Math.min(pcm.length, cursor + samplesPerTick);
          feedFloatPcm(pcm.subarray(cursor, end), sr, false);
          cursor = end;
        }, chunkMs);
      });
    },
    [createDetector, feedFloatPcm, stopAll, stopSim, syncCombinedActive],
  );

  // Automatic Web MIDI API listener (with CC 64 sustain + hot-plug; keeps Mic as default!)
  useEffect(() => {
    if (Platform.OS !== 'web' || typeof navigator === 'undefined') return;
    const nav = navigator as Navigator & {
      requestMIDIAccess?: () => Promise<{
        inputs: Map<
          string,
          {
            name?: string;
            state?: string;
            onmidimessage: ((msg: { data: Uint8Array }) => void) | null;
          }
        >;
        onstatechange: (() => void) | null;
      }>;
    };
    if (!nav.requestMIDIAccess) {
      telemetryRef.current = {
        ...telemetryRef.current,
        midiDiag: { ...INITIAL_MIDI_DIAGNOSTICS, platform: 'web-midi', available: false },
      };
      emitTelemetry(true);
      return;
    }

    let cancelled = false;
    nav
      .requestMIDIAccess()
      .then((access) => {
        if (cancelled) return;
        const bindInputs = () => {
          let firstName: string | null = null;
          const names: string[] = [];
          access.inputs.forEach((input) => {
            const label = input.name ?? 'MIDI Piano';
            names.push(`${label} (${input.state ?? 'connected'})`);
            if (!firstName) firstName = label;
            input.onmidimessage = (msg) => {
              if (!msg.data || msg.data.length < 3) return;
              handleRawMidiBytes(
                msg.data[0],
                msg.data[1],
                msg.data[2],
                label,
              );
            };
          });
          setMidiDeviceName(firstName);
          telemetryRef.current = {
            ...telemetryRef.current,
            midiDiag: {
              ...telemetryRef.current.midiDiag,
              platform: 'web-midi',
              available: true,
              listening: true,
              connectedDevices: firstName ? names.map((n) => n.split(' (')[0]) : [],
              allEndpoints: names,
              notifyCount: telemetryRef.current.midiDiag.notifyCount + 1,
              lastNotify: 'statechange',
              lastScanAt: Date.now(),
            },
          };
          emitTelemetry(true);
          if (!firstName && (inputPrefRef.current === 'midi' || inputPrefRef.current === 'dual')) {
            midiSustainRef.current.reset();
            midiMidisRef.current.clear();
            midiStateHistoryForAdaptRef.current = [];
            midiOnsetLogForAdaptRef.current = [];
            setSustainPedalDown(false);
            inputPrefRef.current = 'mic';
            setInputPreferenceState('mic');
            syncCombinedActive();
          }
        };
        webMidiRescanRef.current = bindInputs;
        bindInputs();
        access.onstatechange = bindInputs;
      })
      .catch(() => {
        // Web MIDI unavailable or denied — silently rely on acoustic mic
      });

    return () => {
      cancelled = true;
      webMidiRescanRef.current = null;
    };
  }, [emitTelemetry, handleRawMidiBytes, syncCombinedActive]);

  // Automatic Native PianoMidi listener (iOS CoreMIDI USB-C/BLE + Android MidiManager)
  useEffect(() => {
    if (Platform.OS === 'web' || !isNativePianoMidiAvailable()) return;

    let cancelled = false;
    const msgSub = addNativeMidiMessageListener((msg) => {
      if (cancelled) return;
      handleRawMidiBytes(msg.status, msg.data1, msg.data2, msg.deviceName || 'USB MIDI Piano');
    });

    const devSub = addNativeMidiDevicesListener(({ devices }) => {
      if (cancelled) return;
      const first = devices.length > 0 ? devices[0] : null;
      setMidiDeviceName(first);
      getNativeMidiDiagnostics().then((diag) => {
        if (!cancelled) applyNativeDiag(diag, devices);
      });
      if (!first) {
        midiSustainRef.current.reset();
        midiMidisRef.current.clear();
        midiStateHistoryForAdaptRef.current = [];
        midiOnsetLogForAdaptRef.current = [];
        setSustainPedalDown(false);
        if (inputPrefRef.current === 'midi' || inputPrefRef.current === 'dual') {
          inputPrefRef.current = 'mic';
          setInputPreferenceState('mic');
          const nextMode: InputSourceMode = isNativeRecordingRef.current ? 'mic' : 'idle';
          sourceModeRef.current = nextMode;
          setSourceMode(nextMode);
          setMicStatus(
            isNativeRecordingRef.current
              ? `Native Mic (${activeNativeSrRef.current / 1000} kHz)`
              : 'MIDI Disconnected',
          );
        }
        syncCombinedActive();
      }
    });

    startNativeMidiListening().then((devices) => {
      if (cancelled) return;
      const first = devices.length > 0 ? devices[0] : null;
      setMidiDeviceName(first);
      getNativeMidiDiagnostics().then((diag) => {
        if (!cancelled) applyNativeDiag(diag, devices);
      });
    });

    // Rescan CoreMIDI/Android MIDI whenever returning to foreground (catches cables plugged in while locked)
    const appStateSub = AppState.addEventListener('change', (nextState) => {
      if (cancelled || nextState !== 'active') return;
      rescanNativeMidiDevices().then((devices) => {
        if (cancelled) return;
        const first = devices.length > 0 ? devices[0] : null;
        setMidiDeviceName(first);
        getNativeMidiDiagnostics().then((diag) => {
          if (!cancelled) applyNativeDiag(diag, devices);
        });
      });
    });

    // Lightweight 2.5s background poll while waiting for a USB/BLE keyboard:
    // recovers automatically if iPadOS CoreMIDI or Android MidiManager misses a hot-plug notification.
    const pollTimer = setInterval(() => {
      if (cancelled || midiDeviceNameRef.current) return;
      getConnectedMidiDevices().then((devices) => {
        if (cancelled || devices.length === 0) return;
        setMidiDeviceName(devices[0]);
        getNativeMidiDiagnostics().then((diag) => {
          if (!cancelled) applyNativeDiag(diag, devices);
        });
      });
    }, 2500);

    return () => {
      cancelled = true;
      clearInterval(pollTimer);
      appStateSub.remove();
      msgSub?.remove();
      devSub?.remove();
      stopNativeMidiListening();
    };
  }, [applyNativeDiag, handleRawMidiBytes, syncCombinedActive]);

  useEffect(() => {
    return () => {
      stopSim();
      webCleanupRef.current?.();
      nativeSubRef.current?.remove();
      nativeSubRef.current = null;
      if (Platform.OS !== 'web' && isNativeRecordingRef.current) {
        isNativeRecordingRef.current = false;
        AudioStudioModule.stopRecording().catch(() => {});
      }
    };
  }, [stopSim]);

  const injectManualNoteOn = useCallback(
    (midi: number) => {
      manualMidisRef.current.add(midi);
      confidenceByMidiRef.current[midi] = 1;
      syncCombinedActive();
      webPianoSynth.playNote(midi, 0.78, 0.75);
      onNoteOnRef.current({
        type: 'noteOn',
        midi,
        name: midiToName(midi),
        timeMs: Date.now(),
        velocity: 0.8,
        confidence: 1,
        centsOffset: 0,
      });
    },
    [syncCombinedActive],
  );

  const injectManualNoteOff = useCallback(
    (midi: number) => {
      manualMidisRef.current.delete(midi);
      syncCombinedActive();
      webPianoSynth.stopNote(midi);
      onNoteOffRef.current({
        type: 'noteOff',
        midi,
        name: midiToName(midi),
        timeMs: Date.now(),
        velocity: 0,
        confidence: 1,
        centsOffset: 0,
      });
    },
    [syncCombinedActive],
  );

  return {
    sourceMode,
    inputPreference,
    micStatus,
    micError,
    sampleRate,
    inputGain,
    autoGainEnabled,
    matchInstrumentPlayback,
    neuralAssistEnabled,
    decoderMode,
    cableAutoTuneEnabled,
    qaSessionRecording,
    lastQaExportStatus,
    instrumentProfile,
    echoGuard,
    voiceFilterMode,
    activeMidis,
    activeConfidences,
    liveChord,
    midiDeviceName,
    midiDiagSummary,
    sustainPedalDown,
    getTelemetry,
    subscribeTelemetry,
    startMic,
    stopAll,
    setInputPreference,
    rescanMidi,
    resetShadowBenchmark,
    setInputGain,
    setAutoGainEnabled,
    setMatchInstrumentPlayback,
    setNeuralAssistEnabled,
    setDecoderMode,
    setCableAutoTuneEnabled,
    resetNeuralAdapter,
    saveRollingQaClip,
    toggleQaSessionRecording,
    resetInstrumentProfile,
    setEchoGuard,
    setVoiceFilterMode,
    setExpectedMidis,
    applyCalibration,
    resetCalibration,
    startLiveSim,
    injectManualNoteOn,
    injectManualNoteOff,
  };
}
