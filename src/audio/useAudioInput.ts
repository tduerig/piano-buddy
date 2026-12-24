import { useCallback, useEffect, useRef, useState } from 'react';
import { Platform } from 'react-native';
import AsyncStorage from '@react-native-async-storage/async-storage';
import { AudioStudioModule } from '@siteed/audio-studio';
import { LegacyEventEmitter, type EventSubscription } from 'expo-modules-core';
import { DetectedChord, identifyChord, midiToName } from '../dsp/musicTheory';
import {
  DspFrameSnapshot,
  EchoGuardLevel,
  MidiNoteEvent,
  PolyphonicPianoDetector,
} from '../dsp/polyphonicDetector';
import {
  AcousticEnvironmentPreset,
  renderAcousticPianoAudio,
  songToSimEvents,
} from '../sim/acousticPianoSim';
import { SheetSong } from '../songs/types';
import { webPianoSynth } from './pianoSynth';
import {
  addNativeMidiDevicesListener,
  addNativeMidiMessageListener,
  isNativeCoreMidiAvailable,
  startNativeMidiListening,
  stopNativeMidiListening,
} from '../../modules/expo-core-midi';

export type InputSourceMode = 'idle' | 'mic' | 'sim' | 'midi';

const STORAGE_KEY_AUDIO_CAL = 'piano_remora_audio_cal_v2';
const DEFAULT_GAIN_BY_PLATFORM = Platform.OS === 'ios' ? 4.0 : 1.0;

/**
 * Platform-calibrated DSP hop size:
 * - iOS (Hermes, interpreted bytecode without JIT): 1024-sample hop (~21.3ms @ 48 kHz) keeps
 *   real-time DSP load ~10–15% of 1 core so 60fps UI & live VU meters stay silky-smooth.
 * - Android: 768-sample hop (~16ms @ 48 kHz).
 * - Web (V8/JSC JIT): 512-sample hop (~10.7ms @ 48 kHz).
 */
const LIVE_HOP_SIZE = Platform.OS === 'ios' ? 1024 : Platform.OS === 'android' ? 768 : 512;

export interface AudioCalibrationSettings {
  inputGain: number; // 0.5 .. 12.0
  echoGuard: EchoGuardLevel;
  a4Hz: number; // 420 .. 462
}

/**
 * High-frequency live audio meter & tuning telemetry.
 * Delivered via imperative pub/sub so 30fps VU meters NEVER re-render the SVG Grand Staff!
 */
export interface AudioTelemetry {
  rmsDb: number;
  rawRmsDb: number;
  rawPeak: number;
  chunksReceived: number;
  noiseFloorDb: number;
  estimatedA4Hz: number;
  dspLoadPct: number;
}

export const INITIAL_AUDIO_TELEMETRY: AudioTelemetry = {
  rmsDb: -72,
  rawRmsDb: -72,
  rawPeak: 0,
  chunksReceived: 0,
  noiseFloorDb: -72,
  estimatedA4Hz: 440,
  dspLoadPct: 0,
};

export type TelemetryListener = (telemetry: AudioTelemetry) => void;

export interface UseAudioInputOptions {
  onNoteOn: (event: MidiNoteEvent) => void;
  onNoteOff: (event: MidiNoteEvent) => void;
  onFrame?: (frame: DspFrameSnapshot) => void;
}

export interface AudioInputState {
  sourceMode: InputSourceMode;
  micStatus: string;
  micError: string | null;
  sampleRate: number;
  inputGain: number;
  echoGuard: EchoGuardLevel;
  activeMidis: number[];
  liveChord: DetectedChord | null;
  midiDeviceName: string | null;
  getTelemetry: () => AudioTelemetry;
  subscribeTelemetry: (listener: TelemetryListener) => () => void;
  startMic: () => Promise<void>;
  stopAll: () => Promise<void>;
  setInputGain: (gain: number) => void;
  setEchoGuard: (level: EchoGuardLevel) => void;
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
 * Subscribes a lightweight UI component (e.g. LiveSignalMeter or CalibratorModal)
 * to 30fps audio meter telemetry without triggering parent tree re-renders.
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

/**
 * Decodes Base64-encoded PCM16 little-endian audio directly into a reusable Float32Array
 * without allocating an intermediate `atob()` binary string (5x faster & zero GC in Hermes).
 */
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

/**
 * Applies software mic gain linearly below 0.85 and soft-limits above 0.85 into a reusable
 * buffer so boosted iPad / distant piano audio reaches the DSP sweet spot without GC churn.
 */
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

interface NativeAudioDataPayload {
  encoded?: string;
  pcmFloat32?: Float32Array | number[];
  deltaSize?: number;
}

/**
 * Universal low-latency audio & MIDI input hook for Piano Remora:
 * - Native iPadOS/iOS & Android: talks directly to `AudioStudioModule` + `AudioData` event
 *   emitter (bypassing `useAudioRecorder()`'s 1Hz `useReducer` polling loop so `startMic`/
 *   `stopAll` never churn and `PianoBuddyApp` never re-renders unnecessarily).
 * - High-frequency VU meter / A4 / chunk telemetry is emitted over `subscribeTelemetry` so
 *   only the small meter strip and Calibrator modal animate at 30fps while the SVG sheet stays idle.
 * - Platform-calibrated hop size + zero-GC Base64/DSP pipeline keep iPad Hermes CPU ~10–15%.
 */
export function useAudioInput({
  onNoteOn,
  onNoteOff,
  onFrame,
}: UseAudioInputOptions): AudioInputState {
  const [sourceMode, setSourceMode] = useState<InputSourceMode>('idle');
  const [micStatus, setMicStatus] = useState<string>('Standby');
  const [micError, setMicError] = useState<string | null>(null);
  const [sampleRate, setSampleRate] = useState<number>(48000);
  const [inputGain, setInputGainState] = useState<number>(DEFAULT_GAIN_BY_PLATFORM);
  const [echoGuard, setEchoGuardState] = useState<EchoGuardLevel>('standard');
  const [activeMidis, setActiveMidis] = useState<number[]>([]);
  const [liveChord, setLiveChord] = useState<DetectedChord | null>(null);
  const [midiDeviceName, setMidiDeviceName] = useState<string | null>(null);

  const onNoteOnRef = useRef(onNoteOn);
  const onNoteOffRef = useRef(onNoteOff);
  const onFrameRef = useRef(onFrame);
  const inputGainRef = useRef(inputGain);
  const echoGuardRef = useRef<EchoGuardLevel>(echoGuard);
  const calibratedA4Ref = useRef<number>(440);
  const midiDeviceNameRef = useRef<string | null>(midiDeviceName);
  const sourceModeRef = useRef<InputSourceMode>(sourceMode);
  const expectedMidisRef = useRef<number[]>([]);
  useEffect(() => {
    onNoteOnRef.current = onNoteOn;
    onNoteOffRef.current = onNoteOff;
    onFrameRef.current = onFrame;
    midiDeviceNameRef.current = midiDeviceName;
    sourceModeRef.current = sourceMode;
  });

  const detectorRef = useRef<PolyphonicPianoDetector | null>(null);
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
  const prevActiveMidisRef = useRef<number[]>([]);

  // Reusable zero-GC scratch buffers for Base64 decode & software gain
  const decodeScratchRef = useRef<Float32Array>(new Float32Array(8192));
  const gainScratchRef = useRef<Float32Array>(new Float32Array(8192));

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

  const persistCalibration = useCallback((next: AudioCalibrationSettings) => {
    AsyncStorage.setItem(STORAGE_KEY_AUDIO_CAL, JSON.stringify(next)).catch(() => {});
  }, []);

  // Load saved device mic gain / echo guard / A4 calibration on mount
  useEffect(() => {
    AsyncStorage.getItem(STORAGE_KEY_AUDIO_CAL)
      .then((raw) => {
        if (!raw) return;
        const parsed = JSON.parse(raw) as Partial<AudioCalibrationSettings>;
        const g = clampGain(parsed.inputGain ?? DEFAULT_GAIN_BY_PLATFORM);
        const eg: EchoGuardLevel = parsed.echoGuard === 'strong' ? 'strong' : 'standard';
        const a4 = clampA4(parsed.a4Hz ?? 440);
        inputGainRef.current = g;
        echoGuardRef.current = eg;
        calibratedA4Ref.current = a4;
        telemetryRef.current = { ...telemetryRef.current, estimatedA4Hz: a4 };
        setInputGainState(g);
        setEchoGuardState(eg);
        emitTelemetry(true);
      })
      .catch(() => {});
  }, [emitTelemetry]);

  const createDetector = useCallback((sr: number, useCalibratedEchoGuard = true) => {
    const det = new PolyphonicPianoDetector({
      sampleRate: sr,
      hopSize: useCalibratedEchoGuard ? LIVE_HOP_SIZE : 512,
      echoGuard: useCalibratedEchoGuard ? echoGuardRef.current : 'standard',
      a4Hz: useCalibratedEchoGuard ? calibratedA4Ref.current : 440,
    });
    if (expectedMidisRef.current.length > 0) {
      det.setExpectedMidis(expectedMidisRef.current);
    }
    return det;
  }, []);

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
      persistCalibration({
        inputGain: next,
        echoGuard: echoGuardRef.current,
        a4Hz: calibratedA4Ref.current,
      });
    },
    [persistCalibration],
  );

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
        a4Hz: calibratedA4Ref.current,
      });
    },
    [createDetector, persistCalibration],
  );

  const applyCalibration = useCallback(
    (settings: Partial<AudioCalibrationSettings>) => {
      const g =
        settings.inputGain !== undefined ? clampGain(settings.inputGain) : inputGainRef.current;
      const eg = settings.echoGuard ?? echoGuardRef.current;
      const a4 = settings.a4Hz !== undefined ? clampA4(settings.a4Hz) : calibratedA4Ref.current;
      inputGainRef.current = g;
      echoGuardRef.current = eg;
      calibratedA4Ref.current = a4;
      setInputGainState(g);
      setEchoGuardState(eg);
      telemetryRef.current = { ...telemetryRef.current, estimatedA4Hz: a4 };
      emitTelemetry(true);
      if (detectorRef.current) {
        const det = new PolyphonicPianoDetector({
          sampleRate: detectorRef.current.sampleRate,
          hopSize: LIVE_HOP_SIZE,
          echoGuard: eg,
          a4Hz: a4,
        });
        if (expectedMidisRef.current.length > 0) {
          det.setExpectedMidis(expectedMidisRef.current);
        }
        detectorRef.current = det;
      }
      persistCalibration({ inputGain: g, echoGuard: eg, a4Hz: a4 });
    },
    [emitTelemetry, persistCalibration],
  );

  const resetCalibration = useCallback(() => {
    applyCalibration({
      inputGain: DEFAULT_GAIN_BY_PLATFORM,
      echoGuard: 'standard',
      a4Hz: 440,
    });
  }, [applyCalibration]);

  const syncCombinedActive = useCallback(() => {
    const merged = new Set<number>([
      ...dspMidisRef.current,
      ...midiMidisRef.current,
      ...manualMidisRef.current,
    ]);
    const list = [...merged].sort((a, b) => a - b);
    // Shallow-equality guard: NEVER allocate/re-render App + GrandStaffView if active notes didn't change!
    if (arraysEqual(prevActiveMidisRef.current, list)) {
      return;
    }
    prevActiveMidisRef.current = list;
    setActiveMidis(list);
    setLiveChord(identifyChord(list));
  }, []);

  const feedFloatPcm = useCallback(
    (samples: Float32Array, sr: number, applyMicGain = true, sampleLen = samples.length) => {
      if (sampleLen <= 0) return;

      // Real-time backlog guard for live mic: if an OS stall queued >250ms in one burst,
      // skip stale audio and analyze only the freshest ~140ms so detection never falls behind!
      let workSamples = samples;
      let workLen = sampleLen;
      if (applyMicGain && workLen > sr * 0.25) {
        const keep = Math.round(sr * 0.14);
        workSamples = samples.subarray(workLen - keep, workLen);
        workLen = keep;
      }

      // Measure raw pre-gain peak & RMS for live Calibrator meters (strided by 2 on large chunks for speed)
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

      if (frames.length === 0) {
        // Compute immediate boosted RMS estimate so meters still wiggle smoothly even on tiny chunks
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

      let hadEvent = false;
      for (let fi = 0; fi < frames.length; fi++) {
        const frame = frames[fi];
        for (let ei = 0; ei < frame.events.length; ei++) {
          const ev = frame.events[ei];
          hadEvent = true;
          if (ev.type === 'noteOn') {
            dspMidisRef.current.add(ev.midi);
            onNoteOnRef.current(ev);
          } else {
            dspMidisRef.current.delete(ev.midi);
            onNoteOffRef.current(ev);
          }
        }
        onFrameRef.current?.(frame);
      }

      const latest = frames[frames.length - 1];
      telemetryRef.current = {
        rmsDb: latest.rmsDb,
        rawRmsDb: chunkRawRmsDb,
        rawPeak: peak,
        chunksReceived: nextChunks,
        noiseFloorDb: latest.noiseFloorDb,
        estimatedA4Hz: latest.estimatedA4Hz,
        dspLoadPct: smoothedLoad,
      };
      emitTelemetry(hadEvent);

      // Keep dspMidisRef synchronized with detector activeNotes, only triggering React state if changed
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
        }
        dspMidisRef.current = nextSet;
        syncCombinedActive();
      }
    },
    [createDetector, emitTelemetry, syncCombinedActive],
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

  const stopAll = useCallback(async () => {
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
    syncCombinedActive();
    const midiName = midiDeviceNameRef.current;
    setSourceMode(midiName ? 'midi' : 'idle');
    setMicStatus(midiName ? 'MIDI Ready' : 'Standby');
    telemetryRef.current = {
      ...telemetryRef.current,
      rmsDb: -72,
      rawRmsDb: -72,
      rawPeak: 0,
      dspLoadPct: 0,
    };
    emitTelemetry(true);
  }, [emitTelemetry, stopSim, syncCombinedActive]);

  const startMic = useCallback(async () => {
    if (startInFlightRef.current) return;
    startInFlightRef.current = true;
    try {
      await stopAll();
      setMicError(null);
      telemetryRef.current = {
        ...telemetryRef.current,
        chunksReceived: 0,
        rmsDb: -72,
        rawRmsDb: -72,
        rawPeak: 0,
      };
      emitTelemetry(true);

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

          setSourceMode('mic');
          setMicStatus(`Web Mic (${realSr / 1000} kHz)`);
        } catch (err) {
          const msg = err instanceof Error ? err.message : 'Unable to access microphone.';
          setMicError(msg);
          setMicStatus('Mic Blocked');
        }
        return;
      }

      // Direct Native iPad / iOS / Android PCM stream via AudioStudioModule (zero useAudioRecorder 1Hz churn!)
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

        // Attach AudioData listener BEFORE starting recording so not a single chunk is missed
        const emitter = new LegacyEventEmitter(AudioStudioModule);
        nativeSubRef.current = emitter.addListener<NativeAudioDataPayload>('AudioData', (payload) => {
          if (!payload || payload.deltaSize === 0) return;

          if (payload.pcmFloat32 != null) {
            const floatChunk =
              payload.pcmFloat32 instanceof Float32Array
                ? payload.pcmFloat32
                : Float32Array.from(payload.pcmFloat32);
            feedFloatPcm(floatChunk, activeNativeSrRef.current, true);
          } else if (typeof payload.encoded === 'string' && payload.encoded.length > 0) {
            const decoded = decodeBase64Pcm16Into(payload.encoded, decodeScratchRef.current);
            decodeScratchRef.current = decoded.out;
            if (decoded.length > 0) {
              feedFloatPcm(decoded.out, activeNativeSrRef.current, true, decoded.length);
            }
          }
        });

        const result = await AudioStudioModule.startRecording({
          sampleRate: targetSr,
          channels: 1,
          encoding: 'pcm_16bit',
          // Android uses zero-base64 JSI Float32Array; iOS uses fast zero-string Base64 PCM16
          streamFormat: Platform.OS === 'android' ? 'float32' : 'raw',
          interval: Platform.OS === 'ios' ? 25 : 22,
          // Display wake-lock is handled by expo-keep-awake (avoids iOS AudioStreamManager injecting .duckOthers!)
          keepAwake: false,
          enableProcessing: false,
          output: {
            primary: { enabled: false },
          },
          ios: {
            audioSession: {
              category: 'PlayAndRecord',
              // Measurement mode disables OS-level speech noise suppression / AGC so upper-register
              // percussive piano transients (D5–C6) pass raw and unattenuated (paired with 4.0× clean software gain).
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
        setSourceMode('mic');
        setMicStatus(`Native Mic (${resolvedSr / 1000} kHz)`);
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
  }, [createDetector, emitTelemetry, feedFloatPcm, stopAll]);

  /**
   * Streams realistic synthesized acoustic piano audio through PolyphonicPianoDetector
   * in real time so any simulated room can be tested directly on the Grand Staff!
   */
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

  // Automatic Web MIDI API listener (USB / Bluetooth MIDI digital pianos on desktop & compatible browsers)
  useEffect(() => {
    if (Platform.OS !== 'web' || typeof navigator === 'undefined') return;
    const nav = navigator as Navigator & {
      requestMIDIAccess?: () => Promise<{
        inputs: Map<
          string,
          {
            name?: string;
            onmidimessage: ((msg: { data: Uint8Array }) => void) | null;
          }
        >;
        onstatechange: (() => void) | null;
      }>;
    };
    if (!nav.requestMIDIAccess) return;

    let cancelled = false;
    nav
      .requestMIDIAccess()
      .then((access) => {
        if (cancelled) return;
        const bindInputs = () => {
          let firstName: string | null = null;
          access.inputs.forEach((input) => {
            if (!firstName) firstName = input.name ?? 'MIDI Piano';
            input.onmidimessage = (msg) => {
              if (!msg.data || msg.data.length < 3) return;
              const status = msg.data[0];
              const data1 = msg.data[1];
              const data2 = msg.data[2];
              const cmd = status & 0xf0;
              const nowMs = performance.now();
              if (cmd === 0x90 && data2 > 0) {
                if (sourceModeRef.current !== 'midi') {
                  sourceModeRef.current = 'midi';
                  setSourceMode('midi');
                  setMicStatus(`MIDI (${input.name ?? 'Piano'})`);
                }
                midiMidisRef.current.add(data1);
                syncCombinedActive();
                onNoteOnRef.current({
                  type: 'noteOn',
                  midi: data1,
                  name: midiToName(data1),
                  timeMs: nowMs,
                  velocity: data2 / 127,
                  confidence: 1,
                  centsOffset: 0,
                });
              } else if (cmd === 0x80 || (cmd === 0x90 && data2 === 0)) {
                midiMidisRef.current.delete(data1);
                syncCombinedActive();
                onNoteOffRef.current({
                  type: 'noteOff',
                  midi: data1,
                  name: midiToName(data1),
                  timeMs: nowMs,
                  velocity: 0,
                  confidence: 1,
                  centsOffset: 0,
                });
              }
            };
          });
          setMidiDeviceName(firstName);
          if (firstName && sourceModeRef.current === 'idle') {
            sourceModeRef.current = 'midi';
            setSourceMode('midi');
            setMicStatus(`MIDI (${firstName})`);
          }
        };
        bindInputs();
        access.onstatechange = bindInputs;
      })
      .catch(() => {
        // Web MIDI unavailable or denied — silently rely on acoustic mic
      });

    return () => {
      cancelled = true;
    };
  }, [syncCombinedActive]);

  // Automatic Native CoreMIDI (iOS/iPadOS USB-C & BLE MIDI) + Android USB-MIDI (MidiManager)
  useEffect(() => {
    if (Platform.OS === 'web' || !isNativeCoreMidiAvailable()) return;

    let cancelled = false;
    const msgSub = addNativeMidiMessageListener((msg) => {
      if (cancelled) return;
      const cmd = msg.status & 0xf0;
      const note = msg.data1;
      const vel = msg.data2;
      const nowMs = typeof performance !== 'undefined' ? performance.now() : Date.now();

      if (cmd === 0x90 && vel > 0) {
        if (sourceModeRef.current !== 'midi') {
          sourceModeRef.current = 'midi';
          setSourceMode('midi');
          setMicStatus(`MIDI (${msg.deviceName || 'Piano'})`);
        }
        setMidiDeviceName(msg.deviceName || 'USB MIDI Piano');
        midiMidisRef.current.add(note);
        syncCombinedActive();
        onNoteOnRef.current({
          type: 'noteOn',
          midi: note,
          name: midiToName(note),
          timeMs: nowMs,
          velocity: vel / 127,
          confidence: 1,
          centsOffset: 0,
        });
      } else if (cmd === 0x80 || (cmd === 0x90 && vel === 0)) {
        midiMidisRef.current.delete(note);
        syncCombinedActive();
        onNoteOffRef.current({
          type: 'noteOff',
          midi: note,
          name: midiToName(note),
          timeMs: nowMs,
          velocity: 0,
          confidence: 1,
          centsOffset: 0,
        });
      }
    });

    const devSub = addNativeMidiDevicesListener(({ devices }) => {
      if (cancelled) return;
      const first = devices.length > 0 ? devices[0] : null;
      setMidiDeviceName(first);
      if (first && sourceModeRef.current === 'idle') {
        sourceModeRef.current = 'midi';
        setSourceMode('midi');
        setMicStatus(`MIDI (${first})`);
      } else if (!first && sourceModeRef.current === 'midi') {
        midiMidisRef.current.clear();
        syncCombinedActive();
        sourceModeRef.current = isNativeRecordingRef.current ? 'mic' : 'idle';
        setSourceMode(sourceModeRef.current);
        setMicStatus(
          isNativeRecordingRef.current
            ? `Native Mic (${activeNativeSrRef.current / 1000} kHz)`
            : 'MIDI Disconnected',
        );
      }
    });

    startNativeMidiListening().then((devices) => {
      if (cancelled) return;
      const first = devices.length > 0 ? devices[0] : null;
      setMidiDeviceName(first);
      if (first && sourceModeRef.current === 'idle') {
        sourceModeRef.current = 'midi';
        setSourceMode('midi');
        setMicStatus(`MIDI (${first})`);
      }
    });

    return () => {
      cancelled = true;
      msgSub?.remove();
      devSub?.remove();
      stopNativeMidiListening();
    };
  }, [syncCombinedActive]);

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
    micStatus,
    micError,
    sampleRate,
    inputGain,
    echoGuard,
    activeMidis,
    liveChord,
    midiDeviceName,
    getTelemetry,
    subscribeTelemetry,
    startMic,
    stopAll,
    setInputGain,
    setEchoGuard,
    setExpectedMidis,
    applyCalibration,
    resetCalibration,
    startLiveSim,
    injectManualNoteOn,
    injectManualNoteOff,
  };
}
