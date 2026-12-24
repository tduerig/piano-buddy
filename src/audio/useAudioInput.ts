import { useCallback, useEffect, useRef, useState } from 'react';
import { Platform } from 'react-native';
import AsyncStorage from '@react-native-async-storage/async-storage';
import { AudioStudioModule, useAudioRecorder } from '@siteed/audio-studio';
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

export type InputSourceMode = 'idle' | 'mic' | 'sim' | 'midi';

const STORAGE_KEY_AUDIO_CAL = 'piano_remora_audio_cal_v1';
const DEFAULT_GAIN_BY_PLATFORM = Platform.OS === 'ios' ? 2.5 : 1.0;

export interface AudioCalibrationSettings {
  inputGain: number; // 0.5 .. 12.0
  echoGuard: EchoGuardLevel;
  a4Hz: number; // 420 .. 462
}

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
  rmsDb: number;
  rawRmsDb: number;
  rawPeak: number;
  chunksReceived: number;
  noiseFloorDb: number;
  estimatedA4Hz: number;
  inputGain: number;
  echoGuard: EchoGuardLevel;
  activeMidis: number[];
  liveChord: DetectedChord | null;
  midiDeviceName: string | null;
  startMic: () => Promise<void>;
  stopAll: () => Promise<void>;
  setInputGain: (gain: number) => void;
  setEchoGuard: (level: EchoGuardLevel) => void;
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

function clampGain(g: number): number {
  if (!Number.isFinite(g)) return DEFAULT_GAIN_BY_PLATFORM;
  return Math.round(Math.max(0.5, Math.min(12, g)) * 10) / 10;
}

function clampA4(hz: number): number {
  if (!Number.isFinite(hz)) return 440;
  return Math.round(Math.max(420, Math.min(462, hz)) * 10) / 10;
}

/**
 * Applies software mic gain linearly below 0.85 and soft-limits above 0.85 so boosted
 * iPad / distant piano audio reaches the DSP sweet spot without harsh clipping harmonics.
 */
function applyGainWithSoftCeiling(samples: Float32Array, gain: number): Float32Array {
  if (Math.abs(gain - 1.0) < 0.01) return samples;
  const out = new Float32Array(samples.length);
  for (let i = 0; i < samples.length; i++) {
    const v = samples[i] * gain;
    const absV = Math.abs(v);
    if (absV <= 0.85) {
      out[i] = v;
    } else {
      const sign = v < 0 ? -1 : 1;
      out[i] = sign * (0.85 + 0.13 * Math.tanh((absV - 0.85) / 0.13));
    }
  }
  return out;
}

function decodeBase64Pcm16ToFloat32(base64: string): Float32Array {
  const binary =
    typeof atob === 'function'
      ? atob(base64)
      : Buffer.from(base64, 'base64').toString('binary');
  const byteLen = binary.length;
  const sampleCount = byteLen >> 1;
  const out = new Float32Array(sampleCount);
  for (let i = 0; i < sampleCount; i++) {
    const lo = binary.charCodeAt(i * 2);
    const hi = binary.charCodeAt(i * 2 + 1);
    let val = (hi << 8) | lo;
    if (val >= 0x8000) val -= 0x10000;
    out[i] = val / 32768;
  }
  return out;
}

/**
 * Universal low-latency audio & MIDI input hook for Piano Remora:
 * - iPadOS / iOS: `@siteed/audio-studio` using `PlayAndRecord` + `Default` mode (full iPad MEMS
 *   preamp sensitivity without Measurement-mode -20 dB attenuation or keepAwake `.duckOthers`),
 *   battle-tested `raw` PCM16 streaming, and software gain with soft ceiling.
 * - Android: zero-base64 `float32` JSI PCM streaming via `AudioRecord` (display wake-lock is
 *   handled separately by `expo-keep-awake`).
 * - Web: raw `getUserMedia` (AEC/NS/AGC disabled) at hardware `AudioContext.sampleRate` + Web MIDI.
 * - Acoustic Sim Loop: streams synthesized piano PCM through the exact same `PolyphonicPianoDetector`.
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
  const [rmsDb, setRmsDb] = useState<number>(-72);
  const [rawRmsDb, setRawRmsDb] = useState<number>(-72);
  const [rawPeak, setRawPeak] = useState<number>(0);
  const [chunksReceived, setChunksReceived] = useState<number>(0);
  const [noiseFloorDb, setNoiseFloorDb] = useState<number>(-72);
  const [estimatedA4Hz, setEstimatedA4Hz] = useState<number>(440);
  const [inputGain, setInputGainState] = useState<number>(DEFAULT_GAIN_BY_PLATFORM);
  const [echoGuard, setEchoGuardState] = useState<EchoGuardLevel>('standard');
  const [activeMidis, setActiveMidis] = useState<number[]>([]);
  const [liveChord, setLiveChord] = useState<DetectedChord | null>(null);
  const [midiDeviceName, setMidiDeviceName] = useState<string | null>(null);

  const recorder = useAudioRecorder();

  const onNoteOnRef = useRef(onNoteOn);
  const onNoteOffRef = useRef(onNoteOff);
  const onFrameRef = useRef(onFrame);
  const inputGainRef = useRef(inputGain);
  const echoGuardRef = useRef<EchoGuardLevel>(echoGuard);
  const calibratedA4Ref = useRef<number>(440);
  const chunkCountRef = useRef<number>(0);
  useEffect(() => {
    onNoteOnRef.current = onNoteOn;
    onNoteOffRef.current = onNoteOff;
    onFrameRef.current = onFrame;
  });

  const detectorRef = useRef<PolyphonicPianoDetector | null>(null);
  const webCleanupRef = useRef<(() => void) | null>(null);
  const simTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const simAudioStopRef = useRef<(() => void) | null>(null);
  const manualMidisRef = useRef<Set<number>>(new Set());
  const midiMidisRef = useRef<Set<number>>(new Set());
  const dspMidisRef = useRef<Set<number>>(new Set());
  const lastUiSyncRef = useRef<number>(0);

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
        setInputGainState(g);
        setEchoGuardState(eg);
        setEstimatedA4Hz(a4);
      })
      .catch(() => {});
  }, []);

  const createDetector = useCallback((sr: number, useCalibratedEchoGuard = true) => {
    return new PolyphonicPianoDetector({
      sampleRate: sr,
      echoGuard: useCalibratedEchoGuard ? echoGuardRef.current : 'standard',
      a4Hz: useCalibratedEchoGuard ? calibratedA4Ref.current : 440,
    });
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
      setEstimatedA4Hz(a4);
      if (detectorRef.current) {
        detectorRef.current = new PolyphonicPianoDetector({
          sampleRate: detectorRef.current.sampleRate,
          echoGuard: eg,
          a4Hz: a4,
        });
      }
      persistCalibration({ inputGain: g, echoGuard: eg, a4Hz: a4 });
    },
    [persistCalibration],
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
    setActiveMidis(list);
    setLiveChord(identifyChord(list));
  }, []);

  const feedFloatPcm = useCallback(
    (samples: Float32Array, sr: number, applyMicGain = true) => {
      if (samples.length === 0) return;

      // Measure raw pre-gain peak & RMS for Calibrator diagnostics
      let peak = 0;
      let sumSq = 0;
      for (let i = 0; i < samples.length; i++) {
        const s = samples[i];
        const a = Math.abs(s);
        if (a > peak) peak = a;
        sumSq += s * s;
      }
      const chunkRawRms = Math.sqrt(sumSq / samples.length);
      const chunkRawRmsDb = 20 * Math.log10(Math.max(chunkRawRms, 1e-6));
      chunkCountRef.current += 1;

      if (!detectorRef.current || detectorRef.current.sampleRate !== sr) {
        detectorRef.current = createDetector(sr, applyMicGain);
        setSampleRate(sr);
      }

      const processed = applyMicGain
        ? applyGainWithSoftCeiling(samples, inputGainRef.current)
        : samples;

      const frames = detectorRef.current.processSamples(processed);
      const now = Date.now();

      if (frames.length === 0) {
        if (now - lastUiSyncRef.current > 65) {
          lastUiSyncRef.current = now;
          setRawPeak(peak);
          setRawRmsDb(chunkRawRmsDb);
          setChunksReceived(chunkCountRef.current);
        }
        return;
      }

      for (const frame of frames) {
        for (const ev of frame.events) {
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
      if (now - lastUiSyncRef.current > 45 || latest.events.length > 0) {
        lastUiSyncRef.current = now;
        setRawPeak(peak);
        setRawRmsDb(chunkRawRmsDb);
        setChunksReceived(chunkCountRef.current);
        setRmsDb(latest.rmsDb);
        setNoiseFloorDb(latest.noiseFloorDb);
        setEstimatedA4Hz(latest.estimatedA4Hz);
        dspMidisRef.current = new Set(latest.activeNotes.map((n) => n.midi));
        syncCombinedActive();
      }
    },
    [createDetector, syncCombinedActive],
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
    if (Platform.OS !== 'web' && recorder.isRecording) {
      try {
        await recorder.stopRecording();
      } catch {
        // ignore stop errors when already stopped
      }
    }
    dspMidisRef.current.clear();
    detectorRef.current?.reset();
    syncCombinedActive();
    setSourceMode(midiDeviceName ? 'midi' : 'idle');
    setMicStatus(midiDeviceName ? 'MIDI Ready' : 'Standby');
    setRmsDb(-72);
    setRawRmsDb(-72);
    setRawPeak(0);
  }, [midiDeviceName, recorder, stopSim, syncCombinedActive]);

  const startMic = useCallback(async () => {
    await stopAll();
    setMicError(null);
    chunkCountRef.current = 0;
    setChunksReceived(0);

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

    // Native iPad / iOS / Android PCM stream via @siteed/audio-studio
    try {
      const perm = await AudioStudioModule.requestPermissionsAsync();
      if (!perm.granted) {
        setMicError('Microphone permission was denied. Enable it in Settings to hear your piano.');
        setMicStatus('Permission Denied');
        return;
      }

      const targetSr = 48000;
      let activeSr = targetSr;
      detectorRef.current = createDetector(targetSr, true);
      setSampleRate(targetSr);

      const result = await recorder.startRecording({
        sampleRate: targetSr,
        channels: 1,
        encoding: 'pcm_16bit',
        // Android uses zero-base64 JSI Float32Array; iOS uses battle-tested base64 PCM16
        streamFormat: Platform.OS === 'android' ? 'float32' : 'raw',
        interval: Platform.OS === 'ios' ? 40 : 22,
        // Display wake-lock is handled by expo-keep-awake (avoids iOS AudioStreamManager injecting .duckOthers!)
        keepAwake: false,
        enableProcessing: false,
        keepFullAnalysis: false,
        output: {
          primary: { enabled: false },
        },
        ios: {
          audioSession: {
            category: 'PlayAndRecord',
            // Default mode preserves full iPad MEMS mic preamp sensitivity (Measurement mode drops gain ~20 dB!)
            mode: 'Default',
            categoryOptions: ['DefaultToSpeaker', 'MixWithOthers'],
          },
        },
        android: {
          audioFocusStrategy: 'interactive',
        },
        onAudioStream: async (event) => {
          const raw = event.data;
          let floatChunk: Float32Array;
          if (raw instanceof Float32Array) {
            floatChunk = raw;
          } else if (Array.isArray(raw)) {
            floatChunk = Float32Array.from(raw);
          } else if (raw instanceof Int16Array) {
            floatChunk = new Float32Array(raw.length);
            for (let i = 0; i < raw.length; i++) floatChunk[i] = raw[i] / 32768;
          } else if (typeof raw === 'string' && raw.length > 0) {
            floatChunk = decodeBase64Pcm16ToFloat32(raw);
          } else {
            return;
          }
          feedFloatPcm(floatChunk, activeSr, true);
        },
      });

      activeSr = result?.sampleRate || targetSr;
      if (detectorRef.current && detectorRef.current.sampleRate !== activeSr) {
        detectorRef.current = createDetector(activeSr, true);
      }
      setSampleRate(activeSr);
      setSourceMode('mic');
      setMicStatus(`Native Mic (${activeSr / 1000} kHz)`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Native microphone failed to start.';
      setMicError(msg);
      setMicStatus('Mic Error');
    }
  }, [createDetector, feedFloatPcm, recorder, stopAll]);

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

  useEffect(() => {
    return () => {
      stopSim();
      webCleanupRef.current?.();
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
    rmsDb,
    rawRmsDb,
    rawPeak,
    chunksReceived,
    noiseFloorDb,
    estimatedA4Hz,
    inputGain,
    echoGuard,
    activeMidis,
    liveChord,
    midiDeviceName,
    startMic,
    stopAll,
    setInputGain,
    setEchoGuard,
    applyCalibration,
    resetCalibration,
    startLiveSim,
    injectManualNoteOn,
    injectManualNoteOff,
  };
}
