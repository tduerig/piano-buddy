import { useCallback, useEffect, useRef, useState } from 'react';
import { Platform } from 'react-native';
import { AudioStudioModule, useAudioRecorder } from '@siteed/audio-studio';
import { DetectedChord, identifyChord, midiToName } from '../dsp/musicTheory';
import {
  DspFrameSnapshot,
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
  noiseFloorDb: number;
  estimatedA4Hz: number;
  activeMidis: number[];
  liveChord: DetectedChord | null;
  midiDeviceName: string | null;
  startMic: () => Promise<void>;
  stopAll: () => Promise<void>;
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
 * Universal low-latency audio & MIDI input hook for Piano Buddy:
 * - iOS/iPadOS & Android: native PCM mic streaming via `@siteed/audio-studio`
 *   using iOS `Measurement` mode (no voice AGC/noise-suppression killing piano sustain!)
 *   and zero-disk streaming (`output.primary.enabled = false`).
 * - Web: raw `getUserMedia` (AEC/NS/AGC disabled) at true hardware `AudioContext.sampleRate`
 *   plus automatic Web MIDI API detection for USB/Bluetooth digital pianos.
 * - Acoustic Sim Loop: streams realistic synthesized piano PCM through the EXACT same
 *   `PolyphonicPianoDetector` in real time so any room preset can be tested visually!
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
  const [noiseFloorDb, setNoiseFloorDb] = useState<number>(-72);
  const [estimatedA4Hz, setEstimatedA4Hz] = useState<number>(440);
  const [activeMidis, setActiveMidis] = useState<number[]>([]);
  const [liveChord, setLiveChord] = useState<DetectedChord | null>(null);
  const [midiDeviceName, setMidiDeviceName] = useState<string | null>(null);

  const recorder = useAudioRecorder();

  const onNoteOnRef = useRef(onNoteOn);
  const onNoteOffRef = useRef(onNoteOff);
  const onFrameRef = useRef(onFrame);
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
    (samples: Float32Array, sr: number) => {
      if (!detectorRef.current || detectorRef.current.sampleRate !== sr) {
        detectorRef.current = new PolyphonicPianoDetector({ sampleRate: sr });
        setSampleRate(sr);
      }

      const frames = detectorRef.current.processSamples(samples);
      if (frames.length === 0) return;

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
      const now = Date.now();
      if (now - lastUiSyncRef.current > 45 || latest.events.length > 0) {
        lastUiSyncRef.current = now;
        setRmsDb(latest.rmsDb);
        setNoiseFloorDb(latest.noiseFloorDb);
        setEstimatedA4Hz(latest.estimatedA4Hz);
        dspMidisRef.current = new Set(latest.activeNotes.map((n) => n.midi));
        syncCombinedActive();
      }
    },
    [syncCombinedActive],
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
  }, [midiDeviceName, recorder, stopSim, syncCombinedActive]);

  const startMic = useCallback(async () => {
    await stopAll();
    setMicError(null);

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
        detectorRef.current = new PolyphonicPianoDetector({ sampleRate: realSr });

        const source = ctx.createMediaStreamSource(stream);
        const processor = ctx.createScriptProcessor(1024, 1, 1);
        const silentGain = ctx.createGain();
        silentGain.gain.value = 0;

        processor.onaudioprocess = (ev) => {
          const input = ev.inputBuffer.getChannelData(0);
          feedFloatPcm(input, realSr);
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
      detectorRef.current = new PolyphonicPianoDetector({ sampleRate: targetSr });
      setSampleRate(targetSr);

      const result = await recorder.startRecording({
        sampleRate: targetSr,
        channels: 1,
        encoding: 'pcm_16bit',
        streamFormat: 'float32',
        interval: 22,
        keepAwake: true,
        enableProcessing: false,
        keepFullAnalysis: false,
        output: {
          primary: { enabled: false },
        },
        ios: {
          audioSession: {
            category: 'PlayAndRecord',
            mode: 'Measurement',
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
          feedFloatPcm(floatChunk, result?.sampleRate ?? targetSr);
        },
      });

      const actualSr = result?.sampleRate ?? targetSr;
      setSampleRate(actualSr);
      setSourceMode('mic');
      setMicStatus(`Native Mic (${actualSr / 1000} kHz)`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Native microphone failed to start.';
      setMicError(msg);
      setMicStatus('Mic Error');
    }
  }, [feedFloatPcm, recorder, stopAll]);

  /**
   * Streams realistic synthesized acoustic piano audio through PolyphonicPianoDetector
   * in real time so Tom can test Piano Buddy in any simulated room directly on the Grand Staff!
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

        detectorRef.current = new PolyphonicPianoDetector({ sampleRate: sr });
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
          feedFloatPcm(pcm.subarray(cursor, end), sr);
          cursor = end;
        }, chunkMs);
      });
    },
    [feedFloatPcm, stopAll, stopSim, syncCombinedActive],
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
    noiseFloorDb,
    estimatedA4Hz,
    activeMidis,
    liveChord,
    midiDeviceName,
    startMic,
    stopAll,
    startLiveSim,
    injectManualNoteOn,
    injectManualNoteOff,
  };
}
