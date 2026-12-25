import { Platform } from 'react-native';
import { midiToFreq } from '../dsp/musicTheory';
import {
  playNativeMetronomeClick,
  playNativePianoNote,
  stopAllNativePianoNotes,
  stopNativePianoNote,
} from '../../modules/piano-synth';

/**
 * Universal polyphonic piano synthesizer for touch-keyboard feedback,
 * metronome ticks, and Free Play Music Book replay:
 * - Native iOS/iPadOS & Android: low-latency 16-voice additive synth (`modules/piano-synth`)
 * - Web: Web Audio API additive synthesizer
 */
class WebPianoSynth {
  private ctx: AudioContext | null = null;
  private activeVoices = new Map<number, { gain: GainNode; oscs: OscillatorNode[] }>();

  private ensureContext(): AudioContext | null {
    if (Platform.OS !== 'web' || typeof window === 'undefined') return null;
    if (!this.ctx) {
      const AC = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      if (!AC) return null;
      this.ctx = new AC();
    }
    if (this.ctx.state === 'suspended') {
      this.ctx.resume().catch(() => {});
    }
    return this.ctx;
  }

  public playNote(midi: number, velocity = 0.75, durationSec = 0.7): void {
    if (Platform.OS !== 'web') {
      playNativePianoNote(midi, velocity, durationSec);
      return;
    }

    const ctx = this.ensureContext();
    if (!ctx) return;

    this.stopNote(midi);
    const now = ctx.currentTime;
    const f0 = midiToFreq(midi);
    const master = ctx.createGain();
    master.gain.setValueAtTime(0.0001, now);
    master.gain.linearRampToValueAtTime(Math.min(0.24, velocity * 0.22), now + 0.008);
    master.gain.exponentialRampToValueAtTime(0.0008, now + Math.max(0.2, durationSec));
    master.connect(ctx.destination);

    const oscs: OscillatorNode[] = [];
    const partials: Array<[number, number, OscillatorType]> = [
      [1, 1.0, 'triangle'],
      [2, 0.42, 'sine'],
      [3, 0.18, 'sine'],
    ];

    for (const [mult, amp, type] of partials) {
      if (f0 * mult >= ctx.sampleRate * 0.45) continue;
      const osc = ctx.createOscillator();
      const g = ctx.createGain();
      osc.type = type;
      osc.frequency.setValueAtTime(f0 * mult, now);
      g.gain.setValueAtTime(amp, now);
      osc.connect(g);
      g.connect(master);
      osc.start(now);
      osc.stop(now + Math.max(0.25, durationSec + 0.15));
      oscs.push(osc);
    }

    this.activeVoices.set(midi, { gain: master, oscs });
  }

  public stopNote(midi: number): void {
    if (Platform.OS !== 'web') {
      stopNativePianoNote(midi);
      return;
    }

    const voice = this.activeVoices.get(midi);
    if (!voice || !this.ctx) return;
    const now = this.ctx.currentTime;
    try {
      voice.gain.gain.cancelScheduledValues(now);
      voice.gain.gain.setTargetAtTime(0.0001, now, 0.03);
      for (const osc of voice.oscs) {
        osc.stop(now + 0.12);
      }
    } catch {
      // ignore already-stopped voices
    }
    this.activeVoices.delete(midi);
  }

  public stopAll(): void {
    if (Platform.OS !== 'web') {
      stopAllNativePianoNotes();
      return;
    }
    for (const midi of Array.from(this.activeVoices.keys())) {
      this.stopNote(midi);
    }
  }

  public playMetronomeClick(isDownbeat: boolean): void {
    if (Platform.OS !== 'web') {
      playNativeMetronomeClick(isDownbeat);
      return;
    }

    const ctx = this.ensureContext();
    if (!ctx) return;
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(isDownbeat ? 1180 : 840, now);
    gain.gain.setValueAtTime(0.09, now);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.045);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.05);
  }

  public playPcmBuffer(pcm: Float32Array, sampleRate: number): (() => void) | null {
    const ctx = this.ensureContext();
    if (!ctx) return null;
    const buffer = ctx.createBuffer(1, pcm.length, sampleRate);
    buffer.getChannelData(0).set(pcm);
    const src = ctx.createBufferSource();
    src.buffer = buffer;
    const gain = ctx.createGain();
    gain.gain.value = 0.7;
    src.connect(gain);
    gain.connect(ctx.destination);
    src.start();
    return () => {
      try {
        src.stop();
      } catch {
        // ignore
      }
    };
  }
}

export const webPianoSynth = new WebPianoSynth();
