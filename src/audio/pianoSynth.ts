import { Platform } from 'react-native';
import { midiToFreq } from '../dsp/musicTheory';
import { DEFAULT_CLASSIC_PIANO_SYNTH, SynthTimbreParams } from './dsp/instrumentProfile';
import {
  playNativeMetronomeClick,
  playNativePianoNote,
  setNativePianoTimbre,
  stopAllNativePianoNotes,
  stopNativePianoNote,
} from '../../modules/piano-synth';

/**
 * Universal polyphonic adaptive instrument synthesizer for touch-keyboard feedback,
 * metronome ticks, and Free Play Music Book replay:
 * - Native iOS/iPadOS & Android: low-latency 16-voice 6-harmonic additive synth (`modules/piano-synth`)
 * - Web: Web Audio API 6-harmonic additive synthesizer
 *
 * Automatically re-synthesizes playback using the player's learned live instrument timbre
 * (harmonics h1..h6, attack time, decay scale, brightness decay, and concert A4 tuning)!
 */
class WebPianoSynth {
  private ctx: AudioContext | null = null;
  private activeVoices = new Map<number, { gain: GainNode; oscs: OscillatorNode[] }>();
  private timbre: SynthTimbreParams = {
    ...DEFAULT_CLASSIC_PIANO_SYNTH,
    harmonics: [...DEFAULT_CLASSIC_PIANO_SYNTH.harmonics],
  };

  public setTimbreProfile(params: SynthTimbreParams): void {
    this.timbre = {
      harmonics: [...params.harmonics],
      attackSec: params.attackSec,
      decayScale: params.decayScale,
      brightnessDecay: params.brightnessDecay,
      a4Hz: params.a4Hz,
    };
    if (Platform.OS !== 'web') {
      setNativePianoTimbre(
        params.harmonics,
        params.attackSec,
        params.decayScale,
        params.brightnessDecay,
        params.a4Hz,
      );
    }
  }

  public getTimbreProfile(): SynthTimbreParams {
    return {
      ...this.timbre,
      harmonics: [...this.timbre.harmonics],
    };
  }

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
    const t = this.timbre;
    const f0 = midiToFreq(midi, t.a4Hz);
    const effDur = Math.max(0.2, Math.min(5.0, durationSec * t.decayScale));
    const attack = Math.max(0.004, Math.min(0.08, t.attackSec));

    const h = t.harmonics;
    const hSum = Math.max(1.0, h[0] + h[1] * 0.85 + h[2] * 0.72 + h[3] * 0.6 + h[4] * 0.5 + h[5] * 0.4);
    const norm = Math.min(0.95, 1.08 / hSum);

    const master = ctx.createGain();
    master.gain.setValueAtTime(0.0001, now);
    master.gain.linearRampToValueAtTime(Math.min(0.26, velocity * 0.24 * norm), now + attack);
    master.gain.exponentialRampToValueAtTime(0.0008, now + effDur);
    master.connect(ctx.destination);

    const oscs: OscillatorNode[] = [];
    const partialDecayMult = [1.0, 0.75, 0.58, 0.44, 0.34, 0.27];

    for (let k = 0; k < 6; k++) {
      const amp = h[k];
      if (amp <= 0.005) continue;
      const freq = f0 * (k + 1);
      if (freq >= ctx.sampleRate * 0.45) continue;
      const osc = ctx.createOscillator();
      const g = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(freq, now);
      g.gain.setValueAtTime(amp, now);
      if (k > 0) {
        const partialDur = Math.max(0.08, (effDur * partialDecayMult[k]) / Math.max(0.35, t.brightnessDecay));
        g.gain.exponentialRampToValueAtTime(Math.max(0.0005, amp * 0.04), now + partialDur);
      }
      osc.connect(g);
      g.connect(master);
      osc.start(now);
      osc.stop(now + Math.max(0.25, effDur + 0.15));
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
