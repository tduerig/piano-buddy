import { identifyChord, midiToFreq, midiToName, nameToMidi } from '../src/dsp/musicTheory';
import { PolyphonicPianoDetector } from '../src/dsp/polyphonicDetector';
import {
  ACOUSTIC_ENVIRONMENTS,
  evaluateDetectorOnSong,
  renderAcousticPianoAudio,
  renderBarChatterOnly,
} from '../src/sim/acousticPianoSim';
import {
  SONG_CHORD_PROGRESSION,
  SONG_MINUET_G,
  SONG_ODE_TO_JOY,
  SONG_TWINKLE,
} from '../src/songs/library';

describe('Music Theory & Chord Recognition', () => {
  it('converts note names and MIDI numbers accurately', () => {
    expect(nameToMidi('A4')).toBe(69);
    expect(nameToMidi('C4')).toBe(60);
    expect(nameToMidi('Bb4')).toBe(70);
    expect(midiToName(60)).toBe('C4');
    expect(Math.round(midiToFreq(69))).toBe(440);
  });

  it('recognizes triads, inversions, and 7th chords', () => {
    expect(identifyChord([60, 64, 67])?.symbol).toBe('C');
    expect(identifyChord([64, 67, 72])?.symbol).toBe('C/E');
    expect(identifyChord([57, 60, 64])?.symbol).toBe('Am');
    expect(identifyChord([55, 59, 62, 65])?.symbol).toBe('G7');
  });
});

describe('Polyphonic Acoustic Piano DSP Benchmarks', () => {
  it('accurately detects a 3-note chord simultaneously at 48 kHz (no hardcoded 44.1kHz shift)', () => {
    const env = ACOUSTIC_ENVIRONMENTS[0]; // studio_48k
    const pcm = renderAcousticPianoAudio(
      [
        { midi: 60, startSec: 0, durationSec: 0.8 }, // C4
        { midi: 64, startSec: 0, durationSec: 0.8 }, // E4
        { midi: 67, startSec: 0, durationSec: 0.8 }, // G4
      ],
      env,
      { leadInSec: 0.3, tailPadSec: 0.3, seed: 42 },
    );

    const detector = new PolyphonicPianoDetector({ sampleRate: 48000 });
    const heard = new Set<number>();
    let detectedChordSymbol: string | null = null;

    for (let i = 0; i < pcm.length; i += 512) {
      const frames = detector.processSamples(pcm.subarray(i, i + 512));
      for (const f of frames) {
        for (const ev of f.events) {
          if (ev.type === 'noteOn') heard.add(ev.midi);
        }
        if (f.chord && f.chord.symbol === 'C') {
          detectedChordSymbol = f.chord.symbol;
        }
      }
    }

    expect(heard.has(60)).toBe(true);
    expect(heard.has(64)).toBe(true);
    expect(heard.has(67)).toBe(true);
    expect(detectedChordSymbol).toBe('C');
  });

  it('detects repeated identical notes even with acoustic sustain overlap', () => {
    const env = ACOUSTIC_ENVIRONMENTS.find((e) => e.id === 'sustain_pedal_legato')!;
    const pcm = renderAcousticPianoAudio(
      [
        { midi: 60, startSec: 0.0, durationSec: 0.42 },
        { midi: 60, startSec: 0.5, durationSec: 0.42 },
        { midi: 60, startSec: 1.0, durationSec: 0.42 },
      ],
      env,
      { leadInSec: 0.35, tailPadSec: 0.4, seed: 99 },
    );

    const detector = new PolyphonicPianoDetector({ sampleRate: env.sampleRate });
    const c4Onsets: number[] = [];
    for (let i = 0; i < pcm.length; i += 512) {
      for (const f of detector.processSamples(pcm.subarray(i, i + 512))) {
        for (const ev of f.events) {
          if (ev.type === 'noteOn' && ev.midi === 60) {
            c4Onsets.push(ev.timeMs);
          }
        }
      }
    }

    expect(c4Onsets.length).toBeGreaterThanOrEqual(3);
  });

  it('rejects pure noisy bar chatter, talking voices, and glass clinks when NO piano is played', () => {
    const barEnv = ACOUSTIC_ENVIRONMENTS.find((e) => e.id === 'noisy_bar_honkytonk')!;
    const rowdyEnv = ACOUSTIC_ENVIRONMENTS.find((e) => e.id === 'loud_bar_speech_storm')!;

    for (const env of [barEnv, rowdyEnv]) {
      const pcm = renderBarChatterOnly(6.0, env, 9001);
      const detector = new PolyphonicPianoDetector({ sampleRate: env.sampleRate });
      const falseNotes: string[] = [];
      for (let i = 0; i < pcm.length; i += 512) {
        for (const f of detector.processSamples(pcm.subarray(i, i + 512))) {
          for (const ev of f.events) {
            if (ev.type === 'noteOn') falseNotes.push(`${ev.name}@${Math.round(ev.timeMs)}ms`);
          }
        }
      }
      console.log(
        `[DSP Torture] chatter-only  | ${env.id.padEnd(22)} | FalseNotes=${falseNotes.length} ${falseNotes.slice(0, 8).join(', ')}`,
      );
      expect(falseNotes.length).toBeLessThanOrEqual(2);
    }
  });

  it('achieves high F1 across ALL 8 room environments (including noisy bars & -32c honky-tonk) on Twinkle', () => {
    for (const env of ACOUSTIC_ENVIRONMENTS) {
      const res = evaluateDetectorOnSong(SONG_TWINKLE, env);
      console.log(
        `[DSP Bench] ${res.songId} | ${env.id.padEnd(22)} | F1=${(res.f1 * 100).toFixed(1)}% P=${(res.precision * 100).toFixed(1)}% R=${(res.recall * 100).toFixed(1)}% | TP=${res.truePositives}/${res.expectedCount} FP=${res.falsePositives} OctErr=${res.octaveErrors} | Lat=${res.meanLatencyMs.toFixed(0)}ms A4=${res.estimatedA4Hz.toFixed(1)}Hz`,
      );
      const minF1 = env.id.includes('bar') ? 0.85 : 0.90;
      expect(res.f1).toBeGreaterThanOrEqual(minF1);
      expect(res.meanLatencyMs).toBeLessThanOrEqual(95);
    }
  });

  it('achieves strong polyphonic F1 on Four-Chord Groove (clean, living room & noisy bar)', () => {
    const envs = [
      ACOUSTIC_ENVIRONMENTS[0], // studio_48k
      ACOUSTIC_ENVIRONMENTS[1], // living_room_upright
      ACOUSTIC_ENVIRONMENTS.find((e) => e.id === 'noisy_bar_honkytonk')!,
    ];
    for (const env of envs) {
      const res = evaluateDetectorOnSong(SONG_CHORD_PROGRESSION, env);
      console.log(
        `[DSP Bench] ${res.songId} | ${env.id.padEnd(22)} | F1=${(res.f1 * 100).toFixed(1)}% P=${(res.precision * 100).toFixed(1)}% R=${(res.recall * 100).toFixed(1)}% | TP=${res.truePositives}/${res.expectedCount} FP=${res.falsePositives} A4=${res.estimatedA4Hz.toFixed(1)}Hz`,
      );
      const minF1 = env.id.includes('bar') ? 0.80 : 0.85;
      expect(res.f1).toBeGreaterThanOrEqual(minF1);
    }
  });

  it('handles Ode to Joy & Minuet in G in living room, detuned upright, and noisy bar', () => {
    const odeLiving = evaluateDetectorOnSong(SONG_ODE_TO_JOY, ACOUSTIC_ENVIRONMENTS[1]);
    const odeBar = evaluateDetectorOnSong(
      SONG_ODE_TO_JOY,
      ACOUSTIC_ENVIRONMENTS.find((e) => e.id === 'noisy_bar_honkytonk')!,
    );
    const minuetDetuned = evaluateDetectorOnSong(SONG_MINUET_G, ACOUSTIC_ENVIRONMENTS[2]);

    for (const res of [odeLiving, odeBar, minuetDetuned]) {
      console.log(
        `[DSP Bench] ${res.songId.padEnd(13)} | ${res.envId.padEnd(22)} | F1=${(res.f1 * 100).toFixed(1)}% P=${(res.precision * 100).toFixed(1)}% R=${(res.recall * 100).toFixed(1)}% | TP=${res.truePositives}/${res.expectedCount} FP=${res.falsePositives} A4=${res.estimatedA4Hz.toFixed(1)}Hz`,
      );
    }
    expect(odeLiving.f1).toBeGreaterThanOrEqual(0.88);
    expect(odeBar.f1).toBeGreaterThanOrEqual(0.84);
    expect(minuetDetuned.f1).toBeGreaterThanOrEqual(0.88);
  });
});
