import { identifyChord, midiToFreq, midiToName, nameToMidi } from '../src/dsp/musicTheory';
import { PolyphonicPianoDetector } from '../src/dsp/polyphonicDetector';
import {
  ACOUSTIC_ENVIRONMENTS,
  evaluateDetectorOnSong,
  renderAcousticPianoAudio,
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

  it('achieves high F1 across realistic room environments on Twinkle (Grand Staff)', () => {
    for (const env of ACOUSTIC_ENVIRONMENTS) {
      const res = evaluateDetectorOnSong(SONG_TWINKLE, env);
      // Log benchmark matrix so every test run reports real numbers
      console.log(
        `[DSP Bench] ${res.songId} | ${env.id.padEnd(21)} | F1=${(res.f1 * 100).toFixed(1)}% P=${(res.precision * 100).toFixed(1)}% R=${(res.recall * 100).toFixed(1)}% | TP=${res.truePositives}/${res.expectedCount} FP=${res.falsePositives} OctErr=${res.octaveErrors} | Lat=${res.meanLatencyMs.toFixed(0)}ms`,
      );
      expect(res.f1).toBeGreaterThanOrEqual(0.85);
      expect(res.meanLatencyMs).toBeLessThanOrEqual(95);
    }
  });

  it('achieves strong polyphonic F1 on Four-Chord Groove (4-note two-hand chords)', () => {
    const clean = evaluateDetectorOnSong(SONG_CHORD_PROGRESSION, ACOUSTIC_ENVIRONMENTS[0]);
    const livingRoom = evaluateDetectorOnSong(SONG_CHORD_PROGRESSION, ACOUSTIC_ENVIRONMENTS[1]);
    console.log(
      `[DSP Bench] ${clean.songId} | studio_48k            | F1=${(clean.f1 * 100).toFixed(1)}% P=${(clean.precision * 100).toFixed(1)}% R=${(clean.recall * 100).toFixed(1)}% | TP=${clean.truePositives}/${clean.expectedCount} FP=${clean.falsePositives}`,
    );
    console.log(
      `[DSP Bench] ${livingRoom.songId} | living_room_upright   | F1=${(livingRoom.f1 * 100).toFixed(1)}% P=${(livingRoom.precision * 100).toFixed(1)}% R=${(livingRoom.recall * 100).toFixed(1)}% | TP=${livingRoom.truePositives}/${livingRoom.expectedCount} FP=${livingRoom.falsePositives}`,
    );
    expect(clean.f1).toBeGreaterThanOrEqual(0.85);
    expect(livingRoom.f1).toBeGreaterThanOrEqual(0.80);
  });

  it('handles Ode to Joy & Minuet in G (two-hand + F# key signature) reliably', () => {
    const ode = evaluateDetectorOnSong(SONG_ODE_TO_JOY, ACOUSTIC_ENVIRONMENTS[1]);
    const minuet = evaluateDetectorOnSong(SONG_MINUET_G, ACOUSTIC_ENVIRONMENTS[2]); // old detuned piano!
    console.log(
      `[DSP Bench] ${ode.songId} | living_room_upright   | F1=${(ode.f1 * 100).toFixed(1)}% P=${(ode.precision * 100).toFixed(1)}% R=${(ode.recall * 100).toFixed(1)}%`,
    );
    console.log(
      `[DSP Bench] ${minuet.songId} | old_detuned_piano     | F1=${(minuet.f1 * 100).toFixed(1)}% P=${(minuet.precision * 100).toFixed(1)}% R=${(minuet.recall * 100).toFixed(1)}%`,
    );
    expect(ode.f1).toBeGreaterThanOrEqual(0.85);
    expect(minuet.f1).toBeGreaterThanOrEqual(0.80);
  });
});
