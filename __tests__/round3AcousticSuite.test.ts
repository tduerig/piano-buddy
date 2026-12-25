import { MidiSustainState } from '../modules/piano-midi/sustainState';
import { AcousticPolyphonicEngine, CqtVoiceNoteEvent, DetectedVoiceEvent } from '../src/audio/dsp';
import { midiToName, nameToMidi } from '../src/dsp/musicTheory';
import { evaluateScorePerformance, hasSubsetChordSatisfaction } from '../src/engine/practiceEngine';
import { SheetNote, SheetSong } from '../src/songs/types';

interface SynthStrike {
  midi: number;
  startSec: number;
  decaySec: number;
  velocity?: number;
  /** Optional 2f0/1f0 amplitude ratio (2.0 = +6 dB louder 2nd harmonic than fundamental!) */
  k2Ratio?: number;
  /** Optional 3f0/1f0 amplitude ratio */
  k3Ratio?: number;
  /** Inharmonicity coefficient B (default 0.00018, piano-like) */
  B?: number;
}

/**
 * Deterministic 48 kHz acoustic instrument synthesizer modeling:
 * - Inharmonic partials n=1..8 (B in [0, 0.0004])
 * - Realistic bass weak-1f0 / strong-2f0 (+6 dB) acoustic radiation
 * - Digital piano speaker roll-off above 500 Hz
 * - -45 dB room pink noise floor
 */
function synthAcoustic48k(
  strikes: SynthStrike[],
  totalSec: number,
  options?: { seed?: number; noiseAmp?: number; speakerRolloff?: boolean },
): Float32Array {
  const sr = 48000;
  const totalSamples = Math.ceil(totalSec * sr);
  const pcm = new Float32Array(totalSamples);
  const speakerRolloff = options?.speakerRolloff ?? true;

  // Deterministic PRNG + pink noise (-45 dB default)
  let seed = (options?.seed ?? 3001) >>> 0;
  const nextRand = () => {
    seed = (1664525 * seed + 1013904223) >>> 0;
    return (seed / 0xffffffff) * 2 - 1;
  };
  const noiseAmp = options?.noiseAmp ?? 0.0018;
  let b0 = 0;
  let b1 = 0;
  let b2 = 0;
  for (let i = 0; i < totalSamples; i++) {
    const w = nextRand();
    b0 = 0.997 * b0 + w * 0.029;
    b1 = 0.985 * b1 + w * 0.032;
    b2 = 0.950 * b2 + w * 0.048;
    pcm[i] = (b0 + b1 + b2 + w * 0.015) * noiseAmp;
  }

  for (const st of strikes) {
    const f0 = 440 * Math.pow(2, (st.midi - 69) / 12);
    const vel = st.velocity ?? 0.82;
    const B = st.B ?? 0.00018;
    const startIdx = Math.max(0, Math.floor(st.startSec * sr));
    const renderDur = Math.min(totalSec - st.startSec, st.decaySec * 2.6 + 0.12);
    const len = Math.max(0, Math.floor(renderDur * sr));

    // Natural piano/instrument partial weights (bass can radiate 2f0 louder than 1f0!)
    const k2 = st.k2Ratio ?? (st.midi <= 59 ? 1.35 : 0.72);
    const k3 = st.k3Ratio ?? (st.midi <= 59 ? 0.82 : 0.44);
    const baseWeights = [1.0, k2, k3, 0.34, 0.22, 0.14, 0.09, 0.05];

    // Upper-register speaker attenuation (-4.5 dB/octave above 600 Hz)
    const speakerGain =
      speakerRolloff && f0 > 600 ? Math.pow(600 / f0, 0.72) : 1.0;

    // Normalize per-note peak so gain stays realistic across chords & weak-1f0 tests
    const weightNorm = 1 / Math.max(1.0, k2);
    const ampScale = 0.24 * vel * speakerGain * weightNorm;

    for (let i = 0; i < len; i++) {
      const idx = startIdx + i;
      if (idx >= totalSamples) break;
      const t = i / sr;
      const attack = t < 0.005 ? t / 0.005 : 1.0;
      const env = Math.exp(-t / st.decaySec);
      let s = 0;
      for (let k = 1; k <= 8; k++) {
        const fk = k * f0 * Math.sqrt(1 + B * k * k);
        if (fk >= sr * 0.46) break;
        const partialDecay = Math.exp(-t * (0.45 * (k - 1)));
        s += baseWeights[k - 1] * partialDecay * Math.sin(2 * Math.PI * fk * t);
      }
      pcm[idx] += s * attack * env * ampScale;
    }
  }

  return pcm;
}

function runCqtEngine(
  pcm: Float32Array,
  options?: { sampleRate?: number; hopSize?: number; expectedMidis?: number[] },
): { events: CqtVoiceNoteEvent[]; voices: DetectedVoiceEvent[] } {
  const sr = options?.sampleRate ?? 48000;
  const hopSize = options?.hopSize ?? 768; // 16ms @ 48kHz (iOS/Android real-time hop!)
  const engine = new AcousticPolyphonicEngine({ sampleRate: sr, hopSize });
  if (options?.expectedMidis) {
    engine.setExpectedMidis(options.expectedMidis);
  }
  const events: CqtVoiceNoteEvent[] = [];
  const voices: DetectedVoiceEvent[] = [];

  for (let i = 0; i < pcm.length; i += hopSize) {
    const end = Math.min(pcm.length, i + hopSize);
    const frames = engine.processSamples(pcm.subarray(i, end));
    for (const f of frames) {
      for (const ev of f.events) {
        events.push(ev);
        if (ev.type === 'noteOn' && (ev as CqtVoiceNoteEvent).voice) {
          voices.push((ev as CqtVoiceNoteEvent).voice!);
        }
      }
    }
  }
  return { events, voices };
}

/**
 * Full 42-note A-B-A two-hand Twinkle Twinkle Little Star score
 * (14-note A + 14-note B + 14-note A melody + bass accompaniment = 42 notes total,
 * matching the 0/42 score tested on iPad!).
 */
function buildTwinkle42TwoHandSong(): SheetSong {
  const raw: Array<[string, number, number, 'treble' | 'bass']> = [
    // Section A (Measures 1-4: 20 notes)
    ['C3', 0, 2, 'bass'], ['C4', 0, 1, 'treble'],
    ['C4', 1, 1, 'treble'],
    ['G3', 2, 2, 'bass'], ['G4', 2, 1, 'treble'],
    ['G4', 3, 1, 'treble'],
    ['F3', 4, 2, 'bass'], ['A4', 4, 1, 'treble'],
    ['A4', 5, 1, 'treble'],
    ['C3', 6, 2, 'bass'], ['G4', 6, 2, 'treble'],
    ['F3', 8, 2, 'bass'], ['F4', 8, 1, 'treble'],
    ['F4', 9, 1, 'treble'],
    ['C3', 10, 2, 'bass'], ['E4', 10, 1, 'treble'],
    ['E4', 11, 1, 'treble'],
    ['G3', 12, 2, 'bass'], ['D4', 12, 1, 'treble'],
    ['D4', 13, 1, 'treble'],
    ['C3', 14, 2, 'bass'], ['C4', 14, 2, 'treble'],

    // Section B (Measures 5-8: 20 notes -> total 42!)
    ['C3', 16, 2, 'bass'], ['G4', 16, 1, 'treble'],
    ['G4', 17, 1, 'treble'],
    ['F3', 18, 2, 'bass'], ['F4', 18, 1, 'treble'],
    ['F4', 19, 1, 'treble'],
    ['C3', 20, 2, 'bass'], ['E4', 20, 1, 'treble'],
    ['E4', 21, 1, 'treble'],
    ['G3', 22, 2, 'bass'], ['D4', 22, 2, 'treble'],
    ['C3', 24, 2, 'bass'], ['G4', 24, 1, 'treble'],
    ['G4', 25, 1, 'treble'],
    ['F3', 26, 2, 'bass'], ['F4', 26, 1, 'treble'],
    ['F4', 27, 1, 'treble'],
    ['E4', 28, 1, 'treble'],
    ['E4', 29, 1, 'treble'],
    ['D4', 30, 2, 'treble'],
  ];

  const notes: SheetNote[] = raw.map(([name, beat, durationBeats, hand], i) => ({
    id: `tw42-${i}`,
    name,
    midi: nameToMidi(name),
    beat,
    durationBeats,
    hand,
  }));

  return {
    id: 'twinkle-42-twohand',
    title: 'Twinkle Twinkle (Two-Hand 42 Notes)',
    composer: 'Traditional',
    difficulty: 'Beginner',
    bpm: 96,
    timeSignature: [4, 4],
    keySignatureFifths: 0,
    keyName: 'C Major',
    measuresPerSystem: 2,
    description: '42-note two-hand score stressing {C3, C4} chord start, F3 bass, and repeated melody strikes.',
    notes,
  };
}

describe('Round 3 Acoustic DSP & Score State-Machine Suite (48 kHz)', () => {
  test('1. Weak-fundamental F3 (+6 dB 2f0), E4, B4, D5-C6 & full C2-C6 single-note recall = 100% with 0 harmonic ghosts', () => {
    // 1A. Dedicated weak-1f0 F3 (174.6 Hz with 2f0 +6 dB = 2.0x louder than 1f0!) — 5 consecutive strikes!
    const f3Strikes: SynthStrike[] = [0, 1, 2, 3, 4].map((idx) => ({
      midi: 53, // F3
      startSec: 0.15 + idx * 0.55,
      decaySec: 0.42,
      velocity: 0.85,
      k2Ratio: 2.0, // +6 dB louder 2nd harmonic!
      k3Ratio: 1.25,
    }));
    const f3Pcm = synthAcoustic48k(f3Strikes, 3.3, { seed: 3101 });
    const f3Res = runCqtEngine(f3Pcm, { hopSize: 768 });
    const f3Ons = f3Res.events.filter((e) => e.type === 'noteOn').map((e) => e.name);
    expect(f3Ons).toEqual(['F3', 'F3', 'F3', 'F3', 'F3']);

    // Verify DetectedVoiceEvent multi-instrument contract on emitted F3 voice
    expect(f3Res.voices.length).toBeGreaterThanOrEqual(5);
    const v0 = f3Res.voices[0];
    expect(v0.midi).toBe(53);
    expect(v0.freqHz).toBeGreaterThan(172);
    expect(v0.freqHz).toBeLessThan(177);
    expect(v0.confidence).toBeGreaterThan(0.4);
    expect(v0.harmonicProfile).toHaveLength(8);
    expect(v0.instrumentTrackId).toBe('piano-acoustic-0');

    // 1B. Full C2 (36) -> C6 (84) chromatic single-note recall (49/49 pitches, including F3, E4, B4, D5-C6)
    //     with realistic strong bass 2f0/3f0 and speaker roll-off above 600 Hz!
    for (let midi = 36; midi <= 84; midi++) {
      const k2Ratio = midi <= 59 ? 1.85 : 0.72;
      const pcm = synthAcoustic48k(
        [{ midi, startSec: 0.12, decaySec: 0.42, velocity: 0.82, k2Ratio }],
        0.78,
        { seed: 3200 + midi, speakerRolloff: true },
      );
      const { events } = runCqtEngine(pcm, { hopSize: 768 });
      const ons = events.filter((e) => e.type === 'noteOn').map((e) => e.name);
      expect(ons).toEqual([midiToName(midi)]);
    }
  });

  test('2. Triad separation (C3-E3-G3, D3-F3-A3, G2-B2-D3, C5-E5-G5): exact 3-note sets, 0 skirts, 0 C2 ghosts', () => {
    const triads: Array<{ label: string; midis: number[]; expected: string[]; k2Ratio?: number }> = [
      { label: 'C3-E3-G3', midis: [48, 52, 55], expected: ['C3', 'E3', 'G3'], k2Ratio: 1.55 },
      { label: 'D3-F3-A3', midis: [50, 53, 57], expected: ['D3', 'F3', 'A3'], k2Ratio: 1.65 },
      { label: 'G2-B2-D3', midis: [43, 47, 50], expected: ['G2', 'B2', 'D3'], k2Ratio: 1.5 },
      { label: 'C5-E5-G5', midis: [72, 76, 79], expected: ['C5', 'E5', 'G5'], k2Ratio: 0.7 },
    ];

    for (const tri of triads) {
      const pcm = synthAcoustic48k(
        tri.midis.map((midi) => ({
          midi,
          startSec: 0.15,
          decaySec: 0.65,
          velocity: 0.84,
          k2Ratio: tri.k2Ratio,
        })),
        1.1,
        { seed: 3300 + tri.midis[0], speakerRolloff: true },
      );
      const { events } = runCqtEngine(pcm, { hopSize: 768 });
      const detectedSet = [...new Set(events.filter((e) => e.type === 'noteOn').map((e) => e.midi))]
        .sort((a, b) => a - b)
        .map((m) => midiToName(m));
      expect(detectedSet).toEqual(tri.expected);
    }
  });

  test('3. Two-hand 42-note Twinkle Twinkle with 700ms overlapping tails & bass 2f0/3f0 advances 42/42 with 0 deadlocks and grades >= 95% (A/S)', () => {
    const song = buildTwinkle42TwoHandSong();
    expect(song.notes).toHaveLength(42);

    const bpm = song.bpm;
    const beatSec = 60 / bpm;
    const leadInSec = 0.25;

    // Synthesize all 42 notes with realistic 700ms overlapping decay tails & bass 2f0/3f0 harmonics
    const strikes: SynthStrike[] = song.notes.map((n) => ({
      midi: n.midi,
      startSec: leadInSec + n.beat * beatSec,
      decaySec: 0.70,
      velocity: n.hand === 'bass' ? 0.82 : 0.88,
      k2Ratio: n.hand === 'bass' ? 1.55 : 0.72,
      k3Ratio: n.hand === 'bass' ? 0.95 : 0.45,
    }));

    const totalSec = leadInSec + 34 * beatSec + 1.0;
    const pcm = synthAcoustic48k(strikes, totalSec, { seed: 3401, speakerRolloff: true });

    // Run CQT engine dynamically feeding current expected beat notes (mirroring live Score mode!)
    const engine = new AcousticPolyphonicEngine({ sampleRate: 48000, hopSize: 768 });
    const allEvents: CqtVoiceNoteEvent[] = [];
    for (let i = 0; i < pcm.length; i += 768) {
      const tSec = i / 48000;
      const curBeat = (tSec - leadInSec) / beatSec;
      const nearbyExpected = song.notes
        .filter((n) => Math.abs(n.beat - curBeat) <= 0.65)
        .map((n) => n.midi);
      engine.setExpectedMidis(nearbyExpected);

      const end = Math.min(pcm.length, i + 768);
      const frames = engine.processSamples(pcm.subarray(i, end));
      for (const f of frames) {
        allEvents.push(...f.events);
      }
    }

    const waitSummary = evaluateScorePerformance(song, allEvents, {
      mode: 'wait',
      bpm,
      leadInMs: leadInSec * 1000,
    });

    expect(waitSummary.hitNotes).toBe(42);
    expect(waitSummary.missedNotes).toBe(0);
    expect(waitSummary.missedRepeats).toBe(0);
    expect(waitSummary.accuracyPct).toBeGreaterThanOrEqual(95);
    expect(['S', 'A']).toContain(waitSummary.grade);

    // Explicitly verify Beat 1 {C3, C4} subset advancement even when co-active harmonic ghosts {G3, E4, G4} fire!
    const subsetSatisfied = hasSubsetChordSatisfaction(
      [48, 60], // {C3, C4}
      new Set([48]),
      [
        { midi: 48, timeMs: 100 }, // C3
        { midi: 55, timeMs: 112 }, // G3 ghost
        { midi: 64, timeMs: 120 }, // E4 ghost
        { midi: 67, timeMs: 125 }, // G4 ghost
        { midi: 60, timeMs: 245 }, // C4 staggered 145ms within 200ms slop window!
      ],
      245,
      200,
    );
    expect(subsetSatisfied).toBe(true);

    // Also prove Wait evaluator does NOT deadlock when {G3, E4, G4} co-occur with {C3, C4} on Beat 1!
    const ghostFloodSummary = evaluateScorePerformance(
      { ...song, notes: song.notes.slice(0, 3) }, // Beat 0: {C3, C4}, Beat 1: C4
      [
        { type: 'noteOn', midi: 48, timeMs: 100, confidence: 0.9 }, // C3
        { type: 'noteOn', midi: 55, timeMs: 110, confidence: 0.5 }, // G3 ghost (3*C2 / 5th)
        { type: 'noteOn', midi: 64, timeMs: 115, confidence: 0.5 }, // E4 ghost (5*C3)
        { type: 'noteOn', midi: 67, timeMs: 120, confidence: 0.5 }, // G4 ghost (3*C3)
        { type: 'noteOn', midi: 60, timeMs: 210, confidence: 0.9 }, // C4 within 200ms slop!
        { type: 'noteOff', midi: 55, timeMs: 170 },
        { type: 'noteOff', midi: 64, timeMs: 180 },
        { type: 'noteOff', midi: 67, timeMs: 185 },
        { type: 'noteOff', midi: 60, timeMs: 420 },
        { type: 'noteOn', midi: 60, timeMs: 520, confidence: 0.9 }, // Beat 1 repeated C4
      ],
      { mode: 'wait', bpm: 96 },
    );
    expect(ghostFloodSummary.hitNotes).toBe(3);
    expect(ghostFloodSummary.missedNotes).toBe(0);
    expect(ghostFloodSummary.wrongNoteCount).toBe(0);
    expect(ghostFloodSummary.grade).toBe('S');
  });

  test('4. PianoMidi MidiSustainState handles 0x80, 0x90 vel=0 Note-Off, and CC 64 sustain pedal cleanly', () => {
    const state = new MidiSustainState();
    // Press C4 (0x90, 60, 100)
    expect(state.processMessage(0x90, 60, 100)).toEqual([
      { type: 'noteOn', midi: 60, velocity: 100 / 127 },
    ]);
    // Press sustain pedal (CC 64 = 127)
    expect(state.processMessage(0xb0, 64, 127)).toEqual([]);
    expect(state.isSustainPedalDown()).toBe(true);
    // Release C4 via 0x90 vel=0 while sustain is down -> noteOff deferred!
    expect(state.processMessage(0x90, 60, 0)).toEqual([]);
    // Release sustain pedal (CC 64 = 0) -> C4 noteOff flushes cleanly!
    expect(state.processMessage(0xb0, 64, 0)).toEqual([
      { type: 'noteOff', midi: 60, velocity: 0 },
    ]);
    expect(state.isSustainPedalDown()).toBe(false);
    // Standard 0x80 Note-Off without sustain releases immediately
    state.processMessage(0x90, 64, 90);
    expect(state.processMessage(0x80, 64, 0)).toEqual([
      { type: 'noteOff', midi: 64, velocity: 0 },
    ]);
  });
});
