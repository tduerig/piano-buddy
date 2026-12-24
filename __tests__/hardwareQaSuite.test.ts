import { midiToFreq, midiToName } from '../src/dsp/musicTheory';
import { MidiNoteEvent, PolyphonicPianoDetector } from '../src/dsp/polyphonicDetector';
import { evaluateScorePerformance } from '../src/engine/practiceEngine';
import { SheetSong } from '../src/songs/types';

function makeRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 0xffffffff;
  };
}

interface PianoStrike {
  midi: number;
  startSec: number;
  /** Audible decay tail duration (e.g. 0.60s overlapping tails for Twinkle Twinkle) */
  decaySec: number;
  velocity?: number;
  /** Optional custom 2nd-harmonic multiplier to test realistic strong bass 2f0 (1.4x-1.8x) */
  k2Ratio?: number;
}

/**
 * Synthesizes realistic 48 kHz digital/acoustic piano audio modeling:
 * - String inharmonicity (B = 0.0002)
 * - Bass 2nd harmonic up to 1.6x fundamental (realistic Casio/upright bass strings)
 * - Digital piano speaker roll-off above 500 Hz (-6 dB/octave above C5)
 * - Overlapping 600 ms decay tails for repeated-note re-articulation testing
 * - Subtle -48 dB room pink noise floor
 */
function synthHardwarePiano48k(
  strikes: PianoStrike[],
  totalSec: number,
  options?: { seed?: number; speakerRolloff?: boolean; sampleRate?: number },
): Float32Array {
  const sr = options?.sampleRate ?? 48000;
  const speakerRolloff = options?.speakerRolloff ?? true;
  const rand = makeRng(options?.seed ?? 777);
  const nSamples = Math.floor(totalSec * sr);
  const out = new Float32Array(nSamples);

  // Subtle -48 dB pink room floor
  const targetNoiseRms = Math.pow(10, -48 / 20);
  let b0 = 0;
  let b1 = 0;
  let b2 = 0;
  const noise = new Float32Array(nSamples);
  let sq = 0;
  for (let i = 0; i < nSamples; i++) {
    const w = rand() * 2 - 1;
    b0 = 0.997 * b0 + w * 0.029;
    b1 = 0.985 * b1 + w * 0.032;
    b2 = 0.95 * b2 + w * 0.048;
    const p = b0 + b1 + b2 + w * 0.02;
    noise[i] = p;
    sq += p * p;
  }
  const scaleNoise = sq > 0 ? targetNoiseRms / Math.sqrt(sq / nSamples) : 0;
  for (let i = 0; i < nSamples; i++) out[i] = noise[i] * scaleNoise;

  const B = 0.0002;
  const nyquist = sr * 0.46;

  for (const strike of strikes) {
    const f0 = midiToFreq(strike.midi, 440);
    const vel = strike.velocity ?? 0.84;
    const startIdx = Math.max(0, Math.floor(strike.startSec * sr));
    const endIdx = Math.min(nSamples, Math.floor((strike.startSec + strike.decaySec) * sr));
    const isBass = strike.midi <= 55;
    const isHigh = strike.midi >= 72;

    // Realistic speaker roll-off above 500 Hz (~-6 dB/oct above C5)
    const speakerGain = speakerRolloff && f0 > 500 ? Math.max(0.42, 500 / f0) : 1.0;
    const ampScale = (isHigh ? 0.24 : 0.28) * vel * speakerGain;

    const k2 = strike.k2Ratio ?? (isBass ? 1.55 : isHigh ? 0.55 : 0.72);
    const weights = isBass
      ? [1.0, k2, 0.95, 0.55, 0.35, 0.22, 0.14, 0.08]
      : isHigh
        ? [1.0, k2, 0.22, 0.08, 0.03]
        : [1.0, k2, 0.48, 0.28, 0.16, 0.09, 0.05];

    const phases = weights.map(() => rand() * Math.PI * 2);
    const tauBase = isHigh ? Math.min(0.24, strike.decaySec * 0.55) : strike.decaySec * 0.58;

    for (let i = startIdx; i < endIdx; i++) {
      const t = (i - startIdx) / sr;
      const atk = Math.min(1, t / 0.004);
      const fadeEnd =
        t > strike.decaySec - 0.04 ? Math.max(0, (strike.decaySec - t) / 0.04) : 1.0;
      let s = 0;
      for (let h = 1; h <= weights.length; h++) {
        const fh = h * f0 * Math.sqrt(1 + B * h * h);
        if (fh >= nyquist) break;
        const partialTau = tauBase / Math.pow(h, isHigh ? 0.85 : 0.55);
        s += weights[h - 1] * Math.exp(-t / partialTau) * Math.sin(2 * Math.PI * fh * t + phases[h - 1]);
      }
      if (t < 0.005) {
        s += 0.1 * vel * (1 - t / 0.005) * (rand() * 2 - 1);
      }
      out[i] += s * atk * fadeEnd * ampScale;
    }
  }

  return out;
}

function runDetectorEvents(
  pcm: Float32Array,
  sampleRate: number,
  hopSize: number,
): MidiNoteEvent[] {
  const det = new PolyphonicPianoDetector({
    sampleRate,
    hopSize,
    echoGuard: 'standard',
  });
  const events: MidiNoteEvent[] = [];
  for (let i = 0; i < pcm.length; i += hopSize) {
    const frames = det.processSamples(pcm.subarray(i, Math.min(pcm.length, i + hopSize)));
    for (const f of frames) {
      for (const ev of f.events) {
        events.push(ev);
      }
    }
  }
  return events;
}

const TWINKLE_MELODY_SONG: SheetSong = {
  id: 'twinkle-melody-qa',
  title: 'Twinkle Twinkle (14-Note Melody)',
  composer: 'Traditional',
  difficulty: 'Beginner',
  bpm: 100,
  timeSignature: [4, 4],
  keySignatureFifths: 0,
  keyName: 'C Major',
  measuresPerSystem: 4,
  description: '14-note Twinkle Twinkle melody for repeated-note re-articulation QA',
  notes: [
    // Bar 1: C4 C4 G4 G4
    { id: 't1', beat: 0, durationBeats: 1, midi: 60, name: 'C4', hand: 'treble' },
    { id: 't2', beat: 1, durationBeats: 1, midi: 60, name: 'C4', hand: 'treble' },
    { id: 't3', beat: 2, durationBeats: 1, midi: 67, name: 'G4', hand: 'treble' },
    { id: 't4', beat: 3, durationBeats: 1, midi: 67, name: 'G4', hand: 'treble' },
    // Bar 2: A4 A4 G4 (half)
    { id: 't5', beat: 4, durationBeats: 1, midi: 69, name: 'A4', hand: 'treble' },
    { id: 't6', beat: 5, durationBeats: 1, midi: 69, name: 'A4', hand: 'treble' },
    { id: 't7', beat: 6, durationBeats: 2, midi: 67, name: 'G4', hand: 'treble' },
    // Bar 3: F4 F4 E4 E4
    { id: 't8', beat: 8, durationBeats: 1, midi: 65, name: 'F4', hand: 'treble' },
    { id: 't9', beat: 9, durationBeats: 1, midi: 65, name: 'F4', hand: 'treble' },
    { id: 't10', beat: 10, durationBeats: 1, midi: 64, name: 'E4', hand: 'treble' },
    { id: 't11', beat: 11, durationBeats: 1, midi: 64, name: 'E4', hand: 'treble' },
    // Bar 4: D4 D4 C4 (half)
    { id: 't12', beat: 12, durationBeats: 1, midi: 62, name: 'D4', hand: 'treble' },
    { id: 't13', beat: 13, durationBeats: 1, midi: 62, name: 'D4', hand: 'treble' },
    { id: 't14', beat: 14, durationBeats: 2, midi: 60, name: 'C4', hand: 'treble' },
  ],
};

describe('iPad Hardware QA Mandatory Verification Suite (48 kHz)', () => {
  test('1. Full Twinkle Twinkle melody at 100 BPM with overlapping 600ms tails emits 14/14 distinct noteOn events and scores >= 98% (S/A+)', () => {
    const bpm = 100; // 600ms per beat!
    const beatSec = 60 / bpm;
    const leadInSec = 0.25;

    const strikes: PianoStrike[] = TWINKLE_MELODY_SONG.notes.map((n) => ({
      midi: n.midi,
      startSec: leadInSec + n.beat * beatSec,
      // 600ms overlapping decay tails (longer than note spacing so every repeat lands on a live tail!)
      decaySec: n.durationBeats >= 2 ? 1.15 : 0.72,
      velocity: 0.85,
    }));

    const totalSec = leadInSec + 16 * beatSec + 0.6;
    const pcm = synthHardwarePiano48k(strikes, totalSec, { seed: 1001 });
    const events = runDetectorEvents(pcm, 48000, 512);
    const noteOns = events.filter((e) => e.type === 'noteOn');

    // Verify 14/14 distinct noteOn events with every repeated pitch re-triggering cleanly!
    expect(noteOns.map((e) => e.name)).toEqual([
      'C4',
      'C4',
      'G4',
      'G4',
      'A4',
      'A4',
      'G4',
      'F4',
      'F4',
      'E4',
      'E4',
      'D4',
      'D4',
      'C4',
    ]);

    // Verify both Wait Mode and Flow Mode achieve >= 98% (S / A+) in the Score grading engine
    const waitSummary = evaluateScorePerformance(TWINKLE_MELODY_SONG, events, {
      mode: 'wait',
      bpm,
    });
    expect(waitSummary.hitNotes).toBe(14);
    expect(waitSummary.missedRepeats).toBe(0);
    expect(waitSummary.wrongNoteCount).toBe(0);
    expect(waitSummary.accuracyPct).toBeGreaterThanOrEqual(98);
    expect(waitSummary.grade).toBe('S');

    const flowSummary = evaluateScorePerformance(TWINKLE_MELODY_SONG, events, {
      mode: 'flow',
      bpm,
      leadInMs: leadInSec * 1000,
    });
    expect(flowSummary.hitNotes).toBe(14);
    expect(flowSummary.missedRepeats).toBe(0);
    expect(flowSummary.wrongNoteCount).toBe(0);
    expect(flowSummary.accuracyPct).toBeGreaterThanOrEqual(98);
    expect(flowSummary.grade).toBe('S');
  });

  test('2. Full chromatic & ascending C-major scale C3 -> C6 (including G4, E5, F5, G5, A5, B5, C6) achieves 100% recall with ZERO dropped notes and ZERO C4 ghost on solo C3', () => {
    // 2A. Solo C3 with strong 1.65x 2nd harmonic (real piano bass string): ZERO C4 octave ghost!
    const soloC3 = synthHardwarePiano48k(
      [{ midi: 48, startSec: 0.15, decaySec: 0.9, velocity: 0.85, k2Ratio: 1.65 }],
      1.3,
      { seed: 2001 },
    );
    const soloC3Ons = runDetectorEvents(soloC3, 48000, 512)
      .filter((e) => e.type === 'noteOn')
      .map((e) => e.name);
    expect(soloC3Ons).toEqual(['C3']);

    // 2B. Continuous ascending C-major scale C3 -> C6 with overlapping decay tails
    // (explicitly stresses G4 after decaying C4/F4 and E5/G5 after decaying C5/D5!)
    const cMajorScale = [
      48, 50, 52, 53, 55, 57, 59, // C3..B3
      60, 62, 64, 65, 67, 69, 71, // C4..B4 (includes G4!)
      72, 74, 76, 77, 79, 81, 83, 84, // C5..C6 (includes E5, F5, G5, A5, B5, C6!)
    ];
    const scaleStrikes: PianoStrike[] = cMajorScale.map((midi, idx) => ({
      midi,
      startSec: 0.2 + idx * 0.42,
      decaySec: 0.62,
      velocity: 0.82,
    }));
    const scalePcm = synthHardwarePiano48k(scaleStrikes, 0.2 + cMajorScale.length * 0.42 + 0.6, {
      seed: 2002,
      speakerRolloff: true,
    });
    const scaleEvents = runDetectorEvents(scalePcm, 48000, 512).filter((e) => e.type === 'noteOn');
    const scaleNames = scaleEvents.map((e) => e.name);
    for (const m of cMajorScale) {
      expect(scaleNames).toContain(midiToName(m));
    }
    expect(scaleNames).toEqual(cMajorScale.map((m) => midiToName(m)));

    // 2C. Full chromatic sweep C3 (48) -> C6 (84): 37/37 pitches with 100% single-note accuracy
    for (let midi = 48; midi <= 84; midi++) {
      const pcm = synthHardwarePiano48k(
        [{ midi, startSec: 0.12, decaySec: 0.42, velocity: 0.8 }],
        0.72,
        { seed: 2100 + midi, speakerRolloff: true },
      );
      const got = [
        ...new Set(
          runDetectorEvents(pcm, 48000, 512)
            .filter((e) => e.type === 'noteOn')
            .map((e) => e.midi),
        ),
      ].sort((a, b) => a - b);
      expect({ note: midiToName(midi), got: got.map((m) => midiToName(m)) }).toEqual({
        note: midiToName(midi),
        got: [midiToName(midi)],
      });
    }
  });

  test('3. Three hardware test triads (G2-B2-D3, D4-F4-A4, C5-E5-G5) detect exact 3-note sets with ZERO adjacent-semitone skirts (F#2, G#2) and all 3 high notes in C5-E5-G5', () => {
    const triads: Array<{ label: string; midis: number[]; expected: string[]; forbidden: string[] }> = [
      {
        label: 'G2-B2-D3 (Low Bass Triad)',
        midis: [43, 47, 50],
        expected: ['G2', 'B2', 'D3'],
        forbidden: ['F#2', 'G#2', 'G3', 'D4'],
      },
      {
        label: 'D4-F4-A4 (Mid Triad)',
        midis: [62, 65, 69],
        expected: ['D4', 'F4', 'A4'],
        forbidden: ['C#4', 'D#4', 'A#4', 'D5'],
      },
      {
        label: 'C5-E5-G5 (High Triad w/ speaker roll-off)',
        midis: [72, 76, 79],
        expected: ['C5', 'E5', 'G5'],
        forbidden: ['B4', 'C#5', 'F5', 'G#5'],
      },
    ];

    for (const hopSize of [512, 1024]) {
      for (const triad of triads) {
        const pcm = synthHardwarePiano48k(
          triad.midis.map((midi) => ({
            midi,
            startSec: 0.16,
            decaySec: 0.85,
            velocity: 0.82,
          })),
          1.35,
          { seed: 3000 + triad.midis[0] + hopSize, speakerRolloff: true },
        );
        const got = [
          ...new Set(
            runDetectorEvents(pcm, 48000, hopSize)
              .filter((e) => e.type === 'noteOn')
              .map((e) => e.midi),
          ),
        ]
          .sort((a, b) => a - b)
          .map((m) => midiToName(m));

        expect({ triad: triad.label, hopSize, got }).toEqual({
          triad: triad.label,
          hopSize,
          got: triad.expected,
        });
        for (const bad of triad.forbidden) {
          expect(got).not.toContain(bad);
        }
      }
    }
  });

  test('4. Score grading ignores brief (<120ms) co-occurring harmonic/±1-semitone skirt ghosts while catching sustained (>=100ms) wrong notes', () => {
    const events: Array<{ type: 'noteOn' | 'noteOff'; midi: number; timeMs: number; confidence?: number }> = [];
    // Play all 14 notes of Twinkle cleanly, injecting a brief 45ms harmonic ghost (C5) & ±1-semitone skirt (C#4) on the exact same frame as hits!
    TWINKLE_MELODY_SONG.notes.forEach((n, idx) => {
      const t = 200 + idx * 600;
      events.push({ type: 'noteOn', midi: n.midi, timeMs: t, confidence: 0.92 });
      // Inject co-occurring harmonic overtone (+12) and ±1-semitone spectral skirt transient (<120ms)
      events.push({ type: 'noteOn', midi: n.midi + 12, timeMs: t + 10, confidence: 0.35 });
      events.push({ type: 'noteOff', midi: n.midi + 12, timeMs: t + 55 });
      events.push({ type: 'noteOn', midi: n.midi + 1, timeMs: t + 5, confidence: 0.25 });
      events.push({ type: 'noteOff', midi: n.midi + 1, timeMs: t + 45 });
      events.push({ type: 'noteOff', midi: n.midi, timeMs: t + 450 });
    });

    const cleanSummary = evaluateScorePerformance(TWINKLE_MELODY_SONG, events, {
      mode: 'wait',
      bpm: 100,
    });
    expect(cleanSummary.wrongNoteCount).toBe(0);
    expect(cleanSummary.accuracyPct).toBe(100);
    expect(cleanSummary.grade).toBe('S');
    expect(cleanSummary.avgMicConfidencePct).toBe(92);
    expect(cleanSummary.noteBreakdown).toHaveLength(14);

    // Now inject a genuine sustained (>=180ms) wrong note (F#4) with no target hit nearby -> MUST penalize!
    const withRealMistake = [
      { type: 'noteOn' as const, midi: 66, timeMs: 50, confidence: 0.88 },
      { type: 'noteOff' as const, midi: 66, timeMs: 260 },
      ...events.map((e) => ({ ...e, timeMs: e.timeMs + 350 })),
    ];
    const mistakeSummary = evaluateScorePerformance(TWINKLE_MELODY_SONG, withRealMistake, {
      mode: 'wait',
      bpm: 100,
    });
    expect(mistakeSummary.wrongNoteCount).toBe(1);
    expect(mistakeSummary.accuracyPct).toBeLessThan(100);
    expect(mistakeSummary.grade).not.toBe('S');
  });
});
