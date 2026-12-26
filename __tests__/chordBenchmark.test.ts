import { AcousticPolyphonicEngine, CqtVoiceNoteEvent } from '../src/audio/dsp';
import { midiToName, nameToMidi } from '../src/dsp/musicTheory';

interface ChordStrike {
  midi: number;
  startSec: number;
  decaySec: number;
  velocity: number;
  k2Ratio?: number;
  k3Ratio?: number;
  B?: number;
}

interface ChordCase {
  category: string;
  label: string;
  strikes: Array<{
    note: string;
    offsetMs?: number;
    velocity?: number;
    k2Ratio?: number;
  }>;
  decaySec?: number;
  noiseAmp?: number;
}

/**
 * Realistic 48 kHz acoustic/digital piano chord synthesizer modeling:
 * - Inharmonic partials n=1..8 (string stiffness B = 0.00018..0.00032)
 * - Bass weak-1f0 / strong-2f0 (+4 to +6 dB) acoustic radiation
 * - Digital piano speaker roll-off above 600 Hz
 * - Realistic -44 dB room pink noise + hammer strike transient
 */
function synthChordAudio48k(
  strikes: ChordStrike[],
  totalSec: number,
  options?: { seed?: number; noiseAmp?: number; speakerRolloff?: boolean },
): Float32Array {
  const sr = 48000;
  const totalSamples = Math.ceil(totalSec * sr);
  const pcm = new Float32Array(totalSamples);
  const speakerRolloff = options?.speakerRolloff ?? true;

  let seed = (options?.seed ?? 9001) >>> 0;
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

  for (let sIdx = 0; sIdx < strikes.length; sIdx++) {
    const st = strikes[sIdx];
    const f0 = 440 * Math.pow(2, (st.midi - 69) / 12);
    const vel = st.velocity;
    const B = st.B ?? (st.midi < 52 ? 0.00014 : st.midi < 72 ? 0.0002 : 0.00032);
    const startIdx = Math.max(0, Math.floor(st.startSec * sr));
    const renderDur = Math.min(totalSec - st.startSec, st.decaySec * 2.6 + 0.14);
    const len = Math.max(0, Math.floor(renderDur * sr));

    // Natural piano partial weights (bass radiates strong 2f0/3f0!)
    const k2 = st.k2Ratio ?? (st.midi <= 59 ? 1.48 : 0.76);
    const k3 = st.k3Ratio ?? (st.midi <= 59 ? 0.86 : 0.45);
    const baseWeights = [1.0, k2, k3, 0.34, 0.22, 0.14, 0.09, 0.05];

    const speakerGain =
      speakerRolloff && f0 > 600 ? Math.pow(600 / f0, 0.68) : 1.0;

    // Slight deterministic phase offset per voice so chords have realistic acoustic phase mixing
    const phaseBase = ((sIdx + 1) * 1.17) % (2 * Math.PI);
    const weightNorm = 1 / Math.max(1.0, k2);
    const ampScale = 0.22 * vel * speakerGain * weightNorm;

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
        const partialDecay = Math.exp(-t * (0.42 * (k - 1)));
        s +=
          baseWeights[k - 1] *
          partialDecay *
          Math.sin(2 * Math.PI * fk * t + phaseBase * k);
      }
      pcm[idx] += s * attack * env * ampScale;
    }
  }

  return pcm;
}

function runEngine(pcm: Float32Array, hopSize = 768): CqtVoiceNoteEvent[] {
  const engine = new AcousticPolyphonicEngine({ sampleRate: 48000, hopSize });
  const events: CqtVoiceNoteEvent[] = [];
  for (let i = 0; i < pcm.length; i += hopSize) {
    const end = Math.min(pcm.length, i + hopSize);
    const frames = engine.processSamples(pcm.subarray(i, end));
    for (const f of frames) {
      for (const ev of f.events) {
        events.push(ev);
      }
    }
  }
  return events;
}

function evalCase(c: ChordCase, seedOffset: number) {
  const strikes: ChordStrike[] = c.strikes.map((s) => ({
    midi: nameToMidi(s.note),
    startSec: 0.14 + (s.offsetMs ?? 0) / 1000,
    decaySec: c.decaySec ?? 0.65,
    velocity: s.velocity ?? 0.84,
    k2Ratio: s.k2Ratio,
  }));
  const pcm = synthChordAudio48k(strikes, 1.15, {
    seed: 9100 + seedOffset,
    noiseAmp: c.noiseAmp ?? 0.0018,
  });
  const events = runEngine(pcm, 768);
  const expectedSet = new Set(strikes.map((s) => s.midi));
  const detectedSet = new Set(events.filter((e) => e.type === 'noteOn').map((e) => e.midi));

  let tp = 0;
  let fp = 0;
  let fn = 0;
  const missed: string[] = [];
  const extras: string[] = [];

  for (const m of expectedSet) {
    if (detectedSet.has(m)) tp++;
    else {
      fn++;
      missed.push(midiToName(m));
    }
  }
  for (const m of detectedSet) {
    if (!expectedSet.has(m)) {
      fp++;
      extras.push(midiToName(m));
    }
  }
  const exact = fn === 0 && fp === 0;
  return { tp, fp, fn, exact, missed, extras };
}

const CHORD_CASES: ChordCase[] = [
  // 1. Triads & Inversions across registers
  {
    category: '1. Triads & Inversions',
    label: 'G2-B2-D3 (low root)',
    strikes: [{ note: 'G2' }, { note: 'B2' }, { note: 'D3' }],
  },
  {
    category: '1. Triads & Inversions',
    label: 'C3-E3-G3 (root)',
    strikes: [{ note: 'C3' }, { note: 'E3' }, { note: 'G3' }],
  },
  {
    category: '1. Triads & Inversions',
    label: 'E3-G3-C4 (1st inv)',
    strikes: [{ note: 'E3' }, { note: 'G3' }, { note: 'C4' }],
  },
  {
    category: '1. Triads & Inversions',
    label: 'G3-C4-E4 (2nd inv)',
    strikes: [{ note: 'G3' }, { note: 'C4' }, { note: 'E4' }],
  },
  {
    category: '1. Triads & Inversions',
    label: 'D4-F4-A4 (mid minor)',
    strikes: [{ note: 'D4' }, { note: 'F4' }, { note: 'A4' }],
  },
  {
    category: '1. Triads & Inversions',
    label: 'C5-E5-G5 (high)',
    strikes: [{ note: 'C5' }, { note: 'E5' }, { note: 'G5' }],
  },

  // 2. Two-Hand 4- & 5-Note Spread Chords (Octave + Twelfth collisions!)
  {
    category: '2. Two-Hand Octaves/5ths',
    label: 'C3+C4+E4+G4 (C maj 2-hand)',
    strikes: [{ note: 'C3' }, { note: 'C4' }, { note: 'E4' }, { note: 'G4' }],
  },
  {
    category: '2. Two-Hand Octaves/5ths',
    label: 'C3+G3+C4+E4 (open C)',
    strikes: [{ note: 'C3' }, { note: 'G3' }, { note: 'C4' }, { note: 'E4' }],
  },
  {
    category: '2. Two-Hand Octaves/5ths',
    label: 'F3+C4+F4+A4 (F maj 2-hand)',
    strikes: [{ note: 'F3' }, { note: 'C4' }, { note: 'F4' }, { note: 'A4' }],
  },
  {
    category: '2. Two-Hand Octaves/5ths',
    label: 'G2+G3+B3+D4+G4 (5-note G)',
    strikes: [{ note: 'G2' }, { note: 'G3' }, { note: 'B3' }, { note: 'D4' }, { note: 'G4' }],
  },
  {
    category: '2. Two-Hand Octaves/5ths',
    label: 'A2+E3+A3+C4+E4 (5-note Am)',
    strikes: [{ note: 'A2' }, { note: 'E3' }, { note: 'A3' }, { note: 'C4' }, { note: 'E4' }],
  },

  // 3. 7ths, sus2/sus4, add9 & Minor-2nd Close Voicings
  {
    category: '3. 7ths / Sus / Close 2nds',
    label: 'Cmaj7 (C3-E3-G3-B3)',
    strikes: [{ note: 'C3' }, { note: 'E3' }, { note: 'G3' }, { note: 'B3' }],
  },
  {
    category: '3. 7ths / Sus / Close 2nds',
    label: 'Cmaj7 3rd inv (B3-C4-E4-G4)',
    strikes: [{ note: 'B3' }, { note: 'C4' }, { note: 'E4' }, { note: 'G4' }],
  },
  {
    category: '3. 7ths / Sus / Close 2nds',
    label: 'Fmaj7 inv (E4-F4-A4-C5)',
    strikes: [{ note: 'E4' }, { note: 'F4' }, { note: 'A4' }, { note: 'C5' }],
  },
  {
    category: '3. 7ths / Sus / Close 2nds',
    label: 'Dm7 (D3-F3-A3-C4)',
    strikes: [{ note: 'D3' }, { note: 'F3' }, { note: 'A3' }, { note: 'C4' }],
  },
  {
    category: '3. 7ths / Sus / Close 2nds',
    label: 'G7 (G2-B2-D3-F3)',
    strikes: [{ note: 'G2' }, { note: 'B2' }, { note: 'D3' }, { note: 'F3' }],
  },
  {
    category: '3. 7ths / Sus / Close 2nds',
    label: 'Csus2 (C4-D4-G4)',
    strikes: [{ note: 'C4' }, { note: 'D4' }, { note: 'G4' }],
  },
  {
    category: '3. 7ths / Sus / Close 2nds',
    label: 'Csus4 (C4-F4-G4)',
    strikes: [{ note: 'C4' }, { note: 'F4' }, { note: 'G4' }],
  },
  {
    category: '3. 7ths / Sus / Close 2nds',
    label: 'Cadd9 (C3-G3-D4-E4)',
    strikes: [{ note: 'C3' }, { note: 'G3' }, { note: 'D4' }, { note: 'E4' }],
  },

  // 4. Human Hand Stagger (25–55 ms arpeggiated landing!)
  {
    category: '4. Human Hand Stagger',
    label: 'C3(0)->C4(32)->E4(42)->G4(52)',
    strikes: [
      { note: 'C3', offsetMs: 0 },
      { note: 'C4', offsetMs: 32 },
      { note: 'E4', offsetMs: 42 },
      { note: 'G4', offsetMs: 52 },
    ],
  },
  {
    category: '4. Human Hand Stagger',
    label: 'F3(0)->C4(28)->F4(44)->A4(54)',
    strikes: [
      { note: 'F3', offsetMs: 0 },
      { note: 'C4', offsetMs: 28 },
      { note: 'F4', offsetMs: 44 },
      { note: 'A4', offsetMs: 54 },
    ],
  },
  {
    category: '4. Human Hand Stagger',
    label: 'G2(0)->D3(24)->G3(40)->B3(50)',
    strikes: [
      { note: 'G2', offsetMs: 0 },
      { note: 'D3', offsetMs: 24 },
      { note: 'G3', offsetMs: 40 },
      { note: 'B3', offsetMs: 50 },
    ],
  },

  // 5. Asymmetric Human Finger Velocity (6–9 dB softer 3rd / pinky!)
  {
    category: '5. Uneven Finger Velocity',
    label: 'C3(.95)+E3(.42)+G3(.85)+B3(.40)',
    strikes: [
      { note: 'C3', velocity: 0.95 },
      { note: 'E3', velocity: 0.42 },
      { note: 'G3', velocity: 0.85 },
      { note: 'B3', velocity: 0.4 },
    ],
  },
  {
    category: '5. Uneven Finger Velocity',
    label: 'D3(.92)+F3(.40)+A3(.88)+C4(.42)',
    strikes: [
      { note: 'D3', velocity: 0.92 },
      { note: 'F3', velocity: 0.4 },
      { note: 'A3', velocity: 0.88 },
      { note: 'C4', velocity: 0.42 },
    ],
  },
  {
    category: '5. Uneven Finger Velocity',
    label: 'C4(.92)+E4(.45)+G4(.86)+C5(.44)',
    strikes: [
      { note: 'C4', velocity: 0.92 },
      { note: 'E4', velocity: 0.45 },
      { note: 'G4', velocity: 0.86 },
      { note: 'C5', velocity: 0.44 },
    ],
  },

  // 6. Solo-Note Specificity Guard (must NOT hallucinate octaves/fifths!)
  {
    category: '6. Solo Specificity Guard',
    label: 'Solo C3 (strong 2f0)',
    strikes: [{ note: 'C3', k2Ratio: 1.85 }],
  },
  {
    category: '6. Solo Specificity Guard',
    label: 'Solo F3 (+6dB 2f0)',
    strikes: [{ note: 'F3', k2Ratio: 2.0 }],
  },
  {
    category: '6. Solo Specificity Guard',
    label: 'Solo G3 (strong 2f0)',
    strikes: [{ note: 'G3', k2Ratio: 1.85 }],
  },
  {
    category: '6. Solo Specificity Guard',
    label: 'Solo C4',
    strikes: [{ note: 'C4' }],
  },
];

describe('Polyphonic Chord Stress-Test Benchmark (48 kHz)', () => {
  test('Evaluates all 29 real-world chord & solo specificity cases', () => {
    const byCat = new Map<
      string,
      { tp: number; fp: number; fn: number; exact: number; total: number }
    >();
    const failures: string[] = [];

    let grandTp = 0;
    let grandFp = 0;
    let grandFn = 0;
    let grandExact = 0;

    CHORD_CASES.forEach((c, idx) => {
      const r = evalCase(c, idx);
      grandTp += r.tp;
      grandFp += r.fp;
      grandFn += r.fn;
      if (r.exact) grandExact++;

      const agg = byCat.get(c.category) ?? { tp: 0, fp: 0, fn: 0, exact: 0, total: 0 };
      agg.tp += r.tp;
      agg.fp += r.fp;
      agg.fn += r.fn;
      if (r.exact) agg.exact++;
      agg.total++;
      byCat.set(c.category, agg);

      if (!r.exact) {
        failures.push(
          `  [${c.category}] ${c.label.padEnd(32)} | missed=[${r.missed.join(',')}] extra=[${r.extras.join(',')}]`,
        );
      }
    });

    const lines: string[] = ['\n=== CHORD BENCHMARK SUMMARY ==='];
    for (const [cat, agg] of byCat.entries()) {
      const p = agg.tp + agg.fp > 0 ? (agg.tp / (agg.tp + agg.fp)) * 100 : 100;
      const r = agg.tp + agg.fn > 0 ? (agg.tp / (agg.tp + agg.fn)) * 100 : 100;
      const f1 = p + r > 0 ? (2 * p * r) / (p + r) : 0;
      lines.push(
        `  ${cat.padEnd(28)} | Exact=${agg.exact}/${agg.total} | F1=${f1.toFixed(1)}% (P=${p.toFixed(1)}% R=${r.toFixed(1)}%) | TP=${agg.tp} FP=${agg.fp} FN=${agg.fn}`,
      );
    }

    const gP = (grandTp / Math.max(1, grandTp + grandFp)) * 100;
    const gR = (grandTp / Math.max(1, grandTp + grandFn)) * 100;
    const gF1 = (2 * gP * gR) / Math.max(1e-6, gP + gR);
    lines.push(
      `  ${'OVERALL (29 cases)'.padEnd(28)} | Exact=${grandExact}/${CHORD_CASES.length} | F1=${gF1.toFixed(1)}% (P=${gP.toFixed(1)}% R=${gR.toFixed(1)}%) | TP=${grandTp} FP=${grandFp} FN=${grandFn}`,
    );
    if (failures.length > 0) {
      lines.push('--- Imperfect Cases ---');
      lines.push(...failures);
    }
    console.log(lines.join('\n'));

    // Targets after upgrade (we'll inspect baseline first!)
    expect(gF1).toBeGreaterThanOrEqual(92.0);
    expect(grandFp).toBeLessThanOrEqual(4);
  });

  test('Connected Pop & Jazz Chord Progressions (C->G->Am->F & Dm7->G7->Cmaj7 with 750ms sustain tails)', () => {
    const progressions: Array<{
      name: string;
      chords: Array<{ timeSec: number; notes: string[]; staggerMs?: number[] }>;
    }> = [
      {
        name: 'I-V-vi-IV (C -> G -> Am -> F, 2-hand 4-note)',
        chords: [
          { timeSec: 0.15, notes: ['C3', 'C4', 'E4', 'G4'], staggerMs: [0, 28, 36, 44] },
          { timeSec: 0.95, notes: ['G2', 'B3', 'D4', 'G4'], staggerMs: [0, 22, 34, 46] },
          { timeSec: 1.75, notes: ['A2', 'A3', 'C4', 'E4'], staggerMs: [0, 25, 35, 45] },
          { timeSec: 2.55, notes: ['F3', 'C4', 'F4', 'A4'], staggerMs: [0, 30, 40, 48] },
        ],
      },
      {
        name: 'ii7-V7-Imaj7 (Dm7 -> G7 -> Cmaj7)',
        chords: [
          { timeSec: 0.15, notes: ['D3', 'F3', 'A3', 'C4'] },
          { timeSec: 0.95, notes: ['G2', 'B2', 'D3', 'F3'] },
          { timeSec: 1.75, notes: ['C3', 'E3', 'G3', 'B3'] },
        ],
      },
    ];

    let totalTp = 0;
    let totalFp = 0;
    let totalFn = 0;
    const summaryLines = ['\n=== PROGRESSION BENCHMARK ==='];

    for (let pIdx = 0; pIdx < progressions.length; pIdx++) {
      const prog = progressions[pIdx];
      const strikes: ChordStrike[] = [];
      for (const ch of prog.chords) {
        ch.notes.forEach((n, i) => {
          strikes.push({
            midi: nameToMidi(n),
            startSec: ch.timeSec + ((ch.staggerMs?.[i] ?? 0) / 1000),
            decaySec: 0.75,
            velocity: i === 0 ? 0.9 : i === 2 ? 0.76 : 0.82,
          });
        });
      }
      const totalSec = prog.chords[prog.chords.length - 1].timeSec + 1.1;
      const pcm = synthChordAudio48k(strikes, totalSec, { seed: 9500 + pIdx });
      const events = runEngine(pcm, 768).filter((e) => e.type === 'noteOn');

      const matchedEventIdx = new Set<number>();
      let tp = 0;
      let fn = 0;
      const missed: string[] = [];

      for (const st of strikes) {
        const matchIdx = events.findIndex(
          (ev, idx) =>
            !matchedEventIdx.has(idx) &&
            ev.midi === st.midi &&
            Math.abs(ev.timeMs - st.startSec * 1000) <= 180,
        );
        if (matchIdx >= 0) {
          matchedEventIdx.add(matchIdx);
          tp++;
        } else {
          fn++;
          missed.push(`${midiToName(st.midi)}@${Math.round(st.startSec * 1000)}ms`);
        }
      }
      const fpEvents = events.filter((_, idx) => !matchedEventIdx.has(idx));
      const fp = fpEvents.length;
      const p = (tp / Math.max(1, tp + fp)) * 100;
      const r = (tp / Math.max(1, tp + fn)) * 100;
      const f1 = (2 * p * r) / Math.max(1e-6, p + r);
      summaryLines.push(
        `  ${prog.name.padEnd(44)} | F1=${f1.toFixed(1)}% (P=${p.toFixed(1)}% R=${r.toFixed(1)}%) | TP=${tp}/${strikes.length} FP=${fp} | missed=[${missed.join(', ')}] extra=[${fpEvents.map((e) => `${e.name}@${Math.round(e.timeMs)}ms`).join(', ')}]`,
      );
      totalTp += tp;
      totalFp += fp;
      totalFn += fn;
    }

    const gP = (totalTp / Math.max(1, totalTp + totalFp)) * 100;
    const gR = (totalTp / Math.max(1, totalTp + totalFn)) * 100;
    const gF1 = (2 * gP * gR) / Math.max(1e-6, gP + gR);
    console.log(summaryLines.join('\n'));

    expect(gF1).toBeGreaterThanOrEqual(88.0);
  });
});
