export const NOTE_NAMES_SHARP = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'] as const;
export const NOTE_NAMES_FLAT = ['C', 'Db', 'D', 'Eb', 'E', 'F', 'Gb', 'G', 'Ab', 'A', 'Bb', 'B'] as const;

const PITCH_CLASS_MAP: Record<string, number> = {
  C: 0,
  'B#': 0,
  'C#': 1,
  Db: 1,
  D: 2,
  'D#': 3,
  Eb: 3,
  E: 4,
  Fb: 4,
  F: 5,
  'E#': 5,
  'F#': 6,
  Gb: 6,
  G: 7,
  'G#': 8,
  Ab: 8,
  A: 9,
  'A#': 10,
  Bb: 10,
  B: 11,
  Cb: 11,
};

export const PIANO_MIN_MIDI = 21; // A0
export const PIANO_MAX_MIDI = 108; // C8
export const DEFAULT_ANALYSIS_MIN_MIDI = 36; // C2 (65.41 Hz)
export const DEFAULT_ANALYSIS_MAX_MIDI = 96; // C7 (2093.00 Hz)

export function midiToFreq(midi: number, a4Hz: number = 440): number {
  return a4Hz * Math.pow(2, (midi - 69) / 12);
}

export function freqToMidiFloat(freq: number, a4Hz: number = 440): number {
  if (freq <= 0) return 0;
  return 69 + 12 * Math.log2(freq / a4Hz);
}

export function midiToName(midi: number, preferFlats = false): string {
  const rounded = Math.round(midi);
  const pc = ((rounded % 12) + 12) % 12;
  const octave = Math.floor(rounded / 12) - 1;
  const names = preferFlats ? NOTE_NAMES_FLAT : NOTE_NAMES_SHARP;
  return `${names[pc]}${octave}`;
}

export function nameToMidi(name: string): number {
  const trimmed = name.trim();
  const match = /^([A-Ga-g])([#b]?)(-?\d+)$/.exec(trimmed);
  if (!match) {
    throw new Error(`Invalid note name: "${name}"`);
  }
  const letter = match[1].toUpperCase();
  const accidental = match[2];
  const octave = parseInt(match[3], 10);
  const pc = PITCH_CLASS_MAP[`${letter}${accidental}`];
  if (pc === undefined) {
    throw new Error(`Unknown pitch class in "${name}"`);
  }
  return (octave + 1) * 12 + pc;
}

export function isBlackKey(midi: number): boolean {
  const pc = ((midi % 12) + 12) % 12;
  return pc === 1 || pc === 3 || pc === 6 || pc === 8 || pc === 10;
}

/**
 * Typical acoustic piano string stiffness (inharmonicity) coefficient B(m).
 * Real steel piano strings have stretched upper partials:
 *   f_k = k * f_0 * sqrt(1 + B * k^2)
 * Values are modeled after Fletcher & Rossing acoustic piano measurements.
 */
export function pianoInharmonicityB(midi: number): number {
  const clamped = Math.max(PIANO_MIN_MIDI, Math.min(PIANO_MAX_MIDI, midi));
  // ~0.00005 around A1-C3, ~0.00025 around C4, rising smoothly toward ~0.0025 at C7
  const normalized = (clamped - 36) / 60;
  if (normalized <= 0) return 0.00008;
  return 0.00008 + 0.00018 * Math.pow(normalized, 1.5) + 0.0018 * Math.pow(normalized, 4);
}

export function pianoPartialFreq(
  midi: number,
  partialIndex: number,
  a4Hz: number = 440,
  inharmonicityScale: number = 1.0,
): number {
  const f0 = midiToFreq(midi, a4Hz);
  const b = pianoInharmonicityB(midi) * inharmonicityScale;
  return partialIndex * f0 * Math.sqrt(1 + b * partialIndex * partialIndex);
}

export interface DetectedChord {
  symbol: string;
  root: string;
  quality: string;
  notes: number[];
}

const CHORD_TEMPLATES: Array<{ intervals: number[]; suffix: string; quality: string }> = [
  { intervals: [0, 4, 7], suffix: '', quality: 'Major' },
  { intervals: [0, 3, 7], suffix: 'm', quality: 'Minor' },
  { intervals: [0, 4, 7, 10], suffix: '7', quality: 'Dominant 7th' },
  { intervals: [0, 4, 7, 11], suffix: 'maj7', quality: 'Major 7th' },
  { intervals: [0, 3, 7, 10], suffix: 'm7', quality: 'Minor 7th' },
  { intervals: [0, 3, 6], suffix: 'dim', quality: 'Diminished' },
  { intervals: [0, 4, 8], suffix: 'aug', quality: 'Augmented' },
  { intervals: [0, 5, 7], suffix: 'sus4', quality: 'Suspended 4th' },
  { intervals: [0, 2, 7], suffix: 'sus2', quality: 'Suspended 2nd' },
  { intervals: [0, 4, 7, 9], suffix: '6', quality: 'Major 6th' },
];

/**
 * Recognizes chords (including inversions and slash chords) from active MIDI notes.
 */
export function identifyChord(midiNotes: number[]): DetectedChord | null {
  if (midiNotes.length < 2) return null;
  const sorted = [...new Set(midiNotes)].sort((a, b) => a - b);
  const pitchClasses = [...new Set(sorted.map((m) => ((m % 12) + 12) % 12))];

  if (pitchClasses.length === 1) {
    const rootName = NOTE_NAMES_SHARP[pitchClasses[0]];
    return { symbol: `${rootName} oct`, root: rootName, quality: 'Octave', notes: sorted };
  }

  if (pitchClasses.length === 2) {
    const bassPc = ((sorted[0] % 12) + 12) % 12;
    const otherPc = pitchClasses.find((p) => p !== bassPc)!;
    const interval = (otherPc - bassPc + 12) % 12;
    const rootName = NOTE_NAMES_SHARP[bassPc];
    if (interval === 7) return { symbol: `${rootName}5`, root: rootName, quality: 'Perfect 5th', notes: sorted };
    if (interval === 4) return { symbol: `${rootName} (M3)`, root: rootName, quality: 'Major 3rd', notes: sorted };
    if (interval === 3) return { symbol: `${rootName} (m3)`, root: rootName, quality: 'Minor 3rd', notes: sorted };
    return null;
  }

  const bassPc = ((sorted[0] % 12) + 12) % 12;

  for (const rootPc of pitchClasses) {
    const intervals = pitchClasses
      .map((pc) => (pc - rootPc + 12) % 12)
      .sort((a, b) => a - b);

    for (const tmpl of CHORD_TEMPLATES) {
      if (
        tmpl.intervals.length === intervals.length &&
        tmpl.intervals.every((val, i) => val === intervals[i])
      ) {
        const rootName = NOTE_NAMES_SHARP[rootPc];
        const bassName = NOTE_NAMES_SHARP[bassPc];
        const slash = bassPc !== rootPc ? `/${bassName}` : '';
        return {
          symbol: `${rootName}${tmpl.suffix}${slash}`,
          root: rootName,
          quality: tmpl.quality,
          notes: sorted,
        };
      }
    }
  }

  return null;
}
