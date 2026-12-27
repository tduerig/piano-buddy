import { nameToMidi } from '../dsp/musicTheory';
import { SheetNote, SheetSong, StaffHand } from './types';

function n(
  idPrefix: string,
  idx: number,
  name: string,
  beat: number,
  durationBeats: number,
  hand: StaffHand = 'treble',
  finger?: number,
): SheetNote {
  return {
    id: `${idPrefix}-${idx}`,
    name,
    midi: nameToMidi(name),
    beat,
    durationBeats,
    hand,
    finger,
  };
}

function buildNotes(
  prefix: string,
  raw: Array<[string, number, number, StaffHand?, number?]>,
): SheetNote[] {
  return raw
    .map(([name, beat, dur, hand = 'treble', finger], idx) =>
      n(prefix, idx, name, beat, dur, hand, finger),
    )
    .sort((a, b) => a.beat - b.beat || a.midi - b.midi);
}

export const SONG_TWINKLE: SheetSong = {
  id: 'twinkle-grand',
  title: 'Twinkle Twinkle Little Star',
  composer: 'Traditional',
  difficulty: 'Beginner',
  bpm: 92,
  timeSignature: [4, 4],
  keySignatureFifths: 0,
  keyName: 'C Major',
  measuresPerSystem: 4,
  description: 'Repeated notes with gentle left-hand bass roots — ideal for sight-reading & onset accuracy.',
  notes: buildNotes('tw', [
    // Measure 1
    ['C4', 0, 1, 'treble', 1],
    ['C3', 0, 2, 'bass', 5],
    ['C4', 1, 1, 'treble', 1],
    ['G4', 2, 1, 'treble', 5],
    ['G3', 2, 2, 'bass', 1],
    ['G4', 3, 1, 'treble', 5],
    // Measure 2
    ['A4', 4, 1, 'treble', 5],
    ['F3', 4, 2, 'bass', 2],
    ['A4', 5, 1, 'treble', 5],
    ['G4', 6, 2, 'treble', 4],
    ['C3', 6, 2, 'bass', 5],
    // Measure 3
    ['F4', 8, 1, 'treble', 4],
    ['F3', 8, 2, 'bass', 2],
    ['F4', 9, 1, 'treble', 4],
    ['E4', 10, 1, 'treble', 3],
    ['C3', 10, 2, 'bass', 5],
    ['E4', 11, 1, 'treble', 3],
    // Measure 4
    ['D4', 12, 1, 'treble', 2],
    ['G3', 12, 2, 'bass', 1],
    ['D4', 13, 1, 'treble', 2],
    ['C4', 14, 2, 'treble', 1],
    ['C3', 14, 2, 'bass', 5],
  ]),
};

export const SONG_ODE_TO_JOY: SheetSong = {
  id: 'ode-to-joy',
  title: 'Ode to Joy',
  composer: 'L. van Beethoven',
  difficulty: 'Beginner',
  bpm: 100,
  timeSignature: [4, 4],
  keySignatureFifths: 0,
  keyName: 'C Major',
  measuresPerSystem: 4,
  description: 'Stepwise five-finger melody paired with classic whole-note bass harmonies.',
  notes: buildNotes('ode', [
    // System 1: Measures 1-4
    ['E4', 0, 1, 'treble', 3],
    ['C3', 0, 4, 'bass', 5],
    ['E4', 1, 1, 'treble', 3],
    ['F4', 2, 1, 'treble', 4],
    ['G4', 3, 1, 'treble', 5],

    ['G4', 4, 1, 'treble', 5],
    ['G3', 4, 4, 'bass', 1],
    ['F4', 5, 1, 'treble', 4],
    ['E4', 6, 1, 'treble', 3],
    ['D4', 7, 1, 'treble', 2],

    ['C4', 8, 1, 'treble', 1],
    ['C3', 8, 4, 'bass', 5],
    ['C4', 9, 1, 'treble', 1],
    ['D4', 10, 1, 'treble', 2],
    ['E4', 11, 1, 'treble', 3],

    ['E4', 12, 1.5, 'treble', 3],
    ['G3', 12, 4, 'bass', 1],
    ['D4', 13.5, 0.5, 'treble', 2],
    ['D4', 14, 2, 'treble', 2],

    // System 2: Measures 5-8
    ['E4', 16, 1, 'treble', 3],
    ['C3', 16, 4, 'bass', 5],
    ['E4', 17, 1, 'treble', 3],
    ['F4', 18, 1, 'treble', 4],
    ['G4', 19, 1, 'treble', 5],

    ['G4', 20, 1, 'treble', 5],
    ['G3', 20, 4, 'bass', 1],
    ['F4', 21, 1, 'treble', 4],
    ['E4', 22, 1, 'treble', 3],
    ['D4', 23, 1, 'treble', 2],

    ['C4', 24, 1, 'treble', 1],
    ['C3', 24, 2, 'bass', 5],
    ['C4', 25, 1, 'treble', 1],
    ['D4', 26, 1, 'treble', 2],
    ['G3', 26, 2, 'bass', 1],
    ['E4', 27, 1, 'treble', 3],

    ['D4', 28, 1.5, 'treble', 2],
    ['G3', 28, 2, 'bass', 1],
    ['C4', 29.5, 0.5, 'treble', 1],
    ['C4', 30, 2, 'treble', 1],
    ['C3', 30, 2, 'bass', 5],
  ]),
};

export const SONG_CHORD_PROGRESSION: SheetSong = {
  id: 'pop-chords-1564',
  title: 'Four-Chord Groove (I – V – vi – IV)',
  composer: 'Piano Buddy Studio',
  difficulty: 'Chords',
  bpm: 84,
  timeSignature: [4, 4],
  keySignatureFifths: 0,
  keyName: 'C Major',
  measuresPerSystem: 4,
  description: 'Full 3-note triads in the right hand with root octaves in the left — tests real polyphonic hearing.',
  notes: buildNotes('ch', [
    // Measure 1: C Major
    ['C3', 0, 4, 'bass', 5],
    ['C4', 0, 2, 'treble', 1],
    ['E4', 0, 2, 'treble', 3],
    ['G4', 0, 2, 'treble', 5],
    ['C4', 2, 2, 'treble', 1],
    ['E4', 2, 2, 'treble', 3],
    ['G4', 2, 2, 'treble', 5],

    // Measure 2: G Major
    ['G2', 4, 4, 'bass', 5],
    ['B3', 4, 2, 'treble', 1],
    ['D4', 4, 2, 'treble', 2],
    ['G4', 4, 2, 'treble', 5],
    ['B3', 6, 2, 'treble', 1],
    ['D4', 6, 2, 'treble', 2],
    ['G4', 6, 2, 'treble', 5],

    // Measure 3: A Minor
    ['A2', 8, 4, 'bass', 5],
    ['C4', 8, 2, 'treble', 1],
    ['E4', 8, 2, 'treble', 3],
    ['A4', 8, 2, 'treble', 5],
    ['C4', 10, 2, 'treble', 1],
    ['E4', 10, 2, 'treble', 3],
    ['A4', 10, 2, 'treble', 5],

    // Measure 4: F Major -> C Resolution
    ['F2', 12, 2, 'bass', 5],
    ['C4', 12, 2, 'treble', 1],
    ['F4', 12, 2, 'treble', 3],
    ['A4', 12, 2, 'treble', 5],
    ['C3', 14, 2, 'bass', 5],
    ['C4', 14, 2, 'treble', 1],
    ['E4', 14, 2, 'treble', 3],
    ['G4', 14, 2, 'treble', 5],
  ]),
};

export const SONG_MINUET_G: SheetSong = {
  id: 'minuet-in-g',
  title: 'Minuet in G (Excerpt)',
  composer: 'Christian Petzold / J.S. Bach',
  difficulty: 'Classical',
  bpm: 108,
  timeSignature: [3, 4],
  keySignatureFifths: 1,
  keyName: 'G Major',
  measuresPerSystem: 4,
  description: '3/4 waltz meter with F# key signature and independent bass accompaniment.',
  notes: buildNotes('min', [
    // Measure 1
    ['D5', 0, 1, 'treble', 5],
    ['G3', 0, 2, 'bass', 3],
    ['G4', 1, 0.5, 'treble', 1],
    ['A4', 1.5, 0.5, 'treble', 2],
    ['B4', 2, 0.5, 'treble', 3],
    ['A3', 2, 1, 'bass', 2],
    ['C5', 2.5, 0.5, 'treble', 4],
    // Measure 2
    ['D5', 3, 1, 'treble', 5],
    ['B3', 3, 3, 'bass', 1],
    ['G4', 4, 1, 'treble', 1],
    ['G4', 5, 1, 'treble', 1],
    // Measure 3
    ['E5', 6, 1, 'treble', 5],
    ['C4', 6, 3, 'bass', 1],
    ['C5', 7, 0.5, 'treble', 3],
    ['D5', 7.5, 0.5, 'treble', 4],
    ['E5', 8, 0.5, 'treble', 5],
    ['F#5', 8.5, 0.5, 'treble', 5],
    // Measure 4
    ['G5', 9, 1, 'treble', 5],
    ['B3', 9, 3, 'bass', 2],
    ['G4', 10, 1, 'treble', 1],
    ['G4', 11, 1, 'treble', 1],
    // Measure 5
    ['C5', 12, 1, 'treble', 4],
    ['A3', 12, 3, 'bass', 3],
    ['D5', 13, 0.5, 'treble', 5],
    ['C5', 13.5, 0.5, 'treble', 4],
    ['B4', 14, 0.5, 'treble', 3],
    ['A4', 14.5, 0.5, 'treble', 2],
    // Measure 6
    ['B4', 15, 1, 'treble', 3],
    ['G3', 15, 3, 'bass', 4],
    ['C5', 16, 0.5, 'treble', 4],
    ['B4', 16.5, 0.5, 'treble', 3],
    ['A4', 17, 0.5, 'treble', 2],
    ['G4', 17.5, 0.5, 'treble', 1],
    // Measure 7
    ['F#4', 18, 1, 'treble', 2],
    ['D3', 18, 3, 'bass', 5],
    ['G4', 19, 0.5, 'treble', 3],
    ['A4', 19.5, 0.5, 'treble', 4],
    ['B4', 20, 0.5, 'treble', 5],
    ['G4', 20.5, 0.5, 'treble', 1],
    // Measure 8
    ['A4', 21, 3, 'treble', 2],
    ['D3', 21, 3, 'bass', 5],
  ]),
};

export const SONG_PRELUDE_C: SheetSong = {
  id: 'prelude-in-c',
  title: 'Prelude in C (Arpeggio Study)',
  composer: 'J.S. Bach',
  difficulty: 'Intermediate',
  bpm: 80,
  timeSignature: [4, 4],
  keySignatureFifths: 0,
  keyName: 'C Major',
  measuresPerSystem: 4,
  description: 'Flowing broken chords spanning Bass and Treble staves with overlapping piano sustain.',
  notes: buildNotes('pre', [
    // Measure 1: C major arpeggio
    ['C4', 0, 2, 'bass', 2],
    ['E4', 0.5, 1.5, 'bass', 1],
    ['G4', 1, 0.5, 'treble', 1],
    ['C5', 1.5, 0.5, 'treble', 3],
    ['E5', 2, 0.5, 'treble', 5],
    ['G4', 2.5, 0.5, 'treble', 1],
    ['C5', 3, 0.5, 'treble', 3],
    ['E5', 3.5, 0.5, 'treble', 5],
    // Measure 2: Dm7/C
    ['C4', 4, 2, 'bass', 2],
    ['D4', 4.5, 1.5, 'bass', 1],
    ['A4', 5, 0.5, 'treble', 1],
    ['D5', 5.5, 0.5, 'treble', 3],
    ['F5', 6, 0.5, 'treble', 5],
    ['A4', 6.5, 0.5, 'treble', 1],
    ['D5', 7, 0.5, 'treble', 3],
    ['F5', 7.5, 0.5, 'treble', 5],
    // Measure 3: G7/B
    ['B3', 8, 2, 'bass', 2],
    ['D4', 8.5, 1.5, 'bass', 1],
    ['G4', 9, 0.5, 'treble', 1],
    ['D5', 9.5, 0.5, 'treble', 3],
    ['F5', 10, 0.5, 'treble', 5],
    ['G4', 10.5, 0.5, 'treble', 1],
    ['D5', 11, 0.5, 'treble', 3],
    ['F5', 11.5, 0.5, 'treble', 5],
    // Measure 4: C resolution
    ['C4', 12, 4, 'bass', 2],
    ['E4', 12, 4, 'treble', 1],
    ['G4', 12, 4, 'treble', 3],
    ['C5', 12, 4, 'treble', 5],
  ]),
};

export const SONG_HAPPY_BIRTHDAY: SheetSong = {
  id: 'happy-birthday',
  title: 'Happy Birthday',
  composer: 'Traditional',
  difficulty: 'Beginner',
  bpm: 104,
  timeSignature: [3, 4],
  keySignatureFifths: -1,
  keyName: 'F Major',
  measuresPerSystem: 4,
  description: '3/4 party favorite in F Major (with Bb!) and easy left-hand waltz roots.',
  notes: buildNotes('hb', [
    // Measure 1
    ['C4', 0, 0.5, 'treble', 1],
    ['C4', 0.5, 0.5, 'treble', 1],
    ['D4', 1, 1, 'treble', 2],
    ['F3', 1, 2, 'bass', 2],
    ['C4', 2, 1, 'treble', 1],
    // Measure 2
    ['F4', 3, 1, 'treble', 4],
    ['F3', 3, 1, 'bass', 2],
    ['E4', 4, 2, 'treble', 3],
    ['C3', 4, 2, 'bass', 5],
    // Measure 3
    ['C4', 6, 0.5, 'treble', 1],
    ['C4', 6.5, 0.5, 'treble', 1],
    ['D4', 7, 1, 'treble', 2],
    ['C3', 7, 2, 'bass', 5],
    ['C4', 8, 1, 'treble', 1],
    // Measure 4
    ['G4', 9, 1, 'treble', 5],
    ['C3', 9, 1, 'bass', 5],
    ['F4', 10, 2, 'treble', 4],
    ['F3', 10, 2, 'bass', 2],
    // Measure 5
    ['C4', 12, 0.5, 'treble', 1],
    ['C4', 12.5, 0.5, 'treble', 1],
    ['C5', 13, 1, 'treble', 5],
    ['F3', 13, 2, 'bass', 2],
    ['A4', 14, 1, 'treble', 3],
    // Measure 6
    ['F4', 15, 1, 'treble', 2],
    ['Bb2', 15, 3, 'bass', 5],
    ['E4', 16, 1, 'treble', 2],
    ['D4', 17, 1, 'treble', 1],
    // Measure 7
    ['Bb4', 18, 0.5, 'treble', 4],
    ['Bb4', 18.5, 0.5, 'treble', 4],
    ['A4', 19, 1, 'treble', 3],
    ['C3', 19, 2, 'bass', 5],
    ['F4', 20, 1, 'treble', 1],
    // Measure 8
    ['G4', 21, 1, 'treble', 2],
    ['C3', 21, 1, 'bass', 5],
    ['F4', 22, 2, 'treble', 1],
    ['F3', 22, 2, 'bass', 2],
  ]),
};

export const SONG_RAIN_SKETCH: SheetSong = {
  id: 'rain-grandson-sketch',
  title: 'Rain (Piano Arrangement)',
  composer: 'grandson (arr. Easy A Minor)',
  difficulty: 'Intermediate',
  bpm: 88,
  timeSignature: [4, 4],
  keySignatureFifths: 0,
  keyName: 'A Minor',
  measuresPerSystem: 4,
  description:
    'Extended 24-bar A-minor arrangement: descending chromatic intro (Am → Am/G♯ → G → D/F♯), verse, driving chorus (F → Dm → E7 → Am), climax, and outro.',
  notes: buildNotes('rain', [
    // System 1 — Measures 1-4: Intro — Signature descending chromatic bass walk
    // Measure 1: Am
    ['A2', 0, 4, 'bass', 5],
    ['E4', 0, 1, 'treble', 1],
    ['A4', 1, 1, 'treble', 2],
    ['C5', 2, 1, 'treble', 4],
    ['B4', 3, 1, 'treble', 3],
    // Measure 2: Am(maj7)/G#
    ['G#2', 4, 4, 'bass', 4],
    ['E4', 4, 1, 'treble', 1],
    ['G#4', 5, 1, 'treble', 2],
    ['B4', 6, 1, 'treble', 4],
    ['C5', 7, 1, 'treble', 5],
    // Measure 3: Am7/G
    ['G2', 8, 4, 'bass', 3],
    ['E4', 8, 1, 'treble', 1],
    ['G4', 9, 1, 'treble', 2],
    ['C5', 10, 1, 'treble', 4],
    ['B4', 11, 1, 'treble', 3],
    // Measure 4: D/F#
    ['F#2', 12, 4, 'bass', 2],
    ['F#4', 12, 1, 'treble', 2],
    ['A4', 13, 1, 'treble', 3],
    ['D5', 14, 2, 'treble', 5],

    // System 2 — Measures 5-8: Verse 1 — Brooding descent & minor cadence
    // Measure 5: Dm
    ['D3', 16, 2, 'bass', 1],
    ['A4', 16, 1, 'treble', 4],
    ['F4', 17, 1, 'treble', 2],
    ['A2', 18, 2, 'bass', 4],
    ['E4', 18, 1, 'treble', 1],
    ['D4', 19, 1, 'treble', 1],
    // Measure 6: E7
    ['E3', 20, 2, 'bass', 1],
    ['E4', 20, 1, 'treble', 1],
    ['G#4', 21, 1, 'treble', 2],
    ['B2', 22, 2, 'bass', 4],
    ['B4', 22, 2, 'treble', 4],
    // Measure 7: Am -> Am7/G
    ['A2', 24, 2, 'bass', 5],
    ['C5', 24, 1, 'treble', 5],
    ['B4', 25, 1, 'treble', 4],
    ['G2', 26, 2, 'bass', 4],
    ['A4', 26, 1, 'treble', 3],
    ['G4', 27, 1, 'treble', 2],
    // Measure 8: F -> E7 -> Am
    ['F2', 28, 1, 'bass', 5],
    ['F4', 28, 1, 'treble', 1],
    ['E3', 29, 1, 'bass', 1],
    ['G#4', 29, 1, 'treble', 2],
    ['A2', 30, 2, 'bass', 4],
    ['A4', 30, 2, 'treble', 3],
    ['C5', 30, 2, 'treble', 5],

    // System 3 — Measures 9-12: Pre-Chorus Build — Open fifths & rising tension
    // Measure 9: Am (open fifth)
    ['A2', 32, 2, 'bass', 5],
    ['E3', 32, 2, 'bass', 1],
    ['E4', 32, 1, 'treble', 1],
    ['A4', 33, 1, 'treble', 2],
    ['A2', 34, 2, 'bass', 5],
    ['C5', 34, 1, 'treble', 4],
    ['E5', 35, 1, 'treble', 5],
    // Measure 10: Am(maj7)/G#
    ['G#2', 36, 2, 'bass', 4],
    ['E3', 36, 2, 'bass', 1],
    ['E5', 36, 1, 'treble', 5],
    ['D5', 37, 1, 'treble', 4],
    ['G#2', 38, 2, 'bass', 4],
    ['C5', 38, 1, 'treble', 3],
    ['B4', 39, 1, 'treble', 2],
    // Measure 11: Am7/G
    ['G2', 40, 2, 'bass', 5],
    ['D3', 40, 2, 'bass', 2],
    ['C5', 40, 1, 'treble', 4],
    ['B4', 41, 1, 'treble', 3],
    ['G2', 42, 2, 'bass', 5],
    ['A4', 42, 1, 'treble', 2],
    ['G4', 43, 1, 'treble', 1],
    // Measure 12: D/F# climb into Chorus
    ['F#2', 44, 2, 'bass', 5],
    ['D3', 44, 2, 'bass', 1],
    ['F#4', 44, 1, 'treble', 1],
    ['A4', 45, 1, 'treble', 2],
    ['F#2', 46, 2, 'bass', 5],
    ['C5', 46, 1, 'treble', 4],
    ['D5', 47, 1, 'treble', 5],

    // System 4 — Measures 13-16: Chorus — Driving minor anthem (F -> Dm -> E7 -> Am/G)
    // Measure 13: F
    ['F2', 48, 2, 'bass', 5],
    ['C3', 48, 2, 'bass', 1],
    ['F4', 48, 1, 'treble', 1],
    ['A4', 48, 1, 'treble', 2],
    ['C5', 49, 1, 'treble', 4],
    ['F2', 50, 2, 'bass', 5],
    ['A4', 50, 1, 'treble', 2],
    ['F4', 51, 1, 'treble', 1],
    // Measure 14: Dm
    ['D3', 52, 2, 'bass', 5],
    ['A3', 52, 2, 'bass', 1],
    ['F4', 52, 1, 'treble', 1],
    ['A4', 52, 1, 'treble', 2],
    ['D5', 53, 1, 'treble', 5],
    ['D3', 54, 2, 'bass', 5],
    ['C5', 54, 1, 'treble', 4],
    ['A4', 55, 1, 'treble', 2],
    // Measure 15: E7
    ['E2', 56, 2, 'bass', 5],
    ['B2', 56, 2, 'bass', 2],
    ['E4', 56, 1, 'treble', 1],
    ['G#4', 56, 1, 'treble', 2],
    ['B4', 57, 1, 'treble', 3],
    ['E3', 58, 2, 'bass', 1],
    ['D5', 58, 1, 'treble', 5],
    ['B4', 59, 1, 'treble', 3],
    // Measure 16: Am -> G turnaround
    ['A2', 60, 2, 'bass', 5],
    ['E3', 60, 2, 'bass', 1],
    ['C5', 60, 1, 'treble', 4],
    ['A4', 61, 1, 'treble', 2],
    ['G2', 62, 2, 'bass', 5],
    ['D3', 62, 2, 'bass', 2],
    ['B4', 62, 1, 'treble', 3],
    ['G4', 63, 1, 'treble', 1],

    // System 5 — Measures 17-20: Chorus Climax — High register lift
    // Measure 17: Fmaj7 lift
    ['F2', 64, 2, 'bass', 5],
    ['C3', 64, 2, 'bass', 1],
    ['A4', 64, 1, 'treble', 2],
    ['C5', 64, 1, 'treble', 3],
    ['E5', 65, 1, 'treble', 5],
    ['F3', 66, 2, 'bass', 1],
    ['D5', 66, 1, 'treble', 4],
    ['C5', 67, 1, 'treble', 3],
    // Measure 18: Dm7 cascade
    ['D3', 68, 2, 'bass', 2],
    ['D5', 68, 1, 'treble', 5],
    ['C5', 69, 1, 'treble', 4],
    ['A2', 70, 2, 'bass', 5],
    ['B4', 70, 1, 'treble', 3],
    ['A4', 71, 1, 'treble', 2],
    // Measure 19: E7 dramatic peak
    ['E2', 72, 2, 'bass', 5],
    ['B2', 72, 2, 'bass', 2],
    ['G#4', 72, 1, 'treble', 1],
    ['B4', 72, 1, 'treble', 2],
    ['E5', 73, 1, 'treble', 5],
    ['E3', 74, 2, 'bass', 1],
    ['D5', 74, 1, 'treble', 4],
    ['B4', 75, 1, 'treble', 2],
    // Measure 20: Am release
    ['A2', 76, 2, 'bass', 5],
    ['E3', 76, 2, 'bass', 1],
    ['A4', 76, 1, 'treble', 1],
    ['C5', 76, 1, 'treble', 3],
    ['E5', 77, 1, 'treble', 5],
    ['A2', 78, 2, 'bass', 5],
    ['C5', 78, 1, 'treble', 3],
    ['A4', 79, 1, 'treble', 1],

    // System 6 — Measures 21-24: Outro — Chromatic bass return & final resolution
    // Measure 21: Am
    ['A2', 80, 4, 'bass', 5],
    ['E4', 80, 1, 'treble', 1],
    ['A4', 81, 1, 'treble', 2],
    ['C5', 82, 1, 'treble', 4],
    ['B4', 83, 1, 'treble', 3],
    // Measure 22: Am(maj7)/G#
    ['G#2', 84, 4, 'bass', 4],
    ['E4', 84, 1, 'treble', 1],
    ['G#4', 85, 1, 'treble', 2],
    ['B4', 86, 1, 'treble', 4],
    ['C5', 87, 1, 'treble', 5],
    // Measure 23: Am7/G -> D/F#
    ['G2', 88, 2, 'bass', 3],
    ['C5', 88, 1, 'treble', 4],
    ['B4', 89, 1, 'treble', 3],
    ['F#2', 90, 2, 'bass', 2],
    ['A4', 90, 1, 'treble', 2],
    ['F#4', 91, 1, 'treble', 1],
    // Measure 24: F -> E7 -> Final Am chord
    ['F2', 92, 1, 'bass', 5],
    ['F4', 92, 1, 'treble', 1],
    ['E2', 93, 1, 'bass', 5],
    ['G#4', 93, 1, 'treble', 2],
    ['A2', 94, 2, 'bass', 5],
    ['E3', 94, 2, 'bass', 1],
    ['A4', 94, 2, 'treble', 1],
    ['C5', 94, 2, 'treble', 3],
    ['E5', 94, 2, 'treble', 5],
  ]),
};

export const SONG_JINGLE_BELLS: SheetSong = {
  id: 'jingle-bells-simple',
  title: 'Jingle Bells (Simplified)',
  composer: 'J. L. Pierpont',
  difficulty: 'Beginner',
  bpm: 104,
  timeSignature: [4, 4],
  keySignatureFifths: 0,
  keyName: 'C Major',
  measuresPerSystem: 4,
  description:
    'Joyful 16-measure C-position arrangement with friendly left-hand chords — great for Flow count-in & chord practice!',
  notes: buildNotes('jb', [
    // System 1 (Measures 1-4): "Jingle bells, jingle bells, jingle all the way!"
    // Measure 1 (C)
    ['C3', 0, 4, 'bass', 5],
    ['G3', 0, 4, 'bass', 1],
    ['E4', 0, 1, 'treble', 3],
    ['E4', 1, 1, 'treble', 3],
    ['E4', 2, 2, 'treble', 3],
    // Measure 2 (C)
    ['C3', 4, 4, 'bass', 5],
    ['G3', 4, 4, 'bass', 1],
    ['E4', 4, 1, 'treble', 3],
    ['E4', 5, 1, 'treble', 3],
    ['E4', 6, 2, 'treble', 3],
    // Measure 3 (C)
    ['C3', 8, 4, 'bass', 5],
    ['G3', 8, 4, 'bass', 1],
    ['E4', 8, 1, 'treble', 3],
    ['G4', 9, 1, 'treble', 5],
    ['C4', 10, 1.5, 'treble', 1],
    ['D4', 11.5, 0.5, 'treble', 2],
    // Measure 4 (C triad)
    ['C3', 12, 4, 'bass', 5],
    ['E3', 12, 4, 'bass', 3],
    ['G3', 12, 4, 'bass', 1],
    ['E4', 12, 4, 'treble', 3],

    // System 2 (Measures 5-8): "Oh what fun it is to ride in a one-horse open sleigh, hey!"
    // Measure 5 (F/C)
    ['C3', 16, 4, 'bass', 5],
    ['F3', 16, 4, 'bass', 2],
    ['F4', 16, 1, 'treble', 4],
    ['F4', 17, 1, 'treble', 4],
    ['F4', 18, 1.5, 'treble', 4],
    ['F4', 19.5, 0.5, 'treble', 4],
    // Measure 6 (C)
    ['C3', 20, 4, 'bass', 5],
    ['G3', 20, 4, 'bass', 1],
    ['F4', 20, 1, 'treble', 4],
    ['E4', 21, 1, 'treble', 3],
    ['E4', 22, 1, 'treble', 3],
    ['E4', 23, 1, 'treble', 3],
    // Measure 7 (G/D)
    ['D3', 24, 4, 'bass', 4],
    ['G3', 24, 4, 'bass', 1],
    ['E4', 24, 1, 'treble', 3],
    ['D4', 25, 1, 'treble', 2],
    ['D4', 26, 1, 'treble', 2],
    ['E4', 27, 1, 'treble', 3],
    // Measure 8 (G7/D)
    ['D3', 28, 4, 'bass', 4],
    ['F3', 28, 4, 'bass', 2],
    ['G3', 28, 4, 'bass', 1],
    ['D4', 28, 2, 'treble', 2],
    ['G4', 30, 2, 'treble', 5],

    // System 3 (Measures 9-12): "Jingle bells, jingle bells, jingle all the way!"
    // Measure 9 (C)
    ['C3', 32, 4, 'bass', 5],
    ['G3', 32, 4, 'bass', 1],
    ['E4', 32, 1, 'treble', 3],
    ['E4', 33, 1, 'treble', 3],
    ['E4', 34, 2, 'treble', 3],
    // Measure 10 (C)
    ['C3', 36, 4, 'bass', 5],
    ['G3', 36, 4, 'bass', 1],
    ['E4', 36, 1, 'treble', 3],
    ['E4', 37, 1, 'treble', 3],
    ['E4', 38, 2, 'treble', 3],
    // Measure 11 (C)
    ['C3', 40, 4, 'bass', 5],
    ['G3', 40, 4, 'bass', 1],
    ['E4', 40, 1, 'treble', 3],
    ['G4', 41, 1, 'treble', 5],
    ['C4', 42, 1.5, 'treble', 1],
    ['D4', 43.5, 0.5, 'treble', 2],
    // Measure 12 (C triad)
    ['C3', 44, 4, 'bass', 5],
    ['E3', 44, 4, 'bass', 3],
    ['G3', 44, 4, 'bass', 1],
    ['E4', 44, 4, 'treble', 3],

    // System 4 (Measures 13-16): "Oh what fun it is to ride in a one-horse open sleigh!"
    // Measure 13 (F/C)
    ['C3', 48, 4, 'bass', 5],
    ['F3', 48, 4, 'bass', 2],
    ['F4', 48, 1, 'treble', 4],
    ['F4', 49, 1, 'treble', 4],
    ['F4', 50, 1.5, 'treble', 4],
    ['F4', 51.5, 0.5, 'treble', 4],
    // Measure 14 (C)
    ['C3', 52, 4, 'bass', 5],
    ['G3', 52, 4, 'bass', 1],
    ['F4', 52, 1, 'treble', 4],
    ['E4', 53, 1, 'treble', 3],
    ['E4', 54, 1, 'treble', 3],
    ['E4', 55, 1, 'treble', 3],
    // Measure 15 (G7/D)
    ['D3', 56, 4, 'bass', 4],
    ['F3', 56, 4, 'bass', 2],
    ['G3', 56, 4, 'bass', 1],
    ['G4', 56, 1, 'treble', 5],
    ['G4', 57, 1, 'treble', 5],
    ['F4', 58, 1, 'treble', 4],
    ['D4', 59, 1, 'treble', 2],
    // Measure 16 (Final C triad)
    ['C3', 60, 4, 'bass', 5],
    ['E3', 60, 4, 'bass', 3],
    ['G3', 60, 4, 'bass', 1],
    ['C4', 60, 4, 'treble', 1],
  ]),
};

export const SONG_FUR_ELISE_KIDS: SheetSong = {
  id: 'fur-elise-kids',
  title: 'Für Elise (Kid-Friendly)',
  composer: 'L. van Beethoven',
  difficulty: 'Beginner',
  bpm: 84,
  timeSignature: [4, 4],
  keySignatureFifths: 0,
  keyName: 'A Minor',
  measuresPerSystem: 4,
  description:
    'Iconic E–D♯–E–D♯ opening and joyful B-section arranged in friendly 4-bar phrases with gentle left-hand roots.',
  notes: buildNotes('fe', [
    // System 1 (Measures 1-4): Iconic A-section opening
    // Measure 1: E5 D#5 E5 D#5 E5 B4 D5 C5
    ['E5', 0, 0.5, 'treble', 5],
    ['D#5', 0.5, 0.5, 'treble', 4],
    ['E5', 1, 0.5, 'treble', 5],
    ['D#5', 1.5, 0.5, 'treble', 4],
    ['E5', 2, 0.5, 'treble', 5],
    ['B4', 2.5, 0.5, 'treble', 2],
    ['D5', 3, 0.5, 'treble', 4],
    ['C5', 3.5, 0.5, 'treble', 3],
    // Measure 2: A4 | C4 E4 A4
    ['A2', 4, 2, 'bass', 5],
    ['E3', 4, 2, 'bass', 1],
    ['A4', 4, 2, 'treble', 1],
    ['C4', 6, 0.5, 'treble', 1],
    ['E4', 6.5, 0.5, 'treble', 2],
    ['A4', 7, 1, 'treble', 4],
    // Measure 3: B4 | E4 G#4 B4
    ['E2', 8, 2, 'bass', 5],
    ['E3', 8, 2, 'bass', 1],
    ['B4', 8, 2, 'treble', 5],
    ['E4', 10, 0.5, 'treble', 1],
    ['G#4', 10.5, 0.5, 'treble', 2],
    ['B4', 11, 1, 'treble', 4],
    // Measure 4: C5 | E4
    ['A2', 12, 3, 'bass', 5],
    ['E3', 12, 3, 'bass', 1],
    ['C5', 12, 3, 'treble', 5],
    ['E4', 15, 1, 'treble', 1],

    // System 2 (Measures 5-8): Opening repeat & cadence to A
    // Measure 5
    ['E5', 16, 0.5, 'treble', 5],
    ['D#5', 16.5, 0.5, 'treble', 4],
    ['E5', 17, 0.5, 'treble', 5],
    ['D#5', 17.5, 0.5, 'treble', 4],
    ['E5', 18, 0.5, 'treble', 5],
    ['B4', 18.5, 0.5, 'treble', 2],
    ['D5', 19, 0.5, 'treble', 4],
    ['C5', 19.5, 0.5, 'treble', 3],
    // Measure 6
    ['A2', 20, 2, 'bass', 5],
    ['E3', 20, 2, 'bass', 1],
    ['A4', 20, 2, 'treble', 1],
    ['C4', 22, 0.5, 'treble', 1],
    ['E4', 22.5, 0.5, 'treble', 2],
    ['A4', 23, 1, 'treble', 4],
    // Measure 7
    ['E2', 24, 2, 'bass', 5],
    ['E3', 24, 2, 'bass', 1],
    ['B4', 24, 2, 'treble', 5],
    ['E4', 26, 0.5, 'treble', 1],
    ['C5', 26.5, 0.5, 'treble', 4],
    ['B4', 27, 1, 'treble', 3],
    // Measure 8
    ['A2', 28, 4, 'bass', 5],
    ['E3', 28, 4, 'bass', 1],
    ['A4', 28, 4, 'treble', 2],

    // System 3 (Measures 9-12): Bright B-section melody
    // Measure 9: B4 C5 D5 E5 (C major)
    ['C3', 32, 4, 'bass', 5],
    ['G3', 32, 4, 'bass', 1],
    ['B4', 32, 1, 'treble', 1],
    ['C5', 33, 1, 'treble', 2],
    ['D5', 34, 1, 'treble', 3],
    ['E5', 35, 1, 'treble', 4],
    // Measure 10: G4 F5 E5 D5 (G major)
    ['G2', 36, 4, 'bass', 5],
    ['D3', 36, 4, 'bass', 1],
    ['G4', 36, 1, 'treble', 1],
    ['F5', 37, 1, 'treble', 5],
    ['E5', 38, 1, 'treble', 4],
    ['D5', 39, 1, 'treble', 3],
    // Measure 11: F4 E5 D5 C5 (A minor)
    ['A2', 40, 4, 'bass', 5],
    ['E3', 40, 4, 'bass', 1],
    ['F4', 40, 1, 'treble', 1],
    ['E5', 41, 1, 'treble', 5],
    ['D5', 42, 1, 'treble', 4],
    ['C5', 43, 1, 'treble', 3],
    // Measure 12: E4 D5 C5 B4 (E major)
    ['E2', 44, 4, 'bass', 5],
    ['E3', 44, 4, 'bass', 1],
    ['E4', 44, 1, 'treble', 1],
    ['D5', 45, 1, 'treble', 4],
    ['C5', 46, 1, 'treble', 3],
    ['B4', 47, 1, 'treble', 2],

    // System 4 (Measures 13-16): Return to opening motif & warm finale
    // Measure 13
    ['E5', 48, 0.5, 'treble', 5],
    ['D#5', 48.5, 0.5, 'treble', 4],
    ['E5', 49, 0.5, 'treble', 5],
    ['D#5', 49.5, 0.5, 'treble', 4],
    ['E5', 50, 0.5, 'treble', 5],
    ['B4', 50.5, 0.5, 'treble', 2],
    ['D5', 51, 0.5, 'treble', 4],
    ['C5', 51.5, 0.5, 'treble', 3],
    // Measure 14
    ['A2', 52, 2, 'bass', 5],
    ['E3', 52, 2, 'bass', 1],
    ['A4', 52, 2, 'treble', 1],
    ['C4', 54, 0.5, 'treble', 1],
    ['E4', 54.5, 0.5, 'treble', 2],
    ['A4', 55, 1, 'treble', 4],
    // Measure 15
    ['E2', 56, 2, 'bass', 5],
    ['E3', 56, 2, 'bass', 1],
    ['B4', 56, 2, 'treble', 5],
    ['E4', 58, 0.5, 'treble', 1],
    ['C5', 58.5, 0.5, 'treble', 4],
    ['B4', 59, 1, 'treble', 3],
    // Measure 16: Final A minor resolution
    ['A2', 60, 4, 'bass', 5],
    ['E3', 60, 4, 'bass', 1],
    ['A4', 60, 4, 'treble', 2],
  ]),
};

export const SONG_LIBRARY: SheetSong[] = [
  SONG_TWINKLE,
  SONG_JINGLE_BELLS,
  SONG_ODE_TO_JOY,
  SONG_FUR_ELISE_KIDS,
  SONG_CHORD_PROGRESSION,
  SONG_MINUET_G,
  SONG_PRELUDE_C,
  SONG_HAPPY_BIRTHDAY,
  SONG_RAIN_SKETCH,
];
