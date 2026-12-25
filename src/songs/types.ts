export type StaffHand = 'treble' | 'bass';

export interface SheetNote {
  id: string;
  /** Note name like 'C4', 'F#4', 'Bb3' */
  name: string;
  /** MIDI pitch number (e.g. 60 = C4) */
  midi: number;
  /** Start beat from beginning of piece (0-indexed, in quarter-note beats) */
  beat: number;
  /** Duration in quarter-note beats (0.5 = eighth, 1 = quarter, 2 = half, 4 = whole) */
  durationBeats: number;
  /** Which staff of the Grand Staff renders this note */
  hand: StaffHand;
  /** Optional fingering hint (1=thumb .. 5=pinky) */
  finger?: number;
}

export interface SheetSong {
  id: string;
  title: string;
  composer: string;
  difficulty: 'Beginner' | 'Intermediate' | 'Chords' | 'Classical' | 'My Book';
  bpm: number;
  timeSignature: [number, number]; // e.g. [4, 4] or [3, 4]
  /** Key signature accidentals: positive = sharps (1=G, 2=D), negative = flats (-1=F, -2=Bb) */
  keySignatureFifths: number;
  keyName: string;
  /** Number of measures displayed per static horizontal system on the sheet */
  measuresPerSystem: number;
  description: string;
  notes: SheetNote[];
  /** True for user-recorded Free Play Music Book compositions */
  isCustom?: boolean;
  /** Epoch timestamp (ms) when saved to My Music Book */
  createdAt?: number;
}

export function songTotalBeats(song: SheetSong): number {
  let maxBeat = 0;
  for (const n of song.notes) {
    const end = n.beat + n.durationBeats;
    if (end > maxBeat) maxBeat = end;
  }
  const beatsPerMeasure = song.timeSignature[0] * (4 / song.timeSignature[1]);
  return Math.max(beatsPerMeasure, Math.ceil(maxBeat / beatsPerMeasure) * beatsPerMeasure);
}

export function beatToSeconds(beat: number, bpm: number): number {
  return (beat * 60) / bpm;
}

export function secondsToBeat(sec: number, bpm: number): number {
  return (sec * bpm) / 60;
}
