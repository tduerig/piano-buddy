import { midiToName } from '../dsp/musicTheory';
import { SheetNote, SheetSong, StaffHand, songTotalBeats } from '../songs/types';

export const FREE_PLAY_BOOK_STORAGE_KEY = 'piano_buddy_music_book_v1';
export const DEFAULT_BOOK_BPM = 100;
export const DEFAULT_CHORD_WINDOW_MS = 95;
export const DUPLICATE_PITCH_GUARD_MS = 120;
export const MAX_RECORDED_NOTES = 2000;

export interface FreePlayBookOptions {
  bpm?: number;
  chordWindowMs?: number;
  title?: string;
}

export interface ReplayNoteEvent {
  id: string;
  midi: number;
  name: string;
  beat: number;
  durationBeats: number;
  startMs: number;
  durationMs: number;
  hand: StaffHand;
}

interface ActiveRecordingEntry {
  noteId: string;
  midi: number;
  beat: number;
  startedAtMs: number;
  releasedAtMs: number | null;
}

function quantizeStepBeats(deltaMs: number, currentBeat: number): number {
  if (deltaMs < 260) return 0.5;
  if (deltaMs < 760) return 1.0;
  if (deltaMs < 1450) return 2.0;

  // Long thinking pause (>1.45s): avoid generating empty blank pages!
  // If we're mid-measure and within 2 beats of the next barline, start cleanly on the next bar;
  // otherwise advance by 2 beats so the next phrase begins right away.
  const beatInMeasure = ((currentBeat % 4) + 4) % 4;
  const toNextBar = beatInMeasure === 0 ? 2.0 : 4 - beatInMeasure;
  if (toNextBar >= 1.0 && toNextBar <= 2.0) {
    return Math.round(toNextBar * 2) / 2;
  }
  return 2.0;
}

function clampDurationToMeasure(beat: number, desired: number): number {
  const beatInMeasure = ((beat % 4) + 4) % 4;
  const remaining = Math.max(0.5, 4 - beatInMeasure);
  const capped = Math.min(desired, remaining);
  if (capped >= 4) return 4;
  if (capped >= 2) return 2;
  if (capped >= 1) return 1;
  return 0.5;
}

function handForMidi(midi: number): StaffHand {
  return midi >= 60 ? 'treble' : 'bass';
}

/**
 * Pure, real-time Free Play Music Book recorder.
 * Converts live acoustic, MIDI, or touch-keyboard notes into clean, multi-page
 * Grand Staff sheet music (`SheetSong`) that kids can flip through, replay, save,
 * or even practice in Wait/Flow mode.
 */
export class FreePlayBookRecorder {
  private readonly bpm: number;
  private readonly chordWindowMs: number;
  private title: string;
  private songId: string;
  private notes: SheetNote[] = [];
  private activeByMidi = new Map<number, ActiveRecordingEntry>();
  private lastNoteOnByMidi = new Map<number, number>();
  private chordAnchorBeat = 0;
  private chordAnchorTimeMs: number | null = null;
  private seq = 1;

  constructor(options: FreePlayBookOptions = {}) {
    this.bpm = options.bpm ?? DEFAULT_BOOK_BPM;
    this.chordWindowMs = options.chordWindowMs ?? DEFAULT_CHORD_WINDOW_MS;
    this.title = options.title ?? 'My Music Book';
    this.songId = `freeplay-draft-${Date.now()}`;
  }

  public getNoteCount(): number {
    return this.notes.length;
  }

  public getTitle(): string {
    return this.title;
  }

  public setTitle(nextTitle: string): void {
    const trimmed = nextTitle.trim();
    if (trimmed.length > 0) {
      this.title = trimmed;
    }
  }

  public getLastBeat(): number {
    if (this.notes.length === 0) return 0;
    return this.notes[this.notes.length - 1].beat;
  }

  public getNextWriteBeat(): number {
    if (this.notes.length === 0) return 0;
    const last = this.notes[this.notes.length - 1];
    return last.beat + Math.max(0.5, Math.min(1, last.durationBeats));
  }

  /**
   * Records a note-on event into the book and returns the added SheetNote (or null if ignored).
   */
  public recordNoteOn(midi: number, timestampMs: number): SheetNote | null {
    const roundedMidi = Math.round(midi);
    if (roundedMidi < 21 || roundedMidi > 108) return null;
    if (this.notes.length >= MAX_RECORDED_NOTES) return null;

    // Short duplicate-pitch bounce guard
    const prevSameTs = this.lastNoteOnByMidi.get(roundedMidi);
    if (prevSameTs !== undefined && timestampMs - prevSameTs < DUPLICATE_PITCH_GUARD_MS) {
      return null;
    }

    let beat = 0;
    if (this.chordAnchorTimeMs === null || this.notes.length === 0) {
      beat = 0;
      this.chordAnchorBeat = 0;
      this.chordAnchorTimeMs = timestampMs;
    } else {
      const deltaMs = Math.max(0, timestampMs - this.chordAnchorTimeMs);
      if (deltaMs <= this.chordWindowMs) {
        // Simultaneous chord strike — snap to the same beat!
        beat = this.chordAnchorBeat;
        const alreadyAtBeat = this.notes.some(
          (n) => Math.abs(n.beat - beat) < 0.01 && n.midi === roundedMidi,
        );
        if (alreadyAtBeat) return null;
      } else {
        const step = quantizeStepBeats(deltaMs, this.chordAnchorBeat);
        const prevBeat = this.chordAnchorBeat;
        beat = Math.round((prevBeat + step) * 2) / 2;

        // Refine duration of notes in the previous chord based on actual rhythmic spacing
        for (let i = this.notes.length - 1; i >= 0; i--) {
          const n = this.notes[i];
          if (Math.abs(n.beat - prevBeat) > 0.01) break;
          const activeEntry = this.activeByMidi.get(n.midi);
          const heldMs =
            activeEntry && activeEntry.noteId === n.id
              ? (activeEntry.releasedAtMs ?? timestampMs) - activeEntry.startedAtMs
              : deltaMs;
          let desired = step;
          if (step === 0.5) {
            desired = 0.5;
          } else if (step >= 2 && heldMs >= 650) {
            desired = 2;
          } else {
            desired = 1;
          }
          n.durationBeats = clampDurationToMeasure(n.beat, desired);
        }

        this.chordAnchorBeat = beat;
        this.chordAnchorTimeMs = timestampMs;
      }
    }

    const id = `fp-${this.seq++}`;
    const note: SheetNote = {
      id,
      name: midiToName(roundedMidi),
      midi: roundedMidi,
      beat,
      durationBeats: clampDurationToMeasure(beat, 1),
      hand: handForMidi(roundedMidi),
    };

    this.notes.push(note);
    this.lastNoteOnByMidi.set(roundedMidi, timestampMs);
    this.activeByMidi.set(roundedMidi, {
      noteId: id,
      midi: roundedMidi,
      beat,
      startedAtMs: timestampMs,
      releasedAtMs: null,
    });

    return note;
  }

  /**
   * Updates the held duration of a currently sounding note when released.
   */
  public recordNoteOff(midi: number, timestampMs: number): boolean {
    const roundedMidi = Math.round(midi);
    const active = this.activeByMidi.get(roundedMidi);
    if (!active || active.releasedAtMs !== null) return false;

    active.releasedAtMs = timestampMs;
    const heldMs = Math.max(0, timestampMs - active.startedAtMs);
    const note = this.notes.find((n) => n.id === active.noteId);
    if (!note) return false;

    // Only upgrade duration for long sustains (half/whole notes) on the active/latest chord
    // so rapid phrasing isn't visually disrupted after the next chord has already snapped it.
    if (Math.abs(note.beat - this.chordAnchorBeat) < 0.01) {
      let desired = note.durationBeats;
      if (heldMs >= 1650 && ((note.beat % 4) + 4) % 4 === 0) {
        desired = 4;
      } else if (heldMs >= 800) {
        desired = 2;
      } else {
        desired = 1;
      }
      const nextDur = clampDurationToMeasure(note.beat, desired);
      if (nextDur !== note.durationBeats) {
        note.durationBeats = nextDur;
        return true;
      }
    }
    return false;
  }

  /**
   * Removes the last recorded chord (all notes sharing the final beat).
   */
  public undoLastChord(): boolean {
    if (this.notes.length === 0) return false;
    const lastBeat = this.notes[this.notes.length - 1].beat;
    while (
      this.notes.length > 0 &&
      Math.abs(this.notes[this.notes.length - 1].beat - lastBeat) < 0.01
    ) {
      const removed = this.notes.pop();
      if (removed) {
        this.activeByMidi.delete(removed.midi);
        this.lastNoteOnByMidi.delete(removed.midi);
      }
    }
    if (this.notes.length === 0) {
      this.chordAnchorBeat = 0;
      this.chordAnchorTimeMs = null;
    } else {
      this.chordAnchorBeat = this.notes[this.notes.length - 1].beat;
      // Reset timestamp anchor so the next played note cleanly advances from the remaining end
      this.chordAnchorTimeMs = 0;
    }
    return true;
  }

  public clear(nextTitle?: string): void {
    this.notes = [];
    this.activeByMidi.clear();
    this.lastNoteOnByMidi.clear();
    this.chordAnchorBeat = 0;
    this.chordAnchorTimeMs = null;
    this.seq = 1;
    this.songId = `freeplay-draft-${Date.now()}`;
    if (nextTitle) {
      this.title = nextTitle;
    }
  }

  /**
   * Loads an existing saved book song so the player can replay it or continue adding pages.
   */
  public loadFromSong(song: SheetSong): void {
    this.notes = song.notes.map((n, idx) => ({
      ...n,
      id: n.id || `fp-loaded-${idx + 1}`,
    }));
    this.activeByMidi.clear();
    this.lastNoteOnByMidi.clear();
    this.seq = this.notes.length + 1;
    this.title = song.title;
    this.songId = song.id;
    if (this.notes.length > 0) {
      this.chordAnchorBeat = this.notes[this.notes.length - 1].beat;
      this.chordAnchorTimeMs = 0;
    } else {
      this.chordAnchorBeat = 0;
      this.chordAnchorTimeMs = null;
    }
  }

  /**
   * Produces an immutable SheetSong snapshot ready for GrandStaffView engraving,
   * Replay playback, saving to My Book, or practicing in Wait/Flow mode.
   */
  public toSheetSong(overrides?: Partial<Pick<SheetSong, 'id' | 'title' | 'createdAt'>>): SheetSong {
    const clonedNotes: SheetNote[] = this.notes.map((n) => ({ ...n }));
    const measureCount = Math.max(
      1,
      Math.ceil(
        clonedNotes.reduce((maxB, n) => Math.max(maxB, n.beat + n.durationBeats), 0) / 4,
      ),
    );
    return {
      id: overrides?.id ?? this.songId,
      title: overrides?.title ?? this.title,
      composer: 'My Music Book',
      difficulty: 'My Book',
      bpm: this.bpm,
      timeSignature: [4, 4],
      keySignatureFifths: 0,
      keyName: 'C Major',
      measuresPerSystem: 4,
      description:
        clonedNotes.length === 0
          ? 'Play any keys to write notes, page after page, into your own playable Music Book.'
          : `${clonedNotes.length} notes across ${measureCount} ${measureCount === 1 ? 'measure' : 'measures'} recorded in Free Play.`,
      notes: clonedNotes,
      isCustom: true,
      createdAt: overrides?.createdAt ?? Date.now(),
    };
  }
}

/**
 * Builds a deterministic chronological replay schedule from any SheetSong.
 */
export function buildReplaySchedule(song: SheetSong, bpmOverride?: number): ReplayNoteEvent[] {
  const bpm = Math.max(30, bpmOverride ?? song.bpm ?? DEFAULT_BOOK_BPM);
  const msPerBeat = 60000 / bpm;
  return [...song.notes]
    .sort((a, b) => a.beat - b.beat || a.midi - b.midi)
    .map((n) => ({
      id: n.id,
      midi: n.midi,
      name: n.name,
      beat: n.beat,
      durationBeats: n.durationBeats,
      startMs: n.beat * msPerBeat,
      durationMs: Math.max(220, n.durationBeats * msPerBeat * 0.92),
      hand: n.hand,
    }));
}

export function getBookPageCount(
  song: SheetSong,
  measuresPerSystem: number,
  linesPerPage: number,
): { totalMeasures: number; totalSystems: number; totalPages: number } {
  const bpmMeasure = song.timeSignature[0] * (4 / song.timeSignature[1]);
  const totalBeats = songTotalBeats(song);
  const totalMeasures = Math.max(1, Math.ceil(totalBeats / bpmMeasure));
  const mps = Math.max(1, measuresPerSystem);
  const totalSystems = Math.max(1, Math.ceil(totalMeasures / mps));
  const lpp = Math.max(1, linesPerPage);
  const totalPages = Math.max(1, Math.ceil(totalSystems / lpp));
  return { totalMeasures, totalSystems, totalPages };
}

export function nextBookSongTitle(existingSongs: SheetSong[]): string {
  const used = new Set(existingSongs.map((s) => s.title.trim().toLowerCase()));
  for (let n = 1; n < 999; n++) {
    const candidate = `My Song #${n}`;
    if (!used.has(candidate.toLowerCase())) {
      return candidate;
    }
  }
  return `My Song ${Date.now()}`;
}

export function serializeBookSongs(songs: SheetSong[]): string {
  return JSON.stringify(songs);
}

export function parseBookSongs(raw: string | null): SheetSong[] {
  if (!raw) return [];
  try {
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter(
        (item): item is SheetSong =>
          Boolean(item) &&
          typeof item.id === 'string' &&
          typeof item.title === 'string' &&
          Array.isArray(item.notes),
      )
      .map((item) => ({
        ...item,
        difficulty: 'My Book' as const,
        composer: item.composer || 'My Music Book',
        bpm: typeof item.bpm === 'number' && item.bpm > 0 ? item.bpm : DEFAULT_BOOK_BPM,
        timeSignature:
          Array.isArray(item.timeSignature) && item.timeSignature.length === 2
            ? [Number(item.timeSignature[0]) || 4, Number(item.timeSignature[1]) || 4]
            : [4, 4],
        keySignatureFifths: typeof item.keySignatureFifths === 'number' ? item.keySignatureFifths : 0,
        keyName: item.keyName || 'C Major',
        measuresPerSystem: typeof item.measuresPerSystem === 'number' ? item.measuresPerSystem : 4,
        isCustom: true,
      }));
  } catch {
    return [];
  }
}
