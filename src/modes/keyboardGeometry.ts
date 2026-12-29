import { isBlackKey, midiToName } from '../dsp/musicTheory';

export interface KeyboardLane {
  midi: number;
  name: string;
  isBlack: boolean;
  /** Left edge in percentage [0..100] matching CompactKeyboard exact rendering */
  leftPct: number;
  /** Width in percentage [0..100] matching CompactKeyboard exact rendering */
  widthPct: number;
  /** Center X in percentage [0..100] */
  centerPct: number;
}

/**
 * Computes exact horizontal lane percentages for every MIDI key in [startMidi..endMidi].
 * Shared between CompactKeyboard and NoteHighwayView so falling notes land 1-to-1 on every key.
 */
export function computeKeyboardLaneGeometry(
  startMidi = 40,
  endMidi = 84,
): {
  lanes: KeyboardLane[];
  laneByMidi: Map<number, KeyboardLane>;
  whiteCount: number;
  whitePct: number;
} {
  const whites: Array<{ midi: number; name: string; index: number }> = [];
  const blacks: Array<{ midi: number; name: string; whiteIndexBefore: number }> = [];

  for (let m = startMidi; m <= endMidi; m++) {
    if (isBlackKey(m)) {
      blacks.push({
        midi: m,
        name: midiToName(m),
        whiteIndexBefore: whites.length,
      });
    } else {
      whites.push({
        midi: m,
        name: midiToName(m),
        index: whites.length,
      });
    }
  }

  const whiteCount = Math.max(1, whites.length);
  const whitePct = 100 / whiteCount;
  const lanes: KeyboardLane[] = [];
  const laneByMidi = new Map<number, KeyboardLane>();

  for (const w of whites) {
    const leftPct = w.index * whitePct;
    const lane: KeyboardLane = {
      midi: w.midi,
      name: w.name,
      isBlack: false,
      leftPct,
      widthPct: whitePct,
      centerPct: leftPct + whitePct * 0.5,
    };
    lanes.push(lane);
    laneByMidi.set(w.midi, lane);
  }

  for (const b of blacks) {
    const widthPct = whitePct * 0.64;
    const leftPct = b.whiteIndexBefore * whitePct - whitePct * 0.32;
    const lane: KeyboardLane = {
      midi: b.midi,
      name: b.name,
      isBlack: true,
      leftPct,
      widthPct,
      centerPct: leftPct + widthPct * 0.5,
    };
    lanes.push(lane);
    laneByMidi.set(b.midi, lane);
  }

  lanes.sort((a, b) => a.midi - b.midi);
  return { lanes, laneByMidi, whiteCount, whitePct };
}

/** Exact vertical proportion of the keyboard occupied by black keys (shared with CompactKeyboard). */
export const BLACK_KEY_HEIGHT_RATIO = 0.6;

/**
 * Pure sub-pixel hit-test mapping local (x, y) coordinates inside a keyboard rectangle
 * `[0..width, 0..height]` to the exact MIDI key underneath, giving black keys priority
 * inside the top `BLACK_KEY_HEIGHT_RATIO` (60%) strip.
 */
export function hitTestKeyboardMidi(
  x: number,
  y: number,
  width: number,
  height: number,
  startMidi = 40,
  endMidi = 84,
  precomputed?: ReturnType<typeof computeKeyboardLaneGeometry>,
): number | null {
  if (width <= 0 || height <= 0 || !Number.isFinite(x) || !Number.isFinite(y)) {
    return null;
  }
  if (x < 0 || x > width || y < 0 || y > height) {
    return null;
  }

  const geom = precomputed ?? computeKeyboardLaneGeometry(startMidi, endMidi);
  const xPct = (x / width) * 100;

  if (y <= height * BLACK_KEY_HEIGHT_RATIO) {
    for (let i = 0; i < geom.lanes.length; i++) {
      const lane = geom.lanes[i];
      if (!lane.isBlack) continue;
      if (xPct >= lane.leftPct && xPct <= lane.leftPct + lane.widthPct) {
        return lane.midi;
      }
    }
  }

  // Fall through to the white key underneath
  for (let i = 0; i < geom.lanes.length; i++) {
    const lane = geom.lanes[i];
    if (lane.isBlack) continue;
    if (xPct >= lane.leftPct && xPct <= lane.leftPct + lane.widthPct + 1e-6) {
      return lane.midi;
    }
  }

  return null;
}

export interface PointerKeyTarget {
  id: string;
  midi: number | null;
}

/**
 * Atomic multi-touch reference counter supporting 10-finger simultaneous chords,
 * finger sliding (glissando) between keys, and multiple fingers sharing one key
 * without premature note-off until the final finger leaves that key.
 */
export class MultiTouchKeyTracker {
  private pointerToMidi = new Map<string, number>();
  private midiRefCounts = new Map<number, number>();

  /**
   * Reconciles the complete set of currently active pointers against the previous frame.
   * Returns newly pressed MIDI notes (count 0 -> >=1) and newly released MIDI notes (count >=1 -> 0).
   */
  syncPointers(activePointers: ReadonlyArray<PointerKeyTarget>): {
    pressed: number[];
    released: number[];
  } {
    const nextPointerToMidi = new Map<string, number>();
    const nextMidiCounts = new Map<number, number>();

    for (let i = 0; i < activePointers.length; i++) {
      const p = activePointers[i];
      if (p.midi !== null) {
        nextPointerToMidi.set(p.id, p.midi);
        nextMidiCounts.set(p.midi, (nextMidiCounts.get(p.midi) ?? 0) + 1);
      }
    }

    const pressed: number[] = [];
    const released: number[] = [];

    this.midiRefCounts.forEach((prevCount, midi) => {
      if (prevCount > 0 && (nextMidiCounts.get(midi) ?? 0) === 0) {
        released.push(midi);
      }
    });

    nextMidiCounts.forEach((nextCount, midi) => {
      if (nextCount > 0 && (this.midiRefCounts.get(midi) ?? 0) === 0) {
        pressed.push(midi);
      }
    });

    this.pointerToMidi = nextPointerToMidi;
    this.midiRefCounts = nextMidiCounts;

    return { pressed, released };
  }

  /** Releases all currently held keys (e.g. responder termination or component unmount). */
  releaseAll(): number[] {
    const released: number[] = [];
    this.midiRefCounts.forEach((count, midi) => {
      if (count > 0) released.push(midi);
    });
    this.pointerToMidi.clear();
    this.midiRefCounts.clear();
    return released;
  }

  /** Returns the current set of held MIDI keys (for diagnostics/tests). */
  getHeldMidis(): number[] {
    const held: number[] = [];
    this.midiRefCounts.forEach((count, midi) => {
      if (count > 0) held.push(midi);
    });
    return held.sort((a, b) => a - b);
  }
}

