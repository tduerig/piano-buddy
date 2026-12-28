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
