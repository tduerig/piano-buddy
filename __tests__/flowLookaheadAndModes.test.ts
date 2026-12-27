import { computeKeyboardLaneGeometry } from '../src/modes/keyboardGeometry';
import {
  computeCatchUpRewindBeat,
  computeHalfPageSystemSlots,
  getUpcomingBeatNotes,
} from '../src/engine/practiceEngine';
import { PLAY_EXPERIENCES, getPlayExperience } from '../src/modes/registry';
import { SONG_LIBRARY } from '../src/songs/library';

describe('Flow Mode Half-Page Turn Look-Ahead & Catch-Up', () => {
  test('2-line concert half-page turn keeps active system pinned in its slot and pre-loads next line past 42%', () => {
    // System 0 early -> [0 (active), 1 (up_next)]
    const s0Early = computeHalfPageSystemSlots(0, 0.1, 2, 6, true);
    expect(s0Early).toEqual([
      { sysIdx: 0, role: 'active' },
      { sysIdx: 1, role: 'up_next' },
    ]);

    // System 1 early -> active stays in slot 1 (NEVER jumps!), slot 0 still holds previous (0)
    const s1Early = computeHalfPageSystemSlots(1, 0.2, 2, 6, true);
    expect(s1Early).toEqual([
      { sysIdx: 0, role: 'previous' },
      { sysIdx: 1, role: 'active' },
    ]);

    // System 1 past 42% -> slot 0 quietly flips to System 2 (UP NEXT ↗) while System 1 stays pinned in slot 1!
    const s1Late = computeHalfPageSystemSlots(1, 0.5, 2, 6, true);
    expect(s1Late).toEqual([
      { sysIdx: 2, role: 'up_next' },
      { sysIdx: 1, role: 'active' },
    ]);

    // System 2 early -> System 2 is ALREADY in slot 0 (zero jump!)
    const s2Early = computeHalfPageSystemSlots(2, 0.15, 2, 6, true);
    expect(s2Early).toEqual([
      { sysIdx: 2, role: 'active' },
      { sysIdx: 1, role: 'previous' },
    ]);

    // System 2 past 42% -> slot 1 flips to System 3 (UP NEXT ↘)
    const s2Late = computeHalfPageSystemSlots(2, 0.6, 2, 6, true);
    expect(s2Late).toEqual([
      { sysIdx: 2, role: 'active' },
      { sysIdx: 3, role: 'up_next' },
    ]);
  });

  test('3-line half-page turn never duplicates systems even on the final system', () => {
    for (let total = 3; total <= 7; total++) {
      for (let active = 0; active < total; active++) {
        for (const prog of [0.05, 0.5, 0.95]) {
          const slots = computeHalfPageSystemSlots(active, prog, 3, total, true);
          expect(slots.length).toBe(3);
          const uniqueSys = new Set(slots.map((s) => s.sysIdx));
          expect(uniqueSys.size).toBe(3);
          // Active system is ALWAYS pinned to slot `active % 3`
          expect(slots[active % 3]).toEqual({ sysIdx: active, role: 'active' });
          // Whenever another line follows, it is ALWAYS pre-loaded in `(active + 1) % 3`
          if (active + 1 < total) {
            expect(slots[(active + 1) % 3]).toEqual({ sysIdx: active + 1, role: 'up_next' });
          }
        }
      }
    }
  });

  test('disabled half-page turn falls back to clean sequential pagination (for Review & manual browsing)', () => {
    const page1 = computeHalfPageSystemSlots(2, 0.8, 2, 6, false);
    expect(page1.map((s) => s.sysIdx)).toEqual([2, 3]);
    expect(page1[0].role).toBe('active');
    expect(page1[1].role).toBe('up_next');
  });

  test('computeCatchUpRewindBeat snaps cleanly to current bar or previous bar when near downbeat', () => {
    const song = SONG_LIBRARY[0]; // 4/4 time
    // Early in bar 3 (beat 8.5 -> 0.5 beats into bar 3) -> rewinds to start of bar 2 (beat 4)
    expect(computeCatchUpRewindBeat(song, 8.5, 0)).toBe(4);
    // Deep in bar 3 (beat 10.2 -> 2.2 beats into bar 3) -> rewinds to start of bar 3 (beat 8)
    expect(computeCatchUpRewindBeat(song, 10.2, 0)).toBe(8);
    // Respects A-B loop anchor floor
    expect(computeCatchUpRewindBeat(song, 8.5, 8)).toBe(8);
  });

  test('getUpcomingBeatNotes returns the next upcoming chord group strictly ahead of playhead', () => {
    const song = SONG_LIBRARY[0];
    const nextNotes = getUpcomingBeatNotes(song, 0, 2.5);
    expect(nextNotes.length).toBeGreaterThan(0);
    expect(nextNotes[0].beat).toBeGreaterThan(0.12);
    expect(nextNotes[0].beat).toBeLessThanOrEqual(2.51);
  });
});

describe('Note Highway Lane Geometry & Extensible Play Mode Registry', () => {
  test('computeKeyboardLaneGeometry produces exact 1-to-1 non-overlapping white keys and centered black keys', () => {
    const { lanes, laneByMidi, whiteCount, whitePct } = computeKeyboardLaneGeometry(41, 84);
    expect(lanes.length).toBe(84 - 41 + 1);
    expect(whiteCount).toBe(26);
    expect(whitePct).toBeCloseTo(100 / 26, 6);

    const c4 = laneByMidi.get(60)!;
    const cs4 = laneByMidi.get(61)!;
    const d4 = laneByMidi.get(62)!;
    expect(c4.isBlack).toBe(false);
    expect(cs4.isBlack).toBe(true);
    expect(d4.isBlack).toBe(false);
    // C#4 center sits exactly on the C4/D4 boundary
    expect(cs4.centerPct).toBeCloseTo(d4.leftPct, 5);
    expect(cs4.widthPct).toBeCloseTo(whitePct * 0.64, 5);
  });

  test('PLAY_EXPERIENCES registry exposes Staff Walkthrough, Note Highway, and Free-Play Book cleanly', () => {
    const ids = PLAY_EXPERIENCES.map((e) => e.id);
    expect(ids).toEqual(['staff', 'highway', 'freeplay']);

    const highway = getPlayExperience('highway');
    expect(highway.requiresKeyboard).toBe(true);
    expect(highway.supportsScoredPractice).toBe(true);
    expect(highway.defaultPracticeMode).toBe('flow');

    const staff = getPlayExperience('staff');
    expect(staff.supportsScoredPractice).toBe(true);

    const book = getPlayExperience('freeplay');
    expect(book.supportsScoredPractice).toBe(false);
  });
});
