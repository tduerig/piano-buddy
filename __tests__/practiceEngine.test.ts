import {
  beatToSystemIndex,
  buildSessionSummary,
  groupSongByBeat,
  totalSystemsForSong,
} from '../src/engine/practiceEngine';
import { SONG_CHORD_PROGRESSION, SONG_ODE_TO_JOY, SONG_TWINKLE } from '../src/songs/library';

describe('Practice Engine & Static Sheet Paging', () => {
  it('groups simultaneous two-hand notes and chords into unified Wait Mode steps', () => {
    const groups = groupSongByBeat(SONG_CHORD_PROGRESSION);
    // Beat 0 has C3 + C4 + E4 + G4 (4 simultaneous notes!)
    expect(groups[0].beat).toBe(0);
    expect(groups[0].notes.length).toBe(4);
    expect(groups[0].notes.map((n) => n.name)).toEqual(['C3', 'C4', 'E4', 'G4']);
  });

  it('computes static system pages cleanly across multi-system pieces', () => {
    expect(totalSystemsForSong(SONG_TWINKLE)).toBe(1);
    expect(totalSystemsForSong(SONG_ODE_TO_JOY)).toBe(2);
    expect(beatToSystemIndex(SONG_ODE_TO_JOY, 0)).toBe(0);
    expect(beatToSystemIndex(SONG_ODE_TO_JOY, 15.5)).toBe(0);
    expect(beatToSystemIndex(SONG_ODE_TO_JOY, 16)).toBe(1);
  });

  it('generates targeted measure and timing coaching tips', () => {
    const outcomes = Object.fromEntries(
      SONG_TWINKLE.notes.map((n, idx) => [
        n.id,
        idx < 18
          ? { noteId: n.id, status: 'hit' as const, timingDiffMs: -75 }
          : { noteId: n.id, status: 'missed' as const },
      ]),
    );
    const summary = buildSessionSummary(SONG_TWINKLE, 'flow', outcomes, 12, {});
    expect(summary.accuracyPct).toBe(Math.round((18 / SONG_TWINKLE.notes.length) * 100));
    expect(summary.tips.some((t) => t.category === 'timing' && t.title.includes('rushing'))).toBe(true);
    expect(summary.tips.some((t) => t.category === 'pitch' && t.title.includes('Measure'))).toBe(true);
  });
});
