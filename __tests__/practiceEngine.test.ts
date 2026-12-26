import {
  NoteOutcome,
  WrongNoteStamp,
  beatToSystemIndex,
  buildSessionSummary,
  comboMultiplierForStreak,
  comboTierLabel,
  computeFlowStartBeat,
  computeHonestAccuracyPct,
  computeLeadInStatus,
  computeSessionGrade,
  gradeNoteDuration,
  groupSongByBeat,
  leadInLabel,
  measureNumberForBeat,
  scoreForNoteHit,
  totalSystemsForSong,
} from '../src/engine/practiceEngine';
import {
  SONG_CHORD_PROGRESSION,
  SONG_JINGLE_BELLS,
  SONG_LIBRARY,
  SONG_ODE_TO_JOY,
  SONG_TWINKLE,
} from '../src/songs/library';

describe('Practice Engine & Static Sheet Paging', () => {
  it('groups simultaneous two-hand notes and chords into unified Wait Mode steps', () => {
    const groups = groupSongByBeat(SONG_CHORD_PROGRESSION);
    // Beat 0 has C3 + C4 + E4 + G4 (4 simultaneous notes!)
    expect(groups[0].beat).toBe(0);
    expect(groups[0].notes.length).toBe(4);
    expect(groups[0].notes.map((n) => n.name)).toEqual(['C3', 'C4', 'E4', 'G4']);
  });

  it('computes static system pages cleanly across multi-system pieces and narrow overrides', () => {
    expect(totalSystemsForSong(SONG_TWINKLE)).toBe(1);
    expect(totalSystemsForSong(SONG_ODE_TO_JOY)).toBe(2);
    expect(beatToSystemIndex(SONG_ODE_TO_JOY, 0)).toBe(0);
    expect(beatToSystemIndex(SONG_ODE_TO_JOY, 15.5)).toBe(0);
    expect(beatToSystemIndex(SONG_ODE_TO_JOY, 16)).toBe(1);

    // Narrow phone viewport override: 2 measures per system doubles page count cleanly
    expect(totalSystemsForSong(SONG_ODE_TO_JOY, 2)).toBe(4);
    expect(beatToSystemIndex(SONG_ODE_TO_JOY, 7.5, 2)).toBe(0);
    expect(beatToSystemIndex(SONG_ODE_TO_JOY, 8, 2)).toBe(1);
    expect(beatToSystemIndex(SONG_ODE_TO_JOY, 16, 2)).toBe(2);
    expect(measureNumberForBeat(SONG_ODE_TO_JOY, 0)).toBe(1);
    expect(measureNumberForBeat(SONG_ODE_TO_JOY, 4)).toBe(2);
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

describe('Honest Accuracy & Letter Grading', () => {
  it('never reports 100% accuracy when wrong notes occur in Wait Mode and drops grade from S', () => {
    const allHitOutcomes: Record<string, NoteOutcome> = Object.fromEntries(
      SONG_TWINKLE.notes.map((n, idx) => [
        n.id,
        {
          noteId: n.id,
          status: 'hit' as const,
          wrongAttempts: idx === 2 ? 3 : 0,
        },
      ]),
    );

    const wrongStamps: WrongNoteStamp[] = [
      { id: 'w1', beat: 2, midi: 68, name: 'G#4', expectedMidi: 67, hand: 'treble', measureNum: 1 },
      { id: 'w2', beat: 2, midi: 66, name: 'F#4', expectedMidi: 67, hand: 'treble', measureNum: 1 },
      { id: 'w3', beat: 2, midi: 69, name: 'A4', expectedMidi: 67, hand: 'treble', measureNum: 1 },
    ];

    const summary = buildSessionSummary(
      SONG_TWINKLE,
      'wait',
      allHitOutcomes,
      10,
      { 1: [{ expected: 67, heard: 68 }, { expected: 67, heard: 66 }, { expected: 67, heard: 69 }] },
      { wrongNoteStamps: wrongStamps, maxCombo: 10 },
    );

    const expectedAcc = Math.round(
      (SONG_TWINKLE.notes.length / (SONG_TWINKLE.notes.length + wrongStamps.length)) * 100,
    );
    expect(summary.accuracyPct).toBe(expectedAcc);
    expect(summary.accuracyPct).toBeLessThan(100);
    expect(summary.wrongNoteCount).toBe(3);
    expect(summary.cleanHitNotes).toBe(SONG_TWINKLE.notes.length - 1);
    expect(summary.grade).not.toBe('S');
    expect(summary.tips.some((t) => t.title.includes('100%'))).toBe(false);
  });

  it('caps accuracy at <= 99% even when only 1 wrong note or 1 missed note occurs on a huge piece', () => {
    expect(computeHonestAccuracyPct(200, 200, 1)).toBe(99);
    expect(computeHonestAccuracyPct(199, 200, 0)).toBe(99);
    expect(computeHonestAccuracyPct(200, 200, 0)).toBe(100);
    expect(computeHonestAccuracyPct(20, 20, 20)).toBe(50);
    expect(computeHonestAccuracyPct(0, 20, 5)).toBe(0);
    expect(computeHonestAccuracyPct(0, 0, 0)).toBe(0);
  });

  it('penalizes Flow Mode wrong notes even if every song note was hit', () => {
    const allHit: Record<string, NoteOutcome> = Object.fromEntries(
      SONG_TWINKLE.notes.map((n) => [n.id, { noteId: n.id, status: 'hit' as const, timingDiffMs: 8 }]),
    );
    const wrongStamps: WrongNoteStamp[] = Array.from({ length: 8 }, (_, i) => ({
      id: `flow-wrong-${i}`,
      beat: i + 0.5,
      midi: 61,
      name: 'C#4',
      hand: 'treble' as const,
      measureNum: Math.floor(i / 4) + 1,
    }));

    const flawless = buildSessionSummary(SONG_TWINKLE, 'flow', allHit, SONG_TWINKLE.notes.length, {}, {
      wrongNoteStamps: [],
      maxCombo: SONG_TWINKLE.notes.length,
    });
    const sloppy = buildSessionSummary(SONG_TWINKLE, 'flow', allHit, 4, {}, {
      wrongNoteStamps: wrongStamps,
      maxCombo: 4,
    });

    expect(flawless.accuracyPct).toBe(100);
    expect(flawless.grade).toBe('S');
    expect(sloppy.accuracyPct).toBeLessThan(85);
    expect(sloppy.wrongNoteCount).toBe(8);
    expect(sloppy.grade).not.toBe('S');
    expect(['B', 'C', 'D']).toContain(sloppy.grade);
  });

  it('falls back to wrongNotesByMeasure count when wrongNoteStamps option is omitted', () => {
    const allHit: Record<string, NoteOutcome> = Object.fromEntries(
      SONG_TWINKLE.notes.map((n) => [n.id, { noteId: n.id, status: 'hit' as const }]),
    );
    const summary = buildSessionSummary(SONG_TWINKLE, 'wait', allHit, 5, {
      1: [
        { expected: 60, heard: 61 },
        { expected: 67, heard: 68 },
      ],
      2: [{ expected: 69, heard: 70 }],
    });

    expect(summary.wrongNoteCount).toBe(3);
    expect(summary.accuracyPct).toBeLessThan(100);
    expect(summary.grade).not.toBe('S');
  });

  it('maps accuracy, wrong notes, and misses to S/A/B/C/D grades honestly', () => {
    expect(computeSessionGrade(100, 0, 0)).toBe('S');
    expect(computeSessionGrade(99, 1, 0)).toBe('A'); // wrong note blocks S
    expect(computeSessionGrade(96, 0, 1)).toBe('A'); // missed note blocks S
    expect(computeSessionGrade(88, 2, 1)).toBe('A');
    expect(computeSessionGrade(80, 3, 2)).toBe('B');
    expect(computeSessionGrade(65, 5, 4)).toBe('C');
    expect(computeSessionGrade(42, 10, 8)).toBe('D');
  });
});

describe('Combo Multipliers & Consistency Scoring', () => {
  it('scales combo multiplier 1x -> 2x -> 3x -> 4x and produces matching tier labels', () => {
    expect(comboMultiplierForStreak(-2)).toBe(1);
    expect(comboMultiplierForStreak(0)).toBe(1);
    expect(comboMultiplierForStreak(4)).toBe(1);
    expect(comboMultiplierForStreak(5)).toBe(2);
    expect(comboMultiplierForStreak(9)).toBe(2);
    expect(comboMultiplierForStreak(10)).toBe(3);
    expect(comboMultiplierForStreak(19)).toBe(3);
    expect(comboMultiplierForStreak(20)).toBe(4);
    expect(comboMultiplierForStreak(50)).toBe(4);

    expect(comboTierLabel(0)).toBe('');
    expect(comboTierLabel(4)).toBe('');
    expect(comboTierLabel(5)).toBe('2× Warm-Up');
    expect(comboTierLabel(12)).toBe('3× Groove');
    expect(comboTierLabel(24)).toBe('4× On Fire!');
  });

  it('rewards clean hits, higher combo multipliers, and good duration in scoreForNoteHit', () => {
    expect(scoreForNoteHit('hit', 1)).toBe(100);
    expect(scoreForNoteHit('hit', 1, 'good')).toBe(120);
    expect(scoreForNoteHit('hit', 1, 'too_short')).toBe(100);
    expect(scoreForNoteHit('hit', 1, 'too_long')).toBe(100);

    expect(scoreForNoteHit('hit', 5)).toBe(200);
    expect(scoreForNoteHit('hit', 10, 'good')).toBe(320);
    expect(scoreForNoteHit('hit', 20, 'good')).toBe(420);

    expect(scoreForNoteHit('early_late', 1)).toBe(60);
    expect(scoreForNoteHit('early_late', 10, 'good')).toBe(200);
    expect(scoreForNoteHit('hit', 10, 'good')).toBeGreaterThan(
      scoreForNoteHit('early_late', 10, 'good'),
    );
  });

  it('scores a consistent unbroken streak much higher than the same hits with broken combos', () => {
    const unbrokenOutcomes: Record<string, NoteOutcome> = Object.fromEntries(
      SONG_TWINKLE.notes.map((n, idx) => [
        n.id,
        {
          noteId: n.id,
          status: 'hit' as const,
          durationGrade: 'good' as const,
          comboAtHit: idx + 1,
        },
      ]),
    );
    const brokenOutcomes: Record<string, NoteOutcome> = Object.fromEntries(
      SONG_TWINKLE.notes.map((n, idx) => [
        n.id,
        {
          noteId: n.id,
          status: 'hit' as const,
          durationGrade: 'good' as const,
          wrongAttempts: idx % 3 === 0 ? 1 : 0,
          comboAtHit: (idx % 3) + 1,
        },
      ]),
    );

    const consistentSummary = buildSessionSummary(
      SONG_TWINKLE,
      'wait',
      unbrokenOutcomes,
      SONG_TWINKLE.notes.length,
      {},
    );
    const choppySummary = buildSessionSummary(SONG_TWINKLE, 'wait', brokenOutcomes, 3, {});

    expect(consistentSummary.peakMultiplier).toBe(4);
    expect(choppySummary.peakMultiplier).toBe(1);
    expect(consistentSummary.score).toBeGreaterThan(choppySummary.score * 2);
  });
});

describe('Note Duration Grading', () => {
  it('classifies too_short, good, and too_long accurately in Flow Mode', () => {
    // Quarter note at 100 BPM = 600ms
    expect(gradeNoteDuration(200, 600, 'flow')).toBe('too_short'); // < 0.52 * 600 (312ms)
    expect(gradeNoteDuration(311, 600, 'flow')).toBe('too_short');
    expect(gradeNoteDuration(350, 600, 'flow')).toBe('good');
    expect(gradeNoteDuration(600, 600, 'flow')).toBe('good');
    expect(gradeNoteDuration(1040, 600, 'flow')).toBe('good'); // == 1.5 * 600 + 140
    expect(gradeNoteDuration(1050, 600, 'flow')).toBe('too_long'); // > 1040ms

    // Short eighth note (< 320ms): should not nag too_short, but still catches excessive hold
    expect(gradeNoteDuration(100, 260, 'flow')).toBe('good');
    expect(gradeNoteDuration(600, 260, 'flow')).toBe('too_long'); // > 1.5 * 260 + 140 = 530ms
  });

  it('uses relaxed, non-nagging thresholds in Wait Mode', () => {
    // Quarter note (600ms < 700ms): short release is allowed in Wait Mode
    expect(gradeNoteDuration(140, 600, 'wait')).toBe('good');
    expect(gradeNoteDuration(1650, 600, 'wait')).toBe('good'); // <= 2.2 * 600 + 350 (1670ms)
    expect(gradeNoteDuration(1750, 600, 'wait')).toBe('too_long');

    // Half note (1200ms >= 700ms): flags genuinely clipped holds (< 0.35 * 1200 = 420ms)
    expect(gradeNoteDuration(300, 1200, 'wait')).toBe('too_short');
    expect(gradeNoteDuration(500, 1200, 'wait')).toBe('good');
    expect(gradeNoteDuration(3100, 1200, 'wait')).toBe('too_long'); // > 2.2 * 1200 + 350 = 2990ms
  });

  it('returns good for freeplay or missing/invalid durations', () => {
    expect(gradeNoteDuration(50, 1200, 'freeplay')).toBe('good');
    expect(gradeNoteDuration(0, 600, 'flow')).toBe('good');
    expect(gradeNoteDuration(-10, 600, 'flow')).toBe('good');
    expect(gradeNoteDuration(400, 0, 'flow')).toBe('good');
  });
});

describe('Duration & Wrong-Note Coaching Tips', () => {
  it('generates short-note, long-note, and wrong-note coaching tips and counts', () => {
    const outcomes: Record<string, NoteOutcome> = Object.fromEntries(
      SONG_TWINKLE.notes.map((n, idx) => {
        if (idx < 3) {
          return [n.id, { noteId: n.id, status: 'hit' as const, durationGrade: 'too_short' as const }];
        }
        if (idx >= 3 && idx < 6) {
          return [n.id, { noteId: n.id, status: 'hit' as const, durationGrade: 'too_long' as const }];
        }
        return [n.id, { noteId: n.id, status: 'hit' as const, durationGrade: 'good' as const }];
      }),
    );

    const wrongStamps: WrongNoteStamp[] = [
      { id: 's1', beat: 4, midi: 70, name: 'A#4', expectedMidi: 69, hand: 'treble', measureNum: 2 },
      { id: 's2', beat: 5, midi: 70, name: 'A#4', expectedMidi: 69, hand: 'treble', measureNum: 2 },
    ];

    const summary = buildSessionSummary(SONG_TWINKLE, 'flow', outcomes, 9, {}, {
      wrongNoteStamps: wrongStamps,
    });

    expect(summary.shortNotes).toBe(3);
    expect(summary.longNotes).toBe(3);
    expect(summary.tips.some((t) => t.id === 'duration-short' && t.title.includes('3 notes cut short'))).toBe(true);
    expect(summary.tips.some((t) => t.id === 'duration-long' && t.title.includes('3 notes held too long'))).toBe(true);
    expect(summary.tips.some((t) => t.category === 'pitch' && t.title.includes('Measure 2'))).toBe(true);
  });

  it('generates wrong-note overview tip when slips are spread across measures without expectedMidi', () => {
    const outcomes: Record<string, NoteOutcome> = Object.fromEntries(
      SONG_TWINKLE.notes.map((n) => [n.id, { noteId: n.id, status: 'hit' as const }]),
    );
    const wrongStamps: WrongNoteStamp[] = [
      { id: 's1', beat: 1, midi: 61, name: 'C#4', hand: 'treble', measureNum: 1 },
      { id: 's2', beat: 6, midi: 66, name: 'F#4', hand: 'treble', measureNum: 2 },
      { id: 's3', beat: 10, midi: 63, name: 'D#4', hand: 'treble', measureNum: 3 },
    ];

    const summary = buildSessionSummary(SONG_TWINKLE, 'flow', outcomes, 6, {}, {
      wrongNoteStamps: wrongStamps,
    });

    expect(summary.wrongNoteCount).toBe(3);
    expect(summary.tips.some((t) => t.id === 'slip-general' && t.title.includes('3 wrong-key slips'))).toBe(true);
  });
});

describe('Flow Mode Lead-In Count-In', () => {
  it('computes start beats cleanly for 0, 1, and 2 lead-in bars across 4/4, 3/4, and mid-song anchors', () => {
    expect(computeFlowStartBeat(0, 0, 4)).toBe(0);
    expect(computeFlowStartBeat(0, 1, 4)).toBe(-4);
    expect(computeFlowStartBeat(0, 2, 4)).toBe(-8);
    expect(computeFlowStartBeat(0, 1, 3)).toBe(-3);
    expect(computeFlowStartBeat(0, 2, 3)).toBe(-6);
    expect(computeFlowStartBeat(8, 1, 4)).toBe(4);
    expect(computeFlowStartBeat(12, 2, 4)).toBe(4);
  });

  it('tracks bar number, beat-in-bar, and remaining beats accurately during count-in and returns null once Beat 1 arrives', () => {
    // 1-bar count-in in 4/4 starting at beat -4 toward anchor 0
    const b1 = computeLeadInStatus(-4.0, 0, 1, 4);
    expect(b1).toEqual({
      isDownbeat: true,
      barNumber: 1,
      totalBars: 1,
      beatInBar: 1,
      beatsPerBar: 4,
      beatsRemaining: 4,
    });
    const b4 = computeLeadInStatus(-0.4, 0, 1, 4);
    expect(b4?.beatInBar).toBe(4);
    expect(b4?.barNumber).toBe(1);
    expect(b4?.isDownbeat).toBe(false);
    expect(computeLeadInStatus(0, 0, 1, 4)).toBeNull();
    expect(computeLeadInStatus(1.2, 0, 1, 4)).toBeNull();
    expect(computeLeadInStatus(-2.0, 0, 0, 4)).toBeNull();

    // 2-bar count-in in 3/4 starting at beat -6 toward anchor 0
    const waltzBar1 = computeLeadInStatus(-5.5, 0, 2, 3);
    expect(waltzBar1?.barNumber).toBe(1);
    expect(waltzBar1?.beatInBar).toBe(1);
    const waltzBar2Beat3 = computeLeadInStatus(-0.2, 0, 2, 3);
    expect(waltzBar2Beat3?.barNumber).toBe(2);
    expect(waltzBar2Beat3?.beatInBar).toBe(3);

    // Mid-song anchor (Measure 3 = beat 8) with 1-bar lead-in (starts at beat 4)
    const midStart = computeLeadInStatus(4.1, 8, 1, 4);
    expect(midStart?.barNumber).toBe(1);
    expect(midStart?.beatInBar).toBe(1);
    const midBeat3 = computeLeadInStatus(6.5, 8, 1, 4);
    expect(midBeat3?.beatInBar).toBe(3);
    expect(computeLeadInStatus(8.0, 8, 1, 4)).toBeNull();
  });

  it('formats full and compact lead-in labels clearly', () => {
    expect(leadInLabel(0, false)).toBe('Lead-in: Off');
    expect(leadInLabel(1, false)).toBe('Lead-in: 1 Bar');
    expect(leadInLabel(2, false)).toBe('Lead-in: 2 Bars');
    expect(leadInLabel(0, true)).toBe('Lead: Off');
    expect(leadInLabel(1, true)).toBe('Lead: 1 Bar');
    expect(leadInLabel(2, true)).toBe('Lead: 2 Bars');
  });
});

describe('Jingle Bells (Simplified) Song Library Entry', () => {
  it('registers a complete 16-measure two-hand C-position arrangement in SONG_LIBRARY', () => {
    expect(SONG_LIBRARY.some((s) => s.id === 'jingle-bells-simple')).toBe(true);
    expect(SONG_JINGLE_BELLS.timeSignature).toEqual([4, 4]);
    expect(SONG_JINGLE_BELLS.keySignatureFifths).toBe(0);
    expect(SONG_JINGLE_BELLS.notes.length).toBeGreaterThanOrEqual(60);

    const rhNotes = SONG_JINGLE_BELLS.notes.filter((n) => n.hand === 'treble');
    const lhNotes = SONG_JINGLE_BELLS.notes.filter((n) => n.hand === 'bass');
    expect(rhNotes.length).toBeGreaterThanOrEqual(40);
    expect(lhNotes.length).toBeGreaterThanOrEqual(20);

    // Every note is in valid playable piano range with valid beat/duration and fingering
    let maxEndBeat = 0;
    for (const n of SONG_JINGLE_BELLS.notes) {
      expect(n.midi).toBeGreaterThanOrEqual(48); // C3+
      expect(n.midi).toBeLessThanOrEqual(72); // C5
      expect(n.beat).toBeGreaterThanOrEqual(0);
      expect(n.durationBeats).toBeGreaterThan(0);
      expect(n.finger).toBeDefined();
      maxEndBeat = Math.max(maxEndBeat, n.beat + n.durationBeats);
    }
    expect(maxEndBeat).toBe(64); // 16 measures * 4 beats
  });
});
