import { midiToName } from '../dsp/musicTheory';
import { SheetNote, SheetSong, beatToSeconds, songTotalBeats } from '../songs/types';

export type PracticeMode = 'wait' | 'flow' | 'freeplay';
export type NoteStatus = 'pending' | 'target' | 'hit' | 'early_late' | 'missed';
export type DurationGrade = 'good' | 'too_short' | 'too_long';
export type SessionGrade = 'S' | 'A' | 'B' | 'C' | 'D';

export interface WrongNoteStamp {
  id: string;
  beat: number;
  midi: number;
  name: string;
  expectedMidi?: number;
  hand: 'treble' | 'bass';
  measureNum: number;
}

export interface NoteOutcome {
  noteId: string;
  status: NoteStatus;
  timingDiffMs?: number; // negative = early, positive = late
  wrongMidiHeard?: number;
  wrongAttempts?: number;
  heldMs?: number;
  expectedMs?: number;
  durationGrade?: DurationGrade;
  comboAtHit?: number;
  pointsEarned?: number;
  confidence?: number; // 0..1 acoustic detection confidence
}

export interface NoteBreakdownItem {
  noteId: string;
  name: string;
  measureNum: number;
  beat: number;
  hand: 'treble' | 'bass';
  status: NoteStatus;
  isRepeat: boolean;
  timingDiffMs?: number;
  confidencePct?: number;
  wrongAttempts: number;
  durationGrade?: DurationGrade;
}

export interface PracticeTip {
  id: string;
  category: 'praise' | 'pitch' | 'timing' | 'technique';
  title: string;
  detail: string;
}

export interface SessionSummary {
  songTitle: string;
  mode: PracticeMode;
  accuracyPct: number;
  perfectPct: number;
  avgTimingOffsetMs: number;
  bestStreak: number;
  xpEarned: number;
  totalNotes: number;
  hitNotes: number;
  missedNotes: number;
  missedRepeats: number;
  avgMicConfidencePct: number;
  score: number;
  maxCombo: number;
  peakMultiplier: number;
  wrongNoteCount: number;
  cleanHitNotes: number;
  shortNotes: number;
  longNotes: number;
  grade: SessionGrade;
  tips: PracticeTip[];
  noteBreakdown: NoteBreakdownItem[];
}

export interface SessionSummaryOptions {
  wrongNoteStamps?: WrongNoteStamp[];
  score?: number;
  maxCombo?: number;
}

export interface ChordGroup {
  beat: number;
  notes: SheetNote[];
}

/**
 * Maps a consecutive hit streak (combo) to its score multiplier:
 * 0-4 => 1x, 5-9 => 2x, 10-19 => 3x, 20+ => 4x.
 */
export function comboMultiplierForStreak(combo: number): number {
  const c = Math.max(0, Math.floor(Number.isFinite(combo) ? combo : 0));
  if (c >= 20) return 4;
  if (c >= 10) return 3;
  if (c >= 5) return 2;
  return 1;
}

/**
 * Returns a short, encouraging tier label once the player builds a combo multiplier.
 */
export function comboTierLabel(combo: number): string {
  const c = Math.max(0, Math.floor(Number.isFinite(combo) ? combo : 0));
  if (c >= 20) return '4× On Fire!';
  if (c >= 10) return '3× Groove';
  if (c >= 5) return '2× Warm-Up';
  return '';
}

/**
 * Calculates points earned for a hit note, rewarding clean hits, active combo multiplier,
 * and a small bonus when held for a musical ('good') duration.
 */
export function scoreForNoteHit(
  status: 'hit' | 'early_late',
  combo: number,
  durationGrade?: DurationGrade,
): number {
  const base = status === 'hit' ? 100 : 60;
  const multiplier = comboMultiplierForStreak(combo);
  const durationBonus = durationGrade === 'good' ? 20 : 0;
  return base * multiplier + durationBonus;
}

/**
 * Grades how long a key was held relative to its notated duration, using careful
 * musical tolerances so normal phrasing isn't penalized while clipped or blurred
 * holds are caught clearly.
 */
export function gradeNoteDuration(
  heldMs: number,
  expectedMs: number,
  mode: PracticeMode,
): DurationGrade {
  if (
    mode === 'freeplay' ||
    !Number.isFinite(heldMs) ||
    !Number.isFinite(expectedMs) ||
    heldMs <= 0 ||
    expectedMs <= 0
  ) {
    return 'good';
  }

  if (mode === 'wait') {
    if (expectedMs >= 700 && heldMs < 0.35 * expectedMs) {
      return 'too_short';
    }
    if (heldMs > 2.2 * expectedMs + 350) {
      return 'too_long';
    }
    return 'good';
  }

  // Flow Mode
  if (expectedMs >= 320 && heldMs < 0.52 * expectedMs) {
    return 'too_short';
  }
  if (heldMs > 1.5 * expectedMs + 140) {
    return 'too_long';
  }
  return 'good';
}

/**
 * Computes honest accuracy percentage factoring in both missed notes and wrong notes.
 * Strictly capped at <= 99% whenever any wrong note or missed note occurred.
 */
export function computeHonestAccuracyPct(
  hitNotes: number,
  totalNotes: number,
  wrongNoteCount: number,
): number {
  if (totalNotes <= 0) return 0;
  const safeHits = Math.max(0, Math.min(totalNotes, hitNotes));
  const safeWrong = Math.max(0, Math.floor(wrongNoteCount));
  const missedNotes = Math.max(0, totalNotes - safeHits);
  const raw = Math.round((safeHits / Math.max(1, totalNotes + safeWrong)) * 100);
  let clamped = Math.max(0, Math.min(100, raw));
  if ((safeWrong > 0 || missedNotes > 0) && clamped >= 100) {
    clamped = 99;
  }
  return clamped;
}

/**
 * Assigns an honest letter grade. S-rank requires >= 95% accuracy with zero wrong notes
 * and zero missed notes.
 */
export function computeSessionGrade(
  accuracyPct: number,
  wrongNoteCount: number,
  missedNotes: number,
): SessionGrade {
  if (accuracyPct >= 95 && wrongNoteCount === 0 && missedNotes === 0) return 'S';
  if (accuracyPct >= 88) return 'A';
  if (accuracyPct >= 75) return 'B';
  if (accuracyPct >= 60) return 'C';
  return 'D';
}

/**
 * Groups notes that occur on the same beat (within 0.02 beats) into simultaneous chord steps.
 */
export function groupSongByBeat(song: SheetSong): ChordGroup[] {
  const sorted = [...song.notes].sort((a, b) => a.beat - b.beat || a.midi - b.midi);
  const groups: ChordGroup[] = [];
  for (const note of sorted) {
    const last = groups[groups.length - 1];
    if (last && Math.abs(last.beat - note.beat) < 0.02) {
      last.notes.push(note);
    } else {
      groups.push({ beat: note.beat, notes: [note] });
    }
  }
  return groups;
}

export function beatsPerMeasure(song: SheetSong): number {
  return song.timeSignature[0] * (4 / song.timeSignature[1]);
}

export function measureNumberForBeat(song: SheetSong, beat: number): number {
  const bpmMeasure = beatsPerMeasure(song);
  return Math.max(1, Math.floor(Math.max(0, beat) / bpmMeasure) + 1);
}

export function effectiveMeasuresPerSystem(
  song: SheetSong,
  measuresPerSystemOverride?: number,
): number {
  const m = measuresPerSystemOverride ?? song.measuresPerSystem;
  return Math.max(1, Math.floor(m));
}

export function totalSystemsForSong(
  song: SheetSong,
  measuresPerSystemOverride?: number,
): number {
  const bpmMeasure = beatsPerMeasure(song);
  const totalMeasures = Math.max(1, Math.ceil(songTotalBeats(song) / bpmMeasure));
  const mps = effectiveMeasuresPerSystem(song, measuresPerSystemOverride);
  return Math.max(1, Math.ceil(totalMeasures / mps));
}

export function beatToSystemIndex(
  song: SheetSong,
  beat: number,
  measuresPerSystemOverride?: number,
): number {
  const bpmMeasure = beatsPerMeasure(song);
  const mps = effectiveMeasuresPerSystem(song, measuresPerSystemOverride);
  const systemBeats = bpmMeasure * mps;
  const maxSys = totalSystemsForSong(song, mps) - 1;
  return Math.max(0, Math.min(maxSys, Math.floor(Math.max(0, beat) / systemBeats)));
}

/**
 * Generates concrete, encouraging musical coaching tips from a finished (or mid-song) run.
 */
export function generateSessionTips(
  song: SheetSong,
  outcomes: Record<string, NoteOutcome>,
  bestStreak: number,
  mode: PracticeMode,
  wrongNotesByMeasure: Record<number, Array<{ expected: number; heard: number }>>,
  wrongNoteStamps?: WrongNoteStamp[],
): PracticeTip[] {
  const tips: PracticeTip[] = [];
  const total = song.notes.length;
  const values = Object.values(outcomes);
  const hits = values.filter((o) => o.status === 'hit' || o.status === 'early_late');
  const misses = values.filter((o) => o.status === 'missed');

  // Consolidate wrong-note slips by measure from stamps (when provided) or legacy map
  const slipsByMeasure: Record<number, Array<{ expected?: number; heard: number; name?: string }>> = {};
  if (wrongNoteStamps !== undefined) {
    for (const stamp of wrongNoteStamps) {
      const m = Math.max(1, stamp.measureNum);
      (slipsByMeasure[m] ??= []).push({
        expected: stamp.expectedMidi,
        heard: stamp.midi,
        name: stamp.name,
      });
    }
  } else {
    for (const [mStr, entries] of Object.entries(wrongNotesByMeasure)) {
      const m = Number(mStr);
      if (entries.length > 0) {
        slipsByMeasure[m] = entries.map((e) => ({ expected: e.expected, heard: e.heard }));
      }
    }
  }

  const totalWrong =
    wrongNoteStamps !== undefined
      ? wrongNoteStamps.length
      : Object.values(wrongNotesByMeasure).reduce((sum, arr) => sum + arr.length, 0);

  const accuracy = computeHonestAccuracyPct(hits.length, total, totalWrong);
  const peakMult = comboMultiplierForStreak(bestStreak);

  if (accuracy >= 92) {
    tips.push({
      id: 'praise-accuracy',
      category: 'praise',
      title: `Crisp reading — ${accuracy}% accuracy!`,
      detail:
        bestStreak >= 8
          ? `You locked in a ${bestStreak}-note combo (${peakMult}× multiplier). Try bumping tempo +10% or switching to Flow Mode.`
          : 'Great pitch control across the staff. Keep your wrists relaxed as you speed up.',
    });
  } else if (accuracy >= 75) {
    tips.push({
      id: 'praise-solid',
      category: 'praise',
      title: `Solid progress (${accuracy}% accuracy)`,
      detail: 'Your hands are finding the shapes — loop any red measures in Wait Mode to lock them into muscle memory.',
    });
  }

  // Find worst measure for targeted pitch coaching
  const bpmMeasure = beatsPerMeasure(song);
  const missesPerMeasure = new Map<number, SheetNote[]>();
  for (const note of song.notes) {
    const out = outcomes[note.id];
    if (out?.status === 'missed') {
      const m = Math.floor(note.beat / bpmMeasure) + 1;
      const list = missesPerMeasure.get(m) ?? [];
      list.push(note);
      missesPerMeasure.set(m, list);
    }
  }

  let worstMeasure = -1;
  let worstCount = 0;
  for (const [m, list] of missesPerMeasure.entries()) {
    if (list.length > worstCount) {
      worstCount = list.length;
      worstMeasure = m;
    }
  }

  if (worstMeasure !== -1) {
    const missedInBar = missesPerMeasure.get(worstMeasure)!;
    const noteNames = [...new Set(missedInBar.map((n) => n.name))].slice(0, 3).join(', ');
    tips.push({
      id: `pitch-m${worstMeasure}`,
      category: 'pitch',
      title: `Focus spot: Measure ${worstMeasure}`,
      detail: `Missed ${noteNames} in bar ${worstMeasure}. Tap measure ${worstMeasure} on the sheet to jump straight there and drill it slowly.`,
    });
  }

  // Wrong-note slip coaching (both Wait Mode and Flow Mode)
  const slipMeasures = Object.entries(slipsByMeasure).sort(
    (a, b) => b[1].length - a[1].length,
  );
  if (slipMeasures.length > 0 && slipMeasures[0][1].length >= 2) {
    const [mStr, slips] = slipMeasures[0];
    const sample = slips[0];
    const heardName = sample.name ?? midiToName(sample.heard);
    if (typeof sample.expected === 'number') {
      const delta = sample.heard - sample.expected;
      const dir = delta > 0 ? 'higher' : 'lower';
      const steps = Math.abs(delta) === 1 ? 'a half-step' : `${Math.abs(delta)} semitones`;
      tips.push({
        id: `slip-m${mStr}`,
        category: 'pitch',
        title: `Watch key signature in Measure ${mStr}`,
        detail: `Played ${heardName} instead of ${midiToName(sample.expected)} (${steps} ${dir}). Toggle Review Marks on the sheet to inspect the red ✕ notes.`,
      });
    } else {
      tips.push({
        id: `slip-m${mStr}`,
        category: 'pitch',
        title: `${slips.length} wrong-key slips in Measure ${mStr}`,
        detail: `Extra keys like ${heardName} showed up in bar ${mStr}. Open Review on Sheet to see the red ✕ marks and clean up that hand shape.`,
      });
    }
  } else if (totalWrong >= 2) {
    const barList = slipMeasures
      .slice(0, 3)
      .map(([mStr]) => `bar ${mStr}`)
      .join(', ');
    tips.push({
      id: 'slip-general',
      category: 'pitch',
      title: `Clean up ${totalWrong} wrong-key slips`,
      detail: barList
        ? `A few stray keys landed around ${barList}. Tap Review on Sheet to inspect the red ✕ marks and protect your combo.`
        : 'A few stray keys broke your combo. Tap Review on Sheet to inspect the red ✕ marks and practice those transitions slowly.',
    });
  } else if (totalWrong === 1 && worstMeasure === -1) {
    const [mStr, slips] = slipMeasures[0] ?? ['1', []];
    const sample = slips[0];
    const heardName = sample ? sample.name ?? midiToName(sample.heard) : 'a stray key';
    tips.push({
      id: `slip-single-m${mStr}`,
      category: 'pitch',
      title: `Almost spotless — 1 slip in Measure ${mStr}`,
      detail:
        sample && typeof sample.expected === 'number'
          ? `Caught ${heardName} instead of ${midiToName(sample.expected)} in bar ${mStr}. One clean pass and you've got S-rank!`
          : `One stray key (${heardName}) in bar ${mStr} kept you off S-rank — tap Review on Sheet to spot it.`,
    });
  }

  // Note duration coaching (staccato/clipped or overlong/blurred)
  const shortNotes = values.filter((o) => o.durationGrade === 'too_short').length;
  const longNotes = values.filter((o) => o.durationGrade === 'too_long').length;

  if (shortNotes >= 2) {
    tips.push({
      id: 'duration-short',
      category: 'timing',
      title: `${shortNotes} notes cut short (too staccato)`,
      detail:
        'Hold notes closer to their full beat value before lifting — count steadily through half and whole notes so phrases sing.',
    });
  }

  if (longNotes >= 2) {
    tips.push({
      id: 'duration-long',
      category: 'timing',
      title: `${longNotes} notes held too long`,
      detail:
        'Lift keys cleanly before the next beat so sustained tones do not blur or overlap into the following harmony.',
    });
  }

  // Timing drift coaching (Flow Mode)
  if (mode === 'flow') {
    const diffs = hits
      .map((h) => h.timingDiffMs)
      .filter((d): d is number => typeof d === 'number');
    if (diffs.length >= 4) {
      const avgDiff = diffs.reduce((a, b) => a + b, 0) / diffs.length;
      if (avgDiff < -45) {
        tips.push({
          id: 'timing-early',
          category: 'timing',
          title: `Slightly rushing (~${Math.abs(Math.round(avgDiff))}ms early)`,
          detail: 'Let the playhead reach the notehead before striking — counting "1-2-3-4" out loud steadies the groove.',
        });
      } else if (avgDiff > 55) {
        tips.push({
          id: 'timing-late',
          category: 'timing',
          title: `Slightly behind the beat (~+${Math.round(avgDiff)}ms)`,
          detail: 'Look one beat ahead of the playhead so your fingers prep early, or drop tempo to 80%.',
        });
      } else {
        tips.push({
          id: 'timing-pocket',
          category: 'timing',
          title: 'Right in the pocket!',
          detail: `Average timing error was only ${Math.abs(Math.round(avgDiff))}ms — super steady pulse.`,
        });
      }
    }
  }

  // Bass vs Treble balance tip
  const bassNotes = song.notes.filter((n) => n.hand === 'bass');
  const bassMisses = bassNotes.filter((n) => outcomes[n.id]?.status === 'missed').length;
  if (bassNotes.length >= 4 && bassMisses / bassNotes.length > 0.35 && misses.length > 0) {
    tips.push({
      id: 'tech-bass',
      category: 'technique',
      title: 'Left-hand bass boost',
      detail: 'Several bass-clef notes were soft or missed — play the left hand firmly so the soundboard projects clearly into the mic.',
    });
  }

  if (tips.length === 0) {
    tips.push({
      id: 'default-tip',
      category: 'technique',
      title: 'Keep building sight-reading flow',
      detail: 'Try hiding Note Labels once a piece feels comfortable so your eyes read staff intervals directly.',
    });
  }

  return tips.slice(0, 5);
}

function deriveScoreFromOutcomes(
  song: SheetSong,
  outcomes: Record<string, NoteOutcome>,
): number {
  let runningCombo = 0;
  let totalScore = 0;
  for (const note of song.notes) {
    const out = outcomes[note.id];
    if (!out) continue;
    if (typeof out.pointsEarned === 'number') {
      totalScore += Math.max(0, Math.round(out.pointsEarned));
      if (out.status === 'hit' || out.status === 'early_late') {
        runningCombo = out.comboAtHit ?? runningCombo + 1;
      } else if (out.status === 'missed') {
        runningCombo = 0;
      }
      continue;
    }
    if (out.status === 'hit' || out.status === 'early_late') {
      if ((out.wrongAttempts ?? 0) > 0) {
        runningCombo = 1;
      } else {
        runningCombo += 1;
      }
      const comboForHit = out.comboAtHit ?? runningCombo;
      totalScore += scoreForNoteHit(out.status, comboForHit, out.durationGrade);
    } else if (out.status === 'missed') {
      runningCombo = 0;
    }
  }
  return totalScore;
}

export function buildSessionSummary(
  song: SheetSong,
  mode: PracticeMode,
  outcomes: Record<string, NoteOutcome>,
  bestStreak: number,
  wrongNotesByMeasure: Record<number, Array<{ expected: number; heard: number }>>,
  options?: SessionSummaryOptions,
): SessionSummary {
  const totalNotes = song.notes.length;
  const list = Object.values(outcomes);
  const cleanHitNotes = list.filter(
    (o) => o.status === 'hit' && (o.wrongAttempts ?? 0) === 0,
  ).length;
  const hitNotes = list.filter((o) => o.status === 'hit' || o.status === 'early_late').length;
  const missedNotes = Math.max(0, totalNotes - hitNotes);

  const wrongFromMeasures = Object.values(wrongNotesByMeasure).reduce(
    (sum, arr) => sum + arr.length,
    0,
  );
  const wrongNoteCount =
    options?.wrongNoteStamps !== undefined
      ? options.wrongNoteStamps.length
      : wrongFromMeasures;

  const accuracyPct = computeHonestAccuracyPct(hitNotes, totalNotes, wrongNoteCount);
  const perfectPct = totalNotes > 0 ? Math.round((cleanHitNotes / totalNotes) * 100) : 0;

  const diffs = list
    .map((o) => o.timingDiffMs)
    .filter((d): d is number => typeof d === 'number');
  const avgTimingOffsetMs =
    diffs.length > 0 ? Math.round(diffs.reduce((a, b) => a + b, 0) / diffs.length) : 0;

  const maxCombo = Math.max(
    0,
    Math.floor(options?.maxCombo ?? bestStreak),
  );
  const peakMultiplier = comboMultiplierForStreak(maxCombo);
  const score =
    typeof options?.score === 'number'
      ? Math.max(0, Math.round(options.score))
      : deriveScoreFromOutcomes(song, outcomes);

  const shortNotes = list.filter((o) => o.durationGrade === 'too_short').length;
  const longNotes = list.filter((o) => o.durationGrade === 'too_long').length;
  const grade = computeSessionGrade(accuracyPct, wrongNoteCount, missedNotes);

  const xpEarned = Math.max(
    0,
    hitNotes * 10 + maxCombo * 5 + Math.round(score / 150) + (accuracyPct >= 90 ? 50 : 0),
  );

  // Build chronological per-note breakdown and detect missed consecutive repeated notes (e.g. C4-C4)
  const sortedNotes = [...song.notes].sort((a, b) => a.beat - b.beat || a.midi - b.midi);
  const lastMidiByHand: Partial<Record<'treble' | 'bass', number>> = {};
  let missedRepeats = 0;
  let confSum = 0;
  let confCount = 0;
  const noteBreakdown: NoteBreakdownItem[] = sortedNotes.map((note) => {
    const out = outcomes[note.id];
    const status: NoteStatus = out?.status ?? 'missed';
    const isRepeat = lastMidiByHand[note.hand] === note.midi;
    lastMidiByHand[note.hand] = note.midi;
    if (isRepeat && status === 'missed') {
      missedRepeats++;
    }
    let confidencePct: number | undefined;
    if (typeof out?.confidence === 'number' && Number.isFinite(out.confidence)) {
      const pct = Math.round(Math.max(0, Math.min(1, out.confidence)) * 100);
      confidencePct = pct;
      confSum += pct;
      confCount++;
    }
    return {
      noteId: note.id,
      name: note.name,
      measureNum: measureNumberForBeat(song, note.beat),
      beat: note.beat,
      hand: note.hand,
      status,
      isRepeat,
      timingDiffMs:
        typeof out?.timingDiffMs === 'number' ? Math.round(out.timingDiffMs) : undefined,
      confidencePct,
      wrongAttempts: out?.wrongAttempts ?? 0,
      durationGrade: out?.durationGrade,
    };
  });

  const avgMicConfidencePct =
    confCount > 0 ? Math.round(confSum / confCount) : hitNotes > 0 ? 96 : 0;

  return {
    songTitle: song.title,
    mode,
    accuracyPct,
    perfectPct,
    avgTimingOffsetMs,
    bestStreak: maxCombo,
    xpEarned,
    totalNotes,
    hitNotes,
    missedNotes,
    missedRepeats,
    avgMicConfidencePct,
    score,
    maxCombo,
    peakMultiplier,
    wrongNoteCount,
    cleanHitNotes,
    shortNotes,
    longNotes,
    grade,
    tips: generateSessionTips(
      song,
      outcomes,
      maxCombo,
      mode,
      wrongNotesByMeasure,
      options?.wrongNoteStamps,
    ),
    noteBreakdown,
  };
}

/**
 * Returns true if `heardMidi` is an acoustic overtone (2f0, 3f0, 4f0, 5f0, 6f0), sympathetic
 * sub-octave (-12, -24), unison rebound (0), or ±1-semitone spectral-skirt transient of `refMidi`.
 */
export function isTransientAcousticGhost(
  heardMidi: number,
  refMidi: number,
  allowAdjacentSkirt = true,
): boolean {
  const diff = heardMidi - refMidi;
  if (
    diff === 0 ||
    diff === 12 ||
    diff === -12 ||
    diff === 19 ||
    diff === 24 ||
    diff === -24 ||
    diff === 28 ||
    diff === 31
  ) {
    return true;
  }
  return allowAdjacentSkirt && (diff === 1 || diff === -1);
}

export interface ScoreEvalEvent {
  type: 'noteOn' | 'noteOff';
  midi: number;
  timeMs: number;
  confidence?: number;
}

/**
 * Deadlock-proof subset chord satisfaction check (`expectedPitches ⊆ matchedWindowPitches`):
 * Returns true as soon as every expected pitch in `expectedMidis` was either already satisfied
 * in the current beat OR struck within the `chordSlopMs` (~200 ms) two-hand window — regardless
 * of any extra co-active harmonic ghosts (e.g. G3, E4, G4 alongside C3 + C4).
 */
export function hasSubsetChordSatisfaction(
  expectedMidis: number[],
  satisfiedMidis: Set<number>,
  recentOnsets: Array<{ midi: number; timeMs: number }>,
  nowMs: number,
  chordSlopMs = 200,
): boolean {
  if (expectedMidis.length === 0) return true;
  for (const midi of expectedMidis) {
    if (satisfiedMidis.has(midi)) continue;
    const hitInWindow = recentOnsets.some(
      (o) => o.midi === midi && nowMs - o.timeMs <= chordSlopMs,
    );
    if (!hitInWindow) return false;
  }
  return true;
}

/**
 * Score-aware acoustic grading evaluator for deterministic verification and real-time parity.
 *
 * Anti-deadlock & anti-double-penalty rules:
 * 1. Subset + 200 ms two-hand chord-slop advancement (`expectedPitches ⊆ matchedWindowPitches`):
 *    co-active harmonic ghosts (G3, E4, G4) NEVER block beat advancement!
 * 2. Score-Context Harmonic Forgiveness: co-occurring overtones (2f0..6f0) or brief (<90ms)
 *    ±1-semitone spectral-skirt transients of any currently sustaining or just-struck expected
 *    note are NEVER counted as wrong notes.
 * 3. Unexpected non-harmonic pitches are ONLY penalized if they sustain >= 90ms as the
 *    dominant new onset when no expected target note was struck in that window.
 */
export function evaluateScorePerformance(
  song: SheetSong,
  events: ScoreEvalEvent[],
  options?: {
    mode?: 'wait' | 'flow';
    bpm?: number;
    leadInMs?: number;
    minWrongSustainMs?: number;
    ghostGraceMs?: number;
    chordSlopMs?: number;
  },
): SessionSummary {
  const mode = options?.mode ?? 'wait';
  const bpm = options?.bpm ?? song.bpm;
  const leadInMs = options?.leadInMs ?? 0;
  const minWrongSustainMs = options?.minWrongSustainMs ?? 90;
  const ghostGraceMs = options?.ghostGraceMs ?? 120;
  const chordSlopMs = options?.chordSlopMs ?? 200;

  const groups = groupSongByBeat(song);
  const outcomes: Record<string, NoteOutcome> = {};
  const wrongStamps: WrongNoteStamp[] = [];
  const wrongByMeasure: Record<number, Array<{ expected: number; heard: number }>> = {};
  const preferFlats = song.keySignatureFifths < 0;

  let groupIdx = 0;
  const satisfiedInGroup = new Set<string>();
  const recentHits: Array<{ midi: number; timeMs: number; releaseByMs: number }> = [];
  const recentWindowOnsets: Array<{ midi: number; timeMs: number; confidence?: number }> = [];
  const pendingWrongs = new Map<
    number,
    { midi: number; onsetMs: number; beat: number; expectedMidi?: number; targetNoteId?: string }
  >();

  let combo = 0;
  let maxCombo = 0;
  let score = 0;
  let stampSeq = 0;

  const isForgivenByRecentOrSustaining = (midi: number, atMs: number): boolean =>
    recentHits.some(
      (h) =>
        (atMs >= h.timeMs - ghostGraceMs &&
          atMs <= Math.max(h.releaseByMs, h.timeMs + 750) &&
          isTransientAcousticGhost(midi, h.midi, Math.abs(atMs - h.timeMs) <= minWrongSustainMs)) ||
        (Math.abs(h.timeMs - atMs) <= ghostGraceMs && isTransientAcousticGhost(midi, h.midi, true)),
    );

  const flushConfirmedWrongs = (nowMs: number, force = false) => {
    for (const [midi, pw] of [...pendingWrongs.entries()]) {
      if (!force && nowMs - pw.onsetMs < minWrongSustainMs) continue;
      pendingWrongs.delete(midi);
      if (isForgivenByRecentOrSustaining(midi, pw.onsetMs)) continue;

      combo = 0;
      const measureNum = measureNumberForBeat(song, pw.beat);
      wrongStamps.push({
        id: `eval-w-${stampSeq++}`,
        beat: pw.beat,
        midi,
        name: midiToName(midi, preferFlats),
        expectedMidi: pw.expectedMidi,
        hand: midi >= 60 ? 'treble' : 'bass',
        measureNum,
      });
      if (typeof pw.expectedMidi === 'number') {
        (wrongByMeasure[measureNum] ??= []).push({ expected: pw.expectedMidi, heard: midi });
      }
      if (pw.targetNoteId && outcomes[pw.targetNoteId]) {
        outcomes[pw.targetNoteId].wrongAttempts = (outcomes[pw.targetNoteId].wrongAttempts ?? 0) + 1;
      }
    }
  };

  const orderedEvents = [...events].sort((a, b) => a.timeMs - b.timeMs);

  for (const ev of orderedEvents) {
    flushConfirmedWrongs(ev.timeMs, false);

    if (ev.type === 'noteOff') {
      const pw = pendingWrongs.get(ev.midi);
      if (pw && ev.timeMs - pw.onsetMs < minWrongSustainMs) {
        pendingWrongs.delete(ev.midi);
      }
      continue;
    }

    // Track 200ms subset window onsets
    recentWindowOnsets.push({ midi: ev.midi, timeMs: ev.timeMs, confidence: ev.confidence });
    while (
      recentWindowOnsets.length > 0 &&
      ev.timeMs - recentWindowOnsets[0].timeMs > chordSlopMs
    ) {
      recentWindowOnsets.shift();
    }

    if (mode === 'wait') {
      const group = groups[groupIdx];
      if (!group) continue;
      const match = group.notes.find(
        (n) => n.midi === ev.midi && !satisfiedInGroup.has(n.id),
      );
      if (match) {
        const creditNote = (note: SheetNote, conf?: number) => {
          satisfiedInGroup.add(note.id);
          const expectedMs = Math.round(songBeatToMs(note.durationBeats, bpm));
          recentHits.push({
            midi: note.midi,
            timeMs: ev.timeMs,
            releaseByMs: ev.timeMs + expectedMs + 250,
          });
          // Drop any pending transient harmonic/skirt ghost co-occurring with this hit
          for (const [wMidi, pw] of [...pendingWrongs.entries()]) {
            if (
              Math.abs(ev.timeMs - pw.onsetMs) <= ghostGraceMs &&
              isTransientAcousticGhost(wMidi, note.midi, true)
            ) {
              pendingWrongs.delete(wMidi);
            }
          }
          combo += 1;
          if (combo > maxCombo) maxCombo = combo;
          const pts = scoreForNoteHit('hit', combo);
          score += pts;
          outcomes[note.id] = {
            noteId: note.id,
            status: 'hit',
            timingDiffMs: 0,
            expectedMs,
            comboAtHit: combo,
            pointsEarned: pts,
            confidence: conf ?? ev.confidence ?? 1,
          };
        };

        creditNote(match, ev.confidence);

        // Subset + 200ms two-hand chord-slop matching: also satisfy any sibling expected note
        // struck within the last 200ms (even if extra harmonic ghosts fired in between!)
        for (const sibling of group.notes) {
          if (satisfiedInGroup.has(sibling.id)) continue;
          const recentSib = recentWindowOnsets.find(
            (o) => o.midi === sibling.midi && ev.timeMs - o.timeMs <= chordSlopMs,
          );
          if (recentSib) {
            creditNote(sibling, recentSib.confidence);
          }
        }

        if (group.notes.every((n) => satisfiedInGroup.has(n.id))) {
          satisfiedInGroup.clear();
          groupIdx++;
        }
      } else {
        const isImmediateGhost =
          isForgivenByRecentOrSustaining(ev.midi, ev.timeMs) ||
          group.notes.some(
            (n) => satisfiedInGroup.has(n.id) && isTransientAcousticGhost(ev.midi, n.midi, true),
          );
        if (!isImmediateGhost) {
          const pending = group.notes.filter((n) => !satisfiedInGroup.has(n.id));
          const nearest = pending.length
            ? pending.reduce((b, n) =>
                Math.abs(n.midi - ev.midi) < Math.abs(b.midi - ev.midi) ? n : b,
              )
            : undefined;
          pendingWrongs.set(ev.midi, {
            midi: ev.midi,
            onsetMs: ev.timeMs,
            beat: group.beat,
            expectedMidi: nearest?.midi,
            targetNoteId: nearest?.id,
          });
        }
      }
    } else {
      // Flow mode evaluation against scheduled beat times
      const playBeat = ((ev.timeMs - leadInMs) / 60000) * bpm;
      const windowBeats = (0.34 * bpm) / 60;
      let bestNote: SheetNote | null = null;
      let bestDist = Infinity;
      for (const note of song.notes) {
        if (note.midi !== ev.midi || outcomes[note.id]) continue;
        const d = Math.abs(note.beat - playBeat);
        if (d <= windowBeats && d < bestDist) {
          bestDist = d;
          bestNote = note;
        }
      }
      if (bestNote) {
        const expectedMs = Math.round(songBeatToMs(bestNote.durationBeats, bpm));
        recentHits.push({
          midi: bestNote.midi,
          timeMs: ev.timeMs,
          releaseByMs: ev.timeMs + expectedMs + 250,
        });
        for (const [wMidi, pw] of [...pendingWrongs.entries()]) {
          if (
            Math.abs(ev.timeMs - pw.onsetMs) <= ghostGraceMs &&
            isTransientAcousticGhost(wMidi, bestNote.midi, true)
          ) {
            pendingWrongs.delete(wMidi);
          }
        }
        const diffMs = ((playBeat - bestNote.beat) * 60000) / bpm;
        const status: 'hit' | 'early_late' = Math.abs(diffMs) <= 135 ? 'hit' : 'early_late';
        combo += 1;
        if (combo > maxCombo) maxCombo = combo;
        const pts = scoreForNoteHit(status, combo);
        score += pts;
        outcomes[bestNote.id] = {
          noteId: bestNote.id,
          status,
          timingDiffMs: diffMs,
          expectedMs,
          comboAtHit: combo,
          pointsEarned: pts,
          confidence: ev.confidence ?? 1,
        };
      } else if (playBeat >= -0.25 && playBeat <= songTotalBeats(song) + 0.35) {
        const isImmediateGhost = isForgivenByRecentOrSustaining(ev.midi, ev.timeMs);
        if (!isImmediateGhost) {
          pendingWrongs.set(ev.midi, {
            midi: ev.midi,
            onsetMs: ev.timeMs,
            beat: Math.max(0, playBeat),
          });
        }
      }
    }
  }

  // Finalize any sustained wrong notes still open at end of stream
  const lastTimeMs = events.length > 0 ? events[events.length - 1].timeMs + minWrongSustainMs : 0;
  flushConfirmedWrongs(lastTimeMs, false);

  for (const note of song.notes) {
    if (!outcomes[note.id]) {
      outcomes[note.id] = { noteId: note.id, status: 'missed' };
    }
  }

  return buildSessionSummary(song, mode, outcomes, maxCombo, wrongByMeasure, {
    wrongNoteStamps: wrongStamps,
    score,
    maxCombo,
  });
}

export function songBpmAtScale(song: SheetSong, tempoScale: number): number {
  return Math.max(40, Math.round(song.bpm * tempoScale));
}

export function songBeatToMs(beat: number, bpm: number): number {
  return beatToSeconds(beat, bpm) * 1000;
}

export type LeadInMeasures = 0 | 1 | 2;

export interface LeadInStatus {
  /** 1-based bar index inside the count-in (1..leadInMeasures) */
  barNumber: number;
  /** Total lead-in bars (1 or 2) */
  totalBars: number;
  /** 1-based beat index within the current bar (1..beatsPerBar) */
  beatInBar: number;
  /** Beats per measure from song time signature (e.g. 4 for 4/4, 3 for 3/4) */
  beatsPerBar: number;
  /** Fractional beats remaining until the anchor start beat */
  beatsRemaining: number;
  /** True on the first beat of each count-in bar (accented click) */
  isDownbeat: boolean;
}

/**
 * Returns the Flow Mode playhead start beat given a target anchor beat (typically 0 or a loop/measure start)
 * and a lead-in count-in length of 0, 1, or 2 measures.
 */
export function computeFlowStartBeat(
  anchorBeat: number,
  leadInMeasures: LeadInMeasures,
  beatsPerBar: number,
): number {
  if (leadInMeasures <= 0 || beatsPerBar <= 0) return anchorBeat;
  return anchorBeat - leadInMeasures * beatsPerBar;
}

/**
 * Computes the live rhythmic count-in readout while `currentBeat < anchorBeat`.
 * Returns `null` once the playhead reaches `anchorBeat` or when `leadInMeasures === 0`.
 */
export function computeLeadInStatus(
  currentBeat: number,
  anchorBeat: number,
  leadInMeasures: LeadInMeasures,
  beatsPerBar: number,
): LeadInStatus | null {
  if (leadInMeasures <= 0 || beatsPerBar <= 0) return null;
  const beatsRemaining = anchorBeat - currentBeat;
  if (beatsRemaining <= 0.0001) return null;

  const totalLeadBeats = leadInMeasures * beatsPerBar;
  const elapsed = Math.max(0, Math.min(totalLeadBeats - 0.0001, totalLeadBeats - beatsRemaining));
  const elapsedWhole = Math.floor(elapsed);
  const barNumber = Math.min(leadInMeasures, Math.floor(elapsedWhole / beatsPerBar) + 1);
  const beatInBar = (elapsedWhole % beatsPerBar) + 1;

  return {
    barNumber,
    totalBars: leadInMeasures,
    beatInBar,
    beatsPerBar,
    beatsRemaining,
    isDownbeat: beatInBar === 1,
  };
}

export function leadInLabel(measures: LeadInMeasures, compact = false): string {
  if (measures === 0) return compact ? 'Lead: Off' : 'Lead-in: Off';
  if (measures === 1) return compact ? 'Lead: 1 Bar' : 'Lead-in: 1 Bar';
  return compact ? 'Lead: 2 Bars' : 'Lead-in: 2 Bars';
}

export type SystemSlotRole = 'active' | 'up_next' | 'upcoming' | 'previous';

export interface SystemSlotInfo {
  /** Which grand-staff system (0-based) renders in this vertical slot */
  sysIdx: number;
  /** Semantic role so the renderer can style active, pre-loaded up-next, and finished systems clearly */
  role: SystemSlotRole;
}

/**
 * Computes which Grand Staff systems occupy each vertical slot on screen.
 *
 * When `enableHalfPageTurn` is true (active Flow/Wait playing on 2- or 3-line tablet layouts),
 * uses the classic concert **Half-Page Turn** algorithm:
 * - Each system `s` ALWAYS stays pinned to slot `s % linesPerPage` — the line you're reading NEVER
 *   jumps out from under your eyes!
 * - Once you pass 42% of the active line, the already-finished slot quietly pre-loads the NEXT line
 *   ahead (`role: 'up_next'`) so you ALWAYS have 4–8+ beats of look-ahead before every line change!
 */
export function computeHalfPageSystemSlots(
  activeSystem: number,
  progressInSystem: number,
  linesPerPage: number,
  totalSystems: number,
  enableHalfPageTurn: boolean,
): SystemSlotInfo[] {
  const safeTotal = Math.max(1, totalSystems);
  const safeActive = Math.max(0, Math.min(safeTotal - 1, activeSystem));
  const safeLines = Math.max(1, Math.min(safeTotal, linesPerPage));

  if (!enableHalfPageTurn || safeLines < 2 || safeTotal <= safeLines) {
    const currentPage = Math.floor(safeActive / safeLines);
    const pageStart = currentPage * safeLines;
    const count = Math.min(safeLines, safeTotal - pageStart);
    const out: SystemSlotInfo[] = [];
    for (let i = 0; i < count; i++) {
      const idx = pageStart + i;
      out.push({
        sysIdx: idx,
        role:
          idx === safeActive
            ? 'active'
            : idx === safeActive + 1
              ? 'up_next'
              : idx > safeActive
                ? 'upcoming'
                : 'previous',
      });
    }
    return out;
  }

  const pastHalf = progressInSystem >= 0.42;

  if (safeLines === 2) {
    const activeSlot = safeActive % 2;
    const otherSlot = 1 - activeSlot;
    const slots: SystemSlotInfo[] = new Array(2);
    slots[activeSlot] = { sysIdx: safeActive, role: 'active' };

    // Always pre-load `safeActive + 1` once we're past 42% (or from beat 0 on system 0!)
    const showNextInOther =
      (safeActive === 0 || pastHalf) && safeActive + 1 < safeTotal;
    if (showNextInOther) {
      slots[otherSlot] = { sysIdx: safeActive + 1, role: 'up_next' };
    } else if (safeActive > 0) {
      slots[otherSlot] = { sysIdx: safeActive - 1, role: 'previous' };
    } else if (safeActive + 1 < safeTotal) {
      slots[otherSlot] = { sysIdx: safeActive + 1, role: 'up_next' };
    }
    return slots.filter(Boolean);
  }

  // 3+ lines per page: `active` in `active % N`, `active + 1` ALWAYS pre-loaded in `(active + 1) % N`,
  // and the remaining slot(s) flip from `previous` to `upcoming` once past 42% of the active line!
  const slots: SystemSlotInfo[] = new Array(safeLines);
  slots[safeActive % safeLines] = { sysIdx: safeActive, role: 'active' };

  if (safeActive + 1 < safeTotal) {
    slots[(safeActive + 1) % safeLines] = { sysIdx: safeActive + 1, role: 'up_next' };
  }

  for (let offset = 2; offset < safeLines; offset++) {
    const aheadIdx = safeActive + offset;
    const behindIdx = safeActive - (safeLines - offset);
    const slot = aheadIdx % safeLines;
    if (slots[slot]) continue;
    const wantAhead = (safeActive === 0 || pastHalf) && aheadIdx < safeTotal;
    if (wantAhead) {
      slots[slot] = { sysIdx: aheadIdx, role: 'upcoming' };
    } else if (behindIdx >= 0) {
      slots[slot] = { sysIdx: behindIdx, role: 'previous' };
    } else if (aheadIdx < safeTotal) {
      slots[slot] = { sysIdx: aheadIdx, role: 'upcoming' };
    }
  }

  // Fill any edge slot on the very last system of the piece with the most recent prior system for that slot
  for (let s = 0; s < safeLines; s++) {
    if (!slots[s]) {
      // Find largest idx < safeTotal matching idx % safeLines === s not already in slots
      let fallback = -1;
      for (let cand = safeTotal - 1; cand >= 0; cand--) {
        if (cand % safeLines === s && cand !== safeActive) {
          fallback = cand;
          break;
        }
      }
      if (fallback >= 0) {
        slots[s] = {
          sysIdx: fallback,
          role: fallback < safeActive ? 'previous' : 'upcoming',
        };
      }
    }
  }

  return slots.filter(Boolean);
}

/**
 * Computes a musical measure-aligned rewind beat for Flow Mode Catch-Up ("↺ -1 Bar").
 * If the player is less than 1.25 beats into a measure, rewinds to the start of the previous measure;
 * otherwise snaps cleanly to the start of the current measure (clamped >= minAnchorBeat).
 */
export function computeCatchUpRewindBeat(
  song: SheetSong,
  currentBeat: number,
  minAnchorBeat = 0,
): number {
  const bpmMeasure = beatsPerMeasure(song);
  if (bpmMeasure <= 0) return Math.max(0, minAnchorBeat);
  const clampedCur = Math.max(minAnchorBeat, currentBeat);
  const curBar = Math.floor(clampedCur / bpmMeasure);
  const beatInBar = clampedCur - curBar * bpmMeasure;
  const targetBar = beatInBar < 1.25 ? Math.max(0, curBar - 1) : curBar;
  return Math.max(minAnchorBeat, targetBar * bpmMeasure);
}

/**
 * Returns the next upcoming chord group's notes strictly ahead of `currentBeat` within `lookAheadBeats`,
 * used for soft keyboard key previews and 1-line "Next Up →" look-ahead strips.
 */
export function getUpcomingBeatNotes(
  song: SheetSong,
  currentBeat: number,
  lookAheadBeats = 2.5,
): SheetNote[] {
  let nextBeat = Infinity;
  for (const n of song.notes) {
    if (n.beat > currentBeat + 0.12 && n.beat <= currentBeat + lookAheadBeats + 0.01) {
      if (n.beat < nextBeat) nextBeat = n.beat;
    }
  }
  if (!Number.isFinite(nextBeat)) return [];
  return song.notes
    .filter((n) => Math.abs(n.beat - nextBeat) < 0.05)
    .sort((a, b) => a.midi - b.midi);
}

