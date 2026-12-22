import { midiToName } from '../dsp/musicTheory';
import { SheetNote, SheetSong, beatToSeconds, songTotalBeats } from '../songs/types';

export type PracticeMode = 'wait' | 'flow' | 'freeplay';
export type NoteStatus = 'pending' | 'target' | 'hit' | 'early_late' | 'missed';

export interface NoteOutcome {
  noteId: string;
  status: NoteStatus;
  timingDiffMs?: number; // negative = early, positive = late
  wrongMidiHeard?: number;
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
  tips: PracticeTip[];
}

export interface ChordGroup {
  beat: number;
  notes: SheetNote[];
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

export function totalSystemsForSong(song: SheetSong): number {
  const bpmMeasure = beatsPerMeasure(song);
  const totalMeasures = Math.max(1, Math.ceil(songTotalBeats(song) / bpmMeasure));
  return Math.max(1, Math.ceil(totalMeasures / song.measuresPerSystem));
}

export function beatToSystemIndex(song: SheetSong, beat: number): number {
  const bpmMeasure = beatsPerMeasure(song);
  const systemBeats = bpmMeasure * song.measuresPerSystem;
  const maxSys = totalSystemsForSong(song) - 1;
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
): PracticeTip[] {
  const tips: PracticeTip[] = [];
  const total = song.notes.length;
  const values = Object.values(outcomes);
  const hits = values.filter((o) => o.status === 'hit' || o.status === 'early_late');
  const misses = values.filter((o) => o.status === 'missed');
  const accuracy = total > 0 ? Math.round((hits.length / total) * 100) : 0;

  if (accuracy >= 92) {
    tips.push({
      id: 'praise-accuracy',
      category: 'praise',
      title: `Crisp reading — ${accuracy}% accuracy!`,
      detail:
        bestStreak >= 8
          ? `You locked in a ${bestStreak}-note streak. Try bumping tempo +10% or switching to Flow Mode.`
          : 'Great pitch control across the staff. Keep your wrists relaxed as you speed up.',
    });
  } else if (accuracy >= 75) {
    tips.push({
      id: 'praise-solid',
      category: 'praise',
      title: `Solid progress (${accuracy}% hit rate)`,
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
  } else {
    // Check wrong-key slips in Wait Mode
    const slipMeasures = Object.entries(wrongNotesByMeasure).sort(
      (a, b) => b[1].length - a[1].length,
    );
    if (slipMeasures.length > 0 && slipMeasures[0][1].length >= 2) {
      const [mStr, slips] = slipMeasures[0];
      const sample = slips[0];
      const delta = sample.heard - sample.expected;
      const dir = delta > 0 ? 'higher' : 'lower';
      const steps = Math.abs(delta) === 1 ? 'a half-step' : `${Math.abs(delta)} semitones`;
      tips.push({
        id: `slip-m${mStr}`,
        category: 'pitch',
        title: `Watch key signature in Measure ${mStr}`,
        detail: `Played ${midiToName(sample.heard)} instead of ${midiToName(sample.expected)} (${steps} ${dir}). Check the sharps/flats at the clef!`,
      });
    }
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

  return tips.slice(0, 3);
}

export function buildSessionSummary(
  song: SheetSong,
  mode: PracticeMode,
  outcomes: Record<string, NoteOutcome>,
  bestStreak: number,
  wrongNotesByMeasure: Record<number, Array<{ expected: number; heard: number }>>,
): SessionSummary {
  const totalNotes = song.notes.length;
  const list = Object.values(outcomes);
  const perfectCount = list.filter((o) => o.status === 'hit').length;
  const hitNotes = list.filter((o) => o.status === 'hit' || o.status === 'early_late').length;
  const missedNotes = Math.max(0, totalNotes - hitNotes);
  const accuracyPct = totalNotes > 0 ? Math.round((hitNotes / totalNotes) * 100) : 0;
  const perfectPct = totalNotes > 0 ? Math.round((perfectCount / totalNotes) * 100) : 0;
  const diffs = list
    .map((o) => o.timingDiffMs)
    .filter((d): d is number => typeof d === 'number');
  const avgTimingOffsetMs =
    diffs.length > 0 ? Math.round(diffs.reduce((a, b) => a + b, 0) / diffs.length) : 0;
  const xpEarned = hitNotes * 10 + bestStreak * 5 + (accuracyPct >= 90 ? 50 : 0);

  return {
    songTitle: song.title,
    mode,
    accuracyPct,
    perfectPct,
    avgTimingOffsetMs,
    bestStreak,
    xpEarned,
    totalNotes,
    hitNotes,
    missedNotes,
    tips: generateSessionTips(song, outcomes, bestStreak, mode, wrongNotesByMeasure),
  };
}

export function songBpmAtScale(song: SheetSong, tempoScale: number): number {
  return Math.max(40, Math.round(song.bpm * tempoScale));
}

export function songBeatToMs(beat: number, bpm: number): number {
  return beatToSeconds(beat, bpm) * 1000;
}
