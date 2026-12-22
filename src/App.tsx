import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  View,
  useWindowDimensions,
} from 'react-native';
import AsyncStorage from '@react-native-async-storage/async-storage';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import { webPianoSynth } from './audio/pianoSynth';
import { useAudioInput } from './audio/useAudioInput';
import { AcousticLabModal } from './components/AcousticLabModal';
import { CompactKeyboard } from './components/CompactKeyboard';
import { GrandStaffView } from './components/GrandStaffView';
import { SessionSummaryModal } from './components/SessionSummaryModal';
import { midiToName } from './dsp/musicTheory';
import { MidiNoteEvent } from './dsp/polyphonicDetector';
import {
  NoteOutcome,
  PracticeMode,
  SessionSummary,
  beatToSystemIndex,
  beatsPerMeasure,
  buildSessionSummary,
  groupSongByBeat,
  songBpmAtScale,
} from './engine/practiceEngine';
import { ACOUSTIC_ENVIRONMENTS, AcousticEnvironmentPreset } from './sim/acousticPianoSim';
import { SONG_LIBRARY } from './songs/library';
import { SheetSong, songTotalBeats } from './songs/types';

const STORAGE_KEY_STATS = 'piano_buddy_stats_v1';

interface SavedStats {
  totalXp: number;
  sessionsCompleted: number;
  bestAccuracyBySong: Record<string, number>;
}

const DEFAULT_STATS: SavedStats = {
  totalXp: 0,
  sessionsCompleted: 0,
  bestAccuracyBySong: {},
};

const TEMPO_SCALES = [0.7, 0.85, 1.0, 1.15] as const;

export default function PianoBuddyApp() {
  const insets = useSafeAreaInsets();
  const { width: winWidth, height: winHeight } = useWindowDimensions();

  // --- Song & Practice Mode State ---
  const [selectedSongId, setSelectedSongId] = useState<string>(SONG_LIBRARY[0].id);
  const [mode, setMode] = useState<PracticeMode>('wait');
  const [tempoScale, setTempoScale] = useState<number>(1.0);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [metronomeOn, setMetronomeOn] = useState<boolean>(false);
  const [showNoteLabels, setShowNoteLabels] = useState<boolean>(true);
  const [showFingers, setShowFingers] = useState<boolean>(true);
  const [showKeyboard, setShowKeyboard] = useState<boolean>(true);
  const [loopMeasureRange, setLoopMeasureRange] = useState<[number, number] | null>(null);
  const [isSongPickerOpen, setIsSongPickerOpen] = useState<boolean>(false);

  // --- Acoustic Lab & Summary Modals ---
  const [isLabOpen, setIsLabOpen] = useState<boolean>(false);
  const [selectedEnvId, setSelectedEnvId] = useState<string>(ACOUSTIC_ENVIRONMENTS[1].id);
  const [sessionSummary, setSessionSummary] = useState<SessionSummary | null>(null);

  // --- Live Playhead & Gamification State ---
  const [currentBeat, setCurrentBeat] = useState<number>(0);
  const [manualSystemIndex, setManualSystemIndex] = useState<number | null>(null);
  const [waitGroupIdx, setWaitGroupIdx] = useState<number>(0);
  const [outcomes, setOutcomes] = useState<Record<string, NoteOutcome>>({});
  const [streak, setStreak] = useState<number>(0);
  const [bestStreak, setBestStreak] = useState<number>(0);
  const [wrongHeardMidi, setWrongHeardMidi] = useState<number | null>(null);
  const [coachBanner, setCoachBanner] = useState<string>(
    'Set your iPad on the piano, tap Listen, and play the highlighted notes.',
  );
  const [stats, setStats] = useState<SavedStats>(DEFAULT_STATS);

  const song: SheetSong = useMemo(
    () => SONG_LIBRARY.find((s) => s.id === selectedSongId) ?? SONG_LIBRARY[0],
    [selectedSongId],
  );
  const effectiveBpm = songBpmAtScale(song, tempoScale);
  const totalBeats = useMemo(() => songTotalBeats(song), [song]);
  const chordGroups = useMemo(() => groupSongByBeat(song), [song]);

  // Refs for real-time note matching without stale closures
  const isPlayingRef = useRef(isPlaying);
  const modeRef = useRef(mode);
  const currentBeatRef = useRef(currentBeat);
  const waitGroupIdxRef = useRef(waitGroupIdx);
  const outcomesRef = useRef(outcomes);
  const streakRef = useRef(streak);
  const bestStreakRef = useRef(bestStreak);
  const effectiveBpmRef = useRef(effectiveBpm);
  const songRef = useRef(song);
  const chordGroupsRef = useRef(chordGroups);
  const waitSatisfiedNoteIdsRef = useRef<Set<string>>(new Set());
  const recentHitNotesRef = useRef<Array<{ midi: number; ts: number }>>([]);
  const wrongNotesByMeasureRef = useRef<Record<number, Array<{ expected: number; heard: number }>>>({});
  const wrongTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const lastMetronomeBeatRef = useRef<number>(-1);
  const loopRangeRef = useRef(loopMeasureRange);

  useEffect(() => {
    isPlayingRef.current = isPlaying;
    modeRef.current = mode;
    currentBeatRef.current = currentBeat;
    waitGroupIdxRef.current = waitGroupIdx;
    outcomesRef.current = outcomes;
    streakRef.current = streak;
    bestStreakRef.current = bestStreak;
    effectiveBpmRef.current = effectiveBpm;
    songRef.current = song;
    chordGroupsRef.current = chordGroups;
    loopRangeRef.current = loopMeasureRange;
  });

  // Load persisted XP / best scores
  useEffect(() => {
    AsyncStorage.getItem(STORAGE_KEY_STATS)
      .then((raw) => {
        if (!raw) return;
        const parsed = JSON.parse(raw) as Partial<SavedStats>;
        setStats({
          totalXp: parsed.totalXp ?? 0,
          sessionsCompleted: parsed.sessionsCompleted ?? 0,
          bestAccuracyBySong: parsed.bestAccuracyBySong ?? {},
        });
      })
      .catch(() => {});
  }, []);

  const persistStats = useCallback((summary: SessionSummary, songId: string) => {
    setStats((prev) => {
      const next: SavedStats = {
        totalXp: prev.totalXp + summary.xpEarned,
        sessionsCompleted: prev.sessionsCompleted + 1,
        bestAccuracyBySong: {
          ...prev.bestAccuracyBySong,
          [songId]: Math.max(prev.bestAccuracyBySong[songId] ?? 0, summary.accuracyPct),
        },
      };
      AsyncStorage.setItem(STORAGE_KEY_STATS, JSON.stringify(next)).catch(() => {});
      return next;
    });
  }, []);

  const finishRun = useCallback(
    (finalOutcomes: Record<string, NoteOutcome>) => {
      setIsPlaying(false);
      const s = songRef.current;
      const summary = buildSessionSummary(
        s,
        modeRef.current,
        finalOutcomes,
        bestStreakRef.current,
        wrongNotesByMeasureRef.current,
      );
      setSessionSummary(summary);
      persistStats(summary, s.id);
      setCoachBanner(`Finished ${s.title} — ${summary.accuracyPct}% accuracy (+${summary.xpEarned} XP)!`);
    },
    [persistStats],
  );

  const resetPracticeState = useCallback(
    (targetSong: SheetSong, startBeat = 0) => {
      const groups = groupSongByBeat(targetSong);
      const startGroup = Math.max(
        0,
        groups.findIndex((g) => g.beat >= startBeat - 0.01),
      );
      setCurrentBeat(startBeat);
      currentBeatRef.current = startBeat;
      setWaitGroupIdx(startGroup === -1 ? 0 : startGroup);
      waitGroupIdxRef.current = startGroup === -1 ? 0 : startGroup;
      setOutcomes({});
      outcomesRef.current = {};
      setStreak(0);
      streakRef.current = 0;
      setBestStreak(0);
      bestStreakRef.current = 0;
      setWrongHeardMidi(null);
      setManualSystemIndex(null);
      waitSatisfiedNoteIdsRef.current.clear();
      recentHitNotesRef.current = [];
      wrongNotesByMeasureRef.current = {};
      lastMetronomeBeatRef.current = -1;
    },
    [],
  );

  // --- Core Real-Time Note-On Matching Handler (Acoustic Mic / MIDI / Sim / Touch) ---
  const handleDetectedNoteOn = useCallback(
    (ev: MidiNoteEvent) => {
      const activeMode = modeRef.current;
      const curSong = songRef.current;

      if (activeMode === 'freeplay') {
        setCoachBanner(
          `Listening live — heard ${ev.name}${
            Math.abs(ev.centsOffset) > 10
              ? ` (${ev.centsOffset > 0 ? '+' : ''}${Math.round(ev.centsOffset)}¢)`
              : ''
          }`,
        );
        return;
      }

      if (!isPlayingRef.current) return;

      const bpm = effectiveBpmRef.current;
      const bpmMeasure = beatsPerMeasure(curSong);

      if (activeMode === 'wait') {
        const groups = chordGroupsRef.current;
        const gIdx = waitGroupIdxRef.current;
        const group = groups[gIdx];
        if (!group) return;

        // Find an unsatisfied note in the current chord group matching this MIDI pitch
        const match = group.notes.find(
          (n) => n.midi === ev.midi && !waitSatisfiedNoteIdsRef.current.has(n.id),
        );

        if (match) {
          const nowMs = Date.now();
          recentHitNotesRef.current = [
            ...recentHitNotesRef.current.filter((h) => nowMs - h.ts < 850),
            { midi: match.midi, ts: nowMs },
          ];
          waitSatisfiedNoteIdsRef.current.add(match.id);
          const nextOutcomes: Record<string, NoteOutcome> = {
            ...outcomesRef.current,
            [match.id]: { noteId: match.id, status: 'hit', timingDiffMs: 0 },
          };
          outcomesRef.current = nextOutcomes;
          setOutcomes(nextOutcomes);
          setWrongHeardMidi(null);

          const nextStreak = streakRef.current + 1;
          streakRef.current = nextStreak;
          setStreak(nextStreak);
          if (nextStreak > bestStreakRef.current) {
            bestStreakRef.current = nextStreak;
            setBestStreak(nextStreak);
          }

          // Check if ALL simultaneous notes in this chord step are satisfied
          const allHit = group.notes.every((n) => waitSatisfiedNoteIdsRef.current.has(n.id));
          if (allHit) {
            waitSatisfiedNoteIdsRef.current.clear();
            const nextIdx = gIdx + 1;

            // Check measure loop boundary
            const loop = loopRangeRef.current;
            if (loop) {
              const loopEndBeat = (loop[1] + 1) * bpmMeasure;
              const nextGroup = groups[nextIdx];
              if (!nextGroup || nextGroup.beat >= loopEndBeat - 0.01) {
                const loopStartBeat = loop[0] * bpmMeasure;
                resetPracticeState(curSong, loopStartBeat);
                setCoachBanner(`Looping Bar ${loop[0] + 1} again — nice clean pass!`);
                return;
              }
            }

            if (nextIdx >= groups.length) {
              setCurrentBeat(songTotalBeats(curSong));
              finishRun(nextOutcomes);
            } else {
              waitGroupIdxRef.current = nextIdx;
              setWaitGroupIdx(nextIdx);
              const nextBeat = groups[nextIdx].beat;
              currentBeatRef.current = nextBeat;
              setCurrentBeat(nextBeat);
              setManualSystemIndex(null);
              const nextNames = groups[nextIdx].notes.map((n) => n.name).join(' + ');
              setCoachBanner(`Nice! Next up: ${nextNames}`);
            }
          } else {
            const remaining = group.notes
              .filter((n) => !waitSatisfiedNoteIdsRef.current.has(n.id))
              .map((n) => n.name)
              .join(' + ');
            setCoachBanner(`Got ${match.name}! Also play ${remaining} for the chord.`);
          }
        } else {
          // Wrong note heard while waiting on this beat — give immediate pitch direction tip!
          const pendingNotes = group.notes.filter(
            (n) => !waitSatisfiedNoteIdsRef.current.has(n.id),
          );
          if (pendingNotes.length === 0) return;

          // Ignore exact rebound OR acoustic octave/12th harmonic echoes (±12, ±24, +19) of
          // already-satisfied notes in this group or notes genuinely hit within the last 750ms!
          const nowMs = Date.now();
          const recentHits = recentHitNotesRef.current.filter((h) => nowMs - h.ts < 750);
          recentHitNotesRef.current = recentHits;
          const isHarmonicEchoOf = (refMidi: number) => {
            const diff = ev.midi - refMidi;
            return diff === 0 || Math.abs(diff) === 12 || Math.abs(diff) === 24 || diff === 19;
          };
          if (
            group.notes.some((n) => waitSatisfiedNoteIdsRef.current.has(n.id) && isHarmonicEchoOf(n.midi)) ||
            recentHits.some((h) => isHarmonicEchoOf(h.midi))
          ) {
            return;
          }

          const nearestTarget = pendingNotes.reduce((best, n) =>
            Math.abs(n.midi - ev.midi) < Math.abs(best.midi - ev.midi) ? n : best,
          );
          const semitoneDiff = ev.midi - nearestTarget.midi;
          const measureNum = Math.floor(group.beat / bpmMeasure) + 1;
          const list = wrongNotesByMeasureRef.current[measureNum] ?? [];
          list.push({ expected: nearestTarget.midi, heard: ev.midi });
          wrongNotesByMeasureRef.current[measureNum] = list;

          setWrongHeardMidi(ev.midi);
          if (wrongTimerRef.current) clearTimeout(wrongTimerRef.current);
          wrongTimerRef.current = setTimeout(() => setWrongHeardMidi(null), 900);

          const dir = semitoneDiff > 0 ? 'lower' : 'higher';
          const dist =
            Math.abs(semitoneDiff) === 1
              ? '1 half-step'
              : `${Math.abs(semitoneDiff)} semitones`;
          setCoachBanner(
            `Heard ${ev.name} — target is ${nearestTarget.name} (${dist} ${dir}).`,
          );
        }
        return;
      }

      // --- FLOW MODE: Match against notes within ±300ms of current playhead beat ---
      const playBeat = currentBeatRef.current;
      const windowBeats = (0.32 * bpm) / 60; // ±320ms window for real acoustic piano latency
      let bestNote = null;
      let bestBeatDist = Infinity;

      for (const note of curSong.notes) {
        if (note.midi !== ev.midi) continue;
        if (outcomesRef.current[note.id]) continue;
        const dist = Math.abs(note.beat - playBeat);
        if (dist <= windowBeats && dist < bestBeatDist) {
          bestBeatDist = dist;
          bestNote = note;
        }
      }

      if (bestNote) {
        const diffMs = ((playBeat - bestNote.beat) * 60000) / bpm;
        const status: NoteOutcome['status'] = Math.abs(diffMs) <= 125 ? 'hit' : 'early_late';
        const nextOutcomes: Record<string, NoteOutcome> = {
          ...outcomesRef.current,
          [bestNote.id]: { noteId: bestNote.id, status, timingDiffMs: diffMs },
        };
        outcomesRef.current = nextOutcomes;
        setOutcomes(nextOutcomes);

        const nextStreak = streakRef.current + 1;
        streakRef.current = nextStreak;
        setStreak(nextStreak);
        if (nextStreak > bestStreakRef.current) {
          bestStreakRef.current = nextStreak;
          setBestStreak(nextStreak);
        }

        if (status === 'hit') {
          setCoachBanner(`Perfect ${bestNote.name}! Streak ×${nextStreak}`);
        } else {
          setCoachBanner(
            `${bestNote.name} (${diffMs < 0 ? 'slightly early' : 'slightly late'} ${Math.round(
              Math.abs(diffMs),
            )}ms)`,
          );
        }
      }
    },
    [finishRun, resetPracticeState],
  );

  const handleDetectedNoteOff = useCallback((_ev: MidiNoteEvent) => {
    // Active keys and chord badges are tracked directly by useAudioInput
  }, []);

  const audio = useAudioInput({
    onNoteOn: handleDetectedNoteOn,
    onNoteOff: handleDetectedNoteOff,
  });

  // --- Flow Mode Playhead Sweep Loop (60fps rAF) ---
  useEffect(() => {
    if (!isPlaying || mode !== 'flow') return;

    let rafId = 0;
    let lastTs = performance.now();

    const tick = (now: number) => {
      const dtSec = Math.min(0.08, (now - lastTs) / 1000);
      lastTs = now;

      const curSong = songRef.current;
      const bpm = effectiveBpmRef.current;
      const bpmMeasure = beatsPerMeasure(curSong);
      const nextBeat = currentBeatRef.current + (dtSec * bpm) / 60;

      // Optional subtle metronome click on integer beats
      if (metronomeOn) {
        const wholeBeat = Math.floor(nextBeat);
        if (wholeBeat !== lastMetronomeBeatRef.current && wholeBeat >= 0) {
          lastMetronomeBeatRef.current = wholeBeat;
          webPianoSynth.playMetronomeClick(wholeBeat % curSong.timeSignature[0] === 0);
        }
      }

      // Mark notes whose hit window has passed as missed
      const missLagBeats = (0.34 * bpm) / 60;
      let changed = false;
      const nextOutcomes = { ...outcomesRef.current };
      for (const note of curSong.notes) {
        if (!nextOutcomes[note.id] && nextBeat > note.beat + missLagBeats) {
          nextOutcomes[note.id] = { noteId: note.id, status: 'missed' };
          changed = true;
          streakRef.current = 0;
          setStreak(0);
        }
      }
      if (changed) {
        outcomesRef.current = nextOutcomes;
        setOutcomes(nextOutcomes);
      }

      // Handle measure loop in Flow Mode
      const loop = loopRangeRef.current;
      if (loop) {
        const loopEndBeat = (loop[1] + 1) * bpmMeasure;
        if (nextBeat >= loopEndBeat) {
          const loopStartBeat = loop[0] * bpmMeasure;
          resetPracticeState(curSong, loopStartBeat);
          rafId = requestAnimationFrame(tick);
          return;
        }
      }

      // Finish song cleanly when playhead sweeps past the final beat
      const endBeat = songTotalBeats(curSong) + 0.5;
      if (nextBeat >= endBeat) {
        currentBeatRef.current = songTotalBeats(curSong);
        setCurrentBeat(songTotalBeats(curSong));
        finishRun(outcomesRef.current);
        return;
      }

      currentBeatRef.current = nextBeat;
      setCurrentBeat(nextBeat);
      setManualSystemIndex(null);
      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [finishRun, isPlaying, metronomeOn, mode, resetPracticeState]);

  // --- Handlers ---
  const handleSelectSong = (nextSong: SheetSong) => {
    setSelectedSongId(nextSong.id);
    setIsSongPickerOpen(false);
    setIsPlaying(false);
    setLoopMeasureRange(null);
    resetPracticeState(nextSong, 0);
    setCoachBanner(`Loaded "${nextSong.title}" (${nextSong.keyName}). Tap Start or Listen to play!`);
  };

  const handleTogglePlay = async () => {
    if (mode === 'freeplay') {
      if (audio.sourceMode === 'mic') {
        await audio.stopAll();
      } else {
        await audio.startMic();
      }
      return;
    }

    if (isPlaying) {
      setIsPlaying(false);
      setCoachBanner('Paused — tap Resume whenever your hands are ready.');
    } else {
      if (currentBeat >= totalBeats - 0.1) {
        resetPracticeState(song, loopMeasureRange ? loopMeasureRange[0] * beatsPerMeasure(song) : 0);
      }
      if (audio.sourceMode === 'idle') {
        // Attempt mic start seamlessly when hitting Play (non-blocking if user just wants touch/MIDI)
        audio.startMic().catch(() => {});
      }
      setIsPlaying(true);
      if (mode === 'wait') {
        const target = chordGroups[waitGroupIdxRef.current];
        const names = target ? target.notes.map((n) => n.name).join(' + ') : '';
        setCoachBanner(`Wait Mode active — play ${names} to advance the bar.`);
      } else {
        setCoachBanner(`Flow Mode at ${effectiveBpm} BPM — follow the moving golden bar!`);
      }
    }
  };

  const handleReset = () => {
    setIsPlaying(false);
    const startBeat = loopMeasureRange ? loopMeasureRange[0] * beatsPerMeasure(song) : 0;
    resetPracticeState(song, startBeat);
    setCoachBanner('Reset to start — ready when you are.');
  };

  const handleSelectMeasure = (measureIdx: number) => {
    const startBeat = measureIdx * beatsPerMeasure(song);
    resetPracticeState(song, startBeat);
    setCoachBanner(`Jumped to Measure ${measureIdx + 1}. Tap Loop Bar to drill it repeatedly.`);
  };

  const handleToggleLoopCurrentBar = () => {
    if (loopMeasureRange) {
      setLoopMeasureRange(null);
      setCoachBanner('Measure loop cleared — playing full piece.');
      return;
    }
    const bar = Math.floor(currentBeat / beatsPerMeasure(song));
    setLoopMeasureRange([bar, bar]);
    resetPracticeState(song, bar * beatsPerMeasure(song));
    setCoachBanner(`Looping Measure ${bar + 1} — nail it cleanly!`);
  };

  const handleStartLiveSim = (env: AcousticEnvironmentPreset) => {
    setMode('flow');
    setLoopMeasureRange(null);
    setIsPlaying(false);
    resetPracticeState(song, 0);
    setCoachBanner(`Synthesizing ${env.name} (${env.sampleRate / 1000} kHz)...`);
    audio.startLiveSim(song, env, effectiveBpm, true, () => {
      // Lead-in (350ms) + 4096-pt Hann FFT center latency (~55ms) keeps simulated notes right on the golden bar!
      const leadInBeats = -(0.405 * effectiveBpm) / 60;
      currentBeatRef.current = leadInBeats;
      setCurrentBeat(leadInBeats);
      setIsPlaying(true);
      setCoachBanner(
        `Live Acoustic Sim: ${env.name} (${env.sampleRate / 1000} kHz) streaming through polyphonic DSP!`,
      );
    });
  };

  // --- Computed Display Values ---
  const activeSystemIndex =
    manualSystemIndex !== null ? manualSystemIndex : beatToSystemIndex(song, currentBeat);

  const targetNoteIds = useMemo(() => {
    if (mode !== 'wait' || !isPlaying) return new Set<string>();
    const group = chordGroups[waitGroupIdx];
    if (!group) return new Set<string>();
    return new Set(
      group.notes.filter((n) => !outcomes[n.id]).map((n) => n.id),
    );
  }, [chordGroups, isPlaying, mode, outcomes, waitGroupIdx]);

  const targetMidis = useMemo(() => {
    const set = new Set<number>();
    if (mode === 'wait') {
      const group = chordGroups[waitGroupIdx];
      if (group) {
        for (const n of group.notes) {
          if (!outcomes[n.id]) set.add(n.midi);
        }
      }
    } else if (mode === 'flow' && isPlaying) {
      for (const n of song.notes) {
        if (Math.abs(n.beat - currentBeat) <= 0.35 && !outcomes[n.id]) {
          set.add(n.midi);
        }
      }
    }
    return set;
  }, [chordGroups, currentBeat, isPlaying, mode, outcomes, song.notes, waitGroupIdx]);

  const activeMidiSet = useMemo(() => new Set(audio.activeMidis), [audio.activeMidis]);

  const hitCount = useMemo(
    () => Object.values(outcomes).filter((o) => o.status === 'hit' || o.status === 'early_late').length,
    [outcomes],
  );
  const completedCount = Object.keys(outcomes).length;
  const liveAccuracy = completedCount > 0 ? Math.round((hitCount / completedCount) * 100) : 100;

  // Responsive dimensions for iPad landscape, Android tablet, and desktop
  const horizPad = Math.max(14, insets.left, insets.right);
  const sheetWidth = Math.max(320, winWidth - horizPad * 2);
  const isCompactHeight = winHeight < 500;
  const staffHeight = isCompactHeight ? 245 : Math.min(315, Math.max(255, winHeight * 0.48));
  const keyboardHeight = isCompactHeight ? 64 : 84;

  const signalPct = Math.max(0, Math.min(100, ((audio.rmsDb + 65) / 55) * 100));

  return (
    <View
      style={[
        styles.root,
        {
          paddingTop: Math.max(8, insets.top),
          paddingBottom: Math.max(8, insets.bottom),
          paddingHorizontal: horizPad,
        },
      ]}
    >
      {/* TOP MUSIC-STAND TOOLBAR */}
      <View style={styles.topBar}>
        {/* Brand + Song Picker */}
        <View style={styles.brandCluster}>
          <View style={styles.logoDot}>
            <Text style={styles.logoGlyph}>𝄞</Text>
          </View>
          <Pressable
            onPress={() => setIsSongPickerOpen((v) => !v)}
            style={styles.songPickerBtn}
          >
            <Text style={styles.songPickerTitle} numberOfLines={1}>
              {song.title}
            </Text>
            <Text style={styles.songPickerCaret}>▾</Text>
          </Pressable>
        </View>

        {/* Mode Segmented Control */}
        <View style={styles.segmented}>
          {(
            [
              ['wait', 'Wait'],
              ['flow', 'Flow'],
              ['freeplay', 'Free Play'],
            ] as const
          ).map(([m, label]) => {
            const active = mode === m;
            return (
              <Pressable
                key={m}
                onPress={() => {
                  setMode(m);
                  setIsPlaying(false);
                  resetPracticeState(song, 0);
                  setCoachBanner(
                    m === 'wait'
                      ? 'Wait Mode: the bar pauses on each chord until your piano plays it.'
                      : m === 'flow'
                        ? 'Flow Mode: play in tempo with the sweeping golden bar.'
                        : 'Free Play: play anything — Piano Buddy transcribes & names your chords live!',
                  );
                }}
                style={[styles.segBtn, active && styles.segBtnActive]}
              >
                <Text style={[styles.segText, active && styles.segTextActive]}>{label}</Text>
              </Pressable>
            );
          })}
        </View>

        {/* Transport & Tempo Controls */}
        <View style={styles.transportCluster}>
          <Pressable
            onPress={handleTogglePlay}
            style={[styles.playBtn, isPlaying && styles.pauseBtn]}
          >
            <Text style={styles.playBtnText}>
              {mode === 'freeplay'
                ? audio.sourceMode === 'mic'
                  ? '■ Stop'
                  : '● Listen'
                : isPlaying
                  ? '❚❚ Pause'
                  : '▶ Start'}
            </Text>
          </Pressable>

          {mode !== 'freeplay' && (
            <Pressable onPress={handleReset} style={styles.iconBtn}>
              <Text style={styles.iconBtnText}>↺</Text>
            </Pressable>
          )}

          {mode === 'flow' && (
            <Pressable
              onPress={() => {
                const idx = TEMPO_SCALES.indexOf(tempoScale as (typeof TEMPO_SCALES)[number]);
                const next = TEMPO_SCALES[(idx + 1) % TEMPO_SCALES.length];
                setTempoScale(next);
              }}
              style={styles.pillBtn}
            >
              <Text style={styles.pillBtnText}>{effectiveBpm} BPM</Text>
            </Pressable>
          )}

          {/* Mic Live Toggle */}
          <Pressable
            onPress={() => (audio.sourceMode === 'mic' ? audio.stopAll() : audio.startMic())}
            style={[
              styles.micBtn,
              audio.sourceMode === 'mic' && styles.micBtnLive,
              audio.sourceMode === 'sim' && styles.micBtnSim,
            ]}
          >
            <View
              style={[
                styles.micDot,
                audio.sourceMode === 'mic' && styles.micDotLive,
                audio.sourceMode === 'sim' && styles.micDotSim,
              ]}
            />
            <Text style={styles.micBtnText}>
              {audio.sourceMode === 'mic'
                ? 'Mic Live'
                : audio.sourceMode === 'sim'
                  ? 'Sim Live'
                  : audio.midiDeviceName
                    ? 'MIDI'
                    : 'Mic Off'}
            </Text>
          </Pressable>

          {/* Acoustic Sim Lab Button */}
          <Pressable onPress={() => setIsLabOpen(true)} style={styles.labBtn}>
            <Text style={styles.labBtnText}>Sim Lab</Text>
          </Pressable>
        </View>
      </View>

      {/* SONG PICKER DRAWER (inline lightweight overlay) */}
      {isSongPickerOpen && (
        <View style={styles.songDrawer}>
          <ScrollView horizontal showsHorizontalScrollIndicator={false} contentContainerStyle={styles.songDrawerRow}>
            {SONG_LIBRARY.map((s) => {
              const active = s.id === song.id;
              const best = stats.bestAccuracyBySong[s.id];
              return (
                <Pressable
                  key={s.id}
                  onPress={() => handleSelectSong(s)}
                  style={[styles.songCard, active && styles.songCardActive]}
                >
                  <View style={styles.songCardTop}>
                    <Text style={[styles.songCardBadge, active && styles.songCardBadgeActive]}>
                      {s.difficulty}
                    </Text>
                    {best !== undefined && (
                      <Text style={styles.songCardBest}>★ {best}%</Text>
                    )}
                  </View>
                  <Text style={styles.songCardTitle} numberOfLines={1}>
                    {s.title}
                  </Text>
                  <Text style={styles.songCardSub} numberOfLines={1}>
                    {s.keyName} • {s.timeSignature[0]}/{s.timeSignature[1]} • {s.bpm} BPM
                  </Text>
                </Pressable>
              );
            })}
          </ScrollView>
        </View>
      )}

      {/* MIC ERROR BANNER IF ANY */}
      {audio.micError && (
        <View style={styles.errorBanner}>
          <Text style={styles.errorText}>Mic notice: {audio.micError} (You can still play via touch keys, MIDI, or Sim Lab.)</Text>
        </View>
      )}

      {/* LIVE BUDDY HUD + COACH BAR */}
      <View style={styles.hudStrip}>
        {/* Live Heard Notes & Chord Badge */}
        <View style={styles.heardGroup}>
          <View style={styles.meterTrack}>
            <View style={[styles.meterFill, { width: `${signalPct}%` }]} />
          </View>
          <View style={styles.chordPill}>
            <Text style={styles.chordPillLabel}>HEARD</Text>
            <Text style={styles.chordPillVal}>
              {audio.liveChord
                ? audio.liveChord.symbol
                : audio.activeMidis.length > 0
                  ? audio.activeMidis.map((m) => midiToName(m)).join(' ')
                  : '—'}
            </Text>
          </View>
        </View>

        {/* Live Coach Tip */}
        <View style={styles.coachBox}>
          <Text style={styles.coachText} numberOfLines={1}>
            {coachBanner}
          </Text>
        </View>

        {/* Gamified Streak / Accuracy / XP + Quick Toggles */}
        <View style={styles.statsGroup}>
          <View style={styles.statChip}>
            <Text style={styles.statVal}>🔥 {streak}</Text>
          </View>
          <View style={styles.statChip}>
            <Text style={styles.statVal}>{liveAccuracy}%</Text>
          </View>
          <View style={styles.statChip}>
            <Text style={styles.statXp}>{stats.totalXp} XP</Text>
          </View>
        </View>
      </View>

      {/* CENTERPIECE: STATIC GRAND STAFF WITH MOVING PLAYHEAD BAR */}
      <View style={styles.stageArea}>
        <GrandStaffView
          song={song}
          currentBeat={currentBeat}
          systemIndex={activeSystemIndex}
          mode={mode}
          isWaitingForInput={mode === 'wait' && isPlaying}
          outcomes={outcomes}
          targetNoteIds={targetNoteIds}
          liveHeardMidis={audio.activeMidis}
          wrongHeardMidi={wrongHeardMidi}
          showNoteLabels={showNoteLabels}
          showFingers={showFingers}
          loopMeasureRange={loopMeasureRange}
          onSelectMeasure={handleSelectMeasure}
          onChangeSystem={(nextSys) => setManualSystemIndex(nextSys)}
          width={sheetWidth}
          height={staffHeight}
        />
      </View>

      {/* COMPACT PRACTICE CONTROLS + OPTIONAL KEYBOARD STRIP */}
      <View style={styles.bottomDock}>
        <View style={styles.quickToggles}>
          <Pressable
            onPress={() => setShowNoteLabels((v) => !v)}
            style={[styles.toggleChip, showNoteLabels && styles.toggleChipActive]}
          >
            <Text style={[styles.toggleText, showNoteLabels && styles.toggleTextActive]}>
              Note Names
            </Text>
          </Pressable>
          <Pressable
            onPress={() => setShowFingers((v) => !v)}
            style={[styles.toggleChip, showFingers && styles.toggleChipActive]}
          >
            <Text style={[styles.toggleText, showFingers && styles.toggleTextActive]}>
              Fingers
            </Text>
          </Pressable>
          {mode !== 'freeplay' && (
            <Pressable
              onPress={handleToggleLoopCurrentBar}
              style={[styles.toggleChip, loopMeasureRange !== null && styles.toggleChipWarn]}
            >
              <Text
                style={[
                  styles.toggleText,
                  loopMeasureRange !== null && styles.toggleTextWarn,
                ]}
              >
                {loopMeasureRange ? `Looping Bar ${loopMeasureRange[0] + 1}` : 'Loop Bar'}
              </Text>
            </Pressable>
          )}
          {mode === 'flow' && (
            <Pressable
              onPress={() => setMetronomeOn((v) => !v)}
              style={[styles.toggleChip, metronomeOn && styles.toggleChipActive]}
            >
              <Text style={[styles.toggleText, metronomeOn && styles.toggleTextActive]}>
                Metronome
              </Text>
            </Pressable>
          )}
          <Pressable
            onPress={() => setShowKeyboard((v) => !v)}
            style={[styles.toggleChip, showKeyboard && styles.toggleChipActive]}
          >
            <Text style={[styles.toggleText, showKeyboard && styles.toggleTextActive]}>
              Keys
            </Text>
          </Pressable>

          <View style={styles.spacer} />

          <Pressable
            onPress={() => {
              const env =
                ACOUSTIC_ENVIRONMENTS.find((e) => e.id === selectedEnvId) ??
                ACOUSTIC_ENVIRONMENTS[1];
              handleStartLiveSim(env);
            }}
            style={styles.quickSimBtn}
          >
            <Text style={styles.quickSimText}>▶ Test Sim Loop</Text>
          </Pressable>
        </View>

        {showKeyboard && (
          <CompactKeyboard
            activeMidis={activeMidiSet}
            targetMidis={targetMidis}
            wrongMidi={wrongHeardMidi}
            onPressKey={audio.injectManualNoteOn}
            onReleaseKey={audio.injectManualNoteOff}
            height={keyboardHeight}
          />
        )}
      </View>

      {/* ACOUSTIC SIM LAB MODAL */}
      <AcousticLabModal
        visible={isLabOpen}
        song={song}
        selectedEnvId={selectedEnvId}
        onSelectEnvId={setSelectedEnvId}
        onStartLiveSim={handleStartLiveSim}
        onClose={() => setIsLabOpen(false)}
        micStatus={audio.micStatus}
        sampleRate={audio.sampleRate}
        rmsDb={audio.rmsDb}
        noiseFloorDb={audio.noiseFloorDb}
        estimatedA4Hz={audio.estimatedA4Hz}
        midiDeviceName={audio.midiDeviceName}
      />

      {/* POST-RUN PIANO BUDDY COACH SUMMARY MODAL */}
      <SessionSummaryModal
        summary={sessionSummary}
        onClose={() => setSessionSummary(null)}
        onReplay={() => {
          setSessionSummary(null);
          resetPracticeState(song, 0);
          setIsPlaying(true);
        }}
        onSwitchWaitMode={() => {
          setSessionSummary(null);
          setMode('wait');
          resetPracticeState(song, 0);
          setIsPlaying(true);
        }}
      />
    </View>
  );
}

const styles = StyleSheet.create({
  root: {
    flex: 1,
    backgroundColor: '#0B0F17',
    gap: 8,
  },
  topBar: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    flexWrap: 'wrap',
    gap: 8,
  },
  brandCluster: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    maxWidth: 280,
  },
  logoDot: {
    width: 34,
    height: 34,
    borderRadius: 10,
    backgroundColor: '#1E293B',
    borderWidth: 1,
    borderColor: '#F59E0B',
    alignItems: 'center',
    justifyContent: 'center',
  },
  logoGlyph: {
    color: '#FBBF24',
    fontSize: 20,
    fontWeight: '700',
  },
  songPickerBtn: {
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: '#151C2C',
    borderWidth: 1,
    borderColor: '#334155',
    paddingHorizontal: 12,
    paddingVertical: 7,
    borderRadius: 10,
    gap: 6,
    maxWidth: 230,
  },
  songPickerTitle: {
    color: '#F8FAFC',
    fontSize: 13.5,
    fontWeight: '800',
    flexShrink: 1,
  },
  songPickerCaret: {
    color: '#94A3B8',
    fontSize: 12,
  },
  segmented: {
    flexDirection: 'row',
    backgroundColor: '#151C2C',
    borderRadius: 10,
    padding: 3,
    borderWidth: 1,
    borderColor: '#1E293B',
  },
  segBtn: {
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: 7,
  },
  segBtnActive: {
    backgroundColor: '#2563EB',
  },
  segText: {
    color: '#94A3B8',
    fontSize: 12,
    fontWeight: '700',
  },
  segTextActive: {
    color: '#FFFFFF',
  },
  transportCluster: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
  },
  playBtn: {
    backgroundColor: '#F59E0B',
    paddingHorizontal: 14,
    paddingVertical: 7,
    borderRadius: 10,
  },
  pauseBtn: {
    backgroundColor: '#0EA5E9',
  },
  playBtnText: {
    color: '#0F172A',
    fontSize: 12.5,
    fontWeight: '900',
  },
  iconBtn: {
    backgroundColor: '#1E293B',
    paddingHorizontal: 10,
    paddingVertical: 7,
    borderRadius: 10,
  },
  iconBtnText: {
    color: '#E2E8F0',
    fontSize: 13,
    fontWeight: '800',
  },
  pillBtn: {
    backgroundColor: '#1E293B',
    paddingHorizontal: 10,
    paddingVertical: 7,
    borderRadius: 10,
    borderWidth: 1,
    borderColor: '#334155',
  },
  pillBtnText: {
    color: '#FDE68A',
    fontSize: 12,
    fontWeight: '800',
  },
  micBtn: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    backgroundColor: '#1E293B',
    borderWidth: 1,
    borderColor: '#334155',
    paddingHorizontal: 11,
    paddingVertical: 7,
    borderRadius: 10,
  },
  micBtnLive: {
    backgroundColor: '#064E3B',
    borderColor: '#10B981',
  },
  micBtnSim: {
    backgroundColor: '#312E81',
    borderColor: '#818CF8',
  },
  micDot: {
    width: 8,
    height: 8,
    borderRadius: 4,
    backgroundColor: '#64748B',
  },
  micDotLive: {
    backgroundColor: '#34D399',
  },
  micDotSim: {
    backgroundColor: '#A5B4FC',
  },
  micBtnText: {
    color: '#F8FAFC',
    fontSize: 12,
    fontWeight: '800',
  },
  labBtn: {
    backgroundColor: '#172554',
    borderWidth: 1,
    borderColor: '#38BDF8',
    paddingHorizontal: 11,
    paddingVertical: 7,
    borderRadius: 10,
  },
  labBtnText: {
    color: '#7DD3FC',
    fontSize: 12,
    fontWeight: '800',
  },
  songDrawer: {
    backgroundColor: '#111827',
    borderRadius: 12,
    borderWidth: 1,
    borderColor: '#334155',
    paddingVertical: 8,
    paddingHorizontal: 8,
  },
  songDrawerRow: {
    gap: 8,
  },
  songCard: {
    width: 190,
    backgroundColor: '#1E293B',
    borderRadius: 10,
    borderWidth: 1,
    borderColor: '#334155',
    padding: 9,
  },
  songCardActive: {
    backgroundColor: '#172554',
    borderColor: '#38BDF8',
  },
  songCardTop: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    marginBottom: 4,
  },
  songCardBadge: {
    color: '#94A3B8',
    fontSize: 10,
    fontWeight: '800',
    textTransform: 'uppercase',
  },
  songCardBadgeActive: {
    color: '#7DD3FC',
  },
  songCardBest: {
    color: '#FBBF24',
    fontSize: 10.5,
    fontWeight: '800',
  },
  songCardTitle: {
    color: '#F8FAFC',
    fontSize: 13,
    fontWeight: '800',
  },
  songCardSub: {
    color: '#94A3B8',
    fontSize: 11,
    marginTop: 2,
  },
  errorBanner: {
    backgroundColor: '#450A0A',
    borderWidth: 1,
    borderColor: '#EF4444',
    borderRadius: 10,
    paddingHorizontal: 12,
    paddingVertical: 6,
  },
  errorText: {
    color: '#FECACA',
    fontSize: 12,
    fontWeight: '600',
  },
  hudStrip: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
    backgroundColor: '#131A29',
    borderRadius: 12,
    borderWidth: 1,
    borderColor: '#1E293B',
    paddingHorizontal: 12,
    paddingVertical: 6,
  },
  heardGroup: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
  },
  meterTrack: {
    width: 44,
    height: 8,
    borderRadius: 4,
    backgroundColor: '#1E293B',
    overflow: 'hidden',
  },
  meterFill: {
    height: '100%',
    backgroundColor: '#10B981',
    borderRadius: 4,
  },
  chordPill: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    backgroundColor: '#1E293B',
    paddingHorizontal: 10,
    paddingVertical: 4,
    borderRadius: 8,
    minWidth: 104,
  },
  chordPillLabel: {
    color: '#64748B',
    fontSize: 9.5,
    fontWeight: '900',
    letterSpacing: 0.7,
  },
  chordPillVal: {
    color: '#38BDF8',
    fontSize: 13,
    fontWeight: '900',
  },
  coachBox: {
    flex: 1,
  },
  coachText: {
    color: '#E2E8F0',
    fontSize: 12.5,
    fontWeight: '600',
  },
  statsGroup: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
  },
  statChip: {
    backgroundColor: '#1E293B',
    paddingHorizontal: 9,
    paddingVertical: 4,
    borderRadius: 8,
  },
  statVal: {
    color: '#F8FAFC',
    fontSize: 12,
    fontWeight: '800',
  },
  statXp: {
    color: '#FBBF24',
    fontSize: 12,
    fontWeight: '900',
  },
  stageArea: {
    flex: 1,
    width: '100%',
    justifyContent: 'center',
    alignItems: 'stretch',
  },
  bottomDock: {
    gap: 6,
  },
  quickToggles: {
    flexDirection: 'row',
    alignItems: 'center',
    flexWrap: 'wrap',
    gap: 6,
  },
  toggleChip: {
    backgroundColor: '#151C2C',
    borderWidth: 1,
    borderColor: '#334155',
    paddingHorizontal: 10,
    paddingVertical: 5,
    borderRadius: 8,
  },
  toggleChipActive: {
    backgroundColor: '#1E3A5F',
    borderColor: '#38BDF8',
  },
  toggleChipWarn: {
    backgroundColor: '#451A03',
    borderColor: '#F59E0B',
  },
  toggleText: {
    color: '#94A3B8',
    fontSize: 11.5,
    fontWeight: '700',
  },
  toggleTextActive: {
    color: '#E0F2FE',
  },
  toggleTextWarn: {
    color: '#FDE68A',
  },
  spacer: {
    flex: 1,
  },
  quickSimBtn: {
    backgroundColor: '#1E293B',
    borderWidth: 1,
    borderColor: '#6366F1',
    paddingHorizontal: 11,
    paddingVertical: 5,
    borderRadius: 8,
  },
  quickSimText: {
    color: '#C7D2FE',
    fontSize: 11.5,
    fontWeight: '800',
  },
});
