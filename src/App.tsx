import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AppState,
  Platform,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  View,
  useWindowDimensions,
} from 'react-native';
import AsyncStorage from '@react-native-async-storage/async-storage';
import { activateKeepAwakeAsync, deactivateKeepAwake } from 'expo-keep-awake';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import { webPianoSynth } from './audio/pianoSynth';
import {
  AudioTelemetry,
  InputPreference,
  TelemetryListener,
  useAudioInput,
  useAudioTelemetry,
} from './audio/useAudioInput';
import { AcousticDebugOverlay } from './components/AcousticDebugOverlay';
import { AcousticLabModal } from './components/AcousticLabModal';
import { CalibratorModal } from './components/CalibratorModal';
import { CompactKeyboard } from './components/CompactKeyboard';
import { GrandStaffView, TransientWrongGhost } from './components/GrandStaffView';
import { SessionSummaryModal } from './components/SessionSummaryModal';
import { SongBestStats, SongPickerModal } from './components/SongPickerModal';
import { midiToName } from './dsp/musicTheory';
import { MidiNoteEvent } from './dsp/polyphonicDetector';
import {
  LeadInMeasures,
  NoteOutcome,
  PracticeMode,
  SessionGrade,
  SessionSummary,
  WrongNoteStamp,
  beatToSystemIndex,
  beatsPerMeasure,
  buildSessionSummary,
  comboMultiplierForStreak,
  comboTierLabel,
  computeFlowStartBeat,
  computeHonestAccuracyPct,
  computeLeadInStatus,
  gradeNoteDuration,
  groupSongByBeat,
  isTransientAcousticGhost,
  leadInLabel,
  measureNumberForBeat,
  scoreForNoteHit,
  songBeatToMs,
  songBpmAtScale,
} from './engine/practiceEngine';
import {
  FREE_PLAY_BOOK_STORAGE_KEY,
  FreePlayBookRecorder,
  buildReplaySchedule,
  nextBookSongTitle,
  parseBookSongs,
  serializeBookSongs,
} from './engine/freePlayBook';
import { ACOUSTIC_ENVIRONMENTS, AcousticEnvironmentPreset } from './sim/acousticPianoSim';
import { SONG_LIBRARY } from './songs/library';
import { SheetSong, songTotalBeats } from './songs/types';

const STORAGE_KEY_STATS = 'piano_buddy_stats_v1';
const STORAGE_KEY_FLOW_LEADIN = 'piano_remora_flow_leadin_v1';

interface SavedStats {
  totalXp: number;
  sessionsCompleted: number;
  bestAccuracyBySong: Record<string, number>;
  bestScoreBySong: Record<string, number>;
  bestGradeBySong: Record<string, SessionGrade>;
}

const DEFAULT_STATS: SavedStats = {
  totalXp: 0,
  sessionsCompleted: 0,
  bestAccuracyBySong: {},
  bestScoreBySong: {},
  bestGradeBySong: {},
};

const GRADE_RANK: Record<SessionGrade, number> = {
  S: 5,
  A: 4,
  B: 3,
  C: 2,
  D: 1,
};

interface ActiveHitTracker {
  noteId: string;
  midi: number;
  hitTimeMs: number;
  wallHitMs: number;
  expectedMs: number;
  mode: PracticeMode;
  status: 'hit' | 'early_late';
  comboAtHit: number;
  pointsAwarded: number;
}

const TEMPO_SCALES = [0.7, 0.85, 1.0, 1.15] as const;
const WRONG_SUSTAIN_GRACE_MS = 90;
const COOCCURRING_GHOST_GRACE_MS = 120;

function comboPillColors(combo: number, multiplier: number): {
  bg: string;
  border: string;
  text: string;
} {
  if (combo <= 0) {
    return { bg: '#1E293B', border: '#334155', text: '#94A3B8' };
  }
  if (multiplier >= 4) {
    return { bg: '#4A044E', border: '#E879F9', text: '#F5D0FE' }; // Magenta 4x
  }
  if (multiplier >= 3) {
    return { bg: '#083344', border: '#22D3EE', text: '#A5F3FC' }; // Cyan 3x
  }
  if (multiplier >= 2) {
    return { bg: '#78350F', border: '#FBBF24', text: '#FEF08A' }; // Gold 2x
  }
  return { bg: '#451A03', border: '#D97706', text: '#FDE68A' }; // Warm Amber 1x
}

const LiveSignalMeter: React.FC<{
  getTelemetry: () => AudioTelemetry;
  subscribeTelemetry: (listener: TelemetryListener) => () => void;
  compact: boolean;
}> = React.memo(({ getTelemetry, subscribeTelemetry, compact }) => {
  const { rmsDb, peakConfidence } = useAudioTelemetry(getTelemetry, subscribeTelemetry, true);
  const signalPct = Math.max(0, Math.min(100, ((rmsDb + 65) / 55) * 100));
  const confPct = Math.max(0, Math.min(100, Math.round(peakConfidence * 100)));
  return (
    <View style={[styles.sparkMeterWrap, compact && styles.sparkMeterWrapCompact]}>
      <View style={[styles.meterTrack, compact && styles.meterTrackCompact]}>
        <View style={[styles.meterFill, { width: `${signalPct}%` }]} />
      </View>
      <View style={[styles.confTrack, compact && styles.meterTrackCompact]}>
        <View
          style={[
            styles.confFill,
            {
              width: `${confPct}%`,
              backgroundColor: confPct >= 65 ? '#34D399' : confPct >= 35 ? '#FBBF24' : '#38BDF8',
            },
          ]}
        />
      </View>
    </View>
  );
});

export default function PianoBuddyApp() {
  const insets = useSafeAreaInsets();
  const rawDims = useWindowDimensions();
  const [hasMounted, setHasMounted] = useState<boolean>(Platform.OS !== 'web');

  useEffect(() => {
    setHasMounted(true);
  }, []);

  // Keep the screen awake on Android & iPadOS while sitting on the piano music stand
  useEffect(() => {
    if (Platform.OS === 'web') return;
    const tag = 'piano-remora-music-stand';
    activateKeepAwakeAsync(tag).catch(() => {});
    const sub = AppState.addEventListener('change', (nextState) => {
      if (nextState === 'active') {
        activateKeepAwakeAsync(tag).catch(() => {});
      }
    });
    return () => {
      sub.remove();
      deactivateKeepAwake(tag).catch(() => {});
    };
  }, []);

  // Stable fallback during web SSR & first client hydration prevents React #418 mismatch
  const winWidth = Platform.OS === 'web' && !hasMounted ? 1024 : rawDims.width;
  const winHeight = Platform.OS === 'web' && !hasMounted ? 768 : rawDims.height;

  // Responsive breakpoints supporting BOTH portrait & landscape iPads plus landscape phones
  const isPortrait = winHeight > winWidth;
  const isPhoneCompact = isPortrait ? winWidth < 600 : winHeight < 470 || winWidth < 860;
  const isShortHeight = !isPortrait && winHeight < 470;

  // --- Song & Practice Mode State ---
  const [selectedSongId, setSelectedSongId] = useState<string>(SONG_LIBRARY[0].id);
  const [mode, setMode] = useState<PracticeMode>('wait');
  const [tempoScale, setTempoScale] = useState<number>(1.0);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [metronomeOn, setMetronomeOn] = useState<boolean>(false);
  const [leadInMeasures, setLeadInMeasures] = useState<LeadInMeasures>(1);
  const [showNoteLabels, setShowNoteLabels] = useState<boolean>(true);
  const [showFingers, setShowFingers] = useState<boolean>(true);
  const [showKeyboard, setShowKeyboard] = useState<boolean>(() => winHeight >= 470);
  const userToggledKeyboardRef = useRef<boolean>(false);
  const [loopMeasureRange, setLoopMeasureRange] = useState<[number, number] | null>(null);
  const [isSongPickerOpen, setIsSongPickerOpen] = useState<boolean>(false);
  const [isCalibratorOpen, setIsCalibratorOpen] = useState<boolean>(false);

  // Sync default keyboard visibility on mount / viewport resize unless user explicitly toggled it
  useEffect(() => {
    if (hasMounted && !userToggledKeyboardRef.current) {
      setShowKeyboard(!isShortHeight);
    }
  }, [hasMounted, isShortHeight]);

  // --- Acoustic Lab, Debug Overlay, Summary Modal & Sheet Review Mode ---
  const [isLabOpen, setIsLabOpen] = useState<boolean>(false);
  const [showDebugOverlay, setShowDebugOverlay] = useState<boolean>(false);
  const [selectedEnvId, setSelectedEnvId] = useState<string>(ACOUSTIC_ENVIRONMENTS[1].id);
  const [sessionSummary, setSessionSummary] = useState<SessionSummary | null>(null);
  const [lastCompletedSummary, setLastCompletedSummary] = useState<SessionSummary | null>(null);
  const [showReviewStamps, setShowReviewStamps] = useState<boolean>(false);

  // --- Live Playhead & Gamification State ---
  const [currentBeat, setCurrentBeat] = useState<number>(0);
  const [manualSystemIndex, setManualSystemIndex] = useState<number | null>(null);
  const [waitGroupIdx, setWaitGroupIdx] = useState<number>(0);
  const [outcomes, setOutcomes] = useState<Record<string, NoteOutcome>>({});
  const [combo, setCombo] = useState<number>(0);
  const [maxCombo, setMaxCombo] = useState<number>(0);
  const [score, setScore] = useState<number>(0);
  const [wrongNoteStamps, setWrongNoteStamps] = useState<WrongNoteStamp[]>([]);
  const [wrongHeardMidi, setWrongHeardMidi] = useState<number | null>(null);
  const [transientWrongGhosts, setTransientWrongGhosts] = useState<TransientWrongGhost[]>([]);
  const [retryNoteIds, setRetryNoteIds] = useState<Set<string>>(() => new Set());
  const [showWarmupToast, setShowWarmupToast] = useState<boolean>(false);
  const [coachBanner, setCoachBanner] = useState<string>(
    'Set your device on the piano, tap Start, and play the highlighted notes.',
  );
  const [stats, setStats] = useState<SavedStats>(DEFAULT_STATS);

  // --- Free Play Music Book State (live page-by-page recording, replay & saved library) ---
  const [savedBookSongs, setSavedBookSongs] = useState<SheetSong[]>([]);
  const freePlayRecorderRef = useRef<FreePlayBookRecorder>(new FreePlayBookRecorder());
  const [freePlaySong, setFreePlaySong] = useState<SheetSong>(() =>
    freePlayRecorderRef.current.toSheetSong(),
  );
  const [freePlayRecording, setFreePlayRecording] = useState<boolean>(true);
  const [freePlayWriteBeat, setFreePlayWriteBeat] = useState<number>(0);
  const [freePlaySystemIndex, setFreePlaySystemIndex] = useState<number | null>(null);
  const [isReplayingBook, setIsReplayingBook] = useState<boolean>(false);
  const [replayBeat, setReplayBeat] = useState<number>(0);
  const [replayActiveMidis, setReplayActiveMidis] = useState<number[]>([]);

  const allSongs: SheetSong[] = useMemo(
    () => [...savedBookSongs, ...SONG_LIBRARY],
    [savedBookSongs],
  );

  const song: SheetSong = useMemo(
    () => allSongs.find((s) => s.id === selectedSongId) ?? SONG_LIBRARY[0],
    [allSongs, selectedSongId],
  );
  const effectiveBpm = songBpmAtScale(song, tempoScale);
  const totalBeats = useMemo(() => songTotalBeats(song), [song]);
  const chordGroups = useMemo(() => groupSongByBeat(song), [song]);

  // Wrap measures into 2/system in portrait (and narrow phones) and 3-4/system on landscape tablets
  const effectiveMeasures = useMemo(() => {
    const baseMeasures = mode === 'freeplay' ? freePlaySong.measuresPerSystem : song.measuresPerSystem;
    return isPortrait || winWidth < 860 ? Math.min(baseMeasures, 2) : baseMeasures;
  }, [freePlaySong.measuresPerSystem, isPortrait, mode, song.measuresPerSystem, winWidth]);

  // Refs for real-time note matching without stale closures
  const isPlayingRef = useRef(isPlaying);
  const modeRef = useRef(mode);
  const currentBeatRef = useRef(currentBeat);
  const waitGroupIdxRef = useRef(waitGroupIdx);
  const outcomesRef = useRef(outcomes);
  const comboRef = useRef(combo);
  const maxComboRef = useRef(maxCombo);
  const scoreRef = useRef(score);
  const wrongNoteStampsRef = useRef<WrongNoteStamp[]>(wrongNoteStamps);
  const wrongStampSeqRef = useRef<number>(1);
  const effectiveBpmRef = useRef(effectiveBpm);
  const songRef = useRef(song);
  const chordGroupsRef = useRef(chordGroups);
  const waitSatisfiedNoteIdsRef = useRef<Set<string>>(new Set());
  const waitChordStartedAtRef = useRef<number>(0);
  const recentChordOnsetsRef = useRef<Array<{ midi: number; ts: number }>>([]);
  const recentHitNotesRef = useRef<Array<{ midi: number; ts: number }>>([]);
  const wrongNotesByMeasureRef = useRef<Record<number, Array<{ expected: number; heard: number }>>>({});
  const wrongAttemptsByNoteIdRef = useRef<Record<string, number>>({});
  const consecutiveWrongRef = useRef<number>(0);
  const activeHitNotesRef = useRef<Map<number, ActiveHitTracker[]>>(new Map());
  const pendingWrongOnsetsRef = useRef<
    Map<number, { timer: ReturnType<typeof setTimeout>; onsetMs: number }>
  >(new Map());
  const wrongTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const transientGhostsRef = useRef<Array<{ id: string; midi: number; createdAt: number }>>([]);
  const ghostFadeTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const lastMetronomeBeatRef = useRef<number>(Number.NEGATIVE_INFINITY);
  const flowAnchorBeatRef = useRef<number>(0);
  const loopRangeRef = useRef(loopMeasureRange);
  const freePlayRecordingRef = useRef(freePlayRecording);
  const isReplayingBookRef = useRef(isReplayingBook);
  const freePlaySongRef = useRef(freePlaySong);
  const replayStartBeatRef = useRef<number>(0);

  useEffect(() => {
    isPlayingRef.current = isPlaying;
    modeRef.current = mode;
    currentBeatRef.current = currentBeat;
    waitGroupIdxRef.current = waitGroupIdx;
    outcomesRef.current = outcomes;
    comboRef.current = combo;
    maxComboRef.current = maxCombo;
    scoreRef.current = score;
    wrongNoteStampsRef.current = wrongNoteStamps;
    effectiveBpmRef.current = effectiveBpm;
    songRef.current = song;
    chordGroupsRef.current = chordGroups;
    loopRangeRef.current = loopMeasureRange;
    freePlayRecordingRef.current = freePlayRecording;
    isReplayingBookRef.current = isReplayingBook;
    freePlaySongRef.current = freePlaySong;
  });

  // Load persisted XP / best accuracy, score, grade, Flow lead-in & saved Free Play Music Book songs
  useEffect(() => {
    AsyncStorage.getItem(STORAGE_KEY_STATS)
      .then((raw) => {
        if (!raw) return;
        const parsed = JSON.parse(raw) as Partial<SavedStats>;
        setStats({
          totalXp: parsed.totalXp ?? 0,
          sessionsCompleted: parsed.sessionsCompleted ?? 0,
          bestAccuracyBySong: parsed.bestAccuracyBySong ?? {},
          bestScoreBySong: parsed.bestScoreBySong ?? {},
          bestGradeBySong: parsed.bestGradeBySong ?? {},
        });
      })
      .catch(() => {});

    AsyncStorage.getItem(STORAGE_KEY_FLOW_LEADIN)
      .then((raw) => {
        if (raw === '0' || raw === '1' || raw === '2') {
          setLeadInMeasures(Number(raw) as LeadInMeasures);
        }
      })
      .catch(() => {});

    AsyncStorage.getItem(FREE_PLAY_BOOK_STORAGE_KEY)
      .then((raw) => {
        const parsed = parseBookSongs(raw);
        if (parsed.length > 0) {
          setSavedBookSongs(parsed);
        }
      })
      .catch(() => {});
  }, []);

  const persistStats = useCallback((summary: SessionSummary, songId: string) => {
    setStats((prev) => {
      const prevGrade = prev.bestGradeBySong[songId];
      const bestGrade =
        !prevGrade || GRADE_RANK[summary.grade] > GRADE_RANK[prevGrade]
          ? summary.grade
          : prevGrade;
      const next: SavedStats = {
        totalXp: prev.totalXp + summary.xpEarned,
        sessionsCompleted: prev.sessionsCompleted + 1,
        bestAccuracyBySong: {
          ...prev.bestAccuracyBySong,
          [songId]: Math.max(prev.bestAccuracyBySong[songId] ?? 0, summary.accuracyPct),
        },
        bestScoreBySong: {
          ...prev.bestScoreBySong,
          [songId]: Math.max(prev.bestScoreBySong[songId] ?? 0, summary.score),
        },
        bestGradeBySong: {
          ...prev.bestGradeBySong,
          [songId]: bestGrade,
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
        maxComboRef.current,
        wrongNotesByMeasureRef.current,
        {
          wrongNoteStamps: wrongNoteStampsRef.current,
          score: scoreRef.current,
          maxCombo: maxComboRef.current,
        },
      );
      setSessionSummary(summary);
      setLastCompletedSummary(summary);
      persistStats(summary, s.id);
      setCoachBanner(
        `Finished ${s.title} — Grade ${summary.grade} • ${summary.accuracyPct}% • ${summary.score.toLocaleString()} pts (+${summary.xpEarned} XP)`,
      );
    },
    [persistStats],
  );

  const clearTransientGhosts = useCallback(() => {
    transientGhostsRef.current = [];
    setTransientWrongGhosts([]);
    if (ghostFadeTimerRef.current) {
      clearInterval(ghostFadeTimerRef.current);
      ghostFadeTimerRef.current = null;
    }
  }, []);

  const pushTransientWrongGhost = useCallback((midi: number) => {
    const now = Date.now();
    const id = `tg-${now}-${wrongStampSeqRef.current++}`;
    transientGhostsRef.current = [
      ...transientGhostsRef.current.filter((g) => now - g.createdAt < 450).slice(-3),
      { id, midi, createdAt: now },
    ];
    const renderStep = () => {
      const t = Date.now();
      const alive = transientGhostsRef.current.filter((g) => t - g.createdAt < 450);
      transientGhostsRef.current = alive;
      if (alive.length === 0) {
        setTransientWrongGhosts([]);
        if (ghostFadeTimerRef.current) {
          clearInterval(ghostFadeTimerRef.current);
          ghostFadeTimerRef.current = null;
        }
        return;
      }
      setTransientWrongGhosts(
        alive.map((g) => ({
          id: g.id,
          midi: g.midi,
          opacity: Math.max(0.08, 0.78 * (1 - (t - g.createdAt) / 450)),
        })),
      );
    };
    renderStep();
    if (!ghostFadeTimerRef.current) {
      ghostFadeTimerRef.current = setInterval(renderStep, 45);
    }
  }, []);

  const clearPendingWrongOnsets = useCallback(() => {
    for (const entry of pendingWrongOnsetsRef.current.values()) {
      clearTimeout(entry.timer);
    }
    pendingWrongOnsetsRef.current.clear();
  }, []);

  useEffect(() => {
    return () => {
      clearPendingWrongOnsets();
      if (ghostFadeTimerRef.current) {
        clearInterval(ghostFadeTimerRef.current);
        ghostFadeTimerRef.current = null;
      }
      if (wrongTimerRef.current) {
        clearTimeout(wrongTimerRef.current);
        wrongTimerRef.current = null;
      }
    };
  }, [clearPendingWrongOnsets]);

  const resetPracticeState = useCallback(
    (targetSong: SheetSong, startBeat = 0) => {
      clearPendingWrongOnsets();
      const groups = groupSongByBeat(targetSong);
      const startGroup = Math.max(
        0,
        groups.findIndex((g) => g.beat >= startBeat - 0.01),
      );
      setCurrentBeat(startBeat);
      currentBeatRef.current = startBeat;
      flowAnchorBeatRef.current = Math.max(0, startBeat);
      setWaitGroupIdx(startGroup === -1 ? 0 : startGroup);
      waitGroupIdxRef.current = startGroup === -1 ? 0 : startGroup;
      setOutcomes({});
      outcomesRef.current = {};
      setCombo(0);
      comboRef.current = 0;
      setMaxCombo(0);
      maxComboRef.current = 0;
      setScore(0);
      scoreRef.current = 0;
      setWrongNoteStamps([]);
      wrongNoteStampsRef.current = [];
      setWrongHeardMidi(null);
      clearTransientGhosts();
      setRetryNoteIds(new Set());
      setShowWarmupToast(false);
      consecutiveWrongRef.current = 0;
      setManualSystemIndex(null);
      setShowReviewStamps(false);
      setLastCompletedSummary(null);
      waitSatisfiedNoteIdsRef.current.clear();
      waitChordStartedAtRef.current = 0;
      recentChordOnsetsRef.current = [];
      recentHitNotesRef.current = [];
      wrongNotesByMeasureRef.current = {};
      wrongAttemptsByNoteIdRef.current = {};
      activeHitNotesRef.current.clear();
      lastMetronomeBeatRef.current = Number.NEGATIVE_INFINITY;
    },
    [clearPendingWrongOnsets, clearTransientGhosts],
  );

  // Finalize duration grading for an active hit tracker (on noteOff or same-MIDI reattack)
  const finalizeActiveHitDuration = useCallback(
    (tracker: ActiveHitTracker, heldMsRaw: number) => {
      const heldMs = Math.max(1, Math.round(heldMsRaw));
      const durationGrade = gradeNoteDuration(heldMs, tracker.expectedMs, tracker.mode);
      const updatedPoints = scoreForNoteHit(tracker.status, tracker.comboAtHit, durationGrade);
      const bonusDelta = updatedPoints - tracker.pointsAwarded;

      if (bonusDelta !== 0) {
        scoreRef.current = Math.max(0, scoreRef.current + bonusDelta);
        setScore(scoreRef.current);
      }

      const existing = outcomesRef.current[tracker.noteId];
      if (existing) {
        const nextOutcomes: Record<string, NoteOutcome> = {
          ...outcomesRef.current,
          [tracker.noteId]: {
            ...existing,
            heldMs,
            expectedMs: Math.round(tracker.expectedMs),
            durationGrade,
            pointsEarned: updatedPoints,
          },
        };
        outcomesRef.current = nextOutcomes;
        setOutcomes(nextOutcomes);
      }
    },
    [],
  );

  // Record a genuine wrong key press (resets combo, pushes 450ms fading ghost, triggers warm-up toast at >=5)
  const recordWrongKey = useCallback(
    (curSong: SheetSong, beat: number, heardMidi: number, expectedMidi?: number) => {
      const hadCombo = comboRef.current > 0;
      if (hadCombo) {
        comboRef.current = 0;
        setCombo(0);
      }

      consecutiveWrongRef.current += 1;
      const isWarmingUp = consecutiveWrongRef.current >= 5;
      if (isWarmingUp) {
        setShowWarmupToast(true);
      }

      const preferFlats = curSong.keySignatureFifths < 0;
      const measureNum = measureNumberForBeat(curSong, beat);
      const stamp: WrongNoteStamp = {
        id: `ws-${Date.now()}-${wrongStampSeqRef.current++}`,
        beat: Math.max(0, Math.min(songTotalBeats(curSong) - 0.05, beat)),
        midi: heardMidi,
        name: midiToName(heardMidi, preferFlats),
        expectedMidi,
        hand: heardMidi >= 60 ? 'treble' : 'bass',
        measureNum,
      };

      // Avoid littering the score if the user is warming up with >=5 off-score notes
      if (!isWarmingUp) {
        const nextStamps = [...wrongNoteStampsRef.current, stamp];
        wrongNoteStampsRef.current = nextStamps;
        setWrongNoteStamps(nextStamps);

        if (typeof expectedMidi === 'number') {
          const list = wrongNotesByMeasureRef.current[measureNum] ?? [];
          list.push({ expected: expectedMidi, heard: heardMidi });
          wrongNotesByMeasureRef.current[measureNum] = list;
        }
      }

      pushTransientWrongGhost(heardMidi);
      setWrongHeardMidi(heardMidi);
      if (wrongTimerRef.current) clearTimeout(wrongTimerRef.current);
      wrongTimerRef.current = setTimeout(() => setWrongHeardMidi(null), 450);

      return { stamp, hadCombo, isWarmingUp };
    },
    [pushTransientWrongGhost],
  );

  // --- Core Real-Time Note-On Matching Handler (Acoustic Mic / MIDI / Sim / Touch) ---
  const handleDetectedNoteOn = useCallback(
    (ev: MidiNoteEvent) => {
      const activeMode = modeRef.current;
      const curSong = songRef.current;

      if (activeMode === 'freeplay') {
        // Mute acoustic/MIDI recording while replaying the kid's Music Book so speaker playback never self-records!
        if (isReplayingBookRef.current) {
          return;
        }
        if (freePlayRecordingRef.current) {
          const added = freePlayRecorderRef.current.recordNoteOn(ev.midi, Date.now());
          if (added) {
            const nextBook = freePlayRecorderRef.current.toSheetSong();
            setFreePlaySong(nextBook);
            setFreePlayWriteBeat(freePlayRecorderRef.current.getNextWriteBeat());
            // Auto-follow the latest page as new notes fill measure after measure
            setFreePlaySystemIndex(null);
            const bars = Math.max(1, Math.ceil(songTotalBeats(nextBook) / 4));
            setCoachBanner(
              `📖 Recorded ${ev.name} • ${nextBook.notes.length} ${
                nextBook.notes.length === 1 ? 'note' : 'notes'
              } (${bars} ${bars === 1 ? 'bar' : 'bars'}) — tap Replay anytime!`,
            );
            return;
          }
        }
        setCoachBanner(
          `Listening live — heard ${ev.name}${
            Math.abs(ev.centsOffset) > 10
              ? ` (${ev.centsOffset > 0 ? '+' : ''}${Math.round(ev.centsOffset)}¢)`
              : ''
          }`,
        );
        return;
      }

      const nowMs = Date.now();
      const CHORD_SLOP_MS = 200;

      // In Wait Mode, if Mic/MIDI is live and the player strikes a note belonging to the current
      // target beat (e.g. Beat 1 {C3, C4}), auto-engage Wait Mode so green keys NEVER freeze at 0/N!
      if (!isPlayingRef.current) {
        if (activeMode === 'wait') {
          const curGroup = chordGroupsRef.current[waitGroupIdxRef.current];
          if (curGroup && curGroup.notes.some((n) => n.midi === ev.midi)) {
            isPlayingRef.current = true;
            setIsPlaying(true);
          } else {
            return;
          }
        } else {
          return;
        }
      }

      const bpm = effectiveBpmRef.current;
      const bpmMeasure = beatsPerMeasure(curSong);

      // Track recent raw onsets for 200ms two-hand chord-slop subset matching
      recentChordOnsetsRef.current = [
        ...recentChordOnsetsRef.current.filter((o) => nowMs - o.ts <= CHORD_SLOP_MS),
        { midi: ev.midi, ts: nowMs },
      ];

      // If this MIDI already had an unclosed active hit (repeated note reattack before noteOff),
      // close out the previous note's duration cleanly before matching the new onset!
      const priorQueue = activeHitNotesRef.current.get(ev.midi);
      if (priorQueue && priorQueue.length > 0) {
        const prev = priorQueue.shift()!;
        const delta = ev.timeMs - prev.hitTimeMs;
        const heldMs =
          delta > 0 && delta < 30000 ? delta : Math.max(1, nowMs - prev.wallHitMs);
        finalizeActiveHitDuration(prev, heldMs);
      }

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
          consecutiveWrongRef.current = 0;
          setShowWarmupToast(false);
          if (waitSatisfiedNoteIdsRef.current.size === 0) {
            waitChordStartedAtRef.current = nowMs;
          }

          recentHitNotesRef.current = [
            ...recentHitNotesRef.current.filter((h) => nowMs - h.ts < 850),
            { midi: match.midi, ts: nowMs },
          ];
          // Forgive any pending (<120ms) co-occurring harmonic or ±1-semitone skirt ghost
          for (const [wMidi, pending] of [...pendingWrongOnsetsRef.current.entries()]) {
            if (
              nowMs - pending.onsetMs <= COOCCURRING_GHOST_GRACE_MS &&
              isTransientAcousticGhost(wMidi, match.midi, true)
            ) {
              clearTimeout(pending.timer);
              pendingWrongOnsetsRef.current.delete(wMidi);
            }
          }
          waitSatisfiedNoteIdsRef.current.add(match.id);

          const nextCombo = comboRef.current + 1;
          comboRef.current = nextCombo;
          setCombo(nextCombo);
          if (nextCombo > maxComboRef.current) {
            maxComboRef.current = nextCombo;
            setMaxCombo(nextCombo);
          }

          const basePoints = scoreForNoteHit('hit', nextCombo);
          scoreRef.current += basePoints;
          setScore(scoreRef.current);

          const expectedMs = songBeatToMs(match.durationBeats, bpm);
          const priorWrongAttempts = wrongAttemptsByNoteIdRef.current[match.id] ?? 0;

          const nextOutcomes: Record<string, NoteOutcome> = {
            ...outcomesRef.current,
            [match.id]: {
              noteId: match.id,
              status: 'hit',
              timingDiffMs: 0,
              wrongAttempts: priorWrongAttempts > 0 ? priorWrongAttempts : undefined,
              expectedMs: Math.round(expectedMs),
              comboAtHit: nextCombo,
              pointsEarned: basePoints,
              confidence: ev.confidence,
            },
          };
          outcomesRef.current = nextOutcomes;
          setOutcomes(nextOutcomes);
          setWrongHeardMidi(null);
          setRetryNoteIds((prev) => {
            if (!prev.has(match.id)) return prev;
            const next = new Set(prev);
            next.delete(match.id);
            return next;
          });

          // Register active hit so noteOff grades its held duration
          const q = activeHitNotesRef.current.get(match.midi) ?? [];
          q.push({
            noteId: match.id,
            midi: match.midi,
            hitTimeMs: ev.timeMs,
            wallHitMs: nowMs,
            expectedMs,
            mode: 'wait',
            status: 'hit',
            comboAtHit: nextCombo,
            pointsAwarded: basePoints,
          });
          activeHitNotesRef.current.set(match.midi, q);

          // Check chord-slop window: also credit any sibling note in this chord struck within the last 185ms
          for (const sibling of group.notes) {
            if (waitSatisfiedNoteIdsRef.current.has(sibling.id)) continue;
            const recentSibling = recentChordOnsetsRef.current.find(
              (o) => o.midi === sibling.midi && nowMs - o.ts <= CHORD_SLOP_MS,
            );
            if (recentSibling) {
              waitSatisfiedNoteIdsRef.current.add(sibling.id);
              nextOutcomes[sibling.id] = {
                noteId: sibling.id,
                status: 'hit',
                timingDiffMs: 0,
                expectedMs: Math.round(songBeatToMs(sibling.durationBeats, bpm)),
                comboAtHit: nextCombo,
                pointsEarned: basePoints,
                confidence: ev.confidence,
              };
            }
          }
          outcomesRef.current = nextOutcomes;
          setOutcomes({ ...nextOutcomes });

          // Check if ALL simultaneous notes in this chord step are satisfied
          const allHit = group.notes.every((n) => waitSatisfiedNoteIdsRef.current.has(n.id));
          if (allHit) {
            waitSatisfiedNoteIdsRef.current.clear();
            waitChordStartedAtRef.current = 0;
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
              const tier = comboTierLabel(nextCombo);
              setCoachBanner(
                tier
                  ? `${tier} (${nextCombo} combo)! Next: ${nextNames}`
                  : `Nice! Next up: ${nextNames}`,
              );
            }
          } else {
            const remaining = group.notes
              .filter((n) => !waitSatisfiedNoteIdsRef.current.has(n.id))
              .map((n) => n.name)
              .join(' + ');
            setCoachBanner(`Got ${match.name}! Also play ${remaining} for the chord.`);
          }
        } else {
          // Wrong note heard while waiting on this beat
          const pendingNotes = group.notes.filter(
            (n) => !waitSatisfiedNoteIdsRef.current.has(n.id),
          );
          if (pendingNotes.length === 0) return;

          // Ignore exact rebound, harmonic overtones (2f0..6f0, sub-octave), or brief (<120ms)
          // ±1-semitone spectral-skirt transients co-occurring with a just-played correct note!
          const recentHits = recentHitNotesRef.current.filter((h) => nowMs - h.ts < 750);
          recentHitNotesRef.current = recentHits;
          if (
            group.notes.some(
              (n) =>
                waitSatisfiedNoteIdsRef.current.has(n.id) &&
                isTransientAcousticGhost(ev.midi, n.midi, true),
            ) ||
            recentHits.some((h) =>
              isTransientAcousticGhost(
                ev.midi,
                h.midi,
                nowMs - h.ts <= COOCCURRING_GHOST_GRACE_MS,
              ),
            )
          ) {
            return;
          }

          // Chord-slop grace: during staggered two-hand chord entry (~185ms), don't penalize transient slips
          if (
            group.notes.length > 1 &&
            waitSatisfiedNoteIdsRef.current.size > 0 &&
            nowMs - waitChordStartedAtRef.current <= CHORD_SLOP_MS
          ) {
            return;
          }

          const nearestTarget = pendingNotes.reduce((best, n) =>
            Math.abs(n.midi - ev.midi) < Math.abs(best.midi - ev.midi) ? n : best,
          );
          const heardMidi = ev.midi;
          const targetBeat = group.beat;
          const prevPending = pendingWrongOnsetsRef.current.get(heardMidi);
          if (prevPending) clearTimeout(prevPending.timer);
          const onsetSnapshotMs = nowMs;

          // Only penalize an unexpected non-harmonic pitch if it sustains >= 100ms without a target hit!
          const timer = setTimeout(() => {
            pendingWrongOnsetsRef.current.delete(heardMidi);
            if (!isPlayingRef.current || modeRef.current !== 'wait') return;
            const hitCoOccurred = recentHitNotesRef.current.some(
              (h) =>
                Math.abs(h.ts - onsetSnapshotMs) <= COOCCURRING_GHOST_GRACE_MS &&
                isTransientAcousticGhost(heardMidi, h.midi, true),
            );
            if (hitCoOccurred) return;

            wrongAttemptsByNoteIdRef.current[nearestTarget.id] =
              (wrongAttemptsByNoteIdRef.current[nearestTarget.id] ?? 0) + 1;

            const { stamp, hadCombo, isWarmingUp } = recordWrongKey(
              curSong,
              targetBeat,
              heardMidi,
              nearestTarget.midi,
            );

            if (!isWarmingUp) {
              setRetryNoteIds((prev) => {
                if (prev.has(nearestTarget.id)) return prev;
                const next = new Set(prev);
                next.add(nearestTarget.id);
                return next;
              });
            }

            const semitoneDiff = heardMidi - nearestTarget.midi;
            const dir = semitoneDiff > 0 ? 'lower' : 'higher';
            const dist =
              Math.abs(semitoneDiff) === 1
                ? '1 half-step'
                : `${Math.abs(semitoneDiff)} semitones`;
            setCoachBanner(
              isWarmingUp
                ? 'Warming up? Switch to Free Play or tap Reset anytime.'
                : `Heard ${stamp.name} — try ${nearestTarget.name} (${dist} ${dir})${
                    hadCombo ? ' • Combo reset' : ''
                  }`,
            );
          }, WRONG_SUSTAIN_GRACE_MS);

          pendingWrongOnsetsRef.current.set(heardMidi, { timer, onsetMs: onsetSnapshotMs });
        }
        return;
      }

      // --- FLOW MODE: Match against notes within ±320ms of current playhead beat ---
      const playBeat = currentBeatRef.current;
      const anchorBeat = flowAnchorBeatRef.current;
      const windowBeats = (0.32 * bpm) / 60; // ±320ms window for real acoustic piano latency
      // Ignore stray notes during lead-in count-in until right before the opening beat
      if (playBeat < anchorBeat - windowBeats) return;

      let bestNote = null;
      let bestBeatDist = Infinity;

      for (const note of curSong.notes) {
        if (note.beat < anchorBeat - 0.01) continue;
        if (note.midi !== ev.midi) continue;
        if (outcomesRef.current[note.id]) continue;
        const dist = Math.abs(note.beat - playBeat);
        if (dist <= windowBeats && dist < bestBeatDist) {
          bestBeatDist = dist;
          bestNote = note;
        }
      }

      if (bestNote) {
        consecutiveWrongRef.current = 0;
        setShowWarmupToast(false);
        recentHitNotesRef.current = [
          ...recentHitNotesRef.current.filter((h) => nowMs - h.ts < 850),
          { midi: bestNote.midi, ts: nowMs },
        ];
        // Forgive any pending (<120ms) co-occurring harmonic or ±1-semitone skirt ghost
        for (const [wMidi, pending] of [...pendingWrongOnsetsRef.current.entries()]) {
          if (
            nowMs - pending.onsetMs <= COOCCURRING_GHOST_GRACE_MS &&
            isTransientAcousticGhost(wMidi, bestNote.midi, true)
          ) {
            clearTimeout(pending.timer);
            pendingWrongOnsetsRef.current.delete(wMidi);
          }
        }

        const diffMs = ((playBeat - bestNote.beat) * 60000) / bpm;
        const status: 'hit' | 'early_late' = Math.abs(diffMs) <= 125 ? 'hit' : 'early_late';

        const nextCombo = comboRef.current + 1;
        comboRef.current = nextCombo;
        setCombo(nextCombo);
        if (nextCombo > maxComboRef.current) {
          maxComboRef.current = nextCombo;
          setMaxCombo(nextCombo);
        }

        const basePoints = scoreForNoteHit(status, nextCombo);
        scoreRef.current += basePoints;
        setScore(scoreRef.current);

        const expectedMs = songBeatToMs(bestNote.durationBeats, bpm);
        const nextOutcomes: Record<string, NoteOutcome> = {
          ...outcomesRef.current,
          [bestNote.id]: {
            noteId: bestNote.id,
            status,
            timingDiffMs: diffMs,
            expectedMs: Math.round(expectedMs),
            comboAtHit: nextCombo,
            pointsEarned: basePoints,
            confidence: ev.confidence,
          },
        };
        outcomesRef.current = nextOutcomes;
        setOutcomes(nextOutcomes);
        setWrongHeardMidi(null);

        // Track active hit so noteOff grades held duration
        const q = activeHitNotesRef.current.get(bestNote.midi) ?? [];
        q.push({
          noteId: bestNote.id,
          midi: bestNote.midi,
          hitTimeMs: ev.timeMs,
          wallHitMs: nowMs,
          expectedMs,
          mode: 'flow',
          status,
          comboAtHit: nextCombo,
          pointsAwarded: basePoints,
        });
        activeHitNotesRef.current.set(bestNote.midi, q);

        const mult = comboMultiplierForStreak(nextCombo);
        if (status === 'hit') {
          setCoachBanner(
            mult > 1
              ? `Perfect ${bestNote.name}! 🔥 ${nextCombo} (${mult}× • +${basePoints})`
              : `Perfect ${bestNote.name}! Streak ×${nextCombo}`,
          );
        } else {
          setCoachBanner(
            `${bestNote.name} (${diffMs < 0 ? 'early' : 'late'} ${Math.round(Math.abs(diffMs))}ms)`,
          );
        }
      } else if (playBeat >= anchorBeat - 0.25 && playBeat <= songTotalBeats(curSong) + 0.35) {
        // Flow Mode wrong-note check: ignore harmonic echoes & co-occurring ±1-semitone skirts
        const recentHits = recentHitNotesRef.current.filter((h) => nowMs - h.ts < 750);
        recentHitNotesRef.current = recentHits;
        const nearbyOrSustaining = curSong.notes.filter(
          (n) =>
            Math.abs(n.beat - playBeat) <= windowBeats * 1.35 ||
            (n.beat <= playBeat + 0.1 && n.beat + n.durationBeats >= playBeat - 0.15),
        );

        const isEcho =
          recentHits.some((h) =>
            isTransientAcousticGhost(
              ev.midi,
              h.midi,
              nowMs - h.ts <= COOCCURRING_GHOST_GRACE_MS,
            ),
          ) ||
          nearbyOrSustaining.some((n) => isTransientAcousticGhost(ev.midi, n.midi, false));
        if (isEcho) return;

        // Defer Flow wrong-note penalty by 100ms sustain grace so transient spikes never double-penalize!
        const nearest = curSong.notes.reduce(
          (best, n) => {
            const d = Math.abs(n.beat - playBeat);
            return d < best.dist ? { note: n, dist: d } : best;
          },
          { note: null as (typeof curSong.notes)[number] | null, dist: Infinity },
        );
        const expectedMidi =
          nearest.note && nearest.dist <= 1.25 ? nearest.note.midi : undefined;
        const heardMidi = ev.midi;
        const prevPending = pendingWrongOnsetsRef.current.get(heardMidi);
        if (prevPending) clearTimeout(prevPending.timer);
        const onsetSnapshotMs = nowMs;

        const timer = setTimeout(() => {
          pendingWrongOnsetsRef.current.delete(heardMidi);
          if (!isPlayingRef.current || modeRef.current !== 'flow') return;
          const hitCoOccurred = recentHitNotesRef.current.some(
            (h) =>
              Math.abs(h.ts - onsetSnapshotMs) <= COOCCURRING_GHOST_GRACE_MS &&
              isTransientAcousticGhost(heardMidi, h.midi, true),
          );
          if (hitCoOccurred) return;

          const { stamp, hadCombo } = recordWrongKey(curSong, playBeat, heardMidi, expectedMidi);
          setCoachBanner(
            `Wrong key ${stamp.name}${hadCombo ? ' — combo reset!' : ''}`,
          );
        }, WRONG_SUSTAIN_GRACE_MS);

        pendingWrongOnsetsRef.current.set(heardMidi, { timer, onsetMs: onsetSnapshotMs });
      }
    },
    [finalizeActiveHitDuration, finishRun, recordWrongKey, resetPracticeState],
  );

  // Match noteOff back to active hit note (for duration) AND forgive <100ms transient wrong spikes!
  const handleDetectedNoteOff = useCallback(
    (ev: MidiNoteEvent) => {
      if (modeRef.current === 'freeplay') {
        if (freePlayRecordingRef.current && !isReplayingBookRef.current) {
          if (freePlayRecorderRef.current.recordNoteOff(ev.midi, Date.now())) {
            setFreePlaySong(freePlayRecorderRef.current.toSheetSong());
          }
        }
        return;
      }

      const pendingWrong = pendingWrongOnsetsRef.current.get(ev.midi);
      if (pendingWrong) {
        clearTimeout(pendingWrong.timer);
        pendingWrongOnsetsRef.current.delete(ev.midi);
      }

      const queue = activeHitNotesRef.current.get(ev.midi);
      if (!queue || queue.length === 0) return;
      const tracker = queue.shift()!;
      if (queue.length === 0) {
        activeHitNotesRef.current.delete(ev.midi);
      }

      const evDur = ev.durationMs;
      const rawDelta = ev.timeMs - tracker.hitTimeMs;
      const heldMs =
        typeof evDur === 'number' && Number.isFinite(evDur) && evDur > 0
          ? evDur
          : rawDelta > 0 && rawDelta < 30000
            ? rawDelta
            : Math.max(1, Date.now() - tracker.wallHitMs);

      finalizeActiveHitDuration(tracker, heldMs);
    },
    [finalizeActiveHitDuration],
  );

  const audio = useAudioInput({
    onNoteOn: handleDetectedNoteOn,
    onNoteOff: handleDetectedNoteOff,
  });

  // --- Free Play Music Book Replay Loop (real audible polyphonic piano playback on iPad, Android & Web) ---
  const stopBookReplay = useCallback((banner?: string) => {
    isReplayingBookRef.current = false;
    setIsReplayingBook(false);
    setReplayActiveMidis([]);
    webPianoSynth.stopAll();
    if (banner) {
      setCoachBanner(banner);
    }
  }, []);

  const startBookReplay = useCallback(
    (startBeat = 0) => {
      const bookSong = freePlaySongRef.current;
      if (bookSong.notes.length === 0) {
        setCoachBanner('Play some notes first to write your Music Book, then tap Replay!');
        return;
      }
      webPianoSynth.stopAll();
      const clampedStart = Math.max(0, startBeat);
      replayStartBeatRef.current = clampedStart;
      setReplayBeat(clampedStart);
      setFreePlaySystemIndex(null);
      isReplayingBookRef.current = true;
      setIsReplayingBook(true);
      setCoachBanner(`▶ Replaying "${bookSong.title}" — listen & watch your pages turn!`);
    },
    [],
  );

  useEffect(() => {
    if (!isReplayingBook) return;
    const bookSong = freePlaySongRef.current;
    const schedule = buildReplaySchedule(bookSong, bookSong.bpm);
    if (schedule.length === 0) {
      stopBookReplay();
      return;
    }

    const startBeat = replayStartBeatRef.current;
    const bpm = bookSong.bpm;
    const lastEv = schedule[schedule.length - 1];
    const endBeat = lastEv.beat + Math.max(0.75, lastEv.durationBeats) + 0.35;

    let rafId = 0;
    let lastTs = performance.now();
    let curBeat = startBeat;
    let nextIdx = schedule.findIndex((ev) => ev.beat >= startBeat - 0.01);
    if (nextIdx < 0) nextIdx = schedule.length;
    let lastActiveKey = '';

    const tick = (now: number) => {
      if (!isReplayingBookRef.current) return;
      const dtSec = Math.min(0.08, Math.max(0, (now - lastTs) / 1000));
      lastTs = now;
      curBeat += (dtSec * bpm) / 60;

      // Trigger all scheduled notes whose beat has arrived
      while (nextIdx < schedule.length && schedule[nextIdx].beat <= curBeat + 0.02) {
        const ev = schedule[nextIdx];
        webPianoSynth.playNote(ev.midi, 0.82, Math.max(0.28, ev.durationMs / 1000));
        nextIdx += 1;
      }

      // Highlight currently sounding notes on the virtual keyboard
      const active: number[] = [];
      for (const ev of schedule) {
        const evEnd = ev.beat + Math.max(0.35, ev.durationBeats * 0.88);
        if (ev.beat <= curBeat + 0.02 && curBeat < evEnd) {
          active.push(ev.midi);
        }
      }
      const key = active.join(',');
      if (key !== lastActiveKey) {
        lastActiveKey = key;
        setReplayActiveMidis(active);
      }

      setReplayBeat(curBeat);

      if (curBeat >= endBeat) {
        stopBookReplay(
          `✨ Finished replaying "${bookSong.title}"! Keep playing to add more pages, or tap Replay again.`,
        );
        return;
      }
      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(rafId);
      webPianoSynth.stopAll();
    };
  }, [isReplayingBook, stopBookReplay]);

  const handleSaveBookSong = useCallback(() => {
    const draft = freePlayRecorderRef.current.toSheetSong();
    if (draft.notes.length === 0) {
      setCoachBanner('Play some notes first, then tap Save to add it to My Music Book!');
      return;
    }
    setSavedBookSongs((prev) => {
      const existingIdx = prev.findIndex((s) => s.id === draft.id);
      let toSave: SheetSong;
      let nextList: SheetSong[];
      if (existingIdx >= 0) {
        toSave = { ...draft, createdAt: Date.now() };
        nextList = prev.map((s, i) => (i === existingIdx ? toSave : s));
      } else {
        const title = nextBookSongTitle(prev);
        freePlayRecorderRef.current.setTitle(title);
        toSave = freePlayRecorderRef.current.toSheetSong({
          id: `book-${Date.now()}`,
          title,
          createdAt: Date.now(),
        });
        freePlayRecorderRef.current.loadFromSong(toSave);
        nextList = [toSave, ...prev];
      }
      setFreePlaySong(toSave);
      AsyncStorage.setItem(FREE_PLAY_BOOK_STORAGE_KEY, serializeBookSongs(nextList)).catch(
        () => {},
      );
      setCoachBanner(
        `💾 Saved "${toSave.title}" to My Book! Find it anytime in the Song Library.`,
      );
      return nextList;
    });
  }, []);

  const handleDeleteBookSong = useCallback((songId: string) => {
    setSavedBookSongs((prev) => {
      const next = prev.filter((s) => s.id !== songId);
      AsyncStorage.setItem(FREE_PLAY_BOOK_STORAGE_KEY, serializeBookSongs(next)).catch(() => {});
      return next;
    });
    setSelectedSongId((cur) => (cur === songId ? SONG_LIBRARY[0].id : cur));
  }, []);

  const handleUndoFreePlayChord = useCallback(() => {
    if (isReplayingBookRef.current) stopBookReplay();
    if (freePlayRecorderRef.current.undoLastChord()) {
      const nextBook = freePlayRecorderRef.current.toSheetSong();
      setFreePlaySong(nextBook);
      setFreePlayWriteBeat(freePlayRecorderRef.current.getNextWriteBeat());
      setFreePlaySystemIndex(null);
      setCoachBanner(
        nextBook.notes.length > 0
          ? `↩ Undid last chord — ${nextBook.notes.length} notes in your book.`
          : '↩ Book cleared — play any keys to start writing!',
      );
    }
  }, [stopBookReplay]);

  const handleClearFreePlayBook = useCallback(() => {
    if (isReplayingBookRef.current) stopBookReplay();
    freePlayRecorderRef.current.clear('My Music Book');
    setFreePlaySong(freePlayRecorderRef.current.toSheetSong());
    setFreePlayWriteBeat(0);
    setFreePlaySystemIndex(null);
    setCoachBanner('📖 Fresh blank Music Book ready — bang out some notes!');
  }, [stopBookReplay]);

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
      const anchorBeat = flowAnchorBeatRef.current;
      const prevBeat = currentBeatRef.current;
      const nextBeat = prevBeat + (dtSec * bpm) / 60;
      const isInLeadIn = nextBeat < anchorBeat;

      // Audible count-in clicks ALWAYS fire on every integer beat during lead-in (even if metronome is off),
      // and continue during the song whenever metronomeOn is enabled.
      if (isInLeadIn || metronomeOn) {
        const wholeBeat = Math.floor(nextBeat);
        if (wholeBeat !== lastMetronomeBeatRef.current) {
          lastMetronomeBeatRef.current = wholeBeat;
          const beatsInBar = Math.max(1, Math.round(bpmMeasure));
          const modBeat = ((wholeBeat % beatsInBar) + beatsInBar) % beatsInBar;
          webPianoSynth.playMetronomeClick(modBeat === 0);
        }
      }

      // Transition coach banner cleanly as count-in finishes and Beat 1 arrives
      if (prevBeat < anchorBeat && nextBeat >= anchorBeat) {
        setCoachBanner(`Go! Flow Mode at ${bpm} BPM — follow the moving golden bar!`);
      }

      // Mark notes whose hit window has passed as missed (never during lead-in count-in!)
      if (!isInLeadIn) {
        const missLagBeats = (0.34 * bpm) / 60;
        let changed = false;
        const nextOutcomes = { ...outcomesRef.current };
        for (const note of curSong.notes) {
          if (note.beat < anchorBeat - 0.01) continue;
          if (!nextOutcomes[note.id] && nextBeat > note.beat + missLagBeats) {
            nextOutcomes[note.id] = { noteId: note.id, status: 'missed' };
            changed = true;
            if (comboRef.current !== 0) {
              comboRef.current = 0;
              setCombo(0);
            }
          }
        }
        if (changed) {
          outcomesRef.current = nextOutcomes;
          setOutcomes(nextOutcomes);
        }
      }

      // Handle measure loop in Flow Mode
      const loop = loopRangeRef.current;
      if (loop && !isInLeadIn) {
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
    if (isReplayingBookRef.current) stopBookReplay();
    setSelectedSongId(nextSong.id);
    setIsSongPickerOpen(false);
    setIsPlaying(false);
    setLoopMeasureRange(null);
    if (nextSong.isCustom) {
      freePlayRecorderRef.current.loadFromSong(nextSong);
      setFreePlaySong(freePlayRecorderRef.current.toSheetSong());
      setFreePlayWriteBeat(freePlayRecorderRef.current.getNextWriteBeat());
      setFreePlaySystemIndex(0);
      if (mode === 'freeplay') {
        setCoachBanner(
          `📖 Opened "${nextSong.title}" (${nextSong.notes.length} notes) — tap Replay or keep adding pages!`,
        );
        return;
      }
    }
    resetPracticeState(nextSong, 0);
    setCoachBanner(`Loaded "${nextSong.title}" (${nextSong.keyName}). Tap Start or Listen!`);
  };

  const startPracticeRun = (
    targetSong: SheetSong,
    anchorBeat: number,
    targetMode: PracticeMode,
  ) => {
    if (audio.sourceMode === 'idle') {
      audio.startMic().catch(() => {});
    }
    if (targetMode === 'flow') {
      flowAnchorBeatRef.current = anchorBeat;
      const bpmMeasure = beatsPerMeasure(targetSong);
      if (leadInMeasures > 0) {
        const leadStart = computeFlowStartBeat(anchorBeat, leadInMeasures, bpmMeasure);
        currentBeatRef.current = leadStart;
        setCurrentBeat(leadStart);
        lastMetronomeBeatRef.current = Math.floor(leadStart);
        webPianoSynth.playMetronomeClick(true);
        setIsPlaying(true);
        setCoachBanner(
          `Count-in (${leadInMeasures} ${leadInMeasures === 1 ? 'bar' : 'bars'} at ${effectiveBpm} BPM) — get ready for Beat 1!`,
        );
        return;
      }
      setIsPlaying(true);
      setCoachBanner(`Flow Mode at ${effectiveBpm} BPM — follow the moving golden bar!`);
      return;
    }

    setIsPlaying(true);
    const target = chordGroups[waitGroupIdxRef.current];
    const names = target ? target.notes.map((n) => n.name).join(' + ') : '';
    setCoachBanner(`Wait Mode active — play ${names} to advance the bar.`);
  };

  const handleTogglePlay = async () => {
    if (mode === 'freeplay') {
      if (isReplayingBookRef.current) {
        stopBookReplay('Replay stopped — play keys to keep adding pages!');
        return;
      }
      if (freePlaySongRef.current.notes.length > 0) {
        startBookReplay(0);
        return;
      }
      if (audio.sourceMode === 'mic') {
        await audio.stopAll();
      } else {
        await audio.startMic();
      }
      return;
    }

    if (isPlaying) {
      setIsPlaying(false);
      // If paused mid-count-in, snap playhead cleanly back to the opening anchor beat
      if (mode === 'flow' && currentBeatRef.current < flowAnchorBeatRef.current) {
        currentBeatRef.current = flowAnchorBeatRef.current;
        setCurrentBeat(flowAnchorBeatRef.current);
      }
      setCoachBanner('Paused — tap Start whenever your hands are ready.');
    } else {
      let anchorBeat = Math.max(0, currentBeatRef.current);
      if (anchorBeat >= totalBeats - 0.1) {
        anchorBeat = loopMeasureRange ? loopMeasureRange[0] * beatsPerMeasure(song) : 0;
        resetPracticeState(song, anchorBeat);
      } else if (showReviewStamps) {
        setShowReviewStamps(false);
      }
      startPracticeRun(song, anchorBeat, mode);
    }
  };

  const handleReset = () => {
    setIsPlaying(false);
    const startBeat = loopMeasureRange ? loopMeasureRange[0] * beatsPerMeasure(song) : 0;
    resetPracticeState(song, startBeat);
    setCoachBanner('Reset to start — ready when you are.');
  };

  const handleSelectMeasure = (measureIdx: number) => {
    if (mode === 'freeplay') {
      const bookSong = freePlaySongRef.current;
      if (bookSong.notes.length === 0) return;
      const startBeat = measureIdx * beatsPerMeasure(bookSong);
      startBookReplay(startBeat);
      return;
    }
    const startBeat = measureIdx * beatsPerMeasure(song);
    if (loopMeasureRange && loopMeasureRange[0] === loopMeasureRange[1] && measureIdx > loopMeasureRange[0]) {
      setLoopMeasureRange([loopMeasureRange[0], measureIdx]);
      resetPracticeState(song, loopMeasureRange[0] * beatsPerMeasure(song));
      setCoachBanner(`A–B Loop set: Measures ${loopMeasureRange[0] + 1}–${measureIdx + 1}.`);
      return;
    }
    resetPracticeState(song, startBeat);
    setCoachBanner(`Jumped to Measure ${measureIdx + 1}. Tap A–B Loop to drill it.`);
  };

  const handleToggleLoopCurrentBar = () => {
    const totalMeasures = Math.max(1, Math.ceil(totalBeats / beatsPerMeasure(song)));
    const bar = Math.max(0, Math.min(totalMeasures - 1, Math.floor(Math.max(0, currentBeat) / beatsPerMeasure(song))));
    if (!loopMeasureRange) {
      setLoopMeasureRange([bar, bar]);
      resetPracticeState(song, bar * beatsPerMeasure(song));
      setCoachBanner(`A–B Loop: Bar ${bar + 1} (tap another bar or A–B Loop again to extend range).`);
      return;
    }
    if (loopMeasureRange[0] === loopMeasureRange[1] && loopMeasureRange[0] + 1 < totalMeasures) {
      const endBar = Math.min(totalMeasures - 1, loopMeasureRange[0] + 1);
      setLoopMeasureRange([loopMeasureRange[0], endBar]);
      resetPracticeState(song, loopMeasureRange[0] * beatsPerMeasure(song));
      setCoachBanner(`A–B Loop: Measures ${loopMeasureRange[0] + 1}–${endBar + 1}.`);
      return;
    }
    setLoopMeasureRange(null);
    setCoachBanner('A–B Measure loop cleared — playing full piece.');
  };

  const handleStartLiveSim = (env: AcousticEnvironmentPreset) => {
    setMode('flow');
    setLoopMeasureRange(null);
    setIsPlaying(false);
    resetPracticeState(song, 0);
    setCoachBanner(`Synthesizing ${env.name} (${env.sampleRate / 1000} kHz)...`);
    audio.startLiveSim(song, env, effectiveBpm, true, () => {
      flowAnchorBeatRef.current = 0;
      const simPreRollBeats = -(0.405 * effectiveBpm) / 60;
      currentBeatRef.current = simPreRollBeats;
      setCurrentBeat(simPreRollBeats);
      setIsPlaying(true);
      setCoachBanner(
        `Live Acoustic Sim: ${env.name} (${env.sampleRate / 1000} kHz) streaming through DSP!`,
      );
    });
  };

  const handleReviewOnSheet = () => {
    setSessionSummary(null);
    setShowReviewStamps(true);

    // Jump straight to the first system containing a wrong note or duration issue (or page 0)
    const candidateBeats: number[] = [];
    for (const st of wrongNoteStampsRef.current) {
      candidateBeats.push(st.beat);
    }
    for (const note of song.notes) {
      const o = outcomesRef.current[note.id];
      if (
        o?.status === 'missed' ||
        o?.durationGrade === 'too_short' ||
        o?.durationGrade === 'too_long'
      ) {
        candidateBeats.push(note.beat);
      }
    }
    const targetBeat = candidateBeats.length > 0 ? Math.min(...candidateBeats) : 0;
    const targetSys = beatToSystemIndex(song, targetBeat, effectiveMeasures);
    setManualSystemIndex(targetSys);
    setCoachBanner(
      'Review Mode ON — red ✕ = wrong keys, ▲ SHORT / ━ LONG = hold length. Toggle Review Marks anytime.',
    );
  };

  // --- Computed Display Values ---
  const leadInStatus =
    mode === 'flow' && isPlaying && leadInMeasures > 0
      ? computeLeadInStatus(
          currentBeat,
          flowAnchorBeatRef.current,
          leadInMeasures,
          beatsPerMeasure(song),
        )
      : null;

  const displayedSong: SheetSong = mode === 'freeplay' ? freePlaySong : song;
  const displayedBeat: number =
    mode === 'freeplay'
      ? isReplayingBook
        ? replayBeat
        : freePlayWriteBeat
      : leadInStatus
        ? flowAnchorBeatRef.current
        : Math.max(0, currentBeat);

  const activeSystemIndex =
    mode === 'freeplay'
      ? freePlaySystemIndex !== null
        ? freePlaySystemIndex
        : beatToSystemIndex(
            freePlaySong,
            isReplayingBook ? replayBeat : freePlayRecorderRef.current.getLastBeat(),
            effectiveMeasures,
          )
      : manualSystemIndex !== null
        ? manualSystemIndex
        : beatToSystemIndex(song, displayedBeat, effectiveMeasures);

  const targetNoteIds = useMemo(() => {
    if (!isPlaying) return new Set<string>();
    if (mode === 'wait') {
      const group = chordGroups[waitGroupIdx];
      if (!group) return new Set<string>();
      return new Set(group.notes.filter((n) => !outcomes[n.id]).map((n) => n.id));
    }
    if (mode === 'flow' && leadInStatus) {
      const anchorBeat = flowAnchorBeatRef.current;
      return new Set(
        song.notes
          .filter((n) => Math.abs(n.beat - anchorBeat) <= 0.05 && !outcomes[n.id])
          .map((n) => n.id),
      );
    }
    return new Set<string>();
  }, [chordGroups, isPlaying, leadInStatus, mode, outcomes, song.notes, waitGroupIdx]);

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
      const refBeat = leadInStatus ? flowAnchorBeatRef.current : currentBeat;
      const tol = leadInStatus ? 0.05 : 0.35;
      for (const n of song.notes) {
        if (Math.abs(n.beat - refBeat) <= tol && !outcomes[n.id]) {
          set.add(n.midi);
        }
      }
    }
    return set;
  }, [chordGroups, currentBeat, isPlaying, leadInStatus, mode, outcomes, song.notes, waitGroupIdx]);

  const activeMidiSet = useMemo(() => {
    if (isReplayingBook && replayActiveMidis.length > 0) {
      return new Set<number>([...audio.activeMidis, ...replayActiveMidis]);
    }
    return new Set(audio.activeMidis);
  }, [audio.activeMidis, isReplayingBook, replayActiveMidis]);

  // Guide DSP harmonic sieve with currently expected score notes so legitimate RH melody notes
  // sitting on a bass harmonic (e.g. C3 + E4 or C3 + G4) are never swallowed!
  const setExpectedMidis = audio.setExpectedMidis;
  useEffect(() => {
    if (mode !== 'freeplay' && isPlaying) {
      setExpectedMidis(targetMidis);
    } else {
      setExpectedMidis([]);
    }
  }, [isPlaying, mode, setExpectedMidis, targetMidis]);

  const expectedLabel = useMemo(() => {
    if (mode === 'freeplay') return 'Any';
    const sorted = [...targetMidis].sort((a, b) => a - b);
    if (sorted.length === 0) return '—';
    const preferFlats = song.keySignatureFifths < 0;
    return sorted.map((m) => midiToName(m, preferFlats)).join(' ');
  }, [mode, song.keySignatureFifths, targetMidis]);

  const hitCount = useMemo(
    () =>
      Object.values(outcomes).filter((o) => o.status === 'hit' || o.status === 'early_late')
        .length,
    [outcomes],
  );
  const completedCount = Object.keys(outcomes).length;
  const wrongCount = wrongNoteStamps.length;
  const liveAccuracy =
    completedCount === 0 && wrongCount === 0
      ? 100
      : computeHonestAccuracyPct(hitCount, Math.max(1, completedCount), wrongCount);

  const durationIssueCount = useMemo(
    () =>
      Object.values(outcomes).filter(
        (o) => o.durationGrade === 'too_short' || o.durationGrade === 'too_long',
      ).length,
    [outcomes],
  );
  const reviewMarkCount = wrongCount + durationIssueCount;
  const hasReviewData = reviewMarkCount > 0 || lastCompletedSummary !== null;

  const liveMultiplier = comboMultiplierForStreak(combo);
  const comboPal = comboPillColors(combo, liveMultiplier);

  // Best stats per song for SongPickerModal (includes both built-in library and saved My Book songs)
  const bestBySong = useMemo<Record<string, SongBestStats>>(() => {
    const map: Record<string, SongBestStats> = {};
    for (const s of allSongs) {
      const acc = stats.bestAccuracyBySong[s.id];
      const sc = stats.bestScoreBySong[s.id];
      const gr = stats.bestGradeBySong[s.id];
      if (acc !== undefined || sc !== undefined || gr !== undefined) {
        map[s.id] = { bestAccuracy: acc, bestScore: sc, bestGrade: gr };
      }
    }
    return map;
  }, [allSongs, stats]);

  // Responsive dimensions for landscape phone (800x360) and tablet/iPad (1024x768..1280x800)
  const horizPad = Math.max(isPhoneCompact ? 8 : 14, insets.left, insets.right);
  const vertPad = isShortHeight ? 5 : 8;
  const sheetWidth = Math.max(300, winWidth - horizPad * 2);
  const keyboardHeight = isShortHeight
    ? 54
    : isPhoneCompact
      ? 66
      : mode === 'freeplay'
        ? 136
        : 124;
  const handleChangeSystem = useCallback((nextSys: number) => {
    if (modeRef.current === 'freeplay') {
      setFreePlaySystemIndex(nextSys);
    } else {
      setManualSystemIndex(nextSys);
    }
  }, []);

  return (
    <View
      style={[
        styles.root,
        isPhoneCompact && styles.rootCompact,
        {
          paddingTop: Math.max(vertPad, insets.top),
          paddingBottom: Math.max(vertPad, insets.bottom),
          paddingHorizontal: horizPad,
        },
      ]}
    >
      {/* SINGLE-ROW TOP MUSIC-STAND TOOLBAR (never wraps into 2 rows) */}
      <View style={[styles.topBar, isPhoneCompact && styles.topBarCompact]}>
        {/* Brand + Song Picker Button */}
        <View style={styles.brandCluster}>
          {!isPhoneCompact && (
            <View style={styles.logoDot}>
              <Text style={styles.logoGlyph}>𝄞</Text>
            </View>
          )}
          <Pressable
            onPress={() => setIsSongPickerOpen(true)}
            style={[styles.songPickerBtn, isPhoneCompact && styles.songPickerBtnCompact]}
            accessibilityLabel="Choose song"
          >
            {isPhoneCompact && <Text style={styles.compactClef}>𝄞</Text>}
            <Text
              style={[styles.songPickerTitle, isPhoneCompact && styles.songPickerTitleCompact]}
              numberOfLines={1}
            >
              {mode === 'freeplay' ? freePlaySong.title : song.title}
            </Text>
            <Text style={styles.songPickerCaret}>▾</Text>
          </Pressable>
        </View>

        {/* Mode Segmented Control */}
        <View style={[styles.segmented, isPhoneCompact && styles.segmentedCompact]}>
          {(
            [
              ['wait', 'Wait'],
              ['flow', 'Flow'],
              ['freeplay', isPhoneCompact ? 'Free' : 'Free Play'],
            ] as const
          ).map(([m, label]) => {
            const active = mode === m;
            return (
              <Pressable
                key={m}
                onPress={() => {
                  if (isReplayingBookRef.current) stopBookReplay();
                  setMode(m);
                  setIsPlaying(false);
                  resetPracticeState(song, 0);
                  setCoachBanner(
                    m === 'wait'
                      ? 'Wait Mode: the bar pauses on each chord until your piano plays it.'
                      : m === 'flow'
                        ? 'Flow Mode: play in tempo with the sweeping golden bar.'
                        : freePlaySongRef.current.notes.length > 0
                          ? `📖 Free Play Music Book (${freePlaySongRef.current.notes.length} notes) — keep playing to add pages, or tap Replay!`
                          : '📖 Free Play Music Book: bang out some notes — they become pages you can replay!',
                  );
                }}
                style={[
                  styles.segBtn,
                  isPhoneCompact && styles.segBtnCompact,
                  active && styles.segBtnActive,
                ]}
              >
                <Text
                  style={[
                    styles.segText,
                    isPhoneCompact && styles.segTextCompact,
                    active && styles.segTextActive,
                  ]}
                >
                  {label}
                </Text>
              </Pressable>
            );
          })}
        </View>

        {/* Transport & Mic / MIDI Controls */}
        <View style={[styles.transportCluster, isPhoneCompact && styles.transportClusterCompact]}>
          <Pressable
            onPress={handleTogglePlay}
            style={[
              styles.playBtn,
              isPhoneCompact && styles.playBtnCompact,
              (mode === 'freeplay' ? isReplayingBook : isPlaying) && styles.pauseBtn,
            ]}
          >
            <Text style={[styles.playBtnText, isPhoneCompact && styles.playBtnTextCompact]}>
              {mode === 'freeplay'
                ? isReplayingBook
                  ? '■ Stop'
                  : freePlaySong.notes.length > 0
                    ? '▶ Replay'
                    : audio.sourceMode === 'mic' || audio.sourceMode === 'dual'
                      ? '■ Stop'
                      : '● Listen'
                : isPlaying
                  ? '❚❚ Pause'
                  : '▶ Start'}
            </Text>
          </Pressable>

          {mode !== 'freeplay' && (
            <Pressable
              onPress={handleReset}
              style={[styles.iconBtn, isPhoneCompact && styles.iconBtnCompact]}
              accessibilityLabel="Reset song"
            >
              <Text style={styles.iconBtnText}>↺</Text>
            </Pressable>
          )}

          {mode === 'flow' && (
            <>
              <Pressable
                onPress={() => {
                  const idx = TEMPO_SCALES.indexOf(tempoScale as (typeof TEMPO_SCALES)[number]);
                  const next = TEMPO_SCALES[(idx + 1) % TEMPO_SCALES.length];
                  setTempoScale(next);
                }}
                style={[styles.pillBtn, isPhoneCompact && styles.pillBtnCompact]}
              >
                <Text style={[styles.pillBtnText, isPhoneCompact && styles.pillBtnTextCompact]}>
                  {isPhoneCompact ? `${effectiveBpm}` : `${effectiveBpm} BPM`}
                </Text>
              </Pressable>

              <Pressable
                onPress={() => {
                  const next: LeadInMeasures =
                    leadInMeasures === 1 ? 2 : leadInMeasures === 2 ? 0 : 1;
                  setLeadInMeasures(next);
                  AsyncStorage.setItem(STORAGE_KEY_FLOW_LEADIN, String(next)).catch(() => {});
                  setCoachBanner(
                    next === 0
                      ? 'Flow Count-In OFF — song starts immediately on Beat 1.'
                      : `Flow Count-In set to ${next} ${next === 1 ? 'bar' : 'bars'} (${next * Math.round(beatsPerMeasure(song))} beats) before Beat 1.`,
                  );
                }}
                style={[
                  styles.pillBtn,
                  isPhoneCompact && styles.pillBtnCompact,
                  leadInMeasures > 0 && styles.leadInPillActive,
                ]}
                accessibilityLabel="Cycle Flow count-in measures"
              >
                <Text
                  style={[
                    styles.pillBtnText,
                    isPhoneCompact && styles.pillBtnTextCompact,
                    leadInMeasures > 0 && styles.leadInPillTextActive,
                  ]}
                >
                  {leadInLabel(leadInMeasures, isPhoneCompact)}
                </Text>
              </Pressable>
            </>
          )}

          {/* 3-Way Input Selector when USB/BLE MIDI is detected, else single 🎤 Mic toggle pill */}
          {audio.midiDeviceName ? (
            <View style={styles.inputModeGroup}>
              {(
                [
                  ['mic', '🎤 Mic'],
                  ['midi', '🎹 MIDI'],
                  ['dual', isPhoneCompact ? '🔬' : '🔬 Dual'],
                ] as Array<[InputPreference, string]>
              ).map(([pref, label]) => {
                const active = audio.inputPreference === pref;
                return (
                  <Pressable
                    key={pref}
                    onPress={() => {
                      audio.setInputPreference(pref).catch(() => {});
                      if (pref === 'dual') {
                        setShowDebugOverlay(true);
                      }
                    }}
                    style={[
                      styles.inputModeBtn,
                      active && (pref === 'dual' ? styles.inputModeBtnDual : styles.inputModeBtnActive),
                    ]}
                  >
                    <Text style={[styles.inputModeText, active && styles.inputModeTextActive]}>
                      {label}
                    </Text>
                  </Pressable>
                );
              })}
            </View>
          ) : (
            <Pressable
              onPress={() => (audio.sourceMode === 'mic' ? audio.stopAll() : audio.startMic())}
              style={[
                styles.micBtn,
                isPhoneCompact && styles.micBtnCompact,
                audio.sourceMode === 'mic' && styles.micBtnLive,
                audio.sourceMode === 'dual' && styles.micBtnDual,
                audio.sourceMode === 'sim' && styles.micBtnSim,
              ]}
            >
              <View
                style={[
                  styles.micDot,
                  audio.sourceMode === 'mic' && styles.micDotLive,
                  audio.sourceMode === 'dual' && styles.micDotDual,
                  audio.sourceMode === 'sim' && styles.micDotSim,
                ]}
              />
              <Text style={[styles.micBtnText, isPhoneCompact && styles.micBtnTextCompact]}>
                {audio.sourceMode === 'mic'
                  ? isPhoneCompact
                    ? '🎤 ON'
                    : '🎤 Mic ON'
                  : audio.sourceMode === 'sim'
                    ? isPhoneCompact
                      ? 'Sim'
                      : 'Sim Live'
                    : isPhoneCompact
                      ? '🎤'
                      : '🎤 Mic Off'}
              </Text>
            </Pressable>
          )}

          {/* Compact Live Input Level + Pitch Confidence Spark-Meter right next to Input Pill */}
          <Pressable
            onPress={() => setShowDebugOverlay((v) => !v)}
            accessibilityLabel="Toggle Acoustic Debug Overlay"
          >
            <LiveSignalMeter
              getTelemetry={audio.getTelemetry}
              subscribeTelemetry={audio.subscribeTelemetry}
              compact={isPhoneCompact}
            />
          </Pressable>

          {/* Quick Mic & Note Calibrator + Sim Lab stay in topBar on tablets; move to bottom chip bar on phones */}
          {!isPhoneCompact && (
            <Pressable
              onPress={() => setIsCalibratorOpen(true)}
              style={styles.calBtn}
              accessibilityLabel="Calibrate microphone and notes"
            >
              <Text style={styles.calBtnText}>
                {audio.instrumentProfile.locked && audio.voiceFilterMode !== 'off' ? '🔒 ' : ''}
                {Math.abs(audio.inputGain - 1) >= 0.2
                  ? `Calibrate · ${audio.inputGain.toFixed(1)}×`
                  : 'Calibrate'}
              </Text>
            </Pressable>
          )}

          {!isPhoneCompact && (
            <Pressable onPress={() => setIsLabOpen(true)} style={styles.labBtn}>
              <Text style={styles.labBtnText}>Sim Lab</Text>
            </Pressable>
          )}
        </View>
      </View>

      {/* MIC ERROR BANNER IF ANY */}
      {audio.micError && (
        <Pressable onPress={() => setIsCalibratorOpen(true)} style={styles.errorBanner}>
          <Text style={styles.errorText} numberOfLines={1}>
            Mic notice: {audio.micError} — Tap to open Calibrator (Touch keys, MIDI & Sim Lab still work).
          </Text>
        </Pressable>
      )}

      {/* LIVE BUDDY HUD: EXPECTED vs HEARD + COACH + COMBO/MULTIPLIER + SCORE + HONEST ACCURACY */}
      <View style={[styles.hudStrip, isPhoneCompact && styles.hudStripCompact]}>
        <View style={styles.heardGroup}>
          <Pressable
            onPress={() => setIsCalibratorOpen(true)}
            style={styles.heardGroup}
            accessibilityLabel="Open microphone calibrator"
          >
            <LiveSignalMeter
              getTelemetry={audio.getTelemetry}
              subscribeTelemetry={audio.subscribeTelemetry}
              compact={isPhoneCompact}
            />
          </Pressable>

          {mode !== 'freeplay' && (
            <View style={[styles.expectedPill, isPhoneCompact && styles.chordPillCompact]}>
              <Text style={styles.expectedPillLabel}>{isPhoneCompact ? 'EXP' : 'EXPECTED'}</Text>
              <Text
                style={[styles.expectedPillVal, isPhoneCompact && styles.chordPillValCompact]}
                numberOfLines={1}
              >
                {expectedLabel}
              </Text>
            </View>
          )}

          <View style={[styles.chordPill, isPhoneCompact && styles.chordPillCompact]}>
            <Text style={styles.chordPillLabel}>{isPhoneCompact ? 'HRD' : 'HEARD'}</Text>
            <Text
              style={[styles.chordPillVal, isPhoneCompact && styles.chordPillValCompact]}
              numberOfLines={1}
            >
              {audio.liveChord
                ? audio.liveChord.symbol
                : audio.activeMidis.length > 0
                  ? audio.activeMidis.map((m) => midiToName(m)).join(' ')
                  : '—'}
            </Text>
          </View>
        </View>

        <View style={styles.coachBox}>
          <Text
            style={[styles.coachText, isPhoneCompact && styles.coachTextCompact]}
            numberOfLines={1}
          >
            {coachBanner}
          </Text>
        </View>

        {/* Live Combo + Multiplier, Score & Honest Accuracy */}
        <View style={[styles.statsGroup, isPhoneCompact && styles.statsGroupCompact]}>
          <View
            style={[
              styles.comboPill,
              isPhoneCompact && styles.statChipCompact,
              { backgroundColor: comboPal.bg, borderColor: comboPal.border },
            ]}
          >
            <Text
              style={[
                styles.comboText,
                isPhoneCompact && styles.statValCompact,
                { color: comboPal.text },
              ]}
            >
              🔥 {combo}
              {combo > 0 ? ` • ${liveMultiplier}×` : ''}
            </Text>
          </View>

          <View style={[styles.statChip, isPhoneCompact && styles.statChipCompact]}>
            <Text style={[styles.scoreVal, isPhoneCompact && styles.statValCompact]}>
              {score.toLocaleString()}
            </Text>
          </View>

          <View style={[styles.statChip, isPhoneCompact && styles.statChipCompact]}>
            <Text
              style={[
                styles.statVal,
                isPhoneCompact && styles.statValCompact,
                liveAccuracy < 85 && styles.statWarn,
              ]}
            >
              {liveAccuracy}%
            </Text>
          </View>

          {!isPhoneCompact && !isPortrait && (
            <View style={styles.statChip}>
              <Text style={styles.statXp}>{stats.totalXp} XP</Text>
            </View>
          )}
        </View>
      </View>

      {/* CENTERPIECE: RESPONSIVE MULTI-SYSTEM GRAND STAFF + NON-BLOCKING WARM-UP TOAST */}
      <View style={styles.stageArea}>
        <GrandStaffView
          song={displayedSong}
          currentBeat={displayedBeat}
          systemIndex={activeSystemIndex}
          mode={mode}
          isWaitingForInput={mode === 'wait' && isPlaying}
          isReplayingBook={mode === 'freeplay' && isReplayingBook}
          freePlayRecording={mode === 'freeplay' && freePlayRecording}
          outcomes={mode === 'freeplay' ? {} : outcomes}
          targetNoteIds={targetNoteIds}
          retryNoteIds={retryNoteIds}
          liveHeardMidis={audio.activeMidis}
          wrongHeardMidi={wrongHeardMidi}
          transientWrongGhosts={transientWrongGhosts}
          wrongNoteStamps={wrongNoteStamps}
          showReviewStamps={showReviewStamps}
          measuresPerSystemOverride={effectiveMeasures}
          isPortrait={isPortrait}
          compact={isPhoneCompact}
          showNoteLabels={showNoteLabels}
          showFingers={showFingers}
          loopMeasureRange={loopMeasureRange}
          onSelectMeasure={handleSelectMeasure}
          onChangeSystem={handleChangeSystem}
          width={sheetWidth}
          height={isShortHeight ? 210 : isPortrait ? 680 : 480}
        />

        {/* Non-blocking Flow Mode Lead-In Count-In Overlay (so the player sees Beat 1 notes clearly!) */}
        {leadInStatus && (
          <View style={styles.countInOverlay} pointerEvents="none">
            <View style={[styles.countInCard, isPhoneCompact && styles.countInCardCompact]}>
              <Text style={styles.countInKicker}>
                {leadInStatus.totalBars > 1
                  ? `COUNT-IN · BAR ${leadInStatus.barNumber} OF ${leadInStatus.totalBars}`
                  : 'COUNT-IN'}
              </Text>
              <View style={styles.countInBeatsRow}>
                {Array.from({ length: leadInStatus.beatsPerBar }, (_, idx) => {
                  const beatNum = idx + 1;
                  const isCurrent = beatNum === leadInStatus.beatInBar;
                  const isPast = beatNum < leadInStatus.beatInBar;
                  const isDownbeat = beatNum === 1;
                  return (
                    <View
                      key={beatNum}
                      style={[
                        styles.countInDot,
                        isPhoneCompact && styles.countInDotCompact,
                        isPast && styles.countInDotPast,
                        isCurrent &&
                          (isDownbeat ? styles.countInDotDownbeat : styles.countInDotActive),
                      ]}
                    >
                      <Text
                        style={[
                          styles.countInDotText,
                          isPhoneCompact && styles.countInDotTextCompact,
                          isCurrent && styles.countInDotTextActive,
                        ]}
                      >
                        {beatNum}
                      </Text>
                    </View>
                  );
                })}
              </View>
              <Text style={styles.countInHint}>
                Get ready — play highlighted keys on Beat 1!
              </Text>
            </View>
          </View>
        )}

        {showWarmupToast && mode !== 'freeplay' && (
          <View style={styles.warmupToast} pointerEvents="box-none">
            <View style={styles.warmupToastCard}>
              <Text style={styles.warmupToastText}>
                Warming up? Switch to Free Play or tap Reset
              </Text>
              <View style={styles.warmupToastActions}>
                <Pressable
                  onPress={() => {
                    setShowWarmupToast(false);
                    consecutiveWrongRef.current = 0;
                    setMode('freeplay');
                    setIsPlaying(false);
                    resetPracticeState(song, 0);
                    setCoachBanner('📖 Free Play Music Book: bang out notes to build pages you can replay!');
                  }}
                  style={styles.warmupToastPrimaryBtn}
                >
                  <Text style={styles.warmupToastPrimaryText}>Free Play</Text>
                </Pressable>
                <Pressable onPress={handleReset} style={styles.warmupToastBtn}>
                  <Text style={styles.warmupToastBtnText}>Reset</Text>
                </Pressable>
                <Pressable
                  onPress={() => {
                    setShowWarmupToast(false);
                    consecutiveWrongRef.current = 0;
                  }}
                  style={styles.warmupToastCloseBtn}
                  accessibilityLabel="Dismiss warm-up tip"
                >
                  <Text style={styles.warmupToastCloseText}>✕</Text>
                </Pressable>
              </View>
            </View>
          </View>
        )}
      </View>

      {/* EXPANDABLE ACOUSTIC DSP DEBUG OVERLAY (f0 candidates, SNR, suppressed harmonics & Dual F1) */}
      <AcousticDebugOverlay
        visible={showDebugOverlay}
        sourceMode={audio.sourceMode}
        sampleRate={audio.sampleRate}
        midiDeviceName={audio.midiDeviceName}
        getTelemetry={audio.getTelemetry}
        subscribeTelemetry={audio.subscribeTelemetry}
        onRescanMidi={audio.rescanMidi}
        onResetShadow={audio.resetShadowBenchmark}
        onClose={() => setShowDebugOverlay(false)}
      />

      {/* SLIM HORIZONTAL SCROLLABLE CHIP BAR + OPTIONAL KEYBOARD STRIP */}
      <View style={[styles.bottomDock, isPhoneCompact && styles.bottomDockCompact]}>
        <ScrollView
          horizontal
          showsHorizontalScrollIndicator={false}
          style={styles.chipBarScroll}
          contentContainerStyle={styles.chipBarRow}
        >
          {/* Free Play Music Book Controls: Rec, Replay, Save to Book, Undo, Clear, My Book */}
          {mode === 'freeplay' && (
            <>
              <Pressable
                onPress={() => {
                  const next = !freePlayRecording;
                  setFreePlayRecording(next);
                  setCoachBanner(
                    next
                      ? '● Recording ON — every note adds to your Music Book!'
                      : '○ Recording paused — keys still sound & show live without adding notes.',
                  );
                }}
                style={[
                  styles.toggleChip,
                  isPhoneCompact && styles.toggleChipCompact,
                  freePlayRecording && styles.bookRecChip,
                ]}
              >
                <Text
                  style={[
                    styles.toggleText,
                    isPhoneCompact && styles.toggleTextCompact,
                    freePlayRecording && styles.bookRecChipText,
                  ]}
                >
                  {freePlayRecording ? '● Rec ON' : '○ Rec Off'}
                </Text>
              </Pressable>

              {freePlaySong.notes.length > 0 && (
                <>
                  <Pressable
                    onPress={() =>
                      isReplayingBook
                        ? stopBookReplay('Replay stopped — keep playing to add more pages!')
                        : startBookReplay(0)
                    }
                    style={[
                      styles.toggleChip,
                      isPhoneCompact && styles.toggleChipCompact,
                      isReplayingBook ? styles.bookStopChip : styles.bookReplayChip,
                    ]}
                  >
                    <Text
                      style={[
                        styles.toggleText,
                        isPhoneCompact && styles.toggleTextCompact,
                        isReplayingBook ? styles.bookStopChipText : styles.bookReplayChipText,
                      ]}
                    >
                      {isReplayingBook ? '■ Stop' : '▶ Replay Book'}
                    </Text>
                  </Pressable>

                  <Pressable
                    onPress={handleSaveBookSong}
                    style={[
                      styles.toggleChip,
                      isPhoneCompact && styles.toggleChipCompact,
                      styles.bookSaveChip,
                    ]}
                  >
                    <Text
                      style={[
                        styles.bookSaveChipText,
                        isPhoneCompact && styles.toggleTextCompact,
                      ]}
                    >
                      💾 Save
                    </Text>
                  </Pressable>

                  <Pressable
                    onPress={handleUndoFreePlayChord}
                    style={[styles.toggleChip, isPhoneCompact && styles.toggleChipCompact]}
                  >
                    <Text style={[styles.toggleText, isPhoneCompact && styles.toggleTextCompact]}>
                      ↩ Undo
                    </Text>
                  </Pressable>

                  <Pressable
                    onPress={handleClearFreePlayBook}
                    style={[styles.toggleChip, isPhoneCompact && styles.toggleChipCompact]}
                  >
                    <Text style={[styles.toggleText, isPhoneCompact && styles.toggleTextCompact]}>
                      🗑 Clear
                    </Text>
                  </Pressable>
                </>
              )}

              {savedBookSongs.length > 0 && (
                <Pressable
                  onPress={() => setIsSongPickerOpen(true)}
                  style={[
                    styles.toggleChip,
                    isPhoneCompact && styles.toggleChipCompact,
                    styles.bookSaveChip,
                  ]}
                >
                  <Text
                    style={[
                      styles.bookSaveChipText,
                      isPhoneCompact && styles.toggleTextCompact,
                    ]}
                  >
                    📖 My Book ({savedBookSongs.length})
                  </Text>
                </Pressable>
              )}

              {audio.instrumentProfile.sampleCount >= 3 && (
                <Pressable
                  onPress={() => {
                    const next = !audio.matchInstrumentPlayback;
                    audio.setMatchInstrumentPlayback(next);
                    setCoachBanner(
                      next
                        ? `🎙 Playback matched to your ${audio.instrumentProfile.label}!`
                        : '🎹 Playback switched to Classic Piano voice.',
                    );
                  }}
                  style={[
                    styles.toggleChip,
                    isPhoneCompact && styles.toggleChipCompact,
                    audio.matchInstrumentPlayback && styles.bookSaveChip,
                  ]}
                >
                  <Text
                    style={[
                      styles.toggleText,
                      isPhoneCompact && styles.toggleTextCompact,
                      audio.matchInstrumentPlayback && styles.bookSaveChipText,
                    ]}
                  >
                    {audio.matchInstrumentPlayback
                      ? isPhoneCompact
                        ? '🎙 My Sound'
                        : `🎙 ${audio.instrumentProfile.label}`
                      : '🎹 Classic'}
                  </Text>
                </Pressable>
              )}
            </>
          )}

          <Pressable
            onPress={() => setShowNoteLabels((v) => !v)}
            style={[
              styles.toggleChip,
              isPhoneCompact && styles.toggleChipCompact,
              showNoteLabels && styles.toggleChipActive,
            ]}
          >
            <Text
              style={[
                styles.toggleText,
                isPhoneCompact && styles.toggleTextCompact,
                showNoteLabels && styles.toggleTextActive,
              ]}
            >
              Note Names
            </Text>
          </Pressable>

          {mode !== 'freeplay' && (
            <Pressable
              onPress={() => setShowFingers((v) => !v)}
              style={[
                styles.toggleChip,
                isPhoneCompact && styles.toggleChipCompact,
                showFingers && styles.toggleChipActive,
              ]}
            >
              <Text
                style={[
                  styles.toggleText,
                  isPhoneCompact && styles.toggleTextCompact,
                  showFingers && styles.toggleTextActive,
                ]}
              >
                Fingers
              </Text>
            </Pressable>
          )}

          {mode !== 'freeplay' && (
            <Pressable
              onPress={handleToggleLoopCurrentBar}
              style={[
                styles.toggleChip,
                isPhoneCompact && styles.toggleChipCompact,
                loopMeasureRange !== null && styles.toggleChipWarn,
              ]}
            >
              <Text
                style={[
                  styles.toggleText,
                  isPhoneCompact && styles.toggleTextCompact,
                  loopMeasureRange !== null && styles.toggleTextWarn,
                ]}
              >
                {loopMeasureRange
                  ? loopMeasureRange[0] === loopMeasureRange[1]
                    ? `A–B Loop M${loopMeasureRange[0] + 1}`
                    : `A–B Loop M${loopMeasureRange[0] + 1}–${loopMeasureRange[1] + 1}`
                  : 'A–B Loop'}
              </Text>
            </Pressable>
          )}

          {mode === 'flow' && (
            <Pressable
              onPress={() => setMetronomeOn((v) => !v)}
              style={[
                styles.toggleChip,
                isPhoneCompact && styles.toggleChipCompact,
                metronomeOn && styles.toggleChipActive,
              ]}
            >
              <Text
                style={[
                  styles.toggleText,
                  isPhoneCompact && styles.toggleTextCompact,
                  metronomeOn && styles.toggleTextActive,
                ]}
              >
                Metronome
              </Text>
            </Pressable>
          )}

          <Pressable
            onPress={() => {
              userToggledKeyboardRef.current = true;
              setShowKeyboard((v) => !v);
            }}
            style={[
              styles.toggleChip,
              isPhoneCompact && styles.toggleChipCompact,
              showKeyboard && styles.toggleChipActive,
            ]}
          >
            <Text
              style={[
                styles.toggleText,
                isPhoneCompact && styles.toggleTextCompact,
                showKeyboard && styles.toggleTextActive,
              ]}
            >
              Keys
            </Text>
          </Pressable>

          <Pressable
            onPress={() => setShowDebugOverlay((v) => !v)}
            style={[
              styles.toggleChip,
              isPhoneCompact && styles.toggleChipCompact,
              showDebugOverlay && styles.toggleChipActive,
            ]}
          >
            <Text
              style={[
                styles.toggleText,
                isPhoneCompact && styles.toggleTextCompact,
                showDebugOverlay && styles.toggleTextActive,
              ]}
            >
              🔬 Debug
            </Text>
          </Pressable>

          {hasReviewData && mode !== 'freeplay' && (
            <Pressable
              onPress={() => setShowReviewStamps((v) => !v)}
              style={[
                styles.toggleChip,
                isPhoneCompact && styles.toggleChipCompact,
                showReviewStamps && styles.toggleChipReview,
              ]}
            >
              <Text
                style={[
                  styles.toggleText,
                  isPhoneCompact && styles.toggleTextCompact,
                  showReviewStamps && styles.toggleTextReview,
                ]}
              >
                Review Marks{reviewMarkCount > 0 ? ` (${reviewMarkCount})` : ''}
              </Text>
            </Pressable>
          )}

          {lastCompletedSummary && (
            <Pressable
              onPress={() => setSessionSummary(lastCompletedSummary)}
              style={[styles.toggleChip, isPhoneCompact && styles.toggleChipCompact, styles.summaryChip]}
            >
              <Text style={[styles.summaryChipText, isPhoneCompact && styles.toggleTextCompact]}>
                Grade {lastCompletedSummary.grade} • Scorecard
              </Text>
            </Pressable>
          )}

          {isPhoneCompact && (
            <Pressable
              onPress={() => setIsCalibratorOpen(true)}
              style={[styles.toggleChip, styles.toggleChipCompact, styles.calChip]}
            >
              <Text style={[styles.calChipText, styles.toggleTextCompact]}>
                {Math.abs(audio.inputGain - 1) >= 0.2
                  ? `Calibrate (${audio.inputGain.toFixed(1)}×)`
                  : 'Calibrate'}
              </Text>
            </Pressable>
          )}

          {isPhoneCompact && (
            <Pressable
              onPress={() => setIsLabOpen(true)}
              style={[styles.toggleChip, styles.toggleChipCompact, styles.simLabChip]}
            >
              <Text style={[styles.simLabChipText, styles.toggleTextCompact]}>Sim Lab</Text>
            </Pressable>
          )}

          {mode !== 'freeplay' && (
            <Pressable
              onPress={() => {
                const env =
                  ACOUSTIC_ENVIRONMENTS.find((e) => e.id === selectedEnvId) ??
                  ACOUSTIC_ENVIRONMENTS[1];
                handleStartLiveSim(env);
              }}
              style={[styles.quickSimBtn, isPhoneCompact && styles.toggleChipCompact]}
            >
              <Text style={[styles.quickSimText, isPhoneCompact && styles.toggleTextCompact]}>
                ▶ Test Sim
              </Text>
            </Pressable>
          )}
        </ScrollView>

        {showKeyboard && (
          <CompactKeyboard
            activeMidis={activeMidiSet}
            activeConfidences={audio.activeConfidences}
            targetMidis={targetMidis}
            wrongMidi={wrongHeardMidi}
            onPressKey={audio.injectManualNoteOn}
            onReleaseKey={audio.injectManualNoteOff}
            height={keyboardHeight}
          />
        )}
      </View>

      {/* SPACIOUS SONG PICKER MODAL (includes saved "My Book" songs + built-in catalog) */}
      <SongPickerModal
        visible={isSongPickerOpen}
        songs={allSongs}
        selectedSongId={mode === 'freeplay' ? freePlaySong.id : song.id}
        bestBySong={bestBySong}
        totalXp={stats.totalXp}
        onSelectSong={handleSelectSong}
        onDeleteSong={handleDeleteBookSong}
        onClose={() => setIsSongPickerOpen(false)}
      />

      {/* QUICK MIC & NOTE CALIBRATOR MODAL */}
      <CalibratorModal
        visible={isCalibratorOpen}
        onClose={() => setIsCalibratorOpen(false)}
        sourceMode={audio.sourceMode}
        micStatus={audio.micStatus}
        micError={audio.micError}
        sampleRate={audio.sampleRate}
        getTelemetry={audio.getTelemetry}
        subscribeTelemetry={audio.subscribeTelemetry}
        inputGain={audio.inputGain}
        autoGainEnabled={audio.autoGainEnabled}
        matchInstrumentPlayback={audio.matchInstrumentPlayback}
        echoGuard={audio.echoGuard}
        voiceFilterMode={audio.voiceFilterMode}
        activeMidis={audio.activeMidis}
        onStartMic={audio.startMic}
        onSetInputGain={audio.setInputGain}
        onSetAutoGainEnabled={audio.setAutoGainEnabled}
        onSetMatchInstrumentPlayback={audio.setMatchInstrumentPlayback}
        onResetInstrumentProfile={audio.resetInstrumentProfile}
        onSetEchoGuard={audio.setEchoGuard}
        onSetVoiceFilterMode={audio.setVoiceFilterMode}
        onApplyCalibration={audio.applyCalibration}
        onResetCalibration={audio.resetCalibration}
      />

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
        getTelemetry={audio.getTelemetry}
        subscribeTelemetry={audio.subscribeTelemetry}
        midiDeviceName={audio.midiDeviceName}
      />

      {/* POST-RUN PIANO BUDDY COACH SUMMARY MODAL */}
      <SessionSummaryModal
        summary={sessionSummary}
        onClose={() => setSessionSummary(null)}
        onReplay={() => {
          setSessionSummary(null);
          const replayStartBeat = loopMeasureRange
            ? loopMeasureRange[0] * beatsPerMeasure(song)
            : 0;
          resetPracticeState(song, replayStartBeat);
          startPracticeRun(song, replayStartBeat, mode);
        }}
        onSwitchWaitMode={() => {
          setSessionSummary(null);
          setMode('wait');
          resetPracticeState(song, 0);
          startPracticeRun(song, 0, 'wait');
        }}
        onReviewOnSheet={handleReviewOnSheet}
      />
    </View>
  );
}

const styles = StyleSheet.create({
  root: {
    flex: 1,
    backgroundColor: '#0B0F17',
    gap: 7,
  },
  rootCompact: {
    gap: 4,
  },
  topBar: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    flexWrap: 'nowrap',
    gap: 8,
  },
  topBarCompact: {
    gap: 5,
  },
  brandCluster: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    flexShrink: 1,
    minWidth: 0,
  },
  logoDot: {
    width: 32,
    height: 32,
    borderRadius: 9,
    backgroundColor: '#1E293B',
    borderWidth: 1,
    borderColor: '#F59E0B',
    alignItems: 'center',
    justifyContent: 'center',
  },
  logoGlyph: {
    color: '#FBBF24',
    fontSize: 19,
    fontWeight: '700',
  },
  compactClef: {
    color: '#FBBF24',
    fontSize: 14,
    fontWeight: '800',
  },
  songPickerBtn: {
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: '#151C2C',
    borderWidth: 1,
    borderColor: '#334155',
    paddingHorizontal: 11,
    paddingVertical: 6,
    borderRadius: 10,
    gap: 6,
    maxWidth: 230,
    flexShrink: 1,
  },
  songPickerBtnCompact: {
    paddingHorizontal: 8,
    paddingVertical: 4,
    borderRadius: 8,
    maxWidth: 185,
    gap: 4,
  },
  songPickerTitle: {
    color: '#F8FAFC',
    fontSize: 13.5,
    fontWeight: '800',
    flexShrink: 1,
  },
  songPickerTitleCompact: {
    fontSize: 12,
  },
  songPickerCaret: {
    color: '#94A3B8',
    fontSize: 11,
  },
  segmented: {
    flexDirection: 'row',
    backgroundColor: '#151C2C',
    borderRadius: 10,
    padding: 3,
    borderWidth: 1,
    borderColor: '#1E293B',
    flexShrink: 0,
  },
  segmentedCompact: {
    borderRadius: 8,
    padding: 2,
  },
  segBtn: {
    paddingHorizontal: 11,
    paddingVertical: 5,
    borderRadius: 7,
  },
  segBtnCompact: {
    paddingHorizontal: 8,
    paddingVertical: 4,
    borderRadius: 6,
  },
  segBtnActive: {
    backgroundColor: '#2563EB',
  },
  segText: {
    color: '#94A3B8',
    fontSize: 12,
    fontWeight: '700',
  },
  segTextCompact: {
    fontSize: 11,
  },
  segTextActive: {
    color: '#FFFFFF',
  },
  transportCluster: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    flexShrink: 0,
  },
  transportClusterCompact: {
    gap: 4,
  },
  playBtn: {
    backgroundColor: '#F59E0B',
    paddingHorizontal: 13,
    paddingVertical: 6,
    borderRadius: 10,
  },
  playBtnCompact: {
    paddingHorizontal: 10,
    paddingVertical: 4,
    borderRadius: 8,
  },
  pauseBtn: {
    backgroundColor: '#0EA5E9',
  },
  playBtnText: {
    color: '#0F172A',
    fontSize: 12.5,
    fontWeight: '900',
  },
  playBtnTextCompact: {
    fontSize: 11.5,
  },
  iconBtn: {
    backgroundColor: '#1E293B',
    paddingHorizontal: 10,
    paddingVertical: 6,
    borderRadius: 10,
  },
  iconBtnCompact: {
    paddingHorizontal: 8,
    paddingVertical: 4,
    borderRadius: 8,
  },
  iconBtnText: {
    color: '#E2E8F0',
    fontSize: 13,
    fontWeight: '800',
  },
  pillBtn: {
    backgroundColor: '#1E293B',
    paddingHorizontal: 10,
    paddingVertical: 6,
    borderRadius: 10,
    borderWidth: 1,
    borderColor: '#334155',
  },
  pillBtnCompact: {
    paddingHorizontal: 7,
    paddingVertical: 4,
    borderRadius: 8,
  },
  pillBtnText: {
    color: '#FDE68A',
    fontSize: 12,
    fontWeight: '800',
  },
  pillBtnTextCompact: {
    fontSize: 11,
  },
  micBtn: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    backgroundColor: '#1E293B',
    borderWidth: 1,
    borderColor: '#334155',
    paddingHorizontal: 10,
    paddingVertical: 6,
    borderRadius: 10,
  },
  micBtnCompact: {
    paddingHorizontal: 8,
    paddingVertical: 4,
    borderRadius: 8,
    gap: 4,
  },
  micBtnLive: {
    backgroundColor: '#064E3B',
    borderColor: '#10B981',
  },
  micBtnMidi: {
    backgroundColor: '#1E1B4B',
    borderColor: '#A855F7',
  },
  micBtnDual: {
    backgroundColor: '#312E81',
    borderColor: '#6366F1',
  },
  micBtnSim: {
    backgroundColor: '#312E81',
    borderColor: '#818CF8',
  },
  micDot: {
    width: 7,
    height: 7,
    borderRadius: 4,
    backgroundColor: '#64748B',
  },
  micDotLive: {
    backgroundColor: '#34D399',
  },
  micDotMidi: {
    backgroundColor: '#C084FC',
  },
  micDotDual: {
    backgroundColor: '#818CF8',
  },
  micDotSim: {
    backgroundColor: '#A5B4FC',
  },
  micBtnText: {
    color: '#F8FAFC',
    fontSize: 12,
    fontWeight: '800',
  },
  micBtnTextCompact: {
    fontSize: 11,
  },
  inputModeGroup: {
    flexDirection: 'row',
    backgroundColor: '#151C2C',
    borderRadius: 10,
    padding: 2,
    borderWidth: 1,
    borderColor: '#334155',
    gap: 2,
  },
  inputModeBtn: {
    paddingHorizontal: 8,
    paddingVertical: 4,
    borderRadius: 7,
  },
  inputModeBtnActive: {
    backgroundColor: '#065F46',
  },
  inputModeBtnDual: {
    backgroundColor: '#4338CA',
  },
  inputModeText: {
    color: '#94A3B8',
    fontSize: 11,
    fontWeight: '800',
  },
  inputModeTextActive: {
    color: '#F8FAFC',
  },
  sparkMeterWrap: {
    gap: 3,
    justifyContent: 'center',
    paddingVertical: 2,
  },
  sparkMeterWrapCompact: {
    gap: 2,
  },
  confTrack: {
    width: 34,
    height: 4,
    borderRadius: 3,
    backgroundColor: '#0F172A',
    overflow: 'hidden',
    borderWidth: 1,
    borderColor: '#1E293B',
  },
  confFill: {
    height: '100%',
    borderRadius: 2,
  },
  calBtn: {
    backgroundColor: '#0F2A2E',
    borderWidth: 1,
    borderColor: '#2DD4BF',
    paddingHorizontal: 10,
    paddingVertical: 6,
    borderRadius: 10,
  },
  calBtnText: {
    color: '#5EEAD4',
    fontSize: 12,
    fontWeight: '800',
  },
  labBtn: {
    backgroundColor: '#172554',
    borderWidth: 1,
    borderColor: '#38BDF8',
    paddingHorizontal: 10,
    paddingVertical: 6,
    borderRadius: 10,
  },
  labBtnText: {
    color: '#7DD3FC',
    fontSize: 12,
    fontWeight: '800',
  },
  errorBanner: {
    backgroundColor: '#450A0A',
    borderWidth: 1,
    borderColor: '#EF4444',
    borderRadius: 8,
    paddingHorizontal: 10,
    paddingVertical: 4,
  },
  errorText: {
    color: '#FECACA',
    fontSize: 11.5,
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
    paddingHorizontal: 11,
    paddingVertical: 5,
  },
  hudStripCompact: {
    gap: 6,
    borderRadius: 9,
    paddingHorizontal: 8,
    paddingVertical: 3,
  },
  heardGroup: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    flexShrink: 0,
  },
  meterTrack: {
    width: 40,
    height: 7,
    borderRadius: 4,
    backgroundColor: '#1E293B',
    overflow: 'hidden',
  },
  meterTrackCompact: {
    width: 24,
    height: 6,
  },
  meterFill: {
    height: '100%',
    backgroundColor: '#10B981',
    borderRadius: 4,
  },
  expectedPill: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 5,
    backgroundColor: '#172554',
    borderWidth: 1,
    borderColor: '#2563EB',
    paddingHorizontal: 8,
    paddingVertical: 3,
    borderRadius: 8,
    maxWidth: 145,
  },
  expectedPillLabel: {
    color: '#93C5FD',
    fontSize: 9,
    fontWeight: '900',
    letterSpacing: 0.6,
  },
  expectedPillVal: {
    color: '#F8FAFC',
    fontSize: 12,
    fontWeight: '900',
  },
  chordPill: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    backgroundColor: '#1E293B',
    paddingHorizontal: 9,
    paddingVertical: 3,
    borderRadius: 8,
    minWidth: 84,
    maxWidth: 140,
  },
  chordPillCompact: {
    paddingHorizontal: 7,
    paddingVertical: 2,
    borderRadius: 6,
    minWidth: 52,
    maxWidth: 88,
  },
  chordPillLabel: {
    color: '#64748B',
    fontSize: 9.5,
    fontWeight: '900',
    letterSpacing: 0.7,
  },
  chordPillVal: {
    color: '#38BDF8',
    fontSize: 12.5,
    fontWeight: '900',
  },
  chordPillValCompact: {
    fontSize: 11.5,
  },
  coachBox: {
    flex: 1,
    minWidth: 0,
  },
  coachText: {
    color: '#E2E8F0',
    fontSize: 12.5,
    fontWeight: '600',
  },
  coachTextCompact: {
    fontSize: 11,
  },
  statsGroup: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    flexShrink: 0,
  },
  statsGroupCompact: {
    gap: 4,
  },
  comboPill: {
    borderWidth: 1,
    paddingHorizontal: 9,
    paddingVertical: 3,
    borderRadius: 8,
  },
  comboText: {
    fontSize: 12,
    fontWeight: '900',
  },
  statChip: {
    backgroundColor: '#1E293B',
    paddingHorizontal: 8,
    paddingVertical: 3,
    borderRadius: 8,
  },
  statChipCompact: {
    paddingHorizontal: 6,
    paddingVertical: 2,
    borderRadius: 6,
  },
  scoreVal: {
    color: '#FDE68A',
    fontSize: 12,
    fontWeight: '900',
  },
  statVal: {
    color: '#F8FAFC',
    fontSize: 12,
    fontWeight: '800',
  },
  statValCompact: {
    fontSize: 11,
  },
  statWarn: {
    color: '#FB7185',
  },
  statXp: {
    color: '#FBBF24',
    fontSize: 12,
    fontWeight: '900',
  },
  stageArea: {
    flex: 1,
    minHeight: 0,
    width: '100%',
    justifyContent: 'center',
    alignItems: 'stretch',
    position: 'relative',
  },
  warmupToast: {
    position: 'absolute',
    bottom: 12,
    left: 12,
    right: 12,
    alignItems: 'center',
  },
  warmupToastCard: {
    flexDirection: 'row',
    alignItems: 'center',
    flexWrap: 'wrap',
    gap: 10,
    backgroundColor: 'rgba(15, 23, 42, 0.94)',
    borderWidth: 1,
    borderColor: '#F59E0B',
    borderRadius: 12,
    paddingHorizontal: 14,
    paddingVertical: 8,
    shadowColor: '#000',
    shadowOpacity: 0.35,
    shadowRadius: 10,
    shadowOffset: { width: 0, height: 3 },
    elevation: 6,
  },
  warmupToastText: {
    color: '#FEF3C7',
    fontSize: 12.5,
    fontWeight: '700',
  },
  warmupToastActions: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
  },
  warmupToastPrimaryBtn: {
    backgroundColor: '#2563EB',
    paddingHorizontal: 10,
    paddingVertical: 4,
    borderRadius: 7,
  },
  warmupToastPrimaryText: {
    color: '#FFFFFF',
    fontSize: 11.5,
    fontWeight: '800',
  },
  warmupToastBtn: {
    backgroundColor: '#1E293B',
    borderWidth: 1,
    borderColor: '#475569',
    paddingHorizontal: 10,
    paddingVertical: 4,
    borderRadius: 7,
  },
  warmupToastBtnText: {
    color: '#E2E8F0',
    fontSize: 11.5,
    fontWeight: '700',
  },
  warmupToastCloseBtn: {
    paddingHorizontal: 6,
    paddingVertical: 4,
  },
  warmupToastCloseText: {
    color: '#94A3B8',
    fontSize: 13,
    fontWeight: '800',
  },
  bottomDock: {
    gap: 6,
  },
  bottomDockCompact: {
    gap: 4,
  },
  chipBarScroll: {
    flexGrow: 0,
  },
  chipBarRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    paddingRight: 4,
  },
  toggleChip: {
    backgroundColor: '#151C2C',
    borderWidth: 1,
    borderColor: '#334155',
    paddingHorizontal: 10,
    paddingVertical: 5,
    borderRadius: 8,
  },
  toggleChipCompact: {
    paddingHorizontal: 8,
    paddingVertical: 3.5,
    borderRadius: 7,
  },
  toggleChipActive: {
    backgroundColor: '#1E3A5F',
    borderColor: '#38BDF8',
  },
  toggleChipWarn: {
    backgroundColor: '#451A03',
    borderColor: '#F59E0B',
  },
  toggleChipReview: {
    backgroundColor: '#4C0519',
    borderColor: '#FB7185',
  },
  toggleText: {
    color: '#94A3B8',
    fontSize: 11.5,
    fontWeight: '700',
  },
  toggleTextCompact: {
    fontSize: 11,
  },
  toggleTextActive: {
    color: '#E0F2FE',
  },
  toggleTextWarn: {
    color: '#FDE68A',
  },
  toggleTextReview: {
    color: '#FFE4E6',
  },
  summaryChip: {
    backgroundColor: '#451A03',
    borderColor: '#F59E0B',
  },
  summaryChipText: {
    color: '#FDE68A',
    fontSize: 11.5,
    fontWeight: '800',
  },
  calChip: {
    backgroundColor: '#0F2A2E',
    borderColor: '#2DD4BF',
  },
  calChipText: {
    color: '#5EEAD4',
    fontSize: 11.5,
    fontWeight: '800',
  },
  simLabChip: {
    backgroundColor: '#172554',
    borderColor: '#38BDF8',
  },
  simLabChipText: {
    color: '#7DD3FC',
    fontSize: 11.5,
    fontWeight: '800',
  },
  quickSimBtn: {
    backgroundColor: '#1E293B',
    borderWidth: 1,
    borderColor: '#6366F1',
    paddingHorizontal: 10,
    paddingVertical: 5,
    borderRadius: 8,
  },
  quickSimText: {
    color: '#C7D2FE',
    fontSize: 11.5,
    fontWeight: '800',
  },
  bookRecChip: {
    backgroundColor: '#4C0519',
    borderColor: '#F43F5E',
  },
  bookRecChipText: {
    color: '#FDA4AF',
    fontWeight: '800',
  },
  bookReplayChip: {
    backgroundColor: '#064E3B',
    borderColor: '#10B981',
  },
  bookReplayChipText: {
    color: '#6EE7B7',
    fontWeight: '800',
  },
  bookStopChip: {
    backgroundColor: '#451A03',
    borderColor: '#F59E0B',
  },
  bookStopChipText: {
    color: '#FDE68A',
    fontWeight: '800',
  },
  bookSaveChip: {
    backgroundColor: '#1E1B4B',
    borderColor: '#818CF8',
  },
  bookSaveChipText: {
    color: '#C7D2FE',
    fontSize: 11.5,
    fontWeight: '800',
  },
  leadInPillActive: {
    backgroundColor: '#3B2506',
    borderColor: '#F59E0B',
  },
  leadInPillTextActive: {
    color: '#FDE68A',
  },
  countInOverlay: {
    position: 'absolute',
    top: 12,
    left: 0,
    right: 0,
    alignItems: 'center',
    zIndex: 25,
  },
  countInCard: {
    backgroundColor: 'rgba(11, 17, 32, 0.90)',
    borderWidth: 1.5,
    borderColor: '#F59E0B',
    borderRadius: 16,
    paddingHorizontal: 22,
    paddingVertical: 12,
    alignItems: 'center',
    gap: 8,
    shadowColor: '#000',
    shadowOpacity: 0.45,
    shadowRadius: 14,
    shadowOffset: { width: 0, height: 6 },
    elevation: 10,
  },
  countInCardCompact: {
    paddingHorizontal: 14,
    paddingVertical: 8,
    borderRadius: 12,
    gap: 5,
  },
  countInKicker: {
    color: '#FCD34D',
    fontSize: 11,
    fontWeight: '800',
    letterSpacing: 1.4,
  },
  countInBeatsRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
  },
  countInDot: {
    width: 40,
    height: 40,
    borderRadius: 20,
    backgroundColor: '#1E293B',
    borderWidth: 2,
    borderColor: '#475569',
    alignItems: 'center',
    justifyContent: 'center',
  },
  countInDotCompact: {
    width: 30,
    height: 30,
    borderRadius: 15,
  },
  countInDotPast: {
    backgroundColor: '#0F172A',
    borderColor: '#334155',
    opacity: 0.55,
  },
  countInDotActive: {
    backgroundColor: '#F59E0B',
    borderColor: '#FEF3C7',
    transform: [{ scale: 1.14 }],
  },
  countInDotDownbeat: {
    backgroundColor: '#10B981',
    borderColor: '#D1FAE5',
    transform: [{ scale: 1.18 }],
  },
  countInDotText: {
    color: '#94A3B8',
    fontSize: 18,
    fontWeight: '900',
  },
  countInDotTextCompact: {
    fontSize: 14,
  },
  countInDotTextActive: {
    color: '#0B1120',
  },
  countInHint: {
    color: '#CBD5E1',
    fontSize: 11.5,
    fontWeight: '600',
  },
});
