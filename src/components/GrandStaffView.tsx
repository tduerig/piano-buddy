import React, { useMemo } from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';
import Svg, {
  Circle,
  Defs,
  Ellipse,
  G,
  Line,
  LinearGradient,
  Path,
  Rect,
  Stop,
  Text as SvgText,
} from 'react-native-svg';
import { midiToName } from '../dsp/musicTheory';
import {
  NoteOutcome,
  PracticeMode,
  WrongNoteStamp,
  beatsPerMeasure,
  effectiveMeasuresPerSystem,
  totalSystemsForSong,
} from '../engine/practiceEngine';
import { SheetNote, SheetSong, StaffHand } from '../songs/types';

export interface GrandStaffViewProps {
  song: SheetSong;
  currentBeat: number;
  systemIndex: number;
  mode: PracticeMode;
  isWaitingForInput?: boolean;
  outcomes: Record<string, NoteOutcome>;
  targetNoteIds: Set<string>;
  /** Currently heard live MIDI notes from the acoustic piano / mic */
  liveHeardMidis: number[];
  /** Wrong MIDI note briefly heard while waiting for a target note */
  wrongHeardMidi: number | null;
  /** Recorded wrong notes for optional end-of-run review overlay */
  wrongNoteStamps?: WrongNoteStamp[];
  /** When true, stamps wrong notes and short/long duration badges onto the sheet */
  showReviewStamps?: boolean;
  /** Optional dynamic override for measures per system (e.g. 2 on narrow phones) */
  measuresPerSystemOverride?: number;
  /** Compact header/padding mode for landscape phones */
  compact?: boolean;
  showNoteLabels: boolean;
  showFingers: boolean;
  loopMeasureRange: [number, number] | null;
  onSelectMeasure?: (measureIdx: number) => void;
  onChangeSystem?: (nextSys: number) => void;
  width: number;
  height?: number;
}

const LINE_SPACING = 11; // logical SVG units between staff lines
const STEP_PX = LINE_SPACING / 2; // 5.5 units per diatonic step
const BASE_TREBLE_TOP_Y = 62; // F5 line (room above for measure nums, high notes, badges)
const BASE_BASS_TOP_Y = 178; // A3 line
const STAFF_HEIGHT = LINE_SPACING * 4; // 44 units
const LOGICAL_HEIGHT = 278; // full unclipped vertical span of Grand Staff + badges

const LETTER_TO_DIATONIC: Record<string, number> = {
  C: 0,
  D: 1,
  E: 2,
  F: 3,
  G: 4,
  A: 5,
  B: 6,
};

const SHARP_ORDER = ['F', 'C', 'G', 'D', 'A', 'E', 'B'];
const FLAT_ORDER = ['B', 'E', 'A', 'D', 'G', 'C', 'F'];

// Diatonic staff step positions for key-signature accidentals
const TREBLE_SHARP_DIATONIC = [
  5 * 7 + 3, // F5
  5 * 7 + 0, // C5
  5 * 7 + 4, // G5
  5 * 7 + 1, // D5
  4 * 7 + 5, // A4
  5 * 7 + 2, // E5
  4 * 7 + 6, // B4
];
const BASS_SHARP_DIATONIC = [
  3 * 7 + 3, // F3
  3 * 7 + 0, // C3
  3 * 7 + 4, // G3
  3 * 7 + 1, // D3
  2 * 7 + 5, // A2
  3 * 7 + 2, // E3
  2 * 7 + 6, // B2
];
const TREBLE_FLAT_DIATONIC = [
  4 * 7 + 6, // B4
  5 * 7 + 2, // E5
  4 * 7 + 5, // A4
  5 * 7 + 1, // D5
  4 * 7 + 4, // G4
  5 * 7 + 0, // C5
  4 * 7 + 3, // F4
];
const BASS_FLAT_DIATONIC = [
  2 * 7 + 6, // B2
  3 * 7 + 2, // E3
  2 * 7 + 5, // A2
  3 * 7 + 1, // D3
  2 * 7 + 4, // G2
  3 * 7 + 0, // C3
  2 * 7 + 3, // F2
];

function parseNoteSpelling(name: string): { letter: string; accidental: string; octave: number; diatonic: number } {
  const m = /^([A-G])([#b♯♭]?)(-?\d+)$/.exec(name.trim());
  if (!m) return { letter: 'C', accidental: '', octave: 4, diatonic: 28 };
  const letter = m[1];
  const rawAcc = m[2];
  const accidental = rawAcc === '♯' ? '#' : rawAcc === '♭' ? 'b' : rawAcc;
  const octave = parseInt(m[3], 10);
  return {
    letter,
    accidental,
    octave,
    diatonic: octave * 7 + LETTER_TO_DIATONIC[letter],
  };
}

function formatPrettyNoteName(name: string): string {
  return name.replace('#', '♯').replace('b', '♭');
}

/**
 * Returns exact SVG Y coordinate for a diatonic pitch index on Treble or Bass staff.
 * Treble top line = F5 (diatonic 38), Bass top line = A3 (diatonic 26).
 */
function diatonicToY(diatonic: number, hand: StaffHand, yOffset = 0): number {
  const topLineDiatonic = hand === 'treble' ? 5 * 7 + 3 : 3 * 7 + 5; // F5=38, A3=26
  const topY = (hand === 'treble' ? BASE_TREBLE_TOP_Y : BASE_BASS_TOP_Y) + yOffset;
  return topY + (topLineDiatonic - diatonic) * STEP_PX;
}

function getLedgerLineYs(diatonic: number, hand: StaffHand, yOffset = 0): number[] {
  const topD = hand === 'treble' ? 38 : 26; // F5 or A3
  const botD = topD - 8; // E4=30 or G2=18
  const ys: number[] = [];
  if (diatonic < botD) {
    for (let d = botD - 2; d >= diatonic; d -= 2) {
      ys.push(diatonicToY(d, hand, yOffset));
    }
  } else if (diatonic > topD) {
    for (let d = topD + 2; d <= diatonic; d += 2) {
      ys.push(diatonicToY(d, hand, yOffset));
    }
  }
  return ys;
}

function noteColorForStatus(
  status: NoteOutcome['status'] | undefined,
  isTarget: boolean,
): string {
  if (status === 'hit') return '#059669'; // Emerald
  if (status === 'early_late') return '#D97706'; // Amber
  if (status === 'missed') return '#E11D48'; // Rose
  if (isTarget) return '#2563EB'; // Cobalt active target
  return '#181C24'; // Crisp concert ink
}

function accidentalToDisplay(
  letter: string,
  accidental: string,
  keyFifths: number,
): string | null {
  const inKeySharp = keyFifths > 0 && SHARP_ORDER.slice(0, keyFifths).includes(letter);
  const inKeyFlat = keyFifths < 0 && FLAT_ORDER.slice(0, -keyFifths).includes(letter);

  if (accidental === '#') {
    return inKeySharp ? null : '♯';
  }
  if (accidental === 'b') {
    return inKeyFlat ? null : '♭';
  }
  // Natural note when key signature alters this letter
  if (inKeySharp || inKeyFlat) {
    return '♮';
  }
  return null;
}

interface GroupedWrongStamp {
  key: string;
  beat: number;
  midi: number;
  name: string;
  hand: StaffHand;
  count: number;
  diatonic: number;
  accidental: string;
  xOffset: number;
}

export const GrandStaffView: React.FC<GrandStaffViewProps> = React.memo(({
  song,
  currentBeat,
  systemIndex,
  mode,
  isWaitingForInput = false,
  outcomes,
  targetNoteIds,
  liveHeardMidis,
  wrongHeardMidi,
  wrongNoteStamps = [],
  showReviewStamps = false,
  measuresPerSystemOverride,
  compact = false,
  showNoteLabels,
  showFingers,
  loopMeasureRange,
  onSelectMeasure,
  onChangeSystem,
  width,
  height = 280,
}) => {
  const [measuredBox, setMeasuredBox] = React.useState<{ w: number; h: number }>({ w: 0, h: 0 });

  const boxW = Math.max(300, measuredBox.w > 100 ? measuredBox.w : width);
  const boxH = Math.max(110, measuredBox.h > 80 ? measuredBox.h : height);

  // Uniform scale keeps noteheads perfectly proportioned, fills 100% width, and NEVER clips vertically
  const scale = Math.min(1.22, boxH / LOGICAL_HEIGHT);
  const vbW = Math.max(360, boxW / scale);
  const vbH = Math.max(LOGICAL_HEIGHT, boxH / scale);
  const yOffset = Math.max(0, (vbH - LOGICAL_HEIGHT) / 2);

  const trebleTopY = BASE_TREBLE_TOP_Y + yOffset;
  const bassTopY = BASE_BASS_TOP_Y + yOffset;

  const bpmMeasure = beatsPerMeasure(song);
  const measuresCount = effectiveMeasuresPerSystem(song, measuresPerSystemOverride);
  const totalSystems = totalSystemsForSong(song, measuresPerSystemOverride);
  const safeSystemIndex = Math.max(0, Math.min(totalSystems - 1, systemIndex));
  const systemStartMeasure = safeSystemIndex * measuresCount;
  const systemStartBeat = systemStartMeasure * bpmMeasure;
  const systemBeats = measuresCount * bpmMeasure;
  const systemEndBeat = systemStartBeat + systemBeats;

  const keySigCount = Math.abs(song.keySignatureFifths);
  const leftMargin = 24;
  const clefWidth = 42;
  const keySigWidth = keySigCount * 11 + (keySigCount > 0 ? 6 : 0);
  const timeSigWidth = 26;
  const musicStartX = leftMargin + clefWidth + keySigWidth + timeSigWidth + 10;
  const musicEndX = vbW - 22;
  const musicWidth = Math.max(140, musicEndX - musicStartX);
  const measureWidth = musicWidth / measuresCount;

  // Map a beat within the active static system to logical SVG X coordinate
  const beatToX = (beat: number): number => {
    const localBeat = Math.max(0, Math.min(systemBeats - 0.001, beat - systemStartBeat));
    const measureIdx = Math.min(measuresCount - 1, Math.floor(localBeat / bpmMeasure));
    const beatInMeasure = localBeat - measureIdx * bpmMeasure;
    const barLeft = musicStartX + measureIdx * measureWidth;
    const innerPadLeft = 20;
    const innerPadRight = 16;
    const usable = Math.max(24, measureWidth - innerPadLeft - innerPadRight);
    return barLeft + innerPadLeft + (beatInMeasure / bpmMeasure) * usable;
  };

  const systemNotes = useMemo(() => {
    return song.notes.filter(
      (n) => n.beat >= systemStartBeat - 0.01 && n.beat < systemEndBeat - 0.01,
    );
  }, [song.notes, systemStartBeat, systemEndBeat]);

  // Deduplicated duration badge anchors per (beat, hand) so chord stacks never collide badges
  const durationBadgeAnchorIds = useMemo(() => {
    const anchors = new Set<string>();
    if (!showReviewStamps || mode === 'freeplay') return anchors;

    const groups = new Map<string, SheetNote[]>();
    for (const note of systemNotes) {
      const grade = outcomes[note.id]?.durationGrade;
      if (grade !== 'too_short' && grade !== 'too_long') continue;
      const gKey = `${Math.round(note.beat * 16)}:${note.hand}:${grade}`;
      const arr = groups.get(gKey) ?? [];
      arr.push(note);
      groups.set(gKey, arr);
    }

    for (const arr of groups.values()) {
      // Topmost note on treble, bottommost note on bass
      const sorted = [...arr].sort((a, b) =>
        a.hand === 'treble' ? b.midi - a.midi : a.midi - b.midi,
      );
      if (sorted[0]) anchors.add(sorted[0].id);
    }
    return anchors;
  }, [mode, outcomes, showReviewStamps, systemNotes]);

  // Group wrong-note stamps in the active system and stagger colliding pitches
  const visibleWrongStamps = useMemo<GroupedWrongStamp[]>(() => {
    if (!showReviewStamps || mode === 'freeplay' || wrongNoteStamps.length === 0) return [];
    const isLastSystem = safeSystemIndex === totalSystems - 1;
    const inSystem = wrongNoteStamps.filter(
      (s) =>
        s.beat >= systemStartBeat &&
        (isLastSystem ? s.beat <= systemEndBeat + 0.05 : s.beat < systemEndBeat),
    );
    const byKey = new Map<string, GroupedWrongStamp>();
    for (const s of inSystem) {
      const qBeat = Math.round(s.beat * 4) / 4;
      const key = `${qBeat}:${s.midi}:${s.hand}`;
      const existing = byKey.get(key);
      if (existing) {
        existing.count += 1;
      } else {
        const parsed = parseNoteSpelling(s.name);
        byKey.set(key, {
          key,
          beat: s.beat,
          midi: s.midi,
          name: formatPrettyNoteName(s.name),
          hand: s.hand,
          count: 1,
          diatonic: parsed.diatonic,
          accidental: parsed.accidental,
          xOffset: 0,
        });
      }
    }

    const list = [...byKey.values()].sort(
      (a, b) => a.beat - b.beat || a.diatonic - b.diatonic,
    );
    // Slightly stagger neighboring wrong stamps at nearly the same beat & pitch
    for (let i = 1; i < list.length; i++) {
      const prev = list[i - 1];
      const cur = list[i];
      if (
        cur.hand === prev.hand &&
        Math.abs(cur.beat - prev.beat) < 0.25 &&
        Math.abs(cur.diatonic - prev.diatonic) <= 2
      ) {
        cur.xOffset = prev.xOffset === 0 ? 14 : 0;
      }
    }
    return list;
  }, [
    mode,
    safeSystemIndex,
    showReviewStamps,
    systemEndBeat,
    systemStartBeat,
    totalSystems,
    wrongNoteStamps,
  ]);

  // Review summary counts for the subtle sheet-header legend strip
  const reviewCounts = useMemo(() => {
    if (!showReviewStamps) return { wrong: 0, short: 0, long: 0 };
    const values = Object.values(outcomes);
    return {
      wrong: wrongNoteStamps.length,
      short: values.filter((o) => o.durationGrade === 'too_short').length,
      long: values.filter((o) => o.durationGrade === 'too_long').length,
    };
  }, [outcomes, showReviewStamps, wrongNoteStamps.length]);

  // Playhead X position sweeping smoothly across the static sheet
  const playheadVisible =
    mode !== 'freeplay' &&
    currentBeat >= systemStartBeat - 0.05 &&
    currentBeat <= systemEndBeat + 0.05;
  const playheadX = beatToX(currentBeat);

  // Live heard ghost notes plotted at playhead X (or center in freeplay).
  const ghostX = mode === 'freeplay' ? musicStartX + musicWidth * 0.5 : playheadX;
  const ghostMidis = useMemo(() => {
    if (mode === 'freeplay') {
      return [...liveHeardMidis];
    }
    return wrongHeardMidi !== null ? [wrongHeardMidi] : [];
  }, [liveHeardMidis, mode, wrongHeardMidi]);

  const preferFlats = song.keySignatureFifths < 0;

  return (
    <View style={[styles.sheetCard, compact && styles.sheetCardCompact]}>
      {/* Compact Sheet Header Bar */}
      <View style={[styles.sheetHeader, compact && styles.sheetHeaderCompact]}>
        <View style={styles.sheetTitleGroup}>
          <View style={styles.sheetTitleLine}>
            <Text
              style={[styles.sheetTitle, compact && styles.sheetTitleCompact]}
              numberOfLines={1}
            >
              {mode === 'freeplay' ? 'Free-Play Live Staff' : song.title}
            </Text>
            {compact && mode !== 'freeplay' && !showReviewStamps && (
              <Text style={styles.sheetMetaInline} numberOfLines={1}>
                • {song.keyName} {song.timeSignature[0]}/{song.timeSignature[1]}
              </Text>
            )}
          </View>
          {!compact && (
            <Text style={styles.sheetMeta} numberOfLines={1}>
              {mode === 'freeplay'
                ? 'Play anything on your piano — live polyphonic transcription'
                : `${song.composer}  •  ${song.keyName}  •  ${song.timeSignature[0]}/${song.timeSignature[1]}`}
            </Text>
          )}
        </View>

        {/* Subtle Review Mode Legend Strip when active */}
        {showReviewStamps && mode !== 'freeplay' && (
          <View style={[styles.reviewLegend, compact && styles.reviewLegendCompact]}>
            <View style={styles.legendBadgeWrong}>
              <Text style={styles.legendTextWrong}>
                ✕ Wrong{reviewCounts.wrong > 0 ? ` (${reviewCounts.wrong})` : ''}
              </Text>
            </View>
            <View style={styles.legendBadgeShort}>
              <Text style={styles.legendTextShort}>
                ▲ Short{reviewCounts.short > 0 ? ` (${reviewCounts.short})` : ''}
              </Text>
            </View>
            <View style={styles.legendBadgeLong}>
              <Text style={styles.legendTextLong}>
                ━ Long{reviewCounts.long > 0 ? ` (${reviewCounts.long})` : ''}
              </Text>
            </View>
          </View>
        )}

        {mode !== 'freeplay' && totalSystems > 1 && (
          <View style={styles.systemPager}>
            <Pressable
              onPress={() => onChangeSystem?.(Math.max(0, safeSystemIndex - 1))}
              disabled={safeSystemIndex === 0}
              style={[
                styles.pagerBtn,
                compact && styles.pagerBtnCompact,
                safeSystemIndex === 0 && styles.pagerBtnDisabled,
              ]}
            >
              <Text style={[styles.pagerBtnText, compact && styles.pagerBtnTextCompact]}>
                {compact ? '‹' : '‹ Prev'}
              </Text>
            </Pressable>
            <Text style={[styles.pagerLabel, compact && styles.pagerLabelCompact]}>
              {compact
                ? `${safeSystemIndex + 1}/${totalSystems}`
                : `Page ${safeSystemIndex + 1}/${totalSystems}`}
            </Text>
            <Pressable
              onPress={() => onChangeSystem?.(Math.min(totalSystems - 1, safeSystemIndex + 1))}
              disabled={safeSystemIndex >= totalSystems - 1}
              style={[
                styles.pagerBtn,
                compact && styles.pagerBtnCompact,
                safeSystemIndex >= totalSystems - 1 && styles.pagerBtnDisabled,
              ]}
            >
              <Text style={[styles.pagerBtnText, compact && styles.pagerBtnTextCompact]}>
                {compact ? '›' : 'Next ›'}
              </Text>
            </Pressable>
          </View>
        )}
      </View>

      {/* Static Grand Staff SVG + Moving Playhead (scales cleanly without vertical clipping) */}
      <View
        style={styles.svgStage}
        onLayout={(e) => {
          const w = Math.floor(e.nativeEvent.layout.width);
          const h = Math.floor(e.nativeEvent.layout.height);
          if (
            w > 100 &&
            h > 80 &&
            (Math.abs(w - measuredBox.w) > 2 || Math.abs(h - measuredBox.h) > 2)
          ) {
            setMeasuredBox({ w, h });
          }
        }}
      >
        <View style={StyleSheet.absoluteFill} pointerEvents="none">
          <Svg
            key={`staff-${Math.round(boxW)}x${Math.round(boxH)}`}
            width={boxW}
            height={boxH}
            viewBox={`0 0 ${vbW} ${vbH}`}
            preserveAspectRatio="xMidYMid meet"
          >
          <Defs>
            <LinearGradient id="playheadGrad" x1="0" y1="0" x2="0" y2="1">
              <Stop offset="0" stopColor={isWaitingForInput ? '#0EA5E9' : '#F59E0B'} stopOpacity="0.1" />
              <Stop offset="0.5" stopColor={isWaitingForInput ? '#0284C7' : '#D97706'} stopOpacity="0.92" />
              <Stop offset="1" stopColor={isWaitingForInput ? '#0EA5E9' : '#F59E0B'} stopOpacity="0.1" />
            </LinearGradient>
            <LinearGradient id="playheadGlow" x1="0" y1="0" x2="1" y2="0">
              <Stop offset="0" stopColor={isWaitingForInput ? '#38BDF8' : '#FBBF24'} stopOpacity="0" />
              <Stop offset="0.5" stopColor={isWaitingForInput ? '#38BDF8' : '#FBBF24'} stopOpacity="0.22" />
              <Stop offset="1" stopColor={isWaitingForInput ? '#38BDF8' : '#FBBF24'} stopOpacity="0" />
            </LinearGradient>
          </Defs>

          {/* Warm concert-paper background */}
          <Rect x={0} y={0} width={vbW} height={vbH} fill="#FAF8F3" />

          {/* Highlight looped measure range if active */}
          {loopMeasureRange &&
            Array.from({ length: measuresCount }).map((_, idx) => {
              const absM = systemStartMeasure + idx;
              if (absM < loopMeasureRange[0] || absM > loopMeasureRange[1]) return null;
              const x0 = musicStartX + idx * measureWidth;
              return (
                <Rect
                  key={`loop-bg-${idx}`}
                  x={x0}
                  y={trebleTopY - 22}
                  width={measureWidth}
                  height={bassTopY + STAFF_HEIGHT - trebleTopY + 42}
                  fill="#FEF3C7"
                  opacity={0.55}
                />
              );
            })}

          {/* Grand Staff Left Brace & Vertical Connector */}
          <Line
            x1={leftMargin}
            y1={trebleTopY}
            x2={leftMargin}
            y2={bassTopY + STAFF_HEIGHT}
            stroke="#1E293B"
            strokeWidth={2.5}
          />
          <Path
            d={`M ${leftMargin - 3} ${trebleTopY} C ${leftMargin - 16} ${trebleTopY + 28}, ${leftMargin - 4} ${trebleTopY + 62}, ${leftMargin - 14} ${(trebleTopY + bassTopY + STAFF_HEIGHT) / 2} C ${leftMargin - 4} ${bassTopY - 12}, ${leftMargin - 16} ${bassTopY + 20}, ${leftMargin - 3} ${bassTopY + STAFF_HEIGHT}`}
            fill="none"
            stroke="#1E293B"
            strokeWidth={2.2}
          />

          {/* Treble Staff 5 Lines */}
          {[0, 1, 2, 3, 4].map((i) => (
            <Line
              key={`tr-${i}`}
              x1={leftMargin}
              y1={trebleTopY + i * LINE_SPACING}
              x2={musicEndX}
              y2={trebleTopY + i * LINE_SPACING}
              stroke="#475569"
              strokeWidth={1.1}
            />
          ))}

          {/* Bass Staff 5 Lines */}
          {[0, 1, 2, 3, 4].map((i) => (
            <Line
              key={`bs-${i}`}
              x1={leftMargin}
              y1={bassTopY + i * LINE_SPACING}
              x2={musicEndX}
              y2={bassTopY + i * LINE_SPACING}
              stroke="#475569"
              strokeWidth={1.1}
            />
          ))}

          {/* Treble Clef & Bass Clef Glyphs */}
          <SvgText
            x={leftMargin + 8}
            y={trebleTopY + STAFF_HEIGHT + 3}
            fontSize={58}
            fill="#1E293B"
            fontFamily="serif"
          >
            𝄞
          </SvgText>
          <SvgText
            x={leftMargin + 8}
            y={bassTopY + 34}
            fontSize={42}
            fill="#1E293B"
            fontFamily="serif"
          >
            𝄢
          </SvgText>

          {/* Key Signature Accidentals */}
          {song.keySignatureFifths !== 0 &&
            Array.from({ length: keySigCount }).map((_, idx) => {
              const isSharp = song.keySignatureFifths > 0;
              const sym = isSharp ? '♯' : '♭';
              const trD = isSharp ? TREBLE_SHARP_DIATONIC[idx] : TREBLE_FLAT_DIATONIC[idx];
              const bsD = isSharp ? BASS_SHARP_DIATONIC[idx] : BASS_FLAT_DIATONIC[idx];
              const x = leftMargin + clefWidth + idx * 11;
              return (
                <G key={`ks-${idx}`}>
                  <SvgText
                    x={x}
                    y={diatonicToY(trD, 'treble', yOffset) + 5}
                    fontSize={16}
                    fontWeight="700"
                    fill="#1E293B"
                  >
                    {sym}
                  </SvgText>
                  <SvgText
                    x={x}
                    y={diatonicToY(bsD, 'bass', yOffset) + 5}
                    fontSize={16}
                    fontWeight="700"
                    fill="#1E293B"
                  >
                    {sym}
                  </SvgText>
                </G>
              );
            })}

          {/* Time Signature */}
          {mode !== 'freeplay' && (
            <G>
              {[trebleTopY, bassTopY].map((topY, idx) => (
                <G key={`ts-${idx}`}>
                  <SvgText
                    x={leftMargin + clefWidth + keySigWidth + 6}
                    y={topY + 19}
                    fontSize={20}
                    fontWeight="800"
                    fill="#1E293B"
                    fontFamily="serif"
                  >
                    {song.timeSignature[0]}
                  </SvgText>
                  <SvgText
                    x={leftMargin + clefWidth + keySigWidth + 6}
                    y={topY + 40}
                    fontSize={20}
                    fontWeight="800"
                    fill="#1E293B"
                    fontFamily="serif"
                  >
                    {song.timeSignature[1]}
                  </SvgText>
                </G>
              ))}
            </G>
          )}

          {/* Measure Barlines & Measure Numbers */}
          {Array.from({ length: measuresCount + 1 }).map((_, idx) => {
            const x = musicStartX + idx * measureWidth;
            const isFinalBar =
              idx === measuresCount && safeSystemIndex === totalSystems - 1 && mode !== 'freeplay';
            return (
              <G key={`bar-${idx}`}>
                <Line
                  x1={x}
                  y1={trebleTopY}
                  x2={x}
                  y2={bassTopY + STAFF_HEIGHT}
                  stroke="#334155"
                  strokeWidth={isFinalBar ? 3 : idx === 0 ? 1.2 : 1.4}
                />
                {isFinalBar && (
                  <Line
                    x1={x - 5}
                    y1={trebleTopY}
                    x2={x - 5}
                    y2={bassTopY + STAFF_HEIGHT}
                    stroke="#334155"
                    strokeWidth={1.2}
                  />
                )}
                {idx < measuresCount && mode !== 'freeplay' && (
                  <SvgText
                    x={x + 6}
                    y={trebleTopY - 18}
                    fontSize={11}
                    fontWeight="700"
                    fill="#64748B"
                  >
                    {systemStartMeasure + idx + 1}
                  </SvgText>
                )}
              </G>
            );
          })}

          {/* Subtle Beat Grid Ticks inside each measure */}
          {mode !== 'freeplay' &&
            Array.from({ length: measuresCount }).map((_, mIdx) =>
              Array.from({ length: song.timeSignature[0] }).map((__, bIdx) => {
                if (bIdx === 0) return null;
                const x = beatToX(systemStartBeat + mIdx * bpmMeasure + bIdx);
                return (
                  <Line
                    key={`tick-${mIdx}-${bIdx}`}
                    x1={x}
                    y1={trebleTopY}
                    x2={x}
                    y2={bassTopY + STAFF_HEIGHT}
                    stroke="#CBD5E1"
                    strokeWidth={0.75}
                    strokeDasharray="3,4"
                  />
                );
              }),
            )}

          {/* Moving Vertical Playhead Bar sweeping through the static sheet */}
          {playheadVisible && (
            <G>
              <Rect
                x={playheadX - 18}
                y={trebleTopY - 26}
                width={36}
                height={bassTopY + STAFF_HEIGHT - trebleTopY + 52}
                fill="url(#playheadGlow)"
              />
              <Line
                x1={playheadX}
                y1={trebleTopY - 26}
                x2={playheadX}
                y2={bassTopY + STAFF_HEIGHT + 26}
                stroke="url(#playheadGrad)"
                strokeWidth={isWaitingForInput ? 3.5 : 3}
                strokeLinecap="round"
              />
              <Circle
                cx={playheadX}
                cy={trebleTopY - 26}
                r={4.5}
                fill={isWaitingForInput ? '#0284C7' : '#D97706'}
              />
            </G>
          )}

          {/* Static Sheet Notes (Treble & Bass) + Optional Duration Review Badges */}
          {mode !== 'freeplay' &&
            (() => {
              const chordGroupsMap = new Map<string, SheetNote[]>();
              for (const n of systemNotes) {
                const key = `${n.hand}:${Math.round(n.beat * 100)}`;
                const arr = chordGroupsMap.get(key) ?? [];
                arr.push(n);
                chordGroupsMap.set(key, arr);
              }
              for (const arr of chordGroupsMap.values()) {
                arr.sort((a, b) => a.midi - b.midi);
              }

              return systemNotes.map((note: SheetNote) => {
                const { letter, accidental, diatonic } = parseNoteSpelling(note.name);
                const x = beatToX(note.beat);
                const y = diatonicToY(diatonic, note.hand, yOffset);
                const ledgerYs = getLedgerLineYs(diatonic, note.hand, yOffset);
                const outcome = outcomes[note.id];
                const isTarget = targetNoteIds.has(note.id);
                const fill = noteColorForStatus(outcome?.status, isTarget);

                const chordKey = `${note.hand}:${Math.round(note.beat * 100)}`;
                const chordArr = chordGroupsMap.get(chordKey) ?? [note];
                const chordIdx = chordArr.findIndex((n) => n.id === note.id);
                const chordCount = chordArr.length;
                const chordYs = chordArr.map((n) =>
                  diatonicToY(parseNoteSpelling(n.name).diatonic, n.hand, yOffset),
                );
                const minChordY = Math.min(...chordYs);
                const maxChordY = Math.max(...chordYs);

                const isWhole = note.durationBeats >= 3.75;
                const isHollow = note.durationBeats >= 1.9;
                const isDotted =
                  Math.abs(note.durationBeats - 1.5) < 0.05 ||
                  Math.abs(note.durationBeats - 3.0) < 0.05;
                const isEighth = note.durationBeats <= 0.6;

                const midStaffDiatonic = note.hand === 'treble' ? 34 : 22; // B4 or D3
                const stemUp = diatonic < midStaffDiatonic;
                const stemX = stemUp ? x + 5.8 : x - 5.8;
                const stemEndY = stemUp ? y - 32 : y + 32;
                const accSymbol = accidentalToDisplay(letter, accidental, song.keySignatureFifths);

                const durGrade = showReviewStamps ? outcome?.durationGrade : undefined;
                const showDurBadge =
                  (durGrade === 'too_short' || durGrade === 'too_long') &&
                  durationBadgeAnchorIds.has(note.id);
                const badgeW = 38;
                const badgeH = 12;
                const rawBadgeY =
                  note.hand === 'treble'
                    ? y - (showNoteLabels ? 33 : 22)
                    : y + (showNoteLabels ? 24 : 14);
                const badgeY = Math.max(
                  yOffset + 4,
                  Math.min(yOffset + LOGICAL_HEIGHT - badgeH - 4, rawBadgeY),
                );

                // Avoid collisions between inner chord labels and adjacent noteheads
                const isSideChordLabel =
                  chordCount > 1 &&
                  ((note.hand === 'treble' && chordIdx < chordCount - 1) ||
                    (note.hand === 'bass' && chordIdx > 0));
                const labelX = isSideChordLabel ? x + 13 : x;
                const labelY = isSideChordLabel
                  ? y + 3.5
                  : note.hand === 'treble'
                    ? y - 14
                    : y + 19;
                const labelAnchor = isSideChordLabel ? 'start' : 'middle';

                // Dynamic finger positioning: clear low bass note labels & stack chord fingerings vertically
                const fingerBaseY =
                  note.hand === 'treble'
                    ? Math.min(trebleTopY - 8, minChordY - (showNoteLabels ? 24 : 14))
                    : Math.max(bassTopY + STAFF_HEIGHT + 16, maxChordY + (showNoteLabels ? 31 : 18));
                const fingerY =
                  note.hand === 'treble'
                    ? fingerBaseY - chordIdx * 10
                    : fingerBaseY + (chordCount - 1 - chordIdx) * 10;

                return (
                  <G key={note.id}>
                    {/* Target Wait-Mode Halo */}
                    {isTarget && (
                      <Circle
                        cx={x}
                        cy={y}
                        r={13}
                        fill="#3B82F6"
                        opacity={0.18}
                        stroke="#2563EB"
                        strokeWidth={1.5}
                      />
                    )}

                    {/* Subtle Overlong Sustain-Bleed Tail in Review Mode */}
                    {durGrade === 'too_long' && (
                      <Line
                        x1={x + 8}
                        y1={y}
                        x2={Math.min(musicEndX - 4, x + 28)}
                        y2={y}
                        stroke="#7C3AED"
                        strokeWidth={2.6}
                        strokeDasharray="4,2"
                        strokeLinecap="round"
                        opacity={0.78}
                      />
                    )}

                    {/* Ledger lines */}
                    {ledgerYs.map((ly, idx) => (
                      <Line
                        key={`led-${idx}`}
                        x1={x - 11}
                        y1={ly}
                        x2={x + 11}
                        y2={ly}
                        stroke="#334155"
                        strokeWidth={1.3}
                      />
                    ))}

                    {/* Accidental */}
                    {accSymbol && (
                      <SvgText
                        x={x - 17}
                        y={y + 5}
                        fontSize={16}
                        fontWeight="700"
                        fill={fill}
                      >
                        {accSymbol}
                      </SvgText>
                    )}

                    {/* Notehead */}
                    <Ellipse
                      cx={x}
                      cy={y}
                      rx={6.8}
                      ry={4.9}
                      rotation={isWhole ? 0 : -18}
                      origin={`${x}, ${y}`}
                      fill={isHollow ? '#FAF8F3' : fill}
                      stroke={fill}
                      strokeWidth={isHollow ? 2.1 : 1.2}
                    />

                    {/* Augmentation Dot */}
                    {isDotted && <Circle cx={x + 11.5} cy={y - 1.5} r={2.2} fill={fill} />}

                    {/* Stem & Eighth Flag */}
                    {!isWhole && (
                      <Line
                        x1={stemX}
                        y1={y}
                        x2={stemX}
                        y2={stemEndY}
                        stroke={fill}
                        strokeWidth={1.6}
                      />
                    )}
                    {isEighth && (
                      <Path
                        d={
                          stemUp
                            ? `M ${stemX} ${stemEndY} C ${stemX + 8} ${stemEndY + 5}, ${stemX + 10} ${stemEndY + 13}, ${stemX + 3} ${stemEndY + 18}`
                            : `M ${stemX} ${stemEndY} C ${stemX + 8} ${stemEndY - 5}, ${stemX + 10} ${stemEndY - 13}, ${stemX + 3} ${stemEndY - 18}`
                        }
                        fill="none"
                        stroke={fill}
                        strokeWidth={1.8}
                      />
                    )}

                    {/* Optional Beginner Note Label */}
                    {showNoteLabels && (
                      <SvgText
                        x={labelX}
                        y={labelY}
                        fontSize={9.5}
                        fontWeight="800"
                        fill={isTarget ? '#1D4ED8' : '#475569'}
                        textAnchor={labelAnchor}
                      >
                        {formatPrettyNoteName(note.name.replace(/\d+$/, ''))}
                      </SvgText>
                    )}

                    {/* Optional Fingering Number */}
                    {showFingers && note.finger && (
                      <SvgText
                        x={x}
                        y={fingerY}
                        fontSize={9}
                        fontWeight="700"
                        fill="#94A3B8"
                        textAnchor="middle"
                      >
                        {note.finger}
                      </SvgText>
                    )}

                  {/* Optional Review Mode Duration Badge (SHORT / LONG) */}
                  {showDurBadge && durGrade === 'too_short' && (
                    <G>
                      <Rect
                        x={x - badgeW / 2}
                        y={badgeY}
                        width={badgeW}
                        height={badgeH}
                        rx={3.5}
                        fill="#FEF3C7"
                        stroke="#D97706"
                        strokeWidth={1.1}
                      />
                      <SvgText
                        x={x}
                        y={badgeY + 8.8}
                        fontSize={7.3}
                        fontWeight="900"
                        fill="#92400E"
                        textAnchor="middle"
                      >
                        ▲ SHORT
                      </SvgText>
                    </G>
                  )}
                  {showDurBadge && durGrade === 'too_long' && (
                    <G>
                      <Rect
                        x={x - badgeW / 2}
                        y={badgeY}
                        width={badgeW}
                        height={badgeH}
                        rx={3.5}
                        fill="#EDE9FE"
                        stroke="#7C3AED"
                        strokeWidth={1.1}
                      />
                      <SvgText
                        x={x}
                        y={badgeY + 8.8}
                        fontSize={7.3}
                        fontWeight="900"
                        fill="#5B21B6"
                        textAnchor="middle"
                      >
                        ━ LONG
                      </SvgText>
                    </G>
                  )}
                </G>
              );
            });
            })()}

          {/* Optional End-of-Run Wrong-Note Review Stamps (crisp rose hollow ring + ✕ + label) */}
          {visibleWrongStamps.map((stamp) => {
            const x = Math.min(musicEndX - 18, beatToX(stamp.beat) + stamp.xOffset);
            const rawY = diatonicToY(stamp.diatonic, stamp.hand, yOffset);
            const y = Math.max(
              yOffset + 14,
              Math.min(yOffset + LOGICAL_HEIGHT - 14, rawY),
            );
            const ledgerYs = getLedgerLineYs(stamp.diatonic, stamp.hand, yOffset).filter(
              (ly) => ly >= yOffset + 6 && ly <= yOffset + LOGICAL_HEIGHT - 6,
            );
            const labelText = stamp.count > 1 ? `${stamp.name}×${stamp.count}` : stamp.name;
            const pillW = Math.max(24, labelText.length * 5.6 + 8);
            const placeLeft = x + 12 + pillW > musicEndX;
            const pillX = placeLeft
              ? x - (stamp.accidental !== '' ? 22 : 12) - pillW
              : x + 10;

            return (
              <G key={`wrong-stamp-${stamp.key}`}>
                {ledgerYs.map((ly, idx) => (
                  <Line
                    key={`wled-${idx}`}
                    x1={x - 11}
                    y1={ly}
                    x2={x + 11}
                    y2={ly}
                    stroke="#E11D48"
                    strokeWidth={1.3}
                  />
                ))}
                {stamp.accidental !== '' && (
                  <SvgText
                    x={x - 17}
                    y={y + 5}
                    fontSize={15}
                    fontWeight="800"
                    fill="#E11D48"
                  >
                    {stamp.accidental === '#' ? '♯' : '♭'}
                  </SvgText>
                )}
                {/* Soft rose halo + hollow red-ring notehead */}
                <Circle cx={x} cy={y} r={10.5} fill="#FFE4E6" opacity={0.78} />
                <Ellipse
                  cx={x}
                  cy={y}
                  rx={7}
                  ry={5.2}
                  rotation={-15}
                  origin={`${x}, ${y}`}
                  fill="#FFF1F2"
                  stroke="#E11D48"
                  strokeWidth={2}
                />
                {/* Crisp ✕ mark */}
                <Line
                  x1={x - 4.2}
                  y1={y - 4.2}
                  x2={x + 4.2}
                  y2={y + 4.2}
                  stroke="#BE123C"
                  strokeWidth={2}
                  strokeLinecap="round"
                />
                <Line
                  x1={x + 4.2}
                  y1={y - 4.2}
                  x2={x - 4.2}
                  y2={y + 4.2}
                  stroke="#BE123C"
                  strokeWidth={2}
                  strokeLinecap="round"
                />
                {/* Compact high-contrast pitch label pill */}
                <Rect
                  x={pillX}
                  y={y - 6.5}
                  width={pillW}
                  height={13}
                  rx={3.5}
                  fill="#FFF1F2"
                  stroke="#FB7185"
                  strokeWidth={1}
                />
                <SvgText
                  x={pillX + pillW / 2}
                  y={y + 3}
                  fontSize={8.5}
                  fontWeight="900"
                  fill="#BE123C"
                  textAnchor="middle"
                >
                  {labelText}
                </SvgText>
              </G>
            );
          })}

          {/* Live Heard Ghost Notes from Acoustic Piano / MIDI */}
          {ghostMidis.map((midi) => {
            const name = midiToName(midi, preferFlats);
            const { accidental, diatonic } = parseNoteSpelling(name);
            const hand: StaffHand = midi >= 60 ? 'treble' : 'bass';
            const y = diatonicToY(diatonic, hand, yOffset);
            const ledgerYs = getLedgerLineYs(diatonic, hand, yOffset);
            const isWrong = wrongHeardMidi === midi;
            const ghostColor = isWrong ? '#F43F5E' : '#0EA5E9';

            return (
              <G key={`ghost-${midi}`} opacity={0.9}>
                {ledgerYs.map((ly, idx) => (
                  <Line
                    key={`gled-${idx}`}
                    x1={ghostX - 11}
                    y1={ly}
                    x2={ghostX + 11}
                    y2={ly}
                    stroke={ghostColor}
                    strokeWidth={1.3}
                  />
                ))}
                {accidental !== '' && (
                  <SvgText
                    x={ghostX - 17}
                    y={y + 5}
                    fontSize={16}
                    fontWeight="800"
                    fill={ghostColor}
                  >
                    {accidental === '#' ? '♯' : '♭'}
                  </SvgText>
                )}
                <Circle cx={ghostX} cy={y} r={11} fill={ghostColor} opacity={0.22} />
                <Ellipse
                  cx={ghostX}
                  cy={y}
                  rx={6.8}
                  ry={4.8}
                  rotation={-18}
                  origin={`${ghostX}, ${y}`}
                  fill={ghostColor}
                />
                <SvgText
                  x={ghostX + 14}
                  y={y + 4}
                  fontSize={10.5}
                  fontWeight="800"
                  fill={ghostColor}
                >
                  {formatPrettyNoteName(name)}
                </SvgText>
              </G>
            );
          })}
          </Svg>
        </View>

        {/* Transparent Tappable Measure Hotspots (jump directly to any bar!) */}
        {mode !== 'freeplay' && onSelectMeasure && (
          <View style={styles.measureHitRow} pointerEvents="box-none">
            {Array.from({ length: measuresCount }).map((_, idx) => {
              const absMeasure = systemStartMeasure + idx;
              const left = (musicStartX + idx * measureWidth) * scale;
              const w = measureWidth * scale;
              return (
                <Pressable
                  key={`m-hit-${idx}`}
                  onPress={() => onSelectMeasure(absMeasure)}
                  style={[styles.measureHitBtn, { left, width: w }]}
                  accessibilityLabel={`Jump to measure ${absMeasure + 1}`}
                />
              );
            })}
          </View>
        )}
      </View>
    </View>
  );
});

const styles = StyleSheet.create({
  sheetCard: {
    flex: 1,
    minHeight: 0,
    width: '100%',
    backgroundColor: '#FAF8F3',
    borderRadius: 16,
    overflow: 'hidden',
    borderWidth: 1,
    borderColor: '#E2DCCB',
    shadowColor: '#000',
    shadowOpacity: 0.25,
    shadowRadius: 12,
    shadowOffset: { width: 0, height: 4 },
    elevation: 5,
  },
  sheetCardCompact: {
    borderRadius: 12,
  },
  sheetHeader: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: 14,
    paddingVertical: 7,
    backgroundColor: '#F3EFE4',
    borderBottomWidth: 1,
    borderBottomColor: '#E5DFCE',
    gap: 8,
  },
  sheetHeaderCompact: {
    paddingHorizontal: 10,
    paddingVertical: 4,
  },
  sheetTitleGroup: {
    flex: 1,
    minWidth: 0,
  },
  sheetTitleLine: {
    flexDirection: 'row',
    alignItems: 'baseline',
    gap: 6,
  },
  sheetTitle: {
    color: '#181C24',
    fontSize: 15.5,
    fontWeight: '800',
    letterSpacing: -0.2,
    flexShrink: 1,
  },
  sheetTitleCompact: {
    fontSize: 13,
  },
  sheetMetaInline: {
    color: '#64748B',
    fontSize: 11,
    fontWeight: '600',
  },
  sheetMeta: {
    color: '#64748B',
    fontSize: 11.5,
    fontWeight: '600',
    marginTop: 1,
  },
  reviewLegend: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 5,
  },
  reviewLegendCompact: {
    gap: 4,
  },
  legendBadgeWrong: {
    backgroundColor: '#FFE4E6',
    borderWidth: 1,
    borderColor: '#FB7185',
    paddingHorizontal: 6,
    paddingVertical: 2,
    borderRadius: 999,
  },
  legendTextWrong: {
    color: '#BE123C',
    fontSize: 10,
    fontWeight: '800',
  },
  legendBadgeShort: {
    backgroundColor: '#FEF3C7',
    borderWidth: 1,
    borderColor: '#F59E0B',
    paddingHorizontal: 6,
    paddingVertical: 2,
    borderRadius: 999,
  },
  legendTextShort: {
    color: '#92400E',
    fontSize: 10,
    fontWeight: '800',
  },
  legendBadgeLong: {
    backgroundColor: '#EDE9FE',
    borderWidth: 1,
    borderColor: '#8B5CF6',
    paddingHorizontal: 6,
    paddingVertical: 2,
    borderRadius: 999,
  },
  legendTextLong: {
    color: '#5B21B6',
    fontSize: 10,
    fontWeight: '800',
  },
  systemPager: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
  },
  pagerBtn: {
    backgroundColor: '#1E293B',
    paddingHorizontal: 10,
    paddingVertical: 4,
    borderRadius: 8,
  },
  pagerBtnCompact: {
    paddingHorizontal: 8,
    paddingVertical: 2,
    borderRadius: 6,
  },
  pagerBtnDisabled: {
    opacity: 0.35,
  },
  pagerBtnText: {
    color: '#F8FAFC',
    fontSize: 12,
    fontWeight: '700',
  },
  pagerBtnTextCompact: {
    fontSize: 13,
    fontWeight: '800',
  },
  pagerLabel: {
    color: '#334155',
    fontSize: 12,
    fontWeight: '700',
  },
  pagerLabelCompact: {
    fontSize: 11,
  },
  svgStage: {
    flex: 1,
    width: '100%',
    minHeight: 110,
    overflow: 'hidden',
    backgroundColor: '#FAF8F3',
  },
  measureHitRow: {
    position: 'absolute',
    top: 0,
    left: 0,
    right: 0,
    height: 44,
  },
  measureHitBtn: {
    position: 'absolute',
    top: 0,
    height: 44,
  },
});
