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
  beatsPerMeasure,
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
  showNoteLabels: boolean;
  showFingers: boolean;
  loopMeasureRange: [number, number] | null;
  onSelectMeasure?: (measureIdx: number) => void;
  onChangeSystem?: (nextSys: number) => void;
  width: number;
  height?: number;
}

const LINE_SPACING = 11; // px between staff lines
const STEP_PX = LINE_SPACING / 2; // 5.5px per diatonic step
const TREBLE_TOP_Y = 58; // F5 line
const BASS_TOP_Y = 176; // A3 line
const STAFF_HEIGHT = LINE_SPACING * 4; // 44px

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
  const m = /^([A-G])([#b]?)(-?\d+)$/.exec(name.trim());
  if (!m) return { letter: 'C', accidental: '', octave: 4, diatonic: 28 };
  const letter = m[1];
  const accidental = m[2];
  const octave = parseInt(m[3], 10);
  return {
    letter,
    accidental,
    octave,
    diatonic: octave * 7 + LETTER_TO_DIATONIC[letter],
  };
}

/**
 * Returns exact SVG Y coordinate for a diatonic pitch index on Treble or Bass staff.
 * Treble top line = F5 (diatonic 38), Bass top line = A3 (diatonic 26).
 */
function diatonicToY(diatonic: number, hand: StaffHand): number {
  const topLineDiatonic = hand === 'treble' ? 5 * 7 + 3 : 3 * 7 + 5; // F5=38, A3=26
  const topY = hand === 'treble' ? TREBLE_TOP_Y : BASS_TOP_Y;
  return topY + (topLineDiatonic - diatonic) * STEP_PX;
}

function getLedgerLineYs(diatonic: number, hand: StaffHand): number[] {
  const topD = hand === 'treble' ? 38 : 26; // F5 or A3
  const botD = topD - 8; // E4=30 or G2=18
  const ys: number[] = [];
  if (diatonic < botD) {
    for (let d = botD - 2; d >= diatonic; d -= 2) {
      ys.push(diatonicToY(d, hand));
    }
  } else if (diatonic > topD) {
    for (let d = topD + 2; d <= diatonic; d += 2) {
      ys.push(diatonicToY(d, hand));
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

export const GrandStaffView: React.FC<GrandStaffViewProps> = ({
  song,
  currentBeat,
  systemIndex,
  mode,
  isWaitingForInput = false,
  outcomes,
  targetNoteIds,
  liveHeardMidis,
  wrongHeardMidi,
  showNoteLabels,
  showFingers,
  loopMeasureRange,
  onSelectMeasure,
  onChangeSystem,
  width,
  height = 300,
}) => {
  const [measuredWidth, setMeasuredWidth] = React.useState<number>(0);
  const svgWidth = Math.max(320, measuredWidth > 100 ? measuredWidth : width);
  const svgHeight = Math.max(265, height);
  const bpmMeasure = beatsPerMeasure(song);
  const measuresCount = song.measuresPerSystem;
  const totalSystems = totalSystemsForSong(song);
  const systemStartMeasure = systemIndex * measuresCount;
  const systemStartBeat = systemStartMeasure * bpmMeasure;
  const systemBeats = measuresCount * bpmMeasure;
  const systemEndBeat = systemStartBeat + systemBeats;

  const keySigCount = Math.abs(song.keySignatureFifths);
  const leftMargin = 24;
  const clefWidth = 42;
  const keySigWidth = keySigCount * 11 + (keySigCount > 0 ? 6 : 0);
  const timeSigWidth = 26;
  const musicStartX = leftMargin + clefWidth + keySigWidth + timeSigWidth + 10;
  const musicEndX = svgWidth - 22;
  const musicWidth = Math.max(120, musicEndX - musicStartX);
  const measureWidth = musicWidth / measuresCount;

  // Map a beat within the active static system to X coordinate (with crisp left/right bar padding)
  const beatToX = (beat: number): number => {
    const localBeat = Math.max(0, Math.min(systemBeats, beat - systemStartBeat));
    const measureIdx = Math.min(measuresCount - 1, Math.floor(localBeat / bpmMeasure));
    const beatInMeasure = localBeat - measureIdx * bpmMeasure;
    const barLeft = musicStartX + measureIdx * measureWidth;
    const innerPadLeft = 18;
    const innerPadRight = 14;
    const usable = Math.max(20, measureWidth - innerPadLeft - innerPadRight);
    return barLeft + innerPadLeft + (beatInMeasure / bpmMeasure) * usable;
  };

  const systemNotes = useMemo(() => {
    return song.notes.filter(
      (n) => n.beat >= systemStartBeat - 0.01 && n.beat < systemEndBeat - 0.01,
    );
  }, [song.notes, systemStartBeat, systemEndBeat]);

  // Playhead X position sweeping smoothly across the static sheet
  const playheadVisible =
    mode !== 'freeplay' &&
    currentBeat >= systemStartBeat - 0.05 &&
    currentBeat <= systemEndBeat + 0.05;
  const playheadX = beatToX(currentBeat);

  // Live heard ghost notes plotted at playhead X (or center in freeplay).
  // In Wait/Flow modes, printed notes already highlight emerald green on hit and live keys light on
  // the bottom keyboard — plotting every lingering sustain note on top of the sheet clutters reading,
  // so only plot genuine wrong-note hints on the staff during Wait/Flow while plotting all notes in Free Play.
  const ghostX = mode === 'freeplay' ? musicStartX + musicWidth * 0.5 : playheadX;
  const ghostMidis = useMemo(() => {
    if (mode === 'freeplay') {
      return [...liveHeardMidis];
    }
    return wrongHeardMidi !== null ? [wrongHeardMidi] : [];
  }, [liveHeardMidis, mode, wrongHeardMidi]);

  const preferFlats = song.keySignatureFifths < 0;

  return (
    <View style={styles.sheetCard}>
      {/* Compact Sheet Header Bar */}
      <View style={styles.sheetHeader}>
        <View style={styles.sheetTitleGroup}>
          <Text style={styles.sheetTitle} numberOfLines={1}>
            {mode === 'freeplay' ? 'Free-Play Live Staff' : song.title}
          </Text>
          <Text style={styles.sheetMeta}>
            {mode === 'freeplay'
              ? 'Play anything on your piano — live polyphonic transcription'
              : `${song.composer}  •  ${song.keyName}  •  ${song.timeSignature[0]}/${song.timeSignature[1]}`}
          </Text>
        </View>

        {mode !== 'freeplay' && totalSystems > 1 && (
          <View style={styles.systemPager}>
            <Pressable
              onPress={() => onChangeSystem?.(Math.max(0, systemIndex - 1))}
              disabled={systemIndex === 0}
              style={[styles.pagerBtn, systemIndex === 0 && styles.pagerBtnDisabled]}
            >
              <Text style={styles.pagerBtnText}>‹ Prev</Text>
            </Pressable>
            <Text style={styles.pagerLabel}>
              Page {systemIndex + 1}/{totalSystems}
            </Text>
            <Pressable
              onPress={() => onChangeSystem?.(Math.min(totalSystems - 1, systemIndex + 1))}
              disabled={systemIndex >= totalSystems - 1}
              style={[
                styles.pagerBtn,
                systemIndex >= totalSystems - 1 && styles.pagerBtnDisabled,
              ]}
            >
              <Text style={styles.pagerBtnText}>Next ›</Text>
            </Pressable>
          </View>
        )}
      </View>

      {/* Static Grand Staff SVG + Moving Playhead */}
      <View
        style={{ width: '100%', height: svgHeight }}
        onLayout={(e) => {
          const w = Math.floor(e.nativeEvent.layout.width);
          if (w > 100 && Math.abs(w - measuredWidth) > 2) {
            setMeasuredWidth(w);
          }
        }}
      >
        <Svg
          key={`staff-${svgWidth}`}
          width={svgWidth}
          height={svgHeight}
          viewBox={`0 0 ${svgWidth} ${svgHeight}`}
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

          {/* Subtle paper background */}
          <Rect x={0} y={0} width={svgWidth} height={svgHeight} fill="#FAF8F3" />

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
                  y={TREBLE_TOP_Y - 22}
                  width={measureWidth}
                  height={BASS_TOP_Y + STAFF_HEIGHT - TREBLE_TOP_Y + 42}
                  fill="#FEF3C7"
                  opacity={0.55}
                />
              );
            })}

          {/* Grand Staff Left Brace & Vertical Connector */}
          <Line
            x1={leftMargin}
            y1={TREBLE_TOP_Y}
            x2={leftMargin}
            y2={BASS_TOP_Y + STAFF_HEIGHT}
            stroke="#1E293B"
            strokeWidth={2.5}
          />
          <Path
            d={`M ${leftMargin - 3} ${TREBLE_TOP_Y} C ${leftMargin - 16} ${TREBLE_TOP_Y + 28}, ${leftMargin - 4} ${TREBLE_TOP_Y + 62}, ${leftMargin - 14} ${(TREBLE_TOP_Y + BASS_TOP_Y + STAFF_HEIGHT) / 2} C ${leftMargin - 4} ${BASS_TOP_Y - 12}, ${leftMargin - 16} ${BASS_TOP_Y + 20}, ${leftMargin - 3} ${BASS_TOP_Y + STAFF_HEIGHT}`}
            fill="none"
            stroke="#1E293B"
            strokeWidth={2.2}
          />

          {/* Treble Staff 5 Lines */}
          {[0, 1, 2, 3, 4].map((i) => (
            <Line
              key={`tr-${i}`}
              x1={leftMargin}
              y1={TREBLE_TOP_Y + i * LINE_SPACING}
              x2={musicEndX}
              y2={TREBLE_TOP_Y + i * LINE_SPACING}
              stroke="#475569"
              strokeWidth={1.1}
            />
          ))}

          {/* Bass Staff 5 Lines */}
          {[0, 1, 2, 3, 4].map((i) => (
            <Line
              key={`bs-${i}`}
              x1={leftMargin}
              y1={BASS_TOP_Y + i * LINE_SPACING}
              x2={musicEndX}
              y2={BASS_TOP_Y + i * LINE_SPACING}
              stroke="#475569"
              strokeWidth={1.1}
            />
          ))}

          {/* Treble Clef & Bass Clef Glyphs */}
          <SvgText
            x={leftMargin + 8}
            y={TREBLE_TOP_Y + STAFF_HEIGHT + 3}
            fontSize={58}
            fill="#1E293B"
            fontFamily="serif"
          >
            𝄞
          </SvgText>
          <SvgText
            x={leftMargin + 8}
            y={BASS_TOP_Y + 34}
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
                    y={diatonicToY(trD, 'treble') + 5}
                    fontSize={16}
                    fontWeight="700"
                    fill="#1E293B"
                  >
                    {sym}
                  </SvgText>
                  <SvgText
                    x={x}
                    y={diatonicToY(bsD, 'bass') + 5}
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
              {[TREBLE_TOP_Y, BASS_TOP_Y].map((topY, idx) => (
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
              idx === measuresCount && systemIndex === totalSystems - 1 && mode !== 'freeplay';
            return (
              <G key={`bar-${idx}`}>
                <Line
                  x1={x}
                  y1={TREBLE_TOP_Y}
                  x2={x}
                  y2={BASS_TOP_Y + STAFF_HEIGHT}
                  stroke="#334155"
                  strokeWidth={isFinalBar ? 3 : idx === 0 ? 1.2 : 1.4}
                />
                {isFinalBar && (
                  <Line
                    x1={x - 5}
                    y1={TREBLE_TOP_Y}
                    x2={x - 5}
                    y2={BASS_TOP_Y + STAFF_HEIGHT}
                    stroke="#334155"
                    strokeWidth={1.2}
                  />
                )}
                {idx < measuresCount && mode !== 'freeplay' && (
                  <SvgText
                    x={x + 6}
                    y={TREBLE_TOP_Y - 16}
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
                    y1={TREBLE_TOP_Y}
                    x2={x}
                    y2={BASS_TOP_Y + STAFF_HEIGHT}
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
                y={TREBLE_TOP_Y - 26}
                width={36}
                height={BASS_TOP_Y + STAFF_HEIGHT - TREBLE_TOP_Y + 52}
                fill="url(#playheadGlow)"
              />
              <Line
                x1={playheadX}
                y1={TREBLE_TOP_Y - 26}
                x2={playheadX}
                y2={BASS_TOP_Y + STAFF_HEIGHT + 26}
                stroke="url(#playheadGrad)"
                strokeWidth={isWaitingForInput ? 3.5 : 3}
                strokeLinecap="round"
              />
              <Circle
                cx={playheadX}
                cy={TREBLE_TOP_Y - 26}
                r={4.5}
                fill={isWaitingForInput ? '#0284C7' : '#D97706'}
              />
            </G>
          )}

          {/* Static Sheet Notes (Treble & Bass) */}
          {mode !== 'freeplay' &&
            systemNotes.map((note: SheetNote) => {
              const { letter, accidental, diatonic } = parseNoteSpelling(note.name);
              const x = beatToX(note.beat);
              const y = diatonicToY(diatonic, note.hand);
              const ledgerYs = getLedgerLineYs(diatonic, note.hand);
              const outcome = outcomes[note.id];
              const isTarget = targetNoteIds.has(note.id);
              const fill = noteColorForStatus(outcome?.status, isTarget);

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
                      x={x}
                      y={note.hand === 'treble' ? y - 14 : y + 20}
                      fontSize={9.5}
                      fontWeight="800"
                      fill={isTarget ? '#1D4ED8' : '#475569'}
                      textAnchor="middle"
                    >
                      {note.name.replace(/\d+$/, '')}
                    </SvgText>
                  )}

                  {/* Optional Fingering Number */}
                  {showFingers && note.finger && (
                    <SvgText
                      x={x}
                      y={note.hand === 'treble' ? TREBLE_TOP_Y - 6 : BASS_TOP_Y + STAFF_HEIGHT + 16}
                      fontSize={9}
                      fontWeight="700"
                      fill="#94A3B8"
                      textAnchor="middle"
                    >
                      {note.finger}
                    </SvgText>
                  )}
                </G>
              );
            })}

          {/* Live Heard Ghost Notes from Acoustic Piano / MIDI */}
          {ghostMidis.map((midi) => {
            const name = midiToName(midi, preferFlats);
            const { accidental, diatonic } = parseNoteSpelling(name);
            const hand: StaffHand = midi >= 60 ? 'treble' : 'bass';
            const y = diatonicToY(diatonic, hand);
            const ledgerYs = getLedgerLineYs(diatonic, hand);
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
                  {name}
                </SvgText>
              </G>
            );
          })}
        </Svg>

        {/* Transparent Tappable Measure Hotspots (jump directly to any bar!) */}
        {mode !== 'freeplay' && onSelectMeasure && (
          <View style={styles.measureHitRow} pointerEvents="box-none">
            {Array.from({ length: measuresCount }).map((_, idx) => {
              const absMeasure = systemStartMeasure + idx;
              const left = musicStartX + idx * measureWidth;
              return (
                <Pressable
                  key={`m-hit-${idx}`}
                  onPress={() => onSelectMeasure(absMeasure)}
                  style={[styles.measureHitBtn, { left, width: measureWidth }]}
                  accessibilityLabel={`Jump to measure ${absMeasure + 1}`}
                />
              );
            })}
          </View>
        )}
      </View>
    </View>
  );
};

const styles = StyleSheet.create({
  sheetCard: {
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
  sheetHeader: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: 16,
    paddingVertical: 8,
    backgroundColor: '#F3EFE4',
    borderBottomWidth: 1,
    borderBottomColor: '#E5DFCE',
  },
  sheetTitleGroup: {
    flex: 1,
    marginRight: 12,
  },
  sheetTitle: {
    color: '#181C24',
    fontSize: 16,
    fontWeight: '800',
    letterSpacing: -0.2,
  },
  sheetMeta: {
    color: '#64748B',
    fontSize: 11.5,
    fontWeight: '600',
    marginTop: 1,
  },
  systemPager: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
  },
  pagerBtn: {
    backgroundColor: '#1E293B',
    paddingHorizontal: 10,
    paddingVertical: 4,
    borderRadius: 8,
  },
  pagerBtnDisabled: {
    opacity: 0.35,
  },
  pagerBtnText: {
    color: '#F8FAFC',
    fontSize: 12,
    fontWeight: '700',
  },
  pagerLabel: {
    color: '#334155',
    fontSize: 12,
    fontWeight: '700',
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
