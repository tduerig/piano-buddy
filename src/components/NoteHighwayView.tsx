import React, { useMemo, useState } from 'react';
import { StyleSheet, Text, View } from 'react-native';
import { computeKeyboardLaneGeometry } from '../modes/keyboardGeometry';
import {
  NoteOutcome,
  PracticeMode,
  beatsPerMeasure,
  comboMultiplierForStreak,
} from '../engine/practiceEngine';
import { SheetSong } from '../songs/types';
import {
  NoteColorMode,
  QMG_NATURAL_COLORS_DARK,
  getNoteColorStyle,
} from '../theme/noteColors';

export interface NoteHighwayViewProps {
  song: SheetSong;
  currentBeat: number;
  mode: PracticeMode;
  isPlaying: boolean;
  isWaitingForInput: boolean;
  outcomes: Record<string, NoteOutcome>;
  targetNoteIds: Set<string>;
  retryNoteIds?: Set<string>;
  activeMidis: Set<number>;
  wrongMidi: number | null;
  combo: number;
  score: number;
  showNoteLabels: boolean;
  showFingers: boolean;
  /** Synchronized global note color palette ('qmg' | 'hands' | 'classic') */
  noteColorMode?: NoteColorMode;
  startMidi?: number;
  endMidi?: number;
  /** Beats visible ahead above the Hit Line (default 4.5 beats = 1 full measure + pickup) */
  lookAheadBeats?: number;
  /** Optional subtle last judgment flash text */
  lastFeedback?: string;
}

const HIT_LINE_BOTTOM_PX = 16;

const QMG_LEGEND_ITEMS: ReadonlyArray<{ label: string; color: string }> = [
  { label: 'C', color: QMG_NATURAL_COLORS_DARK[0] },
  { label: 'D', color: QMG_NATURAL_COLORS_DARK[2] },
  { label: 'E', color: QMG_NATURAL_COLORS_DARK[4] },
  { label: 'F', color: QMG_NATURAL_COLORS_DARK[5] },
  { label: 'G', color: QMG_NATURAL_COLORS_DARK[7] },
  { label: 'A', color: QMG_NATURAL_COLORS_DARK[9] },
  { label: 'B', color: QMG_NATURAL_COLORS_DARK[11] },
];

function prettyShortName(name: string, includeOctave: boolean): string {
  const pretty = name.replace('#', '♯').replace('b', '♭');
  return includeOctave ? pretty : pretty.replace(/\d+$/, '');
}

/**
 * Beat Saber / Rock Band / Synthesia-style Falling-Notes Highway.
 * Aligns 1-to-1 vertically with every white & black key of CompactKeyboard directly below it.
 * Uses pure native Views (no heavy SVG redraws) for buttery 60fps performance on iPad & Android.
 */
export const NoteHighwayView: React.FC<NoteHighwayViewProps> = React.memo(({
  song,
  currentBeat,
  mode,
  isPlaying,
  isWaitingForInput,
  outcomes,
  targetNoteIds,
  retryNoteIds,
  activeMidis,
  wrongMidi,
  combo,
  score,
  showNoteLabels,
  showFingers,
  noteColorMode = 'classic',
  startMidi = 40,
  endMidi = 84,
  lookAheadBeats = 4.5,
  lastFeedback,
}) => {
  const [box, setBox] = useState<{ w: number; h: number }>({ w: 680, h: 260 });

  const { lanes, laneByMidi } = useMemo(
    () => computeKeyboardLaneGeometry(startMidi, endMidi),
    [startMidi, endMidi],
  );

  const stageH = Math.max(120, box.h);
  const stageW = Math.max(300, box.w);
  const hitLineY = stageH - HIT_LINE_BOTTOM_PX;
  const pxPerBeat = (hitLineY - 10) / Math.max(1.5, lookAheadBeats);
  const bpmMeasure = beatsPerMeasure(song);
  const isWide = stageW >= 620;

  // Horizontal beat & measure grid lines scrolling smoothly downward toward Hit Line
  const gridLines = useMemo(() => {
    const firstBeat = Math.max(0, Math.floor(currentBeat));
    const lastBeat = Math.ceil(currentBeat + lookAheadBeats + 0.5);
    const lines: Array<{ beat: number; y: number; isMeasure: boolean; measureNum: number }> = [];
    for (let b = firstBeat; b <= lastBeat; b++) {
      const y = hitLineY - (b - currentBeat) * pxPerBeat;
      if (y < -2 || y > hitLineY + 2) continue;
      const isMeasure = bpmMeasure > 0 && b % bpmMeasure === 0;
      const measureNum = bpmMeasure > 0 ? Math.floor(b / bpmMeasure) + 1 : b + 1;
      lines.push({ beat: b, y, isMeasure, measureNum });
    }
    return lines;
  }, [bpmMeasure, currentBeat, hitLineY, lookAheadBeats, pxPerBeat]);

  // Visible falling note bars within the look-ahead window
  const visibleNotes = useMemo(() => {
    const minBeat = currentBeat - 0.85;
    const maxBeat = currentBeat + lookAheadBeats + 0.65;
    return song.notes.filter((n) => n.beat + n.durationBeats >= minBeat && n.beat <= maxBeat);
  }, [currentBeat, lookAheadBeats, song.notes]);

  const multiplier = comboMultiplierForStreak(combo);

  return (
    <View
      style={styles.highwayRoot}
      onLayout={(e) => {
        const w = Math.floor(e.nativeEvent.layout.width);
        const h = Math.floor(e.nativeEvent.layout.height);
        if (w > 80 && h > 60 && (Math.abs(w - box.w) > 2 || Math.abs(h - box.h) > 2)) {
          setBox({ w, h });
        }
      }}
    >
      {/* Background Key Lane Guides (recessed black-key channels + C-octave rails) */}
      <View style={StyleSheet.absoluteFill} pointerEvents="none">
        {lanes.map((lane) => {
          const isOctaveC = lane.midi % 12 === 0;
          const isMiddleC = lane.midi === 60;
          if (!lane.isBlack && !isOctaveC) return null;
          return (
            <View
              key={`lane-bg-${lane.midi}`}
              style={[
                styles.laneGuide,
                {
                  left: `${lane.leftPct}%`,
                  width: `${lane.widthPct}%`,
                  backgroundColor: lane.isBlack
                    ? 'rgba(2, 6, 23, 0.44)'
                    : 'transparent',
                  borderLeftWidth: isOctaveC ? (isMiddleC ? 1.5 : 1) : 0,
                  borderLeftColor: isMiddleC
                    ? 'rgba(251, 191, 36, 0.34)'
                    : 'rgba(148, 163, 184, 0.16)',
                },
              ]}
            />
          );
        })}

        {/* Active Live Key Press Neon Beams shooting up from pressed keys */}
        {lanes.map((lane) => {
          const isActive = activeMidis.has(lane.midi);
          const isWrong = wrongMidi === lane.midi;
          if (!isActive && !isWrong) return null;
          const isHitTarget = visibleNotes.some(
            (n) => n.midi === lane.midi && targetNoteIds.has(n.id),
          );
          const pal = getNoteColorStyle(
            lane.midi,
            lane.midi >= 60 ? 'treble' : 'bass',
            noteColorMode,
            'dark',
          );
          const beamColor = isWrong
            ? 'rgba(244, 63, 94, 0.34)'
            : isHitTarget
              ? 'rgba(16, 185, 129, 0.36)'
              : noteColorMode === 'qmg'
                ? `${pal.fill}44`
                : 'rgba(56, 189, 248, 0.24)';
          const capColor = isWrong
            ? '#FB7185'
            : isHitTarget
              ? '#34D399'
              : noteColorMode === 'qmg'
                ? pal.fill
                : '#38BDF8';
          return (
            <View
              key={`beam-${lane.midi}`}
              style={[
                styles.activeBeam,
                {
                  left: `${lane.leftPct}%`,
                  width: `${lane.widthPct}%`,
                  backgroundColor: beamColor,
                  borderBottomColor: capColor,
                },
              ]}
            />
          );
        })}

        {/* Scrolling Beat & Measure Grid Lines */}
        {gridLines.map((gl) => (
          <View
            key={`grid-${gl.beat}`}
            style={[
              styles.gridLine,
              {
                top: gl.y,
                height: gl.isMeasure ? 1.5 : 1,
                backgroundColor: gl.isMeasure
                  ? 'rgba(148, 163, 184, 0.34)'
                  : 'rgba(148, 163, 184, 0.12)',
              },
            ]}
          >
            {gl.isMeasure && (
              <Text style={styles.measureTag}>M{gl.measureNum}</Text>
            )}
          </View>
        ))}

        {/* Falling Arcade Note Blocks (color-synced with Top Grand Staff & Virtual Keyboard!) */}
        {visibleNotes.map((note) => {
          const lane = laneByMidi.get(note.midi);
          if (!lane) return null;

          const headY = hitLineY - (note.beat - currentBeat) * pxPerBeat;
          const rawHeight = Math.max(26, note.durationBeats * pxPerBeat - 4);
          const topY = headY - rawHeight;

          // Clip offscreen notes cleanly
          if (headY < -8 || topY > stageH + 8) return null;

          const outcome = outcomes[note.id];
          const isHit = outcome?.status === 'hit' || outcome?.status === 'early_late';
          const isMissed = outcome?.status === 'missed';
          const isTarget = targetNoteIds.has(note.id);
          const isRetry = Boolean(retryNoteIds?.has(note.id));

          const pal = getNoteColorStyle(note.midi, note.hand, noteColorMode, 'dark');
          let bodyBg = pal.fill;
          let borderCol = pal.border;
          let textColor = pal.onFillText;
          let blockOpacity = 1;

          if (isHit) {
            bodyBg = '#10B981';
            borderCol = '#A7F3D0';
            textColor = '#FFFFFF';
          } else if (isMissed) {
            bodyBg = '#BE123C';
            borderCol = '#FDA4AF';
            textColor = '#FFFFFF';
            blockOpacity = 0.42;
          } else if (isRetry) {
            bodyBg = '#F97316';
            borderCol = '#FED7AA';
            textColor = '#FFFFFF';
          } else if (isTarget) {
            borderCol = '#FFFFFF';
          }

          // Slightly inset white-key blocks so adjacent semitones never visually collide
          const insetPct = lane.isBlack ? 0 : Math.min(0.22, lane.widthPct * 0.06);
          const leftPct = lane.leftPct + insetPct;
          const widthPct = Math.max(1.2, lane.widthPct - insetPct * 2);
          const label = prettyShortName(note.name, isWide && !lane.isBlack);
          const showFingerHere = showFingers && Boolean(note.finger) && rawHeight >= 46;

          return (
            <View
              key={note.id}
              style={[
                styles.noteBlock,
                {
                  left: `${leftPct}%`,
                  width: `${widthPct}%`,
                  top: topY,
                  height: rawHeight,
                  backgroundColor: bodyBg,
                  borderColor: borderCol,
                  borderWidth: isTarget ? 2.6 : lane.isBlack && noteColorMode === 'qmg' ? 2.0 : 1.4,
                  opacity: blockOpacity,
                  zIndex: lane.isBlack ? 14 : 10,
                },
                isTarget && styles.noteBlockTargetGlow,
                isHit && styles.noteBlockHitGlow,
              ]}
            >
              {/* Glossy top neon edge */}
              <View
                style={[
                  styles.noteTopHighlight,
                  { backgroundColor: isHit ? '#D1FAE5' : borderCol },
                ]}
              />

              {/* Leading-edge note letter & optional finger badge */}
              <View style={styles.noteContent}>
                {showFingerHere && (
                  <View style={styles.fingerBubble}>
                    <Text style={styles.fingerText}>{note.finger}</Text>
                  </View>
                )}
                {showNoteLabels && (
                  <Text
                    numberOfLines={1}
                    adjustsFontSizeToFit
                    minimumFontScale={0.7}
                    style={[
                      styles.noteLabel,
                      lane.isBlack && styles.noteLabelBlack,
                      { color: textColor },
                    ]}
                  >
                    {label}
                  </Text>
                )}
              </View>
            </View>
          );
        })}

        {/* Glowing Hit-Line Receptor Bar docked directly above the piano keys */}
        <View
          style={[
            styles.hitLine,
            {
              top: hitLineY - 2,
              backgroundColor: isWaitingForInput ? '#38BDF8' : '#FBBF24',
              shadowColor: isWaitingForInput ? '#38BDF8' : '#F59E0B',
            },
          ]}
        />

        {/* Target Receptor Pulses on the Hit Line for every currently expected key */}
        {lanes.map((lane) => {
          const isTargetLane = visibleNotes.some(
            (n) => n.midi === lane.midi && targetNoteIds.has(n.id),
          );
          if (!isTargetLane) return null;
          const isHitNow = activeMidis.has(lane.midi);
          const pal = getNoteColorStyle(
            lane.midi,
            lane.midi >= 60 ? 'treble' : 'bass',
            noteColorMode,
            'dark',
          );
          return (
            <View
              key={`receptor-${lane.midi}`}
              style={[
                styles.receptorGlow,
                {
                  left: `${lane.leftPct}%`,
                  width: `${lane.widthPct}%`,
                  top: hitLineY - 7,
                  backgroundColor: isHitNow ? '#34D399' : '#FFFFFF',
                  borderColor: isHitNow ? '#10B981' : noteColorMode === 'qmg' ? pal.fill : '#38BDF8',
                },
              ]}
            />
          );
        })}
      </View>

      {/* Lightweight Top-Corner Arcade HUD Overlay (non-blocking) */}
      <View style={styles.arcadeOverlay} pointerEvents="none">
        <View style={styles.handLegendRow}>
          {noteColorMode === 'qmg' ? (
            <View style={styles.legendChip}>
              {QMG_LEGEND_ITEMS.map((item) => (
                <View key={item.label} style={{ flexDirection: 'row', alignItems: 'center', gap: 2 }}>
                  <View style={[styles.legendDot, { backgroundColor: item.color }]} />
                  <Text style={styles.legendChipText}>{item.label}</Text>
                </View>
              ))}
            </View>
          ) : noteColorMode === 'hands' ? (
            <>
              <View style={styles.legendChip}>
                <View style={[styles.legendDot, { backgroundColor: '#0EA5E9' }]} />
                <Text style={styles.legendChipText}>RH</Text>
              </View>
              <View style={styles.legendChip}>
                <View style={[styles.legendDot, { backgroundColor: '#F59E0B' }]} />
                <Text style={styles.legendChipText}>LH</Text>
              </View>
            </>
          ) : (
            <View style={styles.legendChip}>
              <View style={[styles.legendDot, { backgroundColor: '#94A3B8' }]} />
              <Text style={styles.legendChipText}>Classic</Text>
            </View>
          )}
          {isWaitingForInput && mode === 'wait' && isPlaying && (
            <View style={styles.waitBadge}>
              <Text style={styles.waitBadgeText}>PLAY HIGHLIGHTED KEYS</Text>
            </View>
          )}
        </View>

        <View style={styles.arcadeRightHud}>
          {combo >= 2 && (
            <View style={[styles.comboBadge, multiplier >= 3 && styles.comboBadgeHot]}>
              <Text style={styles.comboBadgeText}>
                🔥 {combo}
                {multiplier > 1 ? ` · ${multiplier}×` : ''}
              </Text>
            </View>
          )}
          {score > 0 && (
            <View style={styles.scoreBadge}>
              <Text style={styles.scoreBadgeText}>{score.toLocaleString()}</Text>
            </View>
          )}
        </View>
      </View>

      {/* Subtle Floating Feedback Callout (PERFECT / MISS / CATCH-UP) */}
      {Boolean(lastFeedback) && isPlaying && (
        <View style={styles.feedbackWrap} pointerEvents="none">
          <View style={styles.feedbackPill}>
            <Text style={styles.feedbackText} numberOfLines={1}>
              {lastFeedback}
            </Text>
          </View>
        </View>
      )}
    </View>
  );
});

const styles = StyleSheet.create({
  highwayRoot: {
    flex: 1,
    minHeight: 150,
    width: '100%',
    backgroundColor: '#060C1A',
    borderRadius: 12,
    borderWidth: 1,
    borderColor: '#1E293B',
    overflow: 'hidden',
    position: 'relative',
  },
  laneGuide: {
    position: 'absolute',
    top: 0,
    bottom: 0,
  },
  activeBeam: {
    position: 'absolute',
    top: 0,
    bottom: HIT_LINE_BOTTOM_PX,
    borderBottomWidth: 3,
    zIndex: 5,
  },
  gridLine: {
    position: 'absolute',
    left: 0,
    right: 0,
    zIndex: 3,
  },
  measureTag: {
    position: 'absolute',
    left: 6,
    top: -13,
    color: 'rgba(148, 163, 184, 0.72)',
    fontSize: 9.5,
    fontWeight: '800',
  },
  noteBlock: {
    position: 'absolute',
    borderRadius: 8,
    overflow: 'hidden',
    justifyContent: 'flex-end',
    alignItems: 'center',
    paddingBottom: 3,
  },
  noteBlockTargetGlow: {
    shadowColor: '#38BDF8',
    shadowOpacity: 0.9,
    shadowRadius: 8,
    shadowOffset: { width: 0, height: 0 },
    elevation: 8,
  },
  noteBlockHitGlow: {
    shadowColor: '#10B981',
    shadowOpacity: 0.85,
    shadowRadius: 8,
    shadowOffset: { width: 0, height: 0 },
    elevation: 6,
  },
  noteTopHighlight: {
    position: 'absolute',
    top: 0,
    left: 0,
    right: 0,
    height: 3,
    opacity: 0.85,
  },
  noteContent: {
    alignItems: 'center',
    justifyContent: 'flex-end',
    gap: 2,
    paddingHorizontal: 1,
  },
  fingerBubble: {
    width: 15,
    height: 15,
    borderRadius: 8,
    backgroundColor: 'rgba(15, 23, 42, 0.55)',
    alignItems: 'center',
    justifyContent: 'center',
  },
  fingerText: {
    color: '#F8FAFC',
    fontSize: 9,
    fontWeight: '900',
  },
  noteLabel: {
    fontSize: 11.5,
    fontWeight: '900',
    letterSpacing: -0.3,
    textShadowColor: 'rgba(2, 6, 23, 0.75)',
    textShadowOffset: { width: 0, height: 1 },
    textShadowRadius: 2,
  },
  noteLabelBlack: {
    fontSize: 9.5,
  },
  hitLine: {
    position: 'absolute',
    left: 0,
    right: 0,
    height: 4,
    zIndex: 20,
    shadowOpacity: 0.9,
    shadowRadius: 8,
    shadowOffset: { width: 0, height: 0 },
  },
  receptorGlow: {
    position: 'absolute',
    height: 14,
    borderRadius: 7,
    borderWidth: 2,
    zIndex: 25,
    opacity: 0.92,
  },
  arcadeOverlay: {
    position: 'absolute',
    top: 8,
    left: 10,
    right: 10,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    zIndex: 30,
  },
  handLegendRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
  },
  legendChip: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 4,
    backgroundColor: 'rgba(15, 23, 42, 0.78)',
    borderWidth: 1,
    borderColor: '#334155',
    paddingHorizontal: 7,
    paddingVertical: 3,
    borderRadius: 999,
  },
  legendDot: {
    width: 7,
    height: 7,
    borderRadius: 4,
  },
  legendChipText: {
    color: '#E2E8F0',
    fontSize: 10,
    fontWeight: '800',
  },
  waitBadge: {
    backgroundColor: 'rgba(14, 165, 233, 0.22)',
    borderWidth: 1,
    borderColor: '#38BDF8',
    paddingHorizontal: 9,
    paddingVertical: 3,
    borderRadius: 999,
  },
  waitBadgeText: {
    color: '#BAE6FD',
    fontSize: 10,
    fontWeight: '900',
    letterSpacing: 0.3,
  },
  arcadeRightHud: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
  },
  comboBadge: {
    backgroundColor: 'rgba(245, 158, 11, 0.24)',
    borderWidth: 1,
    borderColor: '#F59E0B',
    paddingHorizontal: 9,
    paddingVertical: 3,
    borderRadius: 999,
  },
  comboBadgeHot: {
    backgroundColor: 'rgba(236, 72, 153, 0.28)',
    borderColor: '#F472B6',
  },
  comboBadgeText: {
    color: '#FEF3C7',
    fontSize: 11,
    fontWeight: '900',
  },
  scoreBadge: {
    backgroundColor: 'rgba(15, 23, 42, 0.82)',
    borderWidth: 1,
    borderColor: '#334155',
    paddingHorizontal: 9,
    paddingVertical: 3,
    borderRadius: 999,
  },
  scoreBadgeText: {
    color: '#F8FAFC',
    fontSize: 11,
    fontWeight: '900',
  },
  feedbackWrap: {
    position: 'absolute',
    bottom: HIT_LINE_BOTTOM_PX + 14,
    left: 0,
    right: 0,
    alignItems: 'center',
    zIndex: 35,
  },
  feedbackPill: {
    backgroundColor: 'rgba(15, 23, 42, 0.82)',
    borderWidth: 1,
    borderColor: 'rgba(125, 211, 252, 0.45)',
    paddingHorizontal: 12,
    paddingVertical: 4,
    borderRadius: 999,
  },
  feedbackText: {
    color: '#E0F2FE',
    fontSize: 11.5,
    fontWeight: '800',
  },
});
