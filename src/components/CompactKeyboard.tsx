import React, { useMemo } from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';
import { isBlackKey, midiToName } from '../dsp/musicTheory';
export { computeKeyboardLaneGeometry } from '../modes/keyboardGeometry';
export type { KeyboardLane } from '../modes/keyboardGeometry';

export interface CompactKeyboardProps {
  startMidi?: number; // default 41 (F2)
  endMidi?: number; // default 84 (C6)
  activeMidis: Set<number>;
  activeConfidences?: Record<number, number>;
  targetMidis: Set<number>;
  /** Keys coming up next (1-2 beats ahead in Flow / Highway mode) shown as a soft preview tint */
  upcomingMidis?: Set<number>;
  /** Optional hand coloring for target keys (e.g. Note Highway cyan RH / violet-amber LH) */
  leftHandTargetMidis?: Set<number>;
  wrongMidi: number | null;
  onPressKey: (midi: number) => void;
  onReleaseKey?: (midi: number) => void;
  height?: number;
}

export const CompactKeyboard: React.FC<CompactKeyboardProps> = React.memo(({
  startMidi = 41, // F2
  endMidi = 84, // C6
  activeMidis,
  activeConfidences,
  targetMidis,
  upcomingMidis,
  leftHandTargetMidis,
  wrongMidi,
  onPressKey,
  onReleaseKey,
  height = 84,
}) => {
  const { whiteKeys, blackKeys } = useMemo(() => {
    const whites: Array<{ midi: number; name: string; index: number }> = [];
    const blacks: Array<{ midi: number; name: string; whiteIndexBefore: number }> = [];

    for (let m = startMidi; m <= endMidi; m++) {
      if (isBlackKey(m)) {
        blacks.push({
          midi: m,
          name: midiToName(m),
          whiteIndexBefore: whites.length,
        });
      } else {
        whites.push({
          midi: m,
          name: midiToName(m),
          index: whites.length,
        });
      }
    }
    return { whiteKeys: whites, blackKeys: blacks };
  }, [startMidi, endMidi]);

  const whiteCount = whiteKeys.length;
  const whitePct = 100 / Math.max(1, whiteCount);
  const isTall = height >= 100;

  return (
    <View style={[styles.container, { height }]}>
      <View style={styles.whiteRow}>
        {whiteKeys.map((k) => {
          const isActive = activeMidis.has(k.midi);
          const isTarget = targetMidis.has(k.midi);
          const isUpcoming = !isTarget && Boolean(upcomingMidis?.has(k.midi));
          const isLeftTarget = isTarget && Boolean(leftHandTargetMidis?.has(k.midi));
          const isWrong = wrongMidi === k.midi;
          const isMiddleC = k.midi === 60;
          const conf = Math.max(0.45, Math.min(1, activeConfidences?.[k.midi] ?? 0.92));
          const showLabel =
            isActive || isWrong || isTarget || isUpcoming || isMiddleC || k.name.startsWith('C');

          let bg = '#F8FAFC';
          if (isWrong) bg = '#FDA4AF';
          else if (isActive && isTarget) bg = conf >= 0.72 ? '#34D399' : '#6EE7B7';
          else if (isActive) bg = conf >= 0.72 ? '#38BDF8' : '#7DD3FC';
          else if (isLeftTarget) bg = '#FDE68A';
          else if (isTarget) bg = '#BFDBFE';
          else if (isUpcoming) bg = '#E0F2FE';

          return (
            <Pressable
              key={k.midi}
              onPressIn={() => onPressKey(k.midi)}
              onPressOut={() => onReleaseKey?.(k.midi)}
              style={[styles.whiteKey, { backgroundColor: bg, paddingBottom: isTall ? 8 : 4 }]}
            >
              {isTarget && (
                <View
                  style={[
                    styles.targetDot,
                    isTall && styles.targetDotTall,
                    isLeftTarget && { backgroundColor: '#D97706' },
                  ]}
                />
              )}
              {isUpcoming && !isActive && (
                <View style={[styles.upcomingDot, isTall && styles.upcomingDotTall]} />
              )}
              {showLabel && (
                <Text
                  numberOfLines={1}
                  style={[
                    styles.keyLabel,
                    isTall && styles.keyLabelTall,
                    isMiddleC && styles.middleCLabel,
                    isTarget && !isActive && styles.targetKeyLabel,
                    isUpcoming && !isActive && styles.upcomingKeyLabel,
                    (isActive || isWrong) && styles.activeWhiteKeyLabel,
                  ]}
                >
                  {k.name}
                </Text>
              )}
            </Pressable>
          );
        })}
      </View>

      {/* Black keys positioned accurately on boundaries with crisp active/target pitch labels */}
      {blackKeys.map((k) => {
        const isActive = activeMidis.has(k.midi);
        const isTarget = targetMidis.has(k.midi);
        const isUpcoming = !isTarget && Boolean(upcomingMidis?.has(k.midi));
        const isLeftTarget = isTarget && Boolean(leftHandTargetMidis?.has(k.midi));
        const isWrong = wrongMidi === k.midi;
        const conf = Math.max(0.45, Math.min(1, activeConfidences?.[k.midi] ?? 0.92));
        const showBlackLabel = isActive || isWrong || isTarget || isUpcoming;
        const prettyBlackName = k.name.replace('#', '♯');

        let bg = '#1E293B';
        if (isWrong) bg = '#E11D48';
        else if (isActive && isTarget) bg = conf >= 0.72 ? '#059669' : '#10B981';
        else if (isActive) bg = conf >= 0.72 ? '#0284C7' : '#0EA5E9';
        else if (isLeftTarget) bg = '#D97706';
        else if (isTarget) bg = '#2563EB';
        else if (isUpcoming) bg = '#1E40AF';

        const leftPct = k.whiteIndexBefore * whitePct - whitePct * 0.32;
        return (
          <Pressable
            key={k.midi}
            onPressIn={() => onPressKey(k.midi)}
            onPressOut={() => onReleaseKey?.(k.midi)}
            style={[
              styles.blackKey,
              {
                left: `${leftPct}%`,
                width: `${whitePct * 0.64}%`,
                height: height * 0.6,
                backgroundColor: bg,
              },
            ]}
          >
            {showBlackLabel && (
              <Text
                numberOfLines={1}
                style={[styles.blackKeyLabel, isTall && styles.blackKeyLabelTall]}
              >
                {prettyBlackName}
              </Text>
            )}
          </Pressable>
        );
      })}
    </View>
  );
});

const styles = StyleSheet.create({
  container: {
    width: '100%',
    position: 'relative',
    backgroundColor: '#0F172A',
    borderRadius: 10,
    overflow: 'hidden',
    borderWidth: 1,
    borderColor: '#334155',
  },
  whiteRow: {
    flex: 1,
    flexDirection: 'row',
  },
  whiteKey: {
    flex: 1,
    height: '100%',
    borderRightWidth: 1,
    borderRightColor: '#CBD5E1',
    justifyContent: 'flex-end',
    alignItems: 'center',
    paddingBottom: 4,
  },
  blackKey: {
    position: 'absolute',
    top: 0,
    zIndex: 10,
    borderBottomLeftRadius: 5,
    borderBottomRightRadius: 5,
    borderWidth: 1,
    borderColor: '#0F172A',
    justifyContent: 'flex-end',
    alignItems: 'center',
    paddingBottom: 5,
  },
  targetDot: {
    width: 7,
    height: 7,
    borderRadius: 4,
    backgroundColor: '#2563EB',
    marginBottom: 4,
  },
  targetDotTall: {
    width: 9,
    height: 9,
    borderRadius: 5,
    marginBottom: 6,
  },
  upcomingDot: {
    width: 6,
    height: 6,
    borderRadius: 3,
    backgroundColor: '#38BDF8',
    opacity: 0.78,
    marginBottom: 4,
  },
  upcomingDotTall: {
    width: 8,
    height: 8,
    borderRadius: 4,
    marginBottom: 6,
  },
  keyLabel: {
    fontSize: 9,
    fontWeight: '700',
    color: '#64748B',
  },
  keyLabelTall: {
    fontSize: 11,
  },
  middleCLabel: {
    color: '#D97706',
    fontWeight: '900',
  },
  targetKeyLabel: {
    color: '#1E3A8A',
    fontWeight: '900',
  },
  upcomingKeyLabel: {
    color: '#0369A1',
    fontWeight: '800',
  },
  activeWhiteKeyLabel: {
    color: '#0F172A',
    fontWeight: '900',
  },
  blackKeyLabel: {
    fontSize: 8,
    fontWeight: '900',
    color: '#F8FAFC',
  },
  blackKeyLabelTall: {
    fontSize: 9.5,
  },
});
