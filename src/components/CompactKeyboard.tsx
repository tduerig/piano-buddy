import React, { useCallback, useEffect, useMemo, useRef } from 'react';
import {
  GestureResponderEvent,
  LayoutChangeEvent,
  Platform,
  StyleSheet,
  Text,
  View,
} from 'react-native';
import { isBlackKey, midiToName } from '../dsp/musicTheory';
import { NoteColorMode, getNoteColorStyle } from '../theme/noteColors';
import {
  BLACK_KEY_HEIGHT_RATIO,
  MultiTouchKeyTracker,
  PointerKeyTarget,
  computeKeyboardLaneGeometry,
  hitTestKeyboardMidi,
} from '../modes/keyboardGeometry';
export {
  BLACK_KEY_HEIGHT_RATIO,
  MultiTouchKeyTracker,
  computeKeyboardLaneGeometry,
  hitTestKeyboardMidi,
} from '../modes/keyboardGeometry';
export type { KeyboardLane, PointerKeyTarget } from '../modes/keyboardGeometry';

export interface CompactKeyboardProps {
  startMidi?: number; // default 40 (E2)
  endMidi?: number; // default 84 (C6)
  activeMidis: Set<number>;
  activeConfidences?: Record<number, number>;
  targetMidis: Set<number>;
  /** Keys coming up next (1-2 beats ahead in Flow / Highway mode) shown as a soft preview tint */
  upcomingMidis?: Set<number>;
  /** Optional hand coloring for target keys (e.g. Hand Colors cyan RH / amber LH) */
  leftHandTargetMidis?: Set<number>;
  /** Synchronized global note color palette ('qmg' | 'hands' | 'classic') */
  noteColorMode?: NoteColorMode;
  wrongMidi: number | null;
  onPressKey: (midi: number) => void;
  onReleaseKey?: (midi: number) => void;
  height?: number;
}

export const CompactKeyboard: React.FC<CompactKeyboardProps> = React.memo(({
  startMidi = 40, // E2
  endMidi = 84, // C6
  activeMidis,
  activeConfidences,
  targetMidis,
  upcomingMidis,
  leftHandTargetMidis,
  noteColorMode = 'classic',
  wrongMidi,
  onPressKey,
  onReleaseKey,
  height = 84,
}) => {
  const { whiteKeys, blackKeys, laneGeometry } = useMemo(() => {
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
    return {
      whiteKeys: whites,
      blackKeys: blacks,
      laneGeometry: computeKeyboardLaneGeometry(startMidi, endMidi),
    };
  }, [startMidi, endMidi]);

  const layoutRef = useRef<{ width: number; height: number }>({ width: 0, height });
  const trackerRef = useRef<MultiTouchKeyTracker>(new MultiTouchKeyTracker());
  const webPointersRef = useRef<Map<string, number | null>>(new Map());
  const onPressKeyRef = useRef(onPressKey);
  const onReleaseKeyRef = useRef(onReleaseKey);
  onPressKeyRef.current = onPressKey;
  onReleaseKeyRef.current = onReleaseKey;

  const emitTransition = useCallback((pressed: number[], released: number[]) => {
    for (let i = 0; i < released.length; i++) {
      onReleaseKeyRef.current?.(released[i]);
    }
    for (let i = 0; i < pressed.length; i++) {
      onPressKeyRef.current(pressed[i]);
    }
  }, []);

  const releaseAllKeys = useCallback(() => {
    webPointersRef.current.clear();
    const released = trackerRef.current.releaseAll();
    if (released.length > 0) {
      emitTransition([], released);
    }
  }, [emitTransition]);

  // Release any held touch keys cleanly on unmount or range change
  useEffect(() => {
    return () => {
      const released = trackerRef.current.releaseAll();
      for (let i = 0; i < released.length; i++) {
        onReleaseKeyRef.current?.(released[i]);
      }
    };
  }, [startMidi, endMidi]);

  const handleLayout = useCallback((e: LayoutChangeEvent) => {
    const { width, height: h } = e.nativeEvent.layout;
    layoutRef.current = { width, height: h };
  }, []);

  // Native iOS / Android multi-touch responder:
  // Because all child key views have pointerEvents="none", the outer container owns every touch
  // simultaneously, giving exact local (locationX, locationY) for up to 10 fingers + smooth glissando.
  const syncNativeTouches = useCallback(
    (e: GestureResponderEvent, excludeChanged: boolean) => {
      const { width, height: h } = layoutRef.current;
      const effHeight = h > 0 ? h : height;
      const nativeEvent = e.nativeEvent;
      const touches = nativeEvent.touches ?? [];
      const excludedIds = new Set<string>();
      if (excludeChanged && Array.isArray(nativeEvent.changedTouches)) {
        for (let i = 0; i < nativeEvent.changedTouches.length; i++) {
          excludedIds.add(String(nativeEvent.changedTouches[i].identifier));
        }
      }

      const activePointers: PointerKeyTarget[] = [];
      for (let i = 0; i < touches.length; i++) {
        const t = touches[i];
        const id = String(t.identifier);
        if (excludeChanged && excludedIds.has(id)) continue;
        const midi = hitTestKeyboardMidi(
          t.locationX,
          t.locationY,
          width,
          effHeight,
          startMidi,
          endMidi,
          laneGeometry,
        );
        activePointers.push({ id, midi });
      }

      const { pressed, released } = trackerRef.current.syncPointers(activePointers);
      emitTransition(pressed, released);
    },
    [emitTransition, endMidi, height, laneGeometry, startMidi],
  );

  const handleResponderGrant = useCallback(
    (e: GestureResponderEvent) => syncNativeTouches(e, false),
    [syncNativeTouches],
  );
  const handleResponderMove = useCallback(
    (e: GestureResponderEvent) => syncNativeTouches(e, false),
    [syncNativeTouches],
  );
  const handleResponderRelease = useCallback(
    (e: GestureResponderEvent) => syncNativeTouches(e, true),
    [syncNativeTouches],
  );

  // Web Pointer Events multi-touch & mouse glissando support (zero overlap with native responder)
  const syncWebPointers = useCallback(() => {
    const activePointers: PointerKeyTarget[] = [];
    webPointersRef.current.forEach((midi, id) => {
      activePointers.push({ id, midi });
    });
    const { pressed, released } = trackerRef.current.syncPointers(activePointers);
    emitTransition(pressed, released);
  }, [emitTransition]);

  const hitTestWebPointer = useCallback(
    (e: any): number | null => {
      const target = e.currentTarget as HTMLElement | null;
      if (!target || typeof target.getBoundingClientRect !== 'function') return null;
      const rect = target.getBoundingClientRect();
      return hitTestKeyboardMidi(
        e.clientX - rect.left,
        e.clientY - rect.top,
        rect.width,
        rect.height,
        startMidi,
        endMidi,
        laneGeometry,
      );
    },
    [endMidi, laneGeometry, startMidi],
  );

  const webPointerProps = useMemo(() => {
    if (Platform.OS !== 'web') return {};
    return {
      onPointerDown: (e: any) => {
        if (e.pointerType === 'mouse' && e.button !== 0) return;
        const pid = String(e.pointerId ?? 'mouse');
        try {
          e.currentTarget?.setPointerCapture?.(e.pointerId);
        } catch {
          // Ignore synthetic events without active pointer capture
        }
        webPointersRef.current.set(pid, hitTestWebPointer(e));
        syncWebPointers();
      },
      onPointerMove: (e: any) => {
        const pid = String(e.pointerId ?? 'mouse');
        if (!webPointersRef.current.has(pid)) return;
        webPointersRef.current.set(pid, hitTestWebPointer(e));
        syncWebPointers();
      },
      onPointerUp: (e: any) => {
        const pid = String(e.pointerId ?? 'mouse');
        if (!webPointersRef.current.has(pid)) return;
        webPointersRef.current.delete(pid);
        syncWebPointers();
      },
      onPointerCancel: (e: any) => {
        const pid = String(e.pointerId ?? 'mouse');
        if (!webPointersRef.current.has(pid)) return;
        webPointersRef.current.delete(pid);
        syncWebPointers();
      },
      onLostPointerCapture: (e: any) => {
        const pid = String(e.pointerId ?? 'mouse');
        if (!webPointersRef.current.has(pid)) return;
        webPointersRef.current.delete(pid);
        syncWebPointers();
      },
    };
  }, [hitTestWebPointer, syncWebPointers]);

  const nativeResponderProps =
    Platform.OS === 'web'
      ? {}
      : {
          onStartShouldSetResponder: () => true,
          onMoveShouldSetResponder: () => true,
          onResponderTerminationRequest: () => false,
          onResponderGrant: handleResponderGrant,
          onResponderMove: handleResponderMove,
          onResponderRelease: handleResponderRelease,
          onResponderTerminate: releaseAllKeys,
        };

  const whiteCount = whiteKeys.length;
  const whitePct = 100 / Math.max(1, whiteCount);
  const isTall = height >= 100;
  const isQmg = noteColorMode === 'qmg';

  return (
    <View
      onLayout={handleLayout}
      {...nativeResponderProps}
      {...(webPointerProps as any)}
      style={[
        styles.container,
        { height },
        Platform.OS === 'web' && ({ touchAction: 'none', userSelect: 'none' } as any),
      ]}
    >
      <View style={styles.whiteRow} pointerEvents="none">
        {whiteKeys.map((k) => {
          const isActive = activeMidis.has(k.midi);
          const isTarget = targetMidis.has(k.midi);
          const isUpcoming = !isTarget && Boolean(upcomingMidis?.has(k.midi));
          const isLeftTarget = isTarget && Boolean(leftHandTargetMidis?.has(k.midi));
          const isWrong = wrongMidi === k.midi;
          const isMiddleC = k.midi === 60;
          const conf = Math.max(0.45, Math.min(1, activeConfidences?.[k.midi] ?? 0.92));
          const handForKey: 'treble' | 'bass' = isLeftTarget || k.midi < 60 ? 'bass' : 'treble';
          const pal = getNoteColorStyle(k.midi, handForKey, noteColorMode, 'light');
          const showLabel =
            isActive || isWrong || isTarget || isUpcoming || isMiddleC || k.name.startsWith('C');

          let bg = '#F8FAFC';
          if (isWrong) bg = '#FDA4AF';
          else if (isActive && isTarget) bg = conf >= 0.72 ? '#34D399' : '#6EE7B7';
          else if (isActive) bg = isQmg ? pal.fill : conf >= 0.72 ? '#38BDF8' : '#7DD3FC';
          else if (isTarget) bg = isQmg ? pal.softKeyBg : isLeftTarget ? '#FDE68A' : '#BFDBFE';
          else if (isUpcoming) bg = isQmg ? pal.softKeyBg : '#E0F2FE';

          const targetDotColor = isQmg ? pal.fill : isLeftTarget ? '#D97706' : '#2563EB';
          const activeLabelColor = isActive && !isTarget && isQmg ? pal.onFillText : '#0F172A';

          return (
            <View
              key={k.midi}
              pointerEvents="none"
              style={[
                styles.whiteKey,
                {
                  backgroundColor: bg,
                  paddingBottom: isTall ? 8 : 4,
                  borderBottomWidth: isQmg ? 4 : 0,
                  borderBottomColor: isQmg ? pal.fill : 'transparent',
                },
              ]}
            >
              {isTarget && (
                <View
                  style={[
                    styles.targetDot,
                    isTall && styles.targetDotTall,
                    { backgroundColor: targetDotColor },
                  ]}
                />
              )}
              {isUpcoming && !isActive && (
                <View
                  style={[
                    styles.upcomingDot,
                    isTall && styles.upcomingDotTall,
                    isQmg && { backgroundColor: pal.fill, opacity: 0.6 },
                  ]}
                />
              )}
              {showLabel && (
                <Text
                  numberOfLines={1}
                  style={[
                    styles.keyLabel,
                    isTall && styles.keyLabelTall,
                    isMiddleC && !isQmg && styles.middleCLabel,
                    isQmg && !isActive && !isWrong && { color: pal.fill, fontWeight: '900' },
                    isTarget && !isActive && !isQmg && styles.targetKeyLabel,
                    isUpcoming && !isActive && !isQmg && styles.upcomingKeyLabel,
                    (isActive || isWrong) && [styles.activeWhiteKeyLabel, { color: activeLabelColor }],
                  ]}
                >
                  {k.name}
                </Text>
              )}
            </View>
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
        const handForKey: 'treble' | 'bass' = isLeftTarget || k.midi < 60 ? 'bass' : 'treble';
        const pal = getNoteColorStyle(k.midi, handForKey, noteColorMode, 'dark');
        const showBlackLabel = isActive || isWrong || isTarget || isUpcoming;
        const prettyBlackName = k.name.replace('#', '♯');

        let bg = '#1E293B';
        let borderCol = '#0F172A';
        if (isWrong) bg = '#E11D48';
        else if (isActive && isTarget) bg = conf >= 0.72 ? '#059669' : '#10B981';
        else if (isActive) {
          bg = isQmg ? pal.fill : conf >= 0.72 ? '#0284C7' : '#0EA5E9';
          if (isQmg) borderCol = pal.border;
        } else if (isTarget) {
          bg = isQmg ? '#455A64' : isLeftTarget ? '#D97706' : '#2563EB';
          if (isQmg) borderCol = pal.border;
        } else if (isUpcoming) {
          bg = isQmg ? '#37474F' : '#1E40AF';
          if (isQmg) borderCol = pal.border;
        }

        const leftPct = k.whiteIndexBefore * whitePct - whitePct * 0.32;
        return (
          <View
            key={k.midi}
            pointerEvents="none"
            style={[
              styles.blackKey,
              {
                left: `${leftPct}%`,
                width: `${whitePct * 0.64}%`,
                height: height * BLACK_KEY_HEIGHT_RATIO,
                backgroundColor: bg,
                borderColor: borderCol,
                borderWidth: isQmg && (isTarget || isActive) ? 1.8 : 1,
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
          </View>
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
