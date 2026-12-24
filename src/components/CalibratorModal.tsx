import React, { useEffect, useRef, useState } from 'react';
import {
  Modal,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  View,
  useWindowDimensions,
} from 'react-native';
import { midiToName } from '../dsp/musicTheory';
import { EchoGuardLevel } from '../dsp/polyphonicDetector';
import {
  AudioCalibrationSettings,
  AudioTelemetry,
  InputSourceMode,
  TelemetryListener,
  useAudioTelemetry,
} from '../audio/useAudioInput';

interface CalibratorModalProps {
  visible: boolean;
  onClose: () => void;
  sourceMode: InputSourceMode;
  micStatus: string;
  micError: string | null;
  sampleRate: number;
  getTelemetry: () => AudioTelemetry;
  subscribeTelemetry: (listener: TelemetryListener) => () => void;
  inputGain: number;
  echoGuard: EchoGuardLevel;
  activeMidis: number[];
  onStartMic: () => Promise<void>;
  onSetInputGain: (gain: number) => void;
  onSetEchoGuard: (level: EchoGuardLevel) => void;
  onApplyCalibration: (settings: Partial<AudioCalibrationSettings>) => void;
  onResetCalibration: () => void;
}

type CalPhase = 'idle' | 'floor' | 'notes' | 'done' | 'no_signal';

const GAIN_PRESETS = [0.5, 1, 2, 3, 5, 8, 12] as const;

export const CalibratorModal: React.FC<CalibratorModalProps> = ({
  visible,
  onClose,
  sourceMode,
  micStatus,
  micError,
  sampleRate,
  getTelemetry,
  subscribeTelemetry,
  inputGain,
  echoGuard,
  activeMidis,
  onStartMic,
  onSetInputGain,
  onSetEchoGuard,
  onApplyCalibration,
  onResetCalibration,
}) => {
  const { height: winHeight } = useWindowDimensions();
  const isCompact = winHeight < 470;

  // Live 30fps telemetry subscription active ONLY while CalibratorModal is open
  const telemetry = useAudioTelemetry(getTelemetry, subscribeTelemetry, visible);
  const { rmsDb, rawRmsDb, rawPeak, chunksReceived, estimatedA4Hz } = telemetry;

  const [phase, setPhase] = useState<CalPhase>('idle');
  const [countdownSec, setCountdownSec] = useState<number>(0);
  const [resultMsg, setResultMsg] = useState<string | null>(null);
  const [notesHeardCount, setNotesHeardCount] = useState<number>(0);

  const rawPeakRef = useRef(rawPeak);
  const estimatedA4Ref = useRef(estimatedA4Hz);
  const activeMidisRef = useRef(activeMidis);
  const chunksRef = useRef(chunksReceived);
  rawPeakRef.current = rawPeak;
  estimatedA4Ref.current = estimatedA4Hz;
  activeMidisRef.current = activeMidis;
  chunksRef.current = chunksReceived;

  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const didAutoStartRef = useRef<boolean>(false);

  const clearWizardTimer = () => {
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
  };

  // Auto-enable live mic ONCE when opening the calibrator so meters respond immediately
  useEffect(() => {
    if (!visible) {
      clearWizardTimer();
      setPhase('idle');
      didAutoStartRef.current = false;
      return;
    }
    if (!didAutoStartRef.current && sourceMode !== 'mic') {
      didAutoStartRef.current = true;
      onStartMic().catch(() => {});
    }
  }, [visible, sourceMode, onStartMic]);

  useEffect(() => () => clearWizardTimer(), []);

  const startAutoCalibrate = async () => {
    clearWizardTimer();
    setResultMsg(null);
    setNotesHeardCount(0);

    if (sourceMode !== 'mic') {
      await onStartMic();
    }

    setPhase('floor');
    setCountdownSec(2);

    const floorSamples: number[] = [];
    let maxStrikeRawPeak = 0;
    const seenMidis = new Set<number>();
    const startTs = Date.now();
    const floorMs = 1600;
    const notesMs = 4600;
    const totalMs = floorMs + notesMs;

    timerRef.current = setInterval(() => {
      const elapsed = Date.now() - startTs;
      const curRaw = rawPeakRef.current;

      if (elapsed < floorMs) {
        floorSamples.push(curRaw);
        setCountdownSec(Math.max(1, Math.ceil((floorMs - elapsed) / 1000)));
      } else if (elapsed < totalMs) {
        setPhase('notes');
        setCountdownSec(Math.max(1, Math.ceil((totalMs - elapsed) / 1000)));
        if (curRaw > maxStrikeRawPeak) {
          maxStrikeRawPeak = curRaw;
        }
        for (const m of activeMidisRef.current) {
          if (!seenMidis.has(m)) {
            seenMidis.add(m);
            setNotesHeardCount(seenMidis.size);
          }
        }
      } else {
        clearWizardTimer();
        const avgFloor =
          floorSamples.length > 0
            ? floorSamples.reduce((a, b) => a + b, 0) / floorSamples.length
            : 0;

        if (chunksRef.current === 0 || maxStrikeRawPeak < 0.0008) {
          setPhase('no_signal');
          setResultMsg(
            chunksRef.current === 0
              ? 'No microphone stream detected yet. Check iOS/Android Settings → Microphone permission for Piano Remora.'
              : 'Signal was too quiet during the test. Move the device closer to the piano or boost Gain manually below.',
          );
          return;
        }

        // Aim for comfortable 0.42 peak after gain without over-boosting room floor
        const targetPeak = 0.42;
        const maxSafeGainForFloor = avgFloor > 0.002 ? 0.09 / avgFloor : 12;
        const idealGain = Math.min(targetPeak / maxStrikeRawPeak, Math.max(1.5, maxSafeGainForFloor));
        const clampedGain = Math.round(Math.max(0.5, Math.min(12, idealGain)) * 10) / 10;
        const lockedA4 =
          seenMidis.size > 0 && estimatedA4Ref.current >= 420 && estimatedA4Ref.current <= 462
            ? Math.round(estimatedA4Ref.current * 10) / 10
            : 440;

        onApplyCalibration({
          inputGain: clampedGain,
          a4Hz: lockedA4,
        });
        setPhase('done');
        setResultMsg(
          `Calibrated! Gain set to ${clampedGain.toFixed(1)}× (raw peak ${(maxStrikeRawPeak * 100).toFixed(1)}%) • A4 ${lockedA4.toFixed(1)} Hz.`,
        );
      }
    }, 60);
  };

  // Visual boosted signal meter (0..100%)
  const boostedPct = Math.max(0, Math.min(100, ((rmsDb + 62) / 54) * 100));
  const rawPct = Math.max(0, Math.min(100, ((rawRmsDb + 68) / 60) * 100));
  const levelZone =
    rmsDb > -6 ? 'Hot' : rmsDb > -34 ? 'Sweet Spot' : rmsDb > -52 ? 'Quiet' : 'Silent';
  const levelColor =
    levelZone === 'Hot'
      ? '#FB7185'
      : levelZone === 'Sweet Spot'
        ? '#34D399'
        : levelZone === 'Quiet'
          ? '#FBBF24'
          : '#64748B';

  const heardLabel =
    activeMidis.length > 0 ? activeMidis.slice(0, 4).map((m) => midiToName(m)).join(' ') : '—';

  return (
    <Modal visible={visible} transparent animationType="fade" onRequestClose={onClose}>
      <View style={styles.backdrop}>
        <View style={[styles.card, isCompact && styles.cardCompact]}>
          {/* Header */}
          <View style={styles.header}>
            <View style={{ flex: 1 }}>
              <Text style={styles.eyebrow}>MIC & PIANO CALIBRATOR</Text>
              <Text style={[styles.title, isCompact && styles.titleCompact]}>
                Quick Note & Gain Setup
              </Text>
            </View>
            <Pressable onPress={onClose} style={styles.doneBtn}>
              <Text style={styles.doneBtnText}>Done</Text>
            </Pressable>
          </View>

          <ScrollView style={styles.scroll} contentContainerStyle={styles.scrollContent}>
            {/* Live Mic Health & Signal Strip */}
            <View style={styles.telemetryBox}>
              <View style={styles.telTopRow}>
                <View style={styles.telBadge}>
                  <View
                    style={[
                      styles.dot,
                      sourceMode === 'mic' && chunksReceived > 0
                        ? styles.dotGreen
                        : sourceMode === 'mic'
                          ? styles.dotAmber
                          : styles.dotGray,
                    ]}
                  />
                  <Text style={styles.telBadgeText}>
                    {micStatus} • {sampleRate / 1000}kHz •{' '}
                    {chunksReceived > 0 ? `Live (${Math.round(telemetry.dspLoadPct)}% DSP)` : 'Waiting…'}
                  </Text>
                </View>

                <View style={styles.heardPill}>
                  <Text style={styles.heardLbl}>HEARD</Text>
                  <Text style={styles.heardVal}>{heardLabel}</Text>
                </View>

                <View style={styles.a4Pill}>
                  <Text style={styles.heardLbl}>A4</Text>
                  <Text style={styles.a4Val}>{estimatedA4Hz.toFixed(1)} Hz</Text>
                </View>
              </View>

              {micError && <Text style={styles.errText}>{micError}</Text>}

              {/* Raw vs Boosted Meters */}
              <View style={styles.meterRow}>
                <Text style={styles.meterLbl}>RAW MIC ({Math.round(rawRmsDb)} dB)</Text>
                <View style={styles.meterTrack}>
                  <View style={[styles.meterFillRaw, { width: `${rawPct}%` }]} />
                </View>
              </View>

              <View style={styles.meterRow}>
                <Text style={[styles.meterLbl, { color: levelColor }]}>
                  BOOSTED {inputGain.toFixed(1)}× ({levelZone})
                </Text>
                <View style={styles.meterTrack}>
                  <View
                    style={[
                      styles.meterFillBoosted,
                      { width: `${boostedPct}%`, backgroundColor: levelColor },
                    ]}
                  />
                </View>
              </View>
            </View>

            {/* 1-Tap Auto-Calibrate Card */}
            <View style={styles.wizardBox}>
              <View style={styles.wizardHeader}>
                <View style={{ flex: 1 }}>
                  <Text style={styles.sectionTitle}>1. 6-Second Auto-Calibrate</Text>
                  <Text style={styles.sectionSub}>
                    {phase === 'floor'
                      ? `Hold quiet for ${countdownSec}s — measuring room noise floor…`
                      : phase === 'notes'
                        ? `Play Middle C (C4) or 3 keys firmly (${countdownSec}s left • ${notesHeardCount} heard)`
                        : 'Automatically dials mic gain for your iPad/phone & locks your piano tuning.'}
                  </Text>
                </View>
                <Pressable
                  onPress={startAutoCalibrate}
                  disabled={phase === 'floor' || phase === 'notes'}
                  style={[
                    styles.autoBtn,
                    (phase === 'floor' || phase === 'notes') && styles.autoBtnActive,
                  ]}
                >
                  <Text style={styles.autoBtnText}>
                    {phase === 'floor'
                      ? `Quiet (${countdownSec}s)`
                      : phase === 'notes'
                        ? `Play Notes (${countdownSec}s)`
                        : '▶ Auto-Calibrate'}
                  </Text>
                </Pressable>
              </View>

              {resultMsg && (
                <View
                  style={[
                    styles.resultBanner,
                    phase === 'no_signal' ? styles.resultBannerWarn : styles.resultBannerOk,
                  ]}
                >
                  <Text
                    style={[
                      styles.resultText,
                      phase === 'no_signal' ? styles.resultTextWarn : styles.resultTextOk,
                    ]}
                  >
                    {resultMsg}
                  </Text>
                </View>
              )}
            </View>

            {/* Manual Mic Gain Controls */}
            <View style={styles.controlBox}>
              <View style={styles.controlHeader}>
                <Text style={styles.sectionTitle}>2. Mic Input Gain ({inputGain.toFixed(1)}×)</Text>
                <View style={styles.stepperRow}>
                  <Pressable
                    onPress={() => onSetInputGain(inputGain - 0.5)}
                    style={styles.stepBtn}
                  >
                    <Text style={styles.stepBtnText}>−0.5×</Text>
                  </Pressable>
                  <Pressable
                    onPress={() => onSetInputGain(inputGain + 0.5)}
                    style={styles.stepBtn}
                  >
                    <Text style={styles.stepBtnText}>+0.5×</Text>
                  </Pressable>
                </View>
              </View>

              <View style={styles.presetRow}>
                {GAIN_PRESETS.map((g) => {
                  const active = Math.abs(inputGain - g) < 0.2;
                  return (
                    <Pressable
                      key={g}
                      onPress={() => onSetInputGain(g)}
                      style={[styles.presetChip, active && styles.presetChipActive]}
                    >
                      <Text style={[styles.presetText, active && styles.presetTextActive]}>
                        {g}×
                      </Text>
                    </Pressable>
                  );
                })}
              </View>
            </View>

            {/* Echo Guard & Reset Row */}
            <View style={styles.bottomControlRow}>
              <View style={styles.echoBox}>
                <Text style={styles.sectionTitle}>3. Room Echo Guard</Text>
                <View style={styles.echoSeg}>
                  {(
                    [
                      ['standard', 'Standard'],
                      ['strong', 'Extra Echo Guard'],
                    ] as const
                  ).map(([val, label]) => {
                    const active = echoGuard === val;
                    return (
                      <Pressable
                        key={val}
                        onPress={() => onSetEchoGuard(val)}
                        style={[styles.echoBtn, active && styles.echoBtnActive]}
                      >
                        <Text style={[styles.echoBtnText, active && styles.echoBtnTextActive]}>
                          {label}
                        </Text>
                      </Pressable>
                    );
                  })}
                </View>
              </View>

              <Pressable onPress={onResetCalibration} style={styles.resetBtn}>
                <Text style={styles.resetBtnText}>Reset Defaults</Text>
              </Pressable>
            </View>
          </ScrollView>
        </View>
      </View>
    </Modal>
  );
};

const styles = StyleSheet.create({
  backdrop: {
    flex: 1,
    backgroundColor: 'rgba(6, 10, 18, 0.82)',
    justifyContent: 'center',
    alignItems: 'center',
    padding: 14,
  },
  card: {
    width: '100%',
    maxWidth: 680,
    maxHeight: '92%',
    backgroundColor: '#0F172A',
    borderRadius: 18,
    borderWidth: 1,
    borderColor: '#334155',
    padding: 16,
  },
  cardCompact: {
    maxHeight: '96%',
    padding: 12,
  },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    marginBottom: 10,
    flexShrink: 0,
  },
  eyebrow: {
    color: '#38BDF8',
    fontSize: 10.5,
    fontWeight: '800',
    letterSpacing: 1,
  },
  title: {
    color: '#F8FAFC',
    fontSize: 18,
    fontWeight: '800',
  },
  titleCompact: {
    fontSize: 15.5,
  },
  doneBtn: {
    backgroundColor: '#1E293B',
    borderWidth: 1,
    borderColor: '#475569',
    paddingHorizontal: 14,
    paddingVertical: 7,
    borderRadius: 10,
  },
  doneBtnText: {
    color: '#F8FAFC',
    fontWeight: '800',
    fontSize: 13,
  },
  scroll: {
    flexShrink: 1,
    minHeight: 0,
  },
  scrollContent: {
    gap: 10,
    paddingBottom: 4,
  },
  telemetryBox: {
    backgroundColor: '#111827',
    borderRadius: 12,
    borderWidth: 1,
    borderColor: '#1E293B',
    padding: 10,
    gap: 8,
  },
  telTopRow: {
    flexDirection: 'row',
    alignItems: 'center',
    flexWrap: 'wrap',
    gap: 8,
  },
  telBadge: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    backgroundColor: '#1E293B',
    paddingHorizontal: 9,
    paddingVertical: 4,
    borderRadius: 8,
    flexShrink: 1,
  },
  dot: {
    width: 8,
    height: 8,
    borderRadius: 4,
  },
  dotGreen: { backgroundColor: '#34D399' },
  dotAmber: { backgroundColor: '#F59E0B' },
  dotGray: { backgroundColor: '#64748B' },
  telBadgeText: {
    color: '#E2E8F0',
    fontSize: 11.5,
    fontWeight: '700',
  },
  heardPill: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 5,
    backgroundColor: '#172554',
    borderWidth: 1,
    borderColor: '#38BDF8',
    paddingHorizontal: 9,
    paddingVertical: 4,
    borderRadius: 8,
  },
  heardLbl: {
    color: '#94A3B8',
    fontSize: 9.5,
    fontWeight: '800',
  },
  heardVal: {
    color: '#7DD3FC',
    fontSize: 12.5,
    fontWeight: '900',
  },
  a4Pill: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 5,
    backgroundColor: '#1E293B',
    paddingHorizontal: 9,
    paddingVertical: 4,
    borderRadius: 8,
  },
  a4Val: {
    color: '#FDE68A',
    fontSize: 11.5,
    fontWeight: '800',
  },
  errText: {
    color: '#FCA5A5',
    fontSize: 11.5,
    fontWeight: '600',
  },
  meterRow: {
    gap: 3,
  },
  meterLbl: {
    color: '#94A3B8',
    fontSize: 10,
    fontWeight: '800',
    letterSpacing: 0.4,
  },
  meterTrack: {
    height: 9,
    borderRadius: 5,
    backgroundColor: '#1E293B',
    overflow: 'hidden',
  },
  meterFillRaw: {
    height: '100%',
    backgroundColor: '#38BDF8',
    borderRadius: 5,
  },
  meterFillBoosted: {
    height: '100%',
    borderRadius: 5,
  },
  wizardBox: {
    backgroundColor: '#151C2C',
    borderRadius: 12,
    borderWidth: 1,
    borderColor: '#334155',
    padding: 11,
    gap: 8,
  },
  wizardHeader: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
  },
  sectionTitle: {
    color: '#F8FAFC',
    fontSize: 13,
    fontWeight: '800',
  },
  sectionSub: {
    color: '#94A3B8',
    fontSize: 11.5,
    marginTop: 2,
  },
  autoBtn: {
    backgroundColor: '#F59E0B',
    paddingHorizontal: 14,
    paddingVertical: 9,
    borderRadius: 10,
  },
  autoBtnActive: {
    backgroundColor: '#0EA5E9',
  },
  autoBtnText: {
    color: '#0F172A',
    fontWeight: '900',
    fontSize: 12.5,
  },
  resultBanner: {
    borderRadius: 8,
    paddingHorizontal: 10,
    paddingVertical: 7,
    borderWidth: 1,
  },
  resultBannerOk: {
    backgroundColor: '#064E3B',
    borderColor: '#10B981',
  },
  resultBannerWarn: {
    backgroundColor: '#451A03',
    borderColor: '#F59E0B',
  },
  resultText: {
    fontSize: 12,
    fontWeight: '700',
  },
  resultTextOk: { color: '#A7F3D0' },
  resultTextWarn: { color: '#FDE68A' },
  controlBox: {
    backgroundColor: '#151C2C',
    borderRadius: 12,
    borderWidth: 1,
    borderColor: '#334155',
    padding: 11,
    gap: 8,
  },
  controlHeader: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
  },
  stepperRow: {
    flexDirection: 'row',
    gap: 6,
  },
  stepBtn: {
    backgroundColor: '#1E293B',
    borderWidth: 1,
    borderColor: '#475569',
    paddingHorizontal: 10,
    paddingVertical: 4,
    borderRadius: 8,
  },
  stepBtnText: {
    color: '#F8FAFC',
    fontSize: 11.5,
    fontWeight: '800',
  },
  presetRow: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 6,
  },
  presetChip: {
    backgroundColor: '#1E293B',
    borderWidth: 1,
    borderColor: '#334155',
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: 8,
    minWidth: 48,
    alignItems: 'center',
  },
  presetChipActive: {
    backgroundColor: '#1D4ED8',
    borderColor: '#60A5FA',
  },
  presetText: {
    color: '#CBD5E1',
    fontSize: 12,
    fontWeight: '800',
  },
  presetTextActive: {
    color: '#FFFFFF',
  },
  bottomControlRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    flexWrap: 'wrap',
    gap: 10,
    backgroundColor: '#151C2C',
    borderRadius: 12,
    borderWidth: 1,
    borderColor: '#334155',
    padding: 11,
  },
  echoBox: {
    gap: 6,
    flex: 1,
    minWidth: 220,
  },
  echoSeg: {
    flexDirection: 'row',
    gap: 6,
  },
  echoBtn: {
    backgroundColor: '#1E293B',
    borderWidth: 1,
    borderColor: '#334155',
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: 8,
  },
  echoBtnActive: {
    backgroundColor: '#065F46',
    borderColor: '#34D399',
  },
  echoBtnText: {
    color: '#CBD5E1',
    fontSize: 12,
    fontWeight: '700',
  },
  echoBtnTextActive: {
    color: '#ECFDF5',
    fontWeight: '800',
  },
  resetBtn: {
    backgroundColor: '#1E293B',
    borderWidth: 1,
    borderColor: '#475569',
    paddingHorizontal: 12,
    paddingVertical: 7,
    borderRadius: 8,
  },
  resetBtnText: {
    color: '#CBD5E1',
    fontSize: 11.5,
    fontWeight: '700',
  },
});
