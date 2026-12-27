import React from 'react';
import { Pressable, ScrollView, StyleSheet, Text, View } from 'react-native';
import {
  AudioTelemetry,
  InputSourceMode,
  TelemetryListener,
  useAudioTelemetry,
} from '../audio/useAudioInput';

export interface AcousticDebugOverlayProps {
  visible: boolean;
  sourceMode: InputSourceMode;
  sampleRate: number;
  midiDeviceName: string | null;
  neuralAssistEnabled?: boolean;
  cableAutoTuneEnabled?: boolean;
  qaSessionRecording?: boolean;
  lastQaExportStatus?: string | null;
  getTelemetry: () => AudioTelemetry;
  subscribeTelemetry: (listener: TelemetryListener) => () => void;
  onRescanMidi: () => void;
  onResetShadow: () => void;
  onToggleNeuralAssist?: () => void;
  onToggleCableAutoTune?: () => void;
  onResetNeuralAdapter?: () => void;
  onSaveQaClip?: () => void;
  onToggleQaSession?: () => void;
  onClose: () => void;
}

/**
 * Expandable dev overlay showing live Log-Freq CQT f0 candidates, SNR (dB),
 * suppressed harmonics, DSP CPU load, hardware acceleration backend (Apple Accelerate vDSP / Kotlin),
 * live Neural Linear Input Layer calibration stats, 1-tap WAV+MIDI QA clip export,
 * and live Mic-vs-MIDI Shadow Benchmark F1 when running in Dual Calibrate mode.
 */
export const AcousticDebugOverlay: React.FC<AcousticDebugOverlayProps> = React.memo(({
  visible,
  sourceMode,
  sampleRate,
  midiDeviceName,
  neuralAssistEnabled = true,
  cableAutoTuneEnabled = true,
  qaSessionRecording = false,
  lastQaExportStatus = null,
  getTelemetry,
  subscribeTelemetry,
  onRescanMidi,
  onResetShadow,
  onToggleNeuralAssist,
  onToggleCableAutoTune,
  onResetNeuralAdapter,
  onSaveQaClip,
  onToggleQaSession,
  onClose,
}) => {
  const tel = useAudioTelemetry(getTelemetry, subscribeTelemetry, visible);

  if (!visible) return null;

  const debug = tel.debugFrame;
  const sh = tel.shadowStats;
  const midi = tel.midiDiag;
  const nn = tel.neuralTelemetry;
  const backend = tel.backendInfo;
  const confPct = Math.round(tel.peakConfidence * 100);
  const endpointSummary =
    midi.allEndpoints.length > 0
      ? midi.allEndpoints.join(', ')
      : '0 endpoints (use square USB-B "USB TO HOST" port or BLE MIDI)';
  const accelLabel = backend.accelerated
    ? `⚡ ${backend.platform === 'ios' ? 'vDSP' : 'Native'}`
    : 'JS';

  return (
    <View style={styles.card}>
      <View style={styles.headerRow}>
        <Text style={styles.title}>
          🔬 Acoustic DSP · {(sampleRate / 1000).toFixed(1)} kHz · {debug?.hopMs ?? 16}ms · {backend.engineName}
        </Text>
        <View style={styles.headerMetrics}>
          <Text style={[styles.metricPill, { color: backend.accelerated ? '#34D399' : '#94A3B8' }]}>
            {accelLabel}
          </Text>
          {debug?.instrumentLocked && (
            <Text style={[styles.metricPill, { color: '#34D399' }]}>🔒 Lock</Text>
          )}
          {(debug?.voiceRejectedCount ?? 0) > 0 && (
            <Text style={[styles.metricPill, { color: '#FBBF24' }]}>
              🗣 -{debug?.voiceRejectedCount}
            </Text>
          )}
          <Text style={styles.metricPill}>RMS {Math.round(tel.rmsDb)} dB</Text>
          <Text style={styles.metricPill}>Floor {Math.round(tel.noiseFloorDb)} dB</Text>
          <Text style={styles.metricPill}>Conf {confPct}%</Text>
          <Text style={styles.metricPill}>DSP {Math.round(tel.dspLoadPct)}%</Text>
          <Pressable onPress={onClose} style={styles.closeBtn} accessibilityLabel="Close debug overlay">
            <Text style={styles.closeText}>✕</Text>
          </Pressable>
        </View>
      </View>

      {/* Neural Linear Input Layer & 1-Tap Cable QA Recorder Strip */}
      <View style={styles.neuralStrip}>
        <View style={styles.neuralLeft}>
          <Text style={styles.neuralTitle}>
            🧠 Neural Head {neuralAssistEnabled ? 'ON' : 'OFF'} · Layer-0 Linear EQ:{' '}
            {nn.steps > 0
              ? `${nn.steps} steps (${nn.eqMinDb >= 0 ? '+' : ''}${nn.eqMinDb}..${nn.eqMaxDb >= 0 ? '+' : ''}${nn.eqMaxDb} dB · L=${nn.emaLoss.toFixed(3)})`
              : 'Identity (plug USB-MIDI in Dual mode to auto-tune room EQ)'}
          </Text>
          {lastQaExportStatus ? (
            <Text style={styles.neuralMeta} numberOfLines={1}>
              {lastQaExportStatus}
            </Text>
          ) : null}
        </View>
        <View style={styles.neuralActions}>
          {onToggleNeuralAssist && (
            <Pressable
              onPress={onToggleNeuralAssist}
              style={[styles.tinyBtn, neuralAssistEnabled && styles.tinyBtnActive]}
            >
              <Text style={styles.tinyBtnText}>NN {neuralAssistEnabled ? 'ON' : 'OFF'}</Text>
            </Pressable>
          )}
          {onToggleCableAutoTune && (
            <Pressable
              onPress={onToggleCableAutoTune}
              style={[styles.tinyBtn, cableAutoTuneEnabled && styles.tinyBtnActive]}
            >
              <Text style={styles.tinyBtnText}>Tune {cableAutoTuneEnabled ? 'ON' : 'OFF'}</Text>
            </Pressable>
          )}
          {onResetNeuralAdapter && nn.steps > 0 && (
            <Pressable onPress={onResetNeuralAdapter} style={styles.tinyBtn}>
              <Text style={styles.tinyBtnText}>Reset EQ</Text>
            </Pressable>
          )}
          {onSaveQaClip && (
            <Pressable onPress={onSaveQaClip} style={styles.qaClipBtn}>
              <Text style={styles.qaClipText}>🎙️ 12s WAV</Text>
            </Pressable>
          )}
          {onToggleQaSession && (
            <Pressable
              onPress={onToggleQaSession}
              style={[styles.qaClipBtn, qaSessionRecording && styles.qaRecActive]}
            >
              <Text style={styles.qaClipText}>
                {qaSessionRecording ? '⏹ Export Dual' : '⏺️ Dual WAV'}
              </Text>
            </Pressable>
          )}
        </View>
      </View>

      {/* Live USB / BLE MIDI Diagnostics Strip (CoreMIDI / Android MidiManager / Web MIDI) */}
      <View style={styles.midiStrip}>
        <View style={styles.midiLeft}>
          <Text style={styles.midiTitle}>
            🎹 MIDI ({midi.platform}): {midi.listening ? 'Listening' : midi.available ? 'Idle' : 'Unavailable'}
          </Text>
          <Text style={styles.midiMeta} numberOfLines={1}>
            {endpointSummary}
          </Text>
          <Text style={styles.midiStat}>
            Events: {midi.notifyCount} ({midi.lastNotify}) · Msgs: {midi.messageCount}
            {midi.lastPacket ? ` · Last: ${midi.lastPacket}` : ''}
          </Text>
        </View>
        <Pressable onPress={onRescanMidi} style={styles.rescanBtn} accessibilityLabel="Rescan MIDI devices">
          <Text style={styles.rescanText}>Rescan MIDI</Text>
        </Pressable>
      </View>

      {/* Live Mic-vs-MIDI Shadow Benchmark Strip (active during Dual Calibrate) */}
      {(sourceMode === 'dual' || sh.tp + sh.fp + sh.fn > 0) && (
        <View style={styles.shadowStrip}>
          <View style={styles.shadowLeft}>
            <Text style={styles.shadowTitle}>
              Shadow Benchmark ({midiDeviceName ?? 'MIDI'} vs Mic):
            </Text>
            <Text style={styles.shadowF1}>F1 {sh.f1Pct}%</Text>
            <Text style={styles.shadowStat}>Rec {sh.recallPct}%</Text>
            <Text style={styles.shadowStat}>Prec {sh.precisionPct}%</Text>
            <Text style={styles.shadowStat}>
              TP {sh.tp} · FN {sh.fn} · FP {sh.fp}
            </Text>
            {sh.recentMissed.length > 0 && (
              <Text style={styles.shadowMiss} numberOfLines={1}>
                Missed: {sh.recentMissed.join(' ')}
              </Text>
            )}
          </View>
          <Pressable onPress={onResetShadow} style={styles.resetBtn}>
            <Text style={styles.resetText}>Reset F1</Text>
          </Pressable>
        </View>
      )}

      {/* Live CQT f0 Candidates & Suppressed Harmonics */}
      <ScrollView horizontal showsHorizontalScrollIndicator={false} contentContainerStyle={styles.candRow}>
        {debug && debug.candidates.length > 0 ? (
          debug.candidates.map((c, idx) => (
            <View
              key={`${c.midi}-${idx}`}
              style={[styles.candChip, c.accepted ? styles.candAccepted : styles.candSuppressed]}
            >
              <Text style={[styles.candName, c.accepted ? styles.candNameOk : styles.candNameSup]}>
                {c.accepted ? '✓' : '✕'} {c.name} ({c.freqHz} Hz)
              </Text>
              <Text style={styles.candMeta}>
                SNR +{c.snrDb} dB · Δ{c.onsetFluxDb >= 0 ? '+' : ''}
                {c.onsetFluxDb} dB · {c.reason}
              </Text>
            </View>
          ))
        ) : (
          <Text style={styles.emptyText}>
            Waiting for acoustic candidates — turn on Mic or Sim Lab to inspect live CQT f0 & suppressed harmonics.
          </Text>
        )}
      </ScrollView>
    </View>
  );
});

const styles = StyleSheet.create({
  card: {
    backgroundColor: 'rgba(15, 23, 42, 0.96)',
    borderRadius: 10,
    borderWidth: 1,
    borderColor: '#334155',
    paddingHorizontal: 10,
    paddingVertical: 7,
    gap: 6,
  },
  headerRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    flexWrap: 'wrap',
    gap: 6,
  },
  title: {
    color: '#E2E8F0',
    fontSize: 11,
    fontWeight: '800',
  },
  headerMetrics: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 5,
  },
  metricPill: {
    color: '#93C5FD',
    backgroundColor: '#1E293B',
    borderRadius: 6,
    paddingHorizontal: 6,
    paddingVertical: 2,
    fontSize: 10,
    fontWeight: '700',
    overflow: 'hidden',
  },
  closeBtn: {
    paddingHorizontal: 6,
    paddingVertical: 2,
    borderRadius: 6,
    backgroundColor: '#1E293B',
  },
  closeText: {
    color: '#94A3B8',
    fontSize: 11,
    fontWeight: '800',
  },
  neuralStrip: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    flexWrap: 'wrap',
    backgroundColor: 'rgba(20, 42, 36, 0.92)',
    borderColor: '#059669',
    borderWidth: 1,
    borderRadius: 8,
    paddingHorizontal: 8,
    paddingVertical: 5,
    gap: 6,
  },
  neuralLeft: {
    flex: 1,
    minWidth: 180,
    gap: 2,
  },
  neuralTitle: {
    color: '#6EE7B7',
    fontSize: 10.5,
    fontWeight: '800',
  },
  neuralMeta: {
    color: '#D1FAE5',
    fontSize: 9.5,
    fontWeight: '600',
  },
  neuralActions: {
    flexDirection: 'row',
    alignItems: 'center',
    flexWrap: 'wrap',
    gap: 5,
  },
  tinyBtn: {
    backgroundColor: '#1E293B',
    borderWidth: 1,
    borderColor: '#475569',
    borderRadius: 6,
    paddingHorizontal: 7,
    paddingVertical: 4,
  },
  tinyBtnActive: {
    backgroundColor: '#065F46',
    borderColor: '#10B981',
  },
  tinyBtnText: {
    color: '#E2E8F0',
    fontSize: 9.5,
    fontWeight: '800',
  },
  qaClipBtn: {
    backgroundColor: '#1D4ED8',
    borderRadius: 6,
    paddingHorizontal: 8,
    paddingVertical: 4,
  },
  qaRecActive: {
    backgroundColor: '#DC2626',
  },
  qaClipText: {
    color: '#FFFFFF',
    fontSize: 9.5,
    fontWeight: '800',
  },
  midiStrip: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    backgroundColor: 'rgba(15, 36, 56, 0.92)',
    borderColor: '#0284C7',
    borderWidth: 1,
    borderRadius: 8,
    paddingHorizontal: 8,
    paddingVertical: 5,
    gap: 8,
  },
  midiLeft: {
    flex: 1,
    gap: 2,
  },
  midiTitle: {
    color: '#7DD3FC',
    fontSize: 10.5,
    fontWeight: '800',
  },
  midiMeta: {
    color: '#E2E8F0',
    fontSize: 10,
    fontWeight: '700',
  },
  midiStat: {
    color: '#94A3B8',
    fontSize: 9.5,
    fontWeight: '600',
  },
  rescanBtn: {
    backgroundColor: '#0369A1',
    borderRadius: 6,
    paddingHorizontal: 8,
    paddingVertical: 4,
  },
  rescanText: {
    color: '#F0F9FF',
    fontSize: 10,
    fontWeight: '800',
  },
  shadowStrip: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    backgroundColor: '#1E1B4B',
    borderColor: '#4F46E5',
    borderWidth: 1,
    borderRadius: 8,
    paddingHorizontal: 8,
    paddingVertical: 5,
    gap: 8,
  },
  shadowLeft: {
    flex: 1,
    flexDirection: 'row',
    alignItems: 'center',
    flexWrap: 'wrap',
    gap: 7,
  },
  shadowTitle: {
    color: '#C7D2FE',
    fontSize: 10.5,
    fontWeight: '800',
  },
  shadowF1: {
    color: '#34D399',
    fontSize: 11,
    fontWeight: '900',
  },
  shadowStat: {
    color: '#E0E7FF',
    fontSize: 10.5,
    fontWeight: '700',
  },
  shadowMiss: {
    color: '#FDA4AF',
    fontSize: 10.5,
    fontWeight: '800',
  },
  resetBtn: {
    backgroundColor: '#312E81',
    borderRadius: 6,
    paddingHorizontal: 8,
    paddingVertical: 3,
  },
  resetText: {
    color: '#E0E7FF',
    fontSize: 10,
    fontWeight: '800',
  },
  candRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
  },
  candChip: {
    borderRadius: 7,
    borderWidth: 1,
    paddingHorizontal: 8,
    paddingVertical: 4,
  },
  candAccepted: {
    backgroundColor: 'rgba(16, 185, 129, 0.14)',
    borderColor: '#10B981',
  },
  candSuppressed: {
    backgroundColor: 'rgba(244, 63, 94, 0.12)',
    borderColor: '#FB7185',
  },
  candName: {
    fontSize: 11,
    fontWeight: '900',
  },
  candNameOk: {
    color: '#6EE7B7',
  },
  candNameSup: {
    color: '#FDA4AF',
  },
  candMeta: {
    color: '#CBD5E1',
    fontSize: 9.5,
    fontWeight: '600',
  },
  emptyText: {
    color: '#94A3B8',
    fontSize: 10.5,
    fontStyle: 'italic',
  },
});
