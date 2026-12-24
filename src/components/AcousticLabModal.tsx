import React, { useState } from 'react';
import {
  ActivityIndicator,
  Modal,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  View,
} from 'react-native';
import { AudioTelemetry, TelemetryListener, useAudioTelemetry } from '../audio/useAudioInput';
import {
  ACOUSTIC_ENVIRONMENTS,
  AcousticEnvironmentPreset,
  BenchmarkMetrics,
  evaluateDetectorOnSong,
} from '../sim/acousticPianoSim';
import { SheetSong } from '../songs/types';

interface AcousticLabModalProps {
  visible: boolean;
  song: SheetSong;
  selectedEnvId: string;
  onSelectEnvId: (envId: string) => void;
  onStartLiveSim: (env: AcousticEnvironmentPreset) => void;
  onClose: () => void;
  micStatus: string;
  sampleRate: number;
  getTelemetry: () => AudioTelemetry;
  subscribeTelemetry: (listener: TelemetryListener) => () => void;
  midiDeviceName: string | null;
}

export const AcousticLabModal: React.FC<AcousticLabModalProps> = ({
  visible,
  song,
  selectedEnvId,
  onSelectEnvId,
  onStartLiveSim,
  onClose,
  micStatus,
  sampleRate,
  getTelemetry,
  subscribeTelemetry,
  midiDeviceName,
}) => {
  const { rmsDb, noiseFloorDb, estimatedA4Hz } = useAudioTelemetry(
    getTelemetry,
    subscribeTelemetry,
    visible,
  );
  const [results, setResults] = useState<BenchmarkMetrics[]>([]);
  const [isRunning, setIsRunning] = useState(false);

  const selectedEnv =
    ACOUSTIC_ENVIRONMENTS.find((e) => e.id === selectedEnvId) ?? ACOUSTIC_ENVIRONMENTS[0];

  const handleRunSingle = () => {
    setIsRunning(true);
    setTimeout(() => {
      const res = evaluateDetectorOnSong(song, selectedEnv);
      setResults((prev) => [res, ...prev.filter((r) => !(r.envId === res.envId && r.songId === res.songId))]);
      setIsRunning(false);
    }, 30);
  };

  const handleRunAllEnvs = () => {
    setIsRunning(true);
    setTimeout(() => {
      const batch = ACOUSTIC_ENVIRONMENTS.map((env) => evaluateDetectorOnSong(song, env));
      setResults(batch);
      setIsRunning(false);
    }, 40);
  };

  return (
    <Modal visible={visible} transparent animationType="fade" onRequestClose={onClose}>
      <View style={styles.backdrop}>
        <View style={styles.card}>
          <View style={styles.header}>
            <View>
              <Text style={styles.eyebrow}>ACOUSTIC SIM LAB & DIAGNOSTICS</Text>
              <Text style={styles.title}>Test Piano Buddy in Any Room</Text>
            </View>
            <Pressable onPress={onClose} style={styles.closeBtn}>
              <Text style={styles.closeBtnText}>Done</Text>
            </Pressable>
          </View>

          {/* Live Hardware Telemetry Strip */}
          <View style={styles.telemetryRow}>
            <View style={styles.telemetryCell}>
              <Text style={styles.telLabel}>AUDIO INPUT</Text>
              <Text style={styles.telVal}>{micStatus}</Text>
            </View>
            <View style={styles.telemetryCell}>
              <Text style={styles.telLabel}>SAMPLE RATE</Text>
              <Text style={styles.telVal}>{sampleRate} Hz</Text>
            </View>
            <View style={styles.telemetryCell}>
              <Text style={styles.telLabel}>SIGNAL / FLOOR</Text>
              <Text style={styles.telVal}>
                {Math.round(rmsDb)} / {Math.round(noiseFloorDb)} dB
              </Text>
            </View>
            <View style={styles.telemetryCell}>
              <Text style={styles.telLabel}>AUTO-TUNE A4</Text>
              <Text style={styles.telVal}>{estimatedA4Hz.toFixed(1)} Hz</Text>
            </View>
            <View style={styles.telemetryCell}>
              <Text style={styles.telLabel}>MIDI</Text>
              <Text style={styles.telVal} numberOfLines={1}>
                {midiDeviceName ?? 'None'}
              </Text>
            </View>
          </View>

          <ScrollView style={styles.scroll} contentContainerStyle={styles.scrollContent}>
            <Text style={styles.sectionLabel}>
              1. Pick a Realistic Acoustic Environment (Active Song: {song.title})
            </Text>
            <View style={styles.envGrid}>
              {ACOUSTIC_ENVIRONMENTS.map((env) => {
                const active = env.id === selectedEnv.id;
                return (
                  <Pressable
                    key={env.id}
                    onPress={() => onSelectEnvId(env.id)}
                    style={[styles.envCard, active && styles.envCardActive]}
                  >
                    <View style={styles.envTop}>
                      <Text style={[styles.envName, active && styles.envNameActive]}>
                        {env.name}
                      </Text>
                      <Text style={styles.envRate}>{env.sampleRate / 1000}k</Text>
                    </View>
                    <Text style={styles.envDesc} numberOfLines={2}>
                      {env.description}
                    </Text>
                  </Pressable>
                );
              })}
            </View>

            {/* Action Buttons */}
            <View style={styles.actionRow}>
              <Pressable
                onPress={() => {
                  onStartLiveSim(selectedEnv);
                  onClose();
                }}
                style={styles.playSimBtn}
              >
                <Text style={styles.playSimBtnText}>▶ Stream Live Sim Through Sheet</Text>
              </Pressable>

              <Pressable
                onPress={handleRunSingle}
                disabled={isRunning}
                style={styles.benchBtn}
              >
                <Text style={styles.benchBtnText}>Benchmark Selected Room</Text>
              </Pressable>

              <Pressable
                onPress={handleRunAllEnvs}
                disabled={isRunning}
                style={styles.benchAllBtn}
              >
                <Text style={styles.benchAllBtnText}>
                  Run All {ACOUSTIC_ENVIRONMENTS.length} Rooms
                </Text>
              </Pressable>
            </View>

            {isRunning && (
              <View style={styles.loadingRow}>
                <ActivityIndicator color="#F59E0B" />
                <Text style={styles.loadingText}>
                  Synthesizing acoustic piano audio & streaming through polyphonic DSP...
                </Text>
              </View>
            )}

            {/* Quantitative Benchmark Results Table */}
            {results.length > 0 && (
              <View style={styles.resultsBox}>
                <Text style={styles.sectionLabel}>DSP Benchmark Matrix</Text>
                <View style={styles.tableHeader}>
                  <Text style={[styles.th, { flex: 2.1 }]}>Environment</Text>
                  <Text style={[styles.th, { flex: 0.85 }]}>F1</Text>
                  <Text style={[styles.th, { flex: 0.8 }]}>Prec</Text>
                  <Text style={[styles.th, { flex: 0.8 }]}>Recall</Text>
                  <Text style={[styles.th, { flex: 0.95 }]}>TP/Exp</Text>
                  <Text style={[styles.th, { flex: 0.7 }]}>Oct</Text>
                  <Text style={[styles.th, { flex: 0.95 }]}>A4 Lock</Text>
                  <Text style={[styles.th, { flex: 0.8 }]}>Lat</Text>
                </View>
                {results.map((r) => {
                  const f1Pct = r.f1 * 100;
                  const f1Color =
                    f1Pct >= 90 ? '#34D399' : f1Pct >= 82 ? '#FBBF24' : '#FB7185';
                  return (
                    <View key={`${r.songId}-${r.envId}`} style={styles.tableRow}>
                      <Text style={[styles.td, { flex: 2.1, fontWeight: '700' }]} numberOfLines={1}>
                        {r.envName}
                      </Text>
                      <Text style={[styles.td, { flex: 0.85, color: f1Color, fontWeight: '900' }]}>
                        {f1Pct.toFixed(1)}%
                      </Text>
                      <Text style={[styles.td, { flex: 0.8 }]}>
                        {(r.precision * 100).toFixed(0)}%
                      </Text>
                      <Text style={[styles.td, { flex: 0.8 }]}>
                        {(r.recall * 100).toFixed(0)}%
                      </Text>
                      <Text style={[styles.td, { flex: 0.95 }]}>
                        {r.truePositives}/{r.expectedCount}
                      </Text>
                      <Text style={[styles.td, { flex: 0.7 }]}>{r.octaveErrors}</Text>
                      <Text style={[styles.td, { flex: 0.95, color: '#7DD3FC' }]}>
                        {r.estimatedA4Hz.toFixed(1)}Hz
                      </Text>
                      <Text style={[styles.td, { flex: 0.8 }]}>
                        {Math.round(r.meanLatencyMs)}ms
                      </Text>
                    </View>
                  );
                })}
              </View>
            )}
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
    padding: 16,
  },
  card: {
    width: '100%',
    maxWidth: 820,
    maxHeight: '92%',
    backgroundColor: '#0F172A',
    borderRadius: 20,
    borderWidth: 1,
    borderColor: '#334155',
    padding: 18,
  },
  header: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginBottom: 12,
  },
  eyebrow: {
    color: '#38BDF8',
    fontSize: 11,
    fontWeight: '800',
    letterSpacing: 1.1,
  },
  title: {
    color: '#F8FAFC',
    fontSize: 19,
    fontWeight: '800',
  },
  closeBtn: {
    backgroundColor: '#1E293B',
    paddingHorizontal: 14,
    paddingVertical: 8,
    borderRadius: 10,
  },
  closeBtnText: {
    color: '#F8FAFC',
    fontWeight: '700',
    fontSize: 13,
  },
  telemetryRow: {
    flexDirection: 'row',
    gap: 8,
    marginBottom: 12,
  },
  telemetryCell: {
    flex: 1,
    backgroundColor: '#1E293B',
    borderRadius: 10,
    paddingVertical: 8,
    paddingHorizontal: 10,
  },
  telLabel: {
    color: '#94A3B8',
    fontSize: 9.5,
    fontWeight: '800',
    letterSpacing: 0.7,
  },
  telVal: {
    color: '#F8FAFC',
    fontSize: 12.5,
    fontWeight: '800',
    marginTop: 2,
  },
  scroll: {
    flexGrow: 0,
  },
  scrollContent: {
    gap: 12,
    paddingBottom: 6,
  },
  sectionLabel: {
    color: '#CBD5E1',
    fontSize: 12.5,
    fontWeight: '800',
  },
  envGrid: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 8,
  },
  envCard: {
    width: '32%',
    minWidth: 180,
    backgroundColor: '#1E293B',
    borderRadius: 12,
    borderWidth: 1,
    borderColor: '#334155',
    padding: 10,
  },
  envCardActive: {
    backgroundColor: '#172554',
    borderColor: '#38BDF8',
  },
  envTop: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginBottom: 4,
  },
  envName: {
    color: '#F8FAFC',
    fontSize: 12.5,
    fontWeight: '800',
    flex: 1,
  },
  envNameActive: {
    color: '#7DD3FC',
  },
  envRate: {
    color: '#94A3B8',
    fontSize: 10,
    fontWeight: '700',
    marginLeft: 6,
  },
  envDesc: {
    color: '#94A3B8',
    fontSize: 11,
    lineHeight: 15,
  },
  actionRow: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 8,
  },
  playSimBtn: {
    backgroundColor: '#F59E0B',
    paddingHorizontal: 14,
    paddingVertical: 10,
    borderRadius: 10,
  },
  playSimBtnText: {
    color: '#0F172A',
    fontWeight: '900',
    fontSize: 12.5,
  },
  benchBtn: {
    backgroundColor: '#0284C7',
    paddingHorizontal: 14,
    paddingVertical: 10,
    borderRadius: 10,
  },
  benchBtnText: {
    color: '#F8FAFC',
    fontWeight: '800',
    fontSize: 12.5,
  },
  benchAllBtn: {
    backgroundColor: '#1E293B',
    borderWidth: 1,
    borderColor: '#475569',
    paddingHorizontal: 14,
    paddingVertical: 10,
    borderRadius: 10,
  },
  benchAllBtnText: {
    color: '#E2E8F0',
    fontWeight: '800',
    fontSize: 12.5,
  },
  loadingRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
    backgroundColor: '#1E293B',
    padding: 10,
    borderRadius: 10,
  },
  loadingText: {
    color: '#FDE68A',
    fontSize: 12,
    fontWeight: '600',
  },
  resultsBox: {
    backgroundColor: '#111827',
    borderRadius: 12,
    borderWidth: 1,
    borderColor: '#334155',
    padding: 10,
    gap: 6,
  },
  tableHeader: {
    flexDirection: 'row',
    borderBottomWidth: 1,
    borderBottomColor: '#334155',
    paddingBottom: 6,
  },
  th: {
    color: '#94A3B8',
    fontSize: 10.5,
    fontWeight: '800',
  },
  tableRow: {
    flexDirection: 'row',
    paddingVertical: 5,
    borderBottomWidth: 1,
    borderBottomColor: '#1E293B',
  },
  td: {
    color: '#E2E8F0',
    fontSize: 11.5,
    fontWeight: '600',
  },
});
