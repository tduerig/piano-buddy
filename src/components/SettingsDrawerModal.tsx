import React from 'react';
import { Modal, Pressable, ScrollView, StyleSheet, Text, View } from 'react-native';
import { VoiceFilterMode } from '../audio/dsp';
import { NoteColorMode } from '../theme/noteColors';

export type AudioInputMode = 'mic' | 'midi' | 'dual';

export interface SettingsDrawerModalProps {
  visible: boolean;
  onClose: () => void;

  // Practice & Flow
  leadInMeasures: 0 | 1 | 2;
  onChangeLeadInMeasures: (bars: 0 | 1 | 2) => void;
  elasticFlow: boolean;
  onToggleElasticFlow: () => void;
  metronomeOn: boolean;
  onToggleMetronome: () => void;
  bpm: number;
  defaultBpm: number;
  onAdjustBpm: (delta: number) => void;
  onResetBpm: () => void;

  // Display & Sheet
  noteColorMode: NoteColorMode;
  onChangeNoteColorMode: (mode: NoteColorMode) => void;
  showNoteLabels: boolean;
  onToggleNoteLabels: () => void;
  showFingers: boolean;
  onToggleFingers: () => void;
  showKeyboard: boolean;
  onToggleKeyboard: () => void;
  keyboardLockedOn?: boolean;
  showReviewStamps: boolean;
  onToggleReviewStamps: () => void;
  canShowReviewStamps: boolean;

  // Audio & Instrument Lock
  inputMode: AudioInputMode;
  midiDeviceCount: number;
  midiDeviceNames: string[];
  midiDiagSummary?: string;
  onChangeInputMode: (mode: AudioInputMode) => void;
  onRescanMidi?: () => void;
  decoderMode?: 'neural_primary' | 'hybrid_heuristic';
  onChangeDecoderMode?: (mode: 'neural_primary' | 'hybrid_heuristic') => void;
  voiceRejectionMode: VoiceFilterMode;
  onChangeVoiceRejectionMode: (mode: VoiceFilterMode) => void;
  instrumentLabel: string;
  instrumentSamples: number;
  instrumentLocked: boolean;
  onResetInstrumentProfile: () => void;
  neuralAssistEnabled?: boolean;
  onToggleNeuralAssist?: () => void;
  cableAutoTuneEnabled?: boolean;
  onToggleCableAutoTune?: () => void;
  onResetNeuralAdapter?: () => void;
  onSaveQaClip?: () => void;
  lastQaExportStatus?: string | null;

  // Advanced Tools (hidden out of top bar!)
  showAcousticDebug: boolean;
  onToggleAcousticDebug: () => void;
  onOpenCalibrator: () => void;
  onOpenSimLab: () => void;
}

export const SettingsDrawerModal: React.FC<SettingsDrawerModalProps> = ({
  visible,
  onClose,
  leadInMeasures,
  onChangeLeadInMeasures,
  elasticFlow,
  onToggleElasticFlow,
  metronomeOn,
  onToggleMetronome,
  bpm,
  defaultBpm,
  onAdjustBpm,
  onResetBpm,
  noteColorMode,
  onChangeNoteColorMode,
  showNoteLabels,
  onToggleNoteLabels,
  showFingers,
  onToggleFingers,
  showKeyboard,
  onToggleKeyboard,
  keyboardLockedOn = false,
  showReviewStamps,
  onToggleReviewStamps,
  canShowReviewStamps,
  inputMode,
  midiDeviceCount,
  midiDeviceNames,
  midiDiagSummary = '',
  onChangeInputMode,
  onRescanMidi,
  decoderMode = 'neural_primary',
  onChangeDecoderMode,
  voiceRejectionMode,
  onChangeVoiceRejectionMode,
  instrumentLabel,
  instrumentSamples,
  instrumentLocked,
  onResetInstrumentProfile,
  neuralAssistEnabled = true,
  onToggleNeuralAssist,
  cableAutoTuneEnabled = true,
  onToggleCableAutoTune,
  onResetNeuralAdapter,
  onSaveQaClip,
  lastQaExportStatus = null,
  showAcousticDebug,
  onToggleAcousticDebug,
  onOpenCalibrator,
  onOpenSimLab,
}) => {
  return (
    <Modal visible={visible} transparent animationType="fade" onRequestClose={onClose}>
      <View style={styles.backdrop}>
        <Pressable style={StyleSheet.absoluteFill} onPress={onClose} />
        <View style={styles.sheet}>
          <View style={styles.header}>
            <View style={{ flex: 1 }}>
              <Text style={styles.title}>⚙️ Settings & Studio Tools</Text>
              <Text style={styles.subtitle}>
                Flow feel, display toggles, microphone & instrument lock, and lab tools
              </Text>
            </View>
            <Pressable onPress={onClose} style={styles.closeBtn}>
              <Text style={styles.closeText}>Done</Text>
            </Pressable>
          </View>

          <ScrollView contentContainerStyle={styles.body} showsVerticalScrollIndicator={false}>
            {/* Section 1: Flow Mode & Rhythm */}
            <Text style={styles.sectionTitle}>FLOW MODE & RHYTHM</Text>
            <View style={styles.card}>
              <View style={styles.row}>
                <View style={styles.rowText}>
                  <Text style={styles.rowLabel}>Tempo (BPM)</Text>
                  <Text style={styles.rowHint}>Song default: {defaultBpm} BPM</Text>
                </View>
                <View style={styles.stepper}>
                  <Pressable onPress={() => onAdjustBpm(-5)} style={styles.stepBtn}>
                    <Text style={styles.stepBtnText}>−5</Text>
                  </Pressable>
                  <Pressable onPress={onResetBpm} style={styles.bpmReadout}>
                    <Text style={styles.bpmReadoutText}>{bpm}</Text>
                  </Pressable>
                  <Pressable onPress={() => onAdjustBpm(5)} style={styles.stepBtn}>
                    <Text style={styles.stepBtnText}>+5</Text>
                  </Pressable>
                </View>
              </View>

              <View style={styles.divider} />

              <View style={styles.row}>
                <View style={styles.rowText}>
                  <Text style={styles.rowLabel}>Flow Lead-In Count</Text>
                  <Text style={styles.rowHint}>Prep beat countdown before Measure 1</Text>
                </View>
                <View style={styles.segRow}>
                  {([0, 1, 2] as const).map((bars) => {
                    const active = leadInMeasures === bars;
                    return (
                      <Pressable
                        key={bars}
                        onPress={() => onChangeLeadInMeasures(bars)}
                        style={[styles.segBtn, active && styles.segBtnActive]}
                      >
                        <Text style={[styles.segText, active && styles.segTextActive]}>
                          {bars === 0 ? 'Off' : `${bars} Bar${bars > 1 ? 's' : ''}`}
                        </Text>
                      </Pressable>
                    );
                  })}
                </View>
              </View>

              <View style={styles.divider} />

              <View style={styles.row}>
                <View style={styles.rowText}>
                  <Text style={styles.rowLabel}>Elastic Flow Catch-Up</Text>
                  <Text style={styles.rowHint}>
                    Never pauses between lines while hitting; only waits gently if you fall ≥2
                    beats behind
                  </Text>
                </View>
                <Pressable
                  onPress={onToggleElasticFlow}
                  style={[styles.togglePill, elasticFlow && styles.togglePillOn]}
                >
                  <Text style={[styles.toggleText, elasticFlow && styles.toggleTextOn]}>
                    {elasticFlow ? 'ON' : 'OFF'}
                  </Text>
                </Pressable>
              </View>

              <View style={styles.divider} />

              <View style={styles.row}>
                <View style={styles.rowText}>
                  <Text style={styles.rowLabel}>Metronome Click</Text>
                  <Text style={styles.rowHint}>Audible beat click during Flow Mode</Text>
                </View>
                <Pressable
                  onPress={onToggleMetronome}
                  style={[styles.togglePill, metronomeOn && styles.togglePillOn]}
                >
                  <Text style={[styles.toggleText, metronomeOn && styles.toggleTextOn]}>
                    {metronomeOn ? 'ON' : 'OFF'}
                  </Text>
                </Pressable>
              </View>
            </View>

            {/* Section 2: Sheet & Highway Display */}
            <Text style={styles.sectionTitle}>DISPLAY & NOTE COLORS</Text>
            <View style={styles.card}>
              <View style={styles.row}>
                <View style={styles.rowText}>
                  <Text style={styles.rowLabel}>Note Color Mode</Text>
                  <Text style={styles.rowHint}>
                    Syncs Grand Staff, Note Highway, Free Play & Keys (QMG Lesson Book palette)
                  </Text>
                </View>
                <View style={styles.segRow}>
                  {(
                    [
                      ['qmg', '🌈 Book'],
                      ['hands', '👐 Hands'],
                      ['classic', '⚫ Ink'],
                    ] as const
                  ).map(([cm, label]) => {
                    const active = noteColorMode === cm;
                    return (
                      <Pressable
                        key={cm}
                        onPress={() => onChangeNoteColorMode(cm)}
                        style={[styles.segBtn, active && styles.segBtnActive]}
                      >
                        <Text style={[styles.segText, active && styles.segTextActive]}>
                          {label}
                        </Text>
                      </Pressable>
                    );
                  })}
                </View>
              </View>

              <View style={styles.divider} />

              <View style={styles.chipWrap}>
                <Pressable
                  onPress={onToggleNoteLabels}
                  style={[styles.chipBtn, showNoteLabels && styles.chipBtnActive]}
                >
                  <Text style={[styles.chipText, showNoteLabels && styles.chipTextActive]}>
                    {showNoteLabels ? '✓ Note Names' : 'Note Names'}
                  </Text>
                </Pressable>
                <Pressable
                  onPress={onToggleFingers}
                  style={[styles.chipBtn, showFingers && styles.chipBtnActive]}
                >
                  <Text style={[styles.chipText, showFingers && styles.chipTextActive]}>
                    {showFingers ? '✓ Finger #s' : 'Finger #s'}
                  </Text>
                </Pressable>
                <Pressable
                  onPress={onToggleKeyboard}
                  disabled={keyboardLockedOn}
                  style={[
                    styles.chipBtn,
                    (showKeyboard || keyboardLockedOn) && styles.chipBtnActive,
                    keyboardLockedOn && { opacity: 0.65 },
                  ]}
                >
                  <Text
                    style={[
                      styles.chipText,
                      (showKeyboard || keyboardLockedOn) && styles.chipTextActive,
                    ]}
                  >
                    {keyboardLockedOn
                      ? '🎹 Keys (Highway)'
                      : showKeyboard
                        ? '✓ On-Screen Keys'
                        : 'On-Screen Keys'}
                  </Text>
                </Pressable>
                {canShowReviewStamps && (
                  <Pressable
                    onPress={onToggleReviewStamps}
                    style={[styles.chipBtn, showReviewStamps && styles.chipBtnActive]}
                  >
                    <Text style={[styles.chipText, showReviewStamps && styles.chipTextActive]}>
                      {showReviewStamps ? '✓ Review Marks' : 'Review Marks'}
                    </Text>
                  </Pressable>
                )}
              </View>
            </View>

            {/* Section 3: Audio Input & Room Speech Filter */}
            <Text style={styles.sectionTitle}>AUDIO INPUT & VOICE REJECTION</Text>
            <View style={styles.card}>
              <View style={styles.row}>
                <View style={styles.rowText}>
                  <Text style={styles.rowLabel}>Input Source</Text>
                  <Text style={styles.rowHint}>
                    {midiDeviceCount > 0
                      ? `USB/BLE MIDI: ${midiDeviceNames.join(', ')}`
                      : 'Acoustic Mic active (plug USB/BLE MIDI anytime)'}
                  </Text>
                  {midiDiagSummary ? (
                    <Text style={[styles.rowHint, { color: '#64748B', fontSize: 10.5, marginTop: 2 }]}>
                      {midiDiagSummary}
                    </Text>
                  ) : null}
                  {onRescanMidi && (
                    <Pressable
                      onPress={onRescanMidi}
                      style={[styles.secondaryBtn, { alignSelf: 'flex-start', marginTop: 6 }]}
                      accessibilityLabel="Rescan USB MIDI devices"
                    >
                      <Text style={styles.secondaryBtnText}>↻ Rescan USB/BLE MIDI</Text>
                    </Pressable>
                  )}
                </View>
                <View style={styles.segRow}>
                  {(['mic', 'midi', 'dual'] as const).map((m) => {
                    const active = inputMode === m;
                    const disabled = m !== 'mic' && midiDeviceCount === 0;
                    return (
                      <Pressable
                        key={m}
                        disabled={disabled}
                        onPress={() => onChangeInputMode(m)}
                        style={[
                          styles.segBtn,
                          active && styles.segBtnActive,
                          disabled && { opacity: 0.35 },
                        ]}
                      >
                        <Text style={[styles.segText, active && styles.segTextActive]}>
                          {m === 'mic' ? '🎤 Mic' : m === 'midi' ? '🎹 MIDI' : '🔬 Dual'}
                        </Text>
                      </Pressable>
                    );
                  })}
                </View>
              </View>

              {onChangeDecoderMode && (
                <>
                  <View style={styles.divider} />
                  <View style={styles.row}>
                    <View style={styles.rowText}>
                      <Text style={styles.rowLabel}>Listening Engine</Text>
                      <Text style={styles.rowHint}>
                        Tier 1.5 Causal GRU (real pianos & noisy rooms) or Classic Hybrid DSP
                      </Text>
                    </View>
                    <View style={styles.segRow}>
                      {(['neural_primary', 'hybrid_heuristic'] as const).map((dm) => {
                        const active = decoderMode === dm;
                        return (
                          <Pressable
                            key={dm}
                            onPress={() => onChangeDecoderMode(dm)}
                            style={[styles.segBtn, active && styles.segBtnActive]}
                          >
                            <Text style={[styles.segText, active && styles.segTextActive]}>
                              {dm === 'neural_primary' ? '⚡ Tier 1.5' : 'Hybrid'}
                            </Text>
                          </Pressable>
                        );
                      })}
                    </View>
                  </View>
                </>
              )}

              <View style={styles.divider} />

              <View style={styles.row}>
                <View style={styles.rowText}>
                  <Text style={styles.rowLabel}>Talker / Speech Filter</Text>
                  <Text style={styles.rowHint}>
                    Blocks nearby voices & locks onto your instrument’s harmonic signature
                  </Text>
                </View>
                <View style={styles.segRow}>
                  {(['auto', 'strict', 'off'] as const).map((vr) => {
                    const active = voiceRejectionMode === vr;
                    return (
                      <Pressable
                        key={vr}
                        onPress={() => onChangeVoiceRejectionMode(vr)}
                        style={[styles.segBtn, active && styles.segBtnActive]}
                      >
                        <Text style={[styles.segText, active && styles.segTextActive]}>
                          {vr === 'auto' ? 'Auto' : vr === 'strict' ? 'Strict' : 'Off'}
                        </Text>
                      </Pressable>
                    );
                  })}
                </View>
              </View>

              <View style={styles.divider} />

              <View style={styles.row}>
                <View style={styles.rowText}>
                  <Text style={styles.rowLabel}>Learned Instrument Lock</Text>
                  <Text style={styles.rowHint}>
                    {instrumentLocked
                      ? `🔒 ${instrumentLabel} (${instrumentSamples} notes learned)`
                      : `Learning your instrument live (${instrumentSamples}/3 clean notes)`}
                  </Text>
                </View>
                <Pressable onPress={onResetInstrumentProfile} style={styles.secondaryBtn}>
                  <Text style={styles.secondaryBtnText}>Re-Learn</Text>
                </Pressable>
              </View>

              {onToggleNeuralAssist && (
                <>
                  <View style={styles.divider} />
                  <View style={styles.row}>
                    <View style={styles.rowText}>
                      <Text style={styles.rowLabel}>🧠 Neural Polyphonic Head</Text>
                      <Text style={styles.rowHint}>
                        Hardware-accelerated CQT + pitch-context net for dense chords & talker rejection
                      </Text>
                    </View>
                    <Pressable
                      onPress={onToggleNeuralAssist}
                      style={[styles.togglePill, neuralAssistEnabled && styles.togglePillOn]}
                    >
                      <Text style={[styles.toggleText, neuralAssistEnabled && styles.toggleTextOn]}>
                        {neuralAssistEnabled ? 'ON' : 'OFF'}
                      </Text>
                    </Pressable>
                  </View>
                </>
              )}

              {onToggleCableAutoTune && (
                <>
                  <View style={styles.divider} />
                  <View style={styles.row}>
                    <View style={styles.rowText}>
                      <Text style={styles.rowLabel}>🎚️ Cable Linear Input-Layer Tune</Text>
                      <Text style={styles.rowHint}>
                        Live room/piano EQ adaptation during 🔬 Dual mode (USB-MIDI + Mic)
                      </Text>
                    </View>
                    <View style={{ flexDirection: 'row', alignItems: 'center', gap: 6 }}>
                      {onResetNeuralAdapter && (
                        <Pressable onPress={onResetNeuralAdapter} style={styles.secondaryBtn}>
                          <Text style={styles.secondaryBtnText}>Reset</Text>
                        </Pressable>
                      )}
                      <Pressable
                        onPress={onToggleCableAutoTune}
                        style={[styles.togglePill, cableAutoTuneEnabled && styles.togglePillOn]}
                      >
                        <Text style={[styles.toggleText, cableAutoTuneEnabled && styles.toggleTextOn]}>
                          {cableAutoTuneEnabled ? 'ON' : 'OFF'}
                        </Text>
                      </Pressable>
                    </View>
                  </View>
                </>
              )}
            </View>

            {/* Section 4: Advanced Studio Tools (previously cluttering Top Bar) */}
            <Text style={styles.sectionTitle}>CALIBRATION & DIAGNOSTICS</Text>
            <View style={styles.card}>
              <View style={styles.toolsGrid}>
                <Pressable
                  onPress={() => {
                    onClose();
                    onOpenCalibrator();
                  }}
                  style={styles.toolBtn}
                >
                  <Text style={styles.toolIcon}>🎚️</Text>
                  <Text style={styles.toolTitle}>Mic Calibrator</Text>
                  <Text style={styles.toolHint}>Room noise & gain check</Text>
                </Pressable>

                <Pressable
                  onPress={() => {
                    onClose();
                    onOpenSimLab();
                  }}
                  style={styles.toolBtn}
                >
                  <Text style={styles.toolIcon}>🧪</Text>
                  <Text style={styles.toolTitle}>Acoustic Sim Lab</Text>
                  <Text style={styles.toolHint}>Synthetic DSP stress tests</Text>
                </Pressable>

                <Pressable
                  onPress={onToggleAcousticDebug}
                  style={[styles.toolBtn, showAcousticDebug && styles.toolBtnActive]}
                >
                  <Text style={styles.toolIcon}>📊</Text>
                  <Text style={styles.toolTitle}>
                    Debug Overlay {showAcousticDebug ? 'ON' : 'OFF'}
                  </Text>
                  <Text style={styles.toolHint}>Live f0, vDSP & Dual EQ</Text>
                </Pressable>

                {onSaveQaClip && (
                  <Pressable onPress={onSaveQaClip} style={styles.toolBtn}>
                    <Text style={styles.toolIcon}>🎙️</Text>
                    <Text style={styles.toolTitle}>Save 12s QA Clip</Text>
                    <Text style={styles.toolHint}>
                      {lastQaExportStatus ?? 'Export WAV + MIDI log'}
                    </Text>
                  </Pressable>
                )}
              </View>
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
    backgroundColor: 'rgba(2, 6, 23, 0.78)',
    justifyContent: 'center',
    alignItems: 'center',
    padding: 16,
  },
  sheet: {
    width: '100%',
    maxWidth: 620,
    maxHeight: '88%',
    backgroundColor: '#0F172A',
    borderRadius: 18,
    borderWidth: 1,
    borderColor: '#334155',
    overflow: 'hidden',
  },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingHorizontal: 18,
    paddingVertical: 14,
    borderBottomWidth: 1,
    borderBottomColor: '#1E293B',
    gap: 10,
  },
  title: {
    color: '#F8FAFC',
    fontSize: 17,
    fontWeight: '900',
  },
  subtitle: {
    color: '#94A3B8',
    fontSize: 11.5,
    marginTop: 2,
  },
  closeBtn: {
    backgroundColor: '#2563EB',
    paddingHorizontal: 14,
    paddingVertical: 7,
    borderRadius: 999,
  },
  closeText: {
    color: '#FFFFFF',
    fontSize: 12.5,
    fontWeight: '800',
  },
  body: {
    padding: 16,
    gap: 10,
  },
  sectionTitle: {
    color: '#64748B',
    fontSize: 10.5,
    fontWeight: '900',
    letterSpacing: 0.8,
    marginTop: 4,
    marginLeft: 2,
  },
  card: {
    backgroundColor: '#111C31',
    borderRadius: 14,
    borderWidth: 1,
    borderColor: '#1E293B',
    padding: 12,
    gap: 10,
  },
  row: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 12,
  },
  rowText: {
    flex: 1,
    minWidth: 0,
  },
  rowLabel: {
    color: '#F8FAFC',
    fontSize: 13.5,
    fontWeight: '800',
  },
  rowHint: {
    color: '#94A3B8',
    fontSize: 11,
    marginTop: 1,
    lineHeight: 15,
  },
  divider: {
    height: 1,
    backgroundColor: '#1E293B',
  },
  stepper: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
  },
  stepBtn: {
    backgroundColor: '#1E293B',
    borderWidth: 1,
    borderColor: '#334155',
    paddingHorizontal: 10,
    paddingVertical: 5,
    borderRadius: 8,
  },
  stepBtnText: {
    color: '#E2E8F0',
    fontSize: 12,
    fontWeight: '800',
  },
  bpmReadout: {
    backgroundColor: '#0B1325',
    borderWidth: 1,
    borderColor: '#334155',
    paddingHorizontal: 12,
    paddingVertical: 5,
    borderRadius: 8,
    minWidth: 48,
    alignItems: 'center',
  },
  bpmReadoutText: {
    color: '#F8FAFC',
    fontSize: 13,
    fontWeight: '900',
  },
  segRow: {
    flexDirection: 'row',
    backgroundColor: '#0B1325',
    borderRadius: 10,
    padding: 2,
    borderWidth: 1,
    borderColor: '#1E293B',
  },
  segBtn: {
    paddingHorizontal: 9,
    paddingVertical: 5,
    borderRadius: 8,
  },
  segBtnActive: {
    backgroundColor: '#2563EB',
  },
  segText: {
    color: '#94A3B8',
    fontSize: 11.5,
    fontWeight: '800',
  },
  segTextActive: {
    color: '#FFFFFF',
  },
  togglePill: {
    backgroundColor: '#1E293B',
    borderWidth: 1,
    borderColor: '#334155',
    paddingHorizontal: 14,
    paddingVertical: 6,
    borderRadius: 999,
    minWidth: 58,
    alignItems: 'center',
  },
  togglePillOn: {
    backgroundColor: '#065F46',
    borderColor: '#10B981',
  },
  toggleText: {
    color: '#94A3B8',
    fontSize: 11.5,
    fontWeight: '900',
  },
  toggleTextOn: {
    color: '#A7F3D0',
  },
  chipWrap: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 8,
  },
  chipBtn: {
    backgroundColor: '#0B1325',
    borderWidth: 1,
    borderColor: '#334155',
    paddingHorizontal: 11,
    paddingVertical: 6,
    borderRadius: 999,
  },
  chipBtnActive: {
    backgroundColor: '#1E3A8A',
    borderColor: '#60A5FA',
  },
  chipText: {
    color: '#94A3B8',
    fontSize: 12,
    fontWeight: '800',
  },
  chipTextActive: {
    color: '#EFF6FF',
  },
  secondaryBtn: {
    backgroundColor: '#1E293B',
    borderWidth: 1,
    borderColor: '#475569',
    paddingHorizontal: 11,
    paddingVertical: 6,
    borderRadius: 9,
  },
  secondaryBtnText: {
    color: '#E2E8F0',
    fontSize: 11.5,
    fontWeight: '800',
  },
  toolsGrid: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 8,
  },
  toolBtn: {
    flex: 1,
    minWidth: 140,
    backgroundColor: '#0B1325',
    borderWidth: 1,
    borderColor: '#334155',
    borderRadius: 12,
    padding: 10,
    gap: 2,
  },
  toolBtnActive: {
    backgroundColor: '#172554',
    borderColor: '#38BDF8',
  },
  toolIcon: {
    fontSize: 18,
    marginBottom: 2,
  },
  toolTitle: {
    color: '#F8FAFC',
    fontSize: 12.5,
    fontWeight: '900',
  },
  toolHint: {
    color: '#94A3B8',
    fontSize: 10.5,
  },
});
