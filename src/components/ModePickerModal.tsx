import React from 'react';
import { Modal, Pressable, ScrollView, StyleSheet, Text, View } from 'react-native';
import { PLAY_EXPERIENCES } from '../modes/registry';
import { PlayExperienceId } from '../modes/types';

export interface ModePickerModalProps {
  visible: boolean;
  selectedMode: PlayExperienceId;
  onSelectMode: (mode: PlayExperienceId) => void;
  onClose: () => void;
}

export const ModePickerModal: React.FC<ModePickerModalProps> = ({
  visible,
  selectedMode,
  onSelectMode,
  onClose,
}) => {
  return (
    <Modal visible={visible} transparent animationType="fade" onRequestClose={onClose}>
      <View style={styles.backdrop}>
        <Pressable style={StyleSheet.absoluteFill} onPress={onClose} />
        <View style={styles.card}>
          <View style={styles.header}>
            <View style={{ flex: 1 }}>
              <Text style={styles.title}>Choose Play Mode</Text>
              <Text style={styles.subtitle}>
                Switch how you experience any song — acoustic mic & MIDI work in every mode.
              </Text>
            </View>
            <Pressable onPress={onClose} style={styles.closeBtn}>
              <Text style={styles.closeText}>✕</Text>
            </Pressable>
          </View>

          <ScrollView contentContainerStyle={styles.list} showsVerticalScrollIndicator={false}>
            {PLAY_EXPERIENCES.map((exp) => {
              const active = exp.id === selectedMode;
              return (
                <Pressable
                  key={exp.id}
                  onPress={() => {
                    onSelectMode(exp.id);
                    onClose();
                  }}
                  style={[
                    styles.modeCard,
                    active && {
                      borderColor: exp.accentColor,
                      backgroundColor: '#13213A',
                    },
                  ]}
                >
                  <View
                    style={[
                      styles.iconCircle,
                      {
                        backgroundColor: active ? exp.accentColor : '#1E293B',
                        borderColor: exp.accentColor,
                      },
                    ]}
                  >
                    <Text style={styles.iconText}>{exp.icon}</Text>
                  </View>
                  <View style={styles.modeBody}>
                    <View style={styles.modeTitleRow}>
                      <Text style={styles.modeTitle}>{exp.title}</Text>
                      {exp.badge && (
                        <View style={[styles.badge, { backgroundColor: exp.accentColor }]}>
                          <Text style={styles.badgeText}>{exp.badge}</Text>
                        </View>
                      )}
                      {active && (
                        <View style={styles.activePill}>
                          <Text style={styles.activePillText}>ACTIVE</Text>
                        </View>
                      )}
                    </View>
                    <Text style={styles.modeTagline}>{exp.tagline}</Text>
                    <Text style={styles.modeDesc}>{exp.description}</Text>
                  </View>
                </Pressable>
              );
            })}

            <View style={styles.comingSoonBox}>
              <Text style={styles.comingSoonText}>
                ✨ Built on Piano Remora’s extensible Mode Registry — more interactive piano games
                plug straight in here!
              </Text>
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
  card: {
    width: '100%',
    maxWidth: 560,
    maxHeight: '86%',
    backgroundColor: '#0F172A',
    borderRadius: 18,
    borderWidth: 1,
    borderColor: '#334155',
    overflow: 'hidden',
  },
  header: {
    flexDirection: 'row',
    alignItems: 'flex-start',
    paddingHorizontal: 18,
    paddingVertical: 14,
    borderBottomWidth: 1,
    borderBottomColor: '#1E293B',
    gap: 10,
  },
  title: {
    color: '#F8FAFC',
    fontSize: 18,
    fontWeight: '900',
  },
  subtitle: {
    color: '#94A3B8',
    fontSize: 12,
    marginTop: 2,
  },
  closeBtn: {
    width: 30,
    height: 30,
    borderRadius: 15,
    backgroundColor: '#1E293B',
    alignItems: 'center',
    justifyContent: 'center',
  },
  closeText: {
    color: '#CBD5E1',
    fontSize: 14,
    fontWeight: '800',
  },
  list: {
    padding: 14,
    gap: 10,
  },
  modeCard: {
    flexDirection: 'row',
    alignItems: 'flex-start',
    gap: 12,
    backgroundColor: '#111C31',
    borderRadius: 14,
    borderWidth: 1.5,
    borderColor: '#1E293B',
    padding: 14,
  },
  iconCircle: {
    width: 46,
    height: 46,
    borderRadius: 14,
    borderWidth: 1.5,
    alignItems: 'center',
    justifyContent: 'center',
  },
  iconText: {
    fontSize: 22,
  },
  modeBody: {
    flex: 1,
    gap: 3,
  },
  modeTitleRow: {
    flexDirection: 'row',
    alignItems: 'center',
    flexWrap: 'wrap',
    gap: 6,
  },
  modeTitle: {
    color: '#F8FAFC',
    fontSize: 15.5,
    fontWeight: '900',
  },
  badge: {
    paddingHorizontal: 6,
    paddingVertical: 1.5,
    borderRadius: 999,
  },
  badgeText: {
    color: '#082F49',
    fontSize: 9.5,
    fontWeight: '900',
    letterSpacing: 0.4,
  },
  activePill: {
    backgroundColor: '#065F46',
    borderWidth: 1,
    borderColor: '#10B981',
    paddingHorizontal: 6,
    paddingVertical: 1.5,
    borderRadius: 999,
  },
  activePillText: {
    color: '#A7F3D0',
    fontSize: 9.5,
    fontWeight: '900',
  },
  modeTagline: {
    color: '#7DD3FC',
    fontSize: 12.5,
    fontWeight: '700',
  },
  modeDesc: {
    color: '#94A3B8',
    fontSize: 11.5,
    lineHeight: 16,
    marginTop: 2,
  },
  comingSoonBox: {
    backgroundColor: '#0B1325',
    borderRadius: 10,
    borderWidth: 1,
    borderColor: '#1E293B',
    paddingHorizontal: 12,
    paddingVertical: 9,
    marginTop: 2,
  },
  comingSoonText: {
    color: '#64748B',
    fontSize: 11,
    fontWeight: '600',
    textAlign: 'center',
  },
});
