import React from 'react';
import { Modal, Pressable, ScrollView, StyleSheet, Text, View } from 'react-native';
import { SessionSummary } from '../engine/practiceEngine';

interface SessionSummaryModalProps {
  summary: SessionSummary | null;
  onClose: () => void;
  onReplay: () => void;
  onSwitchWaitMode: () => void;
}

const CATEGORY_COLORS = {
  praise: { bg: '#064E3B', border: '#10B981', text: '#A7F3D0', badge: 'WIN' },
  pitch: { bg: '#3B1C32', border: '#F43F5E', text: '#FECDD3', badge: 'PITCH' },
  timing: { bg: '#451A03', border: '#F59E0B', text: '#FDE68A', badge: 'RHYTHM' },
  technique: { bg: '#172554', border: '#38BDF8', text: '#BAE6FD', badge: 'TIP' },
};

export const SessionSummaryModal: React.FC<SessionSummaryModalProps> = ({
  summary,
  onClose,
  onReplay,
  onSwitchWaitMode,
}) => {
  if (!summary) return null;

  return (
    <Modal visible transparent animationType="fade" onRequestClose={onClose}>
      <View style={styles.backdrop}>
        <View style={styles.card}>
          <View style={styles.header}>
            <View>
              <Text style={styles.eyebrow}>PIANO BUDDY COACH</Text>
              <Text style={styles.title}>{summary.songTitle}</Text>
            </View>
            <View style={styles.xpPill}>
              <Text style={styles.xpText}>+{summary.xpEarned} XP</Text>
            </View>
          </View>

          <View style={styles.metricsRow}>
            <View style={styles.metricBox}>
              <Text style={styles.metricVal}>{summary.accuracyPct}%</Text>
              <Text style={styles.metricLbl}>Accuracy</Text>
            </View>
            <View style={styles.metricBox}>
              <Text style={styles.metricVal}>
                {summary.hitNotes}/{summary.totalNotes}
              </Text>
              <Text style={styles.metricLbl}>Notes Hit</Text>
            </View>
            <View style={styles.metricBox}>
              <Text style={styles.metricVal}>{summary.bestStreak}</Text>
              <Text style={styles.metricLbl}>Best Streak</Text>
            </View>
            {summary.mode === 'flow' && (
              <View style={styles.metricBox}>
                <Text style={styles.metricVal}>
                  {summary.avgTimingOffsetMs >= 0 ? '+' : ''}
                  {summary.avgTimingOffsetMs}ms
                </Text>
                <Text style={styles.metricLbl}>Avg Timing</Text>
              </View>
            )}
          </View>

          <ScrollView style={styles.tipsScroll} contentContainerStyle={styles.tipsList}>
            {summary.tips.map((tip) => {
              const pal = CATEGORY_COLORS[tip.category];
              return (
                <View
                  key={tip.id}
                  style={[styles.tipCard, { backgroundColor: pal.bg, borderColor: pal.border }]}
                >
                  <View style={styles.tipTop}>
                    <Text style={[styles.tipBadge, { color: pal.border }]}>{pal.badge}</Text>
                    <Text style={[styles.tipTitle, { color: pal.text }]}>{tip.title}</Text>
                  </View>
                  <Text style={styles.tipDetail}>{tip.detail}</Text>
                </View>
              );
            })}
          </ScrollView>

          <View style={styles.actions}>
            {summary.mode === 'flow' && summary.accuracyPct < 92 && (
              <Pressable onPress={onSwitchWaitMode} style={styles.secondaryBtn}>
                <Text style={styles.secondaryBtnText}>Drill in Wait Mode</Text>
              </Pressable>
            )}
            <Pressable onPress={onReplay} style={styles.primaryBtn}>
              <Text style={styles.primaryBtnText}>Play Again</Text>
            </Pressable>
            <Pressable onPress={onClose} style={styles.ghostBtn}>
              <Text style={styles.ghostBtnText}>Close</Text>
            </Pressable>
          </View>
        </View>
      </View>
    </Modal>
  );
};

const styles = StyleSheet.create({
  backdrop: {
    flex: 1,
    backgroundColor: 'rgba(6, 10, 18, 0.78)',
    justifyContent: 'center',
    alignItems: 'center',
    padding: 20,
  },
  card: {
    width: '100%',
    maxWidth: 560,
    maxHeight: '90%',
    backgroundColor: '#111827',
    borderRadius: 20,
    borderWidth: 1,
    borderColor: '#334155',
    padding: 20,
  },
  header: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginBottom: 14,
  },
  eyebrow: {
    color: '#F59E0B',
    fontSize: 11,
    fontWeight: '800',
    letterSpacing: 1.1,
  },
  title: {
    color: '#F8FAFC',
    fontSize: 20,
    fontWeight: '800',
    marginTop: 2,
  },
  xpPill: {
    backgroundColor: '#78350F',
    borderColor: '#F59E0B',
    borderWidth: 1,
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: 999,
  },
  xpText: {
    color: '#FDE68A',
    fontSize: 14,
    fontWeight: '800',
  },
  metricsRow: {
    flexDirection: 'row',
    gap: 10,
    marginBottom: 14,
  },
  metricBox: {
    flex: 1,
    backgroundColor: '#1E293B',
    borderRadius: 12,
    paddingVertical: 10,
    paddingHorizontal: 8,
    alignItems: 'center',
  },
  metricVal: {
    color: '#F8FAFC',
    fontSize: 18,
    fontWeight: '800',
  },
  metricLbl: {
    color: '#94A3B8',
    fontSize: 11,
    fontWeight: '600',
    marginTop: 2,
  },
  tipsScroll: {
    maxHeight: 220,
    marginBottom: 14,
  },
  tipsList: {
    gap: 8,
  },
  tipCard: {
    borderRadius: 12,
    borderWidth: 1,
    padding: 12,
  },
  tipTop: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    marginBottom: 4,
  },
  tipBadge: {
    fontSize: 10,
    fontWeight: '900',
    letterSpacing: 0.8,
  },
  tipTitle: {
    fontSize: 13.5,
    fontWeight: '800',
    flex: 1,
  },
  tipDetail: {
    color: '#E2E8F0',
    fontSize: 12.5,
    lineHeight: 17,
  },
  actions: {
    flexDirection: 'row',
    justifyContent: 'flex-end',
    gap: 10,
  },
  primaryBtn: {
    backgroundColor: '#F59E0B',
    paddingHorizontal: 18,
    paddingVertical: 10,
    borderRadius: 10,
  },
  primaryBtnText: {
    color: '#0F172A',
    fontWeight: '800',
    fontSize: 13.5,
  },
  secondaryBtn: {
    backgroundColor: '#1D4ED8',
    paddingHorizontal: 14,
    paddingVertical: 10,
    borderRadius: 10,
  },
  secondaryBtnText: {
    color: '#F8FAFC',
    fontWeight: '700',
    fontSize: 13,
  },
  ghostBtn: {
    backgroundColor: '#1E293B',
    paddingHorizontal: 14,
    paddingVertical: 10,
    borderRadius: 10,
  },
  ghostBtnText: {
    color: '#CBD5E1',
    fontWeight: '700',
    fontSize: 13,
  },
});
