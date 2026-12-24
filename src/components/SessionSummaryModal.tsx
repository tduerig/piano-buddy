import React from 'react';
import {
  Modal,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  View,
  useWindowDimensions,
} from 'react-native';
import { SessionGrade, SessionSummary } from '../engine/practiceEngine';

interface SessionSummaryModalProps {
  summary: SessionSummary | null;
  onClose: () => void;
  onReplay: () => void;
  onSwitchWaitMode: () => void;
  onReviewOnSheet: () => void;
}

const CATEGORY_COLORS = {
  praise: { bg: '#064E3B', border: '#10B981', text: '#A7F3D0', badge: 'WIN' },
  pitch: { bg: '#3B1C32', border: '#F43F5E', text: '#FECDD3', badge: 'PITCH' },
  timing: { bg: '#451A03', border: '#F59E0B', text: '#FDE68A', badge: 'RHYTHM' },
  technique: { bg: '#172554', border: '#38BDF8', text: '#BAE6FD', badge: 'TIP' },
};

const GRADE_STYLE: Record<
  SessionGrade,
  { bg: string; border: string; text: string; label: string }
> = {
  S: { bg: '#78350F', border: '#FBBF24', text: '#FEF08A', label: 'SPOTLESS' },
  A: { bg: '#064E3B', border: '#10B981', text: '#6EE7B7', label: 'GREAT' },
  B: { bg: '#1E3A8A', border: '#38BDF8', text: '#BAE6FD', label: 'SOLID' },
  C: { bg: '#4C1D95', border: '#A78BFA', text: '#DDD6FE', label: 'KEEP GOING' },
  D: { bg: '#4C0519', border: '#FB7185', text: '#FECDD3', label: 'PRACTICE' },
};

export const SessionSummaryModal: React.FC<SessionSummaryModalProps> = ({
  summary,
  onClose,
  onReplay,
  onSwitchWaitMode,
  onReviewOnSheet,
}) => {
  const { height: winHeight, width: winWidth } = useWindowDimensions();
  const [activeTab, setActiveTab] = React.useState<'tips' | 'breakdown'>('tips');

  React.useEffect(() => {
    if (!summary) return;
    // Automatically open Note Breakdown whenever grade is below A so the user sees exact causes immediately
    setActiveTab(summary.grade === 'S' || summary.grade === 'A' ? 'tips' : 'breakdown');
  }, [summary]);

  if (!summary) return null;

  const isCompact = winHeight < 470 || winWidth < 760;
  const gradePal = GRADE_STYLE[summary.grade];
  const hasDurationIssues = summary.shortNotes > 0 || summary.longNotes > 0;
  const reviewMarkTotal = summary.wrongNoteCount + summary.shortNotes + summary.longNotes;

  const accColor =
    summary.accuracyPct >= 90
      ? '#34D399'
      : summary.accuracyPct >= 75
        ? '#FBBF24'
        : '#FB7185';
  const confColor =
    summary.avgMicConfidencePct >= 75
      ? '#34D399'
      : summary.avgMicConfidencePct >= 50
        ? '#FBBF24'
        : '#FB7185';

  return (
    <Modal visible transparent animationType="fade" onRequestClose={onClose}>
      <View style={[styles.backdrop, isCompact && styles.backdropCompact]}>
        <View style={[styles.card, isCompact && styles.cardCompact]}>
          {/* Header with Hero Grade Badge + Title + XP */}
          <View style={[styles.header, isCompact && styles.headerCompact]}>
            <View style={styles.headerLeft}>
              <View
                style={[
                  styles.gradeBox,
                  isCompact && styles.gradeBoxCompact,
                  { backgroundColor: gradePal.bg, borderColor: gradePal.border },
                ]}
              >
                <Text
                  style={[
                    styles.gradeLetter,
                    isCompact && styles.gradeLetterCompact,
                    { color: gradePal.text },
                  ]}
                >
                  {summary.grade}
                </Text>
              </View>
              <View style={styles.headerTitles}>
                <Text style={styles.eyebrow}>
                  PIANO BUDDY COACH • {gradePal.label}
                </Text>
                <Text
                  style={[styles.title, isCompact && styles.titleCompact]}
                  numberOfLines={1}
                >
                  {summary.songTitle}
                </Text>
              </View>
            </View>

            <View style={styles.xpPill}>
              <Text style={styles.xpText}>+{summary.xpEarned} XP</Text>
            </View>
          </View>

          {/* Primary Metrics Row: Honest Accuracy, Score, Max Combo / Peak Multiplier, Wrong Notes */}
          <View style={[styles.metricsRow, isCompact && styles.metricsRowCompact]}>
            <View style={[styles.metricBox, isCompact && styles.metricBoxCompact]}>
              <Text style={[styles.metricVal, isCompact && styles.metricValCompact, { color: accColor }]}>
                {summary.accuracyPct}%
              </Text>
              <Text style={styles.metricLbl}>Accuracy</Text>
            </View>

            <View style={[styles.metricBox, isCompact && styles.metricBoxCompact]}>
              <Text style={[styles.metricVal, isCompact && styles.metricValCompact, styles.scoreVal]}>
                {summary.score.toLocaleString()}
              </Text>
              <Text style={styles.metricLbl}>Score</Text>
            </View>

            <View style={[styles.metricBox, isCompact && styles.metricBoxCompact]}>
              <Text style={[styles.metricVal, isCompact && styles.metricValCompact, styles.comboVal]}>
                {summary.maxCombo}
                <Text style={styles.multSuffix}> • {summary.peakMultiplier}×</Text>
              </Text>
              <Text style={styles.metricLbl}>Max Combo</Text>
            </View>

            <View style={[styles.metricBox, isCompact && styles.metricBoxCompact]}>
              <Text
                style={[
                  styles.metricVal,
                  isCompact && styles.metricValCompact,
                  summary.wrongNoteCount > 0 ? styles.wrongVal : styles.cleanVal,
                ]}
              >
                {summary.wrongNoteCount}
              </Text>
              <Text style={styles.metricLbl}>Wrong Notes</Text>
            </View>
          </View>

          {/* Diagnostics Strip: Hits, Missed Repeats, Mic Confidence, Duration, Avg Timing */}
          <View style={[styles.detailStrip, isCompact && styles.detailStripCompact]}>
            <View style={styles.detailPill}>
              <Text style={styles.detailLabel}>HITS</Text>
              <Text style={styles.detailValue}>
                {summary.hitNotes}/{summary.totalNotes}
              </Text>
            </View>

            <View style={styles.detailPill}>
              <Text style={styles.detailLabel}>MISSED REPEATS</Text>
              <Text
                style={[
                  styles.detailValue,
                  summary.missedRepeats > 0 ? styles.wrongVal : styles.cleanVal,
                ]}
              >
                {summary.missedRepeats}
              </Text>
            </View>

            <View style={styles.detailPill}>
              <Text style={styles.detailLabel}>MIC CONFIDENCE</Text>
              <Text style={[styles.detailValue, { color: confColor }]}>
                {summary.avgMicConfidencePct}%
              </Text>
            </View>

            <View style={styles.detailPill}>
              <Text style={styles.detailLabel}>DURATION</Text>
              {!hasDurationIssues ? (
                <Text style={styles.durGoodText}>✓ Balanced</Text>
              ) : (
                <View style={styles.durBadgesRow}>
                  {summary.shortNotes > 0 && (
                    <Text style={styles.durShortText}>▲ {summary.shortNotes} Short</Text>
                  )}
                  {summary.longNotes > 0 && (
                    <Text style={styles.durLongText}>━ {summary.longNotes} Long</Text>
                  )}
                </View>
              )}
            </View>

            {summary.mode === 'flow' && (
              <View style={styles.detailPill}>
                <Text style={styles.detailLabel}>AVG TIMING</Text>
                <Text style={styles.detailValue}>
                  {summary.avgTimingOffsetMs >= 0 ? '+' : ''}
                  {summary.avgTimingOffsetMs}ms
                </Text>
              </View>
            )}
          </View>

          {/* Segmented Tabs: Coach Tips vs Per-Note Breakdown */}
          <View style={styles.tabRow}>
            <Pressable
              onPress={() => setActiveTab('tips')}
              style={[styles.tabBtn, activeTab === 'tips' && styles.tabBtnActive]}
            >
              <Text style={[styles.tabText, activeTab === 'tips' && styles.tabTextActive]}>
                Coach Tips ({summary.tips.length})
              </Text>
            </Pressable>
            <Pressable
              onPress={() => setActiveTab('breakdown')}
              style={[styles.tabBtn, activeTab === 'breakdown' && styles.tabBtnActive]}
            >
              <Text style={[styles.tabText, activeTab === 'breakdown' && styles.tabTextActive]}>
                Note Breakdown ({summary.noteBreakdown.length})
              </Text>
            </Pressable>
          </View>

          {/* Scrollable Tab Content */}
          {activeTab === 'tips' ? (
            <ScrollView
              style={[styles.tipsScroll, isCompact && styles.tipsScrollCompact]}
              contentContainerStyle={styles.tipsList}
            >
              {summary.tips.map((tip) => {
                const pal = CATEGORY_COLORS[tip.category];
                return (
                  <View
                    key={tip.id}
                    style={[
                      styles.tipCard,
                      isCompact && styles.tipCardCompact,
                      { backgroundColor: pal.bg, borderColor: pal.border },
                    ]}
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
          ) : (
            <ScrollView
              style={[styles.tipsScroll, isCompact && styles.tipsScrollCompact]}
              contentContainerStyle={styles.breakdownList}
            >
              {summary.noteBreakdown.map((item) => {
                const isHit = item.status === 'hit';
                const isEarlyLate = item.status === 'early_late';
                const statusColor = isHit ? '#34D399' : isEarlyLate ? '#FBBF24' : '#FB7185';
                const statusLabel = isHit
                  ? '✓ Hit'
                  : isEarlyLate
                    ? `± ${item.timingDiffMs ?? 0}ms`
                    : item.isRepeat
                      ? '✕ Missed Repeat'
                      : '✕ Missed';
                return (
                  <View key={item.noteId} style={styles.breakdownRow}>
                    <Text style={styles.bdBar}>M{item.measureNum}</Text>
                    <Text style={styles.bdNote}>
                      {item.name}
                      {item.isRepeat ? ' ↻' : ''}
                    </Text>
                    <Text style={[styles.bdStatus, { color: statusColor }]}>{statusLabel}</Text>
                    <Text style={styles.bdMeta}>
                      {item.confidencePct !== undefined ? `${item.confidencePct}% mic` : '—'}
                      {item.wrongAttempts > 0 ? ` • ${item.wrongAttempts} retry` : ''}
                    </Text>
                  </View>
                );
              })}
            </ScrollView>
          )}

          {/* Action Buttons */}
          <View style={[styles.actions, isCompact && styles.actionsCompact]}>
            <Pressable
              onPress={onReviewOnSheet}
              style={[styles.reviewBtn, isCompact && styles.btnCompact]}
            >
              <Text style={styles.reviewBtnText}>
                Review on Sheet{reviewMarkTotal > 0 ? ` (${reviewMarkTotal})` : ''}
              </Text>
            </Pressable>

            <View style={styles.actionsRight}>
              {summary.mode === 'flow' && summary.accuracyPct < 92 && (
                <Pressable
                  onPress={onSwitchWaitMode}
                  style={[styles.secondaryBtn, isCompact && styles.btnCompact]}
                >
                  <Text style={styles.secondaryBtnText}>
                    {isCompact ? 'Wait Mode' : 'Drill in Wait Mode'}
                  </Text>
                </Pressable>
              )}
              <Pressable
                onPress={onReplay}
                style={[styles.primaryBtn, isCompact && styles.btnCompact]}
              >
                <Text style={styles.primaryBtnText}>Play Again</Text>
              </Pressable>
              <Pressable
                onPress={onClose}
                style={[styles.ghostBtn, isCompact && styles.btnCompact]}
              >
                <Text style={styles.ghostBtnText}>Close</Text>
              </Pressable>
            </View>
          </View>
        </View>
      </View>
    </Modal>
  );
};

const styles = StyleSheet.create({
  backdrop: {
    flex: 1,
    backgroundColor: 'rgba(6, 10, 18, 0.80)',
    justifyContent: 'center',
    alignItems: 'center',
    padding: 18,
  },
  backdropCompact: {
    padding: 8,
  },
  card: {
    width: '100%',
    maxWidth: 640,
    maxHeight: '92%',
    backgroundColor: '#111827',
    borderRadius: 20,
    borderWidth: 1,
    borderColor: '#334155',
    padding: 18,
  },
  cardCompact: {
    maxWidth: 720,
    maxHeight: '96%',
    borderRadius: 15,
    padding: 12,
  },
  header: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginBottom: 12,
    gap: 10,
  },
  headerCompact: {
    marginBottom: 8,
  },
  headerLeft: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 12,
    flex: 1,
    minWidth: 0,
  },
  gradeBox: {
    width: 48,
    height: 48,
    borderRadius: 14,
    borderWidth: 2,
    alignItems: 'center',
    justifyContent: 'center',
  },
  gradeBoxCompact: {
    width: 38,
    height: 38,
    borderRadius: 10,
  },
  gradeLetter: {
    fontSize: 24,
    fontWeight: '900',
  },
  gradeLetterCompact: {
    fontSize: 19,
  },
  headerTitles: {
    flex: 1,
    minWidth: 0,
  },
  eyebrow: {
    color: '#F59E0B',
    fontSize: 10.5,
    fontWeight: '800',
    letterSpacing: 1,
  },
  title: {
    color: '#F8FAFC',
    fontSize: 19,
    fontWeight: '800',
    marginTop: 1,
  },
  titleCompact: {
    fontSize: 15.5,
  },
  xpPill: {
    backgroundColor: '#78350F',
    borderColor: '#F59E0B',
    borderWidth: 1,
    paddingHorizontal: 11,
    paddingVertical: 5,
    borderRadius: 999,
  },
  xpText: {
    color: '#FDE68A',
    fontSize: 13,
    fontWeight: '800',
  },
  metricsRow: {
    flexDirection: 'row',
    gap: 8,
    marginBottom: 10,
  },
  metricsRowCompact: {
    gap: 6,
    marginBottom: 7,
  },
  metricBox: {
    flex: 1,
    backgroundColor: '#1E293B',
    borderRadius: 12,
    paddingVertical: 9,
    paddingHorizontal: 6,
    alignItems: 'center',
    borderWidth: 1,
    borderColor: '#2B3A52',
  },
  metricBoxCompact: {
    paddingVertical: 6,
    borderRadius: 9,
  },
  metricVal: {
    color: '#F8FAFC',
    fontSize: 18,
    fontWeight: '900',
  },
  metricValCompact: {
    fontSize: 15,
  },
  scoreVal: {
    color: '#FDE68A',
  },
  comboVal: {
    color: '#38BDF8',
  },
  multSuffix: {
    fontSize: 13,
    fontWeight: '800',
    color: '#C084FC',
  },
  wrongVal: {
    color: '#FB7185',
  },
  cleanVal: {
    color: '#34D399',
  },
  metricLbl: {
    color: '#94A3B8',
    fontSize: 10.5,
    fontWeight: '700',
    marginTop: 2,
  },
  detailStrip: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 8,
    marginBottom: 12,
  },
  detailStripCompact: {
    gap: 6,
    marginBottom: 8,
  },
  detailPill: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    backgroundColor: '#0F172A',
    borderWidth: 1,
    borderColor: '#293548',
    paddingHorizontal: 10,
    paddingVertical: 5,
    borderRadius: 8,
  },
  detailLabel: {
    color: '#64748B',
    fontSize: 9.5,
    fontWeight: '900',
    letterSpacing: 0.6,
  },
  detailValue: {
    color: '#E2E8F0',
    fontSize: 12,
    fontWeight: '800',
  },
  durBadgesRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
  },
  durGoodText: {
    color: '#34D399',
    fontSize: 12,
    fontWeight: '800',
  },
  durShortText: {
    color: '#FBBF24',
    fontSize: 12,
    fontWeight: '800',
  },
  durLongText: {
    color: '#C084FC',
    fontSize: 12,
    fontWeight: '800',
  },
  tipsScroll: {
    maxHeight: 200,
    marginBottom: 12,
  },
  tipsScrollCompact: {
    maxHeight: 96,
    marginBottom: 8,
  },
  tipsList: {
    gap: 7,
  },
  tipCard: {
    borderRadius: 12,
    borderWidth: 1,
    padding: 10,
  },
  tipCardCompact: {
    padding: 8,
    borderRadius: 9,
  },
  tipTop: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    marginBottom: 3,
  },
  tipBadge: {
    fontSize: 10,
    fontWeight: '900',
    letterSpacing: 0.8,
  },
  tipTitle: {
    fontSize: 13,
    fontWeight: '800',
    flex: 1,
  },
  tipDetail: {
    color: '#E2E8F0',
    fontSize: 12,
    lineHeight: 16.5,
  },
  actions: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    flexWrap: 'wrap',
    gap: 8,
  },
  actionsCompact: {
    gap: 6,
  },
  actionsRight: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
  },
  btnCompact: {
    paddingHorizontal: 11,
    paddingVertical: 7,
  },
  reviewBtn: {
    backgroundColor: '#4C0519',
    borderWidth: 1.2,
    borderColor: '#FB7185',
    paddingHorizontal: 14,
    paddingVertical: 9,
    borderRadius: 10,
  },
  reviewBtnText: {
    color: '#FFE4E6',
    fontWeight: '800',
    fontSize: 13,
  },
  primaryBtn: {
    backgroundColor: '#F59E0B',
    paddingHorizontal: 16,
    paddingVertical: 9,
    borderRadius: 10,
  },
  primaryBtnText: {
    color: '#0F172A',
    fontWeight: '800',
    fontSize: 13,
  },
  secondaryBtn: {
    backgroundColor: '#1D4ED8',
    paddingHorizontal: 13,
    paddingVertical: 9,
    borderRadius: 10,
  },
  secondaryBtnText: {
    color: '#F8FAFC',
    fontWeight: '700',
    fontSize: 12.5,
  },
  tabRow: {
    flexDirection: 'row',
    gap: 8,
    marginBottom: 8,
  },
  tabBtn: {
    flex: 1,
    paddingVertical: 6,
    borderRadius: 9,
    backgroundColor: '#0F172A',
    borderWidth: 1,
    borderColor: '#293548',
    alignItems: 'center',
  },
  tabBtnActive: {
    backgroundColor: '#1E3A8A',
    borderColor: '#38BDF8',
  },
  tabText: {
    color: '#94A3B8',
    fontSize: 12,
    fontWeight: '800',
  },
  tabTextActive: {
    color: '#F8FAFC',
  },
  breakdownList: {
    gap: 5,
  },
  breakdownRow: {
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: '#0F172A',
    borderRadius: 8,
    borderWidth: 1,
    borderColor: '#1E293B',
    paddingHorizontal: 10,
    paddingVertical: 6,
    gap: 8,
  },
  bdBar: {
    color: '#64748B',
    fontSize: 11,
    fontWeight: '800',
    width: 28,
  },
  bdNote: {
    color: '#F8FAFC',
    fontSize: 13,
    fontWeight: '900',
    width: 52,
  },
  bdStatus: {
    fontSize: 12,
    fontWeight: '800',
    flex: 1,
  },
  bdMeta: {
    color: '#94A3B8',
    fontSize: 11,
    fontWeight: '700',
  },
  ghostBtn: {
    backgroundColor: '#1E293B',
    paddingHorizontal: 13,
    paddingVertical: 9,
    borderRadius: 10,
  },
  ghostBtnText: {
    color: '#CBD5E1',
    fontWeight: '700',
    fontSize: 12.5,
  },
});
