import React, { useMemo, useState } from 'react';
import {
  Modal,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  View,
  useWindowDimensions,
} from 'react-native';
import { SessionGrade } from '../engine/practiceEngine';
import { SheetSong, songTotalBeats } from '../songs/types';

export interface SongBestStats {
  bestAccuracy?: number;
  bestScore?: number;
  bestGrade?: SessionGrade;
}

export interface SongPickerModalProps {
  visible: boolean;
  songs: SheetSong[];
  selectedSongId: string;
  bestBySong: Record<string, SongBestStats>;
  totalXp?: number;
  onSelectSong: (song: SheetSong) => void;
  onDeleteSong?: (songId: string) => void;
  onClose: () => void;
}

type DifficultyFilter = 'All' | SheetSong['difficulty'];

const DIFFICULTY_FILTERS: DifficultyFilter[] = [
  'All',
  'My Book',
  'Beginner',
  'Intermediate',
  'Chords',
  'Classical',
];

const DIFFICULTY_STYLE: Record<
  SheetSong['difficulty'],
  { bg: string; border: string; text: string }
> = {
  'My Book': { bg: '#1E1B4B', border: '#818CF8', text: '#C7D2FE' },
  Beginner: { bg: '#064E3B', border: '#10B981', text: '#6EE7B7' },
  Intermediate: { bg: '#0C4A6E', border: '#38BDF8', text: '#7DD3FC' },
  Chords: { bg: '#3B0764', border: '#C084FC', text: '#E9D5FF' },
  Classical: { bg: '#451A03', border: '#F59E0B', text: '#FDE68A' },
};

const GRADE_COLORS: Record<SessionGrade, { bg: string; border: string; text: string }> = {
  S: { bg: '#78350F', border: '#FBBF24', text: '#FEF08A' },
  A: { bg: '#064E3B', border: '#10B981', text: '#6EE7B7' },
  B: { bg: '#1E3A8A', border: '#38BDF8', text: '#BAE6FD' },
  C: { bg: '#4C1D95', border: '#A78BFA', text: '#DDD6FE' },
  D: { bg: '#4C0519', border: '#FB7185', text: '#FECDD3' },
};

function measureCountForSong(song: SheetSong): number {
  const bpmMeasure = song.timeSignature[0] * (4 / song.timeSignature[1]);
  return Math.max(1, Math.ceil(songTotalBeats(song) / bpmMeasure));
}

export const SongPickerModal: React.FC<SongPickerModalProps> = ({
  visible,
  songs,
  selectedSongId,
  bestBySong,
  totalXp,
  onSelectSong,
  onDeleteSong,
  onClose,
}) => {
  const { width: winWidth, height: winHeight } = useWindowDimensions();
  const [filter, setFilter] = useState<DifficultyFilter>('All');

  const isCompact = winHeight < 470 || winWidth < 860;
  const numCols = winWidth >= 960 ? 3 : winWidth >= 520 ? 2 : 1;

  const filteredSongs = useMemo(() => {
    if (filter === 'All') return songs;
    return songs.filter((s) => s.difficulty === filter);
  }, [filter, songs]);

  return (
    <Modal visible={visible} transparent animationType="fade" onRequestClose={onClose}>
      <View style={[styles.backdrop, isCompact && styles.backdropCompact]}>
        <View style={[styles.card, isCompact && styles.cardCompact]}>
          {/* Header */}
          <View style={[styles.header, isCompact && styles.headerCompact]}>
            <View style={styles.titleBlock}>
              <Text style={styles.eyebrow}>SONG LIBRARY</Text>
              <View style={styles.titleRow}>
                <Text style={[styles.title, isCompact && styles.titleCompact]}>
                  Choose a Piece
                </Text>
                {typeof totalXp === 'number' && totalXp > 0 && (
                  <View style={styles.xpBadge}>
                    <Text style={styles.xpBadgeText}>{totalXp.toLocaleString()} XP</Text>
                  </View>
                )}
              </View>
            </View>

            <Pressable
              onPress={onClose}
              style={styles.closeBtn}
              accessibilityLabel="Close song library"
            >
              <Text style={styles.closeBtnText}>Done</Text>
            </Pressable>
          </View>

          {/* Difficulty Filter Chips */}
          <ScrollView
            horizontal
            showsHorizontalScrollIndicator={false}
            style={styles.filterScroll}
            contentContainerStyle={styles.filterRow}
          >
            {DIFFICULTY_FILTERS.map((cat) => {
              const active = filter === cat;
              const count =
                cat === 'All'
                  ? songs.length
                  : songs.filter((s) => s.difficulty === cat).length;
              if (cat !== 'All' && count === 0) return null;
              return (
                <Pressable
                  key={cat}
                  onPress={() => setFilter(cat)}
                  style={[styles.filterChip, active && styles.filterChipActive]}
                >
                  <Text style={[styles.filterText, active && styles.filterTextActive]}>
                    {cat === 'My Book' ? `📖 ${cat} (${count})` : `${cat} (${count})`}
                  </Text>
                </Pressable>
              );
            })}
          </ScrollView>

          {/* Spacious Scrollable Song Grid */}
          <ScrollView
            style={styles.gridScroll}
            contentContainerStyle={[
              styles.gridContainer,
              isCompact && styles.gridContainerCompact,
            ]}
            showsVerticalScrollIndicator
          >
            {filteredSongs.map((s) => {
              const active = s.id === selectedSongId;
              const best = bestBySong[s.id];
              const diffPal = DIFFICULTY_STYLE[s.difficulty];
              const gradePal = best?.bestGrade ? GRADE_COLORS[best.bestGrade] : null;
              const bars = measureCountForSong(s);

              return (
                <Pressable
                  key={s.id}
                  onPress={() => onSelectSong(s)}
                  style={({ pressed }) => [
                    styles.songCard,
                    numCols === 3
                      ? styles.songCardThird
                      : numCols === 2
                        ? styles.songCardHalf
                        : styles.songCardFull,
                    isCompact && styles.songCardCompact,
                    active && styles.songCardActive,
                    pressed && styles.songCardPressed,
                  ]}
                >
                  {/* Top Row: Difficulty + Best Grade/Score or Delete for custom Book songs */}
                  <View style={styles.cardTopRow}>
                    <View style={styles.leftBadges}>
                      <View
                        style={[
                          styles.diffBadge,
                          { backgroundColor: diffPal.bg, borderColor: diffPal.border },
                        ]}
                      >
                        <Text style={[styles.diffText, { color: diffPal.text }]}>
                          {s.difficulty === 'My Book' ? '📖 My Book' : s.difficulty}
                        </Text>
                      </View>
                      {active && (
                        <View style={styles.activeTag}>
                          <Text style={styles.activeTagText}>ACTIVE</Text>
                        </View>
                      )}
                    </View>

                    <View style={styles.bestGroup}>
                      {best && (best.bestGrade || best.bestAccuracy !== undefined || best.bestScore !== undefined) && (
                        <>
                          {gradePal && best.bestGrade && (
                            <View
                              style={[
                                styles.gradePill,
                                { backgroundColor: gradePal.bg, borderColor: gradePal.border },
                              ]}
                            >
                              <Text style={[styles.gradePillText, { color: gradePal.text }]}>
                                {best.bestGrade}
                              </Text>
                            </View>
                          )}
                          <View style={styles.bestStatsCol}>
                            {best.bestAccuracy !== undefined && (
                              <Text style={styles.bestAccText}>★ {best.bestAccuracy}%</Text>
                            )}
                            {best.bestScore !== undefined && best.bestScore > 0 && (
                              <Text style={styles.bestScoreText}>
                                {best.bestScore.toLocaleString()} pts
                              </Text>
                            )}
                          </View>
                        </>
                      )}
                      {s.isCustom && onDeleteSong && (
                        <Pressable
                          onPress={(e) => {
                            e.stopPropagation();
                            onDeleteSong(s.id);
                          }}
                          style={styles.deleteBtn}
                          accessibilityLabel={`Delete ${s.title}`}
                        >
                          <Text style={styles.deleteBtnText}>🗑</Text>
                        </Pressable>
                      )}
                    </View>
                  </View>

                  {/* Song Title & Composer */}
                  <Text
                    style={[styles.songTitle, isCompact && styles.songTitleCompact]}
                    numberOfLines={1}
                  >
                    {s.title}
                  </Text>
                  <Text style={styles.songComposer} numberOfLines={1}>
                    {s.composer}
                  </Text>

                  {/* Key / Time / Tempo / Bars Meta Strip */}
                  <View style={styles.metaRow}>
                    <View style={styles.metaChip}>
                      <Text style={styles.metaText}>{s.keyName}</Text>
                    </View>
                    <View style={styles.metaChip}>
                      <Text style={styles.metaText}>
                        {s.timeSignature[0]}/{s.timeSignature[1]}
                      </Text>
                    </View>
                    <View style={styles.metaChip}>
                      <Text style={styles.metaText}>{s.bpm} BPM</Text>
                    </View>
                    <View style={styles.metaChip}>
                      <Text style={styles.metaText}>{bars} bars</Text>
                    </View>
                  </View>

                  {/* Short Musical Description */}
                  <Text
                    style={[styles.songDesc, isCompact && styles.songDescCompact]}
                    numberOfLines={isCompact ? 1 : 2}
                  >
                    {s.description}
                  </Text>
                </Pressable>
              );
            })}
          </ScrollView>
        </View>
      </View>
    </Modal>
  );
};

const styles = StyleSheet.create({
  backdrop: {
    flex: 1,
    backgroundColor: 'rgba(6, 10, 18, 0.84)',
    justifyContent: 'center',
    alignItems: 'center',
    padding: 18,
  },
  backdropCompact: {
    padding: 10,
  },
  card: {
    width: '100%',
    maxWidth: 920,
    maxHeight: '90%',
    backgroundColor: '#0F172A',
    borderRadius: 20,
    borderWidth: 1,
    borderColor: '#334155',
    padding: 18,
    shadowColor: '#000',
    shadowOpacity: 0.45,
    shadowRadius: 20,
    shadowOffset: { width: 0, height: 8 },
    elevation: 10,
  },
  cardCompact: {
    maxHeight: '95%',
    borderRadius: 16,
    padding: 12,
  },
  header: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    flexShrink: 0,
    marginBottom: 12,
  },
  headerCompact: {
    marginBottom: 8,
  },
  titleBlock: {
    flex: 1,
    marginRight: 12,
  },
  eyebrow: {
    color: '#38BDF8',
    fontSize: 10,
    fontWeight: '900',
    letterSpacing: 1.2,
  },
  titleRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
    marginTop: 2,
  },
  title: {
    color: '#F8FAFC',
    fontSize: 20,
    fontWeight: '800',
  },
  titleCompact: {
    fontSize: 16,
  },
  xpBadge: {
    backgroundColor: '#451A03',
    borderWidth: 1,
    borderColor: '#F59E0B',
    paddingHorizontal: 8,
    paddingVertical: 2,
    borderRadius: 999,
  },
  xpBadgeText: {
    color: '#FDE68A',
    fontSize: 11,
    fontWeight: '800',
  },
  closeBtn: {
    backgroundColor: '#1E293B',
    borderWidth: 1,
    borderColor: '#475569',
    paddingHorizontal: 14,
    paddingVertical: 7,
    borderRadius: 10,
  },
  closeBtnText: {
    color: '#F8FAFC',
    fontSize: 12.5,
    fontWeight: '800',
  },
  filterScroll: {
    flexGrow: 0,
    flexShrink: 0,
    minHeight: 32,
    marginBottom: 10,
  },
  filterRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    paddingVertical: 2,
    paddingRight: 8,
  },
  filterChip: {
    backgroundColor: '#1E293B',
    borderWidth: 1,
    borderColor: '#334155',
    paddingHorizontal: 10,
    paddingVertical: 5,
    borderRadius: 999,
  },
  filterChipActive: {
    backgroundColor: '#1D4ED8',
    borderColor: '#60A5FA',
  },
  filterText: {
    color: '#94A3B8',
    fontSize: 11.5,
    fontWeight: '700',
  },
  filterTextActive: {
    color: '#FFFFFF',
  },
  gridScroll: {
    flexShrink: 1,
    minHeight: 0,
  },
  gridContainer: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 10,
    paddingBottom: 6,
  },
  gridContainerCompact: {
    gap: 8,
  },
  songCard: {
    backgroundColor: '#162032',
    borderRadius: 14,
    borderWidth: 1.2,
    borderColor: '#2B3A52',
    padding: 12,
  },
  songCardCompact: {
    padding: 10,
    borderRadius: 12,
  },
  songCardFull: {
    width: '100%',
  },
  songCardHalf: {
    width: '48.8%',
  },
  songCardThird: {
    width: '32.2%',
  },
  songCardActive: {
    backgroundColor: '#132744',
    borderColor: '#38BDF8',
  },
  songCardPressed: {
    opacity: 0.86,
  },
  cardTopRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'flex-start',
    marginBottom: 6,
    gap: 6,
  },
  leftBadges: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    flexWrap: 'wrap',
  },
  diffBadge: {
    borderWidth: 1,
    paddingHorizontal: 7,
    paddingVertical: 2,
    borderRadius: 6,
  },
  diffText: {
    fontSize: 10,
    fontWeight: '800',
    textTransform: 'uppercase',
    letterSpacing: 0.4,
  },
  activeTag: {
    backgroundColor: '#0284C7',
    paddingHorizontal: 6,
    paddingVertical: 2,
    borderRadius: 6,
  },
  activeTagText: {
    color: '#FFFFFF',
    fontSize: 9.5,
    fontWeight: '900',
    letterSpacing: 0.5,
  },
  bestGroup: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
  },
  gradePill: {
    width: 24,
    height: 24,
    borderRadius: 7,
    borderWidth: 1,
    alignItems: 'center',
    justifyContent: 'center',
  },
  gradePillText: {
    fontSize: 12,
    fontWeight: '900',
  },
  bestStatsCol: {
    alignItems: 'flex-end',
  },
  bestAccText: {
    color: '#FBBF24',
    fontSize: 11,
    fontWeight: '800',
  },
  bestScoreText: {
    color: '#CBD5E1',
    fontSize: 10,
    fontWeight: '700',
  },
  songTitle: {
    color: '#F8FAFC',
    fontSize: 15,
    fontWeight: '800',
  },
  songTitleCompact: {
    fontSize: 13.5,
  },
  songComposer: {
    color: '#94A3B8',
    fontSize: 11.5,
    fontWeight: '600',
    marginTop: 1,
  },
  metaRow: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 5,
    marginTop: 8,
  },
  metaChip: {
    backgroundColor: '#0F172A',
    borderWidth: 1,
    borderColor: '#293548',
    paddingHorizontal: 6,
    paddingVertical: 2,
    borderRadius: 6,
  },
  metaText: {
    color: '#CBD5E1',
    fontSize: 10.5,
    fontWeight: '700',
  },
  songDesc: {
    color: '#94A3B8',
    fontSize: 11.5,
    lineHeight: 15.5,
    marginTop: 7,
  },
  songDescCompact: {
    fontSize: 11,
    marginTop: 5,
  },
  deleteBtn: {
    paddingHorizontal: 7,
    paddingVertical: 3,
    borderRadius: 7,
    backgroundColor: '#3B0F1A',
    borderWidth: 1,
    borderColor: '#9F1239',
  },
  deleteBtnText: {
    color: '#FDA4AF',
    fontSize: 11,
    fontWeight: '800',
  },
});
