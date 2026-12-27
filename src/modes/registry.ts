import { PracticeMode } from '../engine/practiceEngine';
import { PlayExperienceDefinition, PlayExperienceId } from './types';

export type SongPracticeExperienceId = Exclude<PlayExperienceId, 'freeplay'>;

/**
 * Central registry of all Piano Remora playable experiences.
 * Add future vibe-coded games & training modes here to surface them automatically
 * in the Mode Selector modal and top bar pill.
 */
export const PLAY_EXPERIENCES: readonly PlayExperienceDefinition[] = [
  {
    id: 'staff',
    title: 'Grand Staff Walkthrough',
    shortTitle: 'Staff',
    icon: '🎼',
    tagline: 'Concert sheet music with smart half-page look-ahead turns',
    description:
      'Read real treble & bass engraving with Wait Mode (step-by-step) or Flow Mode (continuous tempo, half-page look-ahead, and 1-tap bar catch-up).',
    accentColor: '#2563EB',
    supportsScoredPractice: true,
    defaultPracticeMode: 'wait',
    requiresKeyboard: false,
  },
  {
    id: 'highway',
    title: 'Note Highway',
    shortTitle: 'Highway',
    icon: '⚡',
    tagline: 'Beat Saber / Rock Band falling notes + live sheet strip',
    description:
      'Watch glowing letter-labeled note blocks cascade directly onto your keys with a live scrolling Grand Staff bar overhead, hit bursts, and streak multipliers.',
    badge: 'NEW',
    accentColor: '#0EA5E9',
    supportsScoredPractice: true,
    defaultPracticeMode: 'flow',
    requiresKeyboard: true,
  },
  {
    id: 'freeplay',
    title: 'Free-Play Music Book',
    shortTitle: 'Book',
    icon: '📖',
    tagline: 'Improvise freely and record pages you can play back',
    description:
      'Sit down and play anything — Piano Remora transcribes your playing onto multi-page sheet music you can jump through and replay anytime.',
    accentColor: '#10B981',
    supportsScoredPractice: false,
    defaultPracticeMode: 'freeplay',
    requiresKeyboard: false,
  },
] as const;

export function getPlayExperience(id: PlayExperienceId): PlayExperienceDefinition {
  return PLAY_EXPERIENCES.find((m) => m.id === id) ?? PLAY_EXPERIENCES[0];
}

export interface SongSelectTransition {
  nextExperience: PlayExperienceId;
  nextPracticeMode: PracticeMode;
  autoSwitched: boolean;
  toastText: string | null;
}

/**
 * Resolves the active Play Experience & PracticeMode whenever a user selects a piece from
 * "Choose a Piece". If currently in Free Play Book (LIVE), immediately transitions out into
 * the user's last-used song-practice mode (Grand Staff Walkthrough or Note Highway) so selecting
 * a song is never a silent no-op!
 */
export function resolveExperienceOnSongSelect(
  currentExperience: PlayExperienceId,
  currentPracticeMode: PracticeMode,
  lastSongExperience: SongPracticeExperienceId,
  songTitle: string,
): SongSelectTransition {
  if (currentExperience === 'freeplay' || currentPracticeMode === 'freeplay') {
    const targetExp: SongPracticeExperienceId =
      lastSongExperience === 'highway' ? 'highway' : 'staff';
    const def = getPlayExperience(targetExp);
    const label = targetExp === 'highway' ? 'Note Highway' : 'Grand Staff';
    return {
      nextExperience: targetExp,
      nextPracticeMode: def.defaultPracticeMode,
      autoSwitched: true,
      toastText: `Switched to ${label} • ${songTitle}`,
    };
  }
  return {
    nextExperience: currentExperience,
    nextPracticeMode: currentPracticeMode,
    autoSwitched: false,
    toastText: null,
  };
}
