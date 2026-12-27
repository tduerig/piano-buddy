import { PracticeMode } from '../engine/practiceEngine';

/**
 * Extensible Play Experience identifiers for Piano Remora.
 * New vibe-coded piano experiences can be registered in `src/modes/registry.ts`
 * without rewriting the top bar, audio DSP pipeline, or song library.
 */
export type PlayExperienceId = 'staff' | 'highway' | 'freeplay';

export interface PlayExperienceDefinition {
  id: PlayExperienceId;
  title: string;
  shortTitle: string;
  icon: string;
  tagline: string;
  description: string;
  badge?: string;
  accentColor: string;
  /** Whether this experience plays scored songs with Wait / Flow sub-modes */
  supportsScoredPractice: boolean;
  /** Default practice engine mode when entering this experience */
  defaultPracticeMode: PracticeMode;
  /** Whether the bottom keyboard should always be visible in this experience */
  requiresKeyboard: boolean;
}
