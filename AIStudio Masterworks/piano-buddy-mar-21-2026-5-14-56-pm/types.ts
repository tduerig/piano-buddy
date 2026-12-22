
export interface Note {
  id: number;
  name: string; // e.g., 'C4', 'D#5'
  time: number; // in seconds from the start of the song
  duration: number; // in seconds
  startTime: number; // performance.now() timestamp
}

export interface SimpleNote {
    name: string;
    time: number;
    duration: number;
}

export interface Song {
  name: string;
  notes: SimpleNote[];
}

export enum GameState {
  Stopped,
  Playing,
  Paused,
}

export type DetectionAlgorithm = 'peakPicking' | 'hps' | 'yin';

export type InstrumentType = 'piano' | 'whistle' | 'trumpet' | 'synth-pop' | 'synth-electro';

export interface LeaderboardEntry {
  id: string;
  songName: string;
  score: number;
  accuracy: number; // Percentage of notes hit
  durationAccuracy: number; // Percentage of time strictly matched
  playerType: 'Human' | 'AI';
  date: string;
  algorithm?: string;
}

export interface HitFeedback {
    diff: number;
    label: string;
    id: number; // timestamp for animation uniqueness
}
