import { requireOptionalNativeModule } from 'expo-modules-core';

interface PianoSynthNativeModule {
  playNote: (midi: number, velocity: number, durationSec: number) => void;
  stopNote: (midi: number) => void;
  stopAll: () => void;
  playMetronomeClick: (isDownbeat: boolean) => void;
  setTimbreProfile?: (
    harmonics: number[],
    attackSec: number,
    decayScale: number,
    brightnessDecay: number,
    a4Hz: number,
  ) => void;
}

const nativeSynth = requireOptionalNativeModule<PianoSynthNativeModule>('PianoSynth');

export function isNativePianoSynthAvailable(): boolean {
  return nativeSynth !== null;
}

export function setNativePianoTimbre(
  harmonics: readonly number[],
  attackSec: number,
  decayScale: number,
  brightnessDecay: number,
  a4Hz: number,
): boolean {
  if (!nativeSynth || typeof nativeSynth.setTimbreProfile !== 'function') return false;
  try {
    nativeSynth.setTimbreProfile(
      Array.from(harmonics.slice(0, 6)),
      attackSec,
      decayScale,
      brightnessDecay,
      a4Hz,
    );
    return true;
  } catch {
    return false;
  }
}

export function playNativePianoNote(midi: number, velocity = 0.75, durationSec = 0.7): boolean {
  if (!nativeSynth) return false;
  try {
    nativeSynth.playNote(Math.round(midi), velocity, durationSec);
    return true;
  } catch {
    return false;
  }
}

export function stopNativePianoNote(midi: number): void {
  if (!nativeSynth) return;
  try {
    nativeSynth.stopNote(Math.round(midi));
  } catch {
    // ignore
  }
}

export function stopAllNativePianoNotes(): void {
  if (!nativeSynth) return;
  try {
    nativeSynth.stopAll();
  } catch {
    // ignore
  }
}

export function playNativeMetronomeClick(isDownbeat: boolean): boolean {
  if (!nativeSynth) return false;
  try {
    nativeSynth.playMetronomeClick(isDownbeat);
    return true;
  } catch {
    return false;
  }
}
