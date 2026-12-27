export type NoteColorMode = 'qmg' | 'hands' | 'classic';
export type ColorSurface = 'light' | 'dark';

export interface NotePaletteEntry {
  /** Primary fill color for notehead / falling bar / key badge */
  fill: string;
  /** Crisp contrasting border / glow accent */
  border: string;
  /** Legible foreground text color when rendered on top of `fill` */
  onFillText: string;
  /** Soft translucent tint for keyboard target background on white keys */
  softKeyBg: string;
  /** True if pitch class is an accidental (sharp/flat black key) */
  isAccidental: boolean;
}

/**
 * Official QMG Piano Lesson Book One / Yamaha Sticker 7-Pitch-Class Color Map
 * (applies identically across all octaves C2..C7).
 */
export const QMG_NATURAL_COLORS_LIGHT: Record<number, string> = {
  0: '#E53935', // C -> Red
  2: '#1E88E5', // D -> Blue
  4: '#8E24AA', // E -> Purple
  5: '#2E7D32', // F -> Dark Green
  7: '#FB8C00', // G -> Orange
  9: '#EC407A', // A -> Pink / Magenta
  11: '#8BC34A', // B -> Lime / Yellow-Green (white paper contrast)
};

export const QMG_NATURAL_COLORS_DARK: Record<number, string> = {
  0: '#E53935', // C -> Red
  2: '#1E88E5', // D -> Blue
  4: '#8E24AA', // E -> Purple
  5: '#2E7D32', // F -> Dark Green
  7: '#FB8C00', // G -> Orange
  9: '#EC407A', // A -> Pink / Magenta
  11: '#AED581', // B -> Lighter Lime (dark highway contrast)
};

export const QMG_ACCIDENTAL_LIGHT = '#455A64';
export const QMG_ACCIDENTAL_DARK = '#90A4AE';

const QMG_SOFT_KEY_BG: Record<number, string> = {
  0: '#FFCDD2', // C soft red
  2: '#BBDEFB', // D soft blue
  4: '#E1BEE7', // E soft purple
  5: '#C8E6C9', // F soft green
  7: '#FFE0B2', // G soft orange
  9: '#F8BBD0', // A soft pink
  11: '#DCEDC8', // B soft lime
};

const QMG_BORDER_DARK: Record<number, string> = {
  0: '#FF8A80', // C
  2: '#90CAF9', // D
  4: '#CE93D8', // E
  5: '#81C784', // F
  7: '#FFCC80', // G
  9: '#F48FB1', // A
  11: '#DCEDC8', // B
};

/** Maps an accidental pitch class (1,3,6,8,10) to its natural root pitch class for subtle dark-highway border accents */
const ACCIDENTAL_ROOT_PC: Record<number, number> = {
  1: 0, // C# -> C
  3: 2, // D# -> D
  6: 5, // F# -> F
  8: 7, // G# -> G
  10: 9, // A# -> A
};

/**
 * Returns the exact QMG Book hex color for any MIDI note across octaves C2..C7.
 */
export function getQmgColorForMidi(midi: number, surface: ColorSurface = 'light'): string {
  const pc = ((Math.round(midi) % 12) + 12) % 12;
  const table = surface === 'dark' ? QMG_NATURAL_COLORS_DARK : QMG_NATURAL_COLORS_LIGHT;
  if (table[pc] !== undefined) return table[pc];
  return surface === 'dark' ? QMG_ACCIDENTAL_DARK : QMG_ACCIDENTAL_LIGHT;
}

/**
 * Resolves synchronized note colors for Grand Staff, Note Highway, Free Play Book, and Virtual Keyboard
 * based on the user's selected NoteColorMode (`'qmg' | 'hands' | 'classic'`).
 */
export function getNoteColorStyle(
  midi: number,
  hand: 'treble' | 'bass',
  colorMode: NoteColorMode,
  surface: ColorSurface,
): NotePaletteEntry {
  const pc = ((Math.round(midi) % 12) + 12) % 12;
  const isAccidental = QMG_NATURAL_COLORS_LIGHT[pc] === undefined;

  if (colorMode === 'qmg') {
    if (isAccidental) {
      const rootPc = ACCIDENTAL_ROOT_PC[pc] ?? 0;
      const rootAccent = QMG_NATURAL_COLORS_DARK[rootPc] ?? '#90A4AE';
      return {
        fill: surface === 'dark' ? QMG_ACCIDENTAL_DARK : QMG_ACCIDENTAL_LIGHT,
        border: surface === 'dark' ? rootAccent : '#263238',
        onFillText: surface === 'dark' ? '#0F172A' : '#FFFFFF',
        softKeyBg: '#CFD8DC',
        isAccidental: true,
      };
    }
    const fill = surface === 'dark' ? QMG_NATURAL_COLORS_DARK[pc] : QMG_NATURAL_COLORS_LIGHT[pc];
    const isBrightB = pc === 11;
    return {
      fill,
      border: surface === 'dark' ? QMG_BORDER_DARK[pc] : fill,
      onFillText: isBrightB && surface === 'dark' ? '#0F172A' : '#FFFFFF',
      softKeyBg: QMG_SOFT_KEY_BG[pc] ?? '#E0F2FE',
      isAccidental: false,
    };
  }

  if (colorMode === 'hands') {
    if (hand === 'treble') {
      return {
        fill: isAccidental ? (surface === 'dark' ? '#0284C7' : '#0369A1') : '#0EA5E9',
        border: surface === 'dark' ? '#7DD3FC' : '#0284C7',
        onFillText: '#FFFFFF',
        softKeyBg: '#BAE6FD',
        isAccidental,
      };
    }
    return {
      fill: isAccidental ? (surface === 'dark' ? '#DB2777' : '#B45309') : '#F59E0B',
      border: surface === 'dark' ? (isAccidental ? '#F9A8D4' : '#FDE68A') : '#D97706',
      onFillText: '#FFFFFF',
      softKeyBg: '#FDE68A',
      isAccidental,
    };
  }

  // Classic Ink ('classic'): concert ink on paper staff, sleek monochrome-slate/cobalt on dark highway
  if (surface === 'light') {
    return {
      fill: '#181C24',
      border: '#181C24',
      onFillText: '#FFFFFF',
      softKeyBg: '#BFDBFE',
      isAccidental,
    };
  }
  return {
    fill: isAccidental ? '#475569' : '#64748B',
    border: '#CBD5E1',
    onFillText: '#F8FAFC',
    softKeyBg: '#BFDBFE',
    isAccidental,
  };
}

export function noteColorModeLabel(mode: NoteColorMode, compact = false): string {
  if (mode === 'qmg') return compact ? '🌈 Colors' : '🌈 Book Colors';
  if (mode === 'hands') return compact ? '👐 Hands' : '👐 Hand Colors';
  return compact ? '⚫ Ink' : '⚫ Classic Ink';
}

export function nextNoteColorMode(mode: NoteColorMode): NoteColorMode {
  if (mode === 'qmg') return 'hands';
  if (mode === 'hands') return 'classic';
  return 'qmg';
}
