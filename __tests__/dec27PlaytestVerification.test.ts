import { AcousticPolyphonicEngine } from '../src/audio/dsp';
import { midiToFreq } from '../src/dsp/musicTheory';
import { resolveExperienceOnSongSelect } from '../src/modes/registry';
import {
  QMG_ACCIDENTAL_DARK,
  QMG_ACCIDENTAL_LIGHT,
  getNoteColorStyle,
  getQmgColorForMidi,
} from '../src/theme/noteColors';
import { SONG_FUR_ELISE_KIDS, SONG_LIBRARY } from '../src/songs/library';

const SR = 48000;

/**
 * Synthesizes a realistic male speech glide (f0 sweeping 115 Hz -> 148 Hz -> 122 Hz over 300 ms)
 * with realistic F1 (540 Hz) and F2 (1280 Hz) vocal tract formants + breath aspiration.
 */
function synthMaleSpeechGlide300ms(): Float32Array {
  const leadSec = 0.15;
  const glideSec = 0.30;
  const tailSec = 0.20;
  const total = Math.floor((leadSec + glideSec + tailSec) * SR);
  const pcm = new Float32Array(total);
  const startIdx = Math.floor(leadSec * SR);
  const glideLen = Math.floor(glideSec * SR);

  let seed = 133791;
  const rand = () => {
    seed = (1664525 * seed + 1013904223) >>> 0;
    return seed / 4294967296;
  };

  let phase = 0;
  const f1 = 540;
  const f2 = 1280;
  const f3 = 2500;
  let breath = 0;

  for (let i = 0; i < glideLen; i++) {
    const u = i / glideLen;
    // Piecewise smooth pitch sweep: 115 Hz -> 148 Hz (at u=0.5) -> 122 Hz (at u=1.0)
    const f0 = u < 0.5 ? 115 + (148 - 115) * (u * 2) : 148 - (148 - 122) * ((u - 0.5) * 2);
    phase += (2 * Math.PI * f0) / SR;
    const env = Math.pow(Math.sin(Math.PI * u), 0.75);

    let sample = 0;
    for (let h = 1; h <= 12; h++) {
      const fh = f0 * h;
      const r1 = 1.2 / (1 + Math.pow((fh - f1) / 110, 2));
      const r2 = 0.9 / (1 + Math.pow((fh - f2) / 180, 2));
      const r3 = 0.45 / (1 + Math.pow((fh - f3) / 260, 2));
      const w = (0.06 + r1 + r2 + r3) / Math.pow(h, 0.65);
      sample += w * Math.sin(h * phase);
    }
    const white = rand() * 2 - 1;
    breath = 0.85 * breath + 0.15 * white;
    pcm[startIdx + i] = (sample * 0.16 + breath * 0.035) * env;
  }
  return pcm;
}

/**
 * Synthesizes a clean acoustic piano strike (stationary fundamental + decaying partials n=1..8
 * with subtle inharmonicity B=0.00018 + crisp hammer impact burst).
 */
function addPianoStrike(
  buf: Float32Array,
  midi: number,
  onsetSec: number,
  durationSec: number,
  opts?: {
    amplitude?: number;
    beatingHz?: number;
    beatingDepthDb?: number;
    hammerClick?: number;
  },
): void {
  const f0 = midiToFreq(midi, 440);
  const amp = opts?.amplitude ?? 0.34;
  const beatingHz = opts?.beatingHz ?? 0;
  const beatingDepthDb = opts?.beatingDepthDb ?? 0;
  const hammerClick = opts?.hammerClick ?? 0.06;
  const start = Math.floor(onsetSec * SR);
  const len = Math.floor(durationSec * SR);
  const B = 0.00018;

  let seed = (midi * 7919 + start) >>> 0;
  const rand = () => {
    seed = (1664525 * seed + 1013904223) >>> 0;
    return seed / 4294967296;
  };

  let hpPrev = 0;
  for (let i = 0; i < len && start + i < buf.length; i++) {
    const t = i / SR;
    // Crisp 4 ms piano hammer attack, realistic string decay, smooth 25 ms damper release
    const attack = t < 0.004 ? t / 0.004 : 1.0;
    const rem = durationSec - t;
    const release = rem < 0.025 ? Math.max(0, rem / 0.025) : 1.0;
    const beatGain =
      beatingHz > 0 && beatingDepthDb > 0
        ? Math.pow(10, (beatingDepthDb * Math.cos(2 * Math.PI * beatingHz * t)) / 20)
        : 1.0;

    let s = 0;
    for (let n = 1; n <= 8; n++) {
      const fn = n * f0 * Math.sqrt(1 + B * n * n);
      if (fn > SR * 0.45) break;
      const harmAmp = 1 / Math.pow(n, 1.15);
      const decayTau = 1.6 / (1 + 0.35 * (n - 1));
      s += harmAmp * Math.exp(-t / decayTau) * Math.sin(2 * Math.PI * fn * t);
    }

    // Short 12 ms high-frequency felt-hammer strike transient (1.2-5 kHz)
    let click = 0;
    if (t < 0.014 && hammerClick > 0) {
      const w = rand() * 2 - 1;
      const hp = w - 0.72 * hpPrev;
      hpPrev = w;
      click = hp * Math.exp(-t / 0.0045) * hammerClick;
    }

    buf[start + i] += (s * 0.35 * amp * beatGain + click) * attack * release;
  }
}

function feedEngine(pcm: Float32Array, hopSize = 512) {
  const det = new AcousticPolyphonicEngine({ sampleRate: SR, hopSize });
  const noteOns: Array<{ midi: number; name: string; timeMs: number; isReattack?: boolean }> = [];
  const noteOffs: Array<{ midi: number; name: string; timeMs: number }> = [];
  const activeMidisPerFrame: Array<{ timeMs: number; midis: number[] }> = [];

  for (let i = 0; i < pcm.length; i += hopSize) {
    const chunk = pcm.subarray(i, Math.min(pcm.length, i + hopSize));
    for (const f of det.processSamples(chunk)) {
      activeMidisPerFrame.push({
        timeMs: f.timeMs,
        midis: f.activeNotes.map((n) => n.midi),
      });
      for (const ev of f.events) {
        if (ev.type === 'noteOn') {
          noteOns.push({
            midi: ev.midi,
            name: ev.name,
            timeMs: ev.timeMs,
            isReattack: ev.isReattack,
          });
        } else if (ev.type === 'noteOff') {
          noteOffs.push({ midi: ev.midi, name: ev.name, timeMs: ev.timeMs });
        }
      }
    }
  }
  return { noteOns, noteOffs, activeMidisPerFrame };
}

describe('Dec 27 Hardware Playtest Verification Suite', () => {
  test('1. Speech Rejection: male pitch glide (115->148->122 Hz, 300ms + formants) emits 0 noteOn; stationary C3 piano triggers <= 35ms', () => {
    const speechPcm = synthMaleSpeechGlide300ms();
    const speechRes = feedEngine(speechPcm, 512);
    expect(speechRes.noteOns).toEqual([]);

    const c3OnsetSec = 0.25;
    const c3Pcm = new Float32Array(Math.floor(0.9 * SR));
    addPianoStrike(c3Pcm, 48, c3OnsetSec, 0.45, { amplitude: 0.42 });
    const c3Res = feedEngine(c3Pcm, 512);
    const c3Ons = c3Res.noteOns.filter((e) => e.midi === 48);
    expect(c3Ons.length).toBe(1);
    const latencyMs = c3Ons[0].timeMs - c3OnsetSec * 1000;
    expect(latencyMs).toBeGreaterThanOrEqual(0);
    expect(latencyMs).toBeLessThanOrEqual(35);
  });

  test('2a. Acoustic Beating (5 Hz, ±5 dB over 1.2s) emits exactly 1 noteOn with 0 double-triggers and 0 mid-chord dropouts', () => {
    // Solo sustained C4 with heavy 5 Hz ±5 dB beating
    const soloPcm = new Float32Array(Math.floor(1.7 * SR));
    addPianoStrike(soloPcm, 60, 0.2, 1.2, {
      amplitude: 0.30,
      beatingHz: 5,
      beatingDepthDb: 5,
    });
    const soloRes = feedEngine(soloPcm, 512);
    const c4Ons = soloRes.noteOns.filter((e) => e.midi === 60);
    expect(c4Ons.length).toBe(1);

    // Verify zero mid-note dropouts across 0.35s .. 1.25s sustain window
    const midFrames = soloRes.activeMidisPerFrame.filter(
      (f) => f.timeMs >= 350 && f.timeMs <= 1250,
    );
    expect(midFrames.length).toBeGreaterThan(20);
    for (const f of midFrames) {
      expect(f.midis).toContain(60);
    }

    // Sustained C3-E3-G3 triad with 5 Hz ±5 dB beating over 1.2s
    const triadPcm = new Float32Array(Math.floor(1.7 * SR));
    for (const midi of [48, 52, 55]) {
      addPianoStrike(triadPcm, midi, 0.2, 1.2, {
        amplitude: 0.22,
        beatingHz: 5,
        beatingDepthDb: 5,
      });
    }
    const triadRes = feedEngine(triadPcm, 512);
    for (const midi of [48, 52, 55]) {
      const ons = triadRes.noteOns.filter((e) => e.midi === midi);
      expect(ons.length).toBe(1);
    }
    const chordMidFrames = triadRes.activeMidisPerFrame.filter(
      (f) => f.timeMs >= 380 && f.timeMs <= 1220,
    );
    expect(chordMidFrames.length).toBeGreaterThan(20);
    for (const f of chordMidFrames) {
      expect(f.midis).toContain(48);
      expect(f.midis).toContain(52);
      expect(f.midis).toContain(55);
    }
  });

  test('2b. True Re-Strike: two distinct C4 hammer strikes separated by 220 ms emit 2 distinct noteOn events', () => {
    const pcm = new Float32Array(Math.floor(1.2 * SR));
    addPianoStrike(pcm, 60, 0.20, 0.65, { amplitude: 0.36, hammerClick: 0.08 });
    addPianoStrike(pcm, 60, 0.42, 0.55, { amplitude: 0.40, hammerClick: 0.09 });

    const res = feedEngine(pcm, 512);
    const c4Ons = res.noteOns.filter((e) => e.midi === 60);
    expect(c4Ons.length).toBe(2);
    expect(c4Ons[1].timeMs - c4Ons[0].timeMs).toBeGreaterThanOrEqual(160);
  });

  test('3a. Mode Transition: selecting a song in Free Play Book auto-switches cleanly to last-used song mode', () => {
    const toStaff = resolveExperienceOnSongSelect('freeplay', 'freeplay', 'staff', 'Ode to Joy');
    expect(toStaff).toEqual({
      nextExperience: 'staff',
      nextPracticeMode: 'wait',
      autoSwitched: true,
      toastText: 'Switched to Grand Staff • Ode to Joy',
    });

    const toHighway = resolveExperienceOnSongSelect(
      'freeplay',
      'freeplay',
      'highway',
      'Ode to Joy',
    );
    expect(toHighway).toEqual({
      nextExperience: 'highway',
      nextPracticeMode: 'flow',
      autoSwitched: true,
      toastText: 'Switched to Note Highway • Ode to Joy',
    });

    const stayInHighway = resolveExperienceOnSongSelect('highway', 'flow', 'highway', 'Jingle Bells');
    expect(stayInHighway).toEqual({
      nextExperience: 'highway',
      nextPracticeMode: 'flow',
      autoSwitched: false,
      toastText: null,
    });
  });

  test('3b. Official QMG Book Note Color Palette maps C..B & accidentals accurately across octaves 2..6', () => {
    const expectedLight: Record<number, string> = {
      0: '#E53935', // C -> Red
      2: '#1E88E5', // D -> Blue
      4: '#8E24AA', // E -> Purple
      5: '#2E7D32', // F -> Dark Green
      7: '#FB8C00', // G -> Orange
      9: '#EC407A', // A -> Pink / Magenta
      11: '#8BC34A', // B -> Lime (light paper)
    };

    for (let octave = 2; octave <= 6; octave++) {
      const baseC = (octave + 1) * 12; // C2 = 36 .. C6 = 84
      for (const [semiStr, hex] of Object.entries(expectedLight)) {
        const semi = Number(semiStr);
        const midi = baseC + semi;
        expect(getQmgColorForMidi(midi, 'light')).toBe(hex);
        const darkExpected = semi === 11 ? '#AED581' : hex;
        expect(getQmgColorForMidi(midi, 'dark')).toBe(darkExpected);
        expect(getNoteColorStyle(midi, 'treble', 'qmg', 'light').fill).toBe(hex);
        expect(getNoteColorStyle(midi, 'bass', 'qmg', 'dark').fill).toBe(darkExpected);
      }

      // Accidentals map to Deep Slate on light staff & #90A4AE + root accent border on dark highway
      for (const accSemi of [1, 3, 6, 8, 10]) {
        const midi = baseC + accSemi;
        expect(getQmgColorForMidi(midi, 'light')).toBe(QMG_ACCIDENTAL_LIGHT);
        expect(getQmgColorForMidi(midi, 'dark')).toBe(QMG_ACCIDENTAL_DARK);
        const darkStyle = getNoteColorStyle(midi, 'treble', 'qmg', 'dark');
        expect(darkStyle.fill).toBe('#90A4AE');
        expect(darkStyle.isAccidental).toBe(true);
      }
    }
  });

  test('4a. Für Elise Mid-Register Semitone Trill (E4-D#4-E4-D#4-E4-B3-D4-C4-A3): 9/9 exact recall with 0 octave/twelfth ghosts', () => {
    const seq = [64, 63, 64, 63, 64, 59, 62, 60, 57];
    const pcm = new Float32Array(Math.floor(2.8 * SR));
    seq.forEach((m, i) => addPianoStrike(pcm, m, 0.2 + i * 0.22, 0.24, { amplitude: 0.32 }));
    const res = feedEngine(pcm, 768);
    expect(res.noteOns.map((e) => e.midi)).toEqual(seq);
  });

  test('4b. Cross-Hand Octave Isolation: solo low G3 when [G3,G4] is expected never double-counts G4, while G3+G4 detects both', () => {
    // 1. Play ONLY low G3 while Score expects BOTH G3 & G4 -> must emit ONLY G3!
    const soloG3 = new Float32Array(Math.floor(1.0 * SR));
    addPianoStrike(soloG3, 55, 0.15, 0.55, { amplitude: 0.36 });
    const detSolo = new AcousticPolyphonicEngine({ sampleRate: SR, hopSize: 768 });
    detSolo.setExpectedMidis([55, 67]);
    const soloOns: number[] = [];
    for (let i = 0; i < soloG3.length; i += 768) {
      for (const f of detSolo.processSamples(soloG3.subarray(i, Math.min(soloG3.length, i + 768)))) {
        for (const ev of f.events) if (ev.type === 'noteOn') soloOns.push(ev.midi);
      }
    }
    expect(soloOns).toEqual([55]);

    // 2. Play BOTH G3 + G4 while Score expects [G3, G4] -> must emit BOTH!
    const bothG = new Float32Array(Math.floor(1.0 * SR));
    addPianoStrike(bothG, 55, 0.15, 0.55, { amplitude: 0.32 });
    addPianoStrike(bothG, 67, 0.15, 0.55, { amplitude: 0.30 });
    const detBoth = new AcousticPolyphonicEngine({ sampleRate: SR, hopSize: 768 });
    detBoth.setExpectedMidis([55, 67]);
    const bothOns: number[] = [];
    for (let i = 0; i < bothG.length; i += 768) {
      for (const f of detBoth.processSamples(bothG.subarray(i, Math.min(bothG.length, i + 768)))) {
        for (const ev of f.events) if (ev.type === 'noteOn') bothOns.push(ev.midi);
      }
    }
    expect(new Set(bothOns)).toEqual(new Set([55, 67]));
  });

  test('4c. Kid-Friendly Für Elise is registered in SONG_LIBRARY with iconic opening motif', () => {
    expect(SONG_LIBRARY.some((s) => s.id === 'fur-elise-kids')).toBe(true);
    const openingTreble = SONG_FUR_ELISE_KIDS.notes
      .filter((n) => n.hand === 'treble' && n.beat <= 4.1)
      .map((n) => n.name);
    expect(openingTreble).toEqual(['E5', 'D#5', 'E5', 'D#5', 'E5', 'B4', 'D5', 'C5', 'A4']);
  });
});
