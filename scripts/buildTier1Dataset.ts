/**
 * Builds the Tier 1 Causal Temporal Neural Transcriber dataset using:
 * 1. Real multi-sampled FluidR3_GM SoundFont pianos (Yamaha Grand, Bright Grand, Electric Grand, Honky-Tonk, Rhodes EP)
 *    with realistic room reflections, mic EQ tilt/notches, quiet (-6..-16 dB) attenuation, pink room noise,
 *    and Piano + Overlapping Multi-Speaker Speech mixtures!
 * 2. Physical-model acousticPianoSim across all 8 room/bar/detuned environments + acoustic beating holds.
 * 3. Multi-talker conversational speech + rowdy bar chatter + glass clinks (hard negatives).
 * 4. Real Casio hardware dual-session recording (strictly 0..24.0s ONLY — 24.0..35.8s strictly held out!).
 *
 * All audio is processed through the EXACT production LogFreqCqtAnalyzer + extractNeuralFeaturesInto
 * (61 pitches x 28 features) and written to binary files in /tmp/piano-tier1-dataset for PyTorch sequence training.
 */

import { execFileSync } from 'child_process';
import * as fs from 'fs';
import * as path from 'path';
import { CQT_NUM_BINS, LogFreqCqtAnalyzer } from '../src/audio/dsp/logFreqCqt';
import {
  buildNeuralBinTables,
  createNeuralFeatureBuffers,
  extractNeuralFeaturesInto,
  TIER1_IN_DIM,
  TIER1_MIN_MIDI,
  TIER1_NUM_PITCHES,
} from '../src/audio/dsp/neuralFeatures';
import { extractEmbeddedWavMetadata } from '../src/audio/dsp/qaSessionRecorder';
import {
  ACOUSTIC_ENVIRONMENTS,
  renderAcousticPianoAudio,
  renderBarChatterOnly,
  SimNoteEvent,
  songToSimEvents,
} from '../src/sim/acousticPianoSim';
import {
  SONG_CHORD_PROGRESSION,
  SONG_FUR_ELISE_KIDS,
  SONG_MINUET_G,
  SONG_ODE_TO_JOY,
  SONG_TWINKLE,
} from '../src/songs/library';

const SR = 48000;
const HOP = 768; // 16.0 ms exact production hop at 48 kHz
const SF2_PATH = '/usr/share/sounds/sf2/FluidR3_GM.sf2';
const OUT_DIR = '/tmp/piano-tier1-dataset';
const TMP_MIDI_DIR = '/tmp/piano-tier1-midi';

class Rng {
  private s: number;
  constructor(seed: number) {
    this.s = seed >>> 0;
  }
  next(): number {
    this.s = (Math.imul(1664525, this.s) + 1013904223) >>> 0;
    return this.s / 4294967296;
  }
  range(lo: number, hi: number): number {
    return lo + (hi - lo) * this.next();
  }
  int(lo: number, hi: number): number {
    return lo + Math.floor(this.next() * (hi - lo + 1));
  }
  pick<T>(arr: readonly T[]): T {
    return arr[Math.floor(this.next() * arr.length)];
  }
}

interface MidiClipNote {
  midi: number;
  startSec: number;
  durationSec: number;
  velocity: number; // 0.1..1.0
}

/** Writes a compact SMF Type 0 MIDI file with exact noteOn/noteOff/programChange/sustain events. */
function writeMidiFile(
  filePath: string,
  notes: MidiClipNote[],
  program = 0,
  sustainSegments: Array<{ startSec: number; endSec: number }> = [],
): void {
  const tpq = 480;
  const tempoUs = 500000; // 120 BPM => 960 ticks/sec (1.04 ms resolution!)
  const secToTicks = (sec: number) => Math.max(0, Math.round(sec * 960));

  interface RawEvt {
    tick: number;
    order: number;
    bytes: number[];
  }
  const evts: RawEvt[] = [
    // Set tempo 120 BPM
    { tick: 0, order: 0, bytes: [0xff, 0x51, 0x03, (tempoUs >> 16) & 0xff, (tempoUs >> 8) & 0xff, tempoUs & 0xff] },
    // Program change on channel 0
    { tick: 0, order: 1, bytes: [0xc0, program & 0x7f] },
  ];

  for (const s of sustainSegments) {
    evts.push({ tick: secToTicks(s.startSec), order: 2, bytes: [0xb0, 64, 127] });
    evts.push({ tick: secToTicks(s.endSec), order: 2, bytes: [0xb0, 64, 0] });
  }

  for (const n of notes) {
    const vel = Math.max(12, Math.min(127, Math.round(n.velocity * 127)));
    const tOn = secToTicks(n.startSec);
    const tOff = Math.max(tOn + 24, secToTicks(n.startSec + n.durationSec));
    evts.push({ tick: tOn, order: 4, bytes: [0x90, n.midi & 0x7f, vel] });
    evts.push({ tick: tOff, order: 3, bytes: [0x80, n.midi & 0x7f, 0] });
  }

  evts.sort((a, b) => a.tick - b.tick || a.order - b.order);

  const track: number[] = [];
  const pushVarLen = (val: number) => {
    let v = Math.max(0, val);
    const buf: number[] = [v & 0x7f];
    while ((v >>= 7) > 0) buf.push((v & 0x7f) | 0x80);
    for (let i = buf.length - 1; i >= 0; i--) track.push(buf[i]);
  };

  let lastTick = 0;
  for (const e of evts) {
    pushVarLen(e.tick - lastTick);
    lastTick = e.tick;
    for (const b of e.bytes) track.push(b);
  }
  // End of track + 0.6s tail
  pushVarLen(576);
  track.push(0xff, 0x2f, 0x00);

  const header = [
    0x4d, 0x54, 0x68, 0x64, 0x00, 0x00, 0x00, 0x06,
    0x00, 0x00, // format 0
    0x00, 0x01, // 1 track
    (tpq >> 8) & 0xff, tpq & 0xff,
  ];
  const trkLen = track.length;
  const trkHead = [
    0x4d, 0x54, 0x72, 0x6b,
    (trkLen >>> 24) & 0xff, (trkLen >>> 16) & 0xff, (trkLen >>> 8) & 0xff, trkLen & 0xff,
  ];
  fs.writeFileSync(filePath, Buffer.from([...header, ...trkHead, ...track]));
}

/** Renders a MIDI note list using real multi-sampled FluidSynth piano audio at 48 kHz mono! */
function renderFluidSynthPiano(
  notes: MidiClipNote[],
  program: number,
  clipTag: string,
  sustainSegments: Array<{ startSec: number; endSec: number }> = [],
  gain = 0.9,
): Float32Array {
  const midPath = path.join(TMP_MIDI_DIR, `${clipTag}.mid`);
  const wavPath = path.join(TMP_MIDI_DIR, `${clipTag}.wav`);
  writeMidiFile(midPath, notes, program, sustainSegments);
  execFileSync(
    'fluidsynth',
    ['-ni', '-q', '-g', String(gain), '-r', String(SR), '-T', 'wav', '-F', wavPath, SF2_PATH, midPath],
    { stdio: 'pipe' },
  );
  const buf = fs.readFileSync(wavPath);
  // Parse WAV header safely (FluidSynth writes stereo 16-bit PCM)
  let offset = 12;
  let channels = 2;
  let dataOffset = 44;
  let dataSize = buf.length - 44;
  while (offset + 8 <= buf.length) {
    const id = buf.toString('ascii', offset, offset + 4);
    const sz = buf.readUInt32LE(offset + 4);
    if (id === 'fmt ') {
      channels = buf.readUInt16LE(offset + 10);
    } else if (id === 'data') {
      dataOffset = offset + 8;
      dataSize = Math.min(sz, buf.length - dataOffset);
      break;
    }
    offset += 8 + sz + (sz & 1);
  }
  const frames = Math.floor(dataSize / (2 * channels));
  const mono = new Float32Array(frames);
  for (let i = 0; i < frames; i++) {
    let sum = 0;
    for (let c = 0; c < channels; c++) {
      sum += buf.readInt16LE(dataOffset + (i * channels + c) * 2) / 32768;
    }
    mono[i] = sum / channels;
  }
  // Peak normalize softly around ~0.35..0.55 so gainDb augmentation is predictable
  let peak = 0;
  for (let i = 0; i < mono.length; i++) {
    const a = Math.abs(mono[i]);
    if (a > peak) peak = a;
  }
  if (peak > 1e-4) {
    const target = 0.42 / peak;
    for (let i = 0; i < mono.length; i++) mono[i] *= target;
  }
  fs.unlinkSync(midPath);
  fs.unlinkSync(wavPath);
  return mono;
}

/** Realistic room early-reflections + mic EQ tilt + optional acoustic beating + gain + pink noise. */
function augmentRoomAndNoise(
  pcm: Float32Array,
  rng: Rng,
  opts: {
    gainDb: number;
    noiseDb: number | null;
    addRoomReverb?: boolean;
    addMicTilt?: boolean;
    addBeatingHz?: number;
  },
): Float32Array {
  const n = pcm.length;
  const out = new Float32Array(n);
  const gain = Math.pow(10, opts.gainDb / 20);

  // Copy + optional room early reflections (3 taps: 9..42 ms) simulating iPad/phone on a music stand
  if (opts.addRoomReverb) {
    const d1 = Math.floor(rng.range(0.008, 0.017) * SR);
    const d2 = Math.floor(rng.range(0.021, 0.036) * SR);
    const d3 = Math.floor(rng.range(0.045, 0.075) * SR);
    const g1 = rng.range(0.18, 0.34);
    const g2 = rng.range(0.10, 0.22);
    const g3 = rng.range(0.05, 0.14);
    for (let i = 0; i < n; i++) {
      let s = pcm[i];
      if (i >= d1) s += pcm[i - d1] * g1;
      if (i >= d2) s -= pcm[i - d2] * g2;
      if (i >= d3) s += pcm[i - d3] * g3;
      out[i] = s * gain;
    }
  } else {
    for (let i = 0; i < n; i++) out[i] = pcm[i] * gain;
  }

  // Optional 1-pole mic/speaker EQ tilt (simulates bass boost or treble roll-off on digital piano speakers)
  if (opts.addMicTilt) {
    const alpha = rng.range(-0.45, 0.45);
    let prev = 0;
    for (let i = 0; i < n; i++) {
      const cur = out[i];
      out[i] = cur - alpha * prev;
      prev = cur;
    }
  }

  // Optional acoustic beating modulation (2..7 Hz ±3.5 dB)
  if (opts.addBeatingHz && opts.addBeatingHz > 0) {
    const fBeat = opts.addBeatingHz;
    for (let i = 0; i < n; i++) {
      const mod = 1.0 + 0.32 * Math.sin((2 * Math.PI * fBeat * i) / SR);
      out[i] *= mod;
    }
  }

  // Optional 1/f pink noise
  if (opts.noiseDb !== null) {
    const targetRms = Math.pow(10, opts.noiseDb / 20);
    let b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0;
    const pink = new Float32Array(n);
    let sq = 0;
    for (let i = 0; i < n; i++) {
      const w = rng.next() * 2 - 1;
      b0 = 0.99886 * b0 + w * 0.0555179;
      b1 = 0.99332 * b1 + w * 0.0750759;
      b2 = 0.96900 * b2 + w * 0.1538520;
      b3 = 0.86650 * b3 + w * 0.3104856;
      b4 = 0.55000 * b4 + w * 0.5329522;
      b5 = -0.7616 * b5 - w * 0.0168980;
      const v = b0 + b1 + b2 + b3 + b4 + b5 + b6 + w * 0.5362;
      b6 = w * 0.115926;
      pink[i] = v;
      sq += v * v;
    }
    const sc = sq > 1e-12 ? targetRms / Math.sqrt(sq / n) : 0;
    for (let i = 0; i < n; i++) {
      out[i] = Math.max(-0.99, Math.min(0.99, out[i] + pink[i] * sc));
    }
  } else {
    for (let i = 0; i < n; i++) out[i] = Math.max(-0.99, Math.min(0.99, out[i]));
  }
  return out;
}

/** Synthesizes realistic multi-speaker conversational human speech (male/female/child + formants + glides + plosives). */
function synthesizeSpeechClip(durationSec: number, rng: Rng, speakers = 2, level = 0.16): Float32Array {
  const n = Math.floor(durationSec * SR);
  const out = new Float32Array(n);
  const vowels: Array<[number, number, number]> = [
    [730, 1090, 2440],
    [530, 1840, 2480],
    [270, 2290, 3010],
    [570, 840, 2410],
    [300, 870, 2240],
    [640, 1190, 2390],
  ];

  for (let sp = 0; sp < speakers; sp++) {
    const baseF0 = sp % 3 === 0 ? rng.range(100, 152) : sp % 3 === 1 ? rng.range(175, 248) : rng.range(245, 325);
    let t = rng.range(0.05, 0.25);
    while (t < durationSec - 0.12) {
      const sylDur = rng.range(0.11, 0.36);
      const pause = rng.range(0.03, 0.22);
      const [f1, f2, f3] = rng.pick(vowels);
      const fStart = baseF0 * rng.range(0.86, 1.18);
      const fEnd = baseF0 * rng.range(0.80, 1.24);
      const gain = (level / Math.sqrt(speakers)) * rng.range(0.55, 1.25);
      const startIdx = Math.floor(t * SR);
      const len = Math.min(n - startIdx, Math.floor(sylDur * SR));
      let phase = 0;

      for (let i = 0; i < len; i++) {
        const u = i / Math.max(1, len);
        const f0 = fStart + (fEnd - fStart) * u + 3.0 * Math.sin(2 * Math.PI * 5.8 * u);
        phase += (2 * Math.PI * f0) / SR;
        const env = Math.min(1, u / 0.16) * Math.min(1, (1 - u) / 0.18);
        let s = 0;
        for (let h = 1; h <= 16; h++) {
          const fh = h * f0;
          if (fh > 4200) break;
          const d1 = (fh - f1) / 95;
          const d2 = (fh - f2) / 145;
          const d3 = (fh - f3) / 210;
          const formant = 1.0 / (1 + d1 * d1) + 0.85 / (1 + d2 * d2) + 0.45 / (1 + d3 * d3);
          s += (formant / Math.pow(h, 0.42)) * Math.sin(h * phase);
        }
        // Aspiration + unvoiced fricative onset
        const breath = (rng.next() * 2 - 1) * (u < 0.08 ? 0.16 : 0.04);
        out[startIdx + i] += gain * env * (s * 0.28 + breath);
      }
      t += sylDur + pause;
    }
  }
  return out;
}

/** Generates rich, musically realistic two-hand piano patterns (dense chords, arpeggios, trills, scales, repeats). */
function generateMusicalClip(kind: string, rng: Rng): { notes: MidiClipNote[]; sustain: Array<{ startSec: number; endSec: number }> } {
  const notes: MidiClipNote[] = [];
  const sustain: Array<{ startSec: number; endSec: number }> = [];

  if (kind === 'dense_pop_arpeggio') {
    // 5-9 notes/sec two-hand pop/ballad with varied non-octave voicings (single bass, 5ths, 3rds, 10ths) + RH melody!
    const key = rng.int(48, 59);
    const prog = [0, 7, 9, 5, 2, 7, 0, 4];
    const step = rng.range(0.11, 0.17);
    let t = 0.22;
    for (let bar = 0; bar < 6; bar++) {
      const root = key + prog[bar % prog.length] - 12;
      const isMinor = bar % 4 === 2;
      const third = isMinor ? 3 : 4;
      if (rng.next() < 0.55) sustain.push({ startSec: t, endSec: t + step * 7.2 });
      // Vary LH voicing: 50% single bass note, 30% open 5th/10th, only 20% octave (prevents octave hallucination!)
      notes.push({ midi: Math.max(36, root), startSec: t, durationSec: step * 3.8, velocity: rng.range(0.32, 0.85) });
      const lhMode = rng.next();
      if (lhMode < 0.30) {
        notes.push({ midi: Math.max(36, root + 7), startSec: t + rng.range(0, 0.014), durationSec: step * 3.2, velocity: rng.range(0.28, 0.72) });
      } else if (lhMode < 0.50) {
        notes.push({ midi: Math.max(36, root + 12), startSec: t + rng.range(0, 0.014), durationSec: step * 3.2, velocity: rng.range(0.28, 0.75) });
      }
      const arp = [root + 7, root + 12 + third, root + 14, root + 19, root + 16, root + 12 + third];
      for (let s = 1; s < 8; s++) {
        const m = arp[(s - 1) % arp.length];
        if (m >= 36 && m <= 88) {
          notes.push({ midi: m, startSec: t + s * step, durationSec: step * 1.3, velocity: rng.range(0.22, 0.72) });
        }
      }
      // RH block triad (NOT necessarily 2 octaves above root — pick varied inversion!)
      const rhBase = root + rng.pick([16, 19, 21, 24]);
      if (rhBase + 10 <= 88) {
        for (const iv of [0, third, 7]) {
          notes.push({
            midi: rhBase + iv,
            startSec: t + rng.range(0, 0.018),
            durationSec: step * 2.4,
            velocity: rng.range(0.35, 0.88),
          });
        }
        const melSteps = [2, 3, 5, 6, 7];
        const melNote = rhBase + rng.pick([4, 7, 9]);
        for (const ms of melSteps) {
          const m = Math.min(88, melNote + rng.pick([0, 0, 2, -2, 3, -1]));
          notes.push({ midi: m, startSec: t + ms * step, durationSec: step * 0.85, velocity: rng.range(0.28, 0.82) });
        }
      }
      t += step * 8;
    }
  } else if (kind === 'isolated_triads_and_solos') {
    // Pure single-register triads (zero octave doubling!) + clean solo bass/mid/high notes -> eliminates octave ghosts!
    const triads = [
      [0, 4, 7],
      [0, 3, 7],
      [0, 3, 8],
      [0, 5, 9],
      [0, 4, 7, 11],
      [0, 3, 7, 10],
      [0, 2, 7],
      [0, 5, 7],
    ];
    let t = 0.20;
    for (let i = 0; i < 16; i++) {
      const dur = rng.range(0.34, 0.58);
      if (i % 2 === 0) {
        // Pure single-register chord (NO octave doubling!)
        const tmpl = rng.pick(triads);
        const root = rng.int(40, 72);
        for (const iv of tmpl) {
          if (root + iv <= 86) {
            notes.push({
              midi: root + iv,
              startSec: t + rng.range(0, 0.018),
              durationSec: dur,
              velocity: rng.range(0.32, 0.90),
            });
          }
        }
      } else {
        // Pure solo note (heavy focus on bass/low-mid C2..B4 where 2f0/3f0 ghosts happen!)
        const m = rng.int(36, 84);
        notes.push({ midi: m, startSec: t, durationSec: dur, velocity: rng.range(0.24, 0.92) });
      }
      t += dur + rng.range(0.10, 0.20);
    }
  } else if (kind === 'jazz_chords_voicings') {
    // Rich 3-5 note chords: triads, inversions, 7ths, 9ths, close 2nds, wide velocity spread!
    const templates = [
      [0, 4, 7],
      [0, 3, 7],
      [0, 4, 7, 11],
      [0, 3, 7, 10],
      [0, 4, 7, 10],
      [0, 2, 7],
      [0, 5, 7],
      [0, 4, 7, 12],
      [0, 7, 12, 16],
      [0, 12, 16, 19, 24],
      [0, 1, 5, 7],
      [0, 3, 6, 9],
      [0, 4, 7, 11, 14],
    ];
    let t = 0.2;
    for (let c = 0; c < 14; c++) {
      const tmpl = rng.pick(templates);
      const span = tmpl[tmpl.length - 1];
      const root = rng.int(36, Math.min(72, 86 - span));
      const dur = rng.range(0.32, 0.65);
      for (let i = 0; i < tmpl.length; i++) {
        const vel = i === 0 ? rng.range(0.35, 0.92) : rng.range(0.22, 0.85);
        notes.push({
          midi: root + tmpl[i],
          startSec: t + rng.range(0, 0.022),
          durationSec: dur,
          velocity: vel,
        });
      }
      t += dur + rng.range(0.06, 0.18);
    }
  } else if (kind === 'fast_repeats_trills') {
    let t = 0.2;
    const startM = rng.int(38, 66);
    for (let i = 0; i < 16; i++) {
      const step = rng.range(0.11, 0.18);
      notes.push({ midi: Math.min(88, startM + i), startSec: t, durationSec: step * 1.15, velocity: rng.range(0.24, 0.82) });
      t += step;
    }
    t += 0.2;
    for (let b = 0; b < 5; b++) {
      const m = rng.int(40, 79);
      const gap = rng.range(0.11, 0.24);
      const reps = rng.int(3, 5);
      for (let r = 0; r < reps; r++) {
        notes.push({ midi: m, startSec: t, durationSec: gap * 0.92, velocity: rng.range(0.32, 0.85) });
        t += gap;
      }
      t += 0.12;
    }
    const trillM = rng.int(52, 74);
    notes.push({ midi: Math.max(36, trillM - 12), startSec: t, durationSec: 1.5, velocity: 0.65 });
    for (let k = 0; k < 10; k++) {
      notes.push({ midi: k % 2 === 0 ? trillM : trillM - 1, startSec: t + k * 0.14, durationSec: 0.16, velocity: rng.range(0.35, 0.78) });
    }
  } else if (kind === 'solo_and_low_register') {
    let t = 0.2;
    const lowRange = [];
    for (let m = 36; m <= 60; m++) lowRange.push(m);
    for (let i = 0; i < 16; i++) {
      const m = i < 11 ? rng.pick(lowRange) : rng.int(61, 86);
      const dur = rng.range(0.30, 0.58);
      notes.push({ midi: m, startSec: t, durationSec: dur, velocity: rng.range(0.20, 0.85) });
      t += dur + rng.range(0.06, 0.15);
    }
  } else {
    const song = rng.pick([
      SONG_TWINKLE,
      SONG_ODE_TO_JOY,
      SONG_MINUET_G,
      SONG_CHORD_PROGRESSION,
      SONG_FUR_ELISE_KIDS,
    ]);
    const bpm = rng.range(82, 128);
    const simEvs = songToSimEvents(song, bpm);
    for (const e of simEvs) {
      if (e.startSec > 9.5) break;
      notes.push({
        midi: e.midi,
        startSec: e.startSec + 0.2,
        durationSec: Math.max(0.10, e.durationSec),
        velocity: Math.max(0.22, Math.min(0.95, (e.velocity ?? 0.72) * rng.range(0.65, 1.1))),
      });
    }
  }

  return { notes, sustain };
}

interface ClipManifestEntry {
  name: string;
  split: 'train' | 'val';
  numFrames: number;
  offsetFrames: number;
  category: string;
}

function buildDataset(): void {
  const t0 = Date.now();
  fs.mkdirSync(OUT_DIR, { recursive: true });
  fs.mkdirSync(TMP_MIDI_DIR, { recursive: true });

  const rng = new Rng(20261230);
  const tables = buildNeuralBinTables();
  const identityGain = new Float32Array(CQT_NUM_BINS).fill(1.0);
  const zeroBias = new Float32Array(CQT_NUM_BINS);
  const zeroSmear = new Float32Array(CQT_NUM_BINS);

  const trainFeats: Buffer[] = [];
  const trainTargets: Buffer[] = [];
  const trainSkipSpeech: Buffer[] = [];
  const valFeats: Buffer[] = [];
  const valTargets: Buffer[] = [];
  const valSkipSpeech: Buffer[] = [];
  const manifest: ClipManifestEntry[] = [];
  let trainFrameCursor = 0;
  let valFrameCursor = 0;

  const appendClip = (
    name: string,
    split: 'train' | 'val',
    category: string,
    pcm: Float32Array,
    notes: MidiClipNote[],
    opts: {
      isSpeechOnly?: boolean;
      hasOverlappingSpeech?: boolean;
      skipSpeechLoss?: boolean;
      onsetLagSec?: number;
      sustainSegments?: Array<{ startSec: number; endSec: number }>;
    } = {},
  ) => {
    const cqt = new LogFreqCqtAnalyzer(SR, 440, HOP);
    const bufs = createNeuralFeatureBuffers();
    const ring = new Float32Array(8192);
    let hasPrev = false;

    const totalHops = Math.floor((pcm.length - 8192) / HOP);
    if (totalHops < 32) return;

    const featBuf = new Float32Array(totalHops * TIER1_NUM_PITCHES * TIER1_IN_DIM);
    const targBuf = new Uint8Array(totalHops * TIER1_NUM_PITCHES * 3); // [frame, onset, speech]
    const skipBuf = new Uint8Array(totalHops);

    const lagSec = opts.onsetLagSec ?? 0.016;
    const sustainSegs = opts.sustainSegments ?? [];

    // Precompute effective sounding end times when sustain pedal is held
    const effNotes = notes.map((n) => {
      let endSec = n.startSec + n.durationSec;
      for (const s of sustainSegs) {
        if (endSec >= s.startSec && endSec <= s.endSec) {
          endSec = Math.max(endSec, s.endSec);
        }
      }
      return {
        midi: n.midi,
        startSec: n.startSec + lagSec,
        endSec: endSec + lagSec,
      };
    });

    for (let h = 0; h < totalHops; h++) {
      const endSample = 8192 + h * HOP;
      ring.set(pcm.subarray(endSample - 8192, endSample));
      const res = cqt.analyzeBuffer(ring);
      const feat = extractNeuralFeaturesInto(
        res,
        tables,
        bufs,
        identityGain,
        zeroBias,
        zeroSmear,
        zeroSmear,
        hasPrev,
      );
      bufs.prevAdaptedX.set(bufs.adaptedX);
      bufs.prevFastLog.set(bufs.curFastLog);
      hasPrev = true;

      featBuf.set(feat, h * TIER1_NUM_PITCHES * TIER1_IN_DIM);
      skipBuf[h] = opts.skipSpeechLoss ? 1 : 0;

      // Exact acoustic frame center time for target alignment
      const tSec = (endSample - 1024) / SR;
      const tOff = h * TIER1_NUM_PITCHES * 3;

      if (opts.isSpeechOnly) {
        if (res.rmsDb > -60) {
          for (let p = 0; p < TIER1_NUM_PITCHES; p++) {
            const c0 = (TIER1_MIN_MIDI + p - 35) * 3;
            const snr = c0 >= 0 && c0 < CQT_NUM_BINS ? res.snrDb[c0] : 0;
            if (snr >= 3.5 || res.rmsDb > -44) {
              targBuf[tOff + p * 3 + 2] = 1;
            }
          }
        }
      } else {
        // Label active frames & crisp 3-hop (0..48 ms) onset windows!
        for (let k = 0; k < effNotes.length; k++) {
          const ev = effNotes[k];
          const p = ev.midi - TIER1_MIN_MIDI;
          if (p < 0 || p >= TIER1_NUM_PITCHES) continue;
          if (tSec >= ev.startSec - 0.008 && tSec <= ev.endSec) {
            targBuf[tOff + p * 3 + 0] = 1;
          }
          if (tSec >= ev.startSec - 0.008 && tSec <= ev.startSec + 0.044) {
            targBuf[tOff + p * 3 + 1] = 1;
          }
        }
        // In mixed piano+speech clips, mark high-SNR non-piano vocal-zone pitches as speech=1!
        if (opts.hasOverlappingSpeech && res.rmsDb > -52) {
          for (let p = 0; p < 32; p++) {
            if (targBuf[tOff + p * 3 + 0] === 0) {
              const c0 = (TIER1_MIN_MIDI + p - 35) * 3;
              if (c0 >= 0 && c0 < CQT_NUM_BINS && res.snrDb[c0] >= 5.5) {
                targBuf[tOff + p * 3 + 2] = 1;
              }
            }
          }
        }
      }
    }

    const fRaw = Buffer.from(featBuf.buffer, featBuf.byteOffset, featBuf.byteLength);
    const tRaw = Buffer.from(targBuf.buffer, targBuf.byteOffset, targBuf.byteLength);
    const sRaw = Buffer.from(skipBuf.buffer, skipBuf.byteOffset, skipBuf.byteLength);

    if (split === 'train') {
      manifest.push({ name, split, numFrames: totalHops, offsetFrames: trainFrameCursor, category });
      trainFeats.push(fRaw);
      trainTargets.push(tRaw);
      trainSkipSpeech.push(sRaw);
      trainFrameCursor += totalHops;
    } else {
      manifest.push({ name, split, numFrames: totalHops, offsetFrames: valFrameCursor, category });
      valFeats.push(fRaw);
      valTargets.push(tRaw);
      valSkipSpeech.push(sRaw);
      valFrameCursor += totalHops;
    }
  };

  console.log('1/5 Rendering multi-sampled FluidSynth SoundFont piano corpus (Grand, Bright, Electric, Honky-Tonk, Rhodes)...');
  const pianoPrograms = [0, 0, 1, 2, 3, 4];
  const fluidKinds: Array<{ kind: string; count: number }> = [
    { kind: 'dense_pop_arpeggio', count: 14 },
    { kind: 'isolated_triads_and_solos', count: 14 },
    { kind: 'jazz_chords_voicings', count: 10 },
    { kind: 'fast_repeats_trills', count: 10 },
    { kind: 'solo_and_low_register', count: 10 },
    { kind: 'library_songs', count: 10 },
  ];

  let clipIdx = 0;
  for (const spec of fluidKinds) {
    for (let i = 0; i < spec.count; i++) {
      clipIdx++;
      const prog = pianoPrograms[clipIdx % pianoPrograms.length];
      const { notes, sustain } = generateMusicalClip(spec.kind, rng);
      const dry = renderFluidSynthPiano(notes, prog, `fs_${clipIdx}`, sustain, 0.95);
      const split: 'train' | 'val' = i === spec.count - 1 ? 'val' : 'train';

      // Varied gain (-16 dB .. 0 dB) + room reflections + mic tilt + pink noise!
      const isQuiet = i % 3 === 1;
      const gainDb = isQuiet ? rng.range(-16, -6) : rng.range(-4, 0);
      const noiseDb = i % 4 === 0 ? null : rng.range(-56, -42);
      const beatHz = spec.kind === 'solo_and_low_register' && i % 3 === 2 ? rng.range(3.2, 6.2) : 0;

      const aug = augmentRoomAndNoise(dry, rng, {
        gainDb,
        noiseDb,
        addRoomReverb: i % 2 === 0,
        addMicTilt: i % 3 !== 0,
        addBeatingHz: beatHz,
      });

      // Every 4th clip gets overlapping multi-speaker speech mixed right over the piano!
      const mixSpeech = i % 4 === 2;
      if (mixSpeech) {
        const sp = synthesizeSpeechClip(aug.length / SR, rng, rng.int(1, 3), rng.range(0.08, 0.16));
        for (let s = 0; s < aug.length; s++) {
          aug[s] = Math.max(-0.99, Math.min(0.99, aug[s] + sp[s]));
        }
      }

      appendClip(`fluid_${spec.kind}_${i}`, split, mixSpeech ? 'fluid_piano_plus_speech' : 'fluid_piano', aug, notes, {
        hasOverlappingSpeech: mixSpeech,
        onsetLagSec: 0.014,
        sustainSegments: sustain,
      });
    }
  }

  console.log('2/5 Rendering physical-model acousticPianoSim across all 8 room/bar/detuned environments...');
  const simSongs = [
    SONG_TWINKLE,
    SONG_ODE_TO_JOY,
    SONG_MINUET_G,
    SONG_CHORD_PROGRESSION,
    SONG_FUR_ELISE_KIDS,
  ];
  for (let e = 0; e < ACOUSTIC_ENVIRONMENTS.length; e++) {
    const env = ACOUSTIC_ENVIRONMENTS[e];
    const song = simSongs[e % simSongs.length];
    const evs = songToSimEvents(song, 96 + (e % 3) * 14);
    const audio = renderAcousticPianoAudio(evs, env, { leadInSec: 0.25, tailPadSec: 0.5, seed: 1000 + e });
    const shifted: MidiClipNote[] = evs.map((ev) => ({
      midi: ev.midi,
      startSec: ev.startSec + 0.25,
      durationSec: ev.durationSec,
      velocity: ev.velocity ?? 0.72,
    }));
    const split: 'train' | 'val' = e === 1 ? 'val' : 'train';
    appendClip(`sim_${env.id}`, split, 'sim_piano', audio, shifted, {
      hasOverlappingSpeech: env.id.includes('bar') || env.id.includes('noisy'),
      onsetLagSec: 0.016,
    });
  }

  // Dedicated quiet (-12 dB) physical-model low-register + acoustic beating holds
  for (let q = 0; q < 4; q++) {
    const evs: MidiClipNote[] = [];
    let t = 0.25;
    for (let m = 38; m <= 64; m += 2) {
      evs.push({ midi: m, startSec: t, durationSec: 0.48, velocity: rng.range(0.24, 0.46) });
      t += 0.56;
    }
    const raw = renderAcousticPianoAudio(evs, ACOUSTIC_ENVIRONMENTS[q % 3], { leadInSec: 0, tailPadSec: 0.5, seed: 2000 + q });
    const aug = augmentRoomAndNoise(raw, rng, {
      gainDb: q < 2 ? -12 : -16,
      noiseDb: -46,
      addBeatingHz: q % 2 === 1 ? 4.8 : 0,
    });
    appendClip(`sim_quiet_low_${q}`, q === 3 ? 'val' : 'train', 'sim_quiet_low', aug, evs, { onsetLagSec: 0.016 });
  }

  // Dedicated physical-model isolated chords, 7ths, clusters, uneven-velocity, solo bass & fast chord repeats!
  // Covers the exact acoustic hammer-thump + overtone physics across studio, upright, detuned & iPad stand rooms.
  const chordTemplates: number[][] = [
    [0, 4, 7],        // major triad
    [0, 3, 7],        // minor triad
    [0, 3, 8],        // 1st inversion
    [0, 5, 9],        // 2nd inversion
    [0, 4, 7, 11],    // maj7
    [0, 3, 7, 10],    // min7
    [0, 4, 7, 10],    // dom7
    [0, 2, 7],        // sus2
    [0, 5, 7],        // sus4
    [0, 2, 4],        // close 2nd cluster
    [0, 1, 4],        // minor 2nd cluster
    [0, 12, 16, 19],  // two-hand octave + triad
    [0, 7, 12, 16],   // two-hand open 5th + triad
    [0],              // pure solo (strong 2f0/3f0 guard!)
  ];
  for (let c = 0; c < 14; c++) {
    const env = ACOUSTIC_ENVIRONMENTS[c % 7];
    const evs: MidiClipNote[] = [];
    let t = 0.20;
    const isRapid = c >= 10;
    const nItems = isRapid ? 24 : 14;
    for (let k = 0; k < nItems; k++) {
      const tmpl = k % 4 === 3 ? [0] : rng.pick(chordTemplates);
      const root = tmpl.length === 1 ? rng.int(36, 79) : rng.int(40, 70);
      const dur = isRapid ? rng.range(0.14, 0.28) : rng.range(0.45, 0.72);
      const gap = isRapid ? rng.range(0.16, 0.30) : rng.range(0.68, 0.90);
      const uneven = k % 3 === 1;
      for (let j = 0; j < tmpl.length; j++) {
        const midi = root + tmpl[j];
        if (midi < 36 || midi > 88) continue;
        const vel = uneven
          ? j % 2 === 0
            ? rng.range(0.80, 0.95)
            : rng.range(0.36, 0.55)
          : rng.range(0.42, 0.88);
        evs.push({
          midi,
          startSec: t + rng.range(0, isRapid ? 0.015 : 0.028),
          durationSec: dur,
          velocity: vel,
        });
      }
      t += gap;
    }
    const raw = renderAcousticPianoAudio(evs, env, { leadInSec: 0, tailPadSec: 0.45, seed: 4000 + c });
    const gainDb = c % 4 === 0 ? 0 : c % 4 === 1 ? -5 : c % 4 === 2 ? -10 : -3;
    const noiseDb = c % 3 === 2 ? -45 : null;
    const aug = augmentRoomAndNoise(raw, rng, { gainDb, noiseDb, addBeatingHz: c % 5 === 4 ? 4.2 : 0 });
    appendClip(`sim_chords_${c}`, c === 13 ? 'val' : 'train', 'sim_chords', aug, evs, {
      hasOverlappingSpeech: env.id.includes('bar') || env.id.includes('noisy'),
      onsetLagSec: 0.016,
    });
  }

  console.log('3/5 Generating pure multi-speaker speech, rowdy bar chatter & glass clinks (hard negatives)...');
  for (let s = 0; s < 10; s++) {
    const sp = synthesizeSpeechClip(6.5, rng, (s % 3) + 1, rng.range(0.10, 0.22));
    const aug = augmentRoomAndNoise(sp, rng, {
      gainDb: s < 6 ? 0 : s < 8 ? -8 : -14,
      noiseDb: s % 2 === 0 ? -46 : null,
      addRoomReverb: s % 2 === 1,
    });
    appendClip(`speech_only_${s}`, s === 9 ? 'val' : 'train', 'speech_only', aug, [], { isSpeechOnly: true });
  }
  for (const barIdx of [6, 7]) {
    const env = ACOUSTIC_ENVIRONMENTS[barIdx];
    const chatter = renderBarChatterOnly(7.0, env, 3000 + barIdx);
    appendClip(`bar_chatter_${env.id}`, barIdx === 7 ? 'val' : 'train', 'bar_chatter', chatter, [], { isSpeechOnly: true });
  }

  console.log('4/5 Loading real Casio hardware dual-session training slice (0..24.0s ONLY — 24.0..35.8s strictly held out)...');
  const realWavPath = '/tmp/piano-samples/piano-remora-dual-session-1798565888.wav';
  if (fs.existsSync(realWavPath)) {
    const buf = fs.readFileSync(realWavPath);
    const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
    const meta = extractEmbeddedWavMetadata(new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength));
    const wavSr = view.getUint32(24, true);
    const dataBytes = view.getUint32(40, true);
    const numSamples = Math.floor(Math.min(dataBytes, buf.length - 44) / 2);
    if (meta && wavSr === SR && numSamples > SR * 24) {
      const fullPcm = new Float32Array(numSamples);
      for (let i = 0; i < numSamples; i++) fullPcm[i] = view.getInt16(44 + i * 2, true) / 32768;

      // 4a. Real human talking segments (0.0..1.9s and 2.7..4.8s where zero MIDI notes exist!) -> real speech negatives!
      const spA = fullPcm.subarray(0, Math.floor(1.9 * SR));
      const spB = fullPcm.subarray(Math.floor(2.7 * SR), Math.floor(4.8 * SR));
      const realSpeechConcat = new Float32Array(spA.length + spB.length);
      realSpeechConcat.set(spA, 0);
      realSpeechConcat.set(spB, spA.length);
      appendClip('real_human_speech_0db', 'train', 'real_speech', realSpeechConcat, [], { isSpeechOnly: true });
      appendClip(
        'real_human_speech_m6db',
        'train',
        'real_speech',
        augmentRoomAndNoise(realSpeechConcat, rng, { gainDb: -6, noiseDb: -46 }),
        [],
        { isSpeechOnly: true },
      );

      // 4b. Real Casio piano playing (5.0s .. 24.0s) paired with deduplicated USB-MIDI GT (measured +75ms acoustic lag!)
      const pianoStartSec = 5.0;
      const pianoEndSec = 24.0;
      const allMidi = meta.events
        .filter(
          (e) =>
            e.source === 'midi' &&
            e.tMs >= pianoStartSec * 1000 - 200 &&
            e.tMs <= pianoEndSec * 1000 &&
            (e.type === 'noteOff' || (e.velocity ?? 1) >= 0.20),
        )
        .sort((a, b) => a.tMs - b.tMs);

      const openNotes = new Map<number, { startSec: number; vel: number }>();
      const realNotes: MidiClipNote[] = [];
      const lastOnMs = new Map<number, number>();
      for (const me of allMidi) {
        const relSec = me.tMs / 1000 - pianoStartSec;
        if (me.type === 'noteOn') {
          if (relSec < 0 || relSec >= pianoEndSec - pianoStartSec) continue;
          // Deduplicate <45ms Casio dual-layer MIDI duplicates
          if ((lastOnMs.get(me.midi) ?? -1e9) > me.tMs - 45) continue;
          lastOnMs.set(me.midi, me.tMs);
          const prev = openNotes.get(me.midi);
          if (prev) {
            realNotes.push({
              midi: me.midi,
              startSec: prev.startSec,
              durationSec: Math.max(0.08, relSec - prev.startSec),
              velocity: prev.vel,
            });
          }
          openNotes.set(me.midi, { startSec: relSec, vel: me.velocity ?? 0.5 });
        } else {
          const prev = openNotes.get(me.midi);
          if (prev) {
            realNotes.push({
              midi: me.midi,
              startSec: prev.startSec,
              durationSec: Math.max(0.08, Math.min(2.2, relSec - prev.startSec)),
              velocity: prev.vel,
            });
            openNotes.delete(me.midi);
          }
        }
      }
      openNotes.forEach((prev, midi) => {
        realNotes.push({
          midi,
          startSec: prev.startSec,
          durationSec: Math.max(0.1, Math.min(1.2, pianoEndSec - pianoStartSec - prev.startSec)),
          velocity: prev.vel,
        });
      });

      const trainSlice = fullPcm.subarray(Math.floor(pianoStartSec * SR), Math.floor(pianoEndSec * SR));
      console.log(`   Real Casio train slice (5.0..24.0s): ${realNotes.length} deduped USB-MIDI notes + 4.0s real human speech (24.0..35.8s strictly held out!)`);
      appendClip('real_casio_0db', 'train', 'real_casio', trainSlice, realNotes, {
        skipSpeechLoss: true,
        onsetLagSec: 0.075,
      });
      appendClip(
        'real_casio_m6db',
        'train',
        'real_casio_quiet',
        augmentRoomAndNoise(trainSlice, rng, { gainDb: -6, noiseDb: -48 }),
        realNotes,
        { skipSpeechLoss: true, onsetLagSec: 0.075 },
      );
      appendClip(
        'real_casio_m12db',
        'train',
        'real_casio_quiet',
        augmentRoomAndNoise(trainSlice, rng, { gainDb: -12, noiseDb: -46 }),
        realNotes,
        { skipSpeechLoss: true, onsetLagSec: 0.075 },
      );
      appendClip(
        'real_casio_m16db',
        'train',
        'real_casio_quiet',
        augmentRoomAndNoise(trainSlice, rng, { gainDb: -16, noiseDb: -50 }),
        realNotes,
        { skipSpeechLoss: true, onsetLagSec: 0.075 },
      );
    }
  }

  console.log('5/5 Writing binary dataset files to', OUT_DIR);
  fs.writeFileSync(path.join(OUT_DIR, 'train_feat.bin'), Buffer.concat(trainFeats));
  fs.writeFileSync(path.join(OUT_DIR, 'train_targ.bin'), Buffer.concat(trainTargets));
  fs.writeFileSync(path.join(OUT_DIR, 'train_skip.bin'), Buffer.concat(trainSkipSpeech));
  fs.writeFileSync(path.join(OUT_DIR, 'val_feat.bin'), Buffer.concat(valFeats));
  fs.writeFileSync(path.join(OUT_DIR, 'val_targ.bin'), Buffer.concat(valTargets));
  fs.writeFileSync(path.join(OUT_DIR, 'val_skip.bin'), Buffer.concat(valSkipSpeech));

  fs.writeFileSync(
    path.join(OUT_DIR, 'manifest.json'),
    JSON.stringify(
      {
        numPitches: TIER1_NUM_PITCHES,
        minMidi: TIER1_MIN_MIDI,
        inDim: TIER1_IN_DIM,
        hopMs: (HOP / SR) * 1000,
        trainFrames: trainFrameCursor,
        valFrames: valFrameCursor,
        clips: manifest,
      },
      null,
      2,
    ),
  );

  console.log(
    `Done in ${((Date.now() - t0) / 1000).toFixed(1)}s! Train: ${trainFrameCursor} frames (${((trainFrameCursor * HOP) / SR).toFixed(1)}s) | Val: ${valFrameCursor} frames (${((valFrameCursor * HOP) / SR).toFixed(1)}s) across ${manifest.length} clips.`,
  );
}

buildDataset();
