import { midiToName, pianoPartialFreq } from '../dsp/musicTheory';
import { MidiNoteEvent, PolyphonicDetectorConfig, PolyphonicPianoDetector } from '../dsp/polyphonicDetector';
import { SheetSong, beatToSeconds, songTotalBeats } from '../songs/types';

export interface SimNoteEvent {
  midi: number;
  startSec: number;
  durationSec: number;
  velocity?: number; // 0..1
}

export interface AcousticEnvironmentPreset {
  id: string;
  name: string;
  description: string;
  sampleRate: number;
  /** Global tuning shift in cents (e.g. -20 for an old flat upright piano) */
  globalDetuneCents: number;
  /** Random per-key detune jitter in cents */
  perKeyDetuneJitterCents: number;
  /** Inharmonicity multiplier (1.0 = concert grand, 1.4 = short-scale spinet upright) */
  inharmonicityScale: number;
  /** Wet mix of room reflections/reverb (0..0.6) */
  reverbWet: number;
  /** Reverb decay factor (0..0.85) */
  reverbDecay: number;
  /** Broadband ambient pink-ish room noise amplitude */
  roomNoiseLevel: number;
  /** 60Hz HVAC / mains hum amplitude */
  hum60HzLevel: number;
  /** High-pass cutoff Hz simulating small tablet mic roll-off (0 = flat) */
  micHighPassHz: number;
  /** Extra sustain tail seconds simulating sustain pedal / resonant soundboard */
  sustainTailSec: number;
  /** Hammer percussive thump level (0..1) */
  hammerNoiseLevel: number;
}

export const ACOUSTIC_ENVIRONMENTS: AcousticEnvironmentPreset[] = [
  {
    id: 'studio_48k',
    name: 'Studio Clean (48 kHz)',
    description: 'Close-mic acoustic grand piano at native iPad/Android 48 kHz sample rate.',
    sampleRate: 48000,
    globalDetuneCents: 0,
    perKeyDetuneJitterCents: 1.5,
    inharmonicityScale: 1.0,
    reverbWet: 0.08,
    reverbDecay: 0.25,
    roomNoiseLevel: 0.001,
    hum60HzLevel: 0,
    micHighPassHz: 35,
    sustainTailSec: 0.22,
    hammerNoiseLevel: 0.25,
  },
  {
    id: 'living_room_upright',
    name: 'Living Room Upright',
    description: 'Warm room reflections, resonant soundboard, and realistic short-string inharmonicity.',
    sampleRate: 48000,
    globalDetuneCents: -6,
    perKeyDetuneJitterCents: 3,
    inharmonicityScale: 1.25,
    reverbWet: 0.28,
    reverbDecay: 0.48,
    roomNoiseLevel: 0.004,
    hum60HzLevel: 0.0015,
    micHighPassHz: 65,
    sustainTailSec: 0.35,
    hammerNoiseLevel: 0.32,
  },
  {
    id: 'old_detuned_piano',
    name: 'Old Detuned Acoustic (-22¢)',
    description: 'Any old family piano: ~22 cents flat with per-key drift and stretched partials.',
    sampleRate: 48000,
    globalDetuneCents: -22,
    perKeyDetuneJitterCents: 6,
    inharmonicityScale: 1.45,
    reverbWet: 0.24,
    reverbDecay: 0.42,
    roomNoiseLevel: 0.005,
    hum60HzLevel: 0.002,
    micHighPassHz: 75,
    sustainTailSec: 0.32,
    hammerNoiseLevel: 0.38,
  },
  {
    id: 'noisy_family_room',
    name: 'Noisy Family Room',
    description: 'Background pink room noise, 60 Hz HVAC hum, and reflective room tail.',
    sampleRate: 48000,
    globalDetuneCents: 8,
    perKeyDetuneJitterCents: 3,
    inharmonicityScale: 1.15,
    reverbWet: 0.22,
    reverbDecay: 0.40,
    roomNoiseLevel: 0.024,
    hum60HzLevel: 0.012,
    micHighPassHz: 85,
    sustainTailSec: 0.25,
    hammerNoiseLevel: 0.3,
  },
  {
    id: 'ipad_music_stand',
    name: 'iPad on Music Stand (44.1 kHz)',
    description: 'Tablet mic high-pass roll-off (110 Hz), off-axis reflections, and 44.1 kHz clock.',
    sampleRate: 44100,
    globalDetuneCents: 4,
    perKeyDetuneJitterCents: 2.5,
    inharmonicityScale: 1.15,
    reverbWet: 0.26,
    reverbDecay: 0.45,
    roomNoiseLevel: 0.008,
    hum60HzLevel: 0.002,
    micHighPassHz: 110,
    sustainTailSec: 0.30,
    hammerNoiseLevel: 0.35,
  },
  {
    id: 'sustain_pedal_legato',
    name: 'Heavy Sustain Pedal',
    description: 'Long overlapping acoustic sustain tails testing repeated-note re-attack detection.',
    sampleRate: 48000,
    globalDetuneCents: -4,
    perKeyDetuneJitterCents: 2,
    inharmonicityScale: 1.1,
    reverbWet: 0.20,
    reverbDecay: 0.50,
    roomNoiseLevel: 0.004,
    hum60HzLevel: 0.001,
    micHighPassHz: 55,
    sustainTailSec: 0.95,
    hammerNoiseLevel: 0.35,
  },
];

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Renders physically-inspired acoustic piano audio with stretched partials, unison string beating,
 * hammer-strike transient, frequency-dependent decay, room reverb, ambient noise, and tablet mic EQ.
 */
export function renderAcousticPianoAudio(
  events: SimNoteEvent[],
  env: AcousticEnvironmentPreset,
  options?: { leadInSec?: number; tailPadSec?: number; seed?: number },
): Float32Array {
  const sr = env.sampleRate;
  const leadInSec = options?.leadInSec ?? 0.35;
  const tailPadSec = options?.tailPadSec ?? 0.65;
  const rand = mulberry32(options?.seed ?? 1337);

  let maxEnd = 0;
  for (const e of events) {
    const end = leadInSec + e.startSec + e.durationSec + env.sustainTailSec;
    if (end > maxEnd) maxEnd = end;
  }
  const totalSamples = Math.max(sr, Math.ceil((maxEnd + tailPadSec) * sr));
  const buf = new Float32Array(totalSamples);

  // Per-key stable detune offsets (like a real acoustic piano where each key drifts slightly)
  const keyDetuneMap = new Map<number, number>();
  const getKeyA4 = (midi: number): number => {
    let cents = keyDetuneMap.get(midi);
    if (cents === undefined) {
      cents = env.globalDetuneCents + (rand() * 2 - 1) * env.perKeyDetuneJitterCents;
      keyDetuneMap.set(midi, cents);
    }
    return 440 * Math.pow(2, cents / 1200);
  };

  for (const ev of events) {
    const velocity = ev.velocity ?? 0.78;
    const startIdx = Math.max(0, Math.floor((leadInSec + ev.startSec) * sr));
    const holdSamples = Math.floor(ev.durationSec * sr);
    const releaseSamples = Math.floor(env.sustainTailSec * sr);
    const totalNoteSamples = Math.min(totalSamples - startIdx, holdSamples + releaseSamples);
    if (totalNoteSamples <= 0) continue;

    const a4 = getKeyA4(ev.midi);
    const numPartials = ev.midi < 52 ? 10 : ev.midi < 72 ? 8 : 6;
    const attackSamples = Math.max(8, Math.floor(0.006 * sr)); // 6ms felt hammer bloom
    const hammerSamples = Math.min(totalNoteSamples, Math.floor(0.022 * sr));

    // Precompute partial phasor oscillators (mathematically identical to sin(w*i + phi)*exp(-t/tau), 10x faster)
    const partialCosStep: number[] = [];
    const partialSinStep: number[] = [];
    const partialRe: number[] = [];
    const partialIm: number[] = [];
    const partialDecayMul: number[] = [];
    const partialAmpCur: number[] = [];
    const unisonBeatStep = (2 * Math.PI * (0.45 + rand() * 0.65)) / sr;
    const uCos = Math.cos(unisonBeatStep);
    const uSin = Math.sin(unisonBeatStep);
    let uRe = 1.0;
    let uIm = 0.0;

    for (let k = 1; k <= numPartials; k++) {
      const f = pianoPartialFreq(ev.midi, k, a4, env.inharmonicityScale);
      if (f >= sr * 0.46) break;
      const w = (2 * Math.PI * f) / sr;
      partialCosStep.push(Math.cos(w));
      partialSinStep.push(Math.sin(w));
      const phi = rand() * Math.PI * 2;
      partialRe.push(Math.cos(phi));
      partialIm.push(Math.sin(phi));

      let baseAmp = 1 / Math.pow(k, 1.08);
      if (ev.midi < 48 && k === 1) baseAmp *= 0.62;
      if (ev.midi < 48 && k === 2) baseAmp *= 1.15;
      if (k === 2) baseAmp *= 0.92;
      partialAmpCur.push(baseAmp * velocity * 0.24);

      const baseTauSec = ev.midi < 52 ? 2.1 : ev.midi < 72 ? 1.35 : 0.75;
      const tau = baseTauSec / Math.pow(k, 0.72);
      partialDecayMul.push(Math.exp(-1 / (tau * sr)));
    }

    const activePartials = partialCosStep.length;
    const releaseDecayMul = Math.exp(-1 / (Math.max(0.06, env.sustainTailSec * 0.38) * sr));
    const hammerDecayMul = Math.exp(-1 / (0.005 * sr));
    let releaseEnv = 1.0;
    let hammerEnv = velocity * env.hammerNoiseLevel * 0.08;

    for (let i = 0; i < totalNoteSamples; i++) {
      const attackEnv = i < attackSamples ? i / attackSamples : 1.0;
      if (i >= holdSamples) {
        releaseEnv *= releaseDecayMul;
      }

      const unisonMod = 0.85 + 0.15 * uRe;
      const nextURe = uRe * uCos - uIm * uSin;
      uIm = uRe * uSin + uIm * uCos;
      uRe = nextURe;

      let sample = 0;
      for (let p = 0; p < activePartials; p++) {
        const amp = partialAmpCur[p];
        const im = partialIm[p];
        const re = partialRe[p];
        sample += amp * (p < 2 ? unisonMod : 1.0) * im;

        // Advance oscillator & decay
        const cs = partialCosStep[p];
        const sn = partialSinStep[p];
        partialRe[p] = re * cs - im * sn;
        partialIm[p] = re * sn + im * cs;
        partialAmpCur[p] = amp * partialDecayMul[p];
      }

      if (i < hammerSamples && env.hammerNoiseLevel > 0) {
        sample += (rand() * 2 - 1) * hammerEnv;
        hammerEnv *= hammerDecayMul;
      }

      buf[startIdx + i] += sample * attackEnv * releaseEnv;
    }
  }

  // Optional 1-pole high-pass filter simulating iPad/phone mic bass roll-off
  if (env.micHighPassHz > 0) {
    const rc = 1 / (2 * Math.PI * env.micHighPassHz);
    const dt = 1 / sr;
    const alpha = rc / (rc + dt);
    let prevIn = 0;
    let prevOut = 0;
    for (let i = 0; i < totalSamples; i++) {
      const cur = buf[i];
      const y = alpha * (prevOut + cur - prevIn);
      prevIn = cur;
      prevOut = y;
      buf[i] = y;
    }
  }

  // Multi-tap early reflections + feedback comb room reverb
  if (env.reverbWet > 0.001) {
    const tapMs = [17, 29, 43, 61, 89];
    const tapDelays = tapMs.map((ms) => Math.floor((ms / 1000) * sr));
    const tapGains = [0.42, 0.34, 0.28, 0.22, 0.18];
    const wetBuf = new Float32Array(totalSamples);

    for (let tIdx = 0; tIdx < tapDelays.length; tIdx++) {
      const delay = tapDelays[tIdx];
      const fb = env.reverbDecay * (0.45 - tIdx * 0.05);
      const gain = tapGains[tIdx];
      for (let i = delay; i < totalSamples; i++) {
        wetBuf[i] += (buf[i - delay] + wetBuf[i - delay] * fb) * gain;
      }
    }

    const dry = 1 - env.reverbWet * 0.4;
    const wet = env.reverbWet;
    for (let i = 0; i < totalSamples; i++) {
      buf[i] = buf[i] * dry + wetBuf[i] * wet;
    }
  }

  // Ambient pink-ish room noise + 60 Hz HVAC hum
  if (env.roomNoiseLevel > 0 || env.hum60HzLevel > 0) {
    let b0 = 0;
    let b1 = 0;
    let b2 = 0;
    const humOmega = (2 * Math.PI * 60) / sr;
    for (let i = 0; i < totalSamples; i++) {
      let noise = 0;
      if (env.roomNoiseLevel > 0) {
        const white = rand() * 2 - 1;
        b0 = 0.997 * b0 + white * 0.029;
        b1 = 0.985 * b1 + white * 0.032;
        b2 = 0.950 * b2 + white * 0.048;
        noise += (b0 + b1 + b2 + white * 0.08) * env.roomNoiseLevel * 3.0;
      }
      if (env.hum60HzLevel > 0) {
        noise +=
          env.hum60HzLevel *
          (Math.sin(humOmega * i) + 0.35 * Math.sin(humOmega * 2 * i));
      }
      buf[i] += noise;
    }
  }

  // Gentle soft limiter so loud chords never clip harshly
  for (let i = 0; i < totalSamples; i++) {
    const x = buf[i];
    if (Math.abs(x) > 0.85) {
      buf[i] = Math.tanh(x);
    }
  }

  return buf;
}

export interface BenchmarkMetrics {
  envId: string;
  envName: string;
  songId: string;
  songTitle: string;
  expectedCount: number;
  detectedCount: number;
  truePositives: number;
  falsePositives: number;
  missedCount: number;
  octaveErrors: number;
  precision: number;
  recall: number;
  f1: number;
  meanLatencyMs: number;
  maxLatencyMs: number;
  detectedEvents: MidiNoteEvent[];
  missedNotes: Array<{ midi: number; name: string; expectedMs: number }>;
  spuriousNotes: Array<{ midi: number; name: string; timeMs: number }>;
}

export function songToSimEvents(song: SheetSong, bpmOverride?: number): SimNoteEvent[] {
  const bpm = bpmOverride ?? song.bpm;
  return song.notes.map((note) => ({
    midi: note.midi,
    startSec: beatToSeconds(note.beat, bpm),
    // Realistic slight articulation gap (~88% of notated duration) for repeated notes
    durationSec: Math.max(0.14, beatToSeconds(note.durationBeats, bpm) * 0.88),
    velocity: note.hand === 'treble' ? 0.82 : 0.72,
  }));
}

/**
 * Evaluates PolyphonicPianoDetector end-to-end on a realistic acoustic simulation of a song.
 */
export function evaluateDetectorOnSong(
  song: SheetSong,
  env: AcousticEnvironmentPreset,
  options?: {
    bpmOverride?: number;
    chunkSize?: number;
    onsetWindowMs?: number;
    detectorConfig?: Partial<PolyphonicDetectorConfig>;
    seed?: number;
  },
): BenchmarkMetrics {
  const leadInSec = 0.4;
  const simEvents = songToSimEvents(song, options?.bpmOverride);
  const pcm = renderAcousticPianoAudio(simEvents, env, {
    leadInSec,
    tailPadSec: 0.6,
    seed: options?.seed ?? 2026,
  });

  const detector = new PolyphonicPianoDetector({
    sampleRate: env.sampleRate,
    ...options?.detectorConfig,
  });

  const chunkSize = options?.chunkSize ?? 512;
  const detectedOnsets: MidiNoteEvent[] = [];

  for (let offset = 0; offset < pcm.length; offset += chunkSize) {
    const slice = pcm.subarray(offset, Math.min(pcm.length, offset + chunkSize));
    const frames = detector.processSamples(slice);
    for (const f of frames) {
      for (const ev of f.events) {
        if (ev.type === 'noteOn') {
          detectedOnsets.push(ev);
        }
      }
    }
  }

  // Match detected noteOns against ground truth expected noteOns (1-to-1 within onsetWindowMs)
  const onsetWindowMs = options?.onsetWindowMs ?? 150;
  const expected = simEvents.map((e, idx) => ({
    idx,
    midi: e.midi,
    expectedMs: (leadInSec + e.startSec) * 1000,
    matched: false,
  }));
  const detMatched = new Array<boolean>(detectedOnsets.length).fill(false);

  const latencies: number[] = [];
  let truePositives = 0;

  for (const exp of expected) {
    let bestDetIdx = -1;
    let bestAbsDiff = Infinity;

    for (let j = 0; j < detectedOnsets.length; j++) {
      if (detMatched[j]) continue;
      const d = detectedOnsets[j];
      if (d.midi !== exp.midi) continue;
      const diff = d.timeMs - exp.expectedMs;
      // Allow slight early detection (up to -40ms from window lookahead) and +onsetWindowMs latency
      if (diff >= -50 && diff <= onsetWindowMs) {
        const absDiff = Math.abs(diff);
        if (absDiff < bestAbsDiff) {
          bestAbsDiff = absDiff;
          bestDetIdx = j;
        }
      }
    }

    if (bestDetIdx !== -1) {
      exp.matched = true;
      detMatched[bestDetIdx] = true;
      truePositives++;
      latencies.push(Math.max(0, detectedOnsets[bestDetIdx].timeMs - exp.expectedMs));
    }
  }

  // Count octave errors among unmatched detections
  let octaveErrors = 0;
  const spuriousNotes: Array<{ midi: number; name: string; timeMs: number }> = [];
  for (let j = 0; j < detectedOnsets.length; j++) {
    if (detMatched[j]) continue;
    const d = detectedOnsets[j];
    const isOctaveGhost = expected.some(
      (exp) =>
        Math.abs(d.midi - exp.midi) === 12 &&
        Math.abs(d.timeMs - exp.expectedMs) <= onsetWindowMs,
    );
    if (isOctaveGhost) octaveErrors++;
    spuriousNotes.push({ midi: d.midi, name: d.name, timeMs: Math.round(d.timeMs) });
  }

  const missedNotes = expected
    .filter((e) => !e.matched)
    .map((e) => ({
      midi: e.midi,
      name: midiToName(e.midi),
      expectedMs: Math.round(e.expectedMs),
    }));

  const falsePositives = detectedOnsets.length - truePositives;
  const missedCount = expected.length - truePositives;
  const precision = detectedOnsets.length > 0 ? truePositives / detectedOnsets.length : 1;
  const recall = expected.length > 0 ? truePositives / expected.length : 1;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  const meanLatencyMs =
    latencies.length > 0 ? latencies.reduce((a, b) => a + b, 0) / latencies.length : 0;
  const maxLatencyMs = latencies.length > 0 ? Math.max(...latencies) : 0;

  return {
    envId: env.id,
    envName: env.name,
    songId: song.id,
    songTitle: song.title,
    expectedCount: expected.length,
    detectedCount: detectedOnsets.length,
    truePositives,
    falsePositives,
    missedCount,
    octaveErrors,
    precision,
    recall,
    f1,
    meanLatencyMs,
    maxLatencyMs,
    detectedEvents: detectedOnsets,
    missedNotes,
    spuriousNotes,
  };
}

export function songDurationSeconds(song: SheetSong, bpmOverride?: number): number {
  return beatToSeconds(songTotalBeats(song), bpmOverride ?? song.bpm);
}
