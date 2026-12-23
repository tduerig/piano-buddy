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
  /** Global tuning shift in cents (e.g. -32 for an old flat dive-bar upright) */
  globalDetuneCents: number;
  /** Random per-key detune jitter in cents */
  perKeyDetuneJitterCents: number;
  /** Honky-tonk detune between unison strings of the same key (cents, 0 = well-tuned) */
  honkyTonkUnisonCents?: number;
  /** Random per-partial amplitude perturbation (0..0.4) to prevent synthetic overfitting */
  partialAmpJitter?: number;
  /** Inharmonicity multiplier (1.0 = concert grand, 1.55 = worn bar spinet) */
  inharmonicityScale: number;
  /** Wet mix of room reflections/reverb (0..0.6) */
  reverbWet: number;
  /** Reverb decay factor (0..0.85) */
  reverbDecay: number;
  /** Broadband ambient pink-ish room noise amplitude */
  roomNoiseLevel: number;
  /** 60Hz HVAC / fridge / neon hum amplitude */
  hum60HzLevel: number;
  /** High-pass cutoff Hz simulating small tablet mic roll-off (0 = flat) */
  micHighPassHz: number;
  /** Extra sustain tail seconds simulating sustain pedal / resonant soundboard */
  sustainTailSec: number;
  /** Hammer percussive thump level (0..1) */
  hammerNoiseLevel: number;
  /** Number of overlapping nearby talking voices (speech formants + pitch glides) */
  chatterSpeakers?: number;
  /** Amplitude of nearby talking voices (0..0.25) */
  chatterLevel?: number;
  /** Rate of clinking glasses / silverware / bar table thumps per second */
  barImpactsPerSec?: number;
  /** Amplitude of glass clinks & bar impacts */
  barImpactLevel?: number;
}

export const ACOUSTIC_ENVIRONMENTS: AcousticEnvironmentPreset[] = [
  {
    id: 'studio_48k',
    name: 'Studio Clean (48 kHz)',
    description: 'Close-mic acoustic grand piano at native iPad/Android 48 kHz sample rate.',
    sampleRate: 48000,
    globalDetuneCents: 0,
    perKeyDetuneJitterCents: 1.5,
    honkyTonkUnisonCents: 0.8,
    partialAmpJitter: 0.12,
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
    honkyTonkUnisonCents: 1.5,
    partialAmpJitter: 0.18,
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
    honkyTonkUnisonCents: 3.5,
    partialAmpJitter: 0.22,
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
    description: 'Background pink room noise, 60 Hz HVAC hum, light chatter, and reflective tail.',
    sampleRate: 48000,
    globalDetuneCents: 8,
    perKeyDetuneJitterCents: 3,
    honkyTonkUnisonCents: 1.8,
    partialAmpJitter: 0.18,
    inharmonicityScale: 1.15,
    reverbWet: 0.22,
    reverbDecay: 0.40,
    roomNoiseLevel: 0.022,
    hum60HzLevel: 0.012,
    micHighPassHz: 85,
    sustainTailSec: 0.25,
    hammerNoiseLevel: 0.3,
    chatterSpeakers: 2,
    chatterLevel: 0.035,
  },
  {
    id: 'ipad_music_stand',
    name: 'iPad on Music Stand (44.1 kHz)',
    description: 'Tablet mic high-pass roll-off (110 Hz), off-axis reflections, and 44.1 kHz clock.',
    sampleRate: 44100,
    globalDetuneCents: 4,
    perKeyDetuneJitterCents: 2.5,
    honkyTonkUnisonCents: 1.5,
    partialAmpJitter: 0.18,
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
    honkyTonkUnisonCents: 1.5,
    partialAmpJitter: 0.16,
    inharmonicityScale: 1.1,
    reverbWet: 0.20,
    reverbDecay: 0.50,
    roomNoiseLevel: 0.004,
    hum60HzLevel: 0.001,
    micHighPassHz: 55,
    sustainTailSec: 0.95,
    hammerNoiseLevel: 0.35,
  },
  {
    id: 'noisy_bar_honkytonk',
    name: 'Noisy Bar (-32¢ Honky-Tonk)',
    description: 'Dirty -32¢ flat bar upright (±11¢ key drift, 7¢ unison detune), 4 talking voices, clinking glasses & crowd din.',
    sampleRate: 48000,
    globalDetuneCents: -32,
    perKeyDetuneJitterCents: 11,
    honkyTonkUnisonCents: 7.0,
    partialAmpJitter: 0.28,
    inharmonicityScale: 1.58,
    reverbWet: 0.34,
    reverbDecay: 0.52,
    roomNoiseLevel: 0.036,
    hum60HzLevel: 0.018,
    micHighPassHz: 90,
    sustainTailSec: 0.38,
    hammerNoiseLevel: 0.45,
    chatterSpeakers: 4,
    chatterLevel: 0.095,
    barImpactsPerSec: 1.8,
    barImpactLevel: 0.14,
  },
  {
    id: 'loud_bar_speech_storm',
    name: 'Rowdy Bar (Talking Over Piano)',
    description: 'Sharp +24¢ battered upright with loud nearby voices talking/laughing directly over the iPad mic + glass clinks.',
    sampleRate: 48000,
    globalDetuneCents: 24,
    perKeyDetuneJitterCents: 10,
    honkyTonkUnisonCents: 8.5,
    partialAmpJitter: 0.30,
    inharmonicityScale: 1.62,
    reverbWet: 0.36,
    reverbDecay: 0.54,
    roomNoiseLevel: 0.044,
    hum60HzLevel: 0.020,
    micHighPassHz: 100,
    sustainTailSec: 0.34,
    hammerNoiseLevel: 0.48,
    chatterSpeakers: 5,
    chatterLevel: 0.135,
    barImpactsPerSec: 2.5,
    barImpactLevel: 0.18,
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
 * Adds realistic multi-speaker human speech chatter (prosodic gliding glottal pitch,
 * time-varying F1/F2/F3 vowel formants, syllable bursts, consonant fricatives) plus
 * inharmonic bar glass clinks and low table thumps directly into `buf`.
 */
function addBarChatterAndImpacts(
  buf: Float32Array,
  sr: number,
  env: AcousticEnvironmentPreset,
  rand: () => number,
): void {
  const totalSamples = buf.length;
  const speakers = env.chatterSpeakers ?? 0;
  const chatterLevel = env.chatterLevel ?? 0;

  if (speakers > 0 && chatterLevel > 0) {
    const perSpeakerAmp = chatterLevel / Math.sqrt(speakers);
    // Pre-define vowel formant centers (Hz): [F1, F2, F3]
    const vowels: Array<[number, number, number]> = [
      [730, 1090, 2440], // /a/
      [530, 1840, 2480], // /e/
      [270, 2290, 3010], // /i/
      [570, 840, 2410], // /o/
      [300, 870, 2240], // /u/
      [660, 1720, 2410], // /ae/
    ];

    for (let sp = 0; sp < speakers; sp++) {
      // Mix male (105-155 Hz) and female (175-255 Hz) voices
      const baseF0 = sp % 2 === 0 ? 110 + rand() * 45 : 175 + rand() * 75;
      let cursor = Math.floor(rand() * 0.25 * sr);

      while (cursor < totalSamples) {
        // Syllable duration 90-240ms + pause 40-260ms
        const sylSec = 0.09 + rand() * 0.16;
        const sylSamples = Math.min(totalSamples - cursor, Math.floor(sylSec * sr));
        const pauseSamples = Math.floor((0.04 + rand() * 0.24) * sr);
        const isFricative = rand() < 0.22;
        const gain = perSpeakerAmp * (0.55 + rand() * 0.85);

        if (isFricative) {
          // Unvoiced consonant burst ("s", "sh", "t", "ch")
          let prevW = 0;
          for (let i = 0; i < sylSamples; i++) {
            const envWin = Math.sin((Math.PI * i) / Math.max(1, sylSamples));
            const white = rand() * 2 - 1;
            const hp = white - 0.72 * prevW; // emphasize 3-7 kHz sibilance
            prevW = white;
            buf[cursor + i] += hp * envWin * gain * 0.38;
          }
        } else {
          // Voiced syllable with gliding prosodic pitch contour + vowel formants
          const f0Start = baseF0 * (0.88 + rand() * 0.26);
          const glideRatio = 0.84 + rand() * 0.34; // realistic speech intonation glide (±2.5-3.5 semitones!)
          const f0End = f0Start * glideRatio;
          const vibratoHz = 4.5 + rand() * 3.0;
          const vibratoDepth = 0.012 + rand() * 0.018;
          const [f1, f2, f3] = vowels[Math.floor(rand() * vowels.length)];

          // Synthesize 10 integer glottal harmonics weighted by Lorentzian vowel formants
          const numHarm = 10;
          const harmWeights = new Float32Array(numHarm);
          let wNorm = 0;
          for (let h = 1; h <= numHarm; h++) {
            const fh = ((f0Start + f0End) * 0.5) * h;
            const r1 = 1 / (1 + Math.pow((fh - f1) / 140, 2));
            const r2 = 0.8 / (1 + Math.pow((fh - f2) / 220, 2));
            const r3 = 0.4 / (1 + Math.pow((fh - f3) / 300, 2));
            const w = (0.12 + r1 + r2 + r3) / Math.pow(h, 0.75);
            harmWeights[h - 1] = w;
            wNorm += w;
          }
          for (let h = 0; h < numHarm; h++) harmWeights[h] /= Math.max(0.01, wNorm);

          let phase = rand() * Math.PI * 2;
          const invLen = 1 / Math.max(1, sylSamples);
          const twoPiOverSr = (2 * Math.PI) / sr;

          for (let i = 0; i < sylSamples; i++) {
            const u = i * invLen;
            const envWin = Math.pow(Math.sin(Math.PI * u), 0.75);
            const curF0 =
              (f0Start + (f0End - f0Start) * u) *
              (1 + vibratoDepth * Math.sin(2 * Math.PI * vibratoHz * (i / sr)));
            phase += curF0 * twoPiOverSr;

            // Fast Chebyshev-like harmonic sum using sin(h * phase)
            let v = 0;
            for (let h = 1; h <= numHarm; h++) {
              v += harmWeights[h - 1] * Math.sin(h * phase);
            }
            buf[cursor + i] += v * envWin * gain * 1.1;
          }
        }

        cursor += sylSamples + pauseSamples;
      }
    }
  }

  // Clinking glasses / silverware pings + low bar table thumps
  const impactsPerSec = env.barImpactsPerSec ?? 0;
  const impactLevel = env.barImpactLevel ?? 0;
  if (impactsPerSec > 0 && impactLevel > 0) {
    const durationSec = totalSamples / sr;
    const totalImpacts = Math.max(1, Math.round(durationSec * impactsPerSec));
    for (let k = 0; k < totalImpacts; k++) {
      const startIdx = Math.floor(rand() * Math.max(1, totalSamples - sr * 0.25));
      const isGlassClink = rand() < 0.65;
      const amp = impactLevel * (0.45 + rand() * 0.75);

      if (isGlassClink) {
        // 3 inharmonic high-Q glass modes (2.4 - 6.2 kHz)
        const fA = 2400 + rand() * 2200;
        const fB = fA * (1.37 + rand() * 0.42); // deliberately non-integer inharmonic ratio
        const fC = fA * (2.19 + rand() * 0.35);
        const len = Math.min(totalSamples - startIdx, Math.floor((0.12 + rand() * 0.14) * sr));
        const dA = Math.exp(-1 / (0.045 * sr));
        const dB = Math.exp(-1 / (0.028 * sr));
        const wA = (2 * Math.PI * fA) / sr;
        const wB = (2 * Math.PI * fB) / sr;
        const wC = (2 * Math.PI * fC) / sr;
        let eA = amp * 0.55;
        let eB = amp * 0.35;
        for (let i = 0; i < len; i++) {
          const s =
            eA * Math.sin(wA * i) +
            eB * (Math.sin(wB * i) + 0.5 * Math.sin(wC * i));
          buf[startIdx + i] += s;
          eA *= dA;
          eB *= dB;
        }
      } else {
        // Low muffled bar table thump / door bump (55 - 125 Hz)
        const fThump = 55 + rand() * 70;
        const len = Math.min(totalSamples - startIdx, Math.floor(0.09 * sr));
        const dec = Math.exp(-1 / (0.022 * sr));
        const wT = (2 * Math.PI * fThump) / sr;
        let eT = amp * 0.9;
        for (let i = 0; i < len; i++) {
          buf[startIdx + i] += eT * Math.sin(wT * i);
          eT *= dec;
        }
      }
    }
  }
}

/**
 * Renders physically-inspired acoustic piano audio with stretched partials, multi-string
 * honky-tonk unison detuning, hammer-strike transient, frequency-dependent decay, room reverb,
 * multi-speaker bar chatter, glass clinks, ambient noise, and tablet mic EQ.
 */
export function renderAcousticPianoAudio(
  events: SimNoteEvent[],
  env: AcousticEnvironmentPreset,
  options?: { leadInSec?: number; tailPadSec?: number; seed?: number; minDurationSec?: number },
): Float32Array {
  const sr = env.sampleRate;
  const leadInSec = options?.leadInSec ?? 0.35;
  const tailPadSec = options?.tailPadSec ?? 0.65;
  const rand = mulberry32(options?.seed ?? 1337);

  let maxEnd = options?.minDurationSec ?? 0;
  for (const e of events) {
    const end = leadInSec + e.startSec + e.durationSec + env.sustainTailSec;
    if (end > maxEnd) maxEnd = end;
  }
  const totalSamples = Math.max(sr, Math.ceil((maxEnd + tailPadSec) * sr));
  const buf = new Float32Array(totalSamples);

  const keyDetuneMap = new Map<number, number>();
  const getKeyA4 = (midi: number): number => {
    let cents = keyDetuneMap.get(midi);
    if (cents === undefined) {
      cents = env.globalDetuneCents + (rand() * 2 - 1) * env.perKeyDetuneJitterCents;
      keyDetuneMap.set(midi, cents);
    }
    return 440 * Math.pow(2, cents / 1200);
  };

  const honkyCents = env.honkyTonkUnisonCents ?? 1.2;
  const partialJitter = env.partialAmpJitter ?? 0.15;

  for (const ev of events) {
    const velocity = ev.velocity ?? 0.78;
    const startIdx = Math.max(0, Math.floor((leadInSec + ev.startSec) * sr));
    const holdSamples = Math.floor(ev.durationSec * sr);
    const releaseSamples = Math.floor(env.sustainTailSec * sr);
    const totalNoteSamples = Math.min(totalSamples - startIdx, holdSamples + releaseSamples);
    if (totalNoteSamples <= 0) continue;

    const a4 = getKeyA4(ev.midi);
    const numPartials = ev.midi < 52 ? 10 : ev.midi < 72 ? 8 : 6;
    const attackSamples = Math.max(8, Math.floor(0.006 * sr));
    const hammerSamples = Math.min(totalNoteSamples, Math.floor(0.022 * sr));

    // Honky-tonk pianos have noticeably detuned unison strings (creating real dual-string beating!)
    const partialCosStep: number[] = [];
    const partialSinStep: number[] = [];
    const partialRe: number[] = [];
    const partialIm: number[] = [];
    const partialDecayMul: number[] = [];
    const partialAmpCur: number[] = [];

    const f0Approx = pianoPartialFreq(ev.midi, 1, a4, env.inharmonicityScale);
    const unisonBeatHz = Math.max(0.35, f0Approx * (Math.pow(2, honkyCents / 1200) - 1));
    const unisonBeatStep = (2 * Math.PI * unisonBeatHz) / sr;
    const uCos = Math.cos(unisonBeatStep);
    const uSin = Math.sin(unisonBeatStep);
    let uRe = 1.0;
    let uIm = 0.0;
    const unisonDepth = Math.min(0.42, 0.12 + honkyCents * 0.035);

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
      // Perturb partial amplitudes so DSP cannot rely on an idealized synthetic curve
      const jitterMul = 1 + (rand() * 2 - 1) * partialJitter;
      partialAmpCur.push(baseAmp * jitterMul * velocity * 0.24);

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

      const unisonMod = 1 - unisonDepth + unisonDepth * uRe;
      const nextURe = uRe * uCos - uIm * uSin;
      uIm = uRe * uSin + uIm * uCos;
      uRe = nextURe;

      let sample = 0;
      for (let p = 0; p < activePartials; p++) {
        const amp = partialAmpCur[p];
        const im = partialIm[p];
        const re = partialRe[p];
        sample += amp * (p < 3 ? unisonMod : 1.0) * im;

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

  // Mix in realistic bar chatter (speech formants + glides) and glass clinks BEFORE room reverb & mic EQ
  addBarChatterAndImpacts(buf, sr, env, rand);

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

  // Ambient pink-ish room noise + 60 Hz HVAC/fridge hum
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

  // Soft mic limiter so loud bar noise + chords clip realistically without digital wrap
  for (let i = 0; i < totalSamples; i++) {
    const x = buf[i];
    if (Math.abs(x) > 0.85) {
      buf[i] = Math.tanh(x);
    }
  }

  return buf;
}

/**
 * Renders pure bar ambience (talking voices, glass clinks, table thumps, HVAC hum, crowd din)
 * with ZERO piano notes — used as an adversarial false-positive torture test!
 */
export function renderBarChatterOnly(
  durationSec: number,
  env: AcousticEnvironmentPreset,
  seed: number = 9001,
): Float32Array {
  return renderAcousticPianoAudio([], env, {
    leadInSec: 0,
    tailPadSec: 0,
    minDurationSec: durationSec,
    seed,
  });
}

/**
 * Encodes a mono Float32Array PCM buffer (-1..1) as a standard 16-bit PCM WAV byte buffer.
 */
export function encodeWav16(samples: Float32Array, sampleRate: number): Uint8Array {
  const numSamples = samples.length;
  const dataBytes = numSamples * 2;
  const buffer = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buffer);

  const writeAscii = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeAscii(0, 'RIFF');
  view.setUint32(4, 36 + dataBytes, true);
  writeAscii(8, 'WAVE');
  writeAscii(12, 'fmt ');
  view.setUint32(16, 16, true); // PCM chunk size
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true); // byte rate
  view.setUint16(32, 2, true); // block align
  view.setUint16(34, 16, true); // bits per sample
  writeAscii(36, 'data');
  view.setUint32(40, dataBytes, true);

  let offset = 44;
  for (let i = 0; i < numSamples; i++) {
    const clamped = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, Math.round(clamped * 32767), true);
    offset += 2;
  }

  return new Uint8Array(buffer);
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
  estimatedA4Hz: number;
  detectedEvents: MidiNoteEvent[];
  missedNotes: Array<{ midi: number; name: string; expectedMs: number }>;
  spuriousNotes: Array<{ midi: number; name: string; timeMs: number }>;
}

export function songToSimEvents(song: SheetSong, bpmOverride?: number): SimNoteEvent[] {
  const bpm = bpmOverride ?? song.bpm;
  return song.notes.map((note) => ({
    midi: note.midi,
    startSec: beatToSeconds(note.beat, bpm),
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
  const leadInSec = 0.45;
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
  let lastEstimatedA4 = 440;

  for (let offset = 0; offset < pcm.length; offset += chunkSize) {
    const slice = pcm.subarray(offset, Math.min(pcm.length, offset + chunkSize));
    const frames = detector.processSamples(slice);
    for (const f of frames) {
      lastEstimatedA4 = f.estimatedA4Hz;
      for (const ev of f.events) {
        if (ev.type === 'noteOn') {
          detectedOnsets.push(ev);
        }
      }
    }
  }

  const onsetWindowMs = options?.onsetWindowMs ?? 155;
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
    estimatedA4Hz: lastEstimatedA4,
    detectedEvents: detectedOnsets,
    missedNotes,
    spuriousNotes,
  };
}

export function songDurationSeconds(song: SheetSong, bpmOverride?: number): number {
  return beatToSeconds(songTotalBeats(song), bpmOverride ?? song.bpm);
}

export interface DurationNoteResult {
  midi: number;
  name: string;
  expectedDurationMs: number;
  measuredDurationMs: number | null;
  onsetLatencyMs: number | null;
  releaseLatencyMs: number | null;
  durationErrorMs: number | null;
  noteOnCount: number;
  noteOffCount: number;
}

export interface DurationBenchmarkMetrics {
  envId: string;
  envName: string;
  results: DurationNoteResult[];
  detectedCount: number;
  meanOnsetLatencyMs: number;
  meanReleaseLatencyMs: number;
  meanAbsDurationErrorMs: number;
  meanMeasuredDurationMs: number;
}

/**
 * Evaluates onset latency, damper-drop release latency, and measured `noteOff.durationMs`
 * fidelity on a sequence of notes with specified durations inside any acoustic environment.
 */
export function evaluateNoteDurationFidelity(
  notes: Array<{ midi: number; durationSec: number; velocity?: number }>,
  env: AcousticEnvironmentPreset,
  options?: {
    gapSec?: number;
    leadInSec?: number;
    tailPadSec?: number;
    chunkSize?: number;
    detectorConfig?: Partial<PolyphonicDetectorConfig>;
    seed?: number;
  },
): DurationBenchmarkMetrics {
  const leadInSec = options?.leadInSec ?? 0.45;
  const gapSec = options?.gapSec ?? 0.72;
  const tailPadSec = options?.tailPadSec ?? 0.9;
  const chunkSize = options?.chunkSize ?? 512;

  const simEvents: SimNoteEvent[] = [];
  let cursorSec = 0;
  for (const n of notes) {
    simEvents.push({
      midi: n.midi,
      startSec: cursorSec,
      durationSec: n.durationSec,
      velocity: n.velocity ?? 0.80,
    });
    cursorSec += n.durationSec + gapSec;
  }

  const pcm = renderAcousticPianoAudio(simEvents, env, {
    leadInSec,
    tailPadSec,
    seed: options?.seed ?? 2026,
  });

  const detector = new PolyphonicPianoDetector({
    sampleRate: env.sampleRate,
    ...options?.detectorConfig,
  });

  const allEvents: MidiNoteEvent[] = [];
  for (let offset = 0; offset < pcm.length; offset += chunkSize) {
    const slice = pcm.subarray(offset, Math.min(pcm.length, offset + chunkSize));
    for (const f of detector.processSamples(slice)) {
      for (const ev of f.events) {
        allEvents.push(ev);
      }
    }
  }

  const results: DurationNoteResult[] = [];
  const onsetLatencies: number[] = [];
  const releaseLatencies: number[] = [];
  const absDurationErrors: number[] = [];
  const measuredDurations: number[] = [];

  for (let i = 0; i < simEvents.length; i++) {
    const ev = simEvents[i];
    const expOnMs = (leadInSec + ev.startSec) * 1000;
    const expDurMs = ev.durationSec * 1000;
    const expOffMs = expOnMs + expDurMs;
    const windowEndMs =
      i + 1 < simEvents.length
        ? (leadInSec + simEvents[i + 1].startSec) * 1000 - 40
        : (pcm.length / env.sampleRate) * 1000;

    const noteOns = allEvents.filter(
      (e) =>
        e.type === 'noteOn' &&
        e.midi === ev.midi &&
        e.timeMs >= expOnMs - 40 &&
        e.timeMs <= Math.min(expOnMs + 180, windowEndMs),
    );
    const firstOn = noteOns[0] ?? null;

    const noteOffs = firstOn
      ? allEvents.filter(
          (e) =>
            e.type === 'noteOff' &&
            e.midi === ev.midi &&
            e.timeMs >= firstOn.timeMs &&
            e.timeMs <= windowEndMs,
        )
      : [];
    const firstOff = noteOffs[0] ?? null;

    const onsetLatencyMs = firstOn ? Math.max(0, firstOn.timeMs - expOnMs) : null;
    const releaseLatencyMs = firstOff ? firstOff.timeMs - expOffMs : null;
    const measuredDurationMs =
      firstOff && typeof firstOff.durationMs === 'number'
        ? firstOff.durationMs
        : firstOn && firstOff
          ? Math.max(0, firstOff.timeMs - firstOn.timeMs)
          : null;
    const durationErrorMs = measuredDurationMs !== null ? measuredDurationMs - expDurMs : null;

    if (onsetLatencyMs !== null) onsetLatencies.push(onsetLatencyMs);
    if (releaseLatencyMs !== null) releaseLatencies.push(releaseLatencyMs);
    if (measuredDurationMs !== null) measuredDurations.push(measuredDurationMs);
    if (durationErrorMs !== null) absDurationErrors.push(Math.abs(durationErrorMs));

    results.push({
      midi: ev.midi,
      name: midiToName(ev.midi),
      expectedDurationMs: expDurMs,
      measuredDurationMs,
      onsetLatencyMs,
      releaseLatencyMs,
      durationErrorMs,
      noteOnCount: noteOns.length,
      noteOffCount: noteOffs.length,
    });
  }

  const avg = (arr: number[]) =>
    arr.length > 0 ? arr.reduce((a, b) => a + b, 0) / arr.length : 0;

  return {
    envId: env.id,
    envName: env.name,
    results,
    detectedCount: measuredDurations.length,
    meanOnsetLatencyMs: avg(onsetLatencies),
    meanReleaseLatencyMs: avg(releaseLatencies),
    meanAbsDurationErrorMs: avg(absDurationErrors),
    meanMeasuredDurationMs: avg(measuredDurations),
  };
}

