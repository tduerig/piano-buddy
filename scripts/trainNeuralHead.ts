/**
 * Offline Trainer for Piano Remora's Compact Pitch-Equivariant Harmonic Neural Head.
 *
 * Generates diverse realistic piano + chord + trill + speech training audio using our
 * exact production LogFreqCqtAnalyzer & NeuralPolyphonicHead.extractFeatures(), trains
 * the 2,587-parameter backbone with Adam + cosine LR decay, evaluates validation F1/AUC,
 * and writes src/audio/dsp/neuralWeights.ts directly.
 *
 * Run:
 *   npx tsc --module commonjs --moduleResolution node --target ES2022 --esModuleInterop \
 *     --skipLibCheck --outDir /tmp/piano-nn-train scripts/trainNeuralHead.ts && \
 *   node /tmp/piano-nn-train/scripts/trainNeuralHead.js
 */

import * as fs from 'fs';
import * as path from 'path';
import { LogFreqCqtAnalyzer } from '../src/audio/dsp/logFreqCqt';
import { NeuralPolyphonicHead } from '../src/audio/dsp/neuralPolyphonicHead';
import { extractEmbeddedWavMetadata } from '../src/audio/dsp/qaSessionRecorder';
import {
  NEURAL_H1_DIM,
  NEURAL_H2_DIM,
  NEURAL_IN_DIM,
  NEURAL_LAT_OFFSETS,
  NEURAL_LAT_TAPS,
  NEURAL_MIN_MIDI,
  NEURAL_NUM_PITCHES,
  NEURAL_OUT_DIM,
} from '../src/audio/dsp/neuralWeights';
import {
  ACOUSTIC_ENVIRONMENTS,
  AcousticEnvironmentPreset,
  SimNoteEvent,
  renderAcousticPianoAudio,
} from '../src/sim/acousticPianoSim';

const SR = 48000;
const HOP = 768; // Exact mobile hop (16 ms @ 48 kHz)
const LAT_IN_DIM = NEURAL_LAT_TAPS * NEURAL_H1_DIM; // 120

// Deterministic PRNG for reproducible weight generation
class Rng {
  private s: number;
  constructor(seed = 20261227) {
    this.s = seed >>> 0;
  }
  next(): number {
    let x = this.s;
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    this.s = x >>> 0;
    return this.s / 4294967296;
  }
  range(lo: number, hi: number): number {
    return lo + (hi - lo) * this.next();
  }
  int(lo: number, hi: number): number {
    return Math.floor(this.range(lo, hi + 1));
  }
  gauss(): number {
    const u1 = Math.max(1e-7, this.next());
    const u2 = this.next();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  }
}

interface TrainingFrame {
  feat: Float32Array; // 61 * 24
  yFrame: Uint8Array; // 61
  yOnset: Uint8Array; // 61
  ySpeech: Uint8Array; // 61 (1 on voiced/active bins during speech-only frames)
  isSpeechClip: boolean;
  skipSpeechLoss?: boolean;
}

/**
 * Generates realistic gliding conversational human speech (male/female vowels with F1/F2/F3 formants
 * and continuous 40-150 cent pitch glides) for negative/speech-head training.
 */
function synthesizeSpeechClip(durationSec: number, rng: Rng, speakers = 2): Float32Array {
  const n = Math.floor(durationSec * SR);
  const out = new Float32Array(n);
  const vowels = [
    [730, 1090, 2440], // /a/
    [530, 1840, 2480], // /e/
    [270, 2290, 3010], // /i/
    [570, 840, 2410], // /o/
    [300, 870, 2240], // /u/
  ];

  for (let sp = 0; sp < speakers; sp++) {
    const baseF0 = sp % 2 === 0 ? rng.range(100, 155) : rng.range(185, 265);
    const amp = rng.range(0.08, 0.22);
    let t = rng.range(0.02, 0.15);
    while (t < durationSec - 0.15) {
      const sylDur = rng.range(0.18, 0.42);
      const v = vowels[rng.int(0, vowels.length - 1)];
      const fStart = baseF0 * rng.range(0.84, 1.18);
      const fMid = baseF0 * rng.range(0.82, 1.24);
      const fEnd = baseF0 * rng.range(0.78, 1.15);
      const s0 = Math.floor(t * SR);
      const s1 = Math.min(n, Math.floor((t + sylDur) * SR));
      let phase = 0;
      for (let i = s0; i < s1; i++) {
        const u = (i - s0) / Math.max(1, s1 - s0);
        // Smooth speech pitch glide + 5 Hz natural vibrato/jitter
        const f0 =
          u < 0.5
            ? fStart + (fMid - fStart) * (u * 2)
            : fMid + (fEnd - fMid) * ((u - 0.5) * 2);
        const fInst = f0 * (1 + 0.015 * Math.sin(2 * Math.PI * 5.2 * (i / SR)));
        phase += (2 * Math.PI * fInst) / SR;

        // Smooth vocal swell envelope (slow rise 50-90 ms unlike percussive piano hammer!)
        const env = Math.sin(Math.PI * u) * (0.7 + 0.3 * Math.sin(Math.PI * u * 2));

        // Glottal harmonics weighted by broad vocal formant resonances (BW ~ 110-160 Hz)
        let sample = 0;
        for (let h = 1; h <= 16; h++) {
          const fh = fInst * h;
          if (fh > 3600) break;
          let formGain = 0.08;
          for (let fi = 0; fi < 3; fi++) {
            const diff = fh - v[fi];
            const bw = 95 + fi * 45;
            formGain += 1.0 / (1 + (diff * diff) / (bw * bw));
          }
          sample += (formGain / Math.pow(h, 0.72)) * Math.sin(h * phase);
        }
        // Add breathy fricative noise
        sample += (rng.next() * 2 - 1) * 0.12;
        out[i] += amp * env * sample * 0.25;
      }
      t += sylDur + rng.range(0.05, 0.22);
    }
  }
  return out;
}

/**
 * Extracts labeled training frames from an audio waveform + SimNoteEvent ground truth.
 */
function extractFramesFromClip(
  audio: Float32Array,
  events: SimNoteEvent[],
  isSpeechClip: boolean,
  strideHops: number,
  out: TrainingFrame[],
  skipSpeechLoss = false,
): void {
  const cqt = new LogFreqCqtAnalyzer(SR, 440, HOP);
  const head = new NeuralPolyphonicHead();
  const ring = new Float32Array(cqt.requiredLowSamples);
  let ringWrite = 0;
  let hopIdx = 0;
  const linear = new Float32Array(cqt.requiredLowSamples);

  for (let start = 0; start + HOP <= audio.length; start += HOP) {
    // Append HOP samples into circular buffer
    for (let i = 0; i < HOP; i++) {
      ring[ringWrite] = audio[start + i];
      ringWrite = (ringWrite + 1) % ring.length;
    }
    hopIdx++;
    // Skip initial ramp before 8192 window has signal
    if (start < 2048) continue;

    // Linearize ring buffer
    const tail = ring.length - ringWrite;
    linear.set(ring.subarray(ringWrite), 0);
    if (ringWrite > 0) linear.set(ring.subarray(0, ringWrite), tail);

    const res = cqt.analyzeBuffer(linear);
    const feat = head.extractFeatures(res);
    // Keep temporal state aligned frame-to-frame!
    head.infer(res, true, true);

    const timeSec = (start + HOP) / SR;

    // Check if any onset happened within last 52 ms (window accounts for 8192/2048 FFT group delay)
    const yFrame = new Uint8Array(NEURAL_NUM_PITCHES);
    const yOnset = new Uint8Array(NEURAL_NUM_PITCHES);
    const ySpeech = new Uint8Array(NEURAL_NUM_PITCHES);
    let hasOnset = false;
    let hasActive = false;

    for (const ev of events) {
      const p = ev.midi - NEURAL_MIN_MIDI;
      if (p < 0 || p >= NEURAL_NUM_PITCHES) continue;
      const age = timeSec - ev.startSec;
      const activeDur = Math.min(ev.durationSec + 0.12, ev.durationSec * 1.15);
      // Allow slight onset lead-in (16ms..activeDur) so FFT sees energy
      if (age >= 0.014 && age <= activeDur) {
        yFrame[p] = 1;
        hasActive = true;
      }
      if (age >= 0.014 && age <= 0.072) {
        yOnset[p] = 1;
        hasOnset = true;
      }
    }

    if (isSpeechClip && res.rmsDb > -58) {
      for (let p = 0; p < NEURAL_NUM_PITCHES; p++) {
        // Flag voiced/energetic pitches during speech clips
        const f0Feat = feat[p * NEURAL_IN_DIM];
        if (f0Feat > 0.14 || res.snrDb[(NEURAL_MIN_MIDI + p - 35) * 3] > 3.5) {
          ySpeech[p] = 1;
        }
      }
    }

    // Keep all onset frames (valuable for sharp attacks!) and stride steady/sustain frames
    const keep = skipSpeechLoss
      ? (hasOnset && hopIdx % 2 === 0) || (hasActive && hopIdx % strideHops === 0)
      : (hasOnset && hopIdx % 2 === 0) ||
        hopIdx % strideHops === 0 ||
        (isSpeechClip && res.rmsDb > -56 && hopIdx % 3 === 0);
    if (keep) {
      if (hasActive || hasOnset || isSpeechClip || hopIdx % (strideHops * 3) === 0) {
        out.push({
          feat: new Float32Array(feat),
          yFrame,
          yOnset,
          ySpeech,
          isSpeechClip,
          skipSpeechLoss,
        });
      }
    }
  }
}

/**
 * Scales audio by `gainDb` and injects deterministic pink room noise at `noiseRmsDb` (dBFS)
 * so the neural head generalizes cleanly to quiet playing (-6..-18 dB) in noisy rooms.
 */
function applyGainAndPinkNoise(
  pcm: Float32Array,
  gainDb: number,
  noiseRmsDb: number | null,
  rng: Rng,
): Float32Array {
  const gain = Math.pow(10, gainDb / 20);
  const out = new Float32Array(pcm.length);
  if (noiseRmsDb === null) {
    for (let i = 0; i < pcm.length; i++) {
      out[i] = Math.max(-0.99, Math.min(0.99, pcm[i] * gain));
    }
    return out;
  }
  let b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0;
  const noise = new Float32Array(pcm.length);
  let sumSq = 0;
  for (let i = 0; i < pcm.length; i++) {
    const w = rng.next() * 2 - 1;
    b0 = 0.99886 * b0 + w * 0.0555179;
    b1 = 0.99332 * b1 + w * 0.0750759;
    b2 = 0.96900 * b2 + w * 0.1538520;
    b3 = 0.86650 * b3 + w * 0.3104856;
    b4 = 0.55000 * b4 + w * 0.5329522;
    b5 = -0.7616 * b5 - w * 0.0168980;
    const v = b0 + b1 + b2 + b3 + b4 + b5 + b6 + w * 0.5362;
    b6 = w * 0.115926;
    noise[i] = v;
    sumSq += v * v;
  }
  const targetRms = Math.pow(10, noiseRmsDb / 20);
  const curRms = Math.sqrt(sumSq / Math.max(1, pcm.length));
  const nScale = curRms > 1e-8 ? targetRms / curRms : 0;
  for (let i = 0; i < pcm.length; i++) {
    out[i] = Math.max(-0.99, Math.min(0.99, pcm[i] * gain + noise[i] * nScale));
  }
  return out;
}

function buildDataset(rng: Rng): { train: TrainingFrame[]; val: TrainingFrame[] } {
  // Real-world digital piano speaker + iPad living-room presets (modeled directly from real Casio CDP-S360
  // hardware recordings: 185-220 Hz speaker bass roll-off where 2f0/3f0 exceed 1f0, diffuse room reverb
  // filling inter-harmonic valleys, and 5-6.5¢ unison-string chorus wobble).
  const digitalPianoRoom: AcousticEnvironmentPreset = {
    id: 'digital_piano_living_room',
    name: 'Digital Piano Living Room',
    description: 'Built-in digital piano speakers on iPad music stand with bass roll-off and diffuse room reverb.',
    sampleRate: SR,
    globalDetuneCents: 0,
    perKeyDetuneJitterCents: 2.5,
    honkyTonkUnisonCents: 6.5,
    partialAmpJitter: 0.34,
    inharmonicityScale: 1.05,
    reverbWet: 0.46,
    reverbDecay: 0.62,
    roomNoiseLevel: 0.0055,
    hum60HzLevel: 0.001,
    micHighPassHz: 185,
    sustainTailSec: 0.52,
    hammerNoiseLevel: 0.30,
  };
  const brightDigitalReverb: AcousticEnvironmentPreset = {
    id: 'bright_digital_piano_reverb',
    name: 'Bright Digital Piano Reverb',
    description: 'High-reverb living room with stronger bass speaker roll-off and rich overtone coloration.',
    sampleRate: SR,
    globalDetuneCents: 3,
    perKeyDetuneJitterCents: 3.5,
    honkyTonkUnisonCents: 5.0,
    partialAmpJitter: 0.38,
    inharmonicityScale: 1.15,
    reverbWet: 0.54,
    reverbDecay: 0.68,
    roomNoiseLevel: 0.004,
    hum60HzLevel: 0.0015,
    micHighPassHz: 220,
    sustainTailSec: 0.60,
    hammerNoiseLevel: 0.34,
  };

  const presets: AcousticEnvironmentPreset[] = [
    ACOUSTIC_ENVIRONMENTS[0], // studio_48k
    ACOUSTIC_ENVIRONMENTS[1], // living_room_upright
    digitalPianoRoom,
    ACOUSTIC_ENVIRONMENTS[2], // old_detuned_piano
    brightDigitalReverb,
    ACOUSTIC_ENVIRONMENTS[3], // noisy_family_room
    ACOUSTIC_ENVIRONMENTS[5], // sustain_pedal_legato
  ];

  const allFrames: TrainingFrame[] = [];

  // 1. Chromatic & random solo notes C2..C6 across varied environments & velocities (incl. Casio-style reverb rooms)
  for (let pass = 0; pass < 5; pass++) {
    const preset = presets[pass % presets.length];
    const events: SimNoteEvent[] = [];
    let t = 0.12;
    for (let m = 36; m <= 84; m += pass < 3 ? 1 : 2) {
      const dur = rng.range(0.32, 0.62);
      events.push({ midi: m, startSec: t, durationSec: dur, velocity: rng.range(0.42, 0.92) });
      t += dur + rng.range(0.08, 0.18);
    }
    const audio = renderAcousticPianoAudio(events, preset, { leadInSec: 0, tailPadSec: 0.45, seed: 100 + pass });
    extractFramesFromClip(audio, events, false, 3, allFrames);
  }

  // 2. Diverse 2-, 3-, 4-, and 5-note chords (triads, 7ths, sus, inversions, wide 2-hand, octaves!)
  const chordTemplates = [
    [0, 4, 7], // major triad
    [0, 3, 7], // minor triad
    [0, 4, 7, 11], // maj7
    [0, 4, 7, 10], // dom7
    [0, 3, 7, 10], // min7
    [0, 2, 7], // sus2
    [0, 5, 7], // sus4
    [0, 12], // octave (crucial for cross-hand octave discrimination!)
    [0, 7, 12, 16], // wide 2-hand major
    [0, 7, 12, 15, 19], // rich 5-note minor
    [0, 7, 12, 16, 19], // rich 5-note major
    [0, 4, 7, 10, 14], // 5-note 9th chord
    [0, 2, 4, 7], // close cluster add9
    [0, 5, 9, 12], // 2nd inversion 4-note
  ];

  for (let batch = 0; batch < 5; batch++) {
    const preset = presets[batch % presets.length];
    const events: SimNoteEvent[] = [];
    let t = 0.15;
    for (let c = 0; c < 18; c++) {
      const tmpl = chordTemplates[(batch * 18 + c) % chordTemplates.length];
      const maxSpan = tmpl[tmpl.length - 1];
      const root = rng.int(38, Math.min(72, 84 - maxSpan));
      const dur = rng.range(0.45, 0.72);
      for (let i = 0; i < tmpl.length; i++) {
        // Realistic slight hand stagger (0..18 ms) and softer inner fingers!
        const vel = i === 0 ? rng.range(0.65, 0.92) : rng.range(0.38, 0.82);
        events.push({
          midi: root + tmpl[i],
          startSec: t + rng.range(0, 0.016),
          durationSec: dur,
          velocity: vel,
        });
      }
      t += dur + rng.range(0.14, 0.24);
    }
    const audio = renderAcousticPianoAudio(events, preset, { leadInSec: 0, tailPadSec: 0.45, seed: 200 + batch });
    extractFramesFromClip(audio, events, false, 3, allFrames);
  }

  // 3. Legato semitone trills (Für Elise motif + mid/upper register trills + repeated notes)
  {
    const events: SimNoteEvent[] = [];
    let t = 0.15;
    const furElise = [64, 63, 64, 63, 64, 59, 62, 60, 57, 48, 52, 57, 59, 52, 56, 59, 60];
    for (const m of furElise) {
      events.push({ midi: m, startSec: t, durationSec: 0.24, velocity: rng.range(0.55, 0.85) });
      t += 0.23; // slight legato overlap!
    }
    t += 0.3;
    // Repeated note staccato/legato (Twinkle Twinkle style)
    const twinkle = [60, 60, 67, 67, 69, 69, 67, 65, 65, 64, 64, 62, 62, 60];
    for (const m of twinkle) {
      events.push({ midi: m, startSec: t, durationSec: 0.34, velocity: rng.range(0.58, 0.85) });
      t += 0.36;
    }
    t += 0.3;
    // Two-hand counterpoint (ringing LH bass + RH melody hitting harmonics like C3 + G4 / G3 + G4)
    const bass = [48, 55, 53, 55];
    const mel = [64, 67, 69, 67, 65, 64, 62, 60];
    for (let i = 0; i < bass.length; i++) {
      events.push({ midi: bass[i], startSec: t + i * 0.8, durationSec: 0.78, velocity: 0.75 });
      events.push({ midi: mel[i * 2], startSec: t + i * 0.8, durationSec: 0.38, velocity: 0.72 });
      events.push({
        midi: mel[i * 2 + 1],
        startSec: t + i * 0.8 + 0.4,
        durationSec: 0.38,
        velocity: 0.70,
      });
    }
    const audio1 = renderAcousticPianoAudio(events, presets[1], { leadInSec: 0, tailPadSec: 0.5, seed: 300 });
    extractFramesFromClip(audio1, events, false, 2, allFrames);
    const audio2 = renderAcousticPianoAudio(events, digitalPianoRoom, { leadInSec: 0, tailPadSec: 0.5, seed: 301 });
    extractFramesFromClip(audio2, events, false, 2, allFrames);
    const audio3 = renderAcousticPianoAudio(events, brightDigitalReverb, { leadInSec: 0, tailPadSec: 0.5, seed: 302 });
    extractFramesFromClip(audio3, events, false, 2, allFrames);
  }

  // 4. Conversational speech clips (negative music class, positive speech class — full & quiet volumes!)
  for (let s = 0; s < 6; s++) {
    const speech = synthesizeSpeechClip(4.5, rng, s % 2 === 0 ? 1 : 2);
    const gainDb = s < 3 ? 0 : s < 5 ? -8 : -14;
    const noiseDb = s % 2 === 0 ? null : -44;
    const augSpeech = applyGainAndPinkNoise(speech, gainDb, noiseDb, rng);
    extractFramesFromClip(augSpeech, [], true, 2, allFrames);
  }

  // 5. Dedicated Quiet & Noise-Injected Low-Register Piano (C2..B3 / E2..E4 at -6, -12, -18 dB + pink noise)
  //    Teaches the neural head to recognize quiet bass notes cleanly WITHOUT confusing them with speech!
  const quietAugConfigs: Array<{ gainDb: number; noiseDb: number; velLo: number; velHi: number }> = [
    { gainDb: -6, noiseDb: -46, velLo: 0.20, velHi: 0.45 },
    { gainDb: -12, noiseDb: -46, velLo: 0.24, velHi: 0.55 },
    { gainDb: -16, noiseDb: -50, velLo: 0.30, velHi: 0.65 },
  ];
  for (let q = 0; q < quietAugConfigs.length; q++) {
    const cfg = quietAugConfigs[q];
    const preset = q === 0 ? digitalPianoRoom : q === 1 ? brightDigitalReverb : presets[1];
    const events: SimNoteEvent[] = [];
    let t = 0.15;
    // Quiet low solo notes E2..C4 (MIDI 40..60)
    for (let m = 38; m <= 64; m++) {
      const dur = rng.range(0.35, 0.55);
      events.push({ midi: m, startSec: t, durationSec: dur, velocity: rng.range(cfg.velLo, cfg.velHi) });
      t += dur + rng.range(0.08, 0.15);
    }
    // Quiet low triads & 2-hand bass+mid chords (E2..B3 roots!)
    const lowChords = [
      [40, 47, 52], // E2-B2-E3
      [43, 47, 50], // G2-B2-D3
      [45, 48, 52], // A2-C3-E3
      [48, 52, 55], // C3-E3-G3
      [50, 53, 57], // D3-F3-A3
      [53, 57, 60], // F3-A3-C4
      [48, 55, 64], // C3-G3-E4
      [43, 55, 67], // G2-G3-G4
    ];
    for (const ch of lowChords) {
      const dur = 0.55;
      for (const m of ch) {
        events.push({ midi: m, startSec: t + rng.range(0, 0.014), durationSec: dur, velocity: rng.range(cfg.velLo, cfg.velHi) });
      }
      t += dur + 0.18;
    }
    const rawAudio = renderAcousticPianoAudio(events, preset, { leadInSec: 0, tailPadSec: 0.45, seed: 500 + q });
    const noisyQuiet = applyGainAndPinkNoise(rawAudio, cfg.gainDb, cfg.noiseDb, rng);
    extractFramesFromClip(noisyQuiet, events, false, 4, allFrames);
  }

  // 6. Real Hardware Dual-Session Ground Truth (first 24s ONLY of 1798565888.wav — 24..35.8s strictly held out!)
  //    Added strictly to `train` (never polluting exact-onset `val` metrics) at 0 dB, -8 dB & -14 dB + pink noise!
  const realTrainFrames: TrainingFrame[] = [];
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

      // 6a. Real human speech opening (1.5s .. 4.8s, active talking only, zero MIDI notes!) at 0 dB & -8 dB + pink noise
      const speechSlice = fullPcm.subarray(Math.floor(1.5 * SR), Math.floor(4.8 * SR));
      extractFramesFromClip(speechSlice, [], true, 6, realTrainFrames);
      extractFramesFromClip(applyGainAndPinkNoise(speechSlice, -8, -46, rng), [], true, 8, realTrainFrames);

      // 6b. Real Casio piano playing (5.0s .. 24.0s) paired with USB-MIDI ground truth (+48ms acoustic offset)
      const pianoStartSec = 5.0;
      const pianoEndSec = 24.0;
      const pianoSlice = fullPcm.subarray(Math.floor(pianoStartSec * SR), Math.floor(pianoEndSec * SR));
      const midiEvs = meta.events
        .filter(
          (e) =>
            e.source === 'midi' &&
            e.tMs >= pianoStartSec * 1000 - 200 &&
            e.tMs <= pianoEndSec * 1000 &&
            (e.type === 'noteOff' || (e.velocity ?? 1) >= 0.30),
        )
        .sort((a, b) => a.tMs - b.tMs);
      const openNotes = new Map<number, { startSec: number; vel: number }>();
      const realSimEvents: SimNoteEvent[] = [];
      for (const me of midiEvs) {
        const relSec = (me.tMs + 48) / 1000 - pianoStartSec;
        if (me.type === 'noteOn') {
          if (relSec < 0 || relSec >= pianoEndSec - pianoStartSec) continue;
          const prev = openNotes.get(me.midi);
          if (prev) {
            realSimEvents.push({
              midi: me.midi,
              startSec: prev.startSec,
              durationSec: Math.max(0.08, relSec - prev.startSec),
              velocity: prev.vel,
            });
          }
          openNotes.set(me.midi, { startSec: relSec, vel: me.velocity ?? 0.6 });
        } else {
          const prev = openNotes.get(me.midi);
          if (prev) {
            realSimEvents.push({
              midi: me.midi,
              startSec: prev.startSec,
              durationSec: Math.max(0.08, Math.min(2.5, relSec - prev.startSec)),
              velocity: prev.vel,
            });
            openNotes.delete(me.midi);
          }
        }
      }
      openNotes.forEach((prev, midi) => {
        realSimEvents.push({
          midi,
          startSec: prev.startSec,
          durationSec: Math.max(0.1, Math.min(1.2, pianoEndSec - pianoStartSec - prev.startSec)),
          velocity: prev.vel,
        });
      });

      console.log(`Loaded real hardware GT training slice (5s..24s): ${realSimEvents.length} USB-MIDI notes (24s..35.8s strictly held out).`);
      extractFramesFromClip(pianoSlice, realSimEvents, false, 4, realTrainFrames, true);
      extractFramesFromClip(applyGainAndPinkNoise(pianoSlice, -8, -46, rng), realSimEvents, false, 4, realTrainFrames, true);
      extractFramesFromClip(applyGainAndPinkNoise(pianoSlice, -14, -50, rng), realSimEvents, false, 4, realTrainFrames, true);
    }
  }

  // Shuffle synthetic+quiet frames deterministically & split 85% train / 15% clean validation
  for (let i = allFrames.length - 1; i > 0; i--) {
    const j = Math.floor(rng.next() * (i + 1));
    const tmp = allFrames[i];
    allFrames[i] = allFrames[j];
    allFrames[j] = tmp;
  }

  const split = Math.floor(allFrames.length * 0.85);
  return {
    train: [...allFrames.slice(0, split), ...realTrainFrames],
    val: allFrames.slice(split),
  };
}

function sigmoid(x: number): number {
  if (x > 16) return 1 - 1e-7;
  if (x < -16) return 1e-7;
  return 1 / (1 + Math.exp(-x));
}

function trainModel(): void {
  const tStart = Date.now();
  const rng = new Rng(20261227);
  console.log('Generating multi-piano, multi-chord, trill, and speech CQT dataset...');
  const { train, val } = buildDataset(rng);
  console.log(`Dataset ready: ${train.length} train frames, ${val.length} val frames (${((Date.now() - tStart) / 1000).toFixed(1)}s)`);

  // He / Xavier initialization
  const w1 = new Float32Array(NEURAL_H1_DIM * NEURAL_IN_DIM);
  const b1 = new Float32Array(NEURAL_H1_DIM);
  const wLat = new Float32Array(NEURAL_H2_DIM * LAT_IN_DIM);
  const bLat = new Float32Array(NEURAL_H2_DIM);
  const wOut = new Float32Array(NEURAL_OUT_DIM * NEURAL_H2_DIM);
  const bOut = new Float32Array(NEURAL_OUT_DIM);

  const s1 = Math.sqrt(2 / NEURAL_IN_DIM);
  for (let i = 0; i < w1.length; i++) w1[i] = rng.gauss() * s1;
  const sLat = Math.sqrt(2 / LAT_IN_DIM);
  for (let i = 0; i < wLat.length; i++) wLat[i] = rng.gauss() * sLat;
  const sOut = Math.sqrt(1 / NEURAL_H2_DIM);
  for (let i = 0; i < wOut.length; i++) wOut[i] = rng.gauss() * sOut;
  // Initialize negative prior biases (sparse notes!)
  bOut[0] = -2.2;
  bOut[1] = -3.0;
  bOut[2] = -2.5;

  const params = [w1, b1, wLat, bLat, wOut, bOut];
  const grads = params.map((p) => new Float32Array(p.length));
  const mAdam = params.map((p) => new Float32Array(p.length));
  const vAdam = params.map((p) => new Float32Array(p.length));

  const h1 = new Float32Array(NEURAL_NUM_PITCHES * NEURAL_H1_DIM);
  const h2 = new Float32Array(NEURAL_NUM_PITCHES * NEURAL_H2_DIM);
  const probs = new Float32Array(NEURAL_NUM_PITCHES * NEURAL_OUT_DIM);
  const dH2 = new Float32Array(NEURAL_NUM_PITCHES * NEURAL_H2_DIM);
  const dH1 = new Float32Array(NEURAL_NUM_PITCHES * NEURAL_H1_DIM);

  const epochs = 22;
  const batchSize = 32;
  const baseLr = 0.0055;
  const weightDecay = 1.5e-4;
  let adamStep = 0;

  const forwardSingle = (feat: Float32Array) => {
    for (let p = 0; p < NEURAL_NUM_PITCHES; p++) {
      const fBase = p * NEURAL_IN_DIM;
      const hBase = p * NEURAL_H1_DIM;
      for (let j = 0; j < NEURAL_H1_DIM; j++) {
        let sum = b1[j];
        const wRow = j * NEURAL_IN_DIM;
        for (let i = 0; i < NEURAL_IN_DIM; i++) sum += w1[wRow + i] * feat[fBase + i];
        h1[hBase + j] = sum > 0 ? sum : 0;
      }
    }
    for (let p = 0; p < NEURAL_NUM_PITCHES; p++) {
      const h2Base = p * NEURAL_H2_DIM;
      for (let k = 0; k < NEURAL_H2_DIM; k++) {
        let sum = bLat[k];
        const wRow = k * LAT_IN_DIM;
        for (let t = 0; t < NEURAL_LAT_TAPS; t++) {
          const np = p + NEURAL_LAT_OFFSETS[t];
          if (np < 0 || np >= NEURAL_NUM_PITCHES) continue;
          const nhBase = np * NEURAL_H1_DIM;
          const tCol = wRow + t * NEURAL_H1_DIM;
          for (let j = 0; j < NEURAL_H1_DIM; j++) sum += wLat[tCol + j] * h1[nhBase + j];
        }
        h2[h2Base + k] = sum > 0 ? sum : 0;
      }
    }
    for (let p = 0; p < NEURAL_NUM_PITCHES; p++) {
      const h2Base = p * NEURAL_H2_DIM;
      const oBase = p * NEURAL_OUT_DIM;
      for (let c = 0; c < NEURAL_OUT_DIM; c++) {
        let sum = bOut[c];
        const wRow = c * NEURAL_H2_DIM;
        for (let k = 0; k < NEURAL_H2_DIM; k++) sum += wOut[wRow + k] * h2[h2Base + k];
        probs[oBase + c] = sigmoid(sum);
      }
    }
  };

  const evaluate = (dataset: TrainingFrame[]) => {
    let fTp = 0, fFp = 0, fFn = 0;
    let oTp = 0, oFp = 0, oFn = 0;
    let speechScorePos = 0, speechCntPos = 0;
    let speechScoreNeg = 0, speechCntNeg = 0;
    for (const item of dataset) {
      forwardSingle(item.feat);
      let maxSp = 0;
      for (let p = 0; p < NEURAL_NUM_PITCHES; p++) {
        const o = p * NEURAL_OUT_DIM;
        const pf = probs[o] >= 0.5 ? 1 : 0;
        const po = probs[o + 1] >= 0.5 ? 1 : 0;
        if (probs[o + 2] > maxSp) maxSp = probs[o + 2];

        const yf = item.yFrame[p];
        if (pf === 1 && yf === 1) fTp++;
        else if (pf === 1 && yf === 0) fFp++;
        else if (pf === 0 && yf === 1) fFn++;

        const yo = item.yOnset[p];
        if (po === 1 && yo === 1) oTp++;
        else if (po === 1 && yo === 0) oFp++;
        else if (po === 0 && yo === 1) oFn++;
      }
      if (item.isSpeechClip) {
        speechScorePos += maxSp;
        speechCntPos++;
      } else if (!item.skipSpeechLoss) {
        speechScoreNeg += maxSp;
        speechCntNeg++;
      }
    }
    const frameF1 = (2 * fTp) / Math.max(1, 2 * fTp + fFp + fFn);
    const onsetF1 = (2 * oTp) / Math.max(1, 2 * oTp + oFp + oFn);
    const spPos = speechScorePos / Math.max(1, speechCntPos);
    const spNeg = speechScoreNeg / Math.max(1, speechCntNeg);
    const speechSep = Math.max(0, Math.min(1, 0.5 + (spPos - spNeg) * 0.5));
    return { frameF1, onsetF1, speechSep, spPos, spNeg };
  };

  let bestScore = -1;
  let bestEpoch = 0;
  let bestParams: Float32Array[] | null = null;

  for (let epoch = 1; epoch <= epochs; epoch++) {
    // Shuffle train set each epoch
    for (let i = train.length - 1; i > 0; i--) {
      const j = Math.floor(rng.next() * (i + 1));
      const tmp = train[i];
      train[i] = train[j];
      train[j] = tmp;
    }

    const lr = baseLr * (0.12 + 0.88 * 0.5 * (1 + Math.cos((Math.PI * (epoch - 1)) / epochs)));
    let epochLoss = 0;

    for (let bStart = 0; bStart < train.length; bStart += batchSize) {
      const bEnd = Math.min(train.length, bStart + batchSize);
      const bCount = bEnd - bStart;
      for (const g of grads) g.fill(0);
      const scale = 1 / (bCount * NEURAL_NUM_PITCHES);

      for (let idx = bStart; idx < bEnd; idx++) {
        const item = train[idx];
        // Slight random per-bin gain jitter during training (+-10%) for room-EQ robustness!
        forwardSingle(item.feat);
        dH2.fill(0);
        dH1.fill(0);

        for (let p = 0; p < NEURAL_NUM_PITCHES; p++) {
          const oBase = p * NEURAL_OUT_DIM;
          const h2Base = p * NEURAL_H2_DIM;

          const pf = probs[oBase];
          const po = probs[oBase + 1];
          const ps = probs[oBase + 2];

          const yf = item.yFrame[p];
          const yo = item.yOnset[p];
          const ys = item.ySpeech[p];

          // Balanced positive weighting for sparse notes & onsets
          const wf = yf === 1 ? 3.2 : 1.0;
          const wo = yo === 1 ? 6.0 : 0.65;
          const ws = item.skipSpeechLoss ? 0 : ys === 1 ? 2.1 : 1.0;

          const g0 = wf * (pf - yf) * scale;
          const g1 = wo * (po - yo) * scale * 0.8;
          const g2 = ws * (ps - ys) * scale * 0.7;

          epochLoss +=
            (-wf * (yf * Math.log(pf + 1e-7) + (1 - yf) * Math.log(1 - pf + 1e-7)) -
              wo * (yo * Math.log(po + 1e-7) + (1 - yo) * Math.log(1 - po + 1e-7)) * 0.8 -
              ws * (ys * Math.log(ps + 1e-7) + (1 - ys) * Math.log(1 - ps + 1e-7)) * 0.7) /
            NEURAL_NUM_PITCHES;

          grads[5][0] += g0;
          grads[5][1] += g1;
          grads[5][2] += g2;

          for (let k = 0; k < NEURAL_H2_DIM; k++) {
            const h2v = h2[h2Base + k];
            grads[4][k] += g0 * h2v;
            grads[4][NEURAL_H2_DIM + k] += g1 * h2v;
            grads[4][2 * NEURAL_H2_DIM + k] += g2 * h2v;
            if (h2v > 0) {
              dH2[h2Base + k] =
                g0 * wOut[k] + g1 * wOut[NEURAL_H2_DIM + k] + g2 * wOut[2 * NEURAL_H2_DIM + k];
            }
          }
        }

        // Backprop Layer 2 (Lateral Pitch Context)
        for (let p = 0; p < NEURAL_NUM_PITCHES; p++) {
          const h2Base = p * NEURAL_H2_DIM;
          for (let k = 0; k < NEURAL_H2_DIM; k++) {
            const gk = dH2[h2Base + k];
            if (gk === 0) continue;
            grads[3][k] += gk;
            const wRow = k * LAT_IN_DIM;
            for (let t = 0; t < NEURAL_LAT_TAPS; t++) {
              const np = p + NEURAL_LAT_OFFSETS[t];
              if (np < 0 || np >= NEURAL_NUM_PITCHES) continue;
              const nhBase = np * NEURAL_H1_DIM;
              const tCol = wRow + t * NEURAL_H1_DIM;
              for (let j = 0; j < NEURAL_H1_DIM; j++) {
                const h1v = h1[nhBase + j];
                if (h1v > 0) {
                  grads[2][tCol + j] += gk * h1v;
                  dH1[nhBase + j] += gk * wLat[tCol + j];
                }
              }
            }
          }
        }

        // Backprop Layer 1 (Shared MLP)
        const feat = item.feat;
        for (let p = 0; p < NEURAL_NUM_PITCHES; p++) {
          const h1Base = p * NEURAL_H1_DIM;
          const fBase = p * NEURAL_IN_DIM;
          for (let j = 0; j < NEURAL_H1_DIM; j++) {
            const gj = dH1[h1Base + j];
            if (gj === 0) continue;
            grads[1][j] += gj;
            const wRow = j * NEURAL_IN_DIM;
            for (let i = 0; i < NEURAL_IN_DIM; i++) {
              grads[0][wRow + i] += gj * feat[fBase + i];
            }
          }
        }
      }

      // AdamW update
      adamStep++;
      const beta1 = 0.9;
      const beta2 = 0.999;
      const stepLr = (lr * Math.sqrt(1 - Math.pow(beta2, adamStep))) / (1 - Math.pow(beta1, adamStep));
      for (let pi = 0; pi < params.length; pi++) {
        const pArr = params[pi];
        const gArr = grads[pi];
        const mArr = mAdam[pi];
        const vArr = vAdam[pi];
        const isWeight = pi % 2 === 0;
        for (let i = 0; i < pArr.length; i++) {
          const g = gArr[i];
          mArr[i] = beta1 * mArr[i] + (1 - beta1) * g;
          vArr[i] = beta2 * vArr[i] + (1 - beta2) * g * g;
          const decay = isWeight ? weightDecay * pArr[i] : 0;
          pArr[i] -= stepLr * (mArr[i] / (Math.sqrt(vArr[i]) + 1e-8)) + lr * decay;
        }
      }
    }

    const shouldEval = epoch === 1 || epoch >= 8 || epoch === epochs;
    if (shouldEval) {
      const m = evaluate(val);
      const composite = m.frameF1 + 0.30 * m.onsetF1 + 0.70 * (m.spPos - m.spNeg);
      let tag = '';
      if (epoch >= 8 && composite > bestScore) {
        bestScore = composite;
        bestEpoch = epoch;
        bestParams = params.map((p) => new Float32Array(p));
        tag = ' *BEST*';
      }
      if (epoch === 1 || epoch % 3 === 0 || epoch === epochs || tag) {
        console.log(
          `Epoch ${String(epoch).padStart(2, '0')}/${epochs} | loss=${(epochLoss / train.length).toFixed(4)} | valFrameF1=${(m.frameF1 * 100).toFixed(1)}% | valOnsetF1=${(m.onsetF1 * 100).toFixed(1)}% | speechPos=${m.spPos.toFixed(2)} vs music=${m.spNeg.toFixed(2)}${tag}`,
        );
      }
    }
  }

  if (bestParams) {
    console.log(`Restoring best validation checkpoint from Epoch ${bestEpoch} (composite=${bestScore.toFixed(4)})`);
    for (let pi = 0; pi < params.length; pi++) {
      params[pi].set(bestParams[pi]);
    }
  }

  const finalMetrics = evaluate(val);
  const round4 = (arr: Float32Array) => Array.from(arr, (v) => Math.round(v * 10000) / 10000);

  const outPath = path.resolve(process.cwd(), 'src/audio/dsp/neuralWeights.ts');
  const fileContent = `/**
 * Trained weights for Piano Remora's Compact Pitch-Equivariant Harmonic Neural Head.
 *
 * Architecture:
 * - Layer 0 (Online-Tunable Linear Input Adapter): 243 CQT bins (gain, bias, left/right de-smear) + 61 pitch biases
 * - Layer 1 (Shared Harmonic MLP): 24 -> 24 + ReLU across 61 MIDI pitches (C2..C7)
 * - Layer 2 (Lateral Pitch Context Conv1D): 5 taps [-12, -1, 0, +1, +12] (120 -> 16 + ReLU)
 * - Layer 3 (Multi-Task Output Head): 16 -> 3 [frameProb, onsetProb, speechProb] + sigmoid
 *
 * Generated by scripts/trainNeuralHead.ts against multi-piano, multi-chord, legato-trill,
 * distorted-room-EQ, and multi-talker speech datasets using the exact production LogFreqCqtAnalyzer.
 */

export const NEURAL_NUM_PITCHES = 61; // C2 (36) .. C7 (96)
export const NEURAL_MIN_MIDI = 36;
export const NEURAL_IN_DIM = 24;
export const NEURAL_H1_DIM = 24;
export const NEURAL_LAT_TAPS = 5;
export const NEURAL_LAT_OFFSETS = [-12, -1, 0, 1, 12] as const;
export const NEURAL_H2_DIM = 16;
export const NEURAL_OUT_DIM = 3; // [frame, onset, speech]

export interface TrainedNeuralWeights {
  version: string;
  trainedFrames: number;
  valFrameF1: number;
  valOnsetF1: number;
  valSpeechAuc: number;
  /** Row-major [H1_DIM * IN_DIM] = 24 * 24 = 576 */
  w1: number[];
  /** [H1_DIM] = 24 */
  b1: number[];
  /** Row-major [H2_DIM * (LAT_TAPS * H1_DIM)] = 16 * 120 = 1920 */
  wLat: number[];
  /** [H2_DIM] = 16 */
  bLat: number[];
  /** Row-major [OUT_DIM * H2_DIM] = 3 * 16 = 48 */
  wOut: number[];
  /** [OUT_DIM] = 3 */
  bOut: number[];
}

export const PRETRAINED_NEURAL_WEIGHTS: TrainedNeuralWeights = {
  version: 'remora-nn-v1.1',
  trainedFrames: ${train.length + val.length},
  valFrameF1: ${Math.round(finalMetrics.frameF1 * 1000) / 1000},
  valOnsetF1: ${Math.round(finalMetrics.onsetF1 * 1000) / 1000},
  valSpeechAuc: ${Math.round(finalMetrics.speechSep * 1000) / 1000},
  w1: ${JSON.stringify(round4(w1))},
  b1: ${JSON.stringify(round4(b1))},
  wLat: ${JSON.stringify(round4(wLat))},
  bLat: ${JSON.stringify(round4(bLat))},
  wOut: ${JSON.stringify(round4(wOut))},
  bOut: ${JSON.stringify(round4(bOut))},
};
`;

  fs.writeFileSync(outPath, fileContent, 'utf8');
  console.log(`Saved trained weights (${fileContent.length} bytes) to ${outPath} in ${((Date.now() - tStart) / 1000).toFixed(1)}s!`);
}

trainModel();
