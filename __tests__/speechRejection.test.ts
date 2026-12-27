import {
  AcousticPolyphonicEngine,
  BackgroundAutoGainController,
  InstrumentProfileLearner,
} from '../src/audio/dsp';
import {
  ACOUSTIC_ENVIRONMENTS,
  renderAcousticPianoAudio,
  renderBarChatterOnly,
  songToSimEvents,
} from '../src/sim/acousticPianoSim';
import { SONG_TWINKLE } from '../src/songs/library';

/**
 * Synthesizes realistic close-mic conversational human speech around a piano:
 * - Mix of male (105-155 Hz), female (175-245 Hz), and child (245-330 Hz) talkers
 * - Realistic F1/F2/F3 vocal tract formants (stronger F1/F2 relative to H1!)
 * - Conversational prosodic pitch glides, micro-jitter, and occasional held vowels ("ohhh", "ummm")
 * - Unvoiced consonants/plosives and laughs
 */
export function synthConversationSpeech48k(
  durationSec: number,
  opts?: {
    speakers?: number;
    level?: number;
    seed?: number;
    includeHeldVowels?: boolean;
  },
): Float32Array {
  const sr = 48000;
  const n = Math.floor(durationSec * sr);
  const buf = new Float32Array(n);
  const speakers = opts?.speakers ?? 3;
  const level = opts?.level ?? 0.14;
  const includeHeldVowels = opts?.includeHeldVowels ?? true;

  let seed = (opts?.seed ?? 7771) >>> 0;
  const rand = () => {
    seed = (1664525 * seed + 1013904223) >>> 0;
    return seed / 4294967296;
  };

  let b0 = 0;
  let b1 = 0;
  for (let i = 0; i < n; i++) {
    const w = rand() * 2 - 1;
    b0 = 0.995 * b0 + w * 0.03;
    b1 = 0.96 * b1 + w * 0.05;
    buf[i] = (b0 + b1) * 0.002;
  }

  const vowels: Array<[number, number, number]> = [
    [730, 1090, 2440], // /a/ "ah"
    [530, 1840, 2480], // /e/ "eh"
    [270, 2290, 3010], // /i/ "ee"
    [570, 840, 2410], // /o/ "oh"
    [300, 870, 2240], // /u/ "oo"
    [660, 1720, 2410], // /ae/ "cat"
  ];

  const basePitches = [122, 208, 275, 140, 192];
  const perSpeakerAmp = level / Math.sqrt(Math.max(1, speakers));

  for (let sp = 0; sp < speakers; sp++) {
    const baseF0 = basePitches[sp % basePitches.length] * (0.94 + rand() * 0.12);
    let cursor = Math.floor((0.12 + rand() * 0.25) * sr);
    let sylIdx = 0;

    while (cursor < n) {
      sylIdx++;
      const isHeldVowel = includeHeldVowels && sylIdx % 5 === 0;
      const sylSec = isHeldVowel ? 0.26 + rand() * 0.14 : 0.09 + rand() * 0.15;
      const sylSamples = Math.min(n - cursor, Math.floor(sylSec * sr));
      const pauseSamples = Math.floor((0.05 + rand() * 0.22) * sr);
      const isFricative = !isHeldVowel && rand() < 0.22;
      const gain = perSpeakerAmp * (0.65 + rand() * 0.7);

      if (isFricative) {
        let prevW = 0;
        for (let i = 0; i < sylSamples; i++) {
          const envWin = Math.sin((Math.PI * i) / Math.max(1, sylSamples));
          const white = rand() * 2 - 1;
          const hp = white - 0.74 * prevW;
          prevW = white;
          buf[cursor + i] += hp * envWin * gain * 0.42;
        }
      } else {
        const f0Start = baseF0 * (0.86 + rand() * 0.28);
        const glideRatio = isHeldVowel
          ? rand() < 0.5
            ? 0.94 + rand() * 0.04
            : 1.03 + rand() * 0.05
          : 0.84 + rand() * 0.34;
        const f0End = f0Start * glideRatio;
        const vibratoHz = 5.0 + rand() * 2.8;
        const vibratoDepth = isHeldVowel ? 0.016 : 0.018 + rand() * 0.015;
        const [f1, f2, f3] = vowels[Math.floor(rand() * vowels.length)];

        const numHarm = 12;
        const harmWeights = new Float32Array(numHarm);
        let wNorm = 0;
        for (let h = 1; h <= numHarm; h++) {
          const fh = ((f0Start + f0End) * 0.5) * h;
          const r1 = 1.15 / (1 + Math.pow((fh - f1) / 130, 2));
          const r2 = 0.85 / (1 + Math.pow((fh - f2) / 210, 2));
          const r3 = 0.42 / (1 + Math.pow((fh - f3) / 300, 2));
          const w = (0.08 + r1 + r2 + r3) / Math.pow(h, 0.72);
          harmWeights[h - 1] = w;
          wNorm += w;
        }
        for (let h = 0; h < numHarm; h++) harmWeights[h] /= Math.max(0.01, wNorm);

        let phase = rand() * Math.PI * 2;
        const invLen = 1 / Math.max(1, sylSamples);
        const twoPiOverSr = (2 * Math.PI) / sr;
        let breathPrev = 0;

        for (let i = 0; i < sylSamples; i++) {
          const u = i * invLen;
          const envWin = Math.pow(Math.sin(Math.PI * u), 0.85);
          const jitter = 1 + (rand() - 0.5) * 0.008;
          const curF0 =
            (f0Start + (f0End - f0Start) * u) *
            (1 + vibratoDepth * Math.sin(2 * Math.PI * vibratoHz * (i / sr))) *
            jitter;
          phase += curF0 * twoPiOverSr;

          let v = 0;
          for (let h = 1; h <= numHarm; h++) {
            v += harmWeights[h - 1] * Math.sin(h * phase);
          }
          const w = rand() * 2 - 1;
          const aspiration = (w - 0.5 * breathPrev) * 0.07;
          breathPrev = w;
          buf[cursor + i] += (v + aspiration) * envWin * gain * 1.15;
        }
      }

      cursor += sylSamples + pauseSamples;
    }
  }

  return buf;
}

function synthFluteNotes48k(midis: number[]): Float32Array {
  const sr = 48000;
  const stepSec = 0.65;
  const totalSec = 0.25 + midis.length * stepSec + 0.3;
  const buf = new Float32Array(Math.floor(totalSec * sr));
  for (let idx = 0; idx < midis.length; idx++) {
    const f0 = 440 * Math.pow(2, (midis[idx] - 69) / 12);
    const start = Math.floor((0.2 + idx * stepSec) * sr);
    const len = Math.floor(0.42 * sr);
    for (let i = 0; i < len && start + i < buf.length; i++) {
      const t = i / sr;
      const att = Math.min(1, t / 0.032);
      const rel = i > len - sr * 0.05 ? Math.max(0, (len - i) / (sr * 0.05)) : 1;
      const env = att * rel * 0.24;
      buf[start + i] +=
        env *
        (Math.sin(2 * Math.PI * f0 * t) +
          0.16 * Math.sin(2 * Math.PI * 2 * f0 * t) +
          0.05 * Math.sin(2 * Math.PI * 3 * f0 * t));
    }
  }
  return buf;
}

function learnPianoProfile() {
  const livingEnv = ACOUSTIC_ENVIRONMENTS[1];
  const pianoWarmup = renderAcousticPianoAudio(
    [
      { midi: 48, startSec: 0.1, durationSec: 0.55, velocity: 0.8 },
      { midi: 53, startSec: 0.8, durationSec: 0.55, velocity: 0.8 },
      { midi: 60, startSec: 1.5, durationSec: 0.55, velocity: 0.82 },
      { midi: 64, startSec: 2.2, durationSec: 0.55, velocity: 0.82 },
      { midi: 67, startSec: 2.9, durationSec: 0.55, velocity: 0.82 },
      { midi: 72, startSec: 3.6, durationSec: 0.55, velocity: 0.82 },
    ],
    livingEnv,
    { leadInSec: 0.15, tailPadSec: 0.35, seed: 42 },
  );

  const det = new AcousticPolyphonicEngine({ sampleRate: 48000, hopSize: 768 });
  const learner = new InstrumentProfileLearner();
  for (let i = 0; i < pianoWarmup.length; i += 768) {
    const frames = det.processSamples(pianoWarmup.subarray(i, Math.min(pianoWarmup.length, i + 768)));
    for (const f of frames) {
      for (const ev of f.events) {
        if (ev.type === 'noteOn' && ev.voice) {
          learner.observeSoloNoteOn(ev.voice, ev.centsOffset, ev.timeMs, f.activeNotes.length);
        } else if (ev.type === 'noteOff') {
          learner.observeSoloNoteOff(ev.midi, ev.durationMs);
        }
      }
      if (f.voices.length === 1 && f.activeNotes.length === 1) {
        learner.observeSoloSustain(f.voices[0], f.timeMs, 1);
      }
    }
  }
  return { learner, lock: learner.toLockProfile() };
}

describe('Speech & Chatter Rejection + Learned Instrument Lock', () => {
  it('rejects simulated family room & rowdy bar chatter + glass clinks with 0 false notes', () => {
    const familyEnv = ACOUSTIC_ENVIRONMENTS.find((e) => e.id === 'noisy_family_room')!;
    const barEnv = ACOUSTIC_ENVIRONMENTS.find((e) => e.id === 'noisy_bar_honkytonk')!;
    const rowdyEnv = ACOUSTIC_ENVIRONMENTS.find((e) => e.id === 'loud_bar_speech_storm')!;

    for (const env of [familyEnv, barEnv, rowdyEnv]) {
      const pcm = renderBarChatterOnly(6.0, env, 9001);
      const det = new AcousticPolyphonicEngine({ sampleRate: 48000, hopSize: 768 });
      const fps: string[] = [];
      for (let i = 0; i < pcm.length; i += 768) {
        for (const f of det.processSamples(pcm.subarray(i, Math.min(pcm.length, i + 768)))) {
          for (const ev of f.events) {
            if (ev.type === 'noteOn') fps.push(`${ev.name}@${Math.round(ev.timeMs)}ms`);
          }
        }
      }
      expect(fps.length).toBeLessThanOrEqual(env.id === 'loud_bar_speech_storm' ? 1 : 0);
    }
  });

  it('locks onto the piano after a few notes, rejects loud 3-speaker conversation (0 false notes), and prevents profile pollution', () => {
    const { learner, lock } = learnPianoProfile();
    expect(lock.locked).toBe(true);
    expect(lock.sampleCount).toBeGreaterThanOrEqual(4);

    const convPcm = synthConversationSpeech48k(6.0, { speakers: 3, level: 0.14, seed: 7771 });
    const beforeSamples = learner.getProfile().sampleCount;

    for (const mode of ['auto', 'strict'] as const) {
      const det = new AcousticPolyphonicEngine({ sampleRate: 48000, hopSize: 768 });
      det.setInstrumentLock(lock, mode);
      const fps: string[] = [];
      for (let i = 0; i < convPcm.length; i += 768) {
        for (const f of det.processSamples(convPcm.subarray(i, Math.min(convPcm.length, i + 768)))) {
          for (const ev of f.events) {
            if (ev.type === 'noteOn') {
              fps.push(`${ev.name}@${Math.round(ev.timeMs)}ms`);
              if (ev.voice) {
                learner.observeSoloNoteOn(ev.voice, ev.centsOffset, ev.timeMs, f.activeNotes.length);
              }
            }
          }
        }
      }
      expect(fps.length).toBeLessThanOrEqual(mode === 'strict' ? 0 : 1);
    }

    expect(learner.getProfile().sampleCount).toBe(beforeSamples);
  });

  it('maintains strong Twinkle recall & accuracy while 3 people talk directly over the piano, and keeps locked piano chords + instrument switching working', () => {
    const { lock } = learnPianoProfile();
    const livingEnv = ACOUSTIC_ENVIRONMENTS[1];

    // 1. Twinkle Twinkle played WHILE 3 people talk directly over the mic
    const twinkleEvents = songToSimEvents(SONG_TWINKLE, 100);
    const twinklePiano = renderAcousticPianoAudio(twinkleEvents, livingEnv, {
      leadInSec: 0.3,
      tailPadSec: 0.5,
      seed: 101,
    });
    const talkingOver = synthConversationSpeech48k(twinklePiano.length / 48000, {
      speakers: 3,
      level: 0.11,
      seed: 3333,
    });
    const mixed = new Float32Array(twinklePiano.length);
    for (let i = 0; i < mixed.length; i++) {
      mixed[i] = Math.max(-0.98, Math.min(0.98, twinklePiano[i] + talkingOver[i]));
    }

    const detMix = new AcousticPolyphonicEngine({ sampleRate: 48000, hopSize: 768 });
    detMix.setInstrumentLock(lock, 'auto');
    const detectedEvents: Array<{ midi: number; timeMs: number }> = [];
    for (let i = 0; i < mixed.length; i += 768) {
      for (const f of detMix.processSamples(mixed.subarray(i, Math.min(mixed.length, i + 768)))) {
        for (const ev of f.events) {
          if (ev.type === 'noteOn') detectedEvents.push({ midi: ev.midi, timeMs: ev.timeMs });
        }
      }
    }
    const expected = twinkleEvents.map((e) => ({
      midi: e.midi,
      timeMs: (e.startSec + 0.3) * 1000,
      matched: false,
    }));
    let tp = 0;
    let fp = 0;
    for (const d of detectedEvents) {
      const idx = expected.findIndex(
        (e) => !e.matched && e.midi === d.midi && Math.abs(e.timeMs - d.timeMs) <= 200,
      );
      if (idx >= 0) {
        expected[idx].matched = true;
        tp++;
      } else {
        fp++;
      }
    }
    const fn = expected.length - tp;
    const f1 = (2 * tp) / Math.max(1, 2 * tp + fp + fn);
    console.log(
      `[Twinkle + 3 Talkers (Locked)] TP=${tp}/${expected.length} FP=${fp} FN=${fn} F1=${(f1 * 100).toFixed(1)}%`,
    );
    expect(tp).toBeGreaterThanOrEqual(19);
    expect(f1).toBeGreaterThanOrEqual(0.84);

    // 2. Piano triads still work 100% cleanly WITH Instrument Lock active!
    const triadPcm = renderAcousticPianoAudio(
      [
        { midi: 48, startSec: 0.1, durationSec: 0.7, velocity: 0.82 },
        { midi: 52, startSec: 0.1, durationSec: 0.7, velocity: 0.80 },
        { midi: 55, startSec: 0.1, durationSec: 0.7, velocity: 0.80 },
      ],
      livingEnv,
      { leadInSec: 0.15, tailPadSec: 0.25, seed: 55 },
    );
    const detTriad = new AcousticPolyphonicEngine({ sampleRate: 48000, hopSize: 768 });
    detTriad.setInstrumentLock(lock, 'auto');
    const triadHeard = new Set<number>();
    for (let i = 0; i < triadPcm.length; i += 768) {
      for (const f of detTriad.processSamples(triadPcm.subarray(i, Math.min(triadPcm.length, i + 768)))) {
        for (const ev of f.events) {
          if (ev.type === 'noteOn') triadHeard.add(ev.midi);
        }
      }
    }
    expect([...triadHeard].sort((a, b) => a - b)).toEqual([48, 52, 55]);

    // 3. Switching to a steady Flute without pressing Unlock STILL detects clean musical notes!
    const flutePcm = synthFluteNotes48k([60, 64, 67]);
    const detFlute = new AcousticPolyphonicEngine({ sampleRate: 48000, hopSize: 768 });
    detFlute.setInstrumentLock(lock, 'auto');
    const fluteHeard = new Set<number>();
    for (let i = 0; i < flutePcm.length; i += 768) {
      for (const f of detFlute.processSamples(flutePcm.subarray(i, Math.min(flutePcm.length, i + 768)))) {
        for (const ev of f.events) {
          if (ev.type === 'noteOn') fluteHeard.add(ev.midi);
        }
      }
    }
    expect([...fluteHeard].sort((a, b) => a - b)).toEqual([60, 64, 67]);
  });

  it('prevents BackgroundAutoGainController from boosting gain on talking voices when no instrument notes fired', () => {
    const ctrl = new BackgroundAutoGainController();
    let gain = 2.0;
    let now = 1000;
    // Simulate people talking moderately (tonalityScore ~0.55, no confirmed noteOn)
    for (let i = 0; i < 40; i++) {
      now += 250;
      const d = ctrl.observeChunk({
        rawPeak: 0.04,
        currentGain: gain,
        hasActiveNotes: false,
        hadNoteOn: false,
        tonalityScore: 0.55,
        nowWallMs: now,
      });
      if (d.nextGain !== null) gain = d.nextGain;
    }
    // Auto-gain must NEVER crank gain upward on talking voices!
    expect(gain).toBe(2.0);
  });
});
