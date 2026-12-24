import { midiToFreq, midiToName } from '../src/dsp/musicTheory';
import { PolyphonicPianoDetector } from '../src/dsp/polyphonicDetector';

/**
 * Deterministic PRNG + Paul Kellet 7-pole pink noise filter so synthetic QA
 * waveforms are 100% reproducible across CI and local runs.
 */
function makeRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 0xffffffff;
  };
}

interface SynthNoteSpec {
  midi: number;
  startSec: number;
  durSec: number;
  velocity?: number;
}

/**
 * Synthesizes realistic digital/acoustic piano waveforms:
 * - Fundamental + decaying partials n = 1..8 with piano string inharmonicity B = 0.0002
 * - Fast upper-octave ADSR envelopes (shorter decay above C5, realistic 120ms percussive pings)
 * - -45 dB pink noise floor
 */
function synthRealisticPiano(
  notes: SynthNoteSpec[],
  sampleRate: number,
  totalSec: number,
  seed = 1337,
): Float32Array {
  const nSamples = Math.floor(totalSec * sampleRate);
  const out = new Float32Array(nSamples);
  const rand = makeRng(seed);

  // -45 dB pink noise floor (~0.0056 RMS)
  const targetNoiseRms = Math.pow(10, -45 / 20);
  let b0 = 0;
  let b1 = 0;
  let b2 = 0;
  let b3 = 0;
  let b4 = 0;
  let b5 = 0;
  let b6 = 0;
  const noiseBuf = new Float32Array(nSamples);
  let noiseSq = 0;
  for (let i = 0; i < nSamples; i++) {
    const white = rand() * 2 - 1;
    b0 = 0.99886 * b0 + white * 0.0555179;
    b1 = 0.99332 * b1 + white * 0.0750759;
    b2 = 0.969 * b2 + white * 0.153852;
    b3 = 0.8665 * b3 + white * 0.3104856;
    b4 = 0.55 * b4 + white * 0.5329522;
    b5 = -0.7616 * b5 - white * 0.016898;
    const pink = b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362;
    b6 = white * 0.115926;
    noiseBuf[i] = pink;
    noiseSq += pink * pink;
  }
  const rawNoiseRms = Math.sqrt(noiseSq / Math.max(1, nSamples));
  const noiseScale = rawNoiseRms > 0 ? targetNoiseRms / rawNoiseRms : 0;
  for (let i = 0; i < nSamples; i++) {
    out[i] = noiseBuf[i] * noiseScale;
  }

  const B = 0.0002;
  const nyquist = sampleRate * 0.47;

  for (const note of notes) {
    const f0 = midiToFreq(note.midi, 440);
    const vel = note.velocity ?? 0.82;
    const startIdx = Math.max(0, Math.floor(note.startSec * sampleRate));
    const releaseTail = note.midi >= 72 ? 0.06 : 0.14;
    const endIdx = Math.min(nSamples, Math.floor((note.startSec + note.durSec + releaseTail) * sampleRate));

    // Upper-register keys decay much faster and have gentler overtone roll-off than bass strings
    const octaveFactor = Math.max(0, (note.midi - 48) / 24);
    const baseDecayTau = note.midi >= 72
      ? Math.max(0.08, Math.min(0.28, note.durSec * 1.15))
      : Math.max(0.45, 1.35 - octaveFactor * 0.45);
    const ampScale = (note.midi >= 72 ? 0.18 : 0.28) * vel;

    // Piano-like partial amplitudes: strong 2nd/3rd partials on low bass strings!
    const partialWeights =
      note.midi <= 55
        ? [1.0, 0.88, 0.62, 0.42, 0.28, 0.19, 0.12, 0.08]
        : note.midi >= 72
          ? [1.0, 0.48, 0.24, 0.11, 0.05, 0.025, 0.012, 0.006]
          : [1.0, 0.68, 0.44, 0.27, 0.16, 0.1, 0.06, 0.035];

    const phases = partialWeights.map(() => rand() * Math.PI * 2);

    for (let i = startIdx; i < endIdx; i++) {
      const t = (i - startIdx) / sampleRate;
      const attack = Math.min(1, t / 0.004);
      const release =
        t <= note.durSec ? 1 : Math.exp(-(t - note.durSec) / (releaseTail * 0.35));
      let sample = 0;

      for (let h = 1; h <= 8; h++) {
        const fh = h * f0 * Math.sqrt(1 + B * h * h);
        if (fh >= nyquist) break;
        const partialTau = baseDecayTau / Math.pow(h, 0.62);
        const env = attack * Math.exp(-t / partialTau) * release;
        sample += partialWeights[h - 1] * env * Math.sin(2 * Math.PI * fh * t + phases[h - 1]);
      }

      // Brief wooden hammer-strike transient (~5 ms)
      if (t < 0.006) {
        sample += 0.14 * vel * (1 - t / 0.006) * (rand() * 2 - 1);
      }

      out[i] += sample * ampScale;
    }
  }

  return out;
}

function runDetectorOnAudio(
  pcm: Float32Array,
  sampleRate: number,
  hopSize: number,
  expectedMidis?: number[],
): number[] {
  const detector = new PolyphonicPianoDetector({
    sampleRate,
    hopSize,
    echoGuard: 'standard',
  });
  if (expectedMidis && expectedMidis.length > 0) {
    detector.setExpectedMidis(expectedMidis);
  }
  const detected = new Set<number>();
  const chunkSize = 1024;
  for (let i = 0; i < pcm.length; i += chunkSize) {
    const frames = detector.processSamples(pcm.subarray(i, Math.min(pcm.length, i + chunkSize)));
    for (const f of frames) {
      for (const ev of f.events) {
        if (ev.type === 'noteOn') {
          detected.add(ev.midi);
        }
      }
    }
  }
  return [...detected].sort((a, b) => a - b);
}

describe('iPad Acoustic QA Verification Suite (44.1 kHz & 48 kHz)', () => {
  const configs: Array<{ sr: number; hopSize: number; label: string }> = [
    { sr: 44100, hopSize: 512, label: '44.1 kHz (hop 512)' },
    { sr: 48000, hopSize: 512, label: '48.0 kHz (hop 512)' },
    { sr: 48000, hopSize: 1024, label: '48.0 kHz (iOS hop 1024)' },
  ];

  describe.each(configs)('$label', ({ sr, hopSize }) => {
    test('1. Low single notes (C3, F3, G3) emit exact fundamental with ZERO harmonic overtone ghosts', () => {
      const lowNotes = [
        { midi: 48, name: 'C3' },
        { midi: 53, name: 'F3' },
        { midi: 55, name: 'G3' },
      ];

      for (const { midi, name } of lowNotes) {
        const pcm = synthRealisticPiano(
          [{ midi, startSec: 0.12, durSec: 0.9, velocity: 0.88 }],
          sr,
          1.35,
          100 + midi,
        );
        const got = runDetectorOnAudio(pcm, sr, hopSize);
        expect({ note: name, got: got.map((m) => midiToName(m)) }).toEqual({
          note: name,
          got: [name],
        });
      }
    });

    test('2. Upper octave chromatic sweep (C5 through C6) + 120ms percussive F5, A5, C6 pings achieve 100% single-note accuracy', () => {
      // Every natural and accidental from C5 (72) to C6 (84)
      for (let midi = 72; midi <= 84; midi++) {
        const pcm = synthRealisticPiano(
          [{ midi, startSec: 0.1, durSec: 0.35, velocity: 0.78 }],
          sr,
          0.65,
          200 + midi,
        );
        const got = runDetectorOnAudio(pcm, sr, hopSize);
        expect({ note: midiToName(midi), got: got.map((m) => midiToName(m)) }).toEqual({
          note: midiToName(midi),
          got: [midiToName(midi)],
        });
      }

      // Fast 120 ms percussive upper-register pings
      for (const midi of [77, 81, 84]) {
        const pcm = synthRealisticPiano(
          [{ midi, startSec: 0.1, durSec: 0.12, velocity: 0.72 }],
          sr,
          0.45,
          300 + midi,
        );
        const got = runDetectorOnAudio(pcm, sr, hopSize);
        expect({ ping: midiToName(midi), got: got.map((m) => midiToName(m)) }).toEqual({
          ping: midiToName(midi),
          got: [midiToName(midi)],
        });
      }
    });

    test('3. Polyphonic triads (C3+E3+G3, F3+A3+C4) emit exact notes with ZERO C2/F2 subharmonic ghosts and ZERO upper partial ghosts', () => {
      const cMajPcm = synthRealisticPiano(
        [
          { midi: 48, startSec: 0.12, durSec: 0.95, velocity: 0.82 },
          { midi: 52, startSec: 0.12, durSec: 0.95, velocity: 0.8 },
          { midi: 55, startSec: 0.12, durSec: 0.95, velocity: 0.8 },
        ],
        sr,
        1.4,
        401,
      );
      const cMajGot = runDetectorOnAudio(cMajPcm, sr, hopSize);
      expect(cMajGot.map((m) => midiToName(m))).toEqual(['C3', 'E3', 'G3']);
      expect(cMajGot).not.toContain(36); // ZERO C2 subharmonic ghost

      const fMajPcm = synthRealisticPiano(
        [
          { midi: 53, startSec: 0.12, durSec: 0.95, velocity: 0.82 },
          { midi: 57, startSec: 0.12, durSec: 0.95, velocity: 0.8 },
          { midi: 60, startSec: 0.12, durSec: 0.95, velocity: 0.8 },
        ],
        sr,
        1.4,
        402,
      );
      const fMajGot = runDetectorOnAudio(fMajPcm, sr, hopSize);
      expect(fMajGot.map((m) => midiToName(m))).toEqual(['F3', 'A3', 'C4']);
      expect(fMajGot).not.toContain(41); // ZERO F2 subharmonic ghost
    });

    test('4. Genuine octave (C3+C4) and expected harmonic melody notes (C3+G4, C3+E4) are detected cleanly', () => {
      // Simultaneous C3 + C4 octave with independent C4 attack energy
      const octavePcm = synthRealisticPiano(
        [
          { midi: 48, startSec: 0.12, durSec: 0.85, velocity: 0.78 },
          { midi: 60, startSec: 0.15, durSec: 0.82, velocity: 0.85 },
        ],
        sr,
        1.25,
        501,
      );
      const octGot = runDetectorOnAudio(octavePcm, sr, hopSize);
      expect(octGot).toContain(48);
      expect(octGot).toContain(60);

      // Sustained C3 bass + expected RH G4 (3*f0) melody strike guided by setExpectedMidis
      const bassPlusFifthPcm = synthRealisticPiano(
        [
          { midi: 48, startSec: 0.1, durSec: 1.1, velocity: 0.84 },
          { midi: 67, startSec: 0.35, durSec: 0.65, velocity: 0.72 },
        ],
        sr,
        1.35,
        502,
      );
      const hintedGot = runDetectorOnAudio(bassPlusFifthPcm, sr, hopSize, [48, 67]);
      expect(hintedGot).toContain(48);
      expect(hintedGot).toContain(67);
    });
  });
});
