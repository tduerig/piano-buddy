import {
  AcousticPolyphonicEngine,
  BackgroundAutoGainController,
  InstrumentProfileLearner,
} from '../src/audio/dsp';

function synthInstrumentSequence(
  sr: number,
  midis: number[],
  harmonics: number[],
  opts: {
    attackSec?: number;
    decayTauSec?: number;
    brightDecayMult?: number;
    noteDurSec?: number;
    gapSec?: number;
    a4Hz?: number;
  } = {},
): Float32Array {
  const attackSec = opts.attackSec ?? 0.008;
  const decayTauSec = opts.decayTauSec ?? 0.7;
  const brightDecayMult = opts.brightDecayMult ?? 1.2;
  const noteDurSec = opts.noteDurSec ?? 0.55;
  const gapSec = opts.gapSec ?? 0.18;
  const a4Hz = opts.a4Hz ?? 440;

  const stride = noteDurSec + gapSec;
  const totalSec = 0.25 + midis.length * stride + 0.3;
  const pcm = new Float32Array(Math.floor(totalSec * sr));

  midis.forEach((midi, idx) => {
    const startSec = 0.2 + idx * stride;
    const f0 = a4Hz * Math.pow(2, (midi - 69) / 12);
    const startIdx = Math.floor(startSec * sr);
    const len = Math.floor(noteDurSec * sr);
    const ampSum = harmonics.reduce((a, b) => a + b, 0) || 1;

    for (let i = 0; i < len && startIdx + i < pcm.length; i++) {
      const t = i / sr;
      const att = t < attackSec ? t / attackSec : 1.0;
      const rel = i > len - sr * 0.03 ? (len - i) / (sr * 0.03) : 1.0;
      const env = att * rel * Math.exp(-t / decayTauSec);
      let s = 0;
      for (let h = 0; h < harmonics.length; h++) {
        const hAmp = harmonics[h];
        if (hAmp <= 0) continue;
        const hFreq = f0 * (h + 1);
        if (hFreq >= sr * 0.45) break;
        const hDecay = h === 0 ? 1.0 : Math.exp((-t * h * 0.6 * brightDecayMult) / decayTauSec);
        s += hAmp * hDecay * Math.sin(2 * Math.PI * hFreq * t);
      }
      pcm[startIdx + i] += (s / ampSum) * env * 0.42;
    }
  });

  return pcm;
}

describe('BackgroundAutoGainController', () => {
  it('ramps up gain smoothly for a quiet instrument while capping safely for room noise floor', () => {
    const ctrl = new BackgroundAutoGainController();
    let gain = 1.0;
    let now = 1000;

    // 1. Quiet room baseline (floor peak ~0.005)
    for (let i = 0; i < 20; i++) {
      const d = ctrl.observeChunk({
        rawPeak: 0.005,
        currentGain: gain,
        hasActiveNotes: false,
        hadNoteOn: false,
        tonalityScore: 0.1,
        nowWallMs: now,
      });
      expect(d.nextGain).toBeNull(); // Never pumps gain on room noise alone!
      now += 40;
    }

    // 2. Soft piano notes arriving (raw peak ~0.045 -> ideal ~9.3x, floor cap ~12x)
    for (let step = 0; step < 12; step++) {
      now += 1200;
      const d = ctrl.observeChunk({
        rawPeak: 0.045,
        currentGain: gain,
        hasActiveNotes: true,
        hadNoteOn: true,
        tonalityScore: 0.85,
        nowWallMs: now,
      });
      if (d.nextGain !== null) {
        gain = d.nextGain;
      }
    }

    expect(gain).toBeGreaterThanOrEqual(4.0);
    expect(gain).toBeLessThanOrEqual(10.0);
  });

  it('ducks immediately on clipping spikes and respects manual override pause', () => {
    const ctrl = new BackgroundAutoGainController();
    const duck = ctrl.observeChunk({
      rawPeak: 0.35,
      currentGain: 4.0, // boosted peak = 1.40 -> clipping!
      hasActiveNotes: true,
      hadNoteOn: true,
      tonalityScore: 0.8,
      nowWallMs: 5000,
    });
    expect(duck.clipped).toBe(true);
    expect(duck.nextGain).not.toBeNull();
    expect(duck.nextGain!).toBeLessThan(3.0);

    // Pause for manual override -> should not change gain even on strong signal
    ctrl.pauseForManualOverride(6000, 20000);
    const paused = ctrl.observeChunk({
      rawPeak: 0.4,
      currentGain: 4.0,
      hasActiveNotes: true,
      hadNoteOn: true,
      tonalityScore: 0.9,
      nowWallMs: 10000,
    });
    expect(paused.nextGain).toBeNull();
  });
});

describe('InstrumentProfileLearner (End-to-End Acoustic DSP -> Timbre & Re-Synth)', () => {
  const sr = 48000;

  function runThroughEngineAndLearner(pcm: Float32Array): {
    learner: InstrumentProfileLearner;
    engine: AcousticPolyphonicEngine;
  } {
    const engine = new AcousticPolyphonicEngine({ sampleRate: sr, hopSize: 768 });
    const learner = new InstrumentProfileLearner();
    const frames = engine.processSamples(pcm);
    for (const f of frames) {
      for (const ev of f.events) {
        if (ev.type === 'noteOn' && ev.voice) {
          learner.observeSoloNoteOn(ev.voice, ev.centsOffset, ev.timeMs, f.activeNotes.length);
        } else if (ev.type === 'noteOff') {
          learner.observeSoloNoteOff(ev.midi, ev.durationMs);
        }
      }
      if (f.voices.length === 1 && f.activeNotes.length === 1) {
        learner.observeSoloSustain(f.voices[0], f.timeMs, f.activeNotes.length);
      }
    }
    return { learner, engine };
  }

  it('distinguishes a mellow flute from a bright piano and a hollow clarinet in harmonic re-synth params', () => {
    const notes = [60, 62, 64, 65, 67, 69];

    // 1. Mellow Flute: almost pure fundamental + slow gentle attack
    const flutePcm = synthInstrumentSequence(sr, notes, [1.0, 0.14, 0.05, 0.02], {
      attackSec: 0.045,
      decayTauSec: 1.4,
      brightDecayMult: 0.4,
    });
    const flute = runThroughEngineAndLearner(flutePcm).learner;
    const fluteProf = flute.getProfile();
    const fluteSynth = flute.toSynthParams();

    expect(fluteProf.sampleCount).toBeGreaterThanOrEqual(4);
    expect(fluteSynth.harmonics[1]).toBeLessThan(0.32);
    expect(fluteSynth.harmonics[2]).toBeLessThan(0.18);

    // 2. Hollow Clarinet / Reed: strong odd harmonics (1, 3, 5), weak even harmonics (2, 4)
    const clarinetPcm = synthInstrumentSequence(sr, notes, [1.0, 0.06, 0.62, 0.05, 0.28], {
      attackSec: 0.032,
      decayTauSec: 1.2,
      brightDecayMult: 0.45,
    });
    const clarinet = runThroughEngineAndLearner(clarinetPcm).learner;
    const clarinetProf = clarinet.getProfile();
    const clarinetSynth = clarinet.toSynthParams();

    expect(clarinetProf.sampleCount).toBeGreaterThanOrEqual(4);
    expect(clarinetSynth.harmonics[2]).toBeGreaterThan(clarinetSynth.harmonics[1] * 1.4);
    expect(clarinetProf.evenHarmonicRatio).toBeLessThan(0.38);

    // 3. Bright Piano: strong H2/H3/H4 + crisp percussive attack
    const pianoPcm = synthInstrumentSequence(sr, notes, [1.0, 0.78, 0.48, 0.30, 0.18, 0.10], {
      attackSec: 0.005,
      decayTauSec: 0.75,
      brightDecayMult: 1.6,
    });
    const { learner: piano, engine: pianoEngine } = runThroughEngineAndLearner(pianoPcm);
    const pianoProf = piano.getProfile();
    const pianoSynth = piano.toSynthParams();

    expect(pianoProf.sampleCount).toBeGreaterThanOrEqual(4);
    expect(pianoProf.brightness).toBeGreaterThan(fluteProf.brightness + 0.15);
    expect(pianoSynth.harmonics[1]).toBeGreaterThan(fluteSynth.harmonics[1] + 0.2);

    // Verify feeding learned templates back into AcousticPolyphonicEngine keeps chord detection rock-solid!
    pianoEngine.reset();
    pianoEngine.setLearnedTemplates(pianoProf.bassHarmonics, pianoProf.trebleHarmonics, 0.28);
    const triad = new Float32Array(Math.floor(0.7 * sr));
    for (const m of [60, 64, 67]) {
      const f0 = 440 * Math.pow(2, (m - 69) / 12);
      for (let i = Math.floor(0.1 * sr); i < triad.length; i++) {
        const t = (i - Math.floor(0.1 * sr)) / sr;
        const env = Math.min(1, t / 0.006) * Math.exp(-t / 0.7);
        triad[i] +=
          env *
          0.12 *
          (Math.sin(2 * Math.PI * f0 * t) +
            0.7 * Math.sin(2 * Math.PI * 2 * f0 * t) +
            0.4 * Math.sin(2 * Math.PI * 3 * f0 * t));
      }
    }
    const detected = new Set<number>();
    for (const fr of pianoEngine.processSamples(triad)) {
      for (const ev of fr.events) {
        if (ev.type === 'noteOn') detected.add(ev.midi);
      }
    }
    expect([...detected].sort((a, b) => a - b)).toEqual([60, 64, 67]);
  });

  it('tracks slightly detuned acoustic pianos toward their true A4 pitch', () => {
    const notes = [60, 62, 64, 67, 69, 72];
    const detunedPcm = synthInstrumentSequence(sr, notes, [1.0, 0.65, 0.35, 0.18], {
      a4Hz: 435.0,
    });
    const learner = runThroughEngineAndLearner(detunedPcm).learner;
    const prof = learner.getProfile();
    expect(prof.sampleCount).toBeGreaterThanOrEqual(4);
    expect(prof.a4Hz).toBeLessThan(438.5);
    expect(prof.a4Hz).toBeGreaterThan(432.0);
  });
});
