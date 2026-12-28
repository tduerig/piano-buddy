import {
  AcousticPolyphonicEngine,
  CQT_BASE_MIDI,
  CQT_BINS_PER_SEMITONE,
  LogFreqCqtAnalyzer,
  NEURAL_MIN_MIDI,
  NeuralPolyphonicHead,
  PRETRAINED_NEURAL_WEIGHTS,
  QaSessionRecorder,
  extractEmbeddedWavMetadata,
} from '../src/audio/dsp';
import {
  ACOUSTIC_ENVIRONMENTS,
  SimNoteEvent,
  renderAcousticPianoAudio,
} from '../src/sim/acousticPianoSim';

const SR = 48000;
const HOP = 768;

function analyzeFrames(audio: Float32Array) {
  const cqt = new LogFreqCqtAnalyzer(SR, 440, HOP);
  const ring = new Float32Array(cqt.requiredLowSamples);
  const linear = new Float32Array(cqt.requiredLowSamples);
  let w = 0;
  const frames: Array<{
    timeSec: number;
    raw: Float32Array;
    localMedian: Float32Array;
    whitened: Float32Array;
    snrDb: Float32Array;
    fluxDb: Float32Array;
    fastPreview: Float32Array;
    rms: number;
    rmsDb: number;
    noiseFloorDb: number;
    tonalityScore: number;
    globalFluxRatio: number;
    binFreqs: Float32Array;
    tiltComp: Float32Array;
  }> = [];

  for (let start = 0; start + HOP <= audio.length; start += HOP) {
    for (let i = 0; i < HOP; i++) {
      ring[w] = audio[start + i];
      w = (w + 1) % ring.length;
    }
    if (start < 2048) continue;
    const tail = ring.length - w;
    linear.set(ring.subarray(w), 0);
    if (w > 0) linear.set(ring.subarray(0, w), tail);
    const res = cqt.analyzeBuffer(linear);
    frames.push({
      timeSec: (start + HOP) / SR,
      raw: new Float32Array(res.raw),
      localMedian: new Float32Array(res.localMedian),
      whitened: new Float32Array(res.whitened),
      snrDb: new Float32Array(res.snrDb),
      fluxDb: new Float32Array(res.fluxDb),
      fastPreview: new Float32Array(res.fastPreview),
      rms: res.rms,
      rmsDb: res.rmsDb,
      noiseFloorDb: res.noiseFloorDb,
      tonalityScore: res.tonalityScore,
      globalFluxRatio: res.globalFluxRatio,
      binFreqs: res.binFreqs,
      tiltComp: res.tiltComp,
    });
  }
  return frames;
}

/** Applies a severe synthetic room EQ notch (-18 dB on 1f0 & -12 dB on 2f0) around specific MIDI pitches */
function applyRoomNotchToCqt(
  frame: ReturnType<typeof analyzeFrames>[number],
  notchedMidis: number[],
  attenuationGain = 0.08,
) {
  const raw = new Float32Array(frame.raw);
  const snrDb = new Float32Array(frame.snrDb);
  const notchAt = (midi: number, gain: number) => {
    const center = (midi - CQT_BASE_MIDI) * CQT_BINS_PER_SEMITONE;
    for (let d = -3; d <= 3; d++) {
      const b = center + d;
      if (b >= 0 && b < raw.length) {
        const w = 1 - Math.abs(d) / 4;
        const g = 1 - w * (1 - gain);
        raw[b] *= g;
        snrDb[b] += 20 * Math.log10(Math.max(0.04, g));
      }
    }
  };
  for (const midi of notchedMidis) {
    notchAt(midi, attenuationGain);
    notchAt(midi + 12, Math.min(0.45, attenuationGain * 2.5));
  }
  return { ...frame, raw, snrDb };
}

function synthesizeGlidingSpeech(durationSec: number): Float32Array {
  const n = Math.floor(durationSec * SR);
  const out = new Float32Array(n);
  let phase = 0;
  for (let i = 0; i < n; i++) {
    const t = i / SR;
    const f0 = 132 + 28 * Math.sin(2 * Math.PI * 1.4 * t) + 12 * Math.sin(2 * Math.PI * 3.1 * t);
    phase += (2 * Math.PI * f0) / SR;
    const env = 0.5 - 0.5 * Math.cos(Math.PI * Math.min(1, t / 0.12));
    let s = 0;
    for (let h = 1; h <= 14; h++) {
      const fh = f0 * h;
      const g1 = 1 / (1 + ((fh - 620) / 120) ** 2);
      const g2 = 1 / (1 + ((fh - 1680) / 160) ** 2);
      s += ((0.1 + g1 + g2) / Math.pow(h, 0.7)) * Math.sin(h * phase);
    }
    out[i] = 0.14 * env * s;
  }
  return out;
}

describe('Neural Polyphonic Head, Online Linear Input Layer Tuning & QA WAV Recorder', () => {
  it('1. Pretrained neural weights detect polyphonic triads cleanly and separate speech from piano', () => {
    expect(PRETRAINED_NEURAL_WEIGHTS.trainedFrames).toBeGreaterThan(2000);
    expect(PRETRAINED_NEURAL_WEIGHTS.valFrameF1).toBeGreaterThan(0.85);

    const head = new NeuralPolyphonicHead();
    const events: SimNoteEvent[] = [
      { midi: 48, startSec: 0.1, durationSec: 0.6, velocity: 0.8 }, // C3
      { midi: 52, startSec: 0.1, durationSec: 0.6, velocity: 0.72 }, // E3
      { midi: 55, startSec: 0.1, durationSec: 0.6, velocity: 0.76 }, // G3
    ];
    const audio = renderAcousticPianoAudio(events, ACOUSTIC_ENVIRONMENTS[0], {
      leadInSec: 0,
      tailPadSec: 0.3,
      seed: 42,
    });
    const frames = analyzeFrames(audio);
    const steady = frames.find((f) => f.timeSec >= 0.25 && f.timeSec <= 0.35)!;
    expect(steady).toBeDefined();

    const out = head.infer(steady);
    const pC3 = out.frameProb[48 - NEURAL_MIN_MIDI];
    const pE3 = out.frameProb[52 - NEURAL_MIN_MIDI];
    const pG3 = out.frameProb[55 - NEURAL_MIN_MIDI];
    const pC4Ghost = out.frameProb[60 - NEURAL_MIN_MIDI];
    const pC2Sub = out.frameProb[36 - NEURAL_MIN_MIDI];

    expect(pC3).toBeGreaterThan(0.75);
    expect(pE3).toBeGreaterThan(0.70);
    expect(pG3).toBeGreaterThan(0.75);
    expect(pC4Ghost).toBeLessThan(0.35);
    expect(pC2Sub).toBeLessThan(0.25);
    expect(out.frameSpeechProb).toBeLessThan(0.25);

    // Speech discrimination check
    head.resetTemporalState();
    const speechFrames = analyzeFrames(synthesizeGlidingSpeech(0.8));
    let maxSpeechProb = 0;
    for (const sf of speechFrames) {
      if (sf.timeSec < 0.2) continue;
      const so = head.infer(sf);
      if (so.frameSpeechProb > maxSpeechProb) maxSpeechProb = so.frameSpeechProb;
    }
    expect(maxSpeechProb).toBeGreaterThan(0.45);
  });

  it('2. Online cable-supervised Linear Input Layer tuning recovers severe room notches on F3 & E4', () => {
    const head = new NeuralPolyphonicHead();
    const notchedMidis = [53, 64]; // F3 & E4 room-null simulation

    const events: SimNoteEvent[] = [
      { midi: 53, startSec: 0.1, durationSec: 0.55, velocity: 0.72 }, // F3
      { midi: 64, startSec: 0.75, durationSec: 0.55, velocity: 0.70 }, // E4
      // Triad containing F3 (D3-F3-A3)
      { midi: 50, startSec: 1.4, durationSec: 0.55, velocity: 0.76 },
      { midi: 53, startSec: 1.4, durationSec: 0.55, velocity: 0.65 },
      { midi: 57, startSec: 1.4, durationSec: 0.55, velocity: 0.74 },
    ];
    const audio = renderAcousticPianoAudio(events, ACOUSTIC_ENVIRONMENTS[1], {
      leadInSec: 0,
      tailPadSec: 0.3,
      seed: 99,
    });
    const rawFrames = analyzeFrames(audio);
    const notchedFrames = rawFrames.map((f) => applyRoomNotchToCqt(f, notchedMidis, 0.08));

    const f3Eval = notchedFrames.find((f) => f.timeSec >= 0.26 && f.timeSec <= 0.34)!;
    const e4Eval = notchedFrames.find((f) => f.timeSec >= 0.90 && f.timeSec <= 0.98)!;
    const triadEval = notchedFrames.find((f) => f.timeSec >= 1.56 && f.timeSec <= 1.66)!;

    // Baseline BEFORE linear input layer adaptation
    const preF3 = head.infer(f3Eval, false).frameProb[53 - NEURAL_MIN_MIDI];
    const preE4 = head.infer(e4Eval, false).frameProb[64 - NEURAL_MIN_MIDI];
    const preTriadF3 = head.infer(triadEval, false).frameProb[53 - NEURAL_MIN_MIDI];

    // Simulate ~10 seconds of live USB-MIDI Dual Calibrate online linear-layer tuning
    let firstLoss = 0;
    let lastLoss = 0;
    for (let pass = 0; pass < 8; pass++) {
      for (const f of notchedFrames) {
        const active: number[] = [];
        for (const ev of events) {
          if (f.timeSec >= ev.startSec + 0.04 && f.timeSec <= ev.startSec + ev.durationSec) {
            active.push(ev.midi);
          }
        }
        if (active.length === 0) continue;
        const res = head.adaptFromMidiGroundTruth(f, active, [], { learningRate: 0.025 });
        if (firstLoss === 0) firstLoss = res.loss;
        lastLoss = res.loss;
      }
    }

    const postF3 = head.infer(f3Eval, false).frameProb[53 - NEURAL_MIN_MIDI];
    const postE4 = head.infer(e4Eval, false).frameProb[64 - NEURAL_MIN_MIDI];
    const postTriadF3 = head.infer(triadEval, false).frameProb[53 - NEURAL_MIN_MIDI];

    const f3Bin = (53 - CQT_BASE_MIDI) * CQT_BINS_PER_SEMITONE;
    const e4Bin = (64 - CQT_BASE_MIDI) * CQT_BINS_PER_SEMITONE;
    const tel = head.getTelemetry();

    // Verify loss dropped, notched bins received positive EQ boost, and notched detection recovered!
    expect(lastLoss).toBeLessThan(firstLoss * 0.75);
    expect(Math.max(head.inputGain[f3Bin], head.inputGain[e4Bin])).toBeGreaterThan(1.01);
    expect(Math.max(head.inputBias[f3Bin], head.inputBias[e4Bin])).toBeGreaterThan(0.02);
    expect(tel.steps).toBeGreaterThan(50);
    expect(postF3).toBeGreaterThan(Math.min(0.98, preF3 + 0.05));
    expect(postE4).toBeGreaterThan(Math.min(0.98, preE4 + 0.05));
    expect(postF3).toBeGreaterThan(0.75);
    expect(postE4).toBeGreaterThan(0.75);
    expect(postTriadF3).toBeGreaterThan(Math.max(0.65, preTriadF3));

    // Verify JSON persistence round-trip preserves exact adapted inference
    head.resetTemporalState();
    const postF3Fresh = head.infer(f3Eval, false).frameProb[53 - NEURAL_MIN_MIDI];
    const exported = JSON.parse(JSON.stringify(head.exportAdapterState()));
    const restored = new NeuralPolyphonicHead();
    expect(restored.importAdapterState(exported)).toBe(true);
    const restoredF3 = restored.infer(f3Eval, false).frameProb[53 - NEURAL_MIN_MIDI];
    expect(restoredF3).toBeCloseTo(postF3Fresh, 5);
  });

  it('3. QaSessionRecorder writes valid RIFF PCM16 WAV + synchronized MIDI ground-truth JSON', async () => {
    const rec = new QaSessionRecorder();
    rec.startSession(SR);

    // Push 0.5 seconds of 440 Hz A4 test tone
    const total = SR / 2;
    const buf = new Float32Array(total);
    for (let i = 0; i < total; i++) {
      buf[i] = 0.5 * Math.sin((2 * Math.PI * 440 * i) / SR);
    }
    rec.appendPcm(buf, buf.length, SR);
    rec.logEvent({ source: 'midi', type: 'noteOn', midi: 69, velocity: 0.85 });
    rec.logEvent({ source: 'dsp', type: 'noteOn', midi: 69, velocity: 0.8, confidence: 0.96 });

    const out = await rec.exportClip({
      useSessionBuffer: true,
      songTitle: 'Casio CDP-S360 Calibration',
    });

    expect(out.sampleCount).toBe(total);
    expect(out.sampleRate).toBe(SR);
    expect(out.wavBytes).toBeDefined();
    const wav = out.wavBytes!;
    expect(wav.length).toBeGreaterThan(44 + total * 2);

    // Check RIFF / WAVE / fmt / data header
    const ascii = (s: number, e: number) => String.fromCharCode(...wav.slice(s, e));
    expect(ascii(0, 4)).toBe('RIFF');
    expect(ascii(8, 12)).toBe('WAVE');
    expect(ascii(12, 16)).toBe('fmt ');
    expect(ascii(36, 40)).toBe('data');

    const view = new DataView(wav.buffer, wav.byteOffset, wav.byteLength);
    expect(view.getUint32(24, true)).toBe(SR);
    expect(view.getUint16(34, true)).toBe(16);
    expect(view.getUint32(40, true)).toBe(total * 2);

    // Verify decoded sample matches input sine within 16-bit quantization
    const s100 = view.getInt16(44 + 100 * 2, true) / 32767;
    expect(Math.abs(s100 - buf[100])).toBeLessThan(0.001);

    const meta = JSON.parse(out.metadataJson);
    expect(meta.mode).toBe('dual_session');
    expect(meta.songTitle).toBe('Casio CDP-S360 Calibration');
    expect(meta.events.length).toBe(2);
    expect(meta.events[0].source).toBe('midi');
    expect(meta.events[0].midi).toBe(69);

    // Verify embedded RIFF JDAT chunk inside the WAV round-trips exact MIDI+DSP JSON!
    const embedded = extractEmbeddedWavMetadata(wav);
    expect(embedded).not.toBeNull();
    expect(embedded!.version).toBe('1.18.0');
    expect(embedded!.songTitle).toBe('Casio CDP-S360 Calibration');
    expect(embedded!.events.length).toBe(2);
    expect(embedded!.events[0].source).toBe('midi');
    expect(embedded!.events[0].midi).toBe(69);
  });

  it('4. Neural head + AcousticPolyphonicEngine stays well within mobile real-time CPU budget', () => {
    const engine = new AcousticPolyphonicEngine({ sampleRate: SR, hopSize: HOP, neuralAssist: true });
    const events: SimNoteEvent[] = [
      { midi: 48, startSec: 0.05, durationSec: 0.6, velocity: 0.8 },
      { midi: 55, startSec: 0.05, durationSec: 0.6, velocity: 0.78 },
      { midi: 64, startSec: 0.05, durationSec: 0.6, velocity: 0.75 },
      { midi: 67, startSec: 0.05, durationSec: 0.6, velocity: 0.72 },
    ];
    const audio = renderAcousticPianoAudio(events, ACOUSTIC_ENVIRONMENTS[0], {
      leadInSec: 0,
      tailPadSec: 0.2,
      seed: 7,
    });

    const t0 = performance.now();
    const frames = engine.processSamples(audio);
    const elapsedMs = performance.now() - t0;
    const msPerHop = elapsedMs / Math.max(1, frames.length);

    expect(frames.length).toBeGreaterThan(30);
    expect(msPerHop).toBeLessThan(4.0); // <4ms/hop in pure JS (native vDSP is <0.4ms/hop on iPad!)
    expect(frames[frames.length - 1].debug.neuralAssist).toBe(true);
  });
});
