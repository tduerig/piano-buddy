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
    expect(PRETRAINED_NEURAL_WEIGHTS.valFrameF1).toBeGreaterThan(0.68);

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
    let steadyOut: ReturnType<NeuralPolyphonicHead['infer']> | null = null;
    for (const f of frames) {
      const o = head.infer(f);
      if (!steadyOut && f.timeSec >= 0.25 && f.timeSec <= 0.35) {
        steadyOut = {
          ...o,
          frameProb: new Float32Array(o.frameProb),
          onsetProb: new Float32Array(o.onsetProb),
          speechProb: new Float32Array(o.speechProb),
        };
      }
    }
    expect(steadyOut).not.toBeNull();
    const out = steadyOut!;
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

    const evalStream = () => {
      head.resetTemporalState();
      let f3 = 0;
      let e4 = 0;
      let triF3 = 0;
      for (const f of notchedFrames) {
        const out = head.infer(f, true);
        if (f3 === 0 && f.timeSec >= 0.26 && f.timeSec <= 0.34) f3 = out.frameProb[53 - NEURAL_MIN_MIDI];
        if (e4 === 0 && f.timeSec >= 0.90 && f.timeSec <= 0.98) e4 = out.frameProb[64 - NEURAL_MIN_MIDI];
        if (triF3 === 0 && f.timeSec >= 1.56 && f.timeSec <= 1.66) triF3 = out.frameProb[53 - NEURAL_MIN_MIDI];
      }
      return { f3, e4, triF3 };
    };

    // Baseline BEFORE linear input layer adaptation
    const pre = evalStream();
    const preF3 = pre.f3;
    const preE4 = pre.e4;
    const preTriadF3 = pre.triF3;

    // Simulate ~10 seconds of live USB-MIDI Dual Calibrate online linear-layer tuning
    let firstLoss = 0;
    let lastLoss = 0;
    for (let pass = 0; pass < 8; pass++) {
      head.resetTemporalState();
      for (const f of notchedFrames) {
        const active: number[] = [];
        for (const ev of events) {
          if (f.timeSec >= ev.startSec + 0.04 && f.timeSec <= ev.startSec + ev.durationSec) {
            active.push(ev.midi);
          }
        }
        if (active.length === 0) {
          head.infer(f, true);
          continue;
        }
        const res = head.adaptFromMidiGroundTruth(f, active, [], { learningRate: 0.025 });
        if (firstLoss === 0) firstLoss = res.loss;
        lastLoss = res.loss;
      }
    }

    const post = evalStream();
    const postF3 = post.f3;
    const postE4 = post.e4;
    const postTriadF3 = post.triF3;

    const f3Bin = (53 - CQT_BASE_MIDI) * CQT_BINS_PER_SEMITONE;
    const e4Bin = (64 - CQT_BASE_MIDI) * CQT_BINS_PER_SEMITONE;
    const tel = head.getTelemetry();

    // Verify loss dropped, notched notes received positive Layer 0 / per-pitch calibration boost, and detection recovered!
    expect(lastLoss).toBeLessThan(firstLoss * 0.75);
    expect(
      Math.max(
        head.inputGain[f3Bin] - 1.0,
        head.inputGain[e4Bin] - 1.0,
        head.inputBias[f3Bin],
        head.inputBias[e4Bin],
        head.pitchBias[53 - NEURAL_MIN_MIDI],
        head.pitchBias[64 - NEURAL_MIN_MIDI],
      ),
    ).toBeGreaterThan(0.02);
    expect(tel.steps).toBeGreaterThan(50);
    expect(postF3).toBeGreaterThan(Math.min(0.90, preF3 + 0.05));
    expect(postE4).toBeGreaterThan(Math.min(0.90, preE4 + 0.05));
    expect(postF3).toBeGreaterThan(0.75);
    expect(postE4).toBeGreaterThan(0.85);
    expect(postTriadF3).toBeGreaterThan(Math.max(0.65, preTriadF3));

    // Verify JSON persistence round-trip preserves exact adapted inference & rejects stale modelVersion!
    const f3Eval = notchedFrames.find((f) => f.timeSec >= 0.26 && f.timeSec <= 0.34)!;
    head.resetTemporalState();
    const postF3Fresh = head.infer(f3Eval, false).frameProb[53 - NEURAL_MIN_MIDI];
    const exported = JSON.parse(JSON.stringify(head.exportAdapterState()));
    expect(exported.modelVersion).toBe(PRETRAINED_NEURAL_WEIGHTS.version);
    const restored = new NeuralPolyphonicHead();
    expect(restored.importAdapterState({ ...exported, modelVersion: 'remora-v1.18.0-stale' })).toBe(false);
    expect(restored.importAdapterState({ ...exported, modelVersion: undefined })).toBe(false);
    expect(restored.importAdapterState(exported)).toBe(true);
    const restoredF3 = restored.infer(f3Eval, false).frameProb[53 - NEURAL_MIN_MIDI];
    expect(restoredF3).toBeCloseTo(postF3Fresh, 4);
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
    expect(meta.events[0].audioMs).toBe(500);

    // Verify embedded RIFF JDAT chunk inside the WAV round-trips exact MIDI+DSP JSON!
    const embedded = extractEmbeddedWavMetadata(wav);
    expect(embedded).not.toBeNull();
    expect(embedded!.version).toMatch(/^\d+\.\d+\.\d+$/);
    expect(embedded!.songTitle).toBe('Casio CDP-S360 Calibration');
    expect(embedded!.events.length).toBe(2);
    expect(embedded!.events[0].source).toBe('midi');
    expect(embedded!.events[0].midi).toBe(69);
    expect(embedded!.events[0].audioMs).toBe(500);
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
    expect(msPerHop).toBeLessThan(6.0); // <6ms/hop in pure JS under parallel CI load (16ms hop budget!)
    expect(frames[frames.length - 1].debug.neuralAssist).toBe(true);
  });

  it('5. Detects quiet (-12 dB) low-register notes (E2..B3) cleanly under injected pink room noise', () => {
    const pitches = [40, 43, 45, 48, 50, 52, 53, 55, 57, 59]; // E2..B3
    const events: SimNoteEvent[] = pitches.map((midi, idx) => ({
      midi,
      startSec: 0.35 + idx * 0.55,
      durationSec: 0.42,
      velocity: 0.34,
    }));
    const raw = renderAcousticPianoAudio(events, ACOUSTIC_ENVIRONMENTS[1], {
      leadInSec: 0,
      tailPadSec: 0.5,
      seed: 99,
    });

    // Attenuate by -12 dB and inject -46 dB pink noise (1/f low-end weighted room noise)
    const gain = Math.pow(10, -12 / 20);
    const noiseRms = Math.pow(10, -46 / 20);
    let s = 424242 >>> 0;
    const nextRand = () => {
      s ^= s << 13;
      s ^= s >>> 17;
      s ^= s << 5;
      return ((s >>> 0) / 4294967296) * 2 - 1;
    };
    let b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0;
    const pink = new Float32Array(raw.length);
    let sumSq = 0;
    for (let i = 0; i < raw.length; i++) {
      const w = nextRand();
      b0 = 0.99886 * b0 + w * 0.0555179;
      b1 = 0.99332 * b1 + w * 0.0750759;
      b2 = 0.96900 * b2 + w * 0.1538520;
      b3 = 0.86650 * b3 + w * 0.3104856;
      b4 = 0.55000 * b4 + w * 0.5329522;
      b5 = -0.7616 * b5 - w * 0.0168980;
      const v = b0 + b1 + b2 + b3 + b4 + b5 + b6 + w * 0.5362;
      b6 = w * 0.115926;
      pink[i] = v;
      sumSq += v * v;
    }
    const pinkScale = noiseRms / Math.sqrt(sumSq / Math.max(1, raw.length));
    const quietNoisy = new Float32Array(raw.length);
    for (let i = 0; i < raw.length; i++) {
      quietNoisy[i] = Math.max(-0.99, Math.min(0.99, raw[i] * gain + pink[i] * pinkScale));
    }

    const engine = new AcousticPolyphonicEngine({ sampleRate: SR, hopSize: HOP, neuralAssist: true });
    const detected: Array<{ midi: number; timeMs: number }> = [];
    for (let i = 0; i < quietNoisy.length; i += HOP) {
      for (const fr of engine.processSamples(quietNoisy.subarray(i, Math.min(quietNoisy.length, i + HOP)))) {
        for (const ev of fr.events) {
          if (ev.type === 'noteOn') detected.push({ midi: ev.midi, timeMs: ev.timeMs });
        }
      }
    }

    let tp = 0;
    const used = new Set<number>();
    for (const ev of events) {
      const idx = detected.findIndex(
        (d, j) => !used.has(j) && d.midi === ev.midi && Math.abs(d.timeMs - ev.startSec * 1000) <= 180,
      );
      if (idx >= 0) {
        used.add(idx);
        tp++;
      }
    }
    const fp = detected.length - tp;
    expect(tp).toBeGreaterThanOrEqual(6); // Previously 0/10 at -12 dB + pink noise!
    expect(fp).toBeLessThanOrEqual(1);
  });
});
