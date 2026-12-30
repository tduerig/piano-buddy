import { execFileSync } from 'child_process';
import * as fs from 'fs';
import {
  AcousticPolyphonicEngine,
  extractEmbeddedWavMetadata,
} from '../src/audio/dsp';
import { LogFreqCqtAnalyzer } from '../src/audio/dsp/logFreqCqt';
import { NeuralPolyphonicHead } from '../src/audio/dsp/neuralPolyphonicHead';
import { NeuralPrimaryDecoder } from '../src/audio/dsp/neuralPrimaryDecoder';
import {
  ACOUSTIC_ENVIRONMENTS,
  renderAcousticPianoAudio,
  renderBarChatterOnly,
  SimNoteEvent,
  songToSimEvents,
} from '../src/sim/acousticPianoSim';
import { SONG_CHORD_PROGRESSION, SONG_FUR_ELISE_KIDS, SONG_TWINKLE } from '../src/songs/library';

const SR = 48000;
const HOP = 768;

function makePinkNoise(len: number, rms: number, seed = 1337): Float32Array {
  let s = seed >>> 0;
  const next = () => {
    s ^= s << 13; s ^= s >>> 17; s ^= s << 5;
    return ((s >>> 0) / 4294967296) * 2 - 1;
  };
  let b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0;
  const out = new Float32Array(len);
  let sumSq = 0;
  for (let i = 0; i < len; i++) {
    const w = next();
    b0 = 0.99886 * b0 + w * 0.0555179; b1 = 0.99332 * b1 + w * 0.0750759;
    b2 = 0.96900 * b2 + w * 0.1538520; b3 = 0.86650 * b3 + w * 0.3104856;
    b4 = 0.55000 * b4 + w * 0.5329522; b5 = -0.7616 * b5 - w * 0.0168980;
    const v = b0 + b1 + b2 + b3 + b4 + b5 + b6 + w * 0.5362; b6 = w * 0.115926;
    out[i] = v; sumSq += v * v;
  }
  const sc = sumSq > 1e-12 ? rms / Math.sqrt(sumSq / len) : 0;
  for (let i = 0; i < len; i++) out[i] *= sc;
  return out;
}

function scaleAndNoise(pcm: Float32Array, gainDb: number, noiseDb: number | null, seed: number): Float32Array {
  const g = Math.pow(10, gainDb / 20);
  const out = new Float32Array(pcm.length);
  const noise = noiseDb !== null ? makePinkNoise(pcm.length, Math.pow(10, noiseDb / 20), seed) : null;
  for (let i = 0; i < pcm.length; i++) out[i] = Math.max(-0.99, Math.min(0.99, pcm[i] * g + (noise ? noise[i] : 0)));
  return out;
}

function dedupMidi(evs: Array<{ tMs: number; midi: number; velocity?: number }>, windowMs = 50) {
  const out: Array<{ tMs: number; midi: number; velocity?: number }> = [];
  const last = new Map<number, number>();
  for (const e of evs) {
    if ((last.get(e.midi) ?? -1e9) < e.tMs - windowMs) {
      out.push(e);
      last.set(e.midi, e.tMs);
    }
  }
  return out;
}

function scoreOnsets(
  gt: Array<{ tMs: number; midi: number }>,
  det: Array<{ tMs: number; midi: number }>,
  lagMs: number,
  tolMs = 180,
) {
  const used = new Set<number>();
  const reg = { low: { tp: 0, tot: 0 }, mid: { tp: 0, tot: 0 }, high: { tp: 0, tot: 0 } };
  let tp = 0;
  for (const m of gt) {
    const b = m.midi <= 59 ? reg.low : m.midi <= 71 ? reg.mid : reg.high;
    b.tot++;
    const expT = m.tMs + lagMs;
    let best = -1, bestD = Infinity;
    for (let j = 0; j < det.length; j++) {
      if (used.has(j) || det[j].midi !== m.midi) continue;
      const d = Math.abs(det[j].tMs - expT);
      if (d <= tolMs && d < bestD) { bestD = d; best = j; }
    }
    if (best >= 0) { used.add(best); tp++; b.tp++; }
  }
  const p = tp / Math.max(1, det.length);
  const r = tp / Math.max(1, gt.length);
  const f1 = (2 * p * r) / Math.max(1e-6, p + r);
  return { tp, det: det.length, p, r, f1, reg };
}

function runEngine(
  pcm: Float32Array,
  sr: number,
  mode: 'hybrid_heuristic' | 'neural_primary',
  decCfg?: any,
) {
  const t0 = performance.now();
  let hops = 0;
  const ons: Array<{ tMs: number; midi: number }> = [];
  if (mode === 'hybrid_heuristic') {
    const eng = new AcousticPolyphonicEngine({ sampleRate: sr, hopSize: HOP, neuralAssist: true, decoderMode: 'hybrid_heuristic' });
    for (let p = 0; p < pcm.length; p += HOP) {
      for (const fr of eng.processSamples(pcm.subarray(p, Math.min(pcm.length, p + HOP)))) {
        hops++;
        for (const ev of fr.events) if (ev.type === 'noteOn') ons.push({ tMs: ev.timeMs, midi: ev.midi });
      }
    }
  } else {
    const cqt = new LogFreqCqtAnalyzer(sr, 440, HOP);
    const nn = new NeuralPolyphonicHead();
    const dec = new NeuralPrimaryDecoder(decCfg);
    const ring = new Float32Array(8192);
    for (let end = 8192; end <= pcm.length; end += HOP) {
      ring.set(pcm.subarray(end - 8192, end));
      const c = cqt.analyzeBuffer(ring);
      const out = nn.infer(c, true, true);
      const timeMs = ((end - 1024) / sr) * 1000;
      const res = dec.decodeFrame(c, out, timeMs, { voiceFilterMode: 'auto', instrumentLock: null, minMidi: 36, maxMidi: 84 });
      for (const ev of res.events) if (ev.type === 'noteOn') ons.push({ tMs: ev.timeMs, midi: ev.midi });
      hops++;
    }
  }
  return { ons, msPerHop: (performance.now() - t0) / Math.max(1, hops) };
}

function renderFluidMidi(notes: SimNoteEvent[], program: number, tag: string): Float32Array {
  const midPath = `/tmp/eval_${tag}.mid`;
  const wavPath = `/tmp/eval_${tag}.wav`;
  const evts: Array<{ tick: number; order: number; bytes: number[] }> = [
    { tick: 0, order: 0, bytes: [0xff, 0x51, 0x03, 0x07, 0xa1, 0x20] },
    { tick: 0, order: 1, bytes: [0xc0, program] },
  ];
  for (const n of notes) {
    const tOn = Math.round(n.startSec * 960);
    const tOff = Math.max(tOn + 24, Math.round((n.startSec + n.durationSec) * 960));
    const vel = Math.max(16, Math.min(127, Math.round((n.velocity ?? 0.72) * 127)));
    evts.push({ tick: tOn, order: 4, bytes: [0x90, n.midi, vel] });
    evts.push({ tick: tOff, order: 3, bytes: [0x80, n.midi, 0] });
  }
  evts.sort((a, b) => a.tick - b.tick || a.order - b.order);
  const trk: number[] = [];
  const pushVL = (v: number) => {
    let x = Math.max(0, v);
    const b = [x & 0x7f];
    while ((x >>= 7) > 0) b.push((x & 0x7f) | 0x80);
    for (let i = b.length - 1; i >= 0; i--) trk.push(b[i]);
  };
  let last = 0;
  for (const e of evts) { pushVL(e.tick - last); last = e.tick; trk.push(...e.bytes); }
  pushVL(576); trk.push(0xff, 0x2f, 0x00);
  const hdr = [0x4d, 0x54, 0x68, 0x64, 0, 0, 0, 6, 0, 0, 0, 1, 1, 0xe0];
  const tl = trk.length;
  const th = [0x4d, 0x54, 0x72, 0x6b, (tl >>> 24) & 255, (tl >>> 16) & 255, (tl >>> 8) & 255, tl & 255];
  fs.writeFileSync(midPath, Buffer.from([...hdr, ...th, ...trk]));
  execFileSync('fluidsynth', ['-ni', '-q', '-g', '0.95', '-r', String(SR), '-T', 'wav', '-F', wavPath, '/usr/share/sounds/sf2/FluidR3_GM.sf2', midPath], { stdio: 'pipe' });
  const buf = fs.readFileSync(wavPath);
  let off = 12, ch = 2, dOff = 44, dSz = buf.length - 44;
  while (off + 8 <= buf.length) {
    const id = buf.toString('ascii', off, off + 4);
    const sz = buf.readUInt32LE(off + 4);
    if (id === 'fmt ') ch = buf.readUInt16LE(off + 10);
    else if (id === 'data') { dOff = off + 8; dSz = Math.min(sz, buf.length - dOff); break; }
    off += 8 + sz + (sz & 1);
  }
  const frames = Math.floor(dSz / (2 * ch));
  const mono = new Float32Array(frames);
  let pk = 0;
  for (let i = 0; i < frames; i++) {
    let s = 0;
    for (let c = 0; c < ch; c++) s += buf.readInt16LE(dOff + (i * ch + c) * 2) / 32768;
    mono[i] = s / ch;
    if (Math.abs(mono[i]) > pk) pk = Math.abs(mono[i]);
  }
  if (pk > 1e-4) for (let i = 0; i < frames; i++) mono[i] *= 0.42 / pk;
  fs.unlinkSync(midPath); fs.unlinkSync(wavPath);
  return mono;
}

const buf = fs.readFileSync('/tmp/piano-samples/piano-remora-dual-session-1798565888.wav');
const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
const meta = extractEmbeddedWavMetadata(new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength))!;
const sr = view.getUint32(24, true);
const n = Math.floor(Math.min(view.getUint32(40, true), buf.length - 44) / 2);
const pcm = new Float32Array(n);
for (let i = 0; i < n; i++) pcm[i] = view.getInt16(44 + i * 2, true) / 32768;

const rawMidi = meta.events
  .filter((e: any) => e.source === 'midi' && e.type === 'noteOn' && e.midi >= 36 && e.midi <= 84 && (e.velocity ?? 1) >= 0.20)
  .map((e: any) => ({ tMs: e.tMs as number, midi: e.midi as number, velocity: (e.velocity ?? 0.5) as number }))
  .sort((a, b) => a.tMs - b.tMs);
const dedupedMidi = dedupMidi(rawMidi, 50);
const hoStart = Math.floor(24.0 * sr);
const hoPcm = pcm.subarray(hoStart);
const hoMidi = dedupedMidi.filter((e) => e.tMs >= 24000 && e.tMs <= 33500).map((e) => ({ ...e, tMs: e.tMs - 24000 }));

const bestCfg = {
  onsetThreshold: 0.56,
  frameConfirmThreshold: 0.42,
  softFrameThreshold: 0.96,
  restrikeOnsetThreshold: 0.62,
  restrikeDipThreshold: 0.26,
  restrikeMinIntervalMs: 95,
  speechPitchVeto: 0.32,
  speechFrameVeto: 0.68,
};

function compare(label: string, audio: Float32Array, gt: Array<{ tMs: number; midi: number }>, lagH: number, lagN: number, checkVoice = false) {
  const rH = runEngine(audio, sr, 'hybrid_heuristic');
  const rN = runEngine(audio, sr, 'neural_primary', bestCfg);
  const sH = scoreOnsets(gt, rH.ons, lagH);
  const sN = scoreOnsets(gt, rN.ons, lagN);
  const vH = checkVoice ? rH.ons.filter(d => d.tMs <= 1900 || (d.tMs >= 2700 && d.tMs <= 4800) || d.tMs >= 33500).length : 0;
  const vN = checkVoice ? rN.ons.filter(d => d.tMs <= 1900 || (d.tMs >= 2700 && d.tMs <= 4800) || d.tMs >= 33500).length : 0;
  const pct = (x: number) => `${(x * 100).toFixed(1).padStart(5)}%`;
  console.log(
    `${label.padEnd(26)} | HYBRID F1=${pct(sH.f1)} (R=${pct(sH.r)} P=${pct(sH.p)}${checkVoice ? ` vFP=${vH}` : ''}) | TIER1 F1=${pct(sN.f1)} (R=${pct(sN.r)} P=${pct(sN.p)}${checkVoice ? ` vFP=${vN}` : ''}) | ${rN.msPerHop.toFixed(2)}ms/hop`,
  );
}

console.log('=== 1. REAL CASIO FULL (1798565888.wav, 242 deduped notes + real voices) ===');
compare('Real 0dB (clean)', pcm, dedupedMidi, 65, 65, true);
compare('Real -6dB (no noise)', scaleAndNoise(pcm, -6, null, 1), dedupedMidi, 65, 65, true);
compare('Real -12dB (no noise)', scaleAndNoise(pcm, -12, null, 2), dedupedMidi, 65, 65, true);
compare('Real -6dB + -44dB pink', scaleAndNoise(pcm, -6, -44, 1), dedupedMidi, 65, 65, true);
compare('Real -12dB + -46dB pink', scaleAndNoise(pcm, -12, -46, 2), dedupedMidi, 65, 65, true);
compare('Real -18dB + -50dB pink', scaleAndNoise(pcm, -18, -50, 3), dedupedMidi, 65, 65, true);

console.log('\n=== 2. STRICTLY HELD-OUT REAL CASIO 24.0..33.5s (83 UNSEEN NOTES!) ===');
compare('HeldOut 0dB (clean)', hoPcm, hoMidi, 65, 65);
compare('HeldOut -6dB (no noise)', scaleAndNoise(hoPcm, -6, null, 7), hoMidi, 65, 65);
compare('HeldOut -12dB (no noise)', scaleAndNoise(hoPcm, -12, null, 8), hoMidi, 65, 65);
compare('HeldOut -6dB + -44dB pink', scaleAndNoise(hoPcm, -6, -44, 7), hoMidi, 65, 65);
compare('HeldOut -12dB + -46dB pink', scaleAndNoise(hoPcm, -12, -46, 8), hoMidi, 65, 65);

console.log('\n=== 3. UNSEEN FLUIDSYNTH REAL SAMPLED PIANOS (Yamaha Grand + Bright + Rhodes) ===');
for (const [song, name, prog] of [
  [SONG_TWINKLE, 'Fluid Grand Twinkle', 0],
  [SONG_CHORD_PROGRESSION, 'Fluid Bright PopChords', 1],
  [SONG_FUR_ELISE_KIDS, 'Fluid Rhodes FurElise', 4],
] as const) {
  const evs = songToSimEvents(song, 108).map((e) => ({ ...e, startSec: e.startSec + 0.3 }));
  const audio = renderFluidMidi(evs, prog, name.replace(/\s+/g, '_'));
  const gt = evs.map((e) => ({ tMs: e.startSec * 1000, midi: e.midi }));
  compare(`${name} 0dB`, audio, gt, 20, 20);
  compare(`${name} -12dB+pink`, scaleAndNoise(audio, -12, -46, 11), gt, 20, 20);
}

console.log('\n=== 4. SYNTHETIC QUIET LOW SCALE E2..B3 (vel=0.32) ===');
const pitches = [40, 41, 43, 45, 47, 48, 50, 52, 53, 55, 57, 59];
const lowNotes: SimNoteEvent[] = pitches.map((m, idx) => ({ midi: m, startSec: 0.35 + idx * 0.55, durationSec: 0.42, velocity: 0.32 }));
const simLow = renderAcousticPianoAudio(lowNotes, ACOUSTIC_ENVIRONMENTS[1], { leadInSec: 0, tailPadSec: 0.5, seed: 99 });
const simGt = lowNotes.map((e) => ({ tMs: e.startSec * 1000, midi: e.midi }));
compare('SimLow 0dB', simLow, simGt, 25, 20);
compare('SimLow -6dB + -44dB pink', scaleAndNoise(simLow, -6, -44, 4), simGt, 25, 20);
compare('SimLow -12dB + -44dB pink', scaleAndNoise(simLow, -12, -44, 5), simGt, 25, 20);
compare('SimLow -18dB + -48dB pink', scaleAndNoise(simLow, -18, -48, 6), simGt, 25, 20);

console.log('\n=== 5. BAR CHATTER TORTURE (EXPECTED 0 FALSE NOTES!) ===');
for (const idx of [6, 7]) {
  const chatter = renderBarChatterOnly(6.0, ACOUSTIC_ENVIRONMENTS[idx], 777 + idx);
  const rH = runEngine(chatter, SR, 'hybrid_heuristic');
  const rN = runEngine(chatter, SR, 'neural_primary', bestCfg);
  console.log(`BarChatter ${ACOUSTIC_ENVIRONMENTS[idx].id.padEnd(22)} | HYBRID FPs=${rH.ons.length} | TIER1 FPs=${rN.ons.length}`);
}
