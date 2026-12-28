import * as fs from 'fs';
import {
  AcousticPolyphonicEngine,
  LogFreqCqtAnalyzer,
  NeuralPolyphonicHead,
  extractEmbeddedWavMetadata,
} from '../src/audio/dsp';
import { midiToName } from '../src/dsp/musicTheory';

const wavPath = process.argv[2] || '/tmp/piano-samples/piano-remora-dual-session-1798418590.wav';
const buf = fs.readFileSync(wavPath);
const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
const embeddedMeta = extractEmbeddedWavMetadata(new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength));

const riff = buf.toString('ascii', 0, 4);
const wave = buf.toString('ascii', 8, 12);
const sampleRate = view.getUint32(24, true);
const bitsPerSample = view.getUint16(34, true);
const dataBytes = view.getUint32(40, true);
const numSamples = Math.floor(Math.min(dataBytes, buf.length - 44) / 2);
const durationSec = numSamples / sampleRate;

const pcm = new Float32Array(numSamples);
let peak = 0;
let sumSq = 0;
let clipped = 0;
let mean = 0;
for (let i = 0; i < numSamples; i++) {
  const s = view.getInt16(44 + i * 2, true) / 32768;
  pcm[i] = s;
  const a = Math.abs(s);
  if (a > peak) peak = a;
  if (a >= 0.99) clipped++;
  sumSq += s * s;
  mean += s;
}
mean /= Math.max(1, numSamples);
const rms = Math.sqrt(sumSq / Math.max(1, numSamples));

console.log('=== WAV HEADER & SIGNAL STATS ===');
console.log(`File: ${wavPath} (${riff}/${wave})`);
console.log(
  `Format: ${sampleRate} Hz, ${bitsPerSample}-bit mono, ${numSamples} samples (${durationSec.toFixed(2)}s)`,
);
console.log(
  `Peak: ${peak.toFixed(4)} (${(20 * Math.log10(Math.max(peak, 1e-6))).toFixed(1)} dBFS) | RMS: ${rms.toFixed(4)} (${(20 * Math.log10(Math.max(rms, 1e-6))).toFixed(1)} dBFS)`,
);
console.log(
  `Clipped samples (>=0.99): ${clipped} (${((clipped / Math.max(1, numSamples)) * 100).toFixed(3)}%) | DC mean: ${mean.toFixed(6)}`,
);
if (embeddedMeta) {
  const midiOns = embeddedMeta.events.filter((e) => e.source === 'midi' && e.type === 'noteOn');
  console.log(
    `Embedded RIFF JDAT Metadata: v${embeddedMeta.version} | mode=${embeddedMeta.mode} | song=${embeddedMeta.songTitle ?? '(none)'} | totalEvents=${embeddedMeta.events.length} (MIDI noteOns=${midiOns.length})`,
  );
}

console.log('\n=== 1-SECOND ENERGY TIMELINE (dBFS RMS / Peak) ===');
for (let sec = 0; sec < Math.ceil(durationSec); sec++) {
  const s0 = sec * sampleRate;
  const s1 = Math.min(numSamples, (sec + 1) * sampleRate);
  let p = 0;
  let ss = 0;
  for (let i = s0; i < s1; i++) {
    const v = pcm[i];
    const a = Math.abs(v);
    if (a > p) p = a;
    ss += v * v;
  }
  const r = Math.sqrt(ss / Math.max(1, s1 - s0));
  const rDb = 20 * Math.log10(Math.max(r, 1e-6));
  const pDb = 20 * Math.log10(Math.max(p, 1e-6));
  const bar = '#'.repeat(Math.max(0, Math.min(30, Math.round((rDb + 60) / 2))));
  console.log(
    `${String(sec).padStart(2, '0')}s-${String(sec + 1).padStart(2, '0')}s | RMS ${rDb.toFixed(1).padStart(5)} dB | Pk ${pDb.toFixed(1).padStart(5)} dB | ${bar}`,
  );
}

const HOP = 768;
const engine = new AcousticPolyphonicEngine({ sampleRate, hopSize: HOP, neuralAssist: true });
const cqt = new LogFreqCqtAnalyzer(sampleRate, 440, HOP);
const nn = new NeuralPolyphonicHead();
const ring = new Float32Array(cqt.requiredLowSamples);
const linear = new Float32Array(cqt.requiredLowSamples);
let rw = 0;

const noteOns: Array<{
  tSec: number;
  midi: number;
  name: string;
  conf: number;
  cents: number;
  snr?: number;
}> = [];
const rejectReasons: Record<string, number> = {};
const rejectedSamples: Array<{ tSec: number; name: string; snrDb: number; reason: string }> = [];

let totalVoiceRejected = 0;
let maxDspActive = 0;
const chunk = 1536;

for (let pos = 0; pos < numSamples; pos += chunk) {
  const slice = pcm.subarray(pos, Math.min(numSamples, pos + chunk));
  const frames = engine.processSamples(slice);
  for (const fr of frames) {
    if (fr.activeNotes.length > maxDspActive) maxDspActive = fr.activeNotes.length;
    totalVoiceRejected += fr.debug.voiceRejectedCount ?? 0;
    for (const ev of fr.events) {
      if (ev.type === 'noteOn') {
        noteOns.push({
          tSec: ev.timeMs / 1000,
          midi: ev.midi,
          name: ev.name,
          conf: ev.confidence,
          cents: ev.centsOffset,
          snr: ev.voice?.snrDb,
        });
      }
    }
    for (const c of fr.debug.candidates) {
      if (!c.accepted) {
        const key = c.reason.replace(/\([^)]*\)/g, '(...)');
        rejectReasons[key] = (rejectReasons[key] ?? 0) + 1;
        if (c.snrDb >= 14 && rejectedSamples.length < 40) {
          rejectedSamples.push({
            tSec: fr.timeMs / 1000,
            name: c.name,
            snrDb: c.snrDb,
            reason: c.reason,
          });
        }
      }
    }
  }
}

// Scan independently with raw CQT + Neural Head to compare!
const nnEvents: Array<{ tSec: number; midis: string[]; speechProb: number; topRawCqt: string[] }> = [];
const prevNnActive = new Set<number>();
let maxBinEnergies = new Float32Array(243);
let totalCqtFrames = 0;
for (let pos = 0; pos + HOP <= numSamples; pos += HOP) {
  for (let i = 0; i < HOP; i++) {
    ring[rw] = pcm[pos + i];
    rw = (rw + 1) % ring.length;
  }
  if (pos < 4096) continue;
  const tail = ring.length - rw;
  linear.set(ring.subarray(rw), 0);
  if (rw > 0) linear.set(ring.subarray(0, rw), tail);
  const res = cqt.analyzeBuffer(linear);
  totalCqtFrames++;
  for (let b = 0; b < 243; b++) {
    if (res.raw[b] > maxBinEnergies[b]) maxBinEnergies[b] = res.raw[b];
  }
  const nOut = nn.infer(res, true);
  const tSec = (pos + HOP) / sampleRate;

  const curActive = new Set<number>();
  const fresh: string[] = [];
  for (let p = 0; p < 61; p++) {
    const midi = 36 + p;
    if (nOut.frameProb[p] >= 0.55) {
      curActive.add(midi);
      if (!prevNnActive.has(midi)) {
        fresh.push(`${midiToName(midi)}(${Math.round(nOut.frameProb[p] * 100)}%)`);
      }
    }
  }
  if (fresh.length > 0) {
    const peaks: Array<{ m: number; snr: number }> = [];
    for (let m = 36; m <= 96; m++) {
      const b = (m - 35) * 3;
      const snr = Math.max(res.snrDb[b - 1], res.snrDb[b], res.snrDb[b + 1]);
      if (snr >= 9) peaks.push({ m, snr });
    }
    peaks.sort((a, b) => b.snr - a.snr);
    nnEvents.push({
      tSec,
      midis: fresh,
      speechProb: nOut.frameSpeechProb,
      topRawCqt: peaks.slice(0, 4).map((x) => `${midiToName(x.m)}:+${x.snr.toFixed(0)}dB`),
    });
  }
  prevNnActive.clear();
  curActive.forEach((m) => prevNnActive.add(m));
}

console.log(
  `\n=== ACOUSTIC DSP DETECTED NOTE-ON TIMELINE (${noteOns.length} total, maxPoly=${maxDspActive}, voiceRejectedFrames=${totalVoiceRejected}) ===`,
);
for (const n of noteOns) {
  console.log(
    `  ${n.tSec.toFixed(2).padStart(5)}s | ${n.name.padEnd(4)} (m=${n.midi}) | conf=${n.conf.toFixed(2)} | cents=${n.cents >= 0 ? '+' : ''}${n.cents.toFixed(1)} | snr=${n.snr !== undefined ? '+' + n.snr.toFixed(1) + 'dB' : 'n/a'}`,
  );
}

console.log('\n=== TOP SUPPRESSED / REJECTED CANDIDATE REASONS ===');
const sortedRej = Object.entries(rejectReasons).sort((a, b) => b[1] - a[1]);
for (const [k, v] of sortedRej.slice(0, 20)) {
  console.log(`  ${String(v).padStart(5)}x | ${k}`);
}

console.log('\n=== HIGH-SNR (>=14dB) REJECTED CANDIDATES (SAMPLE) ===');
for (const r of rejectedSamples) {
  console.log(`  ${r.tSec.toFixed(2).padStart(5)}s | ${r.name.padEnd(4)} | SNR +${r.snrDb.toFixed(1)} dB | ${r.reason}`);
}

console.log(`\n=== NEURAL HEAD INDEPENDENT DETECTIONS (${nnEvents.length} onset frames) — FIRST 80 ===`);
for (const ev of nnEvents.slice(0, 80)) {
  console.log(
    `  ${ev.tSec.toFixed(2).padStart(5)}s | NN: ${ev.midis.join(', ').padEnd(36)} | sp=${ev.speechProb.toFixed(2)} | CQT: ${ev.topRawCqt.join(' ')}`,
  );
}
