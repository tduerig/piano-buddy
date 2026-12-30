/**
 * Locked apples-to-apples benchmark suite for comparing Tier 1.5 vs Tier 2 neural models
 * across:
 *   A. Strictly Held-Out Real Casio iPad Sessions (1798604974, 1798605258, 1798565888 24..33.5s)
 *   B. Strictly Held-Out Real Steinway Grand Pianos (MAESTRO v3.0.0 validation split, 4 tracks)
 *   C. Hard-Negative Speech & Bar Chatter (Real voices + 3-Talker Twinkle + Bar Chatter)
 *   D. Core Polyphonic Chords & Quiet Low-Register Scales
 */

import * as fs from 'fs';
import {
  AcousticPolyphonicEngine,
  PRETRAINED_NEURAL_WEIGHTS,
} from '../src/audio/dsp';
import {
  ACOUSTIC_ENVIRONMENTS,
  renderAcousticPianoAudio,
  renderBarChatterOnly,
  SimNoteEvent,
  songToSimEvents,
} from '../src/sim/acousticPianoSim';
import { SONG_CHORD_PROGRESSION, SONG_TWINKLE } from '../src/songs/library';
import { parseMidiFile, readWavAsMonoFloat32 } from './midiParser';

const HOP = 768;

function makePinkNoise(len: number, rms: number, seed = 1337): Float32Array {
  let s = seed >>> 0;
  const next = () => {
    s ^= s << 13;
    s ^= s >>> 17;
    s ^= s << 5;
    return ((s >>> 0) / 4294967296) * 2 - 1;
  };
  let b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0;
  const out = new Float32Array(len);
  let sumSq = 0;
  for (let i = 0; i < len; i++) {
    const w = next();
    b0 = 0.99886 * b0 + w * 0.0555179;
    b1 = 0.99332 * b1 + w * 0.0750759;
    b2 = 0.96900 * b2 + w * 0.1538520;
    b3 = 0.86650 * b3 + w * 0.3104856;
    b4 = 0.55000 * b4 + w * 0.5329522;
    b5 = -0.7616 * b5 - w * 0.0168980;
    const v = b0 + b1 + b2 + b3 + b4 + b5 + b6 + w * 0.5362;
    b6 = w * 0.115926;
    out[i] = v;
    sumSq += v * v;
  }
  const sc = sumSq > 1e-12 ? rms / Math.sqrt(sumSq / len) : 0;
  for (let i = 0; i < len; i++) out[i] *= sc;
  return out;
}

function scaleAndNoise(pcm: Float32Array, gainDb: number, noiseDb: number | null, seed: number): Float32Array {
  const g = Math.pow(10, gainDb / 20);
  const out = new Float32Array(pcm.length);
  const noise = noiseDb !== null ? makePinkNoise(pcm.length, Math.pow(10, noiseDb / 20), seed) : null;
  for (let i = 0; i < pcm.length; i++) {
    out[i] = Math.max(-0.99, Math.min(0.99, pcm[i] * g + (noise ? noise[i] : 0)));
  }
  return out;
}

function runMode(pcm: Float32Array, sr: number, mode: 'neural_primary' | 'hybrid_heuristic') {
  const t0 = performance.now();
  const eng = new AcousticPolyphonicEngine({
    sampleRate: sr,
    hopSize: HOP,
    neuralAssist: true,
    decoderMode: mode,
  });
  const onsets: Array<{ tMs: number; midi: number }> = [];
  let hops = 0;
  for (let p = 0; p < pcm.length; p += HOP) {
    const frames = eng.processSamples(pcm.subarray(p, Math.min(pcm.length, p + HOP)));
    for (const fr of frames) {
      hops++;
      for (const ev of fr.events) {
        if (ev.type === 'noteOn') onsets.push({ tMs: ev.timeMs, midi: ev.midi });
      }
    }
  }
  return { onsets, msPerHop: (performance.now() - t0) / Math.max(1, hops) };
}

function scoreOnsets(
  gt: Array<{ tMs: number; midi: number }>,
  det: Array<{ tMs: number; midi: number }>,
  lagMs = 0,
  tolMs = 135,
) {
  const used = new Uint8Array(det.length);
  let tp = 0;
  for (const m of gt) {
    const expT = m.tMs + lagMs;
    let best = -1;
    let bestD = Infinity;
    for (let j = 0; j < det.length; j++) {
      if (used[j] || det[j].midi !== m.midi) continue;
      const d = Math.abs(det[j].tMs - expT);
      if (d <= tolMs && d < bestD) {
        bestD = d;
        best = j;
      }
    }
    if (best >= 0) {
      used[best] = 1;
      tp++;
    }
  }
  const fp = det.length - tp;
  const fn = gt.length - tp;
  const p = tp / Math.max(1, det.length);
  const r = tp / Math.max(1, gt.length);
  const f1 = (2 * tp) / Math.max(1, det.length + gt.length);
  return { tp, fp, fn, p, r, f1 };
}

function pct(x: number): string {
  return `${(x * 100).toFixed(1).padStart(5)}%`;
}

function main() {
  const skipHybrid = process.argv.includes('--skip-hybrid');
  console.log(
    `=== LOCKED TIER 2 BENCHMARK | Model=${PRETRAINED_NEURAL_WEIGHTS.version} | trainedFrames=${PRETRAINED_NEURAL_WEIGHTS.trainedFrames}${skipHybrid ? ' (neural-only fast)' : ''} ===\n`,
  );

  const alignedCasio: Array<{
    file: string;
    wavPath: string;
    sampleRate: number;
    notes: Array<{ midi: number; startSec: number; durationSec: number }>;
  }> = JSON.parse(fs.readFileSync('/tmp/piano-samples/aligned_casio_gt.json', 'utf8'));

  const casioMap = new Map(alignedCasio.map((s) => [s.file, s]));

  // --- SUITE A: STRICTLY HELD-OUT REAL CASIO ---
  console.log('--- A. STRICTLY HELD-OUT REAL CASIO iPAD SESSIONS ---');
  const casioF1sN: number[] = [];
  const casioF1sH: number[] = [];
  let totalMsHop = 0;
  let hopSamples = 0;

  for (const item of [
    { file: 'piano-remora-dual-session-1798604974.wav', label: 'Casio 4974 (180s FreePlay)', startS: 0, endS: 180, lag: 0 },
    { file: 'piano-remora-dual-session-1798605258.wav', label: 'Casio 5258 (180s Quiet-34dB)', startS: 0, endS: 180, lag: 0 },
    { file: 'piano-remora-dual-session-1798565888.wav', label: 'Casio 5888 (24-33.5s+Voice)', startS: 24, endS: 33.5, lag: 0 },
  ]) {
    const sess = casioMap.get(item.file);
    if (!sess) continue;
    const { sr, pcm } = readWavAsMonoFloat32(sess.wavPath);
    const s0 = Math.floor(item.startS * sr);
    const s1 = Math.min(pcm.length, Math.floor(item.endS * sr));
    const slice = pcm.subarray(s0, s1);
    const gt = sess.notes
      .filter((n) => n.startSec >= item.startS + 0.1 && n.startSec <= item.endS - 0.1)
      .map((n) => ({ midi: n.midi, tMs: (n.startSec - item.startS) * 1000 }));

    const rN = runMode(slice, sr, 'neural_primary');
    const sN = scoreOnsets(gt, rN.onsets, item.lag, 150);
    casioF1sN.push(sN.f1);
    totalMsHop += rN.msPerHop;
    hopSamples++;
    let hybStr = '';
    if (!skipHybrid) {
      const rH = runMode(slice, sr, 'hybrid_heuristic');
      const sH = scoreOnsets(gt, rH.onsets, item.lag, 150);
      casioF1sH.push(sH.f1);
      hybStr = ` | HYBRID F1=${pct(sH.f1)} (R=${pct(sH.r)} P=${pct(sH.p)} FP=${String(sH.fp).padStart(3)})`;
    }
    console.log(
      `${item.label.padEnd(30)} (${String(gt.length).padStart(3)}n) | NEURAL F1=${pct(sN.f1)} (R=${pct(sN.r)} P=${pct(sN.p)} FP=${String(sN.fp).padStart(3)})${hybStr}`,
    );
  }

  // --- SUITE B: STRICTLY HELD-OUT MAESTRO STEINWAY VALIDATION ---
  console.log('\n--- B. STRICTLY HELD-OUT MAESTRO v3.0.0 VALIDATION (4 Real Steinways x 45s) ---');
  const maestroManifest: Array<{
    split: string;
    year: number;
    composer: string;
    title: string;
    local_wav: string;
    local_midi: string;
  }> = JSON.parse(fs.readFileSync('/tmp/maestro-3h/subset_manifest.json', 'utf8'));
  const maestroVal = maestroManifest.filter((x) => x.split === 'validation').slice(0, 4);
  const maestroF1sN: number[] = [];
  const maestroF1sH: number[] = [];

  for (let i = 0; i < maestroVal.length; i++) {
    const tr = maestroVal[i];
    const maxSec = 45;
    const { sr, pcm } = readWavAsMonoFloat32(tr.local_wav, maxSec);
    const gt = parseMidiFile(tr.local_midi, 36, 96)
      .filter((n) => n.startSec >= 0.2 && n.startSec <= maxSec - 0.2)
      .map((n) => ({ midi: n.midi, tMs: n.startSec * 1000 }));
    const label = `MAESTRO ${tr.year} ${tr.composer.split(' ').slice(-1)[0]} 0dB`;
    const rN = runMode(pcm, sr, 'neural_primary');
    const sN = scoreOnsets(gt, rN.onsets, 20, 120);
    maestroF1sN.push(sN.f1);
    let hybStr = '';
    if (!skipHybrid) {
      const rH = runMode(pcm, sr, 'hybrid_heuristic');
      const sH = scoreOnsets(gt, rH.onsets, 20, 120);
      maestroF1sH.push(sH.f1);
      hybStr = ` | HYBRID F1=${pct(sH.f1)} (R=${pct(sH.r)} P=${pct(sH.p)} FP=${String(sH.fp).padStart(3)})`;
    }
    console.log(
      `${label.padEnd(30)} (${String(gt.length).padStart(3)}n) | NEURAL F1=${pct(sN.f1)} (R=${pct(sN.r)} P=${pct(sN.p)} FP=${String(sN.fp).padStart(3)})${hybStr}`,
    );

    // Also test quiet + room noise on the first 2 validation tracks
    if (i < 2) {
      const noisy = scaleAndNoise(pcm, -12, -46, 500 + i);
      const rNn = runMode(noisy, sr, 'neural_primary');
      const sNn = scoreOnsets(gt, rNn.onsets, 20, 120);
      maestroF1sN.push(sNn.f1);
      let hybStrN = '';
      if (!skipHybrid) {
        const rHn = runMode(noisy, sr, 'hybrid_heuristic');
        const sHn = scoreOnsets(gt, rHn.onsets, 20, 120);
        maestroF1sH.push(sHn.f1);
        hybStrN = ` | HYBRID F1=${pct(sHn.f1)} (R=${pct(sHn.r)} P=${pct(sHn.p)} FP=${String(sHn.fp).padStart(3)})`;
      }
      console.log(
        `${(label.replace(' 0dB', ' -12dB+pk')).padEnd(30)} (${String(gt.length).padStart(3)}n) | NEURAL F1=${pct(sNn.f1)} (R=${pct(sNn.r)} P=${pct(sNn.p)} FP=${String(sNn.fp).padStart(3)})${hybStrN}`,
      );
    }
  }

  // --- SUITE C: HARD NEGATIVE SPEECH & BAR CHATTER ---
  console.log('\n--- C. SPEECH / BAR CHATTER REJECTION (NO INSTRUMENT LOCK) ---');
  const barAudio = renderBarChatterOnly(12, 48000, 999);
  const rBarN = runMode(barAudio, 48000, 'neural_primary');
  console.log(
    `${'Bar Chatter Only (12s)'.padEnd(30)} (  0n) | NEURAL FP=${String(rBarN.onsets.length).padStart(3)}`,
  );

  // Real voice-only windows in 1798565888.wav
  const vSess = casioMap.get('piano-remora-dual-session-1798565888.wav');
  let realVoiceFpN = 0;
  if (vSess) {
    const { sr, pcm } = readWavAsMonoFloat32(vSess.wavPath);
    const rVN = runMode(pcm, sr, 'neural_primary');
    const inVoice = (tMs: number) => tMs <= 1900 || (tMs >= 2700 && tMs <= 4800) || tMs >= 33500;
    realVoiceFpN = rVN.onsets.filter((d) => inVoice(d.tMs)).length;
    console.log(
      `${'Real Casio Voice-Only Windows'.padEnd(30)} (  0n) | NEURAL FP=${String(realVoiceFpN).padStart(3)}`,
    );
  }

  // Twinkle + 3 Talkers (No Lock)
  const twinkleEvs = songToSimEvents(SONG_TWINKLE, 100);
  const twinkleBar = renderAcousticPianoAudio(twinkleEvs, ACOUSTIC_ENVIRONMENTS[3], {
    leadInSec: 0.4,
    tailPadSec: 0.8,
    seed: 77,
  });
  const twinkleGt = twinkleEvs.map((e) => ({ midi: e.midi, tMs: (e.startSec + 0.4) * 1000 }));
  const rTwN = runMode(twinkleBar, 48000, 'neural_primary');
  const sTwN = scoreOnsets(twinkleGt, rTwN.onsets, 20, 140);
  console.log(
    `${'Twinkle + Bar Talkers (NoLock)'.padEnd(30)} (${String(twinkleGt.length).padStart(3)}n) | NEURAL F1=${pct(sTwN.f1)} (R=${pct(sTwN.r)} P=${pct(sTwN.p)} FP=${String(sTwN.fp).padStart(3)})`,
  );

  // --- SUITE D: CHORDS & QUIET LOW REGISTER ---
  console.log('\n--- D. POLYPHONIC CHORDS & QUIET LOW REGISTER ---');
  const chordEvs = songToSimEvents(SONG_CHORD_PROGRESSION, 96);
  const chordAudio = renderAcousticPianoAudio(chordEvs, ACOUSTIC_ENVIRONMENTS[1], {
    leadInSec: 0.4,
    tailPadSec: 0.8,
    seed: 123,
  });
  const chordGt = chordEvs.map((e) => ({ midi: e.midi, tMs: (e.startSec + 0.4) * 1000 }));
  const rChN = runMode(chordAudio, 48000, 'neural_primary');
  const sChN = scoreOnsets(chordGt, rChN.onsets, 20, 140);
  console.log(
    `${'12-Chord Progression'.padEnd(30)} (${String(chordGt.length).padStart(3)}n) | NEURAL F1=${pct(sChN.f1)} (R=${pct(sChN.r)} P=${pct(sChN.p)} FP=${String(sChN.fp).padStart(3)})`,
  );

  const lowPitches = [40, 41, 43, 45, 47, 48, 50, 52, 53, 55, 57, 59];
  const lowEvs: SimNoteEvent[] = lowPitches.map((m, idx) => ({
    midi: m,
    startSec: 0.35 + idx * 0.55,
    durationSec: 0.42,
    velocity: 0.32,
  }));
  const lowClean = renderAcousticPianoAudio(lowEvs, ACOUSTIC_ENVIRONMENTS[1], { leadInSec: 0, tailPadSec: 0.5, seed: 31 });
  const lowNoisy = scaleAndNoise(lowClean, -18, -52, 41);
  const lowGt = lowEvs.map((e) => ({ midi: e.midi, tMs: e.startSec * 1000 }));
  const rLwN = runMode(lowNoisy, 48000, 'neural_primary');
  const sLwN = scoreOnsets(lowGt, rLwN.onsets, 20, 140);
  console.log(
    `${'Quiet Low E2..B3 (-18dB+pink)'.padEnd(30)} (${String(lowGt.length).padStart(3)}n) | NEURAL F1=${pct(sLwN.f1)} (R=${pct(sLwN.r)} P=${pct(sLwN.p)} FP=${String(sLwN.fp).padStart(3)})`,
  );

  const mean = (arr: number[]) => arr.reduce((a, b) => a + b, 0) / Math.max(1, arr.length);
  const mCasN = mean(casioF1sN);
  const mMaeN = mean(maestroF1sN);
  console.log('\n=== SUMMARY ===');
  console.log(`Held-Out Real Casio Mean F1  : NEURAL=${(mCasN * 100).toFixed(1)}%${skipHybrid ? '' : ` | HYBRID=${(mean(casioF1sH) * 100).toFixed(1)}%`}`);
  console.log(`Held-Out MAESTRO Val Mean F1 : NEURAL=${(mMaeN * 100).toFixed(1)}%${skipHybrid ? '' : ` | HYBRID=${(mean(maestroF1sH) * 100).toFixed(1)}%`}`);
  console.log(`Chords=${(sChN.f1 * 100).toFixed(1)}% | Twinkle+Bar=${(sTwN.f1 * 100).toFixed(1)}% | QuietLow=${(sLwN.f1 * 100).toFixed(1)}% | BarFP=${rBarN.onsets.length} | RealVoiceFP=${realVoiceFpN}`);
  console.log(`Pure-JS Inference Speed      : ${(totalMsHop / Math.max(1, hopSamples)).toFixed(2)} ms/hop`);
}

main();
