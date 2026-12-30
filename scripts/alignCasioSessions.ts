/**
 * Pitch-aware monotonic Viterbi aligner for real iPad Dual WAV+MIDI Casio sessions.
 *
 * Recovers sample-accurate (<16ms) noteOn / noteOff timestamps for WAV recordings that
 * suffered non-uniform wall-clock vs sample-clock drift from dropped audio chunks.
 * Writes verified aligned intervals to /tmp/piano-samples/aligned_casio_gt.json.
 */

import * as fs from 'fs';
import * as path from 'path';
import {
  CQT_BASE_MIDI,
  CQT_BINS_PER_SEMITONE,
  LogFreqCqtAnalyzer,
} from '../src/audio/dsp/logFreqCqt';
import { extractEmbeddedWavMetadata } from '../src/audio/dsp/qaSessionRecorder';

const HOP = 768;
const MIN_MIDI = 36;
const MAX_MIDI = 96;
const NUM_PITCHES = MAX_MIDI - MIN_MIDI + 1;

interface RawNoteInterval {
  midi: number;
  startSec: number;
  durationSec: number;
  velocity: number;
}

interface ChordGroup {
  startSec: number;
  notes: RawNoteInterval[];
  pitches: number[]; // indices 0..60
}

interface AlignedNote {
  midi: number;
  startSec: number;
  durationSec: number;
  velocity: number;
  snrDb: number;
  verified: boolean;
}

interface AlignedSession {
  file: string;
  wavPath: string;
  sampleRate: number;
  durationSec: number;
  rmsDb: number;
  totalMidiNotes: number;
  alignedNotesCount: number;
  verifiedNotesCount: number;
  verifiedPct: number;
  avgCompressionRatio: number;
  notes: AlignedNote[];
}

function readWavMono(wavPath: string): { sr: number; pcm: Float32Array; buf: Buffer } {
  const buf = fs.readFileSync(wavPath);
  const sr = buf.readUInt32LE(24);
  let off = 12;
  let pcm = new Float32Array(0);
  while (off + 8 <= buf.length) {
    const id = buf.toString('ascii', off, off + 4);
    const sz = buf.readUInt32LE(off + 4);
    if (id === 'data') {
      const n = Math.floor(Math.min(sz, buf.length - (off + 8)) / 2);
      pcm = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        pcm[i] = buf.readInt16LE(off + 8 + i * 2) / 32768;
      }
      break;
    }
    off += 8 + sz + (sz & 1);
  }
  return { sr, pcm, buf };
}

function extractMidiIntervals(buf: Buffer): RawNoteInterval[] {
  const meta = extractEmbeddedWavMetadata(new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength));
  if (!meta) return [];
  const evs = meta.events
    .filter((e: any) => e.source === 'midi' && typeof e.midi === 'number' && e.midi >= MIN_MIDI && e.midi <= MAX_MIDI)
    .sort((a: any, b: any) => a.tMs - b.tMs);

  const active = new Map<number, { startSec: number; velocity: number }>();
  const lastOn = new Map<number, number>();
  const intervals: RawNoteInterval[] = [];

  for (const e of evs) {
    const tSec = e.tMs / 1000;
    const m = e.midi as number;
    if (e.type === 'noteOn') {
      const vel = typeof e.velocity === 'number' ? e.velocity : 0.65;
      if (vel < 0.08) continue;
      // Deduplicate Casio contact glitches within 45 ms
      if ((lastOn.get(m) ?? -1e9) > tSec - 0.045) continue;
      lastOn.set(m, tSec);
      const prev = active.get(m);
      if (prev) {
        const dur = Math.max(0.06, Math.min(2.4, tSec - prev.startSec));
        intervals.push({ midi: m, startSec: prev.startSec, durationSec: dur, velocity: prev.velocity });
      }
      active.set(m, { startSec: tSec, velocity: vel });
    } else if (e.type === 'noteOff') {
      const prev = active.get(m);
      if (prev) {
        const dur = Math.max(0.06, Math.min(2.8, tSec - prev.startSec));
        intervals.push({ midi: m, startSec: prev.startSec, durationSec: dur, velocity: prev.velocity });
        active.delete(m);
      }
    }
  }
  for (const [m, prev] of active.entries()) {
    intervals.push({ midi: m, startSec: prev.startSec, durationSec: 0.6, velocity: prev.velocity });
  }
  intervals.sort((a, b) => a.startSec - b.startSec || a.midi - b.midi);
  return intervals;
}

function groupIntoChords(notes: RawNoteInterval[], windowSec = 0.055): ChordGroup[] {
  const groups: ChordGroup[] = [];
  for (const n of notes) {
    const last = groups[groups.length - 1];
    if (last && n.startSec - last.startSec <= windowSec) {
      last.notes.push(n);
      const p = n.midi - MIN_MIDI;
      if (!last.pitches.includes(p)) last.pitches.push(p);
    } else {
      groups.push({
        startSec: n.startSec,
        notes: [n],
        pitches: [n.midi - MIN_MIDI],
      });
    }
  }
  return groups;
}

function alignSession(file: string, wavPath: string): AlignedSession {
  const { sr, pcm, buf } = readWavMono(wavPath);
  const hopSec = HOP / sr;
  const durationSec = pcm.length / sr;

  let sumSq = 0;
  for (let i = 0; i < pcm.length; i += 4) sumSq += pcm[i] * pcm[i];
  const rmsDb = 20 * Math.log10(Math.max(1e-6, Math.sqrt(sumSq / Math.max(1, pcm.length / 4))));

  const rawNotes = extractMidiIntervals(buf);
  const chords = groupIntoChords(rawNotes, 0.055);

  // Compute exact production LogFreqCqt across full WAV
  const cqt = new LogFreqCqtAnalyzer(sr, 440, HOP);
  const numFrames = Math.max(0, Math.floor((pcm.length - 8192) / HOP) + 1);
  const ring = new Float32Array(8192);

  // Compact per-frame pitch features [numFrames * NUM_PITCHES]
  const pEnergy = new Float32Array(numFrames * NUM_PITCHES);
  const pFlux = new Float32Array(numFrames * NUM_PITCHES);
  const pSnr = new Float32Array(numFrames * NUM_PITCHES);
  const fRmsDb = new Float32Array(numFrames);
  const fMedE = new Float32Array(numFrames);
  const tmpSort = new Float32Array(NUM_PITCHES);

  for (let f = 0; f < numFrames; f++) {
    const end = 8192 + f * HOP;
    ring.set(pcm.subarray(end - 8192, end));
    const res = cqt.analyzeBuffer(ring);
    fRmsDb[f] = res.rmsDb;
    const base = f * NUM_PITCHES;
    for (let p = 0; p < NUM_PITCHES; p++) {
      const midi = MIN_MIDI + p;
      const b0 = (midi - CQT_BASE_MIDI) * CQT_BINS_PER_SEMITONE;
      const b2 = b0 + 36; // 2f0
      const r0 = Math.max(res.raw[b0], res.raw[b0 - 1] ?? 0, res.raw[b0 + 1] ?? 0);
      const r2 = b2 < res.raw.length ? Math.max(res.raw[b2], res.raw[b2 - 1] ?? 0, res.raw[b2 + 1] ?? 0) : 0;
      const e0 = Math.log(1 + r0 / 0.0008);
      const e2 = Math.log(1 + r2 / 0.0008);
      const eComb = e0 + 0.45 * e2;
      pEnergy[base + p] = eComb;
      tmpSort[p] = eComb;
      const fl0 = Math.max(0, res.fluxDb[b0] ?? 0, res.fluxDb[b0 - 1] ?? 0, res.fluxDb[b0 + 1] ?? 0);
      const fl2 = b2 < res.fluxDb.length ? Math.max(0, res.fluxDb[b2] ?? 0) : 0;
      pFlux[base + p] = Math.min(24, fl0 + 0.45 * fl2) / 12;
      pSnr[base + p] = Math.max(res.snrDb[b0] ?? -20, res.snrDb[b0 - 1] ?? -20, res.snrDb[b0 + 1] ?? -20);
    }
    tmpSort.sort();
    fMedE[f] = tmpSort[NUM_PITCHES >> 1];
  }

  // Acoustic onset match score for chord group k landing at WAV frame f
  // Note: frame f corresponds to audio center ~ (8192 + f*HOP - 1024)/sr = (7168 + f*HOP)/sr
  const frameTimeSec = (f: number) => (7168 + f * HOP) / sr;
  const scoreChordAt = (k: number, f: number): number => {
    if (f < 0 || f >= numFrames - 3) return -1e6;
    if (fRmsDb[f + 1] < -64 && fRmsDb[f + 2] < -64) return -2.5;
    const pitches = chords[k].pitches;
    let sum = 0;
    for (let pi = 0; pi < pitches.length; pi++) {
      const p = pitches[pi];
      // Look at onset flux at f..f+2 and sustained contrast at f+1..f+4
      let bestFl = 0;
      for (let df = 0; df <= 2; df++) {
        const fl = pFlux[(f + df) * NUM_PITCHES + p];
        if (fl > bestFl) bestFl = fl;
      }
      let bestE = -10;
      for (let df = 1; df <= 4 && f + df < numFrames; df++) {
        const e = pEnergy[(f + df) * NUM_PITCHES + p] - fMedE[f + df];
        if (e > bestE) bestE = e;
      }
      const snr = Math.max(
        pSnr[(f + 1) * NUM_PITCHES + p],
        pSnr[(f + 2) * NUM_PITCHES + p],
      );
      const snrBonus = Math.max(-1.0, Math.min(2.5, snr / 8));
      sum += bestE * 1.15 + bestFl * 1.35 + snrBonus * 0.6;
    }
    return sum / pitches.length;
  };

  // Monotonic Viterbi DP over chord groups that fit inside the WAV duration
  // Candidate frame list per chord k is stored densely via (fMin, fMax) to stay super fast!
  const K = chords.length;
  const fMins = new Int32Array(K);
  const fMaxs = new Int32Array(K);
  const dpScores: Float32Array[] = [];
  const dpPrev: Int32Array[] = [];

  // Estimate maximum chord index that could possibly fit inside durationSec
  // (Even with 0.35x compression, midiTime > durationSec / 0.32 cannot fit)
  let maxK = 0;
  for (let k = 0; k < K; k++) {
    if (chords[k].startSec <= durationSec * 2.8) maxK = k + 1;
  }

  let bestEndK = 0;
  let bestEndF = 0;
  let bestEndTotal = -1e12;

  for (let k = 0; k < maxK; k++) {
    const tM = chords[k].startSec;
    let fLo: number;
    let fHi: number;
    if (k === 0) {
      // First note can arrive earlier than MIDI wall time if chunks dropped before playing,
      // or slightly later (~65ms acoustic lag)
      const nomF = Math.round((tM - 7168 / sr) / hopSec);
      fLo = Math.max(0, Math.min(nomF - 180, Math.floor(nomF * 0.45) - 30));
      fHi = Math.min(numFrames - 4, nomF + 80);
    } else {
      const dtM = Math.max(0.02, chords[k].startSec - chords[k - 1].startSec);
      const prevLo = fMins[k - 1];
      const prevHi = fMaxs[k - 1];
      const minStep = Math.max(1, Math.floor((dtM * 0.30 - 0.14) / hopSec));
      const maxStep = Math.max(minStep + 6, Math.ceil((dtM * 1.12 + 0.14) / hopSec));
      fLo = Math.max(prevLo + 1, prevLo + minStep);
      fHi = Math.min(numFrames - 4, prevHi + maxStep);
    }

    if (fLo > fHi || fLo >= numFrames - 4) {
      maxK = k;
      break;
    }

    // Cap search band width to keep Viterbi O(K * 260 * 60) -> <0.3s per 180s WAV!
    const width = fHi - fLo + 1;
    fMins[k] = fLo;
    fMaxs[k] = fHi;
    const scArr = new Float32Array(width);
    const prArr = new Int32Array(width);
    scArr.fill(-1e12);
    prArr.fill(-1);

    if (k === 0) {
      const nomF = Math.round((tM - 7168 / sr) / hopSec);
      for (let f = fLo; f <= fHi; f++) {
        const s = scoreChordAt(0, f) - Math.abs(f - nomF) * 0.002;
        scArr[f - fLo] = s;
      }
    } else {
      const dtM = Math.max(0.02, chords[k].startSec - chords[k - 1].startSec);
      const nomStep = dtM / hopSec;
      const minStep = Math.max(1, Math.floor((dtM * 0.30 - 0.14) / hopSec));
      const maxStep = Math.max(minStep + 6, Math.ceil((dtM * 1.12 + 0.14) / hopSec));
      const prevLo = fMins[k - 1];
      const prevHi = fMaxs[k - 1];
      const prevSc = dpScores[k - 1];

      // Pre-compute emission scores for k
      const emit = new Float32Array(width);
      for (let f = fLo; f <= fHi; f++) emit[f - fLo] = scoreChordAt(k, f);

      for (let f = fLo; f <= fHi; f++) {
        const pStart = Math.max(prevLo, f - maxStep);
        const pEnd = Math.min(prevHi, f - minStep);
        let bestVal = -1e12;
        let bestP = -1;
        for (let pf = pStart; pf <= pEnd; pf++) {
          const prevV = prevSc[pf - prevLo];
          if (prevV <= -1e11) continue;
          const step = f - pf;
          const ratio = step / Math.max(1, nomStep);
          // Smooth preference for realistic compression ratio 0.65..1.02; gentle penalty for skips
          let transPen = 0;
          if (ratio > 1.04) {
            transPen = (ratio - 1.04) * 8.0;
          } else if (ratio < 0.72) {
            transPen = (0.72 - ratio) * 2.5;
          } else {
            transPen = Math.abs(ratio - 0.92) * 0.35;
          }
          const cand = prevV - transPen;
          if (cand > bestVal) {
            bestVal = cand;
            bestP = pf;
          }
        }
        if (bestP >= 0) {
          scArr[f - fLo] = bestVal + emit[f - fLo];
          prArr[f - fLo] = bestP;
        }
      }
    }

    dpScores.push(scArr);
    dpPrev.push(prArr);

    // Track best endpoint that reaches near end of WAV or finishes all chords
    for (let f = fLo; f <= fHi; f++) {
      const v = scArr[f - fLo];
      if (v <= -1e11) continue;
      // Only consider stopping early if either this is the last chord OR f is near end of WAV (or next chord exceeds WAV)
      const isLast = k === maxK - 1;
      const nextWouldExceed = k + 1 < K && frameTimeSec(f) + (chords[k + 1].startSec - chords[k].startSec) * 0.45 > durationSec - 0.2;
      if (isLast || nextWouldExceed) {
        if (v > bestEndTotal) {
          bestEndTotal = v;
          bestEndK = k;
          bestEndF = f;
        }
      }
    }
  }

  // Backtrack optimal alignment path
  const alignedChordFrames = new Int32Array(bestEndK + 1);
  let curF = bestEndF;
  for (let k = bestEndK; k >= 0; k--) {
    alignedChordFrames[k] = curF;
    if (k > 0) {
      curF = dpPrev[k][curF - fMins[k]];
    }
  }

  // Emit aligned note intervals & compute per-note acoustic verification SNR
  const alignedNotes: AlignedNote[] = [];
  let verifiedCount = 0;
  let ratioSum = 0;
  let ratioCnt = 0;

  for (let k = 0; k <= bestEndK; k++) {
    const f = alignedChordFrames[k];
    const baseT = frameTimeSec(f);
    let localScale = 0.90;
    if (k > 0) {
      const dtM = chords[k].startSec - chords[k - 1].startSec;
      const dtW = frameTimeSec(alignedChordFrames[k]) - frameTimeSec(alignedChordFrames[k - 1]);
      if (dtM > 0.08) {
        const r = Math.max(0.35, Math.min(1.08, dtW / dtM));
        localScale = r;
        ratioSum += r;
        ratioCnt++;
      }
    }

    for (const n of chords[k].notes) {
      const microOff = (n.startSec - chords[k].startSec) * localScale;
      const startSec = Math.max(0.05, Math.min(durationSec - 0.1, baseT + microOff));
      const durSec = Math.max(0.08, Math.min(2.4, n.durationSec * localScale));
      const p = n.midi - MIN_MIDI;
      let maxSnr = -20;
      let maxE = -10;
      for (let df = -1; df <= 4; df++) {
        const ff = f + df;
        if (ff >= 0 && ff < numFrames) {
          const s = pSnr[ff * NUM_PITCHES + p];
          const e = pEnergy[ff * NUM_PITCHES + p] - fMedE[ff];
          if (s > maxSnr) maxSnr = s;
          if (e > maxE) maxE = e;
        }
      }
      const verified = maxSnr >= 4.0 || maxE >= 0.45;
      if (verified) verifiedCount++;
      alignedNotes.push({
        midi: n.midi,
        startSec: Math.round(startSec * 10000) / 10000,
        durationSec: Math.round(durSec * 10000) / 10000,
        velocity: Math.round(n.velocity * 1000) / 1000,
        snrDb: Math.round(maxSnr * 10) / 10,
        verified,
      });
    }
  }

  return {
    file,
    wavPath,
    sampleRate: sr,
    durationSec: Math.round(durationSec * 100) / 100,
    rmsDb: Math.round(rmsDb * 10) / 10,
    totalMidiNotes: rawNotes.length,
    alignedNotesCount: alignedNotes.length,
    verifiedNotesCount: verifiedCount,
    verifiedPct: Math.round((verifiedCount / Math.max(1, alignedNotes.length)) * 1000) / 10,
    avgCompressionRatio: Math.round((ratioSum / Math.max(1, ratioCnt)) * 1000) / 1000,
    notes: alignedNotes,
  };
}

function main() {
  const dir = '/tmp/piano-samples';
  const files = [
    'piano-remora-dual-session-1798565888.wav',
    'piano-remora-dual-session-1798604323.wav',
    'piano-remora-dual-session-1798604673.wav',
    'piano-remora-dual-session-1798604974.wav',
    'piano-remora-dual-session-1798605258.wav',
  ];

  const results: AlignedSession[] = [];
  for (const f of files) {
    const p = path.join(dir, f);
    if (!fs.existsSync(p)) continue;
    const t0 = performance.now();
    const res = alignSession(f, p);
    const ms = Math.round(performance.now() - t0);
    results.push(res);
    const lastT = res.notes.length > 0 ? res.notes[res.notes.length - 1].startSec : 0;
    console.log(
      `${f} (${res.durationSec}s, ${res.rmsDb}dB) | aligned ${res.alignedNotesCount}/${res.totalMidiNotes} notes up to ${lastT.toFixed(1)}s | verified=${res.verifiedNotesCount}/${res.alignedNotesCount} (${res.verifiedPct}%) | ratio=${res.avgCompressionRatio} | ${ms}ms`,
    );
  }

  const outPath = path.join(dir, 'aligned_casio_gt.json');
  fs.writeFileSync(outPath, JSON.stringify(results, null, 2));
  console.log(`\nSaved aligned Casio ground truth -> ${outPath}`);
}

main();
