/**
 * Extracts real-world acoustic piano training & validation features for Tier 2:
 *   1. Real concert Steinway grand pianos from MAESTRO v3.0.0 (/tmp/maestro-3h/subset_manifest.json)
 *      with room-stand EQ/reverb, quiet (-10..-18 dB) + pink noise, and piano+speech augmentations.
 *   2. Viterbi-aligned real Casio iPad sessions (STRICTLY TRAIN SPLIT ONLY: 1798604323 + 1798604673;
 *      1798604974, 1798605258, and 1798565888 24..33.5s are 100% HELD OUT for evaluation!).
 *
 * Streams exact production LogFreqCqtAnalyzer + extractNeuralFeaturesInto [61 x 28] float32 tensors
 * directly to /tmp/piano-tier2-dataset/ (paired with /tmp/piano-tier1-dataset/ during PyTorch training).
 */

import * as fs from 'fs';
import * as path from 'path';
import { CQT_NUM_BINS, LogFreqCqtAnalyzer } from '../src/audio/dsp/logFreqCqt';
import {
  buildNeuralBinTables,
  createNeuralFeatureBuffers,
  extractNeuralFeaturesInto,
  TIER1_IN_DIM,
  TIER1_MIN_MIDI,
  TIER1_NUM_PITCHES,
} from '../src/audio/dsp/neuralFeatures';
import { parseMidiFile, ParsedMidiNote, readWavAsMonoFloat32 } from './midiParser';

const HOP = 768; // 16.0 ms @ 48 kHz, 17.4 ms @ 44.1 kHz (matches live iOS/Android hop)

class Rng {
  private s: number;
  constructor(seed: number) {
    this.s = seed >>> 0;
  }
  next(): number {
    this.s = (Math.imul(1664525, this.s) + 1013904223) >>> 0;
    return this.s / 4294967296;
  }
  range(lo: number, hi: number): number {
    return lo + (hi - lo) * this.next();
  }
  int(lo: number, hi: number): number {
    return lo + Math.floor(this.next() * (hi - lo + 1));
  }
}

function addPinkNoise(dst: Float32Array, rms: number, rng: Rng): void {
  let b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0;
  const tmp = new Float32Array(dst.length);
  let sumSq = 0;
  for (let i = 0; i < dst.length; i++) {
    const w = rng.next() * 2 - 1;
    b0 = 0.99886 * b0 + w * 0.0555179;
    b1 = 0.99332 * b1 + w * 0.0750759;
    b2 = 0.96900 * b2 + w * 0.1538520;
    b3 = 0.86650 * b3 + w * 0.3104856;
    b4 = 0.55000 * b4 + w * 0.5329522;
    b5 = -0.7616 * b5 - w * 0.0168980;
    const v = b0 + b1 + b2 + b3 + b4 + b5 + b6 + w * 0.5362;
    b6 = w * 0.115926;
    tmp[i] = v;
    sumSq += v * v;
  }
  const sc = sumSq > 1e-12 ? rms / Math.sqrt(sumSq / dst.length) : 0;
  for (let i = 0; i < dst.length; i++) {
    const v = dst[i] + tmp[i] * sc;
    dst[i] = v < -0.99 ? -0.99 : v > 0.99 ? 0.99 : v;
  }
}

/** Synthesizes realistic gliding conversational speech for piano+speech mixing */
function addSyntheticSpeech(dst: Float32Array, sr: number, rng: Rng, gain: number): void {
  const n = dst.length;
  const numTalkers = 1 + (rng.int(0, 1));
  for (let tk = 0; tk < numTalkers; tk++) {
    const baseF0 = tk === 0 ? rng.range(105, 165) : rng.range(185, 255);
    const f1 = rng.range(420, 760);
    const f2 = rng.range(1150, 2100);
    let phase = rng.range(0, Math.PI * 2);
    const syllRate = rng.range(2.6, 4.4);
    const phOff = rng.range(0, 10);
    for (let i = 0; i < n; i++) {
      const t = i / sr;
      const syll = Math.max(0, Math.sin(2 * Math.PI * syllRate * t + phOff));
      if (syll < 0.05) continue;
      const f0 = baseF0 * (1 + 0.22 * Math.sin(2 * Math.PI * 1.3 * t + phOff) + 0.08 * Math.sin(2 * Math.PI * 3.2 * t));
      phase += (2 * Math.PI * f0) / sr;
      let s = 0;
      for (let h = 1; h <= 10; h++) {
        const fh = f0 * h;
        const g1 = 1 / (1 + ((fh - f1) / 140) ** 2);
        const g2 = 0.7 / (1 + ((fh - f2) / 220) ** 2);
        s += ((0.12 + g1 + g2) / Math.pow(h, 0.75)) * Math.sin(h * phase);
      }
      const v = dst[i] + gain * syll * s;
      dst[i] = v < -0.99 ? -0.99 : v > 0.99 ? 0.99 : v;
    }
  }
}

/** Applies mild room stand reflections + spectral tilt (simulating iPad mic on music stand) */
function applyRoomStandAug(
  src: Float32Array,
  sr: number,
  rng: Rng,
  opts: { gainDb: number; noiseDb?: number | null; roomStand?: boolean; addSpeech?: boolean },
): Float32Array {
  const out = new Float32Array(src.length);
  const g = Math.pow(10, opts.gainDb / 20);

  if (opts.roomStand) {
    // 1-pole tilt filter + 2 short room reflections (17 ms, 33 ms)
    const d1 = Math.round(sr * rng.range(0.014, 0.022));
    const d2 = Math.round(sr * rng.range(0.029, 0.044));
    const tilt = rng.range(-0.35, 0.35);
    let prev = 0;
    for (let i = 0; i < src.length; i++) {
      const x = src[i] * g;
      const y = x + tilt * (x - prev);
      prev = x;
      let acc = y;
      if (i >= d1) acc += 0.22 * out[i - d1];
      if (i >= d2) acc += 0.14 * out[i - d2];
      out[i] = acc < -0.99 ? -0.99 : acc > 0.99 ? 0.99 : acc;
    }
  } else {
    for (let i = 0; i < src.length; i++) {
      const v = src[i] * g;
      out[i] = v < -0.99 ? -0.99 : v > 0.99 ? 0.99 : v;
    }
  }

  if (opts.noiseDb !== undefined && opts.noiseDb !== null) {
    addPinkNoise(out, Math.pow(10, opts.noiseDb / 20), rng);
  }
  if (opts.addSpeech) {
    addSyntheticSpeech(out, sr, rng, rng.range(0.05, 0.11));
  }
  return out;
}

interface ClipManifestEntry {
  name: string;
  split: 'train' | 'val';
  category: string;
  numFrames: number;
  offsetFrames: number;
}

function main() {
  const args = process.argv.slice(2);
  const getArg = (flag: string, def: string) => {
    const idx = args.indexOf(flag);
    return idx >= 0 && idx + 1 < args.length ? args[idx + 1] : def;
  };
  const maestroManifestPath = getArg('--maestro', '/tmp/maestro-3h/subset_manifest.json');
  const casioAlignedPath = getArg('--casio', '/tmp/piano-samples/aligned_casio_gt.json');
  const outDir = getArg('--out', '/tmp/piano-tier2-dataset');

  fs.mkdirSync(outDir, { recursive: true });
  const trainFeatFd = fs.openSync(path.join(outDir, 'train_feat.bin'), 'w');
  const trainTargFd = fs.openSync(path.join(outDir, 'train_targ.bin'), 'w');
  const trainSkipFd = fs.openSync(path.join(outDir, 'train_skip.bin'), 'w');
  const valFeatFd = fs.openSync(path.join(outDir, 'val_feat.bin'), 'w');
  const valTargFd = fs.openSync(path.join(outDir, 'val_targ.bin'), 'w');
  const valSkipFd = fs.openSync(path.join(outDir, 'val_skip.bin'), 'w');

  const rng = new Rng(20261231);
  const tables = buildNeuralBinTables();
  const identityGain = new Float32Array(CQT_NUM_BINS).fill(1.0);
  const zeroBias = new Float32Array(CQT_NUM_BINS);
  const zeroSmear = new Float32Array(CQT_NUM_BINS);

  const clips: ClipManifestEntry[] = [];
  let trainFrames = 0;
  let valFrames = 0;

  const writeSegment = (
    name: string,
    split: 'train' | 'val',
    category: string,
    pcm: Float32Array,
    sr: number,
    notes: ParsedMidiNote[],
    opts: { onsetLagSec?: number; skipSpeechLoss?: boolean; hasOverlappingSpeech?: boolean } = {},
  ) => {
    const totalHops = Math.floor((pcm.length - 8192) / HOP);
    if (totalHops < 48) return;

    const cqt = new LogFreqCqtAnalyzer(sr, 440, HOP);
    const bufs = createNeuralFeatureBuffers();
    const ring = new Float32Array(8192);
    let hasPrev = false;

    const featBuf = new Float32Array(totalHops * TIER1_NUM_PITCHES * TIER1_IN_DIM);
    const targBuf = new Uint8Array(totalHops * TIER1_NUM_PITCHES * 3);
    const skipBuf = new Uint8Array(totalHops);

    const lagSec = opts.onsetLagSec ?? 0.016;
    const effNotes = notes.map((n) => ({
      midi: n.midi,
      startSec: n.startSec + lagSec,
      endSec: n.startSec + n.durationSec + lagSec,
    }));

    // Build sorted cursor pointer for O(1) active-note lookup per hop
    let noteCursor = 0;
    const activeNoteIdxs: number[] = [];

    for (let h = 0; h < totalHops; h++) {
      const endSample = 8192 + h * HOP;
      ring.set(pcm.subarray(endSample - 8192, endSample));
      const res = cqt.analyzeBuffer(ring);
      const feat = extractNeuralFeaturesInto(
        res,
        tables,
        bufs,
        identityGain,
        zeroBias,
        zeroSmear,
        zeroSmear,
        hasPrev,
      );
      bufs.prevAdaptedX.set(bufs.adaptedX);
      bufs.prevFastLog.set(bufs.curFastLog);
      hasPrev = true;

      featBuf.set(feat, h * TIER1_NUM_PITCHES * TIER1_IN_DIM);
      skipBuf[h] = opts.skipSpeechLoss ? 1 : 0;

      const tSec = (endSample - 1024) / sr;
      while (noteCursor < effNotes.length && effNotes[noteCursor].startSec - 0.012 <= tSec) {
        activeNoteIdxs.push(noteCursor++);
      }
      // Prune expired notes
      let writeIdx = 0;
      const tOff = h * TIER1_NUM_PITCHES * 3;
      for (let ai = 0; ai < activeNoteIdxs.length; ai++) {
        const idx = activeNoteIdxs[ai];
        const ev = effNotes[idx];
        if (tSec <= ev.endSec + 0.05) {
          activeNoteIdxs[writeIdx++] = idx;
          const p = ev.midi - TIER1_MIN_MIDI;
          if (p >= 0 && p < TIER1_NUM_PITCHES) {
            if (tSec >= ev.startSec - 0.008 && tSec <= ev.endSec) {
              targBuf[tOff + p * 3 + 0] = 1;
            }
            if (tSec >= ev.startSec - 0.008 && tSec <= ev.startSec + 0.044) {
              targBuf[tOff + p * 3 + 1] = 1;
            }
          }
        }
      }
      activeNoteIdxs.length = writeIdx;

      if (opts.hasOverlappingSpeech && res.rmsDb > -52) {
        for (let p = 0; p < TIER1_NUM_PITCHES; p++) {
          if (targBuf[tOff + p * 3 + 0] === 0 && TIER1_MIN_MIDI + p <= 68) {
            const c0 = (TIER1_MIN_MIDI + p - 35) * 3;
            if (c0 >= 0 && c0 < CQT_NUM_BINS && res.snrDb[c0] >= 5.0) {
              targBuf[tOff + p * 3 + 2] = 1;
            }
          }
        }
      }
    }

    const fBuf = Buffer.from(featBuf.buffer, featBuf.byteOffset, featBuf.byteLength);
    const tBuf = Buffer.from(targBuf.buffer, targBuf.byteOffset, targBuf.byteLength);
    const sBuf = Buffer.from(skipBuf.buffer, skipBuf.byteOffset, skipBuf.byteLength);

    if (split === 'train') {
      fs.writeSync(trainFeatFd, fBuf);
      fs.writeSync(trainTargFd, tBuf);
      fs.writeSync(trainSkipFd, sBuf);
      clips.push({ name, split, category, numFrames: totalHops, offsetFrames: trainFrames });
      trainFrames += totalHops;
    } else {
      fs.writeSync(valFeatFd, fBuf);
      fs.writeSync(valTargFd, tBuf);
      fs.writeSync(valSkipFd, sBuf);
      clips.push({ name, split, category, numFrames: totalHops, offsetFrames: valFrames });
      valFrames += totalHops;
    }
  };

  const tStart = performance.now();

  // 1. REAL MAESTRO v3.0.0 STEINWAY GRAND PIANOS
  if (fs.existsSync(maestroManifestPath)) {
    const manifest: Array<{
      id: string;
      split: string;
      year: number;
      composer: string;
      duration: number;
      local_wav: string;
      local_midi: string;
    }> = JSON.parse(fs.readFileSync(maestroManifestPath, 'utf8'));

    const trainTracks = manifest.filter((m) => m.split === 'train');
    const valTracks = manifest.filter((m) => m.split === 'validation');
    console.log(`1/2 Extracting MAESTRO v3.0.0: ${trainTracks.length} train tracks + ${valTracks.length} val tracks...`);

    // Process each train track in 45-second augmented segments for rich room/gain/noise diversity!
    let segCounter = 0;
    for (let ti = 0; ti < trainTracks.length; ti++) {
      const tr = trainTracks[ti];
      const { sr, pcm } = readWavAsMonoFloat32(tr.local_wav);
      const allNotes = parseMidiFile(tr.local_midi, TIER1_MIN_MIDI, TIER1_MIN_MIDI + TIER1_NUM_PITCHES - 1);
      const totalSec = pcm.length / sr;
      const segSec = 45.0;

      for (let s0 = 0; s0 + 8.0 < totalSec; s0 += segSec) {
        const s1 = Math.min(totalSec, s0 + segSec);
        const rawSlice = pcm.subarray(Math.floor(s0 * sr), Math.floor(s1 * sr));
        const segNotes = allNotes
          .filter((n) => n.startSec >= s0 - 0.5 && n.startSec < s1 - 0.1)
          .map((n) => ({
            midi: n.midi,
            startSec: Math.max(0, n.startSec - s0),
            durationSec: Math.min(s1 - Math.max(s0, n.startSec), n.durationSec),
            velocity: n.velocity,
          }));
        if (segNotes.length < 8) continue;

        const mode = segCounter % 10;
        let augPcm = rawSlice;
        let cat = 'maestro_clean';
        let hasSpeech = false;

        if (mode <= 4) {
          // 50%: Natural Steinway (+-4 dB mild gain jitter)
          const gDb = rng.range(-4, 4);
          augPcm = applyRoomStandAug(rawSlice, sr, rng, { gainDb: gDb });
          cat = 'maestro_clean';
        } else if (mode <= 7) {
          // 30%: Quiet room playing (-10 .. -20 dB) + soft pink noise (fixes quiet -34dB Casio!)
          const gDb = rng.range(-20, -10);
          const nDb = rng.range(-54, -44);
          augPcm = applyRoomStandAug(rawSlice, sr, rng, { gainDb: gDb, noiseDb: nDb });
          cat = 'maestro_quiet_noisy';
        } else if (mode === 8) {
          // 10%: Room-stand reflections + mic EQ tilt
          augPcm = applyRoomStandAug(rawSlice, sr, rng, {
            gainDb: rng.range(-8, 2),
            noiseDb: rng.range(-52, -46),
            roomStand: true,
          });
          cat = 'maestro_room';
        } else {
          // 10%: Real Steinway + overlapping talkers
          augPcm = applyRoomStandAug(rawSlice, sr, rng, {
            gainDb: rng.range(-8, 0),
            noiseDb: -48,
            addSpeech: true,
          });
          cat = 'maestro_plus_speech';
          hasSpeech = true;
        }

        writeSegment(`maestro_tr_${tr.id}_s${Math.round(s0)}`, 'train', cat, augPcm, sr, segNotes, {
          onsetLagSec: 0.016,
          skipSpeechLoss: hasSpeech,
          hasOverlappingSpeech: hasSpeech,
        });
        segCounter++;
      }
      if ((ti + 1) % 6 === 0 || ti === trainTracks.length - 1) {
        console.log(
          `  MAESTRO train ${ti + 1}/${trainTracks.length} | trainFrames=${trainFrames.toLocaleString()} (${((performance.now() - tStart) / 1000).toFixed(1)}s)`,
        );
      }
    }

    // MAESTRO Validation tracks: first 90s clean + quiet-noisy check (strictly unseen pianists!)
    for (const tr of valTracks) {
      const maxSec = 90.0;
      const { sr, pcm } = readWavAsMonoFloat32(tr.local_wav, maxSec);
      const allNotes = parseMidiFile(tr.local_midi, TIER1_MIN_MIDI, TIER1_MIN_MIDI + TIER1_NUM_PITCHES - 1)
        .filter((n) => n.startSec >= 0.1 && n.startSec < maxSec - 0.1);
      writeSegment(`maestro_val_${tr.id}`, 'val', 'maestro_val', pcm, sr, allNotes, {
        onsetLagSec: 0.016,
        skipSpeechLoss: false,
      });
    }
    console.log(`  MAESTRO val complete | valFrames=${valFrames.toLocaleString()}`);
  }

  // 2. REAL CASIO HARDWARE SESSIONS (TRAIN SPLIT ONLY — 4974, 5258 & 5888 24..33.5s STRICTLY HELD OUT!)
  if (fs.existsSync(casioAlignedPath)) {
    const casioList: Array<{
      file: string;
      wavPath: string;
      sampleRate: number;
      notes: Array<{ midi: number; startSec: number; durationSec: number; velocity: number }>;
    }> = JSON.parse(fs.readFileSync(casioAlignedPath, 'utf8'));

    const TRAIN_CASIO_SPECS: Array<{ file: string; startS: number; endS: number }> = [
      { file: 'piano-remora-dual-session-1798604323.wav', startS: 0, endS: 180 },
      { file: 'piano-remora-dual-session-1798604673.wav', startS: 0, endS: 180 },
      { file: 'piano-remora-dual-session-1798565888.wav', startS: 5.0, endS: 23.8 },
    ];

    console.log('2/2 Extracting Viterbi-aligned Real Casio train sessions (4323, 4673, 5888 5..23.8s; 4974, 5258 & 5888 24..33.5s strictly held out!)...');
    for (const spec of TRAIN_CASIO_SPECS) {
      const sess = casioList.find((s) => s.file === spec.file);
      if (!sess) continue;
      const { sr, pcm: fullPcm } = readWavAsMonoFloat32(sess.wavPath);
      const s0 = Math.floor(spec.startS * sr);
      const s1 = Math.min(fullPcm.length, Math.floor(spec.endS * sr));
      const pcm = fullPcm.subarray(s0, s1);
      const notes: ParsedMidiNote[] = sess.notes
        .filter((n) => n.startSec >= spec.startS + 0.05 && n.startSec <= spec.endS - 0.05)
        .map((n) => ({
          midi: n.midi,
          startSec: n.startSec - spec.startS,
          durationSec: Math.min(spec.endS - n.startSec, n.durationSec),
          velocity: n.velocity,
        }));
      // Note: alignCasioSessions already aligned startSec to exact acoustic frameTimeSec -> onsetLagSec = 0!
      writeSegment(`casio_${sess.file}_0db`, 'train', 'real_casio_v2', pcm, sr, notes, {
        onsetLagSec: 0.0,
        skipSpeechLoss: true,
      });
      // Quiet -5 dB + soft pink noise (matches quiet -34 dB Casio 5258!)
      writeSegment(
        `casio_${sess.file}_m5db`,
        'train',
        'real_casio_v2',
        applyRoomStandAug(pcm, sr, rng, { gainDb: -5, noiseDb: -50 }),
        sr,
        notes,
        { onsetLagSec: 0.0, skipSpeechLoss: true },
      );
      // Extra-quiet -10 dB + pink noise
      writeSegment(
        `casio_${sess.file}_m10db`,
        'train',
        'real_casio_v2',
        applyRoomStandAug(pcm, sr, rng, { gainDb: -10, noiseDb: -52 }),
        sr,
        notes,
        { onsetLagSec: 0.0, skipSpeechLoss: true },
      );
      // Boosted +6 dB close-mic version (matches closer iPad mic placement like 5888!)
      writeSegment(
        `casio_${sess.file}_p6db`,
        'train',
        'real_casio_v2',
        applyRoomStandAug(pcm, sr, rng, { gainDb: 6 }),
        sr,
        notes,
        { onsetLagSec: 0.0, skipSpeechLoss: true },
      );
      // Casio + overlapping talkers + room reflections
      writeSegment(
        `casio_${sess.file}_speech`,
        'train',
        'real_casio_v2',
        applyRoomStandAug(pcm, sr, rng, { gainDb: 2, noiseDb: -48, roomStand: true, addSpeech: true }),
        sr,
        notes,
        { onsetLagSec: 0.0, skipSpeechLoss: true, hasOverlappingSpeech: true },
      );
      console.log(`  Added ${sess.file} (5 gain/room/speech variants, ${notes.length} aligned notes)`);
    }
  }

  fs.closeSync(trainFeatFd);
  fs.closeSync(trainTargFd);
  fs.closeSync(trainSkipFd);
  fs.closeSync(valFeatFd);
  fs.closeSync(valTargFd);
  fs.closeSync(valSkipFd);

  const manifestOut = {
    numPitches: TIER1_NUM_PITCHES,
    minMidi: TIER1_MIN_MIDI,
    inDim: TIER1_IN_DIM,
    hopSamples: HOP,
    trainFrames,
    valFrames,
    clips,
  };
  fs.writeFileSync(path.join(outDir, 'manifest.json'), JSON.stringify(manifestOut, null, 2));
  console.log(
    `\nDONE in ${((performance.now() - tStart) / 1000).toFixed(1)}s | trainFrames=${trainFrames.toLocaleString()} | valFrames=${valFrames.toLocaleString()} -> ${outDir}`,
  );
}

main();
