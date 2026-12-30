/**
 * Zero-dependency Standard MIDI File (SMF Type 0 & Type 1) parser with exact tempo-map
 * and CC64 sustain-pedal extension (MAESTRO v3.0.0 convention), plus 16/24-bit stereo/mono
 * WAV reader for real Steinway & Casio training/evaluation.
 */

import * as fs from 'fs';

export interface ParsedMidiNote {
  midi: number;
  startSec: number;
  durationSec: number;
  velocity: number; // 0..1
}

export function readWavAsMonoFloat32(wavPath: string, maxSeconds?: number): { sr: number; pcm: Float32Array } {
  const buf = fs.readFileSync(wavPath);
  let off = 12;
  let sr = 44100;
  let channels = 1;
  let bitsPerSample = 16;
  let audioFormat = 1;
  let dataOff = 44;
  let dataSz = 0;

  while (off + 8 <= buf.length) {
    const id = buf.toString('ascii', off, off + 4);
    const sz = buf.readUInt32LE(off + 4);
    if (id === 'fmt ') {
      audioFormat = buf.readUInt16LE(off + 8);
      channels = buf.readUInt16LE(off + 10);
      sr = buf.readUInt32LE(off + 12);
      bitsPerSample = buf.readUInt16LE(off + 22);
    } else if (id === 'data') {
      dataOff = off + 8;
      dataSz = Math.min(sz, buf.length - dataOff);
      break;
    }
    off += 8 + sz + (sz & 1);
  }

  const bytesPerSample = bitsPerSample >> 3;
  const frameStride = channels * bytesPerSample;
  let totalFrames = Math.floor(dataSz / Math.max(1, frameStride));
  if (maxSeconds !== undefined) {
    totalFrames = Math.min(totalFrames, Math.floor(maxSeconds * sr));
  }

  const mono = new Float32Array(totalFrames);
  const invCh = 1 / Math.max(1, channels);

  if (audioFormat === 3 && bitsPerSample === 32) {
    for (let i = 0; i < totalFrames; i++) {
      let s = 0;
      const base = dataOff + i * frameStride;
      for (let c = 0; c < channels; c++) s += buf.readFloatLE(base + c * 4);
      mono[i] = s * invCh;
    }
  } else if (bitsPerSample === 16) {
    for (let i = 0; i < totalFrames; i++) {
      let s = 0;
      const base = dataOff + i * frameStride;
      for (let c = 0; c < channels; c++) s += buf.readInt16LE(base + c * 2) / 32768;
      mono[i] = s * invCh;
    }
  } else if (bitsPerSample === 24) {
    for (let i = 0; i < totalFrames; i++) {
      let s = 0;
      const base = dataOff + i * frameStride;
      for (let c = 0; c < channels; c++) {
        const bOff = base + c * 3;
        let v = buf[bOff] | (buf[bOff + 1] << 8) | (buf[bOff + 2] << 16);
        if (v & 0x800000) v |= 0xff000000;
        s += v / 8388608;
      }
      mono[i] = s * invCh;
    }
  } else {
    throw new Error(`Unsupported WAV format=${audioFormat} bits=${bitsPerSample} in ${wavPath}`);
  }

  return { sr, pcm: mono };
}

export function parseMidiFile(midiPath: string, minMidi = 36, maxMidi = 96): ParsedMidiNote[] {
  const buf = fs.readFileSync(midiPath);
  if (buf.toString('ascii', 0, 4) !== 'MThd') {
    throw new Error(`Invalid MIDI header: ${midiPath}`);
  }
  const numTracks = buf.readUInt16BE(10);
  const division = buf.readUInt16BE(12);
  const tpq = division & 0x7fff;

  interface RawEvent {
    tick: number;
    order: number;
    kind: 'tempo' | 'noteOn' | 'noteOff' | 'sustain';
    val1: number;
    val2: number;
  }

  const events: RawEvent[] = [];
  let pos = 8 + buf.readUInt32BE(4);

  for (let tr = 0; tr < numTracks && pos + 8 <= buf.length; tr++) {
    const id = buf.toString('ascii', pos, pos + 4);
    const len = buf.readUInt32BE(pos + 4);
    pos += 8;
    const end = Math.min(buf.length, pos + len);
    if (id !== 'MTrk') {
      pos = end;
      continue;
    }

    let tick = 0;
    let runningStatus = 0;
    let p = pos;
    while (p < end) {
      // Variable-length delta time
      let delta = 0;
      while (p < end) {
        const b = buf[p++];
        delta = (delta << 7) | (b & 0x7f);
        if ((b & 0x80) === 0) break;
      }
      tick += delta;
      if (p >= end) break;

      let status = buf[p];
      if (status < 0x80) {
        status = runningStatus;
      } else {
        p++;
        if (status < 0xf0) runningStatus = status;
      }

      if (status === 0xff) {
        // Meta event
        const metaType = buf[p++];
        let mLen = 0;
        while (p < end) {
          const b = buf[p++];
          mLen = (mLen << 7) | (b & 0x7f);
          if ((b & 0x80) === 0) break;
        }
        if (metaType === 0x51 && mLen === 3 && p + 3 <= end) {
          const tempoUs = (buf[p] << 16) | (buf[p + 1] << 8) | buf[p + 2];
          events.push({ tick, order: 0, kind: 'tempo', val1: tempoUs, val2: 0 });
        }
        p += mLen;
      } else if (status === 0xf0 || status === 0xf7) {
        let sLen = 0;
        while (p < end) {
          const b = buf[p++];
          sLen = (sLen << 7) | (b & 0x7f);
          if ((b & 0x80) === 0) break;
        }
        p += sLen;
      } else {
        const type = status & 0xf0;
        if (type === 0xc0 || type === 0xd0) {
          p += 1;
        } else {
          const d1 = buf[p++] ?? 0;
          const d2 = buf[p++] ?? 0;
          if (type === 0x90) {
            if (d2 > 0) {
              events.push({ tick, order: 3, kind: 'noteOn', val1: d1, val2: d2 });
            } else {
              events.push({ tick, order: 2, kind: 'noteOff', val1: d1, val2: 0 });
            }
          } else if (type === 0x80) {
            events.push({ tick, order: 2, kind: 'noteOff', val1: d1, val2: d2 });
          } else if (type === 0xb0 && d1 === 64) {
            events.push({ tick, order: 1, kind: 'sustain', val1: d2, val2: 0 });
          }
        }
      }
    }
    pos = end;
  }

  events.sort((a, b) => a.tick - b.tick || a.order - b.order);

  // Convert ticks to seconds using exact tempo map and track CC64 sustain extension
  let curTempoUs = 500000;
  let lastTick = 0;
  let curSec = 0;
  let sustainDown = false;

  const heldKeys = new Map<number, { startSec: number; velocity: number }>();
  const sustainedKeys = new Map<number, { startSec: number; velocity: number }>();
  const out: ParsedMidiNote[] = [];

  const finishNote = (midi: number, info: { startSec: number; velocity: number }, endSec: number) => {
    if (midi >= minMidi && midi <= maxMidi) {
      const dur = Math.max(0.04, Math.min(3.5, endSec - info.startSec));
      out.push({ midi, startSec: info.startSec, durationSec: dur, velocity: info.velocity });
    }
  };

  for (const ev of events) {
    const dtTicks = ev.tick - lastTick;
    if (dtTicks > 0) {
      curSec += (dtTicks * (curTempoUs / 1e6)) / tpq;
      lastTick = ev.tick;
    }

    if (ev.kind === 'tempo') {
      curTempoUs = Math.max(10000, ev.val1);
    } else if (ev.kind === 'sustain') {
      const nowDown = ev.val1 >= 64;
      if (sustainDown && !nowDown) {
        for (const [m, info] of sustainedKeys.entries()) {
          finishNote(m, info, curSec);
        }
        sustainedKeys.clear();
      }
      sustainDown = nowDown;
    } else if (ev.kind === 'noteOn') {
      const m = ev.val1;
      const prevHeld = heldKeys.get(m);
      if (prevHeld) {
        finishNote(m, prevHeld, curSec);
        heldKeys.delete(m);
      }
      const prevSus = sustainedKeys.get(m);
      if (prevSus) {
        finishNote(m, prevSus, curSec);
        sustainedKeys.delete(m);
      }
      heldKeys.set(m, { startSec: curSec, velocity: ev.val2 / 127 });
    } else if (ev.kind === 'noteOff') {
      const m = ev.val1;
      const prevHeld = heldKeys.get(m);
      if (prevHeld) {
        heldKeys.delete(m);
        if (sustainDown) {
          sustainedKeys.set(m, prevHeld);
        } else {
          finishNote(m, prevHeld, curSec);
        }
      }
    }
  }

  for (const [m, info] of heldKeys.entries()) finishNote(m, info, curSec + 0.25);
  for (const [m, info] of sustainedKeys.entries()) finishNote(m, info, curSec + 0.25);

  out.sort((a, b) => a.startSec - b.startSec || a.midi - b.midi);
  return out;
}
