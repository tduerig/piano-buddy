import {
  NativeQaClipExportResult,
  getNativeDspBackendInfo,
  getNativePianoDspModule,
} from '../../../modules/piano-dsp';
import { LinearInputAdapterSnapshot, NeuralAdapterTelemetry } from './neuralPolyphonicHead';

export interface QaLoggedEvent {
  tMs: number;
  /** Sample-clock timestamp in ms relative to session WAV start (zero drift even across OS stalls) */
  audioMs?: number;
  source: 'midi' | 'dsp' | 'expected';
  type: 'noteOn' | 'noteOff' | 'expectedSet';
  midi?: number;
  midis?: number[];
  velocity?: number;
  confidence?: number;
}

export interface QaBundleMetadata {
  version: string;
  exportedAtIso: string;
  mode: 'rolling_clip' | 'dual_session';
  sampleRate: number;
  durationSec: number;
  backend: ReturnType<typeof getNativeDspBackendInfo>;
  neuralTelemetry: NeuralAdapterTelemetry | null;
  adapterSnapshot: LinearInputAdapterSnapshot | null;
  songTitle?: string;
  events: QaLoggedEvent[];
}

export interface QaClipExportOutcome {
  wavPath: string | null;
  jsonPath: string | null;
  durationSec: number;
  sampleCount: number;
  sampleRate: number;
  metadataJson: string;
  /** Populated on JS/Web/Jest when native file export isn't present */
  wavBytes?: Uint8Array;
}

function utf8Encode(str: string): Uint8Array {
  if (typeof TextEncoder !== 'undefined') {
    return new TextEncoder().encode(str);
  }
  const bytes: number[] = [];
  for (let i = 0; i < str.length; i++) {
    let cp = str.charCodeAt(i);
    if (cp >= 0xd800 && cp <= 0xdbff && i + 1 < str.length) {
      const next = str.charCodeAt(++i);
      cp = 0x10000 + ((cp - 0xd800) << 10) + (next - 0xdc00);
    }
    if (cp < 0x80) bytes.push(cp);
    else if (cp < 0x800) bytes.push(0xc0 | (cp >> 6), 0x80 | (cp & 0x3f));
    else if (cp < 0x10000) bytes.push(0xe0 | (cp >> 12), 0x80 | ((cp >> 6) & 0x3f), 0x80 | (cp & 0x3f));
    else {
      bytes.push(
        0xf0 | (cp >> 18),
        0x80 | ((cp >> 12) & 0x3f),
        0x80 | ((cp >> 6) & 0x3f),
        0x80 | (cp & 0x3f),
      );
    }
  }
  return new Uint8Array(bytes);
}

function utf8Decode(bytes: Uint8Array): string {
  if (typeof TextDecoder !== 'undefined') {
    return new TextDecoder('utf-8').decode(bytes);
  }
  let out = '';
  for (let i = 0; i < bytes.length; ) {
    const b0 = bytes[i++];
    if (b0 < 0x80) out += String.fromCharCode(b0);
    else if ((b0 & 0xe0) === 0xc0 && i < bytes.length) {
      out += String.fromCharCode(((b0 & 0x1f) << 6) | (bytes[i++] & 0x3f));
    } else if ((b0 & 0xf0) === 0xe0 && i + 1 < bytes.length) {
      out += String.fromCharCode(((b0 & 0x0f) << 12) | ((bytes[i++] & 0x3f) << 6) | (bytes[i++] & 0x3f));
    } else if (i + 2 < bytes.length) {
      const cp =
        ((b0 & 0x07) << 18) |
        ((bytes[i++] & 0x3f) << 12) |
        ((bytes[i++] & 0x3f) << 6) |
        (bytes[i++] & 0x3f);
      const adj = cp - 0x10000;
      out += String.fromCharCode(0xd800 + (adj >> 10), 0xdc00 + (adj & 0x3ff));
    }
  }
  return out;
}

/**
 * Encodes mono Int16 PCM into a standard RIFF PCM16 WAV buffer.
 * When `metadataJson` is supplied, appends a spec-compliant RIFF `JDAT` chunk
 * after the audio `data` chunk so the `.wav` is 100% self-contained with MIDI + DSP ground truth.
 */
export function encodePcm16Wav(
  samples: Int16Array,
  sampleRate: number,
  metadataJson?: string,
): Uint8Array {
  const numChannels = 1;
  const bitsPerSample = 16;
  const byteRate = sampleRate * numChannels * (bitsPerSample >> 3);
  const blockAlign = numChannels * (bitsPerSample >> 3);
  const dataBytes = samples.length * 2;
  const metaBytes = metadataJson && metadataJson.length > 0 ? utf8Encode(metadataJson) : null;
  const metaPad = metaBytes ? metaBytes.length & 1 : 0;
  const metaChunkBytes = metaBytes ? 8 + metaBytes.length + metaPad : 0;
  const out = new Uint8Array(44 + dataBytes + metaChunkBytes);
  const view = new DataView(out.buffer);

  // "RIFF"
  out[0] = 0x52; out[1] = 0x49; out[2] = 0x46; out[3] = 0x46;
  view.setUint32(4, 36 + dataBytes + metaChunkBytes, true);
  // "WAVE"
  out[8] = 0x57; out[9] = 0x41; out[10] = 0x56; out[11] = 0x45;
  // "fmt "
  out[12] = 0x66; out[13] = 0x6d; out[14] = 0x74; out[15] = 0x20;
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, byteRate, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, bitsPerSample, true);
  // "data"
  out[36] = 0x64; out[37] = 0x61; out[38] = 0x74; out[39] = 0x61;
  view.setUint32(40, dataBytes, true);

  let offset = 44;
  for (let i = 0; i < samples.length; i++) {
    view.setInt16(offset, samples[i], true);
    offset += 2;
  }

  if (metaBytes) {
    // "JDAT" custom RIFF chunk containing UTF-8 QaBundleMetadata JSON
    out[offset] = 0x4a; out[offset + 1] = 0x44; out[offset + 2] = 0x41; out[offset + 3] = 0x54;
    view.setUint32(offset + 4, metaBytes.length, true);
    out.set(metaBytes, offset + 8);
    if (metaPad) out[offset + 8 + metaBytes.length] = 0;
  }
  return out;
}

/**
 * Extracts embedded Piano Remora `JDAT` JSON metadata from any self-contained `.wav` buffer.
 * Returns `null` if the WAV does not contain a `JDAT` chunk or if JSON parsing fails.
 */
export function extractEmbeddedWavMetadata(wavBytes: Uint8Array): QaBundleMetadata | null {
  if (wavBytes.length < 12) return null;
  if (
    wavBytes[0] !== 0x52 || wavBytes[1] !== 0x49 || wavBytes[2] !== 0x46 || wavBytes[3] !== 0x46 ||
    wavBytes[8] !== 0x57 || wavBytes[9] !== 0x41 || wavBytes[10] !== 0x56 || wavBytes[11] !== 0x45
  ) {
    return null;
  }
  const view = new DataView(wavBytes.buffer, wavBytes.byteOffset, wavBytes.byteLength);
  let pos = 12;
  while (pos + 8 <= wavBytes.length) {
    const id0 = wavBytes[pos];
    const id1 = wavBytes[pos + 1];
    const id2 = wavBytes[pos + 2];
    const id3 = wavBytes[pos + 3];
    const chunkSize = view.getUint32(pos + 4, true);
    const payloadStart = pos + 8;
    const payloadEnd = payloadStart + chunkSize;
    if (payloadEnd > wavBytes.length) break;

    // "JDAT"
    if (id0 === 0x4a && id1 === 0x44 && id2 === 0x41 && id3 === 0x54) {
      try {
        const jsonStr = utf8Decode(wavBytes.subarray(payloadStart, payloadEnd));
        return JSON.parse(jsonStr) as QaBundleMetadata;
      } catch {
        return null;
      }
    }
    pos = payloadEnd + (chunkSize & 1);
  }
  return null;
}

/**
 * Cable-Ready QA Ring Buffer & Synchronized Dual MIDI+WAV Session Recorder.
 *
 * - On iOS/Android: delegates PCM buffering & WAV encoding natively to PianoDspModule (zero JS heap!).
 * - On Web/Jest: maintains an exact JS Int16 circular buffer + RIFF WAV encoder.
 * - Keeps a synchronized circular journal of ground-truth USB-MIDI events, DSP note events,
 *   and expected score pitches so any 12-second bug clip or 60-second Dual Session becomes
 *   an instant ground-truth regression test!
 */
export class QaSessionRecorder {
  private readonly maxRingSeconds = 15;
  private readonly maxSessionSeconds = 180;
  private readonly maxEvents = 600;
  private sampleRate = 48000;
  private jsRing: Int16Array | null = null;
  private jsRingWrite = 0;
  private jsRingFilled = 0;
  private jsSessionBuf: Int16Array | null = null;
  private jsSessionCount = 0;
  private sessionActive = false;
  private sessionStartWall = 0;
  private sessionSamplesRecorded = 0;
  private sessionMaxSamples = 48000 * 180;

  private events: QaLoggedEvent[] = [];
  private sessionEvents: QaLoggedEvent[] = [];

  public get isSessionRecording(): boolean {
    return this.sessionActive;
  }

  public get sessionAudioMs(): number {
    return Math.round((this.sessionSamplesRecorded / Math.max(8000, this.sampleRate)) * 1000);
  }

  public appendPcm(samples: Float32Array, length: number, sampleRate: number): void {
    const n = Math.min(length, samples.length);
    if (n <= 0) return;
    this.sampleRate = Math.max(8000, Math.round(sampleRate));
    if (this.sessionActive && this.sessionSamplesRecorded < this.sessionMaxSamples) {
      this.sessionSamplesRecorded = Math.min(
        this.sessionMaxSamples,
        this.sessionSamplesRecorded + n,
      );
    }

    const native = getNativePianoDspModule();
    if (native) {
      try {
        native.appendQaPcm(samples, n, this.sampleRate);
        return;
      } catch {
        // fallback to JS buffer
      }
    }

    const cap = this.sampleRate * this.maxRingSeconds;
    if (!this.jsRing || this.jsRing.length !== cap) {
      this.jsRing = new Int16Array(cap);
      this.jsRingWrite = 0;
      this.jsRingFilled = 0;
    }
    const ring = this.jsRing;
    for (let i = 0; i < n; i++) {
      const s = samples[i];
      const clamped = s < -1 ? -1 : s > 1 ? 1 : s;
      const s16 = (clamped * 32767) | 0;
      ring[this.jsRingWrite] = s16;
      this.jsRingWrite = (this.jsRingWrite + 1) % cap;
      if (this.jsRingFilled < cap) this.jsRingFilled++;
      if (this.sessionActive && this.jsSessionBuf && this.jsSessionCount < this.jsSessionBuf.length) {
        this.jsSessionBuf[this.jsSessionCount++] = s16;
      }
    }
  }

  public logEvent(ev: Omit<QaLoggedEvent, 'tMs' | 'audioMs'>): void {
    const now = Date.now();
    const entry: QaLoggedEvent = { ...ev, tMs: now };
    this.events.push(entry);
    if (this.events.length > this.maxEvents) {
      this.events.splice(0, this.events.length - this.maxEvents);
    }
    if (this.sessionActive && this.sessionSamplesRecorded < this.sessionMaxSamples) {
      this.sessionEvents.push({
        ...ev,
        tMs: now - this.sessionStartWall,
        audioMs: this.sessionAudioMs,
      });
    }
  }

  public startSession(sampleRate: number): void {
    this.sampleRate = Math.max(8000, Math.round(sampleRate));
    this.sessionActive = true;
    this.sessionStartWall = Date.now();
    this.sessionSamplesRecorded = 0;
    this.sessionMaxSamples = this.sampleRate * this.maxSessionSeconds;
    this.sessionEvents = [];

    const native = getNativePianoDspModule();
    if (native) {
      try {
        native.startQaSessionRecording(this.sampleRate);
        return;
      } catch {
        // fallback to JS
      }
    }
    this.jsSessionBuf = new Int16Array(this.sessionMaxSamples);
    this.jsSessionCount = 0;
  }

  public stopSession(): void {
    this.sessionActive = false;
    const native = getNativePianoDspModule();
    if (native) {
      try {
        native.stopQaSessionRecording();
      } catch {
        // ignore
      }
    }
  }

  public async exportClip(options: {
    seconds?: number;
    useSessionBuffer?: boolean;
    songTitle?: string;
    neuralTelemetry?: NeuralAdapterTelemetry | null;
    adapterSnapshot?: LinearInputAdapterSnapshot | null;
  }): Promise<QaClipExportOutcome> {
    const useSession = Boolean(options.useSessionBuffer);
    const seconds = Math.max(2, Math.min(15, options.seconds ?? 12));
    const now = Date.now();

    const filteredEvents = useSession
      ? this.sessionEvents.slice()
      : this.events
          .filter((e) => now - e.tMs <= seconds * 1000 + 500)
          .map((e) => ({ ...e, tMs: Math.max(0, e.tMs - (now - seconds * 1000)) }));

    const metadata: QaBundleMetadata = {
      version: '1.22.0',
      exportedAtIso: new Date(now).toISOString(),
      mode: useSession ? 'dual_session' : 'rolling_clip',
      sampleRate: this.sampleRate,
      durationSec: seconds,
      backend: getNativeDspBackendInfo(),
      neuralTelemetry: options.neuralTelemetry ?? null,
      adapterSnapshot: options.adapterSnapshot ?? null,
      songTitle: options.songTitle,
      events: filteredEvents,
    };

    const native = getNativePianoDspModule();
    if (native) {
      try {
        const res: NativeQaClipExportResult = await native.exportQaClip(
          seconds,
          JSON.stringify(metadata, null, 2),
          useSession,
        );
        this.sessionActive = false;
        metadata.durationSec = res.durationSec;
        return {
          wavPath: res.wavPath,
          jsonPath: res.jsonPath,
          durationSec: res.durationSec,
          sampleCount: res.sampleCount,
          sampleRate: res.sampleRate,
          metadataJson: JSON.stringify(metadata, null, 2),
        };
      } catch {
        // fallback to JS encoding
      }
    }

    // Pure JS fallback (Web & Jest tests)
    let pcm: Int16Array;
    if (useSession && this.jsSessionBuf && this.jsSessionCount > 0) {
      pcm = this.jsSessionBuf.slice(0, this.jsSessionCount);
      this.sessionActive = false;
    } else if (this.jsRing && this.jsRingFilled > 0) {
      const req = Math.min(this.jsRingFilled, Math.round(seconds * this.sampleRate));
      pcm = new Int16Array(req);
      const cap = this.jsRing.length;
      let r = (this.jsRingWrite - req + cap) % cap;
      for (let i = 0; i < req; i++) {
        pcm[i] = this.jsRing[r];
        r = (r + 1) % cap;
      }
    } else {
      pcm = new Int16Array(0);
    }

    const durationSec = pcm.length / Math.max(1, this.sampleRate);
    metadata.durationSec = durationSec;
    const metadataJson = JSON.stringify(metadata, null, 2);
    const wavBytes = encodePcm16Wav(pcm, this.sampleRate, metadataJson);

    return {
      wavPath: null,
      jsonPath: null,
      durationSec,
      sampleCount: pcm.length,
      sampleRate: this.sampleRate,
      metadataJson,
      wavBytes,
    };
  }
}
