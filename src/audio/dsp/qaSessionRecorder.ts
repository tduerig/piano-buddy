import {
  NativeQaClipExportResult,
  getNativeDspBackendInfo,
  getNativePianoDspModule,
} from '../../../modules/piano-dsp';
import { LinearInputAdapterSnapshot, NeuralAdapterTelemetry } from './neuralPolyphonicHead';

export interface QaLoggedEvent {
  tMs: number;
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

/**
 * Encodes mono Int16 PCM into a standard 44-byte-header RIFF PCM16 WAV buffer.
 * Shared across Web fallback and deterministic Jest tests.
 */
export function encodePcm16Wav(samples: Int16Array, sampleRate: number): Uint8Array {
  const numChannels = 1;
  const bitsPerSample = 16;
  const byteRate = sampleRate * numChannels * (bitsPerSample >> 3);
  const blockAlign = numChannels * (bitsPerSample >> 3);
  const dataBytes = samples.length * 2;
  const out = new Uint8Array(44 + dataBytes);
  const view = new DataView(out.buffer);

  // "RIFF"
  out[0] = 0x52; out[1] = 0x49; out[2] = 0x46; out[3] = 0x46;
  view.setUint32(4, 36 + dataBytes, true);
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
  return out;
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
  private readonly maxEvents = 600;
  private sampleRate = 48000;
  private jsRing: Int16Array | null = null;
  private jsRingWrite = 0;
  private jsRingFilled = 0;
  private jsSessionBuf: Int16Array | null = null;
  private jsSessionCount = 0;
  private sessionActive = false;
  private sessionStartWall = 0;

  private events: QaLoggedEvent[] = [];
  private sessionEvents: QaLoggedEvent[] = [];

  public get isSessionRecording(): boolean {
    return this.sessionActive;
  }

  public appendPcm(samples: Float32Array, length: number, sampleRate: number): void {
    const n = Math.min(length, samples.length);
    if (n <= 0) return;
    this.sampleRate = Math.max(8000, Math.round(sampleRate));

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

  public logEvent(ev: Omit<QaLoggedEvent, 'tMs'>): void {
    const now = Date.now();
    const entry: QaLoggedEvent = { ...ev, tMs: now };
    this.events.push(entry);
    if (this.events.length > this.maxEvents) {
      this.events.splice(0, this.events.length - this.maxEvents);
    }
    if (this.sessionActive) {
      this.sessionEvents.push({ ...ev, tMs: now - this.sessionStartWall });
    }
  }

  public startSession(sampleRate: number): void {
    this.sampleRate = Math.max(8000, Math.round(sampleRate));
    this.sessionActive = true;
    this.sessionStartWall = Date.now();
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
    this.jsSessionBuf = new Int16Array(this.sampleRate * 60);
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
      version: '1.17.0',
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
    const wavBytes = encodePcm16Wav(pcm, this.sampleRate);

    return {
      wavPath: null,
      jsonPath: null,
      durationSec,
      sampleCount: pcm.length,
      sampleRate: this.sampleRate,
      metadataJson: JSON.stringify(metadata, null, 2),
      wavBytes,
    };
  }
}
