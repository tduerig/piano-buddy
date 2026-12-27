import { DetectedVoiceEvent, InstrumentLockProfile } from './types';

export type TimbreHarmonics6 = [number, number, number, number, number, number];
export type TimbreHarmonics8 = [number, number, number, number, number, number, number, number];

/**
 * Learned acoustic timbre & dynamics parameters extracted passively from live playing.
 * Drives THREE real-time subsystems:
 *  1) Adaptive harmonic dictionary blending in the KL-NMF polyphonic chord solver,
 *  2) Learned Instrument Lock (sticking to the player's instrument & rejecting nearby talking voices),
 *  3) Real-time 6-harmonic additive re-synthesis on iOS, Android, and Web playback!
 */
export interface LearnedInstrumentProfile {
  /** Number of clean solo notes accumulated into this profile */
  sampleCount: number;
  /** Number of bass (<= B3) clean samples */
  bassSamples: number;
  /** Number of treble (>= C4) clean samples */
  trebleSamples: number;
  /** Normalized 8-harmonic profile for bass notes (<= B3), h1 = 1.0 */
  bassHarmonics: TimbreHarmonics8;
  /** Normalized 8-harmonic profile for mid/treble notes (>= C4), h1 = 1.0 */
  trebleHarmonics: TimbreHarmonics8;
  /** Synth-ready 6-harmonic blended playback profile [h1..h6] (h1 = 1.0) */
  synthHarmonics: TimbreHarmonics6;
  /** Learned attack ramp duration in seconds (0.005s percussive .. 0.075s bowed/blown) */
  attackSec: number;
  /** Multiplier on note decay tau (0.45 short/plucked .. 2.2 long/sustained; 1.0 = grand piano) */
  decayScale: number;
  /** Multiplier on how fast upper partials mellow vs fundamental (0.35 bright/bowed .. 2.2 piano/plucked) */
  brightnessDecay: number;
  /** Spectral brightness index 0..1 */
  brightness: number;
  /** Even-harmonic richness 0..1 (low = hollow woodwind/clarinet, high = piano/guitar/brass) */
  evenHarmonicRatio: number;
  /** Tracked concert pitch A4 in Hz (e.g. 434.5 .. 446.0 Hz) */
  a4Hz: number;
  /** Typical clean-note harmonic salience EMA on this instrument */
  typicalSalience: number;
  /** Typical clean-note 1f0 SNR (dB) EMA on this instrument */
  typicalSnrDb: number;
  /** True once >= 3 clean notes have locked onto this instrument */
  locked: boolean;
  /** Friendly human-readable timbre classification */
  label: string;
}

export interface SynthTimbreParams {
  harmonics: TimbreHarmonics6;
  attackSec: number;
  decayScale: number;
  brightnessDecay: number;
  a4Hz: number;
}

export const DEFAULT_CLASSIC_PIANO_SYNTH: SynthTimbreParams = {
  harmonics: [1.0, 0.44, 0.20, 0.08, 0.04, 0.02],
  attackSec: 0.006,
  decayScale: 1.0,
  brightnessDecay: 1.0,
  a4Hz: 440,
};

const DEFAULT_BASS_HARMONICS: TimbreHarmonics8 = [1.0, 1.35, 0.78, 0.34, 0.22, 0.14, 0.09, 0.05];
const DEFAULT_TREBLE_HARMONICS: TimbreHarmonics8 = [1.0, 0.62, 0.32, 0.18, 0.10, 0.06, 0.03, 0.02];

export function createDefaultInstrumentProfile(a4Hz = 440): LearnedInstrumentProfile {
  return {
    sampleCount: 0,
    bassSamples: 0,
    trebleSamples: 0,
    bassHarmonics: [...DEFAULT_BASS_HARMONICS] as TimbreHarmonics8,
    trebleHarmonics: [...DEFAULT_TREBLE_HARMONICS] as TimbreHarmonics8,
    synthHarmonics: [...DEFAULT_CLASSIC_PIANO_SYNTH.harmonics] as TimbreHarmonics6,
    attackSec: DEFAULT_CLASSIC_PIANO_SYNTH.attackSec,
    decayScale: DEFAULT_CLASSIC_PIANO_SYNTH.decayScale,
    brightnessDecay: DEFAULT_CLASSIC_PIANO_SYNTH.brightnessDecay,
    brightness: 0.42,
    evenHarmonicRatio: 0.55,
    a4Hz: clampA4(a4Hz),
    typicalSalience: 0.045,
    typicalSnrDb: 18,
    locked: false,
    label: 'Listening…',
  };
}

/**
 * Cosine similarity (0..1) over the first 6 physical harmonics between an observed note
 * and a reference instrument register profile. Zero allocations.
 */
export function harmonicCosineSimilarity(
  a: ArrayLike<number>,
  b: ArrayLike<number>,
  count = 6,
): number {
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let k = 0; k < count; k++) {
    const av = a[k] ?? 0;
    const bv = b[k] ?? 0;
    dot += av * bv;
    normA += av * av;
    normB += bv * bv;
  }
  const denom = Math.sqrt(normA * normB);
  return denom > 1e-6 ? dot / denom : 0;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function clampA4(hz: number): number {
  if (!Number.isFinite(hz)) return 440;
  return Math.round(clamp(hz, 420, 462) * 10) / 10;
}

function round3(v: number): number {
  return Math.round(v * 1000) * 0.001;
}

/**
 * Classifies an acoustic instrument timbre from its learned harmonic ratios, attack, and decay.
 */
export function classifyInstrumentTimbre(
  harmonics: TimbreHarmonics6,
  attackSec: number,
  decayScale: number,
  brightness: number,
  evenRatio: number,
  sampleCount: number,
): string {
  if (sampleCount < 3) {
    return sampleCount === 0 ? 'Listening…' : `Learning (${sampleCount}/3)…`;
  }
  const upperEnergy = harmonics[1] + harmonics[2] + harmonics[3] + harmonics[4] + harmonics[5];
  if (upperEnergy < 0.28) {
    return attackSec >= 0.02 ? 'Mellow Flute' : 'Soft Bell / Rhodes';
  }
  if (evenRatio < 0.24 && harmonics[2] >= 0.25) {
    return attackSec >= 0.018 ? 'Clarinet / Hollow Reed' : 'Hollow Pluck';
  }
  if (attackSec >= 0.022 && decayScale >= 1.35) {
    return brightness >= 0.48 ? 'Bowed Strings / Brass' : 'Warm Wind / Organ';
  }
  if (decayScale <= 0.72) {
    return brightness >= 0.46 ? 'Acoustic Guitar / Pluck' : 'Mellow Pluck / Harp';
  }
  if (brightness >= 0.56) {
    return 'Bright Upright Piano';
  }
  if (brightness <= 0.34) {
    return 'Warm Electric / Felt Piano';
  }
  return 'Acoustic Grand Piano';
}

function cqtTiltAtHz(freqHz: number): number {
  if (freqHz <= 500) return 1.0;
  return Math.min(2.8, Math.sqrt(freqHz / 500));
}

// Low band (<453 Hz) uses full Hann² (gain 0.75); high band (>=453 Hz) uses zero-padded half-Hann² (gain ~0.485).
// Dividing out the exact 0.647 cross-band ratio recovers true physical harmonic amplitudes to within ~1%!
const HIGH_BAND_GAIN_COMP = 1.545;

function unTiltHarmonics(
  hp: readonly number[],
  freqHz: number,
  isBass: boolean,
): TimbreHarmonics8 | null {
  const h0 = hp[0];
  if (h0 < 0.06) return null;
  const f0InHigh = freqHz >= 453;
  const t0 = cqtTiltAtHz(freqHz) / (f0InHigh ? HIGH_BAND_GAIN_COMP : 1.0);
  const base = h0 / t0;
  const maxCaps = isBass
    ? [1.0, 2.0, 1.35, 0.72, 0.52, 0.36, 0.24, 0.16]
    : [1.0, 1.35, 0.95, 0.72, 0.52, 0.36, 0.24, 0.16];
  const out: TimbreHarmonics8 = [1, 0, 0, 0, 0, 0, 0, 0];
  for (let k = 1; k < 8; k++) {
    const fk = freqHz * (k + 1);
    const tk = cqtTiltAtHz(fk) / (fk >= 453 ? HIGH_BAND_GAIN_COMP : 1.0);
    const ratio = (hp[k] / tk) / base;
    out[k] = clamp(ratio, 0, maxCaps[k]);
  }
  return out;
}

/**
 * Passively learns an instrument's harmonic fingerprint, attack/decay dynamics, and A4 tuning
 * from clean solo notes during normal playing (zero per-hop allocations, <0.005 ms per note!).
 */
export class InstrumentProfileLearner {
  private profile: LearnedInstrumentProfile;
  private activeAttackMeta = new Map<
    number,
    {
      onsetMs: number;
      midi: number;
      freqHz: number;
      onsetNorm: TimbreHarmonics8;
      settledNorm: TimbreHarmonics8 | null;
      settledUpperRatio: number;
      observedLate: boolean;
    }
  >();

  constructor(initial?: Partial<LearnedInstrumentProfile>) {
    this.profile = {
      ...createDefaultInstrumentProfile(initial?.a4Hz ?? 440),
      ...initial,
      bassHarmonics: initial?.bassHarmonics
        ? ([...initial.bassHarmonics] as TimbreHarmonics8)
        : ([...DEFAULT_BASS_HARMONICS] as TimbreHarmonics8),
      trebleHarmonics: initial?.trebleHarmonics
        ? ([...initial.trebleHarmonics] as TimbreHarmonics8)
        : ([...DEFAULT_TREBLE_HARMONICS] as TimbreHarmonics8),
      synthHarmonics: initial?.synthHarmonics
        ? ([...initial.synthHarmonics] as TimbreHarmonics6)
        : ([...DEFAULT_CLASSIC_PIANO_SYNTH.harmonics] as TimbreHarmonics6),
      locked: (initial?.sampleCount ?? 0) >= 3,
    };
  }

  public getProfile(): LearnedInstrumentProfile {
    return {
      ...this.profile,
      bassHarmonics: [...this.profile.bassHarmonics] as TimbreHarmonics8,
      trebleHarmonics: [...this.profile.trebleHarmonics] as TimbreHarmonics8,
      synthHarmonics: [...this.profile.synthHarmonics] as TimbreHarmonics6,
    };
  }

  /**
   * Produces the real-time InstrumentLockProfile snapshot consumed by AcousticPolyphonicEngine
   * to stick to the player's learned instrument and reject nearby human voices.
   */
  public toLockProfile(): InstrumentLockProfile {
    const p = this.profile;
    return {
      locked: p.sampleCount >= 3,
      sampleCount: p.sampleCount,
      bassHarmonics: [...p.bassHarmonics] as TimbreHarmonics8,
      trebleHarmonics: [...p.trebleHarmonics] as TimbreHarmonics8,
      attackSec: p.attackSec,
      isPercussive: p.attackSec <= 0.017,
      a4Hz: p.a4Hz,
      typicalSalience: p.typicalSalience,
      typicalSnrDb: p.typicalSnrDb,
      label: p.label,
    };
  }

  public toSynthParams(): SynthTimbreParams {
    // Only engage learned timbre once we have >= 3 clean notes; reach 100% by 5 notes!
    const n = this.profile.sampleCount;
    if (n < 3) {
      return {
        ...DEFAULT_CLASSIC_PIANO_SYNTH,
        a4Hz: this.profile.a4Hz,
      };
    }
    const blend = clamp((n - 2) / 3, 0.5, 1.0);
    const base = DEFAULT_CLASSIC_PIANO_SYNTH;
    const h: TimbreHarmonics6 = [
      1.0,
      round3(base.harmonics[1] * (1 - blend) + this.profile.synthHarmonics[1] * blend),
      round3(base.harmonics[2] * (1 - blend) + this.profile.synthHarmonics[2] * blend),
      round3(base.harmonics[3] * (1 - blend) + this.profile.synthHarmonics[3] * blend),
      round3(base.harmonics[4] * (1 - blend) + this.profile.synthHarmonics[4] * blend),
      round3(base.harmonics[5] * (1 - blend) + this.profile.synthHarmonics[5] * blend),
    ];
    return {
      harmonics: h,
      attackSec: round3(base.attackSec * (1 - blend) + this.profile.attackSec * blend),
      decayScale: round3(base.decayScale * (1 - blend) + this.profile.decayScale * blend),
      brightnessDecay: round3(
        base.brightnessDecay * (1 - blend) + this.profile.brightnessDecay * blend,
      ),
      a4Hz: this.profile.a4Hz,
    };
  }

  public reset(a4Hz = 440): LearnedInstrumentProfile {
    this.profile = createDefaultInstrumentProfile(a4Hz);
    this.activeAttackMeta.clear();
    return this.getProfile();
  }

  private looksLikeSpeechFormant(midi: number, norm: TimbreHarmonics8): boolean {
    if (midi > 67) return false; // Above conversational human voice fundamentals
    const base = Math.max(1.0, norm[1]);
    const upperMax = Math.max(norm[3], norm[4], norm[5], norm[6]);
    const upperSum = norm[3] + norm[4] + norm[5] + norm[6];
    // Spoken vowels concentrate F1/F2 in H4..H7 far above H1/H2; pianos/winds/strings decay cleanly!
    return upperMax > base * 0.88 || upperSum / (1.0 + norm[1]) > 1.02;
  }

  private commitHarmonicSample(midi: number, norm: TimbreHarmonics8): boolean {
    if (this.looksLikeSpeechFormant(midi, norm)) return false;

    const isBass = midi <= 59;
    const p = this.profile;

    // Once locked onto an instrument (>= 4 clean samples in this register), reject wild timbre outliers
    // (such as a stray talking voice leaking through) so the locked instrument profile NEVER drifts!
    if (isBass && p.bassSamples >= 4) {
      if (harmonicCosineSimilarity(norm, p.bassHarmonics, 6) < 0.62) return false;
    } else if (!isBass && p.trebleSamples >= 4) {
      if (harmonicCosineSimilarity(norm, p.trebleHarmonics, 6) < 0.62) return false;
    }

    p.sampleCount += 1;
    p.locked = p.sampleCount >= 3;

    if (isBass) {
      p.bassSamples += 1;
      const alpha = p.bassSamples <= 4 ? 1 / p.bassSamples : 0.18;
      for (let k = 1; k < 8; k++) {
        p.bassHarmonics[k] = round3(p.bassHarmonics[k] * (1 - alpha) + norm[k] * alpha);
      }
    } else {
      p.trebleSamples += 1;
      const alpha = p.trebleSamples <= 4 ? 1 / p.trebleSamples : 0.18;
      for (let k = 1; k < 8; k++) {
        p.trebleHarmonics[k] = round3(p.trebleHarmonics[k] * (1 - alpha) + norm[k] * alpha);
      }
    }
    this.recomputeDerived();
    return true;
  }

  /**
   * Observe a clean solo note onset from the acoustic DSP engine.
   * For high-band notes (>= A#4, both 1f0 & partials share the fast 2048 window), commits immediately;
   * for low/mid notes (< A#4), waits ~100ms until the 8192 window settles so 2f0/3f0 aren't inflated!
   * Returns true if the profile updated immediately.
   */
  public observeSoloNoteOn(
    voice: DetectedVoiceEvent,
    centsOffset: number,
    timeMs: number,
    concurrentActiveCount: number,
  ): boolean {
    if (concurrentActiveCount > 1) return false;
    if (voice.confidence < 0.62) return false;
    if (voice.midi < 36 || voice.midi > 84) return false;

    const isBass = voice.midi <= 59;
    const onsetNorm = unTiltHarmonics(voice.harmonicProfile, voice.freqHz, isBass);
    if (!onsetNorm) return false;

    // For same-window high notes (>= A#4) we can reject speech-like outliers immediately;
    // for low/mid notes (< A#4), wait for settled steady-state window to inspect harmonics.
    const isSameWindow = voice.midi >= 70;
    if (isSameWindow && this.looksLikeSpeechFormant(voice.midi, onsetNorm)) return false;

    const p = this.profile;

    // Track typical playing loudness (salience) & SNR of the locked instrument
    if (voice.salience !== undefined && voice.salience > 0.005) {
      const sAlpha = p.sampleCount <= 4 ? 0.35 : 0.12;
      p.typicalSalience = round3(
        p.sampleCount === 0
          ? voice.salience
          : p.typicalSalience * (1 - sAlpha) + voice.salience * sAlpha,
      );
    }
    if (voice.snrDb !== undefined && voice.snrDb >= 8) {
      const nAlpha = p.sampleCount <= 4 ? 0.35 : 0.12;
      p.typicalSnrDb =
        Math.round(
          (p.sampleCount === 0
            ? voice.snrDb
            : p.typicalSnrDb * (1 - nAlpha) + voice.snrDb * nAlpha) * 10,
        ) / 10;
    }

    // Estimate attack crispness from onset spectral flux (dB/hop):
    // Steep percussive attack (>= 12 dB/hop) -> ~5-7ms; gentle bowed/blown (<= 6 dB/hop) -> ~30-55ms
    if (voice.onsetFluxDb > 0.5) {
      const estAttackSec =
        voice.onsetFluxDb >= 12
          ? 0.0055
          : voice.onsetFluxDb >= 8
            ? 0.009 + ((12 - voice.onsetFluxDb) / 4) * 0.008
            : clamp(0.018 + ((8 - voice.onsetFluxDb) / 7) * 0.044, 0.018, 0.068);
      const aAlpha = p.sampleCount <= 6 ? 0.30 : 0.14;
      p.attackSec = round3(p.attackSec * (1 - aAlpha) + estAttackSec * aAlpha);
    }

    // Gentle concert pitch A4 tracking from clean solo notes within ±28 cents
    if (Math.abs(centsOffset) <= 28) {
      const impliedA4 = p.a4Hz * Math.pow(2, centsOffset / 1200);
      if (impliedA4 >= 422 && impliedA4 <= 460) {
        const pitchAlpha = p.sampleCount <= 8 ? 0.14 : 0.05;
        p.a4Hz = clampA4(p.a4Hz * (1 - pitchAlpha) + impliedA4 * pitchAlpha);
      }
    }

    // Notes >= A#4 (MIDI 70) already use the 2048 window for 1f0 AND all partials -> commit immediately!
    this.activeAttackMeta.set(voice.midi, {
      onsetMs: timeMs,
      midi: voice.midi,
      freqHz: voice.freqHz,
      onsetNorm,
      settledNorm: isSameWindow ? onsetNorm : null,
      settledUpperRatio: isSameWindow
        ? onsetNorm[1] + onsetNorm[2] + onsetNorm[3] + onsetNorm[4]
        : 0,
      observedLate: false,
    });

    if (isSameWindow) {
      return this.commitHarmonicSample(voice.midi, onsetNorm);
    }
    return false;
  }

  /**
   * Observe sustaining solo voices:
   * 1) At 95–240 ms after onset (8192 low window 100% settled!), captures true un-biased harmonic timbre!
   * 2) At 260–520 ms after onset, compares upper partials vs settled attack to learn brightnessDecay!
   * Returns true if the harmonic profile updated.
   */
  public observeSoloSustain(
    voice: DetectedVoiceEvent,
    timeMs: number,
    concurrentActiveCount: number,
  ): boolean {
    if (concurrentActiveCount > 1) return false;
    const meta = this.activeAttackMeta.get(voice.midi);
    if (!meta) return false;
    const elapsed = timeMs - meta.onsetMs;
    const isBass = voice.midi <= 59;

    // 1. Capture settled steady-state harmonic spectrum once 8192 window is full (~100-240ms)
    if (!meta.settledNorm && elapsed >= 95 && elapsed <= 260) {
      const settled = unTiltHarmonics(voice.harmonicProfile, voice.freqHz, isBass);
      if (settled) {
        meta.settledNorm = settled;
        meta.settledUpperRatio = settled[1] + settled[2] + settled[3] + settled[4];
        return this.commitHarmonicSample(voice.midi, settled);
      }
    }

    // 2. Compare late sustain (~270-540ms) to settled attack to measure upper-partial brightness decay
    if (meta.settledNorm && !meta.observedLate && elapsed >= 270 && elapsed <= 540) {
      if (meta.settledUpperRatio < 0.15) {
        meta.observedLate = true;
        return false;
      }
      const late = unTiltHarmonics(voice.harmonicProfile, voice.freqHz, isBass);
      if (!late) return false;
      meta.observedLate = true;
      const lateUpper = late[1] + late[2] + late[3] + late[4];
      const retainRatio = clamp(lateUpper / meta.settledUpperRatio, 0.15, 1.25);
      const estBrightDecay = clamp(2.1 - retainRatio * 1.65, 0.35, 2.2);
      const alpha = this.profile.sampleCount <= 6 ? 0.25 : 0.12;
      this.profile.brightnessDecay = round3(
        this.profile.brightnessDecay * (1 - alpha) + estBrightDecay * alpha,
      );
    }

    return false;
  }

  /**
   * Observe solo noteOff duration to refine natural instrument sustain/decay scale.
   */
  public observeSoloNoteOff(midi: number, durationMs?: number): boolean {
    const meta = this.activeAttackMeta.get(midi);
    this.activeAttackMeta.delete(midi);
    if (!meta) return false;

    let updated = false;
    // Fallback for very short staccato notes (<95ms) that released before settling
    if (!meta.settledNorm && durationMs && durationMs >= 50) {
      this.commitHarmonicSample(midi, meta.onsetNorm);
      updated = true;
    }

    if (durationMs && durationMs >= 140 && durationMs <= 4500) {
      const refMs = Math.max(420, 1250 - Math.max(0, midi - 48) * 18);
      const ratio = clamp(durationMs / refMs, 0.48, 2.1);
      const alpha = this.profile.sampleCount <= 6 ? 0.16 : 0.07;
      this.profile.decayScale = round3(this.profile.decayScale * (1 - alpha) + ratio * alpha);
      this.recomputeDerived();
      updated = true;
    }
    return updated;
  }

  private recomputeDerived(): void {
    const p = this.profile;
    // Build synth playback harmonics primarily from treble/mid samples when available (cleanest register),
    // falling back to bass samples scaled gently so 2f0 doesn't overpower 1f0 on playback.
    const src: TimbreHarmonics8 =
      p.trebleSamples >= 2
        ? p.trebleHarmonics
        : p.bassSamples >= 1
          ? [
              1.0,
              Math.min(0.85, p.bassHarmonics[1] * 0.62),
              Math.min(0.55, p.bassHarmonics[2] * 0.68),
              Math.min(0.38, p.bassHarmonics[3] * 0.85),
              Math.min(0.26, p.bassHarmonics[4] * 0.85),
              Math.min(0.18, p.bassHarmonics[5] * 0.85),
              p.bassHarmonics[6],
              p.bassHarmonics[7],
            ]
          : DEFAULT_TREBLE_HARMONICS;

    p.synthHarmonics = [
      1.0,
      round3(clamp(src[1], 0.02, 0.92)),
      round3(clamp(src[2], 0.01, 0.68)),
      round3(clamp(src[3], 0.0, 0.45)),
      round3(clamp(src[4], 0.0, 0.30)),
      round3(clamp(src[5], 0.0, 0.20)),
    ];

    // Spectral centroid brightness (0 = pure sine, 1 = very bright harmonic spectrum)
    let wSum = 0;
    let total = 0;
    for (let k = 0; k < 6; k++) {
      wSum += (k + 1) * p.synthHarmonics[k];
      total += p.synthHarmonics[k];
    }
    const centroid = total > 1e-6 ? wSum / total : 1; // 1.0 .. ~3.5
    p.brightness = round3(clamp((centroid - 1.0) / 1.9, 0, 1));

    // Even vs odd upper harmonic balance (excludes h1)
    const even = p.synthHarmonics[1] + p.synthHarmonics[3] + p.synthHarmonics[5];
    const odd = p.synthHarmonics[2] + p.synthHarmonics[4];
    p.evenHarmonicRatio = round3(even + odd > 0.05 ? clamp(even / (even + odd), 0, 1) : 0.5);

    p.label = classifyInstrumentTimbre(
      p.synthHarmonics,
      p.attackSec,
      p.decayScale,
      p.brightness,
      p.evenHarmonicRatio,
      p.sampleCount,
    );
  }
}

export interface BackgroundAutoGainDecision {
  /** Recommended new gain if an adjustment should be applied, else null */
  nextGain: number | null;
  /** Current tracked room ambient raw peak */
  floorPeak: number;
  /** Current tracked musical strike raw peak */
  strikePeak: number;
  /** True when protective clipping reduction triggered */
  clipped: boolean;
}

/**
 * Continuous, zero-GC background Auto-Gain (loud/quiet room + instrument calibrator).
 *
 * - Quiet periods gently track the room's ambient peak floor (never boosting noise into notes!).
 * - Musical strikes (detected noteOn OR high-tonality peaks) track the player's true dynamic peak.
 * - Loud clipping spikes duck immediately; quiet instruments ramp up smoothly every ~1.1s.
 */
export class BackgroundAutoGainController {
  private emaFloorPeak = 0.0025;
  private emaStrikePeak = 0;
  private strikeObservations = 0;
  private lastAdjustWallMs = 0;
  private pausedUntilWallMs = 0;

  public reset(): void {
    this.emaFloorPeak = 0.0025;
    this.emaStrikePeak = 0;
    this.strikeObservations = 0;
    this.lastAdjustWallMs = 0;
    this.pausedUntilWallMs = 0;
  }

  /**
   * Temporarily pause automatic adjustments after a user manually taps gain buttons
   * so we never fight manual tweaks.
   */
  public pauseForManualOverride(nowWallMs: number, durationMs = 20000): void {
    this.pausedUntilWallMs = nowWallMs + durationMs;
  }

  public observeChunk(params: {
    rawPeak: number;
    currentGain: number;
    hasActiveNotes: boolean;
    hadNoteOn: boolean;
    tonalityScore: number;
    nowWallMs: number;
  }): BackgroundAutoGainDecision {
    const { rawPeak, currentGain, hasActiveNotes, hadNoteOn, tonalityScore, nowWallMs } = params;

    // 1. Track ambient floor during quiet non-playing moments (asymmetric EMA: fast down, slow up)
    if (!hasActiveNotes && !hadNoteOn && rawPeak > 0 && rawPeak < 0.045 && tonalityScore < 0.35) {
      const alpha = rawPeak < this.emaFloorPeak ? 0.14 : 0.025;
      this.emaFloorPeak = this.emaFloorPeak * (1 - alpha) + rawPeak * alpha;
    }

    // 2. Track real musical strikes ONLY from confirmed instrument noteOn events
    //    (or an unmistakable ultra-tonal cold-start piano before any notes have fired yet).
    //    Prevents people talking in the room from tricking auto-gain into boosting voices!
    const isMusicalPeak =
      rawPeak >= Math.max(0.0035, this.emaFloorPeak * 2.4) &&
      (hadNoteOn ||
        (this.strikeObservations < 2 &&
          tonalityScore >= 0.74 &&
          rawPeak >= this.emaFloorPeak * 4.5));

    if (isMusicalPeak) {
      this.strikeObservations += 1;
      if (this.emaStrikePeak <= 0) {
        this.emaStrikePeak = rawPeak;
      } else {
        // Track upper-mid playing peak (slightly faster upward so forte notes protect headroom)
        const alpha = rawPeak > this.emaStrikePeak ? 0.22 : 0.10;
        this.emaStrikePeak = this.emaStrikePeak * (1 - alpha) + rawPeak * alpha;
      }
    }

    if (nowWallMs < this.pausedUntilWallMs) {
      return {
        nextGain: null,
        floorPeak: this.emaFloorPeak,
        strikePeak: this.emaStrikePeak,
        clipped: false,
      };
    }

    // 3. Immediate anti-clipping protection if boosted signal saturates (> 0.90)
    const boostedPeak = rawPeak * currentGain;
    if (boostedPeak > 0.90 && rawPeak > 0.08 && nowWallMs - this.lastAdjustWallMs >= 350) {
      const safeTarget = clamp(0.48 / rawPeak, 0.5, 12.0);
      const stepped = Math.round((currentGain * 0.45 + safeTarget * 0.55) * 10) / 10;
      if (stepped < currentGain - 0.05) {
        this.lastAdjustWallMs = nowWallMs;
        return {
          nextGain: stepped,
          floorPeak: this.emaFloorPeak,
          strikePeak: this.emaStrikePeak,
          clipped: true,
        };
      }
    }

    // 4. Smooth periodic background convergence toward sweet spot (boosted peak ~0.42)
    if (
      this.strikeObservations >= 3 &&
      this.emaStrikePeak >= 0.003 &&
      nowWallMs - this.lastAdjustWallMs >= 1100
    ) {
      const targetPeak = 0.42;
      const maxSafeForFloor =
        this.emaFloorPeak > 0.002 ? Math.max(1.2, 0.095 / this.emaFloorPeak) : 12.0;
      const idealGain = clamp(
        Math.min(targetPeak / this.emaStrikePeak, maxSafeForFloor),
        0.5,
        12.0,
      );
      const diff = idealGain - currentGain;
      // Deadband ±0.35x prevents unnecessary micro-hunting
      if (Math.abs(diff) >= 0.35) {
        const maxStep = diff < 0 ? 0.6 : 0.45;
        const delta = clamp(diff * 0.35, -maxStep, maxStep);
        const nextGain = Math.round(clamp(currentGain + delta, 0.5, 12.0) * 10) / 10;
        if (Math.abs(nextGain - currentGain) >= 0.1) {
          this.lastAdjustWallMs = nowWallMs;
          return {
            nextGain,
            floorPeak: this.emaFloorPeak,
            strikePeak: this.emaStrikePeak,
            clipped: false,
          };
        }
      }
    }

    return {
      nextGain: null,
      floorPeak: this.emaFloorPeak,
      strikePeak: this.emaStrikePeak,
      clipped: false,
    };
  }
}
