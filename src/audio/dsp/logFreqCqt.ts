import { RealFFT } from '../../dsp/fft';

/**
 * Constant-Q Log-Frequency Filterbank (36 bins/octave = 3 bins/semitone = 33.33 cents/bin)
 * spanning B1 (MIDI 35, 61.7 Hz) up to ~6.6 kHz (MIDI 116) via a dual-rate FFT front-end:
 *
 * - Low band (< 380 Hz): 8192-sample Hann FFT (~5.86 Hz/bin @ 48 kHz) resolving bass semitones
 *   like G2 vs G#2 (5.8 Hz apart) and bass triads (G2-B2-D3, C3-E3-G3, D3-F3-A3) cleanly.
 * - High band (>= 380 Hz up to 6.6 kHz): 2048-sample Hann window zero-padded to 4096 FFT
 *   (~11.72 Hz/bin, 21 ms center latency) with parabolic peak interpolation so fast upper-octave
 *   transients (D5–C6) latch cleanly within 1–2 hops.
 * - Local 1-octave median whitening (±18 CQT bins = 36 bins) flattens speaker/room resonance
 *   notches so no pitch (F3, E4, B4, D5) becomes a dead zone.
 */

export const CQT_BINS_PER_SEMITONE = 3;
export const CQT_BINS_PER_OCTAVE = 36;
export const CQT_BASE_MIDI = 35; // B1 (1 semitone below C2=36 for safe boundary padding)
export const CQT_TOP_MIDI = 116; // G#8 (~6645 Hz) — covers partials up to >6 kHz
export const CQT_NUM_BINS = (CQT_TOP_MIDI - CQT_BASE_MIDI) * CQT_BINS_PER_SEMITONE; // 243 bins

const LOW_WINDOW_SIZE = 8192;
const LOW_FFT_SIZE = 8192;
const HIGH_WINDOW_SIZE = 2048;
const HIGH_FFT_SIZE = 4096;
// Clean crossover sitting strictly between A4 (440.0 Hz) and A#4 (466.2 Hz) so NO MIDI pitch
// ever blends two different-latency windows across adjacent semitones!
const CROSSOVER_LOW_HZ = 450;
const CROSSOVER_HIGH_HZ = 456;
const ONE_OCTAVE_HALF = CQT_BINS_PER_OCTAVE >> 1; // 18 bins each side -> 37-bin 1-octave baseline

export interface CqtAnalysisResult {
  /** Calibrated raw log-frequency magnitude per CQT bin (length CQT_NUM_BINS) */
  raw: Float32Array;
  /** Local 1-octave lower-quartile noise/reverb baseline per CQT bin */
  localMedian: Float32Array;
  /** Whitened linear amplitude above local baseline (max(0, raw - baseline)) */
  whitened: Float32Array;
  /** Local SNR in dB: 20 * log10((raw + eps) / (localMedian + eps)) */
  snrDb: Float32Array;
  /** Positive frame-to-frame spectral flux in dB per CQT bin */
  fluxDb: Float32Array;
  /** Fast 2048-window low-frequency preview per CQT bin (for bass-onset preview before 8192 settles) */
  fastPreview: Float32Array;
  /** Current frame RMS and dB */
  rms: number;
  rmsDb: number;
  /** Adaptive noise floor estimate in dB */
  noiseFloorDb: number;
  /** Broadband spectral tonality score (0..1, high for pitched instruments, low for chatter/noise) */
  tonalityScore: number;
  /** Global positive spectral flux ratio vs running EMA */
  globalFluxRatio: number;
  /** Center frequency (Hz) of each CQT bin */
  binFreqs: Float32Array;
  /** Pre-emphasis / tilt compensation gain per CQT bin */
  tiltComp: Float32Array;
}

export class LogFreqCqtAnalyzer {
  public readonly sampleRate: number;
  public readonly a4Hz: number;
  public readonly numBins = CQT_NUM_BINS;

  private readonly lowFft: RealFFT;
  private readonly highFft: RealFFT;
  private readonly lowWindow: Float32Array;
  private readonly highWindow: Float32Array;
  private readonly lowFrame: Float32Array;
  private readonly highFrame: Float32Array;
  private readonly lowMag: Float32Array;
  private readonly highMag: Float32Array;
  private readonly lowSpecLimit: number;
  private readonly highSpecLimit: number;

  // Precomputed CQT bin frequencies & FFT bin mappings
  private readonly binFreqs: Float32Array;
  private readonly lowBinPos: Float32Array;
  private readonly highBinPos: Float32Array;
  private readonly highBlend: Float32Array; // 0 = pure 8192 lowFft, 1 = pure 2048/4096 highFft
  private readonly tiltComp: Float32Array; // gentle speaker roll-off compensation

  // Per-frame reusable output & state buffers (zero GC per hop!)
  private readonly rawCqt: Float32Array;
  private readonly fastPreviewCqt: Float32Array;
  private readonly prevRawCqt: Float32Array;
  private readonly localMedianCqt: Float32Array;
  private readonly whitenedCqt: Float32Array;
  private readonly snrDbCqt: Float32Array;
  private readonly fluxDbCqt: Float32Array;
  private readonly noiseFloorCqt: Float32Array;
  private readonly medianScratch: Float32Array;

  private emaNoiseRms = 0.0025;
  private emaFlux = 0;
  private frameCount = 0;
  private readonly hopScale: number;

  constructor(sampleRate: number, a4Hz = 440, hopSize = 512) {
    this.sampleRate = sampleRate;
    this.a4Hz = a4Hz;
    this.hopScale = Math.max(0.25, hopSize / 512);

    this.lowFft = new RealFFT(LOW_FFT_SIZE);
    this.highFft = new RealFFT(HIGH_FFT_SIZE);

    // Hann windows normalized so a unit-amplitude sine produces identical magnitude in BOTH FFTs!
    this.lowWindow = new Float32Array(LOW_WINDOW_SIZE);
    const lowNorm = LOW_FFT_SIZE / LOW_WINDOW_SIZE; // 1.0 for pure 8192 Hann
    for (let i = 0; i < LOW_WINDOW_SIZE; i++) {
      this.lowWindow[i] =
        lowNorm * 0.5 * (1 - Math.cos((2 * Math.PI * i) / (LOW_WINDOW_SIZE - 1)));
    }
    this.highWindow = new Float32Array(HIGH_WINDOW_SIZE);
    const highNorm = HIGH_FFT_SIZE / HIGH_WINDOW_SIZE; // 2.0 compensating 2x zero-padding
    for (let i = 0; i < HIGH_WINDOW_SIZE; i++) {
      this.highWindow[i] =
        highNorm * 0.5 * (1 - Math.cos((2 * Math.PI * i) / (HIGH_WINDOW_SIZE - 1)));
    }

    this.lowFrame = new Float32Array(LOW_FFT_SIZE);
    this.highFrame = new Float32Array(HIGH_FFT_SIZE);
    this.lowMag = new Float32Array(LOW_FFT_SIZE / 2);
    this.highMag = new Float32Array(HIGH_FFT_SIZE / 2);

    const lowBinHz = sampleRate / LOW_FFT_SIZE;
    const highBinHz = sampleRate / HIGH_FFT_SIZE;
    this.lowSpecLimit = Math.min(LOW_FFT_SIZE / 2 - 2, Math.ceil(750 / lowBinHz) + 4);
    this.highSpecLimit = Math.min(HIGH_FFT_SIZE / 2 - 2, Math.ceil(7200 / highBinHz) + 4);

    this.binFreqs = new Float32Array(CQT_NUM_BINS);
    this.lowBinPos = new Float32Array(CQT_NUM_BINS);
    this.highBinPos = new Float32Array(CQT_NUM_BINS);
    this.highBlend = new Float32Array(CQT_NUM_BINS);
    this.tiltComp = new Float32Array(CQT_NUM_BINS);

    for (let b = 0; b < CQT_NUM_BINS; b++) {
      const midiFloat = CQT_BASE_MIDI + b / CQT_BINS_PER_SEMITONE;
      const freq = a4Hz * Math.pow(2, (midiFloat - 69) / 12);
      this.binFreqs[b] = freq;
      this.lowBinPos[b] = freq / lowBinHz;
      this.highBinPos[b] = freq / highBinHz;

      if (freq <= CROSSOVER_LOW_HZ) {
        this.highBlend[b] = 0;
      } else if (freq >= CROSSOVER_HIGH_HZ) {
        this.highBlend[b] = 1;
      } else {
        const t = (freq - CROSSOVER_LOW_HZ) / (CROSSOVER_HIGH_HZ - CROSSOVER_LOW_HZ);
        this.highBlend[b] = 0.5 - 0.5 * Math.cos(Math.PI * t);
      }

      // Gentle pre-emphasis / speaker roll-off compensation (+3 dB/octave above 500 Hz, capped at +9 dB)
      if (freq > 500) {
        const octavesAbove = Math.log2(freq / 500);
        this.tiltComp[b] = Math.min(2.8, Math.pow(2, 0.5 * octavesAbove));
      } else {
        this.tiltComp[b] = 1.0;
      }
    }

    this.rawCqt = new Float32Array(CQT_NUM_BINS);
    this.fastPreviewCqt = new Float32Array(CQT_NUM_BINS);
    this.prevRawCqt = new Float32Array(CQT_NUM_BINS);
    this.localMedianCqt = new Float32Array(CQT_NUM_BINS);
    this.whitenedCqt = new Float32Array(CQT_NUM_BINS);
    this.snrDbCqt = new Float32Array(CQT_NUM_BINS);
    this.fluxDbCqt = new Float32Array(CQT_NUM_BINS);
    this.noiseFloorCqt = new Float32Array(CQT_NUM_BINS);
    this.noiseFloorCqt.fill(0.0006);
    this.medianScratch = new Float32Array(ONE_OCTAVE_HALF * 2 + 1);
  }

  public get requiredLowSamples(): number {
    return LOW_FFT_SIZE;
  }

  public get requiredHighSamples(): number {
    return HIGH_WINDOW_SIZE;
  }

  public reset(): void {
    this.prevRawCqt.fill(0);
    this.rawCqt.fill(0);
    this.fastPreviewCqt.fill(0);
    this.localMedianCqt.fill(0);
    this.whitenedCqt.fill(0);
    this.snrDbCqt.fill(0);
    this.fluxDbCqt.fill(0);
    this.noiseFloorCqt.fill(0.0006);
    this.emaNoiseRms = 0.0025;
    this.emaFlux = 0;
    this.frameCount = 0;
  }

  /**
   * Samples a magnitude spectrum at fractional bin `pos` using monotonic linear interpolation
   * on the oversampled FFT grid (log-parabolic peak refinement runs cleanly in scoreCandidate).
   */
  private sampleSpectrum(mag: Float32Array, pos: number, limit: number): number {
    if (pos < 1 || pos >= limit - 2) return 0;
    const k0 = Math.floor(pos);
    const frac = pos - k0;
    return mag[k0] + frac * (mag[k0 + 1] - mag[k0]);
  }

  /**
   * Analyzes the latest 8192-sample contiguous audio buffer (oldest -> newest) and returns
   * the whitened 36-bin/octave Constant-Q representation.
   */
  public analyzeBuffer(ringLinear8192: Float32Array): CqtAnalysisResult {
    this.frameCount++;

    // 1. Compute fast recent RMS over the latest 2048 samples (~42.7 ms @ 48 kHz)
    const highStart = LOW_FFT_SIZE - HIGH_WINDOW_SIZE;
    let sumSq = 0;
    for (let i = highStart; i < LOW_FFT_SIZE; i++) {
      const s = ringLinear8192[i];
      sumSq += s * s;
    }
    const rms = Math.sqrt(sumSq / HIGH_WINDOW_SIZE);
    const rmsDb = 20 * Math.log10(Math.max(rms, 1e-6));

    // 2. Apply Hann windows & compute dual-rate FFT magnitudes
    const lowStart = LOW_FFT_SIZE - LOW_WINDOW_SIZE;
    const lowW = this.lowWindow;
    const lowF = this.lowFrame;
    for (let i = 0; i < LOW_WINDOW_SIZE; i++) {
      lowF[i] = ringLinear8192[lowStart + i] * lowW[i];
    }
    lowF.fill(0, LOW_WINDOW_SIZE, LOW_FFT_SIZE);
    this.lowFft.computeMagnitude(lowF, this.lowMag, this.lowSpecLimit);

    const highW = this.highWindow;
    const highF = this.highFrame;
    for (let i = 0; i < HIGH_WINDOW_SIZE; i++) {
      highF[i] = ringLinear8192[highStart + i] * highW[i];
    }
    highF.fill(0, HIGH_WINDOW_SIZE, HIGH_FFT_SIZE);
    this.highFft.computeMagnitude(highF, this.highMag, this.highSpecLimit);

    // 3. Resample dual-rate FFTs onto the 36-bin/octave Constant-Q log-frequency grid
    const raw = this.rawCqt;
    const fastPrev = this.fastPreviewCqt;
    const lowMag = this.lowMag;
    const highMag = this.highMag;
    const lowPos = this.lowBinPos;
    const highPos = this.highBinPos;
    const blendArr = this.highBlend;
    const tilt = this.tiltComp;
    const nyquist = this.sampleRate * 0.48;

    let posFluxSum = 0;
    for (let b = 0; b < CQT_NUM_BINS; b++) {
      if (this.binFreqs[b] >= nyquist) {
        raw[b] = 0;
        fastPrev[b] = 0;
        continue;
      }
      const hb = blendArr[b];
      const fastVal = this.sampleSpectrum(highMag, highPos[b], this.highSpecLimit) * tilt[b];
      fastPrev[b] = fastVal;

      let val: number;
      if (hb <= 0) {
        val = this.sampleSpectrum(lowMag, lowPos[b], this.lowSpecLimit) * tilt[b];
      } else if (hb >= 1) {
        val = fastVal;
      } else {
        const lowVal = this.sampleSpectrum(lowMag, lowPos[b], this.lowSpecLimit) * tilt[b];
        val = lowVal * (1 - hb) + fastVal * hb;
      }
      raw[b] = val;

      // Positive spectral flux in dB and linear
      const prev = this.prevRawCqt[b];
      if (b >= 3 && b <= 210) {
        const diff = val - prev;
        if (diff > 0) posFluxSum += diff;
      }
      const eps = 1e-5;
      this.fluxDbCqt[b] =
        this.frameCount > 1 ? 20 * Math.log10((val + eps) / (prev + eps)) : 0;
    }

    // Update global flux ratio
    const globalFluxRatio = this.emaFlux > 1e-5 ? posFluxSum / this.emaFlux : 1.0;
    const fluxAlpha = 1 - Math.pow(1 - 0.18, this.hopScale);
    this.emaFlux =
      this.emaFlux === 0 ? posFluxSum : this.emaFlux * (1 - fluxAlpha) + posFluxSum * fluxAlpha;

    // 4. Local 1-octave median whitening (±18 CQT bins = 36 bins = 1 octave)
    //    Flattens speaker/room resonances AND estimates broadband local noise/chatter floor!
    const scratch = this.medianScratch;
    const locMed = this.localMedianCqt;
    const whitened = this.whitenedCqt;
    const snrDb = this.snrDbCqt;
    const nf = this.noiseFloorCqt;

    // Adaptive quiet-frame noise floor tracking
    if (rms < this.emaNoiseRms * 2.2) {
      const a = 1 - Math.pow(1 - 0.06, this.hopScale);
      this.emaNoiseRms = this.emaNoiseRms * (1 - a) + rms * a;
      for (let b = 0; b < CQT_NUM_BINS; b++) {
        nf[b] = nf[b] * (1 - a) + raw[b] * a;
      }
    } else {
      const aSlow = 1 - Math.pow(1 - 0.004, this.hopScale);
      for (let b = 0; b < CQT_NUM_BINS; b++) {
        if (raw[b] < nf[b]) {
          nf[b] = nf[b] * 0.92 + raw[b] * 0.08;
        } else {
          nf[b] = nf[b] * (1 - aSlow) + raw[b] * aSlow;
        }
      }
    }

    let tonalEnergy = 0;
    let totalEnergy = 0;
    let avgFloor = 0;
    const minAbsFloor = 0.00045;

    for (let b = 0; b < CQT_NUM_BINS; b++) {
      const lo = b > ONE_OCTAVE_HALF ? b - ONE_OCTAVE_HALF : 0;
      const hi = b + ONE_OCTAVE_HALF < CQT_NUM_BINS ? b + ONE_OCTAVE_HALF : CQT_NUM_BINS - 1;
      let n = 0;
      for (let k = lo; k <= hi; k++) {
        scratch[n++] = raw[k];
      }
      // Insertion sort on <= 37 elements (ultra-fast & zero allocation in Hermes/V8)
      for (let i = 1; i < n; i++) {
        const key = scratch[i];
        let j = i - 1;
        while (j >= 0 && scratch[j] > key) {
          scratch[j + 1] = scratch[j];
          j--;
        }
        scratch[j + 1] = key;
      }
      // 15th-percentile of 1-octave window tracks the true inter-harmonic noise/reverb valley
      // even when dense 4- and 5-note close chords (G7, Cmaj7, add9) fill >55% of the octave!
      const medianVal = scratch[Math.floor(n * 0.15)];
      const baseline = Math.max(medianVal, nf[b] * 1.15, minAbsFloor);
      locMed[b] = baseline;

      const v = raw[b];
      const excess = v > baseline ? v - baseline : 0;
      whitened[b] = excess;
      snrDb[b] = 20 * Math.log10((v + 1e-6) / (baseline + 1e-6));

      if (b >= 3 && b <= 195) {
        totalEnergy += v;
        if (snrDb[b] >= 6.0) {
          tonalEnergy += excess;
        }
        avgFloor += baseline;
      }
    }

    const noiseFloorDb = 20 * Math.log10(Math.max(avgFloor / 193, 1e-6));
    const tonalityScore = totalEnergy > 1e-5 ? Math.min(1, tonalEnergy / totalEnergy) : 0;

    // Save raw CQT for next frame's flux calculation
    this.prevRawCqt.set(raw);

    return {
      raw,
      localMedian: locMed,
      whitened,
      snrDb,
      fluxDb: this.fluxDbCqt,
      fastPreview: fastPrev,
      rms,
      rmsDb,
      noiseFloorDb,
      tonalityScore,
      globalFluxRatio,
      binFreqs: this.binFreqs,
      tiltComp: this.tiltComp,
    };
  }
}
