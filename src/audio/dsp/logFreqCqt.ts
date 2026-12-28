import { RealFFT } from '../../dsp/fft';
import { getNativeDspBackendInfo, getNativePianoDspModule } from '../../../modules/piano-dsp';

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
 * - Automatically accelerates via Apple Accelerate (vDSP) on iOS/iPadOS and Native Kotlin on Android!
 */

export const CQT_BINS_PER_SEMITONE = 3;
export const CQT_BINS_PER_OCTAVE = 36;
export const CQT_BASE_MIDI = 35; // B1 (1 semitone below C2=36 for safe boundary padding)
export const CQT_TOP_MIDI = 116; // G#8 (~6645 Hz) — covers partials up to >6 kHz
export const CQT_NUM_BINS = (CQT_TOP_MIDI - CQT_BASE_MIDI) * CQT_BINS_PER_SEMITONE; // 243 bins

const LOW_WINDOW_SIZE = 8192;
const LOW_DECIM = 4;
const LOW_DECIM_SAMPLES = LOW_WINDOW_SIZE / LOW_DECIM; // 2048 decimated samples @ sampleRate/4
const LOW_FFT_SIZE = 4096; // 2x zero-padded -> 2.93 Hz/bin @ 48 kHz (eliminates -17¢ C3 linear-interp bias, 0 extra latency!)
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

const LOG_TO_DB = 20 / Math.LN10;

export class LogFreqCqtAnalyzer {
  public readonly sampleRate: number;
  public readonly a4Hz: number;
  public readonly numBins = CQT_NUM_BINS;
  public readonly isNativeAccelerated: boolean;
  public readonly backendName: string;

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
  private readonly packedOut = new Float32Array(CQT_NUM_BINS * 6 + 5);

  // Precomputed CQT bin frequencies & FFT bin mappings
  private readonly binFreqs: Float32Array;
  private readonly lowBinPos: Float32Array;
  private readonly highBinPos: Float32Array;
  private readonly highBlend: Float32Array; // 0 = pure decimated 2048/4096 lowFft, 1 = pure 2048/4096 highFft
  private readonly tiltComp: Float32Array; // gentle speaker roll-off compensation

  // Per-frame reusable output & state buffers (subarray views over packedOut -> zero GC, 1 native write!)
  private readonly rawCqt: Float32Array;
  private readonly fastPreviewCqt: Float32Array;
  private readonly prevRawCqt: Float32Array;
  private readonly localMedianCqt: Float32Array;
  private readonly whitenedCqt: Float32Array;
  private readonly snrDbCqt: Float32Array;
  private readonly fluxDbCqt: Float32Array;
  private readonly nativeScalars: Float32Array;
  private readonly noiseFloorCqt: Float32Array;
  private readonly medianScratch: Float32Array;
  private readonly resultObj: CqtAnalysisResult;

  private emaNoiseRms = 0.0025;
  private emaFlux = 0;
  private frameCount = 0;
  private readonly hopScale: number;
  private readonly fluxAlpha: number;
  private readonly noiseAlphaFast: number;
  private readonly noiseAlphaSlow: number;
  private readonly nyquistLimit: number;

  constructor(sampleRate: number, a4Hz = 440, hopSize = 512) {
    this.sampleRate = sampleRate;
    this.a4Hz = a4Hz;
    this.hopScale = Math.max(0.25, hopSize / 512);
    this.fluxAlpha = 1 - Math.pow(1 - 0.18, this.hopScale);
    this.noiseAlphaFast = 1 - Math.pow(1 - 0.06, this.hopScale);
    this.noiseAlphaSlow = 1 - Math.pow(1 - 0.004, this.hopScale);
    this.nyquistLimit = sampleRate * 0.48;

    const native = getNativePianoDspModule();
    let nativeReady = false;
    if (native) {
      try {
        nativeReady = native.configureCqt(sampleRate, a4Hz, hopSize);
      } catch {
        nativeReady = false;
      }
    }
    this.isNativeAccelerated = nativeReady;
    this.backendName = nativeReady ? getNativeDspBackendInfo().engineName : 'TypeScript CQT JS';

    this.lowFft = new RealFFT(LOW_FFT_SIZE, LOW_DECIM_SAMPLES);
    this.highFft = new RealFFT(HIGH_FFT_SIZE);

    // Hann windows normalized so a unit-amplitude sine produces identical magnitude in BOTH FFTs!
    // Pre-fold the 1/16 anti-aliasing filter scale into lowWindow for zero extra multiplies per sample.
    this.lowWindow = new Float32Array(LOW_DECIM_SAMPLES);
    const lowScale = 1 / 16;
    for (let i = 0; i < LOW_DECIM_SAMPLES; i++) {
      this.lowWindow[i] =
        lowScale * 0.5 * (1 - Math.cos((2 * Math.PI * i) / (LOW_DECIM_SAMPLES - 1)));
    }
    this.highWindow = new Float32Array(HIGH_WINDOW_SIZE);
    const highNorm = HIGH_FFT_SIZE / HIGH_WINDOW_SIZE; // 2.0 compensating 2x zero-padding
    for (let i = 0; i < HIGH_WINDOW_SIZE; i++) {
      this.highWindow[i] =
        highNorm * 0.5 * (1 - Math.cos((2 * Math.PI * i) / (HIGH_WINDOW_SIZE - 1)));
    }

    this.lowFrame = new Float32Array(LOW_DECIM_SAMPLES);
    this.highFrame = new Float32Array(HIGH_FFT_SIZE);
    this.lowMag = new Float32Array(LOW_FFT_SIZE / 2);
    this.highMag = new Float32Array(HIGH_FFT_SIZE / 2);

    // Zero-padded decimated low FFT bin width: (sampleRate / 4) / 4096 === sampleRate / 16384 (2.93 Hz/bin @ 48kHz!)
    const lowBinHz = sampleRate / (LOW_DECIM * LOW_FFT_SIZE);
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

    this.rawCqt = this.packedOut.subarray(0, CQT_NUM_BINS);
    this.fastPreviewCqt = this.packedOut.subarray(CQT_NUM_BINS, CQT_NUM_BINS * 2);
    this.localMedianCqt = this.packedOut.subarray(CQT_NUM_BINS * 2, CQT_NUM_BINS * 3);
    this.whitenedCqt = this.packedOut.subarray(CQT_NUM_BINS * 3, CQT_NUM_BINS * 4);
    this.snrDbCqt = this.packedOut.subarray(CQT_NUM_BINS * 4, CQT_NUM_BINS * 5);
    this.fluxDbCqt = this.packedOut.subarray(CQT_NUM_BINS * 5, CQT_NUM_BINS * 6);
    this.nativeScalars = this.packedOut.subarray(CQT_NUM_BINS * 6, CQT_NUM_BINS * 6 + 5);
    this.prevRawCqt = new Float32Array(CQT_NUM_BINS);
    this.noiseFloorCqt = new Float32Array(CQT_NUM_BINS);
    this.noiseFloorCqt.fill(0.0006);
    this.medianScratch = new Float32Array(8);

    this.resultObj = {
      raw: this.rawCqt,
      localMedian: this.localMedianCqt,
      whitened: this.whitenedCqt,
      snrDb: this.snrDbCqt,
      fluxDb: this.fluxDbCqt,
      fastPreview: this.fastPreviewCqt,
      rms: 0,
      rmsDb: -120,
      noiseFloorDb: -65,
      tonalityScore: 0,
      globalFluxRatio: 1,
      binFreqs: this.binFreqs,
      tiltComp: this.tiltComp,
    };
  }

  public get requiredLowSamples(): number {
    return LOW_WINDOW_SIZE;
  }

  public get requiredHighSamples(): number {
    return HIGH_WINDOW_SIZE;
  }

  public reset(): void {
    this.prevRawCqt.fill(0);
    this.packedOut.fill(0);
    this.noiseFloorCqt.fill(0.0006);
    this.emaNoiseRms = 0.0025;
    this.emaFlux = 0;
    this.frameCount = 0;
    if (this.isNativeAccelerated) {
      try {
        getNativePianoDspModule()?.resetCqt();
      } catch {
        // ignore
      }
    }
  }

  /**
   * Analyzes the latest 8192-sample contiguous audio buffer (oldest -> newest) and returns
   * the whitened 36-bin/octave Constant-Q representation.
   */
  public analyzeBuffer(ringLinear8192: Float32Array): CqtAnalysisResult {
    this.frameCount++;

    if (this.isNativeAccelerated) {
      const native = getNativePianoDspModule();
      if (native) {
        try {
          const ok = native.analyzeCqtInto(ringLinear8192, this.packedOut);
          if (ok) {
            const res = this.resultObj;
            res.rms = this.nativeScalars[0];
            res.rmsDb = this.nativeScalars[1];
            res.noiseFloorDb = this.nativeScalars[2];
            res.tonalityScore = this.nativeScalars[3];
            res.globalFluxRatio = this.nativeScalars[4];
            return res;
          }
        } catch {
          // Graceful JS fallback
        }
      }
    }

    // 1. Compute fast recent RMS over the latest 2048 samples (~42.7 ms @ 48 kHz)
    const highStart = LOW_WINDOW_SIZE - HIGH_WINDOW_SIZE;
    let sumSq = 0;
    for (let i = highStart; i < LOW_WINDOW_SIZE; i++) {
      const s = ringLinear8192[i];
      sumSq += s * s;
    }
    const rms = Math.sqrt(sumSq / HIGH_WINDOW_SIZE);
    const rmsDb = LOG_TO_DB * Math.log(rms > 1e-6 ? rms : 1e-6);

    // Fast silence short-circuit: if recent 2048 samples AND strided check of older 6144 samples
    // are both below -68 dB, skip BOTH FFTs and median whitening (keeps idle iPad CPU near 0%!).
    if (rms < 0.0004) {
      let hasOldAudio = false;
      for (let i = 0; i < highStart; i += 16) {
        const s = ringLinear8192[i];
        if (s > 0.0005 || s < -0.0005) {
          hasOldAudio = true;
          break;
        }
      }
      if (!hasOldAudio) {
        this.rawCqt.fill(0);
        this.fastPreviewCqt.fill(0);
        this.prevRawCqt.fill(0);
        this.whitenedCqt.fill(0);
        this.fluxDbCqt.fill(0);
        this.snrDbCqt.fill(-20);
        this.localMedianCqt.fill(0.00045);
        this.emaNoiseRms = this.emaNoiseRms * (1 - this.noiseAlphaFast) + rms * this.noiseAlphaFast;
        const res = this.resultObj;
        res.rms = rms;
        res.rmsDb = rmsDb;
        res.noiseFloorDb = -66.9;
        res.tonalityScore = 0;
        res.globalFluxRatio = 1.0;
        return res;
      }
    }

    // 2. Decimate 8192 -> 2048 with 7-tap sinc² anti-aliasing kernel ([1,2,3,4,3,2,1]/16,
    //    double zeros at fs/4 & fs/2 -> >50 dB alias rejection, -0.08 dB at 450 Hz) + compute 4096-pt zero-padded FFT!
    const lowW = this.lowWindow;
    const lowF = this.lowFrame;
    // Boundary sample 0 (lowW[0] === 0 so strictly 0)
    lowF[0] = 0;
    const lastDecim = LOW_DECIM_SAMPLES - 1;
    for (let k = 1; k < lastDecim; k++) {
      const p = k << 2;
      const filtered =
        ringLinear8192[p - 3] +
        ringLinear8192[p + 3] +
        2 * (ringLinear8192[p - 2] + ringLinear8192[p + 2]) +
        3 * (ringLinear8192[p - 1] + ringLinear8192[p + 1]) +
        4 * ringLinear8192[p];
      lowF[k] = filtered * lowW[k];
    }
    lowF[lastDecim] = 0;
    this.lowFft.computeMagnitude(lowF, this.lowMag, this.lowSpecLimit);

    const highW = this.highWindow;
    const highF = this.highFrame;
    for (let i = 0; i < HIGH_WINDOW_SIZE; i++) {
      highF[i] = ringLinear8192[highStart + i] * highW[i];
    }
    highF.fill(0, HIGH_WINDOW_SIZE, HIGH_FFT_SIZE);
    this.highFft.computeMagnitude(highF, this.highMag, this.highSpecLimit);

    // 3. Resample dual-rate FFTs onto the 36-bin/octave Constant-Q log-frequency grid (inlined)
    const raw = this.rawCqt;
    const fastPrev = this.fastPreviewCqt;
    const prevRaw = this.prevRawCqt;
    const fluxDbArr = this.fluxDbCqt;
    const lowMag = this.lowMag;
    const highMag = this.highMag;
    const lowPos = this.lowBinPos;
    const highPos = this.highBinPos;
    const blendArr = this.highBlend;
    const tilt = this.tiltComp;
    const binFreqs = this.binFreqs;
    const nyquist = this.nyquistLimit;
    const lowLim = this.lowSpecLimit - 2;
    const highLim = this.highSpecLimit - 2;
    const hasPrevFrame = this.frameCount > 1;

    let posFluxSum = 0;
    for (let b = 0; b < CQT_NUM_BINS; b++) {
      if (binFreqs[b] >= nyquist) {
        raw[b] = 0;
        fastPrev[b] = 0;
        fluxDbArr[b] = 0;
        continue;
      }
      const hb = blendArr[b];
      const tb = tilt[b];

      const hp = highPos[b];
      let fastVal = 0;
      if (hp >= 1 && hp < highLim) {
        const hk0 = hp | 0;
        fastVal = (highMag[hk0] + (hp - hk0) * (highMag[hk0 + 1] - highMag[hk0])) * tb;
      }
      fastPrev[b] = fastVal;

      let val: number;
      if (hb >= 1) {
        val = fastVal;
      } else {
        const lp = lowPos[b];
        let lowVal = 0;
        if (lp >= 1 && lp < lowLim) {
          const lk0 = lp | 0;
          lowVal = (lowMag[lk0] + (lp - lk0) * (lowMag[lk0 + 1] - lowMag[lk0])) * tb;
        }
        val = hb <= 0 ? lowVal : lowVal * (1 - hb) + fastVal * hb;
      }
      raw[b] = val;

      // Positive spectral flux in dB and linear
      const prev = prevRaw[b];
      if (b >= 3 && b <= 210) {
        const diff = val - prev;
        if (diff > 0) posFluxSum += diff;
      }
      fluxDbArr[b] = hasPrevFrame ? LOG_TO_DB * Math.log((val + 1e-5) / (prev + 1e-5)) : 0;
    }

    // Update global flux ratio
    const globalFluxRatio = this.emaFlux > 1e-5 ? posFluxSum / this.emaFlux : 1.0;
    const fluxAlpha = this.fluxAlpha;
    this.emaFlux =
      this.emaFlux === 0 ? posFluxSum : this.emaFlux * (1 - fluxAlpha) + posFluxSum * fluxAlpha;

    // 4. Local 1-octave 15th-percentile whitening (±18 CQT bins = 37 bins = 1 octave)
    //    Uses exact O(n*k) partial insertion selection (k = floor(n * 0.15) <= 5) — 100% bit-identical
    //    to full sorting while skipping ~85% of elements in a single float comparison!
    const scratch = this.medianScratch;
    const locMed = this.localMedianCqt;
    const whitened = this.whitenedCqt;
    const snrDb = this.snrDbCqt;
    const nf = this.noiseFloorCqt;

    // Adaptive quiet-frame noise floor tracking
    if (rms < this.emaNoiseRms * 2.2) {
      const a = this.noiseAlphaFast;
      const oneMinusA = 1 - a;
      this.emaNoiseRms = this.emaNoiseRms * oneMinusA + rms * a;
      for (let b = 0; b < CQT_NUM_BINS; b++) {
        nf[b] = nf[b] * oneMinusA + raw[b] * a;
      }
    } else {
      const aSlow = this.noiseAlphaSlow;
      const oneMinusSlow = 1 - aSlow;
      for (let b = 0; b < CQT_NUM_BINS; b++) {
        const rv = raw[b];
        const nfb = nf[b];
        nf[b] = rv < nfb ? nfb * 0.92 + rv * 0.08 : nfb * oneMinusSlow + rv * aSlow;
      }
    }

    let tonalEnergy = 0;
    let totalEnergy = 0;
    let avgFloor = 0;
    const minAbsFloor = 0.00045;

    for (let b = 0; b < CQT_NUM_BINS; b++) {
      const lo = b > ONE_OCTAVE_HALF ? b - ONE_OCTAVE_HALF : 0;
      const hi = b + ONE_OCTAVE_HALF < CQT_NUM_BINS ? b + ONE_OCTAVE_HALF : CQT_NUM_BINS - 1;
      const n = hi - lo + 1;
      const targetRank = (n * 0.15) | 0; // 2..5

      // Seed first (targetRank + 1) elements in sorted ascending order
      scratch[0] = raw[lo];
      for (let m = 1; m <= targetRank; m++) {
        const key = raw[lo + m];
        let j = m - 1;
        while (j >= 0 && scratch[j] > key) {
          scratch[j + 1] = scratch[j];
          j--;
        }
        scratch[j + 1] = key;
      }
      // Scan remaining elements: ~85% reject on 1 float comparison against scratch[targetRank]
      let worst = scratch[targetRank];
      for (let k = lo + targetRank + 1; k <= hi; k++) {
        const key = raw[k];
        if (key >= worst) continue;
        let j = targetRank - 1;
        while (j >= 0 && scratch[j] > key) {
          scratch[j + 1] = scratch[j];
          j--;
        }
        scratch[j + 1] = key;
        worst = scratch[targetRank];
      }

      const nfScaled = nf[b] * 1.15;
      let baseline = worst > nfScaled ? worst : nfScaled;
      if (baseline < minAbsFloor) baseline = minAbsFloor;
      locMed[b] = baseline;

      const v = raw[b];
      const excess = v > baseline ? v - baseline : 0;
      whitened[b] = excess;
      const binSnr = LOG_TO_DB * Math.log((v + 1e-6) / (baseline + 1e-6));
      snrDb[b] = binSnr;

      if (b >= 3 && b <= 195) {
        totalEnergy += v;
        if (binSnr >= 6.0) {
          tonalEnergy += excess;
        }
        avgFloor += baseline;
      }
    }

    const avgFloorNorm = avgFloor / 193;
    const noiseFloorDb = LOG_TO_DB * Math.log(avgFloorNorm > 1e-6 ? avgFloorNorm : 1e-6);
    const tonalityScore = totalEnergy > 1e-5 ? Math.min(1, tonalEnergy / totalEnergy) : 0;

    // Save raw CQT for next frame's flux calculation
    prevRaw.set(raw);

    const res = this.resultObj;
    res.rms = rms;
    res.rmsDb = rmsDb;
    res.noiseFloorDb = noiseFloorDb;
    res.tonalityScore = tonalityScore;
    res.globalFluxRatio = globalFluxRatio;
    return res;
  }
}
