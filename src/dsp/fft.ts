/**
 * Fast, zero-allocation Radix-2 Cooley-Tukey FFT with precomputed twiddle tables
 * and Hann windowing for real-time acoustic piano spectral analysis.
 */
export class RealFFT {
  public readonly size: number;
  public readonly windowSize: number;
  public readonly halfSize: number;
  private readonly bitRev: Uint32Array;
  private readonly cosTable: Float32Array;
  private readonly sinTable: Float32Array;
  private readonly hannWindow: Float32Array;
  private readonly real: Float32Array;
  private readonly imag: Float32Array;
  private readonly windowNorm: number;

  constructor(size: number = 8192, windowSize?: number) {
    if (size < 64 || (size & (size - 1)) !== 0) {
      throw new Error(`FFT size must be a power of 2 >= 64, got ${size}`);
    }
    this.size = size;
    this.windowSize = Math.min(size, windowSize ?? size);
    this.halfSize = size >> 1;
    this.bitRev = new Uint32Array(size);
    this.cosTable = new Float32Array(this.halfSize);
    this.sinTable = new Float32Array(this.halfSize);
    this.hannWindow = new Float32Array(this.windowSize);
    this.real = new Float32Array(size);
    this.imag = new Float32Array(size);

    const bits = Math.round(Math.log2(size));
    for (let i = 0; i < size; i++) {
      let rev = 0;
      let n = i;
      for (let b = 0; b < bits; b++) {
        rev = (rev << 1) | (n & 1);
        n >>= 1;
      }
      this.bitRev[i] = rev;
    }

    for (let i = 0; i < this.halfSize; i++) {
      const angle = (-2 * Math.PI * i) / size;
      this.cosTable[i] = Math.cos(angle);
      this.sinTable[i] = Math.sin(angle);
    }

    let sum = 0;
    const W = this.windowSize;
    for (let i = 0; i < W; i++) {
      const w = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (W - 1)));
      this.hannWindow[i] = w;
      sum += w;
    }
    this.windowNorm = 2.0 / sum;
  }

  /**
   * Computes single-sided linear magnitude spectrum into `outMag` (length >= halfSize).
   * Applies Hann windowing over `windowSize` samples and zero-pads the remainder to `size`.
   */
  public computeMagnitude(input: Float32Array, outMag: Float32Array): void {
    const N = this.size;
    const W = this.windowSize;
    const real = this.real;
    const imag = this.imag;
    const win = this.hannWindow;
    const bitRev = this.bitRev;

    const inputLen = Math.min(input.length, W);
    for (let i = 0; i < inputLen; i++) {
      const j = bitRev[i];
      real[j] = input[i] * win[i];
      imag[j] = 0;
    }
    for (let i = inputLen; i < N; i++) {
      const j = bitRev[i];
      real[j] = 0;
      imag[j] = 0;
    }

    const cosT = this.cosTable;
    const sinT = this.sinTable;

    for (let len = 2; len <= N; len <<= 1) {
      const halfLen = len >> 1;
      const step = N / len;
      for (let i = 0; i < N; i += len) {
        let twiddleIdx = 0;
        for (let j = 0; j < halfLen; j++) {
          const wr = cosT[twiddleIdx];
          const wi = sinT[twiddleIdx];
          twiddleIdx += step;

          const uIdx = i + j;
          const vIdx = uIdx + halfLen;

          const tr = wr * real[vIdx] - wi * imag[vIdx];
          const ti = wr * imag[vIdx] + wi * real[vIdx];

          real[vIdx] = real[uIdx] - tr;
          imag[vIdx] = imag[uIdx] - ti;
          real[uIdx] += tr;
          imag[uIdx] += ti;
        }
      }
    }

    const norm = this.windowNorm;
    const half = this.halfSize;
    for (let i = 0; i < half; i++) {
      const r = real[i];
      const im = imag[i];
      outMag[i] = Math.sqrt(r * r + im * im) * norm;
    }
  }
}

/**
 * Parabolic interpolation around a spectral peak bin `k` for sub-bin frequency estimation.
 */
export function parabolicPeakBin(mag: Float32Array, bin: number): { refinedBin: number; peakMag: number } {
  if (bin <= 0 || bin >= mag.length - 1) {
    return { refinedBin: bin, peakMag: mag[bin] ?? 0 };
  }
  const y0 = mag[bin - 1];
  const y1 = mag[bin];
  const y2 = mag[bin + 1];
  const denom = y0 - 2 * y1 + y2;
  if (Math.abs(denom) < 1e-12) {
    return { refinedBin: bin, peakMag: y1 };
  }
  const delta = Math.max(-0.5, Math.min(0.5, (0.5 * (y0 - y2)) / denom));
  const peakMag = y1 - 0.25 * (y0 - y2) * delta;
  return { refinedBin: bin + delta, peakMag: Math.max(y1, peakMag) };
}
