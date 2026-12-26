import { CQT_NUM_BINS } from './logFreqCqt';

export const MAX_SOLVER_CANDIDATES = 16;
const MAX_HARMONICS = 8;

/**
 * Register-aware normalized piano harmonic templates (n = 1..8) used as the
 * non-negative spectral dictionary W for joint chord decomposition.
 * - Bass (<= B3) reflects acoustic soundboard radiation (strong 2f0/3f0).
 * - Mid/Treble (>= C4) follows smooth geometric string decay.
 */
const BASS_TEMPLATE = [1.0, 1.42, 0.84, 0.34, 0.22, 0.14, 0.09, 0.05] as const;
const TREBLE_TEMPLATE = [1.0, 0.74, 0.44, 0.30, 0.20, 0.13, 0.08, 0.05] as const;

export interface SolverCandidateInput {
  midi: number;
  idx: number;
  initialSalience: number;
  partialBins: Float32Array; // length 8
  partials: Float32Array; // length 8
}

export interface SparseSolverResult {
  /** Jointly solved non-negative activation per candidate (aligned with input array) */
  activations: Float32Array;
  /** Fraction of candidate's template energy resting on bins NOT dominated by lower candidates */
  uncollidedRatio: Float32Array;
  /** Peak activation across all candidates in this hop */
  maxActivation: number;
}

/**
 * Zero-GC Real-Time Joint KL-Divergence (β = 1) Sparse Harmonic Decomposition Solver
 * (Mauch & Dixon NNLS Chroma + Dessein & Cont IRCAM β-NMF).
 *
 * Jointly fits Y ≈ W · a over the top K <= 16 candidate pitches simultaneously so:
 * - Shared partials in chords (2*C3 = C4, 3*C3 = 2*G3 = G4, 3*E3 = B3) are apportioned
 *   cleanly across all voices instead of greedily stolen by one note.
 * - KL divergence (ratio Y / Y_hat) weights soft fingers (-8 dB 3rd/7th) proportionally
 *   to loud bass notes in perceptual dB space.
 * - Gentle L1 sparsity drives solo-note overtone ghosts (C4/G4 on solo C3) toward zero.
 *
 * Runtime cost: <= 16 candidates × 8 partials × 14 iters ≈ 1,800 FLOPs (< 0.06 ms/hop).
 */
export class SparseHarmonicSolver {
  private readonly activations = new Float32Array(MAX_SOLVER_CANDIDATES);
  private readonly uncollidedRatio = new Float32Array(MAX_SOLVER_CANDIDATES);
  private readonly yHat = new Float32Array(CQT_NUM_BINS);
  private readonly obsBins = new Int16Array(MAX_SOLVER_CANDIDATES * MAX_HARMONICS);
  private readonly weights = new Float32Array(MAX_SOLVER_CANDIDATES * MAX_HARMONICS);
  private readonly colSums = new Float32Array(MAX_SOLVER_CANDIDATES);
  private readonly lowerEnergyAtBin = new Float32Array(CQT_NUM_BINS);

  public solve(
    whitenedSpectrum: Float32Array,
    candidates: SolverCandidateInput[],
    iterations = 14,
    sparsityLambda = 0.06,
    tiltComp?: Float32Array,
  ): SparseSolverResult {
    const K = Math.min(candidates.length, MAX_SOLVER_CANDIDATES);
    this.activations.fill(0);
    this.uncollidedRatio.fill(0);
    if (K === 0) {
      return { activations: this.activations, uncollidedRatio: this.uncollidedRatio, maxActivation: 0 };
    }

    // 1. Build sparse dictionary entries (bin index + tilt-consistent template weight) & initialize activations
    const obsBins = this.obsBins;
    const weights = this.weights;
    const colSums = this.colSums;

    for (let k = 0; k < K; k++) {
      const c = candidates[k];
      const tmpl = c.midi <= 59 ? BASS_TEMPLATE : TREBLE_TEMPLATE;
      const b0 = Math.round(c.partialBins[0]);
      const tilt0 =
        tiltComp && b0 >= 0 && b0 < CQT_NUM_BINS ? Math.max(1e-6, tiltComp[b0]) : 1.0;
      let sumW = 0;
      const base = k * MAX_HARMONICS;
      for (let n = 0; n < MAX_HARMONICS; n++) {
        const b = Math.round(c.partialBins[n]);
        if (b >= 1 && b < CQT_NUM_BINS - 1) {
          obsBins[base + n] = b;
          const tiltRatio = tiltComp ? tiltComp[b] / tilt0 : 1.0;
          const w = tmpl[n] * tiltRatio;
          weights[base + n] = w;
          sumW += w;
        } else {
          obsBins[base + n] = -1;
          weights[base + n] = 0;
        }
      }
      colSums[k] = sumW + sparsityLambda;
      this.activations[k] = Math.max(1e-4, c.initialSalience);
    }

    // 2. Run KL-divergence (β = 1) multiplicative updates with L1 sparsity
    const yHat = this.yHat;
    const eps = 1e-7;

    for (let it = 0; it < iterations; it++) {
      // Zero only the bins touched by our K candidates
      for (let k = 0; k < K; k++) {
        const base = k * MAX_HARMONICS;
        for (let n = 0; n < MAX_HARMONICS; n++) {
          const b = obsBins[base + n];
          if (b >= 0) yHat[b] = eps;
        }
      }

      // Forward pass: Y_hat = W * a
      for (let k = 0; k < K; k++) {
        const ak = this.activations[k];
        if (ak <= 1e-7) continue;
        const base = k * MAX_HARMONICS;
        for (let n = 0; n < MAX_HARMONICS; n++) {
          const b = obsBins[base + n];
          if (b >= 0) {
            yHat[b] += weights[base + n] * ak;
          }
        }
      }

      // Multiplicative KL update: a_k *= (sum_n W_{k,n} * Y[b] / Y_hat[b]) / (sum_n W_{k,n} + lambda)
      for (let k = 0; k < K; k++) {
        const ak = this.activations[k];
        if (ak <= 1e-7) continue;
        const base = k * MAX_HARMONICS;
        let num = 0;
        for (let n = 0; n < MAX_HARMONICS; n++) {
          const b = obsBins[base + n];
          if (b >= 0) {
            // Take local peak within ±1 bin (handles slight ±25¢ inharmonicity spread cleanly)
            const yObs = Math.max(
              whitenedSpectrum[b - 1],
              whitenedSpectrum[b],
              whitenedSpectrum[b + 1],
            );
            num += weights[base + n] * (yObs / yHat[b]);
          }
        }
        const nextAk = ak * (num / colSums[k]);
        this.activations[k] = nextAk > 1e-7 ? nextAk : 0;
      }
    }

    // 3. Compute max activation & uncollided-partial support ratio for each candidate
    let maxAct = 0;
    for (let k = 0; k < K; k++) {
      if (this.activations[k] > maxAct) maxAct = this.activations[k];
    }

    // Measure how much of candidate k's observed partial energy sits on bins NOT explained
    // by strictly lower-pitch candidates (Benetos & Dixon uncollided-partial evidence!)
    for (let k = 0; k < K; k++) {
      const c = candidates[k];
      const base = k * MAX_HARMONICS;
      // Clear bins for this candidate
      for (let n = 0; n < MAX_HARMONICS; n++) {
        const b = obsBins[base + n];
        if (b >= 0) {
          this.lowerEnergyAtBin[b] = 0;
          if (b > 0) this.lowerEnergyAtBin[b - 1] = 0;
          if (b + 1 < CQT_NUM_BINS) this.lowerEnergyAtBin[b + 1] = 0;
        }
      }
      // Accumulate predicted partial energy from all strictly lower-pitch candidates
      for (let j = 0; j < K; j++) {
        if (candidates[j].midi >= c.midi) continue;
        const aj = this.activations[j];
        if (aj <= 1e-5) continue;
        const jBase = j * MAX_HARMONICS;
        for (let m = 0; m < MAX_HARMONICS; m++) {
          const jb = obsBins[jBase + m];
          if (jb >= 0) {
            const contrib = weights[jBase + m] * aj;
            this.lowerEnergyAtBin[jb] += contrib;
          }
        }
      }
      let uncollidedSum = 0;
      let totalSum = 0;
      for (let n = 0; n < MAX_HARMONICS; n++) {
        const b = obsBins[base + n];
        if (b < 0) continue;
        const yObs = Math.max(
          whitenedSpectrum[b - 1],
          whitenedSpectrum[b],
          whitenedSpectrum[b + 1],
        );
        const lowExplained = Math.max(
          this.lowerEnergyAtBin[b - 1],
          this.lowerEnergyAtBin[b],
          this.lowerEnergyAtBin[b + 1],
        );
        totalSum += yObs;
        if (yObs > lowExplained * 1.15) {
          uncollidedSum += yObs - lowExplained;
        }
      }
      this.uncollidedRatio[k] = totalSum > 1e-6 ? Math.min(1, uncollidedSum / totalSum) : 0;
    }

    return {
      activations: this.activations,
      uncollidedRatio: this.uncollidedRatio,
      maxActivation: maxAct,
    };
  }
}
