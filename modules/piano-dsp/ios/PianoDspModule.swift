import Accelerate
import ExpoModulesCore
import Foundation

private let kCqtNumBins = 243
private let kCqtBaseMidi = 35
private let kCqtBinsPerSemitone = 3
private let kCqtBinsPerOctave = 36
private let kOneOctaveHalf = 18

private let kLowWindowSize = 8192
private let kLowDecimSamples = 2048
private let kLowFftSize = 4096
private let kLowLog2N: vDSP_Length = 12 // 2^12 = 4096 (2x zero-padded -> 2.93 Hz/bin @ 48 kHz!)

private let kHighWindowSize = 2048
private let kHighFftSize = 4096
private let kHighLog2N: vDSP_Length = 12 // 2^12 = 4096

private let kCrossoverLowHz: Float = 450.0
private let kCrossoverHighHz: Float = 456.0
private let kLogToDb: Float = 20.0 / Float(log(10.0))

private let kNeuralPitches = 61
private let kNeuralInDim = 24
private let kNeuralH1Dim = 24
private let kNeuralLatTaps = 5
private let kNeuralLatInDim = 120 // 5 * 24
private let kNeuralH2Dim = 16
private let kNeuralOutDim = 3
private let kNeuralLatOffsets: [Int] = [-12, -1, 0, 1, 12]

// Tier 1.5 Causal Temporal GRU constants (remora-tier1-v2.0, 11,875 params, 0 ms lookahead)
private let kT1InDim = 28
private let kT1H1Dim = 24
private let kT1LatTaps = 9
private let kT1LatOffsets: [Int] = [-24, -19, -12, -2, -1, 0, 1, 2, 12]
private let kT1LatInDim = 216 // 9 * 24
private let kT1H2Dim = 24
private let kT1GruDim = 24
private let kT1GruGateDim = 72 // 3 * 24 ([r, z, n] PyTorch gate order)
private let kT1PostTaps = 6
private let kT1PostOffsets: [Int] = [-19, -12, -1, 0, 1, 12]
private let kT1PostInDim = 144 // 6 * 24
private let kT1H3Dim = 16

private final class NativeAccelerateCqtEngine {
  private var sampleRate: Float = 48000.0
  private var a4Hz: Float = 440.0
  private var hopScale: Float = 1.5
  private var fluxAlpha: Float = 0.25
  private var noiseAlphaFast: Float = 0.088
  private var noiseAlphaSlow: Float = 0.006
  private var nyquistLimit: Float = 23040.0
  private var lowSpecLimit: Int = 300
  private var highSpecLimit: Int = 700

  private var lowFftSetup: FFTSetup?
  private var highFftSetup: FFTSetup?

  // Combined windows matching LogFreqCqtAnalyzer * RealFFT double-Hann windowing
  private var lowCombinedWindow = [Float](repeating: 0, count: kLowDecimSamples)
  private var highCombinedWindow = [Float](repeating: 0, count: kHighWindowSize)
  private var lowMagScale: Float = 1.0
  private var highMagScale: Float = 1.0

  // Scratch buffers (zero allocations per hop)
  private var lowFrame = [Float](repeating: 0, count: kLowFftSize)
  private var highFrame = [Float](repeating: 0, count: kHighFftSize)
  private var lowSplitR = [Float](repeating: 0, count: kLowFftSize / 2)
  private var lowSplitI = [Float](repeating: 0, count: kLowFftSize / 2)
  private var highSplitR = [Float](repeating: 0, count: kHighFftSize / 2)
  private var highSplitI = [Float](repeating: 0, count: kHighFftSize / 2)
  private var lowMag = [Float](repeating: 0, count: kLowFftSize / 2)
  private var highMag = [Float](repeating: 0, count: kHighFftSize / 2)

  // Precomputed CQT lookup tables
  private var binFreqs = [Float](repeating: 0, count: kCqtNumBins)
  private var lowBinPos = [Float](repeating: 0, count: kCqtNumBins)
  private var highBinPos = [Float](repeating: 0, count: kCqtNumBins)
  private var highBlend = [Float](repeating: 0, count: kCqtNumBins)
  private var tiltComp = [Float](repeating: 1, count: kCqtNumBins)

  // Temporal CQT state
  private var prevRaw = [Float](repeating: 0, count: kCqtNumBins)
  private var noiseFloor = [Float](repeating: 0.0006, count: kCqtNumBins)
  private var medianScratch = [Float](repeating: 0, count: 8)
  private var emaNoiseRms: Float = 0.0025
  private var emaFlux: Float = 0.0
  private var frameCount: Int = 0
  private var configured = false

  // Legacy 1-frame MLP buffers
  private var neuralWeightsReady = false
  private var w1T = [Float](repeating: 0, count: kNeuralInDim * kNeuralH1Dim)
  private var b1Cached = [Float](repeating: 0, count: kNeuralH1Dim)
  private var h1Buf = [Float](repeating: 0, count: kNeuralPitches * kNeuralH1Dim)
  private var latInBuf = [Float](repeating: 0, count: kNeuralPitches * kNeuralLatInDim)
  private var wLatT = [Float](repeating: 0, count: kNeuralLatInDim * kNeuralH2Dim)
  private var bLatCached = [Float](repeating: 0, count: kNeuralH2Dim)
  private var h2Buf = [Float](repeating: 0, count: kNeuralPitches * kNeuralH2Dim)
  private var wOutT = [Float](repeating: 0, count: kNeuralH2Dim * kNeuralOutDim)
  private var bOutCached = [Float](repeating: 0, count: kNeuralOutDim)
  private var logitsBuf = [Float](repeating: 0, count: kNeuralPitches * kNeuralOutDim)

  // Tier 1.5 Causal GRU weights & matmul scratch buffers (zero allocations per hop, <0.15ms via vDSP_mmul)
  private var t1WeightsReady = false
  private var t1W1T = [Float](repeating: 0, count: kT1InDim * kT1H1Dim)
  private var t1B1 = [Float](repeating: 0, count: kT1H1Dim)
  private var t1WLatT = [Float](repeating: 0, count: kT1LatInDim * kT1H2Dim)
  private var t1BLat = [Float](repeating: 0, count: kT1H2Dim)
  private var t1WGruXT = [Float](repeating: 0, count: kT1H2Dim * kT1GruGateDim)
  private var t1BGruX = [Float](repeating: 0, count: kT1GruGateDim)
  private var t1WGruHT = [Float](repeating: 0, count: kT1GruDim * kT1GruGateDim)
  private var t1BGruH = [Float](repeating: 0, count: kT1GruGateDim)
  private var t1WPostT = [Float](repeating: 0, count: kT1PostInDim * kT1H3Dim)
  private var t1BPost = [Float](repeating: 0, count: kT1H3Dim)
  private var t1WOutT = [Float](repeating: 0, count: kT1H3Dim * kNeuralOutDim)
  private var t1BOut = [Float](repeating: 0, count: kNeuralOutDim)

  private var t1H1 = [Float](repeating: 0, count: kNeuralPitches * kT1H1Dim)
  private var t1LatIn = [Float](repeating: 0, count: kNeuralPitches * kT1LatInDim)
  private var t1H2 = [Float](repeating: 0, count: kNeuralPitches * kT1H2Dim)
  private var t1GruXProj = [Float](repeating: 0, count: kNeuralPitches * kT1GruGateDim)
  private var t1GruHProj = [Float](repeating: 0, count: kNeuralPitches * kT1GruGateDim)
  private var t1PostIn = [Float](repeating: 0, count: kNeuralPitches * kT1PostInDim)
  private var t1H3 = [Float](repeating: 0, count: kNeuralPitches * kT1H3Dim)
  private var t1Logits = [Float](repeating: 0, count: kNeuralPitches * kNeuralOutDim)

  init() {
    self.lowFftSetup = vDSP_create_fftsetup(kLowLog2N, FFTRadix(kFFTRadix2))
    self.highFftSetup = vDSP_create_fftsetup(kHighLog2N, FFTRadix(kFFTRadix2))
    configure(sampleRate: 48000.0, a4Hz: 440.0, hopSize: 768)
  }

  deinit {
    if let setup = lowFftSetup {
      vDSP_destroy_fftsetup(setup)
    }
    if let setup = highFftSetup {
      vDSP_destroy_fftsetup(setup)
    }
  }

  func configure(sampleRate: Double, a4Hz: Double, hopSize: Int) {
    let sr = Float(max(8000.0, sampleRate))
    let a4 = Float(max(400.0, min(480.0, a4Hz)))
    let hop = max(128, hopSize)

    self.sampleRate = sr
    self.a4Hz = a4
    self.hopScale = max(0.25, Float(hop) / 512.0)
    self.fluxAlpha = 1.0 - powf(1.0 - 0.18, self.hopScale)
    self.noiseAlphaFast = 1.0 - powf(1.0 - 0.06, self.hopScale)
    self.noiseAlphaSlow = 1.0 - powf(1.0 - 0.004, self.hopScale)
    self.nyquistLimit = sr * 0.48

    // Match LogFreqCqtAnalyzer * RealFFT(4096, 2048) double-Hann windowing & exact normalization
    var sumHannLow: Double = 0.0
    for i in 0..<kLowDecimSamples {
      let h = 0.5 * (1.0 - cos((2.0 * Double.pi * Double(i)) / Double(kLowDecimSamples - 1)))
      sumHannLow += h
      lowCombinedWindow[i] = Float((1.0 / 16.0) * h * h)
    }
    // vDSP_fft_zrip returns 2x standard DFT magnitude, so multiply by 0.5 * (2.0 / sumHann) = 1.0 / sumHann
    self.lowMagScale = Float(1.0 / sumHannLow)

    var sumHannHigh: Double = 0.0
    for i in 0..<kHighFftSize {
      let h4096 = 0.5 * (1.0 - cos((2.0 * Double.pi * Double(i)) / Double(kHighFftSize - 1)))
      sumHannHigh += h4096
      if i < kHighWindowSize {
        let h2048 = 0.5 * (1.0 - cos((2.0 * Double.pi * Double(i)) / Double(kHighWindowSize - 1)))
        highCombinedWindow[i] = Float(2.0 * h2048 * h4096)
      }
    }
    self.highMagScale = Float(1.0 / sumHannHigh)

    // Zero-padded decimated low FFT bin width: (sr / 4) / 4096 = sr / 16384 (2.93 Hz/bin @ 48 kHz)
    let lowBinHz = sr / Float(4 * kLowFftSize)
    let highBinHz = sr / Float(kHighFftSize)
    self.lowSpecLimit = min(kLowFftSize / 2 - 2, Int(ceilf(750.0 / lowBinHz)) + 4)
    self.highSpecLimit = min(kHighFftSize / 2 - 2, Int(ceilf(7200.0 / highBinHz)) + 4)

    for b in 0..<kCqtNumBins {
      let midiFloat = Double(kCqtBaseMidi) + Double(b) / Double(kCqtBinsPerSemitone)
      let freq = Float(Double(a4) * pow(2.0, (midiFloat - 69.0) / 12.0))
      binFreqs[b] = freq
      lowBinPos[b] = freq / lowBinHz
      highBinPos[b] = freq / highBinHz

      if freq <= kCrossoverLowHz {
        highBlend[b] = 0.0
      } else if freq >= kCrossoverHighHz {
        highBlend[b] = 1.0
      } else {
        let t = (freq - kCrossoverLowHz) / (kCrossoverHighHz - kCrossoverLowHz)
        highBlend[b] = 0.5 - 0.5 * cosf(Float.pi * t)
      }

      if freq > 500.0 {
        let octAbove = log2f(freq / 500.0)
        tiltComp[b] = min(2.8, powf(2.0, 0.5 * octAbove))
      } else {
        tiltComp[b] = 1.0
      }
    }

    reset()
    self.configured = true
  }

  func reset() {
    for b in 0..<kCqtNumBins {
      prevRaw[b] = 0.0
      noiseFloor[b] = 0.0006
    }
    emaNoiseRms = 0.0025
    emaFlux = 0.0
    frameCount = 0
  }

  func analyze(
    ringPtr: UnsafePointer<Float>,
    outRaw: UnsafeMutablePointer<Float>,
    outFastPreview: UnsafeMutablePointer<Float>,
    outLocalMedian: UnsafeMutablePointer<Float>,
    outWhitened: UnsafeMutablePointer<Float>,
    outSnrDb: UnsafeMutablePointer<Float>,
    outFluxDb: UnsafeMutablePointer<Float>,
    outScalars: UnsafeMutablePointer<Float>
  ) -> Bool {
    guard configured, let lowSetup = lowFftSetup, let highSetup = highFftSetup else {
      return false
    }

    frameCount += 1
    let highStart = kLowWindowSize - kHighWindowSize

    // 1. Hardware-vectorized RMS over latest 2048 samples via vDSP_svesq
    var sumSq: Float = 0.0
    vDSP_svesq(ringPtr.advanced(by: highStart), 1, &sumSq, vDSP_Length(kHighWindowSize))
    let rms = sqrtf(sumSq / Float(kHighWindowSize))
    let rmsDb = kLogToDb * logf(rms > 1e-6 ? rms : 1e-6)

    // Fast silence short-circuit (matching LogFreqCqtAnalyzer)
    if rms < 0.0004 {
      var hasOldAudio = false
      var i = 0
      while i < highStart {
        let s = ringPtr[i]
        if s > 0.0005 || s < -0.0005 {
          hasOldAudio = true
          break
        }
        i += 16
      }
      if !hasOldAudio {
        for b in 0..<kCqtNumBins {
          outRaw[b] = 0.0
          outFastPreview[b] = 0.0
          prevRaw[b] = 0.0
          outWhitened[b] = 0.0
          outFluxDb[b] = 0.0
          outSnrDb[b] = -20.0
          outLocalMedian[b] = 0.00045
        }
        emaNoiseRms = emaNoiseRms * (1.0 - noiseAlphaFast) + rms * noiseAlphaFast
        outScalars[0] = rms
        outScalars[1] = rmsDb
        outScalars[2] = -66.9
        outScalars[3] = 0.0
        outScalars[4] = 1.0
        return true
      }
    }

    // 2. 7-tap sinc^2 decimation 8192 -> 2048, zero-padded to 4096 + hardware vDSP_fft_zrip
    lowFrame[0] = 0.0
    let lastDecim = kLowDecimSamples - 1
    for k in 1..<lastDecim {
      let p = k << 2
      let filtered =
        ringPtr[p - 3] + ringPtr[p + 3] +
        2.0 * (ringPtr[p - 2] + ringPtr[p + 2]) +
        3.0 * (ringPtr[p - 1] + ringPtr[p + 1]) +
        4.0 * ringPtr[p]
      lowFrame[k] = filtered * lowCombinedWindow[k]
    }
    lowFrame[lastDecim] = 0.0
    lowFrame.withUnsafeMutableBufferPointer { lfBuf in
      var zero: Float = 0.0
      vDSP_vfill(&zero, lfBuf.baseAddress!.advanced(by: kLowDecimSamples), 1, vDSP_Length(kLowFftSize - kLowDecimSamples))
    }

    let lowHalf = kLowFftSize / 2
    lowSplitR.withUnsafeMutableBufferPointer { rBuf in
      lowSplitI.withUnsafeMutableBufferPointer { iBuf in
        var split = DSPSplitComplex(realp: rBuf.baseAddress!, imagp: iBuf.baseAddress!)
        lowFrame.withUnsafeBufferPointer { fBuf in
          fBuf.baseAddress!.withMemoryRebound(to: DSPComplex.self, capacity: lowHalf) { cPtr in
            vDSP_ctoz(cPtr, 2, &split, 1, vDSP_Length(lowHalf))
          }
        }
        vDSP_fft_zrip(lowSetup, &split, 1, kLowLog2N, FFTDirection(FFT_FORWARD))
        // DC bin magnitude: split.realp[0] holds 2 * Re(X[0]), split.imagp[0] holds Nyquist
        let dcMag = fabsf(split.realp[0]) * lowMagScale
        lowMag.withUnsafeMutableBufferPointer { mBuf in
          vDSP_zvmags(&split, 1, mBuf.baseAddress!, 1, vDSP_Length(lowSpecLimit))
          var count = Int32(lowSpecLimit)
          vvsqrtf(mBuf.baseAddress!, mBuf.baseAddress!, &count)
          var scale = lowMagScale
          vDSP_vsmul(mBuf.baseAddress!, 1, &scale, mBuf.baseAddress!, 1, vDSP_Length(lowSpecLimit))
          mBuf[0] = dcMag
        }
      }
    }

    // 3. Vectorized high windowing + zero-pad + hardware vDSP_fft_zrip (4096-pt)
    highFrame.withUnsafeMutableBufferPointer { hfBuf in
      vDSP_vmul(
        ringPtr.advanced(by: highStart),
        1,
        highCombinedWindow,
        1,
        hfBuf.baseAddress!,
        1,
        vDSP_Length(kHighWindowSize)
      )
      var zero: Float = 0.0
      vDSP_vfill(&zero, hfBuf.baseAddress!.advanced(by: kHighWindowSize), 1, vDSP_Length(kHighFftSize - kHighWindowSize))
    }

    let highHalf = kHighFftSize / 2
    highSplitR.withUnsafeMutableBufferPointer { rBuf in
      highSplitI.withUnsafeMutableBufferPointer { iBuf in
        var split = DSPSplitComplex(realp: rBuf.baseAddress!, imagp: iBuf.baseAddress!)
        highFrame.withUnsafeBufferPointer { fBuf in
          fBuf.baseAddress!.withMemoryRebound(to: DSPComplex.self, capacity: highHalf) { cPtr in
            vDSP_ctoz(cPtr, 2, &split, 1, vDSP_Length(highHalf))
          }
        }
        vDSP_fft_zrip(highSetup, &split, 1, kHighLog2N, FFTDirection(FFT_FORWARD))
        let dcMag = fabsf(split.realp[0]) * highMagScale
        highMag.withUnsafeMutableBufferPointer { mBuf in
          vDSP_zvmags(&split, 1, mBuf.baseAddress!, 1, vDSP_Length(highSpecLimit))
          var count = Int32(highSpecLimit)
          vvsqrtf(mBuf.baseAddress!, mBuf.baseAddress!, &count)
          var scale = highMagScale
          vDSP_vsmul(mBuf.baseAddress!, 1, &scale, mBuf.baseAddress!, 1, vDSP_Length(highSpecLimit))
          mBuf[0] = dcMag
        }
      }
    }

    // 4. Resample onto 36-bin/octave Constant-Q grid + spectral flux
    let lowLim = Float(lowSpecLimit - 2)
    let highLim = Float(highSpecLimit - 2)
    let hasPrev = frameCount > 1
    var posFluxSum: Float = 0.0

    for b in 0..<kCqtNumBins {
      if binFreqs[b] >= nyquistLimit {
        outRaw[b] = 0.0
        outFastPreview[b] = 0.0
        outFluxDb[b] = 0.0
        continue
      }
      let hb = highBlend[b]
      let tb = tiltComp[b]
      let hp = highBinPos[b]
      var fastVal: Float = 0.0
      if hp >= 1.0 && hp < highLim {
        let hk0 = Int(hp)
        fastVal = (highMag[hk0] + (hp - Float(hk0)) * (highMag[hk0 + 1] - highMag[hk0])) * tb
      }
      outFastPreview[b] = fastVal

      let val: Float
      if hb >= 1.0 {
        val = fastVal
      } else {
        let lp = lowBinPos[b]
        var lowVal: Float = 0.0
        if lp >= 1.0 && lp < lowLim {
          let lk0 = Int(lp)
          lowVal = (lowMag[lk0] + (lp - Float(lk0)) * (lowMag[lk0 + 1] - lowMag[lk0])) * tb
        }
        val = hb <= 0.0 ? lowVal : lowVal * (1.0 - hb) + fastVal * hb
      }
      outRaw[b] = val

      let prev = prevRaw[b]
      if b >= 3 && b <= 210 {
        let diff = val - prev
        if diff > 0.0 {
          posFluxSum += diff
        }
      }
      outFluxDb[b] = hasPrev ? kLogToDb * logf((val + 1e-5) / (prev + 1e-5)) : 0.0
    }

    let globalFluxRatio: Float = emaFlux > 1e-5 ? posFluxSum / emaFlux : 1.0
    emaFlux = emaFlux == 0.0 ? posFluxSum : emaFlux * (1.0 - fluxAlpha) + posFluxSum * fluxAlpha

    // 5. Adaptive noise floor & 1-octave 15th-percentile whitening
    if rms < emaNoiseRms * 2.2 {
      let a = noiseAlphaFast
      let oneMinusA = 1.0 - a
      emaNoiseRms = emaNoiseRms * oneMinusA + rms * a
      for b in 0..<kCqtNumBins {
        noiseFloor[b] = noiseFloor[b] * oneMinusA + outRaw[b] * a
      }
    } else {
      let aSlow = noiseAlphaSlow
      let oneMinusSlow = 1.0 - aSlow
      for b in 0..<kCqtNumBins {
        let rv = outRaw[b]
        let nfb = noiseFloor[b]
        noiseFloor[b] = rv < nfb ? nfb * 0.92 + rv * 0.08 : nfb * oneMinusSlow + rv * aSlow
      }
    }

    var tonalEnergy: Float = 0.0
    var totalEnergy: Float = 0.0
    var avgFloor: Float = 0.0
    let minAbsFloor: Float = 0.00045

    for b in 0..<kCqtNumBins {
      let lo = b > kOneOctaveHalf ? b - kOneOctaveHalf : 0
      let hi = b + kOneOctaveHalf < kCqtNumBins ? b + kOneOctaveHalf : kCqtNumBins - 1
      let n = hi - lo + 1
      let targetRank = Int(Float(n) * 0.15)

      medianScratch[0] = outRaw[lo]
      if targetRank >= 1 {
        for m in 1...targetRank {
          let key = outRaw[lo + m]
          var j = m - 1
          while j >= 0 && medianScratch[j] > key {
            medianScratch[j + 1] = medianScratch[j]
            j -= 1
          }
          medianScratch[j + 1] = key
        }
      }
      var worst = medianScratch[targetRank]
      if lo + targetRank + 1 <= hi {
        for k in (lo + targetRank + 1)...hi {
          let key = outRaw[k]
          if key >= worst { continue }
          var j = targetRank - 1
          while j >= 0 && medianScratch[j] > key {
            medianScratch[j + 1] = medianScratch[j]
            j -= 1
          }
          medianScratch[j + 1] = key
          worst = medianScratch[targetRank]
        }
      }

      let nfScaled = noiseFloor[b] * 1.15
      var baseline = worst > nfScaled ? worst : nfScaled
      if baseline < minAbsFloor { baseline = minAbsFloor }
      outLocalMedian[b] = baseline

      let v = outRaw[b]
      let excess = v > baseline ? v - baseline : 0.0
      outWhitened[b] = excess
      let binSnr = kLogToDb * logf((v + 1e-6) / (baseline + 1e-6))
      outSnrDb[b] = binSnr

      if b >= 3 && b <= 195 {
        totalEnergy += v
        if binSnr >= 6.0 {
          tonalEnergy += excess
        }
        avgFloor += baseline
      }
    }

    for b in 0..<kCqtNumBins {
      prevRaw[b] = outRaw[b]
    }

    let avgFloorNorm = avgFloor / 193.0
    let noiseFloorDb = kLogToDb * logf(avgFloorNorm > 1e-6 ? avgFloorNorm : 1e-6)
    let tonalityScore = totalEnergy > 1e-5 ? min(1.0, tonalEnergy / totalEnergy) : 0.0

    outScalars[0] = rms
    outScalars[1] = rmsDb
    outScalars[2] = noiseFloorDb
    outScalars[3] = tonalityScore
    outScalars[4] = globalFluxRatio
    return true
  }

  func setNeuralWeights(
    w1: UnsafePointer<Float>,
    b1: UnsafePointer<Float>,
    wLat: UnsafePointer<Float>,
    bLat: UnsafePointer<Float>,
    wOut: UnsafePointer<Float>,
    bOut: UnsafePointer<Float>
  ) {
    vDSP_mtrans(w1, 1, &w1T, 1, vDSP_Length(kNeuralInDim), vDSP_Length(kNeuralH1Dim))
    vDSP_mtrans(wLat, 1, &wLatT, 1, vDSP_Length(kNeuralLatInDim), vDSP_Length(kNeuralH2Dim))
    vDSP_mtrans(wOut, 1, &wOutT, 1, vDSP_Length(kNeuralH2Dim), vDSP_Length(kNeuralOutDim))
    for i in 0..<kNeuralH1Dim { b1Cached[i] = b1[i] }
    for i in 0..<kNeuralH2Dim { bLatCached[i] = bLat[i] }
    for i in 0..<kNeuralOutDim { bOutCached[i] = bOut[i] }
    neuralWeightsReady = true
  }

  /// Hardware vDSP_mmul (Apple Silicon AMX / NEON) accelerated forward pass for NeuralPolyphonicHead.
  func runNeuralForward(
    features: UnsafePointer<Float>,
    pitchBias: UnsafePointer<Float>,
    outProbs: UnsafeMutablePointer<Float>
  ) -> Bool {
    guard neuralWeightsReady else { return false }

    // 1. Layer 1: h1 = ReLU(features [61 x 24] * W1^T [24 x 24] + b1)
    vDSP_mmul(
      features, 1,
      w1T, 1,
      &h1Buf, 1,
      vDSP_Length(kNeuralPitches),
      vDSP_Length(kNeuralH1Dim),
      vDSP_Length(kNeuralInDim)
    )
    for p in 0..<kNeuralPitches {
      let base = p * kNeuralH1Dim
      for j in 0..<kNeuralH1Dim {
        let v = h1Buf[base + j] + b1Cached[j]
        h1Buf[base + j] = v > 0.0 ? v : 0.0
      }
    }

    // 2. Gather 5-tap Lateral Pitch Context [-12, -1, 0, +1, +12] into latInBuf [61 x 120]
    for p in 0..<kNeuralPitches {
      let dstRow = p * kNeuralLatInDim
      for t in 0..<kNeuralLatTaps {
        let np = p + kNeuralLatOffsets[t]
        let dstOff = dstRow + t * kNeuralH1Dim
        if np >= 0 && np < kNeuralPitches {
          let srcOff = np * kNeuralH1Dim
          for j in 0..<kNeuralH1Dim {
            latInBuf[dstOff + j] = h1Buf[srcOff + j]
          }
        } else {
          for j in 0..<kNeuralH1Dim {
            latInBuf[dstOff + j] = 0.0
          }
        }
      }
    }

    // 3. Layer 2: h2 = ReLU(latInBuf [61 x 120] * W_lat^T [120 x 16] + b_lat)
    vDSP_mmul(
      latInBuf, 1,
      wLatT, 1,
      &h2Buf, 1,
      vDSP_Length(kNeuralPitches),
      vDSP_Length(kNeuralH2Dim),
      vDSP_Length(kNeuralLatInDim)
    )
    for p in 0..<kNeuralPitches {
      let base = p * kNeuralH2Dim
      for k in 0..<kNeuralH2Dim {
        let v = h2Buf[base + k] + bLatCached[k]
        h2Buf[base + k] = v > 0.0 ? v : 0.0
      }
    }

    // 4. Layer 3: logits = h2 [61 x 16] * W_out^T [16 x 3] + b_out + pitchBias -> sigmoid
    vDSP_mmul(
      h2Buf, 1,
      wOutT, 1,
      &logitsBuf, 1,
      vDSP_Length(kNeuralPitches),
      vDSP_Length(kNeuralOutDim),
      vDSP_Length(kNeuralH2Dim)
    )
    let b0 = bOutCached[0]
    let b1o = bOutCached[1]
    let b2o = bOutCached[2]
    for p in 0..<kNeuralPitches {
      let o = p * kNeuralOutDim
      let pb = pitchBias[p]
      outProbs[o] = Self.sigmoid(logitsBuf[o] + b0 + pb)
      outProbs[o + 1] = Self.sigmoid(logitsBuf[o + 1] + b1o + pb)
      outProbs[o + 2] = Self.sigmoid(logitsBuf[o + 2] + b2o)
    }
    return true
  }

  func setTier1NeuralWeights(
    w1: UnsafePointer<Float>,
    b1: UnsafePointer<Float>,
    wLat: UnsafePointer<Float>,
    bLat: UnsafePointer<Float>,
    wGruX: UnsafePointer<Float>,
    bGruX: UnsafePointer<Float>,
    wGruH: UnsafePointer<Float>,
    bGruH: UnsafePointer<Float>,
    wPost: UnsafePointer<Float>,
    bPost: UnsafePointer<Float>,
    wOut: UnsafePointer<Float>,
    bOut: UnsafePointer<Float>
  ) {
    vDSP_mtrans(w1, 1, &t1W1T, 1, vDSP_Length(kT1InDim), vDSP_Length(kT1H1Dim))
    vDSP_mtrans(wLat, 1, &t1WLatT, 1, vDSP_Length(kT1LatInDim), vDSP_Length(kT1H2Dim))
    vDSP_mtrans(wGruX, 1, &t1WGruXT, 1, vDSP_Length(kT1H2Dim), vDSP_Length(kT1GruGateDim))
    vDSP_mtrans(wGruH, 1, &t1WGruHT, 1, vDSP_Length(kT1GruDim), vDSP_Length(kT1GruGateDim))
    vDSP_mtrans(wPost, 1, &t1WPostT, 1, vDSP_Length(kT1PostInDim), vDSP_Length(kT1H3Dim))
    vDSP_mtrans(wOut, 1, &t1WOutT, 1, vDSP_Length(kT1H3Dim), vDSP_Length(kNeuralOutDim))
    for i in 0..<kT1H1Dim { t1B1[i] = b1[i] }
    for i in 0..<kT1H2Dim { t1BLat[i] = bLat[i] }
    for i in 0..<kT1GruGateDim { t1BGruX[i] = bGruX[i]; t1BGruH[i] = bGruH[i] }
    for i in 0..<kT1H3Dim { t1BPost[i] = bPost[i] }
    for i in 0..<kNeuralOutDim { t1BOut[i] = bOut[i] }
    t1WeightsReady = true
  }

  /// Hardware vDSP_mmul (Apple Silicon AMX/NEON) accelerated Tier 1.5 Causal GRU forward pass (<0.15ms/hop!).
  /// Updates `gruHInOut` in place from h_{t-1} -> h_t and writes 61x3 [frame, onset, speech] probs to `outProbs`.
  func runTier1NeuralForward(
    features: UnsafePointer<Float>,
    gruHInOut: UnsafeMutablePointer<Float>,
    pitchBias: UnsafePointer<Float>,
    outProbs: UnsafeMutablePointer<Float>
  ) -> Bool {
    guard t1WeightsReady else { return false }

    // Layer 1: h1 = ReLU(features [61 x 28] * W1^T [28 x 24] + b1)
    vDSP_mmul(
      features, 1,
      t1W1T, 1,
      &t1H1, 1,
      vDSP_Length(kNeuralPitches),
      vDSP_Length(kT1H1Dim),
      vDSP_Length(kT1InDim)
    )
    for p in 0..<kNeuralPitches {
      let base = p * kT1H1Dim
      for j in 0..<kT1H1Dim {
        let v = t1H1[base + j] + t1B1[j]
        t1H1[base + j] = v > 0.0 ? v : 0.0
      }
    }

    // Layer 2: 9-tap Lateral Pitch Context [-24,-19,-12,-2,-1,0,+1,+2,+12] + Residual -> h2 [61 x 24]
    for p in 0..<kNeuralPitches {
      let dstRow = p * kT1LatInDim
      for t in 0..<kT1LatTaps {
        let np = p + kT1LatOffsets[t]
        let dstOff = dstRow + t * kT1H1Dim
        if np >= 0 && np < kNeuralPitches {
          let srcOff = np * kT1H1Dim
          for j in 0..<kT1H1Dim { t1LatIn[dstOff + j] = t1H1[srcOff + j] }
        } else {
          for j in 0..<kT1H1Dim { t1LatIn[dstOff + j] = 0.0 }
        }
      }
    }
    vDSP_mmul(
      t1LatIn, 1,
      t1WLatT, 1,
      &t1H2, 1,
      vDSP_Length(kNeuralPitches),
      vDSP_Length(kT1H2Dim),
      vDSP_Length(kT1LatInDim)
    )
    for p in 0..<kNeuralPitches {
      let base = p * kT1H2Dim
      for k in 0..<kT1H2Dim {
        let v = t1H2[base + k] + t1BLat[k] + t1H1[base + k]
        t1H2[base + k] = v > 0.0 ? v : 0.0
      }
    }

    // Layer 3: Causal Per-Pitch GRU (24 -> 24, batched across all 61 pitches via vDSP_mmul!)
    vDSP_mmul(
      t1H2, 1,
      t1WGruXT, 1,
      &t1GruXProj, 1,
      vDSP_Length(kNeuralPitches),
      vDSP_Length(kT1GruGateDim),
      vDSP_Length(kT1H2Dim)
    )
    vDSP_mmul(
      gruHInOut, 1,
      t1WGruHT, 1,
      &t1GruHProj, 1,
      vDSP_Length(kNeuralPitches),
      vDSP_Length(kT1GruGateDim),
      vDSP_Length(kT1GruDim)
    )
    for p in 0..<kNeuralPitches {
      let gBase = p * kT1GruGateDim
      let hBase = p * kT1GruDim
      for j in 0..<kT1GruDim {
        let jZ = kT1GruDim + j
        let jN = 2 * kT1GruDim + j
        let r = Self.sigmoid(t1GruXProj[gBase + j] + t1BGruX[j] + t1GruHProj[gBase + j] + t1BGruH[j])
        let z = Self.sigmoid(t1GruXProj[gBase + jZ] + t1BGruX[jZ] + t1GruHProj[gBase + jZ] + t1BGruH[jZ])
        let nh = t1GruHProj[gBase + jN] + t1BGruH[jN]
        let n = tanhf(t1GruXProj[gBase + jN] + t1BGruX[jN] + r * nh)
        let hPrev = gruHInOut[hBase + j]
        gruHInOut[hBase + j] = (1.0 - z) * n + z * hPrev
      }
    }

    // Layer 4: 6-tap Post-GRU Cross-Pitch Context [-19,-12,-1,0,+1,+12] -> h3 [61 x 16]
    for p in 0..<kNeuralPitches {
      let dstRow = p * kT1PostInDim
      for t in 0..<kT1PostTaps {
        let np = p + kT1PostOffsets[t]
        let dstOff = dstRow + t * kT1GruDim
        if np >= 0 && np < kNeuralPitches {
          let srcOff = np * kT1GruDim
          for j in 0..<kT1GruDim { t1PostIn[dstOff + j] = gruHInOut[srcOff + j] }
        } else {
          for j in 0..<kT1GruDim { t1PostIn[dstOff + j] = 0.0 }
        }
      }
    }
    vDSP_mmul(
      t1PostIn, 1,
      t1WPostT, 1,
      &t1H3, 1,
      vDSP_Length(kNeuralPitches),
      vDSP_Length(kT1H3Dim),
      vDSP_Length(kT1PostInDim)
    )
    for p in 0..<kNeuralPitches {
      let base = p * kT1H3Dim
      for k in 0..<kT1H3Dim {
        let v = t1H3[base + k] + t1BPost[k]
        t1H3[base + k] = v > 0.0 ? v : 0.0
      }
    }

    // Layer 5: Multi-Task Output Head [61 x 16] * W_out^T [16 x 3] + b_out + pitchBias -> sigmoid
    vDSP_mmul(
      t1H3, 1,
      t1WOutT, 1,
      &t1Logits, 1,
      vDSP_Length(kNeuralPitches),
      vDSP_Length(kNeuralOutDim),
      vDSP_Length(kT1H3Dim)
    )
    let b0 = t1BOut[0]
    let b1o = t1BOut[1]
    let b2o = t1BOut[2]
    for p in 0..<kNeuralPitches {
      let o = p * kNeuralOutDim
      let pb = pitchBias[p]
      outProbs[o] = Self.sigmoid(t1Logits[o] + b0 + pb)
      outProbs[o + 1] = Self.sigmoid(t1Logits[o + 1] + b1o + pb)
      outProbs[o + 2] = Self.sigmoid(t1Logits[o + 2] + b2o)
    }
    return true
  }

  @inline(__always)
  private static func sigmoid(_ x: Float) -> Float {
    if x > 16.0 { return 1.0 - 1e-7 }
    if x < -16.0 { return 1e-7 }
    return 1.0 / (1.0 + expf(-x))
  }
}

private final class NativeQaAudioRing {
  private let lock = NSLock()
  private let maxRingSeconds = 15
  private let maxSessionSeconds = 180
  private var sampleRate: Int = 48000
  private var ring: [Int16]
  private var ringWrite: Int = 0
  private var ringFilled: Int = 0

  private var sessionRecording = false
  private var sessionBuf: [Int16] = []

  init() {
    self.ring = [Int16](repeating: 0, count: 48000 * 15)
  }

  func append(samples: UnsafePointer<Float>, count: Int, sampleRate sr: Int) {
    guard count > 0 else { return }
    lock.lock()
    defer { lock.unlock() }

    let validSr = max(8000, sr)
    let targetCap = validSr * maxRingSeconds
    if validSr != self.sampleRate || ring.count != targetCap {
      self.sampleRate = validSr
      self.ring = [Int16](repeating: 0, count: targetCap)
      self.ringWrite = 0
      self.ringFilled = 0
    }

    let cap = ring.count
    let maxSess = validSr * maxSessionSeconds
    if sessionRecording && sessionBuf.capacity < min(maxSess, sessionBuf.count + count) {
      sessionBuf.reserveCapacity(min(maxSess, max(sessionBuf.count + count, validSr * 10)))
    }

    for i in 0..<count {
      let clamped = max(-1.0, min(1.0, samples[i]))
      let s16 = Int16(clamped * 32767.0)
      ring[ringWrite] = s16
      ringWrite += 1
      if ringWrite >= cap { ringWrite = 0 }
      if ringFilled < cap { ringFilled += 1 }
      if sessionRecording && sessionBuf.count < maxSess {
        sessionBuf.append(s16)
      }
    }
  }

  func startSession(sampleRate sr: Int) {
    lock.lock()
    defer { lock.unlock() }
    self.sampleRate = max(8000, sr)
    self.sessionBuf.removeAll(keepingCapacity: true)
    self.sessionRecording = true
  }

  func stopSession() {
    lock.lock()
    defer { lock.unlock() }
    self.sessionRecording = false
  }

  func exportWav(seconds: Double, metadataJson: String, useSessionBuffer: Bool) throws -> [String: Any] {
    lock.lock()
    let sr = self.sampleRate
    var pcm: [Int16]
    if useSessionBuffer && !sessionBuf.isEmpty {
      pcm = sessionBuf
      sessionRecording = false
    } else {
      let reqSamples = min(ringFilled, max(sr, Int(seconds * Double(sr))))
      pcm = [Int16](repeating: 0, count: reqSamples)
      if reqSamples > 0 {
        let cap = ring.count
        var readIdx = (ringWrite - reqSamples + cap) % cap
        for i in 0..<reqSamples {
          pcm[i] = ring[readIdx]
          readIdx += 1
          if readIdx >= cap { readIdx = 0 }
        }
      }
    }
    lock.unlock()

    let stamp = Int(Date().timeIntervalSince1970)
    let prefix = useSessionBuffer ? "piano-remora-dual-session" : "piano-remora-qa-clip"
    let dir = FileManager.default.temporaryDirectory
    let wavUrl = dir.appendingPathComponent("\(prefix)-\(stamp).wav")
    let jsonUrl = dir.appendingPathComponent("\(prefix)-\(stamp).json")

    let wavData = Self.encodePcm16Wav(samples: pcm, sampleRate: sr, metadataJson: metadataJson)
    try wavData.write(to: wavUrl, options: .atomic)
    try metadataJson.data(using: .utf8)?.write(to: jsonUrl, options: .atomic)

    return [
      "wavPath": wavUrl.absoluteString,
      "jsonPath": jsonUrl.absoluteString,
      "durationSec": Double(pcm.count) / Double(max(1, sr)),
      "sampleCount": pcm.count,
      "sampleRate": sr
    ]
  }

  private static func encodePcm16Wav(samples: [Int16], sampleRate: Int, metadataJson: String) -> Data {
    let numChannels: UInt16 = 1
    let bitsPerSample: UInt16 = 16
    let byteRate = UInt32(sampleRate) * UInt32(numChannels) * UInt32(bitsPerSample / 8)
    let blockAlign = numChannels * (bitsPerSample / 8)
    let dataBytes = UInt32(samples.count * 2)
    let metaBytes = metadataJson.data(using: .utf8) ?? Data()
    let hasMeta = !metaBytes.isEmpty
    let metaPaddedLen = metaBytes.count + (metaBytes.count & 1)
    let extraChunkBytes: UInt32 = hasMeta ? UInt32(8 + metaPaddedLen) : 0
    let riffSize = UInt32(36) + dataBytes + extraChunkBytes

    var data = Data(capacity: 44 + Int(dataBytes) + Int(extraChunkBytes))
    data.append(contentsOf: [0x52, 0x49, 0x46, 0x46]) // RIFF
    var leRiff = riffSize.littleEndian
    data.append(Data(bytes: &leRiff, count: 4))
    data.append(contentsOf: [0x57, 0x41, 0x56, 0x45]) // WAVE
    data.append(contentsOf: [0x66, 0x6D, 0x74, 0x20]) // fmt 
    var subchunk1: UInt32 = UInt32(16).littleEndian
    data.append(Data(bytes: &subchunk1, count: 4))
    var audioFmt: UInt16 = UInt16(1).littleEndian
    data.append(Data(bytes: &audioFmt, count: 2))
    var ch = numChannels.littleEndian
    data.append(Data(bytes: &ch, count: 2))
    var srLE = UInt32(sampleRate).littleEndian
    data.append(Data(bytes: &srLE, count: 4))
    var brLE = byteRate.littleEndian
    data.append(Data(bytes: &brLE, count: 4))
    var baLE = blockAlign.littleEndian
    data.append(Data(bytes: &baLE, count: 2))
    var bpsLE = bitsPerSample.littleEndian
    data.append(Data(bytes: &bpsLE, count: 2))
    data.append(contentsOf: [0x64, 0x61, 0x74, 0x61]) // data
    var dataBytesLE = dataBytes.littleEndian
    data.append(Data(bytes: &dataBytesLE, count: 4))

    samples.withUnsafeBytes { rawBuf in
      if let base = rawBuf.baseAddress {
        data.append(base.assumingMemoryBound(to: UInt8.self), count: rawBuf.count)
      }
    }

    if hasMeta {
      // Standard RIFF custom metadata chunk "JDAT" carrying synchronized MIDI + DSP + Neural JSON
      data.append(contentsOf: [0x4A, 0x44, 0x41, 0x54]) // JDAT
      var metaLenLE = UInt32(metaBytes.count).littleEndian
      data.append(Data(bytes: &metaLenLE, count: 4))
      data.append(metaBytes)
      if (metaBytes.count & 1) == 1 {
        data.append(0)
      }
    }
    return data
  }
}

public final class PianoDspModule: Module {
  private let dspEngine = NativeAccelerateCqtEngine()
  private let qaRing = NativeQaAudioRing()

  public func definition() -> ModuleDefinition {
    Name("PianoDsp")

    Function("getBackendInfo") { () -> [String: Any] in
      return [
        "platform": "ios",
        "accelerated": true,
        "engineName": "Apple Accelerate vDSP",
        "simd": "AMX/NEON"
      ]
    }

    Function("configureCqt") { (sampleRate: Double, a4Hz: Double, hopSize: Int) -> Bool in
      self.dspEngine.configure(sampleRate: sampleRate, a4Hz: a4Hz, hopSize: hopSize)
      return true
    }

    Function("resetCqt") { () -> Void in
      self.dspEngine.reset()
    }

    Function("analyzeCqtInto") { (
      ringLinear8192: ExpoModulesCore.Float32Array,
      outPacked: ExpoModulesCore.Float32Array
    ) -> Bool in
      guard ringLinear8192.length >= kLowWindowSize,
            outPacked.length >= kCqtNumBins * 6 + 5 else {
        return false
      }
      let base = outPacked.rawPointer.assumingMemoryBound(to: Float.self)
      return self.dspEngine.analyze(
        ringPtr: ringLinear8192.rawPointer.assumingMemoryBound(to: Float.self),
        outRaw: base,
        outFastPreview: base.advanced(by: kCqtNumBins),
        outLocalMedian: base.advanced(by: kCqtNumBins * 2),
        outWhitened: base.advanced(by: kCqtNumBins * 3),
        outSnrDb: base.advanced(by: kCqtNumBins * 4),
        outFluxDb: base.advanced(by: kCqtNumBins * 5),
        outScalars: base.advanced(by: kCqtNumBins * 6)
      )
    }

    Function("setNeuralWeights") { (
      w1: ExpoModulesCore.Float32Array,
      b1: ExpoModulesCore.Float32Array,
      wLat: ExpoModulesCore.Float32Array,
      bLat: ExpoModulesCore.Float32Array,
      wOut: ExpoModulesCore.Float32Array,
      bOut: ExpoModulesCore.Float32Array
    ) -> Bool in
      guard w1.length >= kNeuralH1Dim * kNeuralInDim,
            b1.length >= kNeuralH1Dim,
            wLat.length >= kNeuralH2Dim * kNeuralLatInDim,
            bLat.length >= kNeuralH2Dim,
            wOut.length >= kNeuralOutDim * kNeuralH2Dim,
            bOut.length >= kNeuralOutDim else {
        return false
      }
      self.dspEngine.setNeuralWeights(
        w1: w1.rawPointer.assumingMemoryBound(to: Float.self),
        b1: b1.rawPointer.assumingMemoryBound(to: Float.self),
        wLat: wLat.rawPointer.assumingMemoryBound(to: Float.self),
        bLat: bLat.rawPointer.assumingMemoryBound(to: Float.self),
        wOut: wOut.rawPointer.assumingMemoryBound(to: Float.self),
        bOut: bOut.rawPointer.assumingMemoryBound(to: Float.self)
      )
      return true
    }

    Function("runNeuralForwardInto") { (
      features: ExpoModulesCore.Float32Array,
      pitchBias: ExpoModulesCore.Float32Array,
      outProbs: ExpoModulesCore.Float32Array
    ) -> Bool in
      guard features.length >= kNeuralPitches * kNeuralInDim,
            pitchBias.length >= kNeuralPitches,
            outProbs.length >= kNeuralPitches * kNeuralOutDim else {
        return false
      }
      return self.dspEngine.runNeuralForward(
        features: features.rawPointer.assumingMemoryBound(to: Float.self),
        pitchBias: pitchBias.rawPointer.assumingMemoryBound(to: Float.self),
        outProbs: outProbs.rawPointer.assumingMemoryBound(to: Float.self)
      )
    }

    Function("setTier1NeuralWeights") { (
      w1: ExpoModulesCore.Float32Array,
      b1: ExpoModulesCore.Float32Array,
      wLat: ExpoModulesCore.Float32Array,
      bLat: ExpoModulesCore.Float32Array,
      wGruX: ExpoModulesCore.Float32Array,
      bGruX: ExpoModulesCore.Float32Array,
      wGruH: ExpoModulesCore.Float32Array,
      bGruH: ExpoModulesCore.Float32Array,
      wPost: ExpoModulesCore.Float32Array,
      bPost: ExpoModulesCore.Float32Array,
      wOut: ExpoModulesCore.Float32Array,
      bOut: ExpoModulesCore.Float32Array
    ) -> Bool in
      guard w1.length >= kT1H1Dim * kT1InDim,
            b1.length >= kT1H1Dim,
            wLat.length >= kT1H2Dim * kT1LatInDim,
            bLat.length >= kT1H2Dim,
            wGruX.length >= kT1GruGateDim * kT1H2Dim,
            bGruX.length >= kT1GruGateDim,
            wGruH.length >= kT1GruGateDim * kT1GruDim,
            bGruH.length >= kT1GruGateDim,
            wPost.length >= kT1H3Dim * kT1PostInDim,
            bPost.length >= kT1H3Dim,
            wOut.length >= kNeuralOutDim * kT1H3Dim,
            bOut.length >= kNeuralOutDim else {
        return false
      }
      self.dspEngine.setTier1NeuralWeights(
        w1: w1.rawPointer.assumingMemoryBound(to: Float.self),
        b1: b1.rawPointer.assumingMemoryBound(to: Float.self),
        wLat: wLat.rawPointer.assumingMemoryBound(to: Float.self),
        bLat: bLat.rawPointer.assumingMemoryBound(to: Float.self),
        wGruX: wGruX.rawPointer.assumingMemoryBound(to: Float.self),
        bGruX: bGruX.rawPointer.assumingMemoryBound(to: Float.self),
        wGruH: wGruH.rawPointer.assumingMemoryBound(to: Float.self),
        bGruH: bGruH.rawPointer.assumingMemoryBound(to: Float.self),
        wPost: wPost.rawPointer.assumingMemoryBound(to: Float.self),
        bPost: bPost.rawPointer.assumingMemoryBound(to: Float.self),
        wOut: wOut.rawPointer.assumingMemoryBound(to: Float.self),
        bOut: bOut.rawPointer.assumingMemoryBound(to: Float.self)
      )
      return true
    }

    Function("runTier1NeuralForwardInto") { (
      features: ExpoModulesCore.Float32Array,
      gruHInOut: ExpoModulesCore.Float32Array,
      pitchBias: ExpoModulesCore.Float32Array,
      outProbs: ExpoModulesCore.Float32Array
    ) -> Bool in
      guard features.length >= kNeuralPitches * kT1InDim,
            gruHInOut.length >= kNeuralPitches * kT1GruDim,
            pitchBias.length >= kNeuralPitches,
            outProbs.length >= kNeuralPitches * kNeuralOutDim else {
        return false
      }
      return self.dspEngine.runTier1NeuralForward(
        features: features.rawPointer.assumingMemoryBound(to: Float.self),
        gruHInOut: gruHInOut.rawPointer.assumingMemoryBound(to: Float.self),
        pitchBias: pitchBias.rawPointer.assumingMemoryBound(to: Float.self),
        outProbs: outProbs.rawPointer.assumingMemoryBound(to: Float.self)
      )
    }

    Function("appendQaPcm") { (samples: ExpoModulesCore.Float32Array, length: Int, sampleRate: Int) -> Void in
      let n = min(length, samples.length)
      guard n > 0 else { return }
      self.qaRing.append(
        samples: samples.rawPointer.assumingMemoryBound(to: Float.self),
        count: n,
        sampleRate: sampleRate
      )
    }

    Function("startQaSessionRecording") { (sampleRate: Int) -> Void in
      self.qaRing.startSession(sampleRate: sampleRate)
    }

    Function("stopQaSessionRecording") { () -> Void in
      self.qaRing.stopSession()
    }

    AsyncFunction("exportQaClip") { (seconds: Double, metadataJson: String, useSessionBuffer: Bool) -> [String: Any] in
      return try self.qaRing.exportWav(
        seconds: seconds,
        metadataJson: metadataJson,
        useSessionBuffer: useSessionBuffer
      )
    }
  }
}
