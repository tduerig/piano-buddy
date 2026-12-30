package expo.modules.pianodsp

import expo.modules.kotlin.modules.Module
import expo.modules.kotlin.modules.ModuleDefinition
import expo.modules.kotlin.typedarray.Float32Array
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tanh

private const val CQT_NUM_BINS = 243
private const val CQT_BASE_MIDI = 35
private const val CQT_BINS_PER_SEMITONE = 3
private const val ONE_OCTAVE_HALF = 18

private const val LOW_WINDOW_SIZE = 8192
private const val LOW_DECIM_SAMPLES = 2048
private const val LOW_FFT_SIZE = 4096
private const val HIGH_WINDOW_SIZE = 2048
private const val HIGH_FFT_SIZE = 4096

private const val CROSSOVER_LOW_HZ = 450f
private const val CROSSOVER_HIGH_HZ = 456f
private const val LOG_TO_DB = 8.6858896f // 20 / ln(10)

private const val NEURAL_PITCHES = 61
private const val NEURAL_IN_DIM = 24
private const val NEURAL_H1_DIM = 24
private const val NEURAL_LAT_TAPS = 5
private const val NEURAL_LAT_IN_DIM = 120
private const val NEURAL_H2_DIM = 16
private const val NEURAL_OUT_DIM = 3
private val NEURAL_LAT_OFFSETS = intArrayOf(-12, -1, 0, 1, 12)

private const val T1_IN_DIM = 28
private const val T1_H1_DIM = 32
private const val T1_LAT_TAPS = 9
private val T1_LAT_OFFSETS = intArrayOf(-24, -19, -12, -2, -1, 0, 1, 2, 12)
private const val T1_LAT_IN_DIM = 288
private const val T1_H2_DIM = 32
private const val T1_GRU_DIM = 32
private const val T1_GRU_GATE_DIM = 96
private const val T1_POST_TAPS = 6
private val T1_POST_OFFSETS = intArrayOf(-19, -12, -1, 0, 1, 12)
private const val T1_POST_IN_DIM = 192
private const val T1_H3_DIM = 24

private class FastRealFft(val size: Int, val normWindowSize: Int = size) {
  private val half = size shr 1
  private val bitRev = IntArray(half)
  private val cosHalf = FloatArray(half shr 1)
  private val sinHalf = FloatArray(half shr 1)
  private val cosUnpack = FloatArray(half)
  private val sinUnpack = FloatArray(half)
  private val real = FloatArray(half)
  private val imag = FloatArray(half)
  private val norm: Float

  init {
    var bits = 0
    var tmp = half
    while (tmp > 1) {
      bits++
      tmp = tmp shr 1
    }
    for (i in 0 until half) {
      var rev = 0
      var n = i
      for (b in 0 until bits) {
        rev = (rev shl 1) or (n and 1)
        n = n shr 1
      }
      bitRev[i] = rev
    }
    val q = half shr 1
    for (i in 0 until q) {
      val a = (-2.0 * PI * i) / half
      cosHalf[i] = cos(a).toFloat()
      sinHalf[i] = sin(a).toFloat()
    }
    for (k in 0 until half) {
      val a = (-2.0 * PI * k) / size
      cosUnpack[k] = cos(a).toFloat()
      sinUnpack[k] = sin(a).toFloat()
    }
    var sumHann = 0.0
    for (i in 0 until normWindowSize) {
      sumHann += 0.5 * (1.0 - cos((2.0 * PI * i) / (normWindowSize - 1)))
    }
    norm = (2.0 / sumHann).toFloat()
  }

  fun computeMagnitude(input: FloatArray, outMag: FloatArray, maxBin: Int) {
    val m = half
    for (k in 0 until m) {
      val j = bitRev[k]
      val idx = k shl 1
      real[j] = input[idx]
      imag[j] = input[idx + 1]
    }
    var i = 0
    while (i < m) {
      val uR = real[i]
      val uI = imag[i]
      val vR = real[i + 1]
      val vI = imag[i + 1]
      real[i] = uR + vR
      imag[i] = uI + vI
      real[i + 1] = uR - vR
      imag[i + 1] = uI - vI
      i += 2
    }
    var len = 4
    while (len <= m) {
      val halfLen = len shr 1
      val step = m / len
      var start = 0
      while (start < m) {
        var tw = 0
        for (j in 0 until halfLen) {
          val a = start + j
          val b = a + halfLen
          val c = cosHalf[tw]
          val s = sinHalf[tw]
          val rB = real[b]
          val iB = imag[b]
          val tR = rB * c - iB * s
          val tI = rB * s + iB * c
          real[b] = real[a] - tR
          imag[b] = imag[a] - tI
          real[a] += tR
          imag[a] += tI
          tw += step
        }
        start += len
      }
      len = len shl 1
    }

    val limit = min(m, maxBin)
    outMag[0] = abs(real[0] + imag[0]) * norm
    for (k in 1 until limit) {
      val mk = m - k
      val zr = real[k]
      val zi = imag[k]
      val zmr = real[mk]
      val zmi = imag[mk]
      val evenR = 0.5f * (zr + zmr)
      val evenI = 0.5f * (zi - zmi)
      val oddR = 0.5f * (zi + zmi)
      val oddI = 0.5f * (zmr - zr)
      val wr = cosUnpack[k]
      val wi = sinUnpack[k]
      val xr = evenR + wr * oddR - wi * oddI
      val xi = evenI + wr * oddI + wi * oddR
      outMag[k] = sqrt(xr * xr + xi * xi) * norm
    }
  }
}

class PianoDspModule : Module() {
  private val lowFft = FastRealFft(LOW_FFT_SIZE, LOW_DECIM_SAMPLES)
  private val highFft = FastRealFft(HIGH_FFT_SIZE, HIGH_FFT_SIZE)

  private val lowCombinedWin = FloatArray(LOW_DECIM_SAMPLES)
  private val highCombinedWin = FloatArray(HIGH_WINDOW_SIZE)
  private val ringScratch = FloatArray(LOW_WINDOW_SIZE)
  private val lowFrame = FloatArray(LOW_FFT_SIZE)
  private val highFrame = FloatArray(HIGH_FFT_SIZE)
  private val lowMag = FloatArray(LOW_FFT_SIZE / 2)
  private val highMag = FloatArray(HIGH_FFT_SIZE / 2)

  private val binFreqs = FloatArray(CQT_NUM_BINS)
  private val lowBinPos = FloatArray(CQT_NUM_BINS)
  private val highBinPos = FloatArray(CQT_NUM_BINS)
  private val highBlend = FloatArray(CQT_NUM_BINS)
  private val tiltComp = FloatArray(CQT_NUM_BINS)

  private val outRawArr = FloatArray(CQT_NUM_BINS)
  private val outFastArr = FloatArray(CQT_NUM_BINS)
  private val outMedArr = FloatArray(CQT_NUM_BINS)
  private val outWhiteArr = FloatArray(CQT_NUM_BINS)
  private val outSnrArr = FloatArray(CQT_NUM_BINS)
  private val outFluxArr = FloatArray(CQT_NUM_BINS)
  private val outScalarsArr = FloatArray(5)
  private val outPackedArr = FloatArray(CQT_NUM_BINS * 6 + 5)

  private val prevRaw = FloatArray(CQT_NUM_BINS)
  private val noiseFloor = FloatArray(CQT_NUM_BINS) { 0.0006f }
  private val medianScratch = FloatArray(8)

  private var sampleRate = 48000f
  private var nyquistLimit = 23040f
  private var lowSpecLimit = 200
  private var highSpecLimit = 700
  private var fluxAlpha = 0.25f
  private var noiseAlphaFast = 0.088f
  private var noiseAlphaSlow = 0.006f
  private var emaNoiseRms = 0.0025f
  private var emaFlux = 0f
  private var frameCount = 0
  private var configured = false

  // Neural forward cached weights & scratch buffers (zero GC)
  private var neuralWeightsReady = false
  private val featArr = FloatArray(NEURAL_PITCHES * NEURAL_IN_DIM)
  private val w1Arr = FloatArray(NEURAL_H1_DIM * NEURAL_IN_DIM)
  private val b1Arr = FloatArray(NEURAL_H1_DIM)
  private val wLatArr = FloatArray(NEURAL_H2_DIM * NEURAL_LAT_IN_DIM)
  private val bLatArr = FloatArray(NEURAL_H2_DIM)
  private val wOutArr = FloatArray(NEURAL_OUT_DIM * NEURAL_H2_DIM)
  private val bOutArr = FloatArray(NEURAL_OUT_DIM)
  private val pitchBiasArr = FloatArray(NEURAL_PITCHES)
  private val h1Arr = FloatArray(NEURAL_PITCHES * NEURAL_H1_DIM)
  private val h2Arr = FloatArray(NEURAL_PITCHES * NEURAL_H2_DIM)
  private val probsArr = FloatArray(NEURAL_PITCHES * NEURAL_OUT_DIM)

  // Tier 1.5 Causal GRU cached weights & scratch buffers (zero GC)
  private var t1WeightsReady = false
  private val t1FeatArr = FloatArray(NEURAL_PITCHES * T1_IN_DIM)
  private val t1W1Arr = FloatArray(T1_H1_DIM * T1_IN_DIM)
  private val t1B1Arr = FloatArray(T1_H1_DIM)
  private val t1WLatArr = FloatArray(T1_H2_DIM * T1_LAT_IN_DIM)
  private val t1BLatArr = FloatArray(T1_H2_DIM)
  private val t1WGruXArr = FloatArray(T1_GRU_GATE_DIM * T1_H2_DIM)
  private val t1BGruXArr = FloatArray(T1_GRU_GATE_DIM)
  private val t1WGruHArr = FloatArray(T1_GRU_GATE_DIM * T1_GRU_DIM)
  private val t1BGruHArr = FloatArray(T1_GRU_GATE_DIM)
  private val t1WPostArr = FloatArray(T1_H3_DIM * T1_POST_IN_DIM)
  private val t1BPostArr = FloatArray(T1_H3_DIM)
  private val t1WOutArr = FloatArray(NEURAL_OUT_DIM * T1_H3_DIM)
  private val t1BOutArr = FloatArray(NEURAL_OUT_DIM)
  private val t1H1Arr = FloatArray(NEURAL_PITCHES * T1_H1_DIM)
  private val t1H2Arr = FloatArray(NEURAL_PITCHES * T1_H2_DIM)
  private val t1GruHPrevArr = FloatArray(NEURAL_PITCHES * T1_GRU_DIM)
  private val t1GruHNextArr = FloatArray(NEURAL_PITCHES * T1_GRU_DIM)
  private val t1H3Arr = FloatArray(NEURAL_PITCHES * T1_H3_DIM)

  // QA 15-second rolling + 180-second dual session Int16 buffer
  private val qaLock = Object()
  private var qaSampleRate = 48000
  private var qaRing = ShortArray(48000 * 15)
  private var qaWrite = 0
  private var qaFilled = 0
  private var sessionActive = false
  private var sessionSamples = ShortArray(0)
  private var sessionCount = 0
  private var qaChunkScratch = FloatArray(4096)

  init {
    configureCqtInternal(48000.0, 440.0, 768)
  }

  override fun definition() = ModuleDefinition {
    Name("PianoDsp")

    Function("getBackendInfo") {
      mapOf(
        "platform" to "android",
        "accelerated" to true,
        "engineName" to "Native Kotlin ART DSP",
        "simd" to "ART-JIT"
      )
    }

    Function("configureCqt") { sr: Double, a4: Double, hop: Int ->
      configureCqtInternal(sr, a4, hop)
      true
    }

    Function("resetCqt") {
      resetCqtInternal()
    }

    Function("analyzeCqtInto") { ringLinear8192: Float32Array, outPacked: Float32Array ->
      if (!configured || ringLinear8192.length < LOW_WINDOW_SIZE || outPacked.length < outPackedArr.size) {
        return@Function false
      }
      readFloatArray(ringLinear8192, ringScratch, LOW_WINDOW_SIZE)
      analyzeCqtCore()
      System.arraycopy(outRawArr, 0, outPackedArr, 0, CQT_NUM_BINS)
      System.arraycopy(outFastArr, 0, outPackedArr, CQT_NUM_BINS, CQT_NUM_BINS)
      System.arraycopy(outMedArr, 0, outPackedArr, CQT_NUM_BINS * 2, CQT_NUM_BINS)
      System.arraycopy(outWhiteArr, 0, outPackedArr, CQT_NUM_BINS * 3, CQT_NUM_BINS)
      System.arraycopy(outSnrArr, 0, outPackedArr, CQT_NUM_BINS * 4, CQT_NUM_BINS)
      System.arraycopy(outFluxArr, 0, outPackedArr, CQT_NUM_BINS * 5, CQT_NUM_BINS)
      System.arraycopy(outScalarsArr, 0, outPackedArr, CQT_NUM_BINS * 6, 5)
      writeFloatArray(outPacked, outPackedArr, outPackedArr.size)
      true
    }

    Function("setNeuralWeights") {
      w1: Float32Array,
      b1: Float32Array,
      wLat: Float32Array,
      bLat: Float32Array,
      wOut: Float32Array,
      bOut: Float32Array ->
      if (w1.length < w1Arr.size || b1.length < b1Arr.size ||
        wLat.length < wLatArr.size || bLat.length < bLatArr.size ||
        wOut.length < wOutArr.size || bOut.length < bOutArr.size
      ) {
        return@Function false
      }
      readFloatArray(w1, w1Arr, w1Arr.size)
      readFloatArray(b1, b1Arr, b1Arr.size)
      readFloatArray(wLat, wLatArr, wLatArr.size)
      readFloatArray(bLat, bLatArr, bLatArr.size)
      readFloatArray(wOut, wOutArr, wOutArr.size)
      readFloatArray(bOut, bOutArr, bOutArr.size)
      neuralWeightsReady = true
      true
    }

    Function("runNeuralForwardInto") {
      features: Float32Array,
      pitchBias: Float32Array,
      outProbs: Float32Array ->
      if (!neuralWeightsReady || features.length < featArr.size ||
        pitchBias.length < pitchBiasArr.size || outProbs.length < probsArr.size
      ) {
        return@Function false
      }
      readFloatArray(features, featArr, featArr.size)
      readFloatArray(pitchBias, pitchBiasArr, pitchBiasArr.size)
      runNeuralCore()
      writeFloatArray(outProbs, probsArr, probsArr.size)
      true
    }

    Function("setTier1NeuralWeights") { packedWeights: Float32Array ->
      val total = t1W1Arr.size + t1B1Arr.size + t1WLatArr.size + t1BLatArr.size +
        t1WGruXArr.size + t1BGruXArr.size + t1WGruHArr.size + t1BGruHArr.size +
        t1WPostArr.size + t1BPostArr.size + t1WOutArr.size + t1BOutArr.size
      if (packedWeights.length < total) {
        return@Function false
      }
      val tmp = FloatArray(total)
      readFloatArray(packedWeights, tmp, total)
      var off = 0
      System.arraycopy(tmp, off, t1W1Arr, 0, t1W1Arr.size); off += t1W1Arr.size
      System.arraycopy(tmp, off, t1B1Arr, 0, t1B1Arr.size); off += t1B1Arr.size
      System.arraycopy(tmp, off, t1WLatArr, 0, t1WLatArr.size); off += t1WLatArr.size
      System.arraycopy(tmp, off, t1BLatArr, 0, t1BLatArr.size); off += t1BLatArr.size
      System.arraycopy(tmp, off, t1WGruXArr, 0, t1WGruXArr.size); off += t1WGruXArr.size
      System.arraycopy(tmp, off, t1BGruXArr, 0, t1BGruXArr.size); off += t1BGruXArr.size
      System.arraycopy(tmp, off, t1WGruHArr, 0, t1WGruHArr.size); off += t1WGruHArr.size
      System.arraycopy(tmp, off, t1BGruHArr, 0, t1BGruHArr.size); off += t1BGruHArr.size
      System.arraycopy(tmp, off, t1WPostArr, 0, t1WPostArr.size); off += t1WPostArr.size
      System.arraycopy(tmp, off, t1BPostArr, 0, t1BPostArr.size); off += t1BPostArr.size
      System.arraycopy(tmp, off, t1WOutArr, 0, t1WOutArr.size); off += t1WOutArr.size
      System.arraycopy(tmp, off, t1BOutArr, 0, t1BOutArr.size)
      t1WeightsReady = true
      true
    }

    Function("runTier1NeuralForwardInto") {
      features: Float32Array,
      gruHInOut: Float32Array,
      pitchBias: Float32Array,
      outProbs: Float32Array ->
      if (!t1WeightsReady || features.length < t1FeatArr.size ||
        gruHInOut.length < t1GruHPrevArr.size ||
        pitchBias.length < pitchBiasArr.size || outProbs.length < probsArr.size
      ) {
        return@Function false
      }
      readFloatArray(features, t1FeatArr, t1FeatArr.size)
      readFloatArray(gruHInOut, t1GruHPrevArr, t1GruHPrevArr.size)
      readFloatArray(pitchBias, pitchBiasArr, pitchBiasArr.size)
      runTier1NeuralCore()
      writeFloatArray(gruHInOut, t1GruHNextArr, t1GruHNextArr.size)
      writeFloatArray(outProbs, probsArr, probsArr.size)
      true
    }

    Function("appendQaPcm") { samples: Float32Array, length: Int, sr: Int ->
      val n = min(length, samples.length)
      if (n <= 0) return@Function
      synchronized(qaLock) {
        if (qaChunkScratch.size < n) qaChunkScratch = FloatArray(n)
        readFloatArray(samples, qaChunkScratch, n)
        appendQaCore(qaChunkScratch, n, sr)
      }
    }

    Function("startQaSessionRecording") { sr: Int ->
      synchronized(qaLock) {
        qaSampleRate = max(8000, sr)
        sessionSamples = ShortArray(qaSampleRate * 180)
        sessionCount = 0
        sessionActive = true
      }
    }

    Function("stopQaSessionRecording") {
      synchronized(qaLock) {
        sessionActive = false
      }
    }

    AsyncFunction("exportQaClip") { seconds: Double, metadataJson: String, useSessionBuffer: Boolean ->
      exportQaWavInternal(seconds, metadataJson, useSessionBuffer)
    }
  }

  private fun readFloatArray(src: Float32Array, dst: FloatArray, count: Int) {
    val fb = src.toDirectBuffer().order(ByteOrder.nativeOrder()).asFloatBuffer()
    fb.get(dst, 0, count)
  }

  private fun writeFloatArray(dst: Float32Array, src: FloatArray, count: Int) {
    val fb = dst.toDirectBuffer().order(ByteOrder.nativeOrder()).asFloatBuffer()
    fb.put(src, 0, count)
  }

  private fun configureCqtInternal(srDouble: Double, a4Double: Double, hopSize: Int) {
    val sr = max(8000.0, srDouble).toFloat()
    val a4 = max(400.0, min(480.0, a4Double))
    val hopScale = max(0.25f, hopSize.toFloat() / 512f)
    sampleRate = sr
    nyquistLimit = sr * 0.48f
    fluxAlpha = (1.0 - (1.0 - 0.18).pow(hopScale.toDouble())).toFloat()
    noiseAlphaFast = (1.0 - (1.0 - 0.06).pow(hopScale.toDouble())).toFloat()
    noiseAlphaSlow = (1.0 - (1.0 - 0.004).pow(hopScale.toDouble())).toFloat()

    for (i in 0 until LOW_DECIM_SAMPLES) {
      val h = 0.5 * (1.0 - cos((2.0 * PI * i) / (LOW_DECIM_SAMPLES - 1)))
      lowCombinedWin[i] = ((1.0 / 16.0) * h * h).toFloat()
    }
    for (i in 0 until HIGH_WINDOW_SIZE) {
      val h2048 = 0.5 * (1.0 - cos((2.0 * PI * i) / (HIGH_WINDOW_SIZE - 1)))
      val h4096 = 0.5 * (1.0 - cos((2.0 * PI * i) / (HIGH_FFT_SIZE - 1)))
      highCombinedWin[i] = (2.0 * h2048 * h4096).toFloat()
    }

    val lowBinHz = sr / (4f * LOW_FFT_SIZE.toFloat())
    val highBinHz = sr / HIGH_FFT_SIZE.toFloat()
    lowSpecLimit = min(LOW_FFT_SIZE / 2 - 2, ceil(750f / lowBinHz).toInt() + 4)
    highSpecLimit = min(HIGH_FFT_SIZE / 2 - 2, ceil(7200f / highBinHz).toInt() + 4)

    for (b in 0 until CQT_NUM_BINS) {
      val midiFloat = CQT_BASE_MIDI + b.toDouble() / CQT_BINS_PER_SEMITONE
      val freq = (a4 * 2.0.pow((midiFloat - 69.0) / 12.0)).toFloat()
      binFreqs[b] = freq
      lowBinPos[b] = freq / lowBinHz
      highBinPos[b] = freq / highBinHz
      highBlend[b] = when {
        freq <= CROSSOVER_LOW_HZ -> 0f
        freq >= CROSSOVER_HIGH_HZ -> 1f
        else -> {
          val t = (freq - CROSSOVER_LOW_HZ) / (CROSSOVER_HIGH_HZ - CROSSOVER_LOW_HZ)
          (0.5 - 0.5 * cos(PI * t)).toFloat()
        }
      }
      tiltComp[b] = if (freq > 500f) {
        min(2.8f, 2.0.pow(0.5 * (ln((freq / 500f).toDouble()) / ln(2.0))).toFloat())
      } else {
        1f
      }
    }
    resetCqtInternal()
    configured = true
  }

  private fun resetCqtInternal() {
    prevRaw.fill(0f)
    noiseFloor.fill(0.0006f)
    emaNoiseRms = 0.0025f
    emaFlux = 0f
    frameCount = 0
  }

  private fun analyzeCqtCore() {
    frameCount++
    val highStart = LOW_WINDOW_SIZE - HIGH_WINDOW_SIZE
    var sumSq = 0f
    for (i in highStart until LOW_WINDOW_SIZE) {
      val s = ringScratch[i]
      sumSq += s * s
    }
    val rms = sqrt(sumSq / HIGH_WINDOW_SIZE)
    val rmsDb = LOG_TO_DB * ln(if (rms > 1e-6f) rms else 1e-6f)

    if (rms < 0.0004f) {
      var hasOld = false
      var i = 0
      while (i < highStart) {
        val s = ringScratch[i]
        if (s > 0.0005f || s < -0.0005f) {
          hasOld = true
          break
        }
        i += 16
      }
      if (!hasOld) {
        outRawArr.fill(0f)
        outFastArr.fill(0f)
        prevRaw.fill(0f)
        outWhiteArr.fill(0f)
        outFluxArr.fill(0f)
        outSnrArr.fill(-20f)
        outMedArr.fill(0.00045f)
        emaNoiseRms = emaNoiseRms * (1f - noiseAlphaFast) + rms * noiseAlphaFast
        outScalarsArr[0] = rms
        outScalarsArr[1] = rmsDb
        outScalarsArr[2] = -66.9f
        outScalarsArr[3] = 0f
        outScalarsArr[4] = 1f
        return
      }
    }

    lowFrame[0] = 0f
    val lastDecim = LOW_DECIM_SAMPLES - 1
    for (k in 1 until lastDecim) {
      val p = k shl 2
      val filtered =
        ringScratch[p - 3] + ringScratch[p + 3] +
          2f * (ringScratch[p - 2] + ringScratch[p + 2]) +
          3f * (ringScratch[p - 1] + ringScratch[p + 1]) +
          4f * ringScratch[p]
      lowFrame[k] = filtered * lowCombinedWin[k]
    }
    lowFrame.fill(0f, lastDecim, LOW_FFT_SIZE)
    lowFft.computeMagnitude(lowFrame, lowMag, lowSpecLimit)

    for (i in 0 until HIGH_WINDOW_SIZE) {
      highFrame[i] = ringScratch[highStart + i] * highCombinedWin[i]
    }
    highFrame.fill(0f, HIGH_WINDOW_SIZE, HIGH_FFT_SIZE)
    highFft.computeMagnitude(highFrame, highMag, highSpecLimit)

    val lowLim = (lowSpecLimit - 2).toFloat()
    val highLim = (highSpecLimit - 2).toFloat()
    val hasPrev = frameCount > 1
    var posFluxSum = 0f

    for (b in 0 until CQT_NUM_BINS) {
      if (binFreqs[b] >= nyquistLimit) {
        outRawArr[b] = 0f
        outFastArr[b] = 0f
        outFluxArr[b] = 0f
        continue
      }
      val hb = highBlend[b]
      val tb = tiltComp[b]
      val hp = highBinPos[b]
      var fastVal = 0f
      if (hp >= 1f && hp < highLim) {
        val hk0 = hp.toInt()
        fastVal = (highMag[hk0] + (hp - hk0) * (highMag[hk0 + 1] - highMag[hk0])) * tb
      }
      outFastArr[b] = fastVal

      val v = if (hb >= 1f) {
        fastVal
      } else {
        val lp = lowBinPos[b]
        var lowVal = 0f
        if (lp >= 1f && lp < lowLim) {
          val lk0 = lp.toInt()
          lowVal = (lowMag[lk0] + (lp - lk0) * (lowMag[lk0 + 1] - lowMag[lk0])) * tb
        }
        if (hb <= 0f) lowVal else lowVal * (1f - hb) + fastVal * hb
      }
      outRawArr[b] = v

      val prev = prevRaw[b]
      if (b in 3..210) {
        val diff = v - prev
        if (diff > 0f) posFluxSum += diff
      }
      outFluxArr[b] = if (hasPrev) LOG_TO_DB * ln((v + 1e-5f) / (prev + 1e-5f)) else 0f
    }

    val globalFluxRatio = if (emaFlux > 1e-5f) posFluxSum / emaFlux else 1f
    emaFlux = if (emaFlux == 0f) posFluxSum else emaFlux * (1f - fluxAlpha) + posFluxSum * fluxAlpha

    if (rms < emaNoiseRms * 2.2f) {
      val a = noiseAlphaFast
      val om = 1f - a
      emaNoiseRms = emaNoiseRms * om + rms * a
      for (b in 0 until CQT_NUM_BINS) {
        noiseFloor[b] = noiseFloor[b] * om + outRawArr[b] * a
      }
    } else {
      val aSlow = noiseAlphaSlow
      val om = 1f - aSlow
      for (b in 0 until CQT_NUM_BINS) {
        val rv = outRawArr[b]
        val nfb = noiseFloor[b]
        noiseFloor[b] = if (rv < nfb) nfb * 0.92f + rv * 0.08f else nfb * om + rv * aSlow
      }
    }

    var tonalEnergy = 0f
    var totalEnergy = 0f
    var avgFloor = 0f
    val minAbsFloor = 0.00045f

    for (b in 0 until CQT_NUM_BINS) {
      val lo = if (b > ONE_OCTAVE_HALF) b - ONE_OCTAVE_HALF else 0
      val hi = if (b + ONE_OCTAVE_HALF < CQT_NUM_BINS) b + ONE_OCTAVE_HALF else CQT_NUM_BINS - 1
      val n = hi - lo + 1
      val targetRank = (n * 0.15f).toInt()
      medianScratch[0] = outRawArr[lo]
      for (m in 1..targetRank) {
        val key = outRawArr[lo + m]
        var j = m - 1
        while (j >= 0 && medianScratch[j] > key) {
          medianScratch[j + 1] = medianScratch[j]
          j--
        }
        medianScratch[j + 1] = key
      }
      var worst = medianScratch[targetRank]
      for (k in (lo + targetRank + 1)..hi) {
        val key = outRawArr[k]
        if (key >= worst) continue
        var j = targetRank - 1
        while (j >= 0 && medianScratch[j] > key) {
          medianScratch[j + 1] = medianScratch[j]
          j--
        }
        medianScratch[j + 1] = key
        worst = medianScratch[targetRank]
      }
      val nfScaled = noiseFloor[b] * 1.15f
      var baseline = if (worst > nfScaled) worst else nfScaled
      if (baseline < minAbsFloor) baseline = minAbsFloor
      outMedArr[b] = baseline
      val v = outRawArr[b]
      val excess = if (v > baseline) v - baseline else 0f
      outWhiteArr[b] = excess
      val snr = LOG_TO_DB * ln((v + 1e-6f) / (baseline + 1e-6f))
      outSnrArr[b] = snr
      if (b in 3..195) {
        totalEnergy += v
        if (snr >= 6f) tonalEnergy += excess
        avgFloor += baseline
      }
    }

    System.arraycopy(outRawArr, 0, prevRaw, 0, CQT_NUM_BINS)
    val avgFloorNorm = avgFloor / 193f
    outScalarsArr[0] = rms
    outScalarsArr[1] = rmsDb
    outScalarsArr[2] = LOG_TO_DB * ln(if (avgFloorNorm > 1e-6f) avgFloorNorm else 1e-6f)
    outScalarsArr[3] = if (totalEnergy > 1e-5f) min(1f, tonalEnergy / totalEnergy) else 0f
    outScalarsArr[4] = globalFluxRatio
  }

  private fun runNeuralCore() {
    for (p in 0 until NEURAL_PITCHES) {
      val fBase = p * NEURAL_IN_DIM
      val hBase = p * NEURAL_H1_DIM
      for (j in 0 until NEURAL_H1_DIM) {
        var sum = b1Arr[j]
        val wRow = j * NEURAL_IN_DIM
        for (i in 0 until NEURAL_IN_DIM) {
          sum += w1Arr[wRow + i] * featArr[fBase + i]
        }
        h1Arr[hBase + j] = if (sum > 0f) sum else 0f
      }
    }
    for (p in 0 until NEURAL_PITCHES) {
      val h2Base = p * NEURAL_H2_DIM
      for (k in 0 until NEURAL_H2_DIM) {
        var sum = bLatArr[k]
        val wRow = k * NEURAL_LAT_IN_DIM
        for (t in 0 until NEURAL_LAT_TAPS) {
          val np = p + NEURAL_LAT_OFFSETS[t]
          if (np < 0 || np >= NEURAL_PITCHES) continue
          val nhBase = np * NEURAL_H1_DIM
          val tCol = wRow + t * NEURAL_H1_DIM
          for (j in 0 until NEURAL_H1_DIM) {
            sum += wLatArr[tCol + j] * h1Arr[nhBase + j]
          }
        }
        h2Arr[h2Base + k] = if (sum > 0f) sum else 0f
      }
    }
    for (p in 0 until NEURAL_PITCHES) {
      val h2Base = p * NEURAL_H2_DIM
      val oBase = p * NEURAL_OUT_DIM
      val pb = pitchBiasArr[p]
      for (c in 0 until NEURAL_OUT_DIM) {
        var sum = bOutArr[c] + if (c < 2) pb else 0f
        val wRow = c * NEURAL_H2_DIM
        for (k in 0 until NEURAL_H2_DIM) {
          sum += wOutArr[wRow + k] * h2Arr[h2Base + k]
        }
        probsArr[oBase + c] = sigmoid(sum)
      }
    }
  }

  private fun runTier1NeuralCore() {
    // Layer 1: Shared Harmonic Encoder (28 -> 24 + ReLU)
    for (p in 0 until NEURAL_PITCHES) {
      val fBase = p * T1_IN_DIM
      val hBase = p * T1_H1_DIM
      for (j in 0 until T1_H1_DIM) {
        var sum = t1B1Arr[j]
        val wRow = j * T1_IN_DIM
        for (i in 0 until T1_IN_DIM) {
          sum += t1W1Arr[wRow + i] * t1FeatArr[fBase + i]
        }
        t1H1Arr[hBase + j] = if (sum > 0f) sum else 0f
      }
    }
    // Layer 2: 9-tap Lateral Conv1D + Residual (216 -> 24 + ReLU)
    for (p in 0 until NEURAL_PITCHES) {
      val h2Base = p * T1_H2_DIM
      val resBase = p * T1_H1_DIM
      for (k in 0 until T1_H2_DIM) {
        var sum = t1BLatArr[k] + t1H1Arr[resBase + k]
        val wRow = k * T1_LAT_IN_DIM
        for (t in 0 until T1_LAT_TAPS) {
          val np = p + T1_LAT_OFFSETS[t]
          if (np < 0 || np >= NEURAL_PITCHES) continue
          val nhBase = np * T1_H1_DIM
          val tCol = wRow + t * T1_H1_DIM
          for (j in 0 until T1_H1_DIM) {
            sum += t1WLatArr[tCol + j] * t1H1Arr[nhBase + j]
          }
        }
        t1H2Arr[h2Base + k] = if (sum > 0f) sum else 0f
      }
    }
    // Layer 3: Causal Per-Pitch GRU (24 -> 24, [r, z, n] PyTorch gate order)
    for (p in 0 until NEURAL_PITCHES) {
      val xBase = p * T1_H2_DIM
      val hBase = p * T1_GRU_DIM
      for (j in 0 until T1_GRU_DIM) {
        val jZ = T1_GRU_DIM + j
        val jN = 2 * T1_GRU_DIM + j
        var rx = t1BGruXArr[j]
        var rh = t1BGruHArr[j]
        var zx = t1BGruXArr[jZ]
        var zh = t1BGruHArr[jZ]
        var nx = t1BGruXArr[jN]
        var nh = t1BGruHArr[jN]
        val rowR = j * T1_GRU_DIM
        val rowZ = jZ * T1_GRU_DIM
        val rowN = jN * T1_GRU_DIM
        for (i in 0 until T1_GRU_DIM) {
          val xi = t1H2Arr[xBase + i]
          val hi = t1GruHPrevArr[hBase + i]
          rx += t1WGruXArr[rowR + i] * xi
          rh += t1WGruHArr[rowR + i] * hi
          zx += t1WGruXArr[rowZ + i] * xi
          zh += t1WGruHArr[rowZ + i] * hi
          nx += t1WGruXArr[rowN + i] * xi
          nh += t1WGruHArr[rowN + i] * hi
        }
        val r = sigmoid(rx + rh)
        val z = sigmoid(zx + zh)
        val n = tanh((nx + r * nh).toDouble()).toFloat()
        t1GruHNextArr[hBase + j] = (1f - z) * n + z * t1GruHPrevArr[hBase + j]
      }
    }
    // Layer 4: 6-tap Post-GRU Cross-Pitch Context (144 -> 16 + ReLU)
    for (p in 0 until NEURAL_PITCHES) {
      val h3Base = p * T1_H3_DIM
      for (k in 0 until T1_H3_DIM) {
        var sum = t1BPostArr[k]
        val wRow = k * T1_POST_IN_DIM
        for (t in 0 until T1_POST_TAPS) {
          val np = p + T1_POST_OFFSETS[t]
          if (np < 0 || np >= NEURAL_PITCHES) continue
          val ngBase = np * T1_GRU_DIM
          val tCol = wRow + t * T1_GRU_DIM
          for (j in 0 until T1_GRU_DIM) {
            sum += t1WPostArr[tCol + j] * t1GruHNextArr[ngBase + j]
          }
        }
        t1H3Arr[h3Base + k] = if (sum > 0f) sum else 0f
      }
    }
    // Layer 5: Multi-Task Output Head (16 -> 3 + pitchBias + sigmoid)
    for (p in 0 until NEURAL_PITCHES) {
      val h3Base = p * T1_H3_DIM
      val oBase = p * NEURAL_OUT_DIM
      val pb = pitchBiasArr[p]
      for (c in 0 until NEURAL_OUT_DIM) {
        var sum = t1BOutArr[c] + if (c < 2) pb else 0f
        val wRow = c * T1_H3_DIM
        for (k in 0 until T1_H3_DIM) {
          sum += t1WOutArr[wRow + k] * t1H3Arr[h3Base + k]
        }
        probsArr[oBase + c] = sigmoid(sum)
      }
    }
  }

  private fun sigmoid(x: Float): Float {
    if (x > 16f) return 1f - 1e-7f
    if (x < -16f) return 1e-7f
    return 1f / (1f + exp(-x))
  }

  private fun appendQaCore(samples: FloatArray, count: Int, sr: Int) {
    val validSr = max(8000, sr)
    val targetCap = validSr * 15
    if (validSr != qaSampleRate || qaRing.size != targetCap) {
      qaSampleRate = validSr
      qaRing = ShortArray(targetCap)
      qaWrite = 0
      qaFilled = 0
    }
    val cap = qaRing.size
    for (i in 0 until count) {
      val clamped = max(-1f, min(1f, samples[i]))
      val s16 = (clamped * 32767f).toInt().toShort()
      qaRing[qaWrite] = s16
      qaWrite++
      if (qaWrite >= cap) qaWrite = 0
      if (qaFilled < cap) qaFilled++
      if (sessionActive && sessionCount < sessionSamples.size) {
        sessionSamples[sessionCount++] = s16
      }
    }
  }

  private fun exportQaWavInternal(seconds: Double, metadataJson: String, useSessionBuffer: Boolean): Map<String, Any> {
    val sr: Int
    val pcm: ShortArray
    synchronized(qaLock) {
      sr = qaSampleRate
      if (useSessionBuffer && sessionCount > 0) {
        pcm = sessionSamples.copyOf(sessionCount)
        sessionActive = false
      } else {
        val req = min(qaFilled, max(sr, (seconds * sr).toInt()))
        pcm = ShortArray(req)
        if (req > 0) {
          val cap = qaRing.size
          var r = (qaWrite - req + cap) % cap
          for (i in 0 until req) {
            pcm[i] = qaRing[r]
            r++
            if (r >= cap) r = 0
          }
        }
      }
    }

    val cacheDir = appContext.cacheDirectory
    val stamp = System.currentTimeMillis() / 1000L
    val prefix = if (useSessionBuffer) "piano-remora-dual-session" else "piano-remora-qa-clip"
    val wavFile = File(cacheDir, "$prefix-$stamp.wav")
    val jsonFile = File(cacheDir, "$prefix-$stamp.json")

    writePcm16Wav(wavFile, pcm, sr, metadataJson)
    jsonFile.writeText(metadataJson)

    return mapOf(
      "wavPath" to wavFile.toURI().toString(),
      "jsonPath" to jsonFile.toURI().toString(),
      "durationSec" to pcm.size.toDouble() / max(1, sr).toDouble(),
      "sampleCount" to pcm.size,
      "sampleRate" to sr
    )
  }

  private fun writePcm16Wav(file: File, pcm: ShortArray, sampleRate: Int, metadataJson: String) {
    val dataBytes = pcm.size * 2
    val metaBytes = metadataJson.toByteArray(Charsets.UTF_8)
    val hasMeta = metaBytes.isNotEmpty()
    val metaPad = metaBytes.size and 1
    val extraBytes = if (hasMeta) 8 + metaBytes.size + metaPad else 0

    val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
    header.put("RIFF".toByteArray(Charsets.US_ASCII))
    header.putInt(36 + dataBytes + extraBytes)
    header.put("WAVE".toByteArray(Charsets.US_ASCII))
    header.put("fmt ".toByteArray(Charsets.US_ASCII))
    header.putInt(16)
    header.putShort(1) // PCM
    header.putShort(1) // mono
    header.putInt(sampleRate)
    header.putInt(sampleRate * 2)
    header.putShort(2)
    header.putShort(16)
    header.put("data".toByteArray(Charsets.US_ASCII))
    header.putInt(dataBytes)

    val body = ByteBuffer.allocate(dataBytes).order(ByteOrder.LITTLE_ENDIAN)
    for (s in pcm) body.putShort(s)

    FileOutputStream(file).use { out ->
      out.write(header.array())
      out.write(body.array())
      if (hasMeta) {
        val jdatHeader = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN)
        jdatHeader.put("JDAT".toByteArray(Charsets.US_ASCII))
        jdatHeader.putInt(metaBytes.size)
        out.write(jdatHeader.array())
        out.write(metaBytes)
        if (metaPad == 1) out.write(0)
      }
    }
  }
}
