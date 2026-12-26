package expo.modules.pianosynth

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import expo.modules.kotlin.modules.Module
import expo.modules.kotlin.modules.ModuleDefinition
import kotlin.math.PI
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.tanh

private class SynthVoice {
  var active = false
  var midi = 0
  var freq = 440.0
  var phase1 = 0.0
  var phase2 = 0.0
  var phase3 = 0.0
  var phase4 = 0.0
  var phase5 = 0.0
  var phase6 = 0.0
  var velocity = 0.75
  var ageSamples = 0L
  var durationSamples = 44100L
  var releasing = false
  var releaseSamples = 0L
  var isClick = false
}

class PianoSynthModule : Module() {
  private val maxVoices = 16
  private val sampleRate = 44100
  private val chunkSize = 512
  private val voices = Array(maxVoices) { SynthVoice() }
  private val lock = Object()

  // Learned / active instrument timbre parameters (guarded by lock)
  private var h1 = 1.0
  private var h2 = 0.44
  private var h3 = 0.20
  private var h4 = 0.08
  private var h5 = 0.04
  private var h6 = 0.02
  private var harmonicNorm = 0.62
  private var attackSec = 0.006
  private var decayScale = 1.0
  private var brightnessDecay = 1.0
  private var a4Hz = 440.0

  @Volatile
  private var running = false
  private var renderThread: Thread? = null
  private var audioTrack: AudioTrack? = null

  override fun definition() = ModuleDefinition {
    Name("PianoSynth")

    Function("playNote") { midi: Int, velocity: Double, durationSec: Double ->
      playNoteInternal(midi, velocity, durationSec)
    }

    Function("stopNote") { midi: Int ->
      stopNoteInternal(midi)
    }

    Function("stopAll") {
      stopAllInternal()
    }

    Function("playMetronomeClick") { isDownbeat: Boolean ->
      playClickInternal(isDownbeat)
    }

    Function("setTimbreProfile") { harmonics: List<Double>, attack: Double, decay: Double, brightDecay: Double, a4: Double ->
      setTimbreProfileInternal(harmonics, attack, decay, brightDecay, a4)
    }

    OnDestroy {
      shutdown()
    }
  }

  private fun setTimbreProfileInternal(
    harmonics: List<Double>,
    attack: Double,
    decay: Double,
    brightDecay: Double,
    a4: Double
  ) {
    val p1 = if (harmonics.isNotEmpty()) max(0.2, min(1.5, harmonics[0])) else 1.0
    val p2 = if (harmonics.size > 1) max(0.0, min(1.0, harmonics[1])) else 0.44
    val p3 = if (harmonics.size > 2) max(0.0, min(0.75, harmonics[2])) else 0.20
    val p4 = if (harmonics.size > 3) max(0.0, min(0.50, harmonics[3])) else 0.08
    val p5 = if (harmonics.size > 4) max(0.0, min(0.35, harmonics[4])) else 0.04
    val p6 = if (harmonics.size > 5) max(0.0, min(0.25, harmonics[5])) else 0.02
    val sum = max(1.0, p1 + p2 * 0.85 + p3 * 0.72 + p4 * 0.6 + p5 * 0.5 + p6 * 0.4)
    val norm = min(0.95, 1.08 / sum)

    synchronized(lock) {
      h1 = p1
      h2 = p2
      h3 = p3
      h4 = p4
      h5 = p5
      h6 = p6
      harmonicNorm = norm
      attackSec = max(0.004, min(0.08, attack))
      decayScale = max(0.4, min(2.4, decay))
      brightnessDecay = max(0.3, min(2.4, brightDecay))
      a4Hz = max(420.0, min(462.0, a4))
    }
  }

  private fun ensureStarted() {
    synchronized(lock) {
      if (running && renderThread?.isAlive == true) {
        lock.notifyAll()
        return
      }
      running = true
      val minBuf = AudioTrack.getMinBufferSize(
        sampleRate,
        AudioFormat.CHANNEL_OUT_MONO,
        AudioFormat.ENCODING_PCM_16BIT
      )
      val bufBytes = max(minBuf, chunkSize * 4)
      val track = AudioTrack.Builder()
        .setAudioAttributes(
          AudioAttributes.Builder()
            .setUsage(AudioAttributes.USAGE_MEDIA)
            .setContentType(AudioAttributes.CONTENT_TYPE_MUSIC)
            .build()
        )
        .setAudioFormat(
          AudioFormat.Builder()
            .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
            .setSampleRate(sampleRate)
            .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
            .build()
        )
        .setBufferSizeInBytes(bufBytes)
        .setTransferMode(AudioTrack.MODE_STREAM)
        .build()

      audioTrack = track
      val thread = Thread({ renderLoop(track) }, "PianoSynthRender")
      thread.priority = Thread.MAX_PRIORITY
      renderThread = thread
      thread.start()
      lock.notifyAll()
    }
  }

  private fun playNoteInternal(midi: Int, velocity: Double, durationSec: Double) {
    ensureStarted()
    val clampedVel = max(0.08, min(1.0, velocity))
    val clampedDur = max(0.16, min(6.0, durationSec))
    val durSamples = (clampedDur * sampleRate).toLong()

    synchronized(lock) {
      val freq = a4Hz * 2.0.pow((midi - 69.0) / 12.0)
      var slot = -1
      var oldestSlot = 0
      var maxAge = -1L
      for (i in 0 until maxVoices) {
        val v = voices[i]
        if (v.active && !v.isClick && v.midi == midi) {
          slot = i
          break
        }
        if (!v.active && slot == -1) {
          slot = i
        }
        if (v.ageSamples > maxAge) {
          maxAge = v.ageSamples
          oldestSlot = i
        }
      }
      val idx = if (slot >= 0) slot else oldestSlot
      val v = voices[idx]
      v.active = true
      v.midi = midi
      v.freq = freq
      v.phase1 = 0.0
      v.phase2 = 0.0
      v.phase3 = 0.0
      v.phase4 = 0.0
      v.phase5 = 0.0
      v.phase6 = 0.0
      v.velocity = clampedVel
      v.ageSamples = 0L
      v.durationSamples = durSamples
      v.releasing = false
      v.releaseSamples = 0L
      v.isClick = false
      lock.notifyAll()
    }
  }

  private fun stopNoteInternal(midi: Int) {
    synchronized(lock) {
      for (v in voices) {
        if (v.active && !v.isClick && v.midi == midi && !v.releasing) {
          v.releasing = true
          v.releaseSamples = 0L
        }
      }
    }
  }

  private fun stopAllInternal() {
    synchronized(lock) {
      for (v in voices) {
        if (v.active && !v.releasing) {
          v.releasing = true
          v.releaseSamples = 0L
        }
      }
    }
  }

  private fun playClickInternal(isDownbeat: Boolean) {
    ensureStarted()
    val freq = if (isDownbeat) 1180.0 else 840.0
    synchronized(lock) {
      var slot = maxVoices - 1
      for (i in 0 until maxVoices) {
        if (!voices[i].active) {
          slot = i
          break
        }
      }
      val v = voices[slot]
      v.active = true
      v.midi = -1
      v.freq = freq
      v.phase1 = 0.0
      v.phase2 = 0.0
      v.phase3 = 0.0
      v.phase4 = 0.0
      v.phase5 = 0.0
      v.phase6 = 0.0
      v.velocity = if (isDownbeat) 0.5 else 0.34
      v.ageSamples = 0L
      v.durationSamples = (0.05 * sampleRate).toLong()
      v.releasing = false
      v.releaseSamples = 0L
      v.isClick = true
      lock.notifyAll()
    }
  }

  private fun renderLoop(track: AudioTrack) {
    val floatBuf = DoubleArray(chunkSize)
    val pcmBuf = ShortArray(chunkSize)
    val twoPi = 2.0 * PI
    val twoPiOverSr = twoPi / sampleRate.toDouble()
    val clickAttackSamples = max(1.0, 0.002 * sampleRate)
    val releaseLenSamples = max(1.0, 0.065 * sampleRate)
    val nyquistLimit = sampleRate * 0.44
    var isPlaying = false

    while (running) {
      val rendered = synchronized(lock) {
        var anyActive = false
        for (v in voices) {
          if (v.active) {
            anyActive = true
            break
          }
        }
        if (!anyActive) {
          if (isPlaying) {
            try {
              track.pause()
              track.flush()
            } catch (_: Exception) {
            }
            isPlaying = false
          }
          try {
            lock.wait(250)
          } catch (_: InterruptedException) {
            return
          }
          false
        } else {
          val p1Amp = h1
          val p2Amp = h2
          val p3Amp = h3
          val p4Amp = h4
          val p5Amp = h5
          val p6Amp = h6
          val hNorm = harmonicNorm
          val voiceAttackDefault = max(1.0, attackSec * sampleRate)
          val dScale = decayScale
          val bDecay = brightnessDecay

          floatBuf.fill(0.0)
          for (v in voices) {
            if (!v.active) continue
            val inc1 = v.freq * twoPiOverSr
            val inc2 = inc1 * 2.0
            val inc3 = inc1 * 3.0
            val inc4 = inc1 * 4.0
            val inc5 = inc1 * 5.0
            val inc6 = inc1 * 6.0
            val hasH2 = p2Amp > 0.005 && (v.freq * 2.0) < nyquistLimit
            val hasH3 = p3Amp > 0.005 && (v.freq * 3.0) < nyquistLimit
            val hasH4 = p4Amp > 0.005 && (v.freq * 4.0) < nyquistLimit
            val hasH5 = p5Amp > 0.005 && (v.freq * 5.0) < nyquistLimit
            val hasH6 = p6Amp > 0.005 && (v.freq * 6.0) < nyquistLimit
            val baseTau = max(0.32, 1.45 - max(0, v.midi - 48) * 0.022)
            val decayTauSec = if (v.isClick) 0.016 else max(0.18, min(3.8, baseTau * dScale))
            val decayRate = 1.0 / (decayTauSec * sampleRate.toDouble())
            val gainScale = if (v.isClick) (0.24 * v.velocity) else (0.26 * v.velocity)
            val voiceAttack = if (v.isClick) clickAttackSamples else voiceAttackDefault

            for (n in 0 until chunkSize) {
              val age = v.ageSamples.toDouble()
              val attackEnv = if (age < voiceAttack) (age / voiceAttack) else 1.0
              val decayEnv = exp(-age * decayRate)
              var relEnv = 1.0
              if (v.releasing) {
                relEnv = max(0.0, 1.0 - v.releaseSamples.toDouble() / releaseLenSamples)
                v.releaseSamples += 1L
                if (relEnv <= 0.0005) {
                  v.active = false
                  break
                }
              } else if (v.ageSamples >= v.durationSamples) {
                v.releasing = true
                v.releaseSamples = 0L
              }

              val sample = if (v.isClick) {
                sin(v.phase1) * attackEnv * decayEnv * relEnv * gainScale
              } else {
                val dr = age * decayRate * bDecay
                val p1 = p1Amp * sin(v.phase1)
                val p2 = if (hasH2) p2Amp * sin(v.phase2) * exp(-dr * 0.55) else 0.0
                val p3 = if (hasH3) p3Amp * sin(v.phase3) * exp(-dr * 1.15) else 0.0
                val p4 = if (hasH4) p4Amp * sin(v.phase4) * exp(-dr * 1.85) else 0.0
                val p5 = if (hasH5) p5Amp * sin(v.phase5) * exp(-dr * 2.55) else 0.0
                val p6 = if (hasH6) p6Amp * sin(v.phase6) * exp(-dr * 3.25) else 0.0
                (p1 + p2 + p3 + p4 + p5 + p6) * hNorm * attackEnv * decayEnv * relEnv * gainScale
              }
              floatBuf[n] += sample

              v.phase1 += inc1
              if (v.phase1 >= twoPi) v.phase1 -= twoPi
              if (!v.isClick) {
                if (hasH2) {
                  v.phase2 += inc2
                  if (v.phase2 >= twoPi) v.phase2 -= twoPi
                }
                if (hasH3) {
                  v.phase3 += inc3
                  if (v.phase3 >= twoPi) v.phase3 -= twoPi
                }
                if (hasH4) {
                  v.phase4 += inc4
                  if (v.phase4 >= twoPi) v.phase4 -= twoPi
                }
                if (hasH5) {
                  v.phase5 += inc5
                  if (v.phase5 >= twoPi) v.phase5 -= twoPi
                }
                if (hasH6) {
                  v.phase6 += inc6
                  if (v.phase6 >= twoPi) v.phase6 -= twoPi
                }
              }
              v.ageSamples += 1L

              if (decayEnv < 0.0008) {
                v.active = false
                break
              }
            }
          }
          true
        }
      }

      if (!rendered) continue

      if (!isPlaying) {
        try {
          track.play()
          isPlaying = true
        } catch (_: Exception) {
          continue
        }
      }

      for (n in 0 until chunkSize) {
        val x = floatBuf[n]
        val limited = if (x > 0.85 || x < -0.85) tanh(x) else x
        val s = (limited * 32767.0).toInt().coerceIn(-32767, 32767)
        pcmBuf[n] = s.toShort()
      }

      try {
        track.write(pcmBuf, 0, chunkSize)
      } catch (_: Exception) {
      }
    }
  }

  private fun shutdown() {
    synchronized(lock) {
      running = false
      for (v in voices) {
        v.active = false
      }
      lock.notifyAll()
    }
    try {
      renderThread?.join(300)
    } catch (_: Exception) {
    }
    renderThread = null
    try {
      audioTrack?.stop()
      audioTrack?.release()
    } catch (_: Exception) {
    }
    audioTrack = null
  }
}
