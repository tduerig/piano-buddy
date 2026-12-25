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

    OnDestroy {
      shutdown()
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
    val freq = 440.0 * 2.0.pow((midi - 69.0) / 12.0)
    val durSamples = (clampedDur * sampleRate).toLong()

    synchronized(lock) {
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
    val attackSamples = max(1.0, 0.006 * sampleRate)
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
          floatBuf.fill(0.0)
          for (v in voices) {
            if (!v.active) continue
          val inc1 = v.freq * twoPiOverSr
          val inc2 = inc1 * 2.0
          val inc3 = inc1 * 3.0
          val inc4 = inc1 * 4.0
          val hasH2 = (v.freq * 2.0) < nyquistLimit
          val hasH3 = (v.freq * 3.0) < nyquistLimit
          val hasH4 = (v.freq * 4.0) < nyquistLimit
          val decayTauSec = if (v.isClick) 0.016 else max(0.32, 1.45 - max(0, v.midi - 48) * 0.022)
          val decayRate = 1.0 / (decayTauSec * sampleRate.toDouble())
          val gainScale = if (v.isClick) (0.24 * v.velocity) else (0.26 * v.velocity)

          for (n in 0 until chunkSize) {
            val age = v.ageSamples.toDouble()
            val attackEnv = if (age < attackSamples) (age / attackSamples) else 1.0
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
              val p1 = sin(v.phase1)
              val p2 = if (hasH2) 0.44 * sin(v.phase2) * exp(-age * decayRate * 0.6) else 0.0
              val p3 = if (hasH3) 0.20 * sin(v.phase3) * exp(-age * decayRate * 1.4) else 0.0
              val p4 = if (hasH4) 0.08 * sin(v.phase4) * exp(-age * decayRate * 2.4) else 0.0
              (p1 + p2 + p3 + p4) * 0.62 * attackEnv * decayEnv * relEnv * gainScale
            }
            floatBuf[n] += sample

            v.phase1 += inc1
            if (v.phase1 >= twoPi) v.phase1 -= twoPi
            if (!v.isClick) {
              v.phase2 += inc2
              if (v.phase2 >= twoPi) v.phase2 -= twoPi
              v.phase3 += inc3
              if (v.phase3 >= twoPi) v.phase3 -= twoPi
              v.phase4 += inc4
              if (v.phase4 >= twoPi) v.phase4 -= twoPi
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
