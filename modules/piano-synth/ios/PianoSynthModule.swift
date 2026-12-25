import AVFoundation
import ExpoModulesCore
import Foundation
import os

private struct SynthVoice {
  var active: Bool = false
  var midi: Int32 = 0
  var freq: Double = 440.0
  var phase1: Double = 0.0
  var phase2: Double = 0.0
  var phase3: Double = 0.0
  var phase4: Double = 0.0
  var velocity: Double = 0.75
  var ageSamples: Int64 = 0
  var durationSamples: Int64 = 44100
  var releasing: Bool = false
  var releaseSamples: Int64 = 0
  var isClick: Bool = false
}

private final class PianoSynthEngine {
  private let maxVoices = 16
  private var voices: [SynthVoice]
  private var voiceLock = os_unfair_lock_s()
  private let engineLock = NSLock()

  private var audioEngine: AVAudioEngine?
  private var sourceNode: AVAudioSourceNode?
  private var sampleRate: Double = 44100.0

  init() {
    self.voices = Array(repeating: SynthVoice(), count: maxVoices)
  }

  private func ensureEngineRunning() {
    engineLock.lock()
    defer { engineLock.unlock() }

    if let existing = audioEngine, existing.isRunning {
      return
    }

    let session = AVAudioSession.sharedInstance()
    do {
      if session.category != .playAndRecord {
        try session.setCategory(
          .playAndRecord,
          mode: .measurement,
          options: [.defaultToSpeaker, .allowBluetoothA2DP, .mixWithOthers]
        )
      }
      try session.setActive(true, options: [])
    } catch {
      // Fallback: continue even if another audio session owner already configured the route
    }

    let engine = audioEngine ?? AVAudioEngine()
    let hwFormat = engine.outputNode.outputFormat(forBus: 0)
    let sr = hwFormat.sampleRate > 8000 ? hwFormat.sampleRate : 44100.0
    self.sampleRate = sr

    if sourceNode == nil {
      guard let format = AVAudioFormat(standardFormatWithSampleRate: sr, channels: 1) else {
        return
      }
      let node = AVAudioSourceNode(format: format) { [weak self] _, _, frameCount, audioBufferList -> OSStatus in
        guard let self = self else { return noErr }
        let abl = UnsafeMutableAudioBufferListPointer(audioBufferList)
        guard let buffer = abl.first, let mData = buffer.mData else { return noErr }
        let samples = mData.assumingMemoryBound(to: Float.self)
        self.render(into: samples, frameCount: Int(frameCount))
        return noErr
      }
      engine.attach(node)
      engine.connect(node, to: engine.mainMixerNode, format: format)
      engine.mainMixerNode.outputVolume = 0.9
      self.sourceNode = node
      self.audioEngine = engine
    }

    do {
      if !engine.isRunning {
        try engine.start()
      }
    } catch {
      // Non-fatal if simulator/device has no audio output route
    }
  }

  func playNote(midi: Int, velocity: Double, durationSec: Double) {
    ensureEngineRunning()
    let sr = self.sampleRate
    let clampedVel = max(0.08, min(1.0, velocity))
    let clampedDur = max(0.16, min(6.0, durationSec))
    let freq = 440.0 * pow(2.0, (Double(midi) - 69.0) / 12.0)
    let durSamples = Int64(clampedDur * sr)

    os_unfair_lock_lock(&voiceLock)
    defer { os_unfair_lock_unlock(&voiceLock) }

    // Retrigger same pitch cleanly or steal oldest voice if full
    var slot = -1
    var oldestSlot = 0
    var maxAge: Int64 = -1

    for i in 0..<maxVoices {
      if voices[i].active && !voices[i].isClick && voices[i].midi == Int32(midi) {
        slot = i
        break
      }
      if !voices[i].active && slot == -1 {
        slot = i
      }
      if voices[i].ageSamples > maxAge {
        maxAge = voices[i].ageSamples
        oldestSlot = i
      }
    }

    let idx = slot >= 0 ? slot : oldestSlot
    voices[idx] = SynthVoice(
      active: true,
      midi: Int32(midi),
      freq: freq,
      phase1: 0.0,
      phase2: 0.0,
      phase3: 0.0,
      phase4: 0.0,
      velocity: clampedVel,
      ageSamples: 0,
      durationSamples: durSamples,
      releasing: false,
      releaseSamples: 0,
      isClick: false
    )
  }

  func stopNote(midi: Int) {
    os_unfair_lock_lock(&voiceLock)
    defer { os_unfair_lock_unlock(&voiceLock) }
    for i in 0..<maxVoices {
      if voices[i].active && !voices[i].isClick && voices[i].midi == Int32(midi) && !voices[i].releasing {
        voices[i].releasing = true
        voices[i].releaseSamples = 0
      }
    }
  }

  func stopAll() {
    os_unfair_lock_lock(&voiceLock)
    defer { os_unfair_lock_unlock(&voiceLock) }
    for i in 0..<maxVoices {
      if voices[i].active && !voices[i].releasing {
        voices[i].releasing = true
        voices[i].releaseSamples = 0
      }
    }
  }

  func playMetronomeClick(isDownbeat: Bool) {
    ensureEngineRunning()
    let sr = self.sampleRate
    let freq = isDownbeat ? 1180.0 : 840.0

    os_unfair_lock_lock(&voiceLock)
    defer { os_unfair_lock_unlock(&voiceLock) }

    var slot = maxVoices - 1
    for i in 0..<maxVoices {
      if !voices[i].active {
        slot = i
        break
      }
    }
    voices[slot] = SynthVoice(
      active: true,
      midi: -1,
      freq: freq,
      phase1: 0.0,
      phase2: 0.0,
      phase3: 0.0,
      phase4: 0.0,
      velocity: isDownbeat ? 0.5 : 0.34,
      ageSamples: 0,
      durationSamples: Int64(0.05 * sr),
      releasing: false,
      releaseSamples: 0,
      isClick: true
    )
  }

  func shutdown() {
    engineLock.lock()
    if let engine = audioEngine {
      engine.stop()
      if let node = sourceNode {
        engine.detach(node)
      }
    }
    sourceNode = nil
    audioEngine = nil
    engineLock.unlock()

    os_unfair_lock_lock(&voiceLock)
    for i in 0..<maxVoices {
      voices[i].active = false
    }
    os_unfair_lock_unlock(&voiceLock)
  }

  private func render(into output: UnsafeMutablePointer<Float>, frameCount: Int) {
    let sr = self.sampleRate
    let twoPiOverSr = (2.0 * Double.pi) / sr
    let attackSamples = max(1.0, 0.006 * sr)
    let releaseLenSamples = max(1.0, 0.065 * sr)
    let nyquistLimit = sr * 0.44

    for n in 0..<frameCount {
      output[n] = 0.0
    }

    os_unfair_lock_lock(&voiceLock)
    for vIdx in 0..<maxVoices {
      if !voices[vIdx].active { continue }
      var v = voices[vIdx]
      let inc1 = v.freq * twoPiOverSr
      let inc2 = inc1 * 2.0
      let inc3 = inc1 * 3.0
      let inc4 = inc1 * 4.0
      let hasH2 = (v.freq * 2.0) < nyquistLimit
      let hasH3 = (v.freq * 3.0) < nyquistLimit
      let hasH4 = (v.freq * 4.0) < nyquistLimit
      let decayTauSec = v.isClick ? 0.016 : max(0.32, 1.45 - Double(max(0, v.midi - 48)) * 0.022)
      let decayRate = 1.0 / (decayTauSec * sr)
      let gainScale = v.isClick ? (0.24 * v.velocity) : (0.26 * v.velocity)

      for n in 0..<frameCount {
        let age = Double(v.ageSamples)
        let attackEnv = age < attackSamples ? (age / attackSamples) : 1.0
        let decayEnv = exp(-age * decayRate)
        var relEnv = 1.0
        if v.releasing {
          relEnv = max(0.0, 1.0 - Double(v.releaseSamples) / releaseLenSamples)
          v.releaseSamples += 1
          if relEnv <= 0.0005 {
            v.active = false
            break
          }
        } else if v.ageSamples >= v.durationSamples {
          v.releasing = true
          v.releaseSamples = 0
        }

        let sample: Double
        if v.isClick {
          sample = sin(v.phase1) * attackEnv * decayEnv * relEnv * gainScale
        } else {
          // Warm acoustic piano additive profile (higher partials decay faster)
          let p1 = sin(v.phase1)
          let p2 = hasH2 ? 0.44 * sin(v.phase2) * exp(-age * decayRate * 0.6) : 0.0
          let p3 = hasH3 ? 0.20 * sin(v.phase3) * exp(-age * decayRate * 1.4) : 0.0
          let p4 = hasH4 ? 0.08 * sin(v.phase4) * exp(-age * decayRate * 2.4) : 0.0
          sample = (p1 + p2 + p3 + p4) * 0.62 * attackEnv * decayEnv * relEnv * gainScale
        }

        output[n] += Float(sample)

        v.phase1 += inc1
        if v.phase1 >= 2.0 * Double.pi { v.phase1 -= 2.0 * Double.pi }
        if !v.isClick {
          v.phase2 += inc2
          if v.phase2 >= 2.0 * Double.pi { v.phase2 -= 2.0 * Double.pi }
          v.phase3 += inc3
          if v.phase3 >= 2.0 * Double.pi { v.phase3 -= 2.0 * Double.pi }
          v.phase4 += inc4
          if v.phase4 >= 2.0 * Double.pi { v.phase4 -= 2.0 * Double.pi }
        }
        v.ageSamples += 1

        if decayEnv < 0.0008 {
          v.active = false
          break
        }
      }
      voices[vIdx] = v
    }
    os_unfair_lock_unlock(&voiceLock)

    // Soft-clip master bus so thick chords stay warm and never harshly clip
    for n in 0..<frameCount {
      let x = output[n]
      if x > 0.85 || x < -0.85 {
        output[n] = tanhf(x)
      }
    }
  }
}

public final class PianoSynthModule: Module {
  private let synth = PianoSynthEngine()

  public func definition() -> ModuleDefinition {
    Name("PianoSynth")

    Function("playNote") { (midi: Int, velocity: Double, durationSec: Double) in
      self.synth.playNote(midi: midi, velocity: velocity, durationSec: durationSec)
    }

    Function("stopNote") { (midi: Int) in
      self.synth.stopNote(midi: midi)
    }

    Function("stopAll") {
      self.synth.stopAll()
    }

    Function("playMetronomeClick") { (isDownbeat: Bool) in
      self.synth.playMetronomeClick(isDownbeat: isDownbeat)
    }

    OnDestroy {
      self.synth.shutdown()
    }
  }
}
