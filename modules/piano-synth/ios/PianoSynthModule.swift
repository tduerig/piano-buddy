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
  var phase5: Double = 0.0
  var phase6: Double = 0.0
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

  // Learned / active instrument timbre parameters (protected by voiceLock)
  private var h1: Double = 1.0
  private var h2: Double = 0.44
  private var h3: Double = 0.20
  private var h4: Double = 0.08
  private var h5: Double = 0.04
  private var h6: Double = 0.02
  private var harmonicNorm: Double = 0.62
  private var attackSec: Double = 0.006
  private var decayScale: Double = 1.0
  private var brightnessDecay: Double = 1.0
  private var a4Hz: Double = 440.0

  init() {
    self.voices = Array(repeating: SynthVoice(), count: maxVoices)
  }

  func setTimbreProfile(
    harmonics: [Double],
    attackSec: Double,
    decayScale: Double,
    brightnessDecay: Double,
    a4Hz: Double
  ) {
    let p1 = harmonics.count > 0 ? max(0.2, min(1.5, harmonics[0])) : 1.0
    let p2 = harmonics.count > 1 ? max(0.0, min(1.0, harmonics[1])) : 0.44
    let p3 = harmonics.count > 2 ? max(0.0, min(0.75, harmonics[2])) : 0.20
    let p4 = harmonics.count > 3 ? max(0.0, min(0.50, harmonics[3])) : 0.08
    let p5 = harmonics.count > 4 ? max(0.0, min(0.35, harmonics[4])) : 0.04
    let p6 = harmonics.count > 5 ? max(0.0, min(0.25, harmonics[5])) : 0.02
    let sum = max(1.0, p1 + p2 * 0.85 + p3 * 0.72 + p4 * 0.6 + p5 * 0.5 + p6 * 0.4)
    let norm = min(0.95, 1.08 / sum)

    os_unfair_lock_lock(&voiceLock)
    self.h1 = p1
    self.h2 = p2
    self.h3 = p3
    self.h4 = p4
    self.h5 = p5
    self.h6 = p6
    self.harmonicNorm = norm
    self.attackSec = max(0.004, min(0.08, attackSec))
    self.decayScale = max(0.4, min(2.4, decayScale))
    self.brightnessDecay = max(0.3, min(2.4, brightnessDecay))
    self.a4Hz = max(420.0, min(462.0, a4Hz))
    os_unfair_lock_unlock(&voiceLock)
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
    let durSamples = Int64(clampedDur * sr)

    os_unfair_lock_lock(&voiceLock)
    defer { os_unfair_lock_unlock(&voiceLock) }

    let freq = self.a4Hz * pow(2.0, (Double(midi) - 69.0) / 12.0)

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
      phase5: 0.0,
      phase6: 0.0,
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
      phase5: 0.0,
      phase6: 0.0,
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
    let twoPi = 2.0 * Double.pi
    let twoPiOverSr = twoPi / sr
    let releaseLenSamples = max(1.0, 0.065 * sr)
    let nyquistLimit = sr * 0.44

    for n in 0..<frameCount {
      output[n] = 0.0
    }

    os_unfair_lock_lock(&voiceLock)
    let p1Amp = self.h1
    let p2Amp = self.h2
    let p3Amp = self.h3
    let p4Amp = self.h4
    let p5Amp = self.h5
    let p6Amp = self.h6
    let hNorm = self.harmonicNorm
    let attackSamples = max(1.0, self.attackSec * sr)
    let clickAttackSamples = max(1.0, 0.002 * sr)
    let dScale = self.decayScale
    let bDecay = self.brightnessDecay

    for vIdx in 0..<maxVoices {
      if !voices[vIdx].active { continue }
      var v = voices[vIdx]
      let inc1 = v.freq * twoPiOverSr
      let inc2 = inc1 * 2.0
      let inc3 = inc1 * 3.0
      let inc4 = inc1 * 4.0
      let inc5 = inc1 * 5.0
      let inc6 = inc1 * 6.0
      let hasH2 = p2Amp > 0.005 && (v.freq * 2.0) < nyquistLimit
      let hasH3 = p3Amp > 0.005 && (v.freq * 3.0) < nyquistLimit
      let hasH4 = p4Amp > 0.005 && (v.freq * 4.0) < nyquistLimit
      let hasH5 = p5Amp > 0.005 && (v.freq * 5.0) < nyquistLimit
      let hasH6 = p6Amp > 0.005 && (v.freq * 6.0) < nyquistLimit
      let baseTau = max(0.32, 1.45 - Double(max(0, v.midi - 48)) * 0.022)
      let decayTauSec = v.isClick ? 0.016 : max(0.18, min(3.8, baseTau * dScale))
      let decayRate = 1.0 / (decayTauSec * sr)
      let gainScale = v.isClick ? (0.24 * v.velocity) : (0.26 * v.velocity)
      let voiceAttack = v.isClick ? clickAttackSamples : attackSamples

      for n in 0..<frameCount {
        let age = Double(v.ageSamples)
        let attackEnv = age < voiceAttack ? (age / voiceAttack) : 1.0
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
          // Adaptive 6-harmonic additive re-synthesis matching the player's learned instrument!
          let dr = age * decayRate * bDecay
          let p1 = p1Amp * sin(v.phase1)
          let p2 = hasH2 ? p2Amp * sin(v.phase2) * exp(-dr * 0.55) : 0.0
          let p3 = hasH3 ? p3Amp * sin(v.phase3) * exp(-dr * 1.15) : 0.0
          let p4 = hasH4 ? p4Amp * sin(v.phase4) * exp(-dr * 1.85) : 0.0
          let p5 = hasH5 ? p5Amp * sin(v.phase5) * exp(-dr * 2.55) : 0.0
          let p6 = hasH6 ? p6Amp * sin(v.phase6) * exp(-dr * 3.25) : 0.0
          sample = (p1 + p2 + p3 + p4 + p5 + p6) * hNorm * attackEnv * decayEnv * relEnv * gainScale
        }

        output[n] += Float(sample)

        v.phase1 += inc1
        if v.phase1 >= twoPi { v.phase1 -= twoPi }
        if !v.isClick {
          if hasH2 {
            v.phase2 += inc2
            if v.phase2 >= twoPi { v.phase2 -= twoPi }
          }
          if hasH3 {
            v.phase3 += inc3
            if v.phase3 >= twoPi { v.phase3 -= twoPi }
          }
          if hasH4 {
            v.phase4 += inc4
            if v.phase4 >= twoPi { v.phase4 -= twoPi }
          }
          if hasH5 {
            v.phase5 += inc5
            if v.phase5 >= twoPi { v.phase5 -= twoPi }
          }
          if hasH6 {
            v.phase6 += inc6
            if v.phase6 >= twoPi { v.phase6 -= twoPi }
          }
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

    Function("setTimbreProfile") { (harmonics: [Double], attackSec: Double, decayScale: Double, brightnessDecay: Double, a4Hz: Double) in
      self.synth.setTimbreProfile(
        harmonics: harmonics,
        attackSec: attackSec,
        decayScale: decayScale,
        brightnessDecay: brightnessDecay,
        a4Hz: a4Hz
      )
    }

    OnDestroy {
      self.synth.shutdown()
    }
  }
}
