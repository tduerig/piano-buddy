import CoreMIDI
import ExpoModulesCore
import Foundation

public final class PianoMidiModule: Module {
  private let stateLock = NSLock()
  private var midiClient: MIDIClientRef = 0
  private var inputPort: MIDIPortRef = 0
  private var connectedSources: [MIDIEndpointRef: String] = [:]
  private var isListening = false

  private var lastClientStatus: OSStatus = noErr
  private var lastPortStatus: OSStatus = noErr
  private var lastNotifyEvent: String = "none"
  private var notifyCount: Int = 0
  private var messageCount: Int = 0

  public func definition() -> ModuleDefinition {
    Name("PianoMidi")

    Events("onMidiMessage", "onDevicesChanged")

    AsyncFunction("startListening") { () -> [String] in
      return self.startCoreMidi()
    }.runOnQueue(.main)

    AsyncFunction("stopListening") { () -> Void in
      self.stopCoreMidi()
    }.runOnQueue(.main)

    AsyncFunction("getConnectedDevices") { () -> [String] in
      return self.currentDeviceNames()
    }.runOnQueue(.main)

    AsyncFunction("rescanDevices") { () -> [String] in
      self.stateLock.lock()
      let broken = !self.isListening || self.midiClient == 0 || self.inputPort == 0 || self.lastClientStatus != noErr || self.lastPortStatus != noErr
      self.stateLock.unlock()
      if broken {
        self.stopCoreMidi()
        MIDIRestart()
        return self.startCoreMidi()
      }
      var names = self.refreshSources(emitChange: true)
      if names.isEmpty {
        MIDIRestart()
        self.scheduleDelayedRefresh(afterSeconds: 0.35)
        self.scheduleDelayedRefresh(afterSeconds: 1.2)
        names = self.refreshSources(emitChange: true)
      }
      return names
    }.runOnQueue(.main)

    AsyncFunction("getDiagnostics") { () -> [String: Any] in
      return self.collectDiagnostics()
    }.runOnQueue(.main)

    OnDestroy {
      if Thread.isMainThread {
        self.stopCoreMidi()
      } else {
        DispatchQueue.main.async { [weak self] in
          self?.stopCoreMidi()
        }
      }
    }
  }

  private func scheduleDelayedRefresh(afterSeconds delay: Double) {
    DispatchQueue.main.asyncAfter(deadline: .now() + delay) { [weak self] in
      guard let self = self else { return }
      self.stateLock.lock()
      let listening = self.isListening
      self.stateLock.unlock()
      if listening {
        self.refreshSources(emitChange: true)
      }
    }
  }

  private func startCoreMidi() -> [String] {
    stateLock.lock()
    if isListening {
      stateLock.unlock()
      return refreshSources(emitChange: true)
    }
    stateLock.unlock()

    // CoreMIDI delivers MIDINotifyBlock callbacks on the creating thread's CFRunLoop.
    // Creating on DispatchQueue.main guarantees hot-plug USB-C / USB-B / BLE notifications fire!
    var client: MIDIClientRef = 0
    let clientStatus = MIDIClientCreateWithBlock("PianoRemoraCoreMIDI" as CFString, &client) { [weak self] notificationPtr in
      guard let self = self else { return }
      let msgId = notificationPtr.pointee.messageID
      self.stateLock.lock()
      self.notifyCount += 1
      self.lastNotifyEvent = Self.notifyName(msgId)
      self.stateLock.unlock()
      if msgId == .msgSetupChanged ||
         msgId == .msgObjectAdded ||
         msgId == .msgObjectRemoved ||
         msgId == .msgPropertyChanged {
        self.refreshSources(emitChange: true)
        // USB-MIDI devices often briefly report kMIDIPropertyOffline=1 on initial attach;
        // re-probe once enumeration settles so hot-plug never misses a keyboard.
        if msgId == .msgSetupChanged || msgId == .msgObjectAdded {
          self.scheduleDelayedRefresh(afterSeconds: 0.45)
          self.scheduleDelayedRefresh(afterSeconds: 1.4)
        }
      }
    }
    stateLock.lock()
    self.lastClientStatus = clientStatus
    stateLock.unlock()
    guard clientStatus == noErr else {
      return []
    }

    var port: MIDIPortRef = 0
    let portStatus = MIDIInputPortCreateWithProtocol(
      client,
      "PianoRemoraInput" as CFString,
      ._1_0,
      &port
    ) { [weak self] eventListPtr, srcConnRefCon in
      self?.handleEventList(eventListPtr, srcConnRefCon: srcConnRefCon)
    }
    stateLock.lock()
    self.lastPortStatus = portStatus
    stateLock.unlock()
    guard portStatus == noErr else {
      MIDIClientDispose(client)
      return []
    }

    stateLock.lock()
    self.midiClient = client
    self.inputPort = port
    self.isListening = true
    stateLock.unlock()

    let initial = refreshSources(emitChange: true)
    if initial.isEmpty {
      scheduleDelayedRefresh(afterSeconds: 0.6)
      scheduleDelayedRefresh(afterSeconds: 1.8)
    }
    return initial
  }

  private func stopCoreMidi() {
    stateLock.lock()
    let client = self.midiClient
    let port = self.inputPort
    let sources = Array(self.connectedSources.keys)
    self.connectedSources.removeAll()
    self.midiClient = 0
    self.inputPort = 0
    self.isListening = false
    stateLock.unlock()

    if port != 0 {
      for src in sources {
        MIDIPortDisconnectSource(port, src)
      }
      MIDIPortDispose(port)
    }
    if client != 0 {
      MIDIClientDispose(client)
    }
  }

  @discardableResult
  private func refreshSources(emitChange: Bool) -> [String] {
    stateLock.lock()
    let port = self.inputPort
    let listening = self.isListening
    let prevSources = self.connectedSources
    stateLock.unlock()

    guard listening, port != 0 else {
      return []
    }

    let sourceCount = MIDIGetNumberOfSources()
    var activeSources: [MIDIEndpointRef: String] = [:]
    var onlineNames: Set<String> = []
    var fallbackNames: Set<String> = []

    for idx in 0..<sourceCount {
      let endpoint = MIDIGetSource(idx)
      guard endpoint != 0 else { continue }
      let offline = Self.isEndpointOffline(endpoint)
      let name = Self.endpointName(endpoint)
      if prevSources[endpoint] == nil {
        let refCon = UnsafeMutableRawPointer(bitPattern: UInt(endpoint))
        let status = MIDIPortConnectSource(port, endpoint, refCon)
        if status == noErr {
          activeSources[endpoint] = name
          if offline {
            fallbackNames.insert(name)
          } else {
            onlineNames.insert(name)
          }
        }
      } else {
        activeSources[endpoint] = name
        if offline {
          fallbackNames.insert(name)
        } else {
          onlineNames.insert(name)
        }
      }
    }

    for prevEndpoint in prevSources.keys where activeSources[prevEndpoint] == nil {
      MIDIPortDisconnectSource(port, prevEndpoint)
    }

    stateLock.lock()
    self.connectedSources = activeSources
    let names = Array(onlineNames.isEmpty ? fallbackNames : onlineNames).sorted()
    stateLock.unlock()

    if emitChange {
      DispatchQueue.main.async { [weak self] in
        self?.sendEvent("onDevicesChanged", ["devices": names])
      }
    }
    return names
  }

  private func currentDeviceNames() -> [String] {
    stateLock.lock()
    let listening = self.isListening
    stateLock.unlock()

    if listening {
      return refreshSources(emitChange: false)
    }
    let count = MIDIGetNumberOfSources()
    var names: Set<String> = []
    for idx in 0..<count {
      let ep = MIDIGetSource(idx)
      if ep != 0 && !Self.isEndpointOffline(ep) {
        names.insert(Self.endpointName(ep))
      }
    }
    return Array(names).sorted()
  }

  private func collectDiagnostics() -> [String: Any] {
    let sourceCount = MIDIGetNumberOfSources()
    var allEndpoints: [String] = []
    for idx in 0..<sourceCount {
      let ep = MIDIGetSource(idx)
      guard ep != 0 else { continue }
      let offline = Self.isEndpointOffline(ep)
      let name = Self.endpointName(ep)
      allEndpoints.append(offline ? "\(name) (offline)" : "\(name) (online)")
    }
    stateLock.lock()
    let listening = self.isListening
    let connected = Array(Set(self.connectedSources.values)).sorted()
    let clientStatus = Int(self.lastClientStatus)
    let portStatus = Int(self.lastPortStatus)
    let notifies = self.notifyCount
    let lastNotify = self.lastNotifyEvent
    let msgs = self.messageCount
    stateLock.unlock()

    return [
      "platform": "ios-coremidi",
      "listening": listening,
      "sourceCount": sourceCount,
      "connectedDevices": connected,
      "allEndpoints": allEndpoints,
      "clientStatus": clientStatus,
      "portStatus": portStatus,
      "notifyCount": notifies,
      "lastNotify": lastNotify,
      "messageCount": msgs
    ]
  }

  private static func notifyName(_ id: MIDINotificationMessageID) -> String {
    switch id {
    case .msgSetupChanged: return "setupChanged"
    case .msgObjectAdded: return "objectAdded"
    case .msgObjectRemoved: return "objectRemoved"
    case .msgPropertyChanged: return "propertyChanged"
    case .msgThruConnectionsChanged: return "thruChanged"
    case .msgSerialPortOwnerChanged: return "serialChanged"
    case .msgIOError: return "ioError"
    @unknown default: return "id(\(id.rawValue))"
    }
  }

  private func emitChannelVoice(status: Int, data1: Int, data2: Int, deviceName: String) {
    let cmd = status & 0xF0
    // Emit Note-On (0x90), Note-Off (0x80), and CC 64 Sustain Pedal (0xB0, data1 == 64)
    let isNote = cmd == 0x90 || cmd == 0x80
    let isSustainCc = cmd == 0xB0 && data1 == 64
    guard isNote || isSustainCc else { return }

    stateLock.lock()
    self.messageCount += 1
    stateLock.unlock()

    DispatchQueue.main.async { [weak self] in
      self?.sendEvent("onMidiMessage", [
        "status": status,
        "data1": data1,
        "data2": data2,
        "deviceName": deviceName
      ])
    }
  }

  private func handleEventList(
    _ eventListPtr: UnsafePointer<MIDIEventList>,
    srcConnRefCon: UnsafeMutableRawPointer?
  ) {
    let endpoint = srcConnRefCon.map { MIDIEndpointRef(truncatingIfNeeded: UInt(bitPattern: $0)) } ?? 0
    stateLock.lock()
    let deviceName = connectedSources[endpoint] ?? "MIDI Piano"
    stateLock.unlock()

    for packet in eventListPtr.unsafeSequence() {
      let wordCount = min(Int(packet.pointee.wordCount), 64)
      guard wordCount >= 1 else { continue }
      var wordsCopy = packet.pointee.words
      withUnsafeBytes(of: &wordsCopy) { rawBuf in
        var idx = 0
        while idx < wordCount {
          let word = rawBuf.load(fromByteOffset: idx * 4, as: UInt32.self)
          let msgType = (word >> 28) & 0xF
          // UMP Message Type 0x2 = MIDI 1.0 Channel Voice (32-bit, 1 word)
          if msgType == 0x2 {
            let status = Int((word >> 16) & 0xFF)
            let data1 = Int((word >> 8) & 0xFF)
            let data2 = Int(word & 0xFF)
            emitChannelVoice(status: status, data1: data1, data2: data2, deviceName: deviceName)
            idx += 1
          } else if msgType == 0x4 && idx + 1 < wordCount {
            // UMP Message Type 0x4 = MIDI 2.0 Channel Voice (64-bit, 2 words)
            let word2 = rawBuf.load(fromByteOffset: (idx + 1) * 4, as: UInt32.self)
            let status = Int((word >> 16) & 0xFF)
            let cmd = status & 0xF0
            let data1 = Int((word >> 8) & 0xFF)
            let data2: Int
            if cmd == 0xB0 {
              data2 = Int((word2 >> 25) & 0x7F)
            } else {
              let vel16 = Int((word2 >> 16) & 0xFFFF)
              data2 = vel16 > 0 ? max(1, vel16 >> 9) : 0
            }
            emitChannelVoice(status: status, data1: data1, data2: data2, deviceName: deviceName)
            idx += 2
          } else if msgType == 0x3 {
            idx += 2
          } else if msgType == 0x5 {
            idx += 4
          } else {
            idx += 1
          }
        }
      }
    }
  }

  private static func isEndpointOffline(_ endpoint: MIDIEndpointRef) -> Bool {
    var offline: Int32 = 0
    if MIDIObjectGetIntegerProperty(endpoint, kMIDIPropertyOffline, &offline) == noErr {
      return offline != 0
    }
    return false
  }

  private static func endpointName(_ endpoint: MIDIEndpointRef) -> String {
    var cfName: Unmanaged<CFString>?
    if MIDIObjectGetStringProperty(endpoint, kMIDIPropertyDisplayName, &cfName) == noErr,
       let name = cfName?.takeRetainedValue() as String?,
       !name.isEmpty {
      return name
    }
    var fallback: Unmanaged<CFString>?
    if MIDIObjectGetStringProperty(endpoint, kMIDIPropertyName, &fallback) == noErr,
       let name = fallback?.takeRetainedValue() as String?,
       !name.isEmpty {
      return name
    }
    return "USB MIDI Piano"
  }
}
