package expo.modules.pianomidi

import android.content.Context
import android.media.midi.MidiDevice
import android.media.midi.MidiDeviceInfo
import android.media.midi.MidiManager
import android.media.midi.MidiOutputPort
import android.media.midi.MidiReceiver
import android.os.Build
import android.os.Handler
import android.os.Looper
import expo.modules.kotlin.modules.Module
import expo.modules.kotlin.modules.ModuleDefinition
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executor

class PianoMidiModule : Module() {
  private val mainHandler = Handler(Looper.getMainLooper())
  private val mainExecutor = Executor { runnable -> mainHandler.post(runnable) }
  private val openDevices = ConcurrentHashMap<Int, MidiDevice>()
  private val openPorts = ConcurrentHashMap<Int, List<MidiOutputPort>>()
  private val deviceNames = ConcurrentHashMap<Int, String>()
  private var midiManager: MidiManager? = null
  private var deviceCallback: MidiManager.DeviceCallback? = null
  private var isListening = false
  @Volatile private var messageCount = 0

  override fun definition() = ModuleDefinition {
    Name("PianoMidi")

    Events("onMidiMessage", "onDevicesChanged")

    AsyncFunction("startListening") {
      startAndroidMidi()
    }

    AsyncFunction("stopListening") {
      stopAndroidMidi()
    }

    AsyncFunction("getConnectedDevices") {
      deviceNames.values.distinct().sorted()
    }

    AsyncFunction("rescanDevices") {
      rescanAndroidMidi()
    }

    AsyncFunction("getDiagnostics") {
      collectDiagnostics()
    }

    OnDestroy {
      stopAndroidMidi()
    }
  }

  private fun queryMidiDevices(manager: MidiManager): List<MidiDeviceInfo> {
    return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
      manager.getDevicesForTransport(MidiManager.TRANSPORT_MIDI_BYTE_STREAM).toList()
    } else {
      @Suppress("DEPRECATION")
      manager.devices.toList()
    }
  }

  private fun rescanAndroidMidi(): List<String> {
    if (!isListening) {
      return startAndroidMidi()
    }
    val manager = midiManager ?: return emptyList()
    val existing = queryMidiDevices(manager)
    for (info in existing) {
      connectDevice(manager, info)
    }
    emitDevicesChanged()
    return deviceNames.values.distinct().sorted()
  }

  private fun collectDiagnostics(): Map<String, Any> {
    val manager = midiManager
    val allEndpoints = mutableListOf<String>()
    if (manager != null) {
      for (info in queryMidiDevices(manager)) {
        val props = info.properties
        val name = props.getString(MidiDeviceInfo.PROPERTY_NAME)
          ?: props.getString(MidiDeviceInfo.PROPERTY_PRODUCT)
          ?: "USB MIDI #${info.id}"
        allEndpoints.add("$name (out:${info.outputPortCount})")
      }
    }
    val connected = deviceNames.values.distinct().sorted()
    return mapOf(
      "platform" to "android-midi",
      "listening" to isListening,
      "sourceCount" to allEndpoints.size,
      "connectedDevices" to connected,
      "allEndpoints" to allEndpoints,
      "clientStatus" to 0,
      "portStatus" to 0,
      "notifyCount" to connected.size,
      "lastNotify" to if (connected.isNotEmpty()) "connected" else "none",
      "messageCount" to messageCount
    )
  }

  private fun startAndroidMidi(): List<String> {
    if (isListening) {
      return rescanAndroidMidi()
    }
    val context = appContext.reactContext ?: return emptyList()
    val manager = context.getSystemService(Context.MIDI_SERVICE) as? MidiManager ?: return emptyList()
    midiManager = manager
    isListening = true

    val cb = object : MidiManager.DeviceCallback() {
      override fun onDeviceAdded(device: MidiDeviceInfo) {
        connectDevice(manager, device)
      }

      override fun onDeviceRemoved(device: MidiDeviceInfo) {
        disconnectDevice(device.id)
      }
    }
    deviceCallback = cb
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
      manager.registerDeviceCallback(MidiManager.TRANSPORT_MIDI_BYTE_STREAM, mainExecutor, cb)
    } else {
      @Suppress("DEPRECATION")
      manager.registerDeviceCallback(cb, mainHandler)
    }

    val existing = queryMidiDevices(manager)
    for (info in existing) {
      connectDevice(manager, info)
    }

    return deviceNames.values.distinct().sorted()
  }

  private fun stopAndroidMidi() {
    isListening = false
    deviceCallback?.let { cb ->
      try {
        midiManager?.unregisterDeviceCallback(cb)
      } catch (_: Exception) {
      }
    }
    deviceCallback = null
    for (id in openDevices.keys.toList()) {
      disconnectDevice(id)
    }
    openPorts.clear()
    openDevices.clear()
    deviceNames.clear()
  }

  private fun connectDevice(manager: MidiManager, info: MidiDeviceInfo) {
    if (info.outputPortCount <= 0 || openDevices.containsKey(info.id)) return
    val props = info.properties
    val name = props.getString(MidiDeviceInfo.PROPERTY_NAME)
      ?: props.getString(MidiDeviceInfo.PROPERTY_PRODUCT)
      ?: "USB MIDI Piano"

    manager.openDevice(info, { device ->
      if (device == null || !isListening) return@openDevice
      val ports = mutableListOf<MidiOutputPort>()
      for (portIdx in 0 until info.outputPortCount) {
        val outPort = device.openOutputPort(portIdx) ?: continue
        outPort.connect(PianoMidiReceiver(name))
        ports.add(outPort)
      }
      if (ports.isNotEmpty()) {
        openDevices[info.id] = device
        openPorts[info.id] = ports
        deviceNames[info.id] = name
        emitDevicesChanged()
      } else {
        try {
          device.close()
        } catch (_: Exception) {
        }
      }
    }, mainHandler)
  }

  private fun disconnectDevice(deviceId: Int) {
    openPorts.remove(deviceId)?.forEach { port ->
      try {
        port.close()
      } catch (_: Exception) {
      }
    }
    openDevices.remove(deviceId)?.let { dev ->
      try {
        dev.close()
      } catch (_: Exception) {
      }
    }
    if (deviceNames.remove(deviceId) != null) {
      emitDevicesChanged()
    }
  }

  private fun emitDevicesChanged() {
    val names = deviceNames.values.distinct().sorted()
    mainHandler.post {
      try {
        sendEvent("onDevicesChanged", mapOf("devices" to names))
      } catch (_: Exception) {
      }
    }
  }

  private inner class PianoMidiReceiver(private val deviceName: String) : MidiReceiver() {
    private var runningStatus = 0

    override fun onSend(msg: ByteArray, offset: Int, count: Int, timestamp: Long) {
      var i = offset
      val end = offset + count
      while (i < end) {
        val raw = msg[i].toInt() and 0xFF
        if (raw >= 0xF8) {
          i++
          continue
        }
        val status: Int
        if (raw >= 0x80) {
          status = raw
          runningStatus = if (status < 0xF0) status else 0
          i++
        } else {
          status = runningStatus
        }

        val cmd = status and 0xF0
        if (cmd == 0x90 || cmd == 0x80 || cmd == 0xB0) {
          if (i + 1 >= end) break
          val data1 = msg[i].toInt() and 0x7F
          val data2 = msg[i + 1].toInt() and 0x7F
          i += 2
          // Forward Note-On, Note-Off, and CC 64 Sustain Pedal
          if (cmd == 0x90 || cmd == 0x80 || data1 == 64) {
            messageCount++
            sendEvent("onMidiMessage", mapOf(
              "status" to status,
              "data1" to data1,
              "data2" to data2,
              "deviceName" to deviceName
            ))
          }
        } else if (cmd == 0xA0 || cmd == 0xE0) {
          i += 2
        } else if (cmd == 0xC0 || cmd == 0xD0) {
          i += 1
        } else {
          i++
        }
      }
    }
  }
}
