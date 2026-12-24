package expo.modules.coremidi

import android.content.Context
import android.media.midi.MidiDevice
import android.media.midi.MidiDeviceInfo
import android.media.midi.MidiManager
import android.media.midi.MidiOutputPort
import android.media.midi.MidiReceiver
import android.os.Handler
import android.os.Looper
import expo.modules.kotlin.modules.Module
import expo.modules.kotlin.modules.ModuleDefinition
import java.util.concurrent.ConcurrentHashMap

class ExpoCoreMidiModule : Module() {
  private val mainHandler = Handler(Looper.getMainLooper())
  private val openDevices = ConcurrentHashMap<Int, MidiDevice>()
  private val openPorts = ConcurrentHashMap<Int, List<MidiOutputPort>>()
  private val deviceNames = ConcurrentHashMap<Int, String>()
  private var midiManager: MidiManager? = null
  private var deviceCallback: MidiManager.DeviceCallback? = null
  private var isListening = false

  override fun definition() = ModuleDefinition {
    Name("ExpoCoreMidi")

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

    OnDestroy {
      stopAndroidMidi()
    }
  }

  private fun startAndroidMidi(): List<String> {
    if (isListening) {
      return deviceNames.values.distinct().sorted()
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
    manager.registerDeviceCallback(cb, mainHandler)

    @Suppress("DEPRECATION")
    val existing = manager.devices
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
          // Real-time 1-byte message (clock, active sensing) — skip without clearing running status
          i++
          continue
        }
        val status: Int
        if (raw >= 0x80) {
          status = raw
          if (status < 0xF0) {
            runningStatus = status
          } else {
            runningStatus = 0
          }
          i++
        } else {
          status = runningStatus
        }

        val cmd = status and 0xF0
        if (cmd == 0x90 || cmd == 0x80) {
          if (i + 1 >= end) break
          val data1 = msg[i].toInt() and 0x7F
          val data2 = msg[i + 1].toInt() and 0x7F
          i += 2
          sendEvent("onMidiMessage", mapOf(
            "status" to status,
            "data1" to data1,
            "data2" to data2,
            "deviceName" to deviceName
          ))
        } else if (cmd == 0xA0 || cmd == 0xB0 || cmd == 0xE0) {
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
