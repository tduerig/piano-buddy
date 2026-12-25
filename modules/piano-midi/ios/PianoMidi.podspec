Pod::Spec.new do |s|
  s.name           = 'PianoMidi'
  s.version        = '1.0.0'
  s.summary        = 'Plug-and-play CoreMIDI USB-C and Bluetooth LE MIDI input for Piano Remora'
  s.description    = 'Listens to class-compliant USB-MIDI and BLE-MIDI digital pianos via Apple CoreMIDI, including Note-On/Off and CC 64 sustain pedal.'
  s.license        = 'MIT'
  s.author         = 'Busy Beaver Development'
  s.homepage       = 'https://github.com/tduerig/piano-buddy'
  s.platforms      = { :ios => '15.1' }
  s.swift_version  = '5.9'
  s.source         = { :git => 'https://github.com/tduerig/piano-buddy.git' }
  s.static_framework = true

  s.dependency 'ExpoModulesCore'
  s.frameworks     = 'CoreMIDI'

  s.pod_target_xcconfig = {
    'DEFINES_MODULE' => 'YES',
    'SWIFT_COMPILATION_MODE' => 'wholemodule'
  }

  s.source_files = '**/*.{h,m,swift}'
end
