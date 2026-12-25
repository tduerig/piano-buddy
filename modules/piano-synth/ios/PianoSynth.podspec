Pod::Spec.new do |s|
  s.name           = 'PianoSynth'
  s.version        = '1.0.0'
  s.summary        = 'Low-latency native polyphonic piano synthesizer for Piano Remora'
  s.description    = 'Real-time 16-voice additive piano synthesis using AVAudioEngine for instant touch-keyboard feedback and Free Play Music Book replay on iOS/iPadOS.'
  s.license        = 'MIT'
  s.author         = 'Busy Beaver Development'
  s.homepage       = 'https://github.com/tduerig/piano-buddy'
  s.platforms      = { :ios => '15.1' }
  s.swift_version  = '5.9'
  s.source         = { :git => 'https://github.com/tduerig/piano-buddy.git' }
  s.static_framework = true

  s.dependency 'ExpoModulesCore'
  s.frameworks     = 'AVFoundation'

  s.pod_target_xcconfig = {
    'DEFINES_MODULE' => 'YES',
    'SWIFT_COMPILATION_MODE' => 'wholemodule'
  }

  s.source_files = '**/*.{h,m,swift}'
end
