Pod::Spec.new do |s|
  s.name           = 'PianoDsp'
  s.version        = '1.0.0'
  s.summary        = 'Hardware-accelerated Accelerate vDSP CQT, Neural Forward Pass, and QA WAV recorder for Piano Remora'
  s.description    = 'Zero-copy JSI native DSP accelerator using Apple Accelerate (vDSP/vForce) for real-time dual-rate Constant-Q spectral analysis, matrix-accelerated neural polyphonic inference, and rolling PCM16 WAV QA capture on iOS/iPadOS.'
  s.license        = 'MIT'
  s.author         = 'Busy Beaver Development'
  s.homepage       = 'https://github.com/tduerig/piano-buddy'
  s.platforms      = { :ios => '15.1' }
  s.swift_version  = '5.9'
  s.source         = { :git => 'https://github.com/tduerig/piano-buddy.git' }
  s.static_framework = true

  s.dependency 'ExpoModulesCore'
  s.frameworks     = 'Accelerate', 'Foundation'

  s.pod_target_xcconfig = {
    'DEFINES_MODULE' => 'YES',
    'SWIFT_COMPILATION_MODE' => 'wholemodule'
  }

  s.source_files = '**/*.{h,m,swift}'
end
