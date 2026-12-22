# Piano Buddy Project Guidelines

## Reference Archives
- Do **not** modify files inside `AIStudio Masterworks/`; treat them as read-only historical reference snapshots.

## Audio & DSP Invariants
- Never hardcode `44100 Hz`; always pass the real hardware/stream sample rate into every FFT, Goertzel, and pitch detector.
- Every DSP improvement must pass the acoustic environment benchmark suite (`__tests__/dspBenchmark.test.ts`) across clean, reverb, detuned, noisy, and polyphonic piano fixtures.
