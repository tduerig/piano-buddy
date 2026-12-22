# Piano Buddy

**Busy Beaver Development** — Universal Expo (iPad / iOS + Android + Web + Homey Pi Arcade) acoustic piano practice & sight-reading companion.

Set your iPad or Android tablet on any acoustic piano music stand: Piano Buddy listens directly through the native microphone (or USB/Bluetooth MIDI), tracks polyphonic chords and repeated notes in real time, sweeps a clean playhead across a **static Grand Staff**, and coaches you with actionable tips.

## Architecture Highlights

- **Polyphonic Acoustic Piano DSP (`src/dsp/`)**
  - Explicit true hardware sample rate (`44.1 kHz / 48 kHz / 96 kHz` — never hardcoded).
  - 4096-sample Hann window zero-padded to 8192-point FFT (~54–60 ms onset latency + 5.86 Hz/bin resolution) with parabolic peak interpolation and strict cent-window gating.
  - Envelope-bounded iterative harmonic subtraction for simultaneous two-hand chords and octaves (`C3+C4`, `C3+G4`, 4-note triads) with 0 octave errors.
  - Gentle automatic A4 reference tuning tracker (`428–452 Hz`) for older slightly flat/sharp acoustic pianos.
  - Adaptive per-bin room noise floor + fundamental-gated repeated-note re-attack detection.
- **Native Low-Latency Mic Capture (`src/audio/useAudioInput.ts`)**
  - iPad / iOS: `@siteed/audio-studio` streaming raw PCM with `AVAudioSession` `Measurement` mode (disables Apple voice AGC/noise suppression that kills piano sustain) and zero disk writes.
  - Android: raw PCM streaming via `AudioRecord`.
  - Web: raw `getUserMedia` (AEC/NS/AGC off) + automatic Web MIDI API support.
- **Realistic Acoustic Environment Simulator & Benchmarks (`src/sim/acousticPianoSim.ts`)**
  - 6 physically modeled room & piano environments (`Studio 48 kHz`, `Living Room Upright`, `Old Detuned -22¢`, `Noisy Family Room`, `iPad Music Stand 44.1 kHz`, `Heavy Sustain Pedal`).
  - Run automated quantitative F1 / Precision / Recall / Latency tests via `npm test`, or open **Sim Lab** right inside the app to stream any simulated room live through the Grand Staff.
- **Static Grand Staff Sight-Reading UI (`src/components/GrandStaffView.tsx`)**
  - Publication-style Treble + Bass Grand Staff with key/time signatures, ledger lines, tappable measure jumping/looping, and a smooth moving playhead bar.
  - **Wait Mode**, **Flow Mode**, and **Free-Play Live Chord/Staff Listener**.

## Commands

```bash
npm install
npm run typecheck      # tsc --noEmit
npm test               # Acoustic DSP 6-room benchmark suite
npm run build:web      # Export static web bundle for Desktop / Homey Pi Arcade
npm run build:android  # Production Android .aab via EAS
npm run build:ios      # Production iOS / iPadOS build via EAS
```

## Historical Archive
- `AIStudio Masterworks/piano-buddy-mar-21-2026-5-14-56-pm/` is preserved read-only as the original AI Studio prototype snapshot.
