# Piano Buddy

**Busy Beaver Development** — Universal Expo (iPad / iOS + Android + Web + Homey Pi Arcade) acoustic piano practice & sight-reading companion.

Set your iPad or Android tablet on any acoustic piano music stand: Piano Buddy listens directly through the native microphone (or USB/Bluetooth MIDI), tracks polyphonic chords and repeated notes in real time, sweeps a clean playhead across a **static Grand Staff**, and coaches you with actionable tips.

## Architecture Highlights

- **Crystalline Bar Polyphonic Acoustic Piano DSP (`src/dsp/`)**
  - Explicit true hardware sample rate (`44.1 kHz / 48 kHz / 96 kHz` — never hardcoded).
  - 3072-sample Hann window with 512-sample hop (~10.7 ms @ 48 kHz) zero-padded to 8192-point FFT (~46–53 ms onset latency + 5.86 Hz/bin resolution) with parabolic peak interpolation and strict cent-window gating.
  - **Physics-based Piano Damper-Drop Release Detection** comparing raw un-shelved low (`k=1..3`) vs high (`k=4..6`) partials against `f0`-scaled unison-beating bounds to emit snappy `noteOff` with measured `durationMs` for staccato/normal/overlong duration grading.
  - **Local Spectral Prominence filter** (subtracts flanking spectral shelf) + **frame-to-frame pitch stationarity gate** to separate razor-sharp piano partials from broad talking voices, laughter, and bar clatter (`0` false notes on pure bar chatter).
  - **Polyphonic median Auto-A4 tuning tracker (`420–462 Hz`)** that rapidly locks onto flat (`-32¢`) or sharp (`+24¢`) bar uprights even during multi-note chords.
  - Envelope-bounded iterative harmonic subtraction + bidirectional octave-echo suppression and `noiseFloorDb`-adaptive hammer-flux re-attack gating.
- **Native Low-Latency Mic Capture (`src/audio/useAudioInput.ts`)**
  - iPad / iOS: `@siteed/audio-studio` streaming raw PCM with `AVAudioSession` `Measurement` mode (disables Apple voice AGC/noise suppression that kills piano sustain) and zero disk writes.
  - Android: raw float32 PCM streaming via `AudioRecord`.
  - Web: raw `getUserMedia` (AEC/NS/AGC off) + automatic Web MIDI API support.
- **Realistic Acoustic Environment Simulator & Closed-Loop Grading Videos (`src/sim/acousticPianoSim.ts`, `scripts/`)**
  - 8 physically modeled room & piano environments (`Studio 48 kHz`, `Living Room Upright`, `Old Detuned -22¢`, `Noisy Family Room`, `iPad Music Stand 44.1 kHz`, `Heavy Sustain Pedal`, `Noisy Bar (-32¢ Honky-Tonk)`, `Rowdy Bar (Talking Over Piano)`).
  - Run automated quantitative F1 / Precision / Recall / Latency / Duration tests via `npm test`, generate playable `.wav` synths + muxed 720p `.mp4` grading videos + screencaps via `npm run eval:videos`, or open **Sim Lab** right inside the app to stream any simulated room live through the Grand Staff.
- **Responsive Grand Staff, Honest Combo Scoring & Sheet Review Mode (`src/components/`)**
  - Publication-style Treble + Bass Grand Staff that adapts cleanly from landscape Android phones (`800×360`, 2 bars/page, spacious modal Song Picker, single-row toolbar) to tablets (`1280×800`, 4 bars/page), with tappable measure jumping/looping and a smooth moving playhead bar.
  - **Wait Mode**, **Flow Mode**, and **Free-Play Live Chord/Staff Listener** with honest accuracy (wrong keys prevent 100%/S-rank), live `1×–4×` combo multiplier HUD, `S/A/B/C/D` session grades, and optional **Review Marks** stamping wrong keys (`✕`) and `▲ SHORT` / `━ LONG` note durations directly onto the sheet music.

## Commands

```bash
npm install
npm run typecheck      # tsc --noEmit
npm test               # Acoustic DSP 8-room + bar-chatter benchmark suite
npm run eval:videos    # Generate closed-loop .wav synths, .mp4 grading videos & screencaps
npm run build:web      # Export static web bundle for Desktop / Homey Pi Arcade
npm run build:android  # Production Android .aab via EAS
npm run build:ios      # Production iOS / iPadOS build via EAS
```

## Historical Archive
- `AIStudio Masterworks/piano-buddy-mar-21-2026-5-14-56-pm/` is preserved read-only as the original AI Studio prototype snapshot.
