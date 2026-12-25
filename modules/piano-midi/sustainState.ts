/**
 * Pure, platform-agnostic MIDI Note-On/Off + CC 64 Sustain Pedal parser shared across
 * iOS CoreMIDI, Android MidiManager, Web MIDI API, and headless Node tests.
 * - Treats both 0x80 and 0x90 with velocity == 0 as Note-Off.
 * - Defers Note-Off while CC 64 sustain pedal (value >= 64) is pressed, then flushes
 *   all sustained notes cleanly when the pedal lifts (value < 64).
 */
export class MidiSustainState {
  private sustainDown = false;
  private heldKeys = new Set<number>();
  private sustainedReleases = new Set<number>();

  public reset(): void {
    this.sustainDown = false;
    this.heldKeys.clear();
    this.sustainedReleases.clear();
  }

  public isSustainPedalDown(): boolean {
    return this.sustainDown;
  }

  public processMessage(
    status: number,
    data1: number,
    data2: number,
  ): Array<{ type: 'noteOn' | 'noteOff'; midi: number; velocity: number }> {
    const cmd = status & 0xf0;
    const out: Array<{ type: 'noteOn' | 'noteOff'; midi: number; velocity: number }> = [];

    if (cmd === 0x90 && data2 > 0) {
      if (this.sustainedReleases.has(data1)) {
        this.sustainedReleases.delete(data1);
        out.push({ type: 'noteOff', midi: data1, velocity: 0 });
      }
      this.heldKeys.add(data1);
      out.push({ type: 'noteOn', midi: data1, velocity: data2 / 127 });
    } else if (cmd === 0x80 || (cmd === 0x90 && data2 === 0)) {
      this.heldKeys.delete(data1);
      if (this.sustainDown) {
        this.sustainedReleases.add(data1);
      } else {
        out.push({ type: 'noteOff', midi: data1, velocity: 0 });
      }
    } else if (cmd === 0xb0 && data1 === 64) {
      const nextDown = data2 >= 64;
      if (this.sustainDown && !nextDown) {
        for (const midi of this.sustainedReleases) {
          if (!this.heldKeys.has(midi)) {
            out.push({ type: 'noteOff', midi, velocity: 0 });
          }
        }
        this.sustainedReleases.clear();
      }
      this.sustainDown = nextDown;
    }

    return out;
  }
}
