import * as fs from 'fs';
import * as path from 'path';
import { PolyphonicPianoDetector } from '../src/dsp/polyphonicDetector';
import {
  ACOUSTIC_ENVIRONMENTS,
  AcousticEnvironmentPreset,
  encodeWav16,
  evaluateDetectorOnSong,
  renderAcousticPianoAudio,
  renderBarChatterOnly,
  songToSimEvents,
} from '../src/sim/acousticPianoSim';
import {
  SONG_CHORD_PROGRESSION,
  SONG_MINUET_G,
  SONG_ODE_TO_JOY,
  SONG_TWINKLE,
} from '../src/songs/library';
import { SheetSong } from '../src/songs/types';

interface EvalScenario {
  id: string;
  song: SheetSong;
  envId: string;
  chatterOnlySec?: number;
}

const SCENARIOS: EvalScenario[] = [
  {
    id: '01_living_room_ode_to_joy',
    song: SONG_ODE_TO_JOY,
    envId: 'living_room_upright',
  },
  {
    id: '02_noisy_bar_honkytonk_twinkle',
    song: SONG_TWINKLE,
    envId: 'noisy_bar_honkytonk',
  },
  {
    id: '03_rowdy_bar_speech_storm_twinkle',
    song: SONG_TWINKLE,
    envId: 'loud_bar_speech_storm',
  },
  {
    id: '04_noisy_bar_four_chords',
    song: SONG_CHORD_PROGRESSION,
    envId: 'noisy_bar_honkytonk',
  },
  {
    id: '05_bar_chatter_zero_piano_torture',
    song: SONG_TWINKLE,
    envId: 'loud_bar_speech_storm',
    chatterOnlySec: 6.0,
  },
  {
    id: '06_old_detuned_minuet_g',
    song: SONG_MINUET_G,
    envId: 'old_detuned_piano',
  },
];

export function exportAllEvalTraces(outDir: string): Array<{ id: string; tracePath: string; wavPath: string; f1: number; fp: number; tp: number; exp: number; a4: number; lat: number }> {
  fs.mkdirSync(outDir, { recursive: true });
  const summaryRows: Array<{ id: string; tracePath: string; wavPath: string; f1: number; fp: number; tp: number; exp: number; a4: number; lat: number }> = [];

  for (const sc of SCENARIOS) {
    const env: AcousticEnvironmentPreset =
      ACOUSTIC_ENVIRONMENTS.find((e) => e.id === sc.envId) ?? ACOUSTIC_ENVIRONMENTS[0];
    const leadInSec = sc.chatterOnlySec ? 0 : 0.45;
    const simEvents = sc.chatterOnlySec ? [] : songToSimEvents(sc.song);
    const pcm = sc.chatterOnlySec
      ? renderBarChatterOnly(sc.chatterOnlySec, env, 9001)
      : renderAcousticPianoAudio(simEvents, env, { leadInSec, tailPadSec: 0.6, seed: 2026 });

    const wavBytes = encodeWav16(pcm, env.sampleRate);
    const wavPath = path.join(outDir, `${sc.id}.wav`);
    fs.writeFileSync(wavPath, Buffer.from(wavBytes));

    // Stream through PolyphonicPianoDetector and record compact frame-by-frame trace
    const detector = new PolyphonicPianoDetector({ sampleRate: env.sampleRate });
    const framesOut: Array<{
      timeMs: number;
      rmsDb: number;
      noiseFloorDb: number;
      estimatedA4Hz: number;
      tonalityScore: number;
      activeNotes: Array<{ midi: number; name: string }>;
      chord: string | null;
      noteEnergies: number[];
    }> = [];
    const detectedOnsets: Array<{ midi: number; name: string; timeMs: number; isReattack?: boolean }> = [];

    for (let offset = 0; offset < pcm.length; offset += 512) {
      const slice = pcm.subarray(offset, Math.min(pcm.length, offset + 512));
      for (const f of detector.processSamples(slice)) {
        for (const ev of f.events) {
          if (ev.type === 'noteOn') {
            detectedOnsets.push({
              midi: ev.midi,
              name: ev.name,
              timeMs: Math.round(ev.timeMs),
              isReattack: ev.isReattack,
            });
          }
        }
        framesOut.push({
          timeMs: Math.round(f.timeMs),
          rmsDb: Number(f.rmsDb.toFixed(1)),
          noiseFloorDb: Number(f.noiseFloorDb.toFixed(1)),
          estimatedA4Hz: Number(f.estimatedA4Hz.toFixed(2)),
          tonalityScore: Number(f.tonalityScore.toFixed(3)),
          activeNotes: f.activeNotes.map((n) => ({ midi: n.midi, name: n.name })),
          chord: f.chord?.symbol ?? null,
          noteEnergies: Array.from(f.noteEnergies, (v) => Number(v.toFixed(2))),
        });
      }
    }

    // Match ground truth for roll overlay
    const expected = sc.chatterOnlySec
      ? []
      : sc.song.notes.map((n, idx) => ({
          id: n.id,
          midi: n.midi,
          name: n.name,
          hand: n.hand,
          beat: n.beat,
          durationBeats: n.durationBeats,
          expectedMs: Math.round((leadInSec + simEvents[idx].startSec) * 1000),
          matched: false,
          matchedTimeMs: -1,
        }));

    const detMatched = new Array<boolean>(detectedOnsets.length).fill(false);
    for (const exp of expected) {
      let bestIdx = -1;
      let bestDist = Infinity;
      for (let j = 0; j < detectedOnsets.length; j++) {
        if (detMatched[j] || detectedOnsets[j].midi !== exp.midi) continue;
        const diff = detectedOnsets[j].timeMs - exp.expectedMs;
        if (diff >= -50 && diff <= 155 && Math.abs(diff) < bestDist) {
          bestDist = Math.abs(diff);
          bestIdx = j;
        }
      }
      if (bestIdx !== -1) {
        exp.matched = true;
        exp.matchedTimeMs = detectedOnsets[bestIdx].timeMs;
        detMatched[bestIdx] = true;
      }
    }

    const spurious = detectedOnsets.filter((_, j) => !detMatched[j]);
    const metrics = sc.chatterOnlySec
      ? {
          f1: spurious.length === 0 ? 1 : 0,
          precision: spurious.length === 0 ? 1 : 0,
          recall: 1,
          truePositives: 0,
          falsePositives: spurious.length,
          expectedCount: 0,
          octaveErrors: 0,
          meanLatencyMs: 0,
          estimatedA4Hz: framesOut[framesOut.length - 1]?.estimatedA4Hz ?? 440,
        }
      : evaluateDetectorOnSong(sc.song, env);

    const tracePath = path.join(outDir, `${sc.id}.trace.json`);
    fs.writeFileSync(
      tracePath,
      JSON.stringify({
        id: sc.id,
        song: sc.chatterOnlySec
          ? { ...sc.song, title: 'ZERO-PIANO BAR CHATTER TORTURE (0 Notes Expected)' }
          : sc.song,
        env,
        durationSec: pcm.length / env.sampleRate,
        leadInMs: leadInSec * 1000,
        metrics: {
          f1: metrics.f1,
          precision: metrics.precision,
          recall: metrics.recall,
          truePositives: metrics.truePositives,
          falsePositives: metrics.falsePositives,
          expectedCount: metrics.expectedCount,
          octaveErrors: metrics.octaveErrors,
          meanLatencyMs: metrics.meanLatencyMs,
          estimatedA4Hz: metrics.estimatedA4Hz,
        },
        expected,
        spurious,
        frames: framesOut,
      }),
    );

    summaryRows.push({
      id: sc.id,
      tracePath,
      wavPath,
      f1: metrics.f1,
      fp: metrics.falsePositives,
      tp: metrics.truePositives,
      exp: metrics.expectedCount,
      a4: metrics.estimatedA4Hz,
      lat: metrics.meanLatencyMs,
    });
  }

  return summaryRows;
}
