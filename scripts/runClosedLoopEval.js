#!/usr/bin/env node
const { execFileSync } = require('child_process');
const path = require('path');
const fs = require('fs');
const babel = require('@babel/core');

// Minimal on-the-fly TS require hook using project's Babel config
const Module = require('module');
const origCompile = Module.prototype._compile;
const rootDir = path.resolve(__dirname, '..');

function registerTsHook() {
  for (const ext of ['.ts', '.tsx']) {
    require.extensions[ext] = function (mod, filename) {
      const src = fs.readFileSync(filename, 'utf8');
      const { code } = babel.transformSync(src, {
        filename,
        presets: [['babel-preset-expo', { jsxRuntime: 'automatic' }]],
        plugins: [['@babel/plugin-transform-modules-commonjs']],
      });
      origCompile.call(mod, code, filename);
    };
  }
}

registerTsHook();

const outDir = process.argv[2]
  ? path.resolve(process.argv[2])
  : path.join(rootDir, 'eval-artifacts');

const { exportAllEvalTraces } = require('./generateClosedLoopEval.ts');

console.log(`Exporting synthesized WAVs + DSP traces to ${outDir}...`);
const rows = exportAllEvalTraces(outDir);

const renderer = path.join(__dirname, 'renderGradingVideo.py');
for (const row of rows) {
  const mp4Path = path.join(outDir, `${row.id}.mp4`);
  const shotPath = path.join(outDir, `${row.id}_shot.png`);
  execFileSync('python3', [renderer, row.tracePath, row.wavPath, mp4Path, shotPath], {
    stdio: 'inherit',
  });
  console.log(
    `[EVAL VIDEO] ${row.id.padEnd(36)} | F1=${(row.f1 * 100).toFixed(1)}% TP=${row.tp}/${row.exp} FP=${row.fp} A4=${row.a4.toFixed(1)}Hz Lat=${Math.round(row.lat)}ms`,
  );
}

console.log('\nAll closed-loop WAVs, MP4 grading videos, and screencaps generated!');
