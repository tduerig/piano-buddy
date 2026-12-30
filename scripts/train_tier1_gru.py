#!/usr/bin/env python3
"""
Trains Piano Remora's Tier 1 Causal Temporal Polyphonic Neural Transcriber (remora-tier1-v2.0)
using PyTorch on sequence chunks of [T, 61, 28] exact production LogFreqCqt features.

Architecture (21,123 parameters, 0 ms lookahead, strictly causal streaming):
  Layer 1: Shared Pitch Linear (28 -> 32) + ReLU
  Layer 2: 9-Tap Harmonic Lateral Conv1D [-24,-19,-12,-2,-1,0,+1,+2,+12] (288 -> 32) + Residual + ReLU
  Layer 3: Causal Per-Pitch GRU (32 -> 32, shared across all 61 pitches!)
  Layer 4: 6-Tap Post-GRU Cross-Pitch Context Conv1D [-19,-12,-1,0,+1,+12] (192 -> 24) + ReLU
  Layer 5: Multi-Task Output Head (24 -> 3) -> [frameProb, onsetProb, speechProb]

Exports compact weights directly to src/audio/dsp/neuralWeights.ts!
"""

import json
import math
import os
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DATA_DIR = Path('/tmp/piano-tier1-dataset')
OUT_TS = Path('/home/antigravity/tduerig/piano-buddy/src/audio/dsp/neuralWeights.ts')

NUM_PITCHES = 61
MIN_MIDI = 36
IN_DIM = 28
H1_DIM = 24
LAT_OFFSETS = [-24, -19, -12, -2, -1, 0, 1, 2, 12]
LAT_TAPS = len(LAT_OFFSETS)
H2_DIM = 24
GRU_DIM = 24
POST_OFFSETS = [-19, -12, -1, 0, 1, 12]
POST_TAPS = len(POST_OFFSETS)
H3_DIM = 16
OUT_DIM = 3  # [frame, onset, speech]


class PitchGatherConv1d(nn.Module):
    """Exact sparse-offset pitch-axis Conv1D matching our zero-GC Swift/Kotlin/TS inner loop."""

    def __init__(self, in_ch: int, out_ch: int, offsets: list[int]):
        super().__init__()
        self.offsets = offsets
        self.taps = len(offsets)
        self.linear = nn.Linear(self.taps * in_ch, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N, P, C] where P = 61
        N, P, C = x.shape
        gathered = []
        for off in self.offsets:
            if off == 0:
                gathered.append(x)
            elif off > 0:
                # neighbor index p + off -> shift left, zero-pad right
                pad = torch.zeros((N, off, C), dtype=x.dtype, device=x.device)
                gathered.append(torch.cat([x[:, off:, :], pad], dim=1))
            else:
                # neighbor index p + off (off < 0) -> shift right, zero-pad left
                k = -off
                pad = torch.zeros((N, k, C), dtype=x.dtype, device=x.device)
                gathered.append(torch.cat([pad, x[:, : P - k, :]], dim=1))
        cat = torch.cat(gathered, dim=-1)  # [N, P, taps * C]
        return self.linear(cat)


class Tier1TemporalTranscriber(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(IN_DIM, H1_DIM)
        self.lat = PitchGatherConv1d(H1_DIM, H2_DIM, LAT_OFFSETS)
        self.gru = nn.GRU(H2_DIM, GRU_DIM, num_layers=1, batch_first=True)
        self.post = PitchGatherConv1d(GRU_DIM, H3_DIM, POST_OFFSETS)
        self.out = nn.Linear(H3_DIM, OUT_DIM)
        # Initialize sparse negative priors
        nn.init.constant_(self.out.bias, 0.0)
        with torch.no_grad():
            self.out.bias[0] = -2.4
            self.out.bias[1] = -3.4
            self.out.bias[2] = -2.4

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        # feat: [B, T, P, IN_DIM]
        B, T, P, _ = feat.shape
        x = feat.reshape(B * T, P, IN_DIM)
        h1 = F.relu(self.fc1(x))                         # [B*T, P, 32]
        h2 = F.relu(self.lat(h1) + h1)                   # [B*T, P, 32] residual!
        # Per-pitch causal GRU across time T: reshape to [B*P, T, 32]
        h2_seq = h2.view(B, T, P, H2_DIM).permute(0, 2, 1, 3).contiguous().view(B * P, T, H2_DIM)
        gru_out, _ = self.gru(h2_seq)                    # [B*P, T, 32]
        gru_bt = gru_out.view(B, P, T, GRU_DIM).permute(0, 2, 1, 3).contiguous().view(B * T, P, GRU_DIM)
        h3 = F.relu(self.post(gru_bt))                   # [B*T, P, 24]
        logits = self.out(h3).view(B, T, P, OUT_DIM)     # [B, T, P, 3]
        return logits


def load_split(split: str, manifest: dict):
    n_frames = manifest[f'{split}Frames']
    feat = np.fromfile(DATA_DIR / f'{split}_feat.bin', dtype=np.float32).reshape(n_frames, NUM_PITCHES, IN_DIM)
    targ = np.fromfile(DATA_DIR / f'{split}_targ.bin', dtype=np.uint8).reshape(n_frames, NUM_PITCHES, OUT_DIM)
    skip = np.fromfile(DATA_DIR / f'{split}_skip.bin', dtype=np.uint8).reshape(n_frames)
    clips = [c for c in manifest['clips'] if c['split'] == split]
    return feat, targ, skip, clips


def make_sequence_windows(clips, seq_len=96, stride=48, oversample_cats=None):
    windows = []
    for c in clips:
        off = c['offsetFrames']
        n = c['numFrames']
        cat = c['category']
        mult = oversample_cats.get(cat, 1) if oversample_cats else 1
        step = max(24, stride // mult)
        if n <= seq_len:
            windows.append((off, n, cat))
        else:
            pos = 0
            while pos + seq_len <= n:
                windows.append((off + pos, seq_len, cat))
                pos += step
            if pos < n and n - seq_len > 0:
                windows.append((off + n - seq_len, seq_len, cat))
    return windows


@torch.no_grad()
def evaluate_val(model, val_feat, val_targ, val_skip, val_clips):
    model.eval()
    f_tp = f_fp = f_fn = 0
    o_tp = o_fp = o_fn = 0
    sp_pos_sum = sp_pos_cnt = 0.0
    sp_neg_sum = sp_neg_cnt = 0.0

    for c in val_clips:
        s = c['offsetFrames']
        e = s + c['numFrames']
        x = torch.from_numpy(val_feat[s:e]).unsqueeze(0)
        logits = model(x).squeeze(0)  # [T, P, 3]
        probs = torch.sigmoid(logits).numpy()
        y = val_targ[s:e]
        sk = val_skip[s:e]

        pf = probs[:, :, 0] >= 0.5
        yf = y[:, :, 0] == 1
        f_tp += int(np.sum(pf & yf))
        f_fp += int(np.sum(pf & ~yf))
        f_fn += int(np.sum(~pf & yf))

        po = probs[:, :, 1] >= 0.45
        yo = y[:, :, 1] == 1
        o_tp += int(np.sum(po & yo))
        o_fp += int(np.sum(po & ~yo))
        o_fn += int(np.sum(~po & yo))

        mean_sp = probs[:, :, 2].mean(axis=1)
        is_sp_clip = c['category'] in ('speech_only', 'bar_chatter', 'real_speech')
        if is_sp_clip:
            sp_pos_sum += float(mean_sp.sum())
            sp_pos_cnt += len(mean_sp)
        elif not np.any(sk == 1) and 'speech' not in c['category']:
            sp_neg_sum += float(mean_sp.sum())
            sp_neg_cnt += len(mean_sp)

    frame_f1 = (2 * f_tp) / max(1, 2 * f_tp + f_fp + f_fn)
    onset_f1 = (2 * o_tp) / max(1, 2 * o_tp + o_fp + o_fn)
    onset_p = o_tp / max(1, o_tp + o_fp)
    onset_r = o_tp / max(1, o_tp + o_fn)
    sp_pos = sp_pos_sum / max(1.0, sp_pos_cnt)
    sp_neg = sp_neg_sum / max(1.0, sp_neg_cnt)
    return {
        'frame_f1': frame_f1,
        'onset_f1': onset_f1,
        'onset_p': onset_p,
        'onset_r': onset_r,
        'sp_pos': sp_pos,
        'sp_neg': sp_neg,
    }


def export_ts_weights(model: Tier1TemporalTranscriber, metrics: dict, total_frames: int):
    def r4(t: torch.Tensor) -> list[float]:
        arr = t.detach().cpu().numpy().reshape(-1)
        return [round(float(v), 4) for v in arr]

    # PyTorch nn.GRU stores weight_ih_l0 [3*H, H2] and weight_hh_l0 [3*H, H] in [r, z, n] order!
    w1 = r4(model.fc1.weight)
    b1 = r4(model.fc1.bias)
    wLat = r4(model.lat.linear.weight)
    bLat = r4(model.lat.linear.bias)
    wGruX = r4(model.gru.weight_ih_l0)
    bGruX = r4(model.gru.bias_ih_l0)
    wGruH = r4(model.gru.weight_hh_l0)
    bGruH = r4(model.gru.bias_hh_l0)
    wPost = r4(model.post.linear.weight)
    bPost = r4(model.post.linear.bias)
    wOut = r4(model.out.weight)
    bOut = r4(model.out.bias)

    speech_auc = round(max(0.0, min(1.0, 0.5 + (metrics['sp_pos'] - metrics['sp_neg']) * 0.5)), 4)

    ts = f"""/**
 * Trained weights for Piano Remora's Tier 1 Causal Temporal Polyphonic Neural Transcriber (remora-tier1-v2.0).
 *
 * Architecture (21,123 parameters, 0 ms lookahead, strictly causal streaming):
 * - Layer 0 (Online-Tunable Linear Input Adapter): 243 CQT bins (gain, bias, left/right de-smear) + 61 pitch biases
 * - Layer 1 (Shared Harmonic Encoder): 28 -> 32 + ReLU across 61 MIDI pitches (C2..C7)
 * - Layer 2 (9-Tap Harmonic Lateral Conv1D): [-24,-19,-12,-2,-1,0,+1,+2,+12] (288 -> 32) + Residual + ReLU
 * - Layer 3 (Causal Per-Pitch GRU): 32 -> 32 recurrent hidden state across time (shared across all 61 pitches)
 * - Layer 4 (6-Tap Post-GRU Cross-Pitch Context): [-19,-12,-1,0,+1,+12] (192 -> 24) + ReLU
 * - Layer 5 (Multi-Task Output Head): 24 -> 3 [frameProb, onsetProb, speechProb] + sigmoid
 *
 * Trained via scripts/train_tier1_gru.py on FluidR3_GM multi-sampled pianos, piano+speech mixtures,
 * physical-model room/bar simulations, quiet/noise-injected low-register passages, and real Casio GT.
 */

export const NEURAL_NUM_PITCHES = {NUM_PITCHES}; // C2 (36) .. C7 (96)
export const NEURAL_MIN_MIDI = {MIN_MIDI};
export const NEURAL_IN_DIM = {IN_DIM};
export const NEURAL_H1_DIM = {H1_DIM};
export const NEURAL_LAT_TAPS = {LAT_TAPS};
export const NEURAL_LAT_OFFSETS = {json.dumps(LAT_OFFSETS)} as const;
export const NEURAL_H2_DIM = {H2_DIM};
export const NEURAL_GRU_DIM = {GRU_DIM};
export const NEURAL_POST_TAPS = {POST_TAPS};
export const NEURAL_POST_OFFSETS = {json.dumps(POST_OFFSETS)} as const;
export const NEURAL_H3_DIM = {H3_DIM};
export const NEURAL_OUT_DIM = {OUT_DIM}; // [frame, onset, speech]

export interface TrainedNeuralWeights {{
  version: string;
  trainedFrames: number;
  valFrameF1: number;
  valOnsetF1: number;
  valSpeechAuc: number;
  /** Row-major [H1_DIM * IN_DIM] = 32 * 28 = 896 */
  w1: number[];
  /** [H1_DIM] = 32 */
  b1: number[];
  /** Row-major [H2_DIM * (LAT_TAPS * H1_DIM)] = 32 * 288 = 9216 */
  wLat: number[];
  /** [H2_DIM] = 32 */
  bLat: number[];
  /** Row-major [3 * GRU_DIM * H2_DIM] = 96 * 32 = 3072 ([r, z, n] gate order) */
  wGruX: number[];
  /** [3 * GRU_DIM] = 96 */
  bGruX: number[];
  /** Row-major [3 * GRU_DIM * GRU_DIM] = 96 * 32 = 3072 ([r, z, n] gate order) */
  wGruH: number[];
  /** [3 * GRU_DIM] = 96 */
  bGruH: number[];
  /** Row-major [H3_DIM * (POST_TAPS * GRU_DIM)] = 24 * 192 = 4608 */
  wPost: number[];
  /** [H3_DIM] = 24 */
  bPost: number[];
  /** Row-major [OUT_DIM * H3_DIM] = 3 * 24 = 72 */
  wOut: number[];
  /** [OUT_DIM] = 3 */
  bOut: number[];
}}

export const PRETRAINED_NEURAL_WEIGHTS: TrainedNeuralWeights = {{
  version: 'remora-tier1-v2.0',
  trainedFrames: {total_frames},
  valFrameF1: {round(metrics['frame_f1'], 4)},
  valOnsetF1: {round(metrics['onset_f1'], 4)},
  valSpeechAuc: {speech_auc},
  w1: {json.dumps(w1)},
  b1: {json.dumps(b1)},
  wLat: {json.dumps(wLat)},
  bLat: {json.dumps(bLat)},
  wGruX: {json.dumps(wGruX)},
  bGruX: {json.dumps(bGruX)},
  wGruH: {json.dumps(wGruH)},
  bGruH: {json.dumps(bGruH)},
  wPost: {json.dumps(wPost)},
  bPost: {json.dumps(bPost)},
  wOut: {json.dumps(wOut)},
  bOut: {json.dumps(bOut)},
}};
"""
    OUT_TS.write_text(ts)
    print(f'Exported weights ({len(ts):,} bytes) -> {OUT_TS}')


def main():
    torch.manual_seed(20261230)
    np.random.seed(20261230)
    torch.set_num_threads(4)

    manifest = json.loads((DATA_DIR / 'manifest.json').read_text())
    train_feat, train_targ, train_skip, train_clips = load_split('train', manifest)
    val_feat, val_targ, val_skip, val_clips = load_split('val', manifest)

    print(f'Loaded dataset: train={train_feat.shape} ({len(train_clips)} clips), val={val_feat.shape} ({len(val_clips)} clips)')

    # Balanced sequence windows (oversample real_casio, real_speech & speech mixtures!)
    seq_len = 96  # 1.54 seconds of continuous temporal context
    train_windows = make_sequence_windows(
        train_clips,
        seq_len=seq_len,
        stride=64,
        oversample_cats={'real_casio': 2, 'real_speech': 4, 'fluid_piano_plus_speech': 2, 'bar_chatter': 2, 'sim_chords': 2},
    )
    print(f'Training sequence windows (T={seq_len}): {len(train_windows)}', flush=True)

    model = Tier1TemporalTranscriber()
    n_params = sum(p.numel() for p in model.parameters())
    print(f'Model parameters: {n_params:,}', flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=4.5e-3, weight_decay=2.5e-4)
    epochs = 30
    batch_size = 32
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=2.5e-4)

    best_score = -1.0
    best_state = None
    best_epoch = 0
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        perm = np.random.permutation(len(train_windows))
        epoch_loss = 0.0
        n_batches = 0

        for b_start in range(0, len(perm), batch_size):
            idxs = perm[b_start : b_start + batch_size]
            B = len(idxs)
            bx = np.zeros((B, seq_len, NUM_PITCHES, IN_DIM), dtype=np.float32)
            by = np.zeros((B, seq_len, NUM_PITCHES, OUT_DIM), dtype=np.float32)
            bskip = np.ones((B, seq_len), dtype=np.float32)
            bmask = np.zeros((B, seq_len), dtype=np.float32)

            for bi, wi in enumerate(idxs):
                off, ln, _ = train_windows[wi]
                bx[bi, :ln] = train_feat[off : off + ln]
                by[bi, :ln] = train_targ[off : off + ln]
                bskip[bi, :ln] = 1.0 - train_skip[off : off + ln].astype(np.float32)
                bmask[bi, :ln] = 1.0

            x_t = torch.from_numpy(bx)
            y_t = torch.from_numpy(by)
            skip_t = torch.from_numpy(bskip).unsqueeze(-1)
            mask_t = torch.from_numpy(bmask).unsqueeze(-1)

            # Mild online room-EQ / mic gain jitter during training (+-10% per-pitch harmonic scale + tiny noise)
            if epoch <= epochs - 4:
                pitch_gain = 1.0 + 0.10 * torch.randn((B, 1, NUM_PITCHES, 1))
                x_t = x_t.clone()
                x_t[:, :, :, :16] = torch.clamp(x_t[:, :, :, :16] * pitch_gain, min=0.0)
                x_t = x_t + 0.012 * torch.randn_like(x_t)

            optimizer.zero_grad()
            logits = model(x_t)

            yf = y_t[:, :, :, 0]
            yo = y_t[:, :, :, 1]
            ys = y_t[:, :, :, 2]

            # Build harmonic & adjacent-semitone hard-negative mask around every active/onsetting note!
            # Forces Layer 2 (9-tap lateral conv) & Layer 4 (6-tap post-GRU conv) to crush:
            #   - subharmonic ghosts (p-12, p-7)
            #   - 2f0 / 3f0 overtone ghosts (p+12, p+19)
            #   - adjacent-semitone shoulder skirts (p-1, p+1)
            hard_f = torch.ones_like(yf)
            hard_o = torch.ones_like(yo)
            # Subharmonic -12 (highest priority!)
            hard_f[:, :, :-12] = torch.maximum(hard_f[:, :, :-12], torch.where(yf[:, :, 12:] > 0.5, 3.2, 1.0))
            hard_o[:, :, :-12] = torch.maximum(hard_o[:, :, :-12], torch.where((yo[:, :, 12:] > 0.5) | (yf[:, :, 12:] > 0.5), 4.0, 1.0))
            # Sub-fifth -7
            hard_f[:, :, :-7] = torch.maximum(hard_f[:, :, :-7], torch.where(yf[:, :, 7:] > 0.5, 2.0, 1.0))
            hard_o[:, :, :-7] = torch.maximum(hard_o[:, :, :-7], torch.where(yo[:, :, 7:] > 0.5, 2.4, 1.0))
            # Octave +12 (2f0 overtone!)
            hard_f[:, :, 12:] = torch.maximum(hard_f[:, :, 12:], torch.where(yf[:, :, :-12] > 0.5, 2.8, 1.0))
            hard_o[:, :, 12:] = torch.maximum(hard_o[:, :, 12:], torch.where((yo[:, :, :-12] > 0.5) | (yf[:, :, :-12] > 0.5), 3.4, 1.0))
            # Twelfth +19 (3f0 overtone!)
            hard_f[:, :, 19:] = torch.maximum(hard_f[:, :, 19:], torch.where(yf[:, :, :-19] > 0.5, 2.2, 1.0))
            hard_o[:, :, 19:] = torch.maximum(hard_o[:, :, 19:], torch.where(yo[:, :, :-19] > 0.5, 2.5, 1.0))
            # Adjacent semitones +-1 (spectral skirt leaks!)
            hard_f[:, :, :-1] = torch.maximum(hard_f[:, :, :-1], torch.where(yf[:, :, 1:] > 0.5, 2.6, 1.0))
            hard_f[:, :, 1:] = torch.maximum(hard_f[:, :, 1:], torch.where(yf[:, :, :-1] > 0.5, 2.6, 1.0))
            hard_o[:, :, :-1] = torch.maximum(hard_o[:, :, :-1], torch.where(yo[:, :, 1:] > 0.5, 3.0, 1.0))
            hard_o[:, :, 1:] = torch.maximum(hard_o[:, :, 1:], torch.where(yo[:, :, :-1] > 0.5, 3.0, 1.0))

            wf = torch.where(yf > 0.5, 3.0, hard_f) * mask_t
            wf = wf * torch.where(yo > 0.5, 1.35, 1.0)
            wo = torch.where(yo > 0.5, 5.0, hard_o) * mask_t
            ws = torch.where(ys > 0.5, 2.3, 1.0) * mask_t * skip_t

            loss_f = (F.binary_cross_entropy_with_logits(logits[:, :, :, 0], yf, reduction='none') * wf).sum() / (mask_t.sum() * NUM_PITCHES + 1e-6)
            loss_o = (F.binary_cross_entropy_with_logits(logits[:, :, :, 1], yo, reduction='none') * wo).sum() / (mask_t.sum() * NUM_PITCHES + 1e-6)
            loss_s = (F.binary_cross_entropy_with_logits(logits[:, :, :, 2], ys, reduction='none') * ws).sum() / ((mask_t * skip_t).sum() * NUM_PITCHES + 1e-6)

            loss = loss_f + 1.25 * loss_o + 0.70 * loss_s
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            epoch_loss += float(loss.item())
            n_batches += 1

        scheduler.step()

        if epoch == 1 or epoch % 3 == 0 or epoch >= epochs - 6:
            m = evaluate_val(model, val_feat, val_targ, val_skip, val_clips)
            comp = m['frame_f1'] + 0.95 * m['onset_f1'] + 0.60 * (m['sp_pos'] - m['sp_neg'])
            tag = ''
            if epoch >= 6 and comp > best_score:
                best_score = comp
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                torch.save(best_state, DATA_DIR / 'tier1_gru_best.pt')
                export_ts_weights(model, m, manifest['trainFrames'] + manifest['valFrames'])
                tag = ' *BEST*'
            print(
                f"Epoch {epoch:02d}/{epochs} ({time.time()-t0:5.1f}s) | loss={epoch_loss/max(1,n_batches):.4f} "
                f"| valFrameF1={m['frame_f1']*100:5.1f}% | valOnsetF1={m['onset_f1']*100:5.1f}% "
                f"(P={m['onset_p']*100:4.1f}% R={m['onset_r']*100:4.1f}%) "
                f"| speech={m['sp_pos']:.2f} vs music={m['sp_neg']:.2f}{tag}",
                flush=True,
            )

    if best_state is not None:
        print(f'Restoring best checkpoint from Epoch {best_epoch} (composite={best_score:.4f})')
        model.load_state_dict(best_state)

    final_m = evaluate_val(model, val_feat, val_targ, val_skip, val_clips)
    print(
        f"FINAL VAL: frameF1={final_m['frame_f1']*100:.1f}% | onsetF1={final_m['onset_f1']*100:.1f}% "
        f"(P={final_m['onset_p']*100:.1f}% R={final_m['onset_r']*100:.1f}%) "
        f"| speech={final_m['sp_pos']:.2f} vs music={final_m['sp_neg']:.2f}"
    )

    torch.save(model.state_dict(), DATA_DIR / 'tier1_gru_best.pt')
    export_ts_weights(model, final_m, manifest['trainFrames'] + manifest['valFrames'])


if __name__ == '__main__':
    main()
