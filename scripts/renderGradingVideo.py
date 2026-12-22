#!/usr/bin/env python3
"""
Closed-loop Piano Buddy Grading Video Renderer.
Takes a JSON DSP trace + synthesized WAV audio from acousticPianoSim.ts and renders
a 1280x720 25fps MP4 grading video showing:
  - Live telemetry (Auto-A4 lock, RMS/Noise Floor, running TP/FP/F1)
  - Concert-ivory Static Grand Staff with moving golden playhead bar & hit/miss/ghost notes
  - Live 61-key Crystalline Piano Prominence Spectrum (piercing through bar chatter!)
  - Ground-truth vs Detected onset roll (exposing every TP, FP, and latency ms)
"""
import json
import math
import os
import subprocess
import sys
from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 720
FPS = 25

# Palette
BG_DARK = (11, 15, 23)
CARD_DARK = (19, 26, 41)
BORDER_DARK = (51, 65, 85)
PAPER = (250, 248, 243)
PAPER_HDR = (243, 239, 228)
INK = (24, 28, 36)
STAFF_LINE = (100, 116, 139)
EMERALD = (16, 185, 129)
AMBER = (245, 158, 11)
ROSE = (244, 63, 94)
CYAN = (56, 189, 248)
SLATE = (148, 163, 184)
WHITE = (248, 250, 252)

LETTER_TO_DIATONIC = {"C": 0, "D": 1, "E": 2, "F": 3, "G": 4, "A": 5, "B": 6}
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def load_font(size: int, bold: bool = False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


FONT_TITLE = load_font(22, True)
FONT_SUB = load_font(14, False)
FONT_MED_B = load_font(16, True)
FONT_SM_B = load_font(13, True)
FONT_SM = load_font(12, False)
FONT_XS = load_font(10, True)


def midi_to_name(m: int) -> str:
    return f"{NOTE_NAMES[m % 12]}{(m // 12) - 1}"


def parse_diatonic(name: str):
    letter = name[0].upper()
    acc = ""
    rest = name[1:]
    if rest and rest[0] in ("#", "b"):
        acc = rest[0]
        rest = rest[1:]
    octave = int(rest)
    return letter, acc, octave, octave * 7 + LETTER_TO_DIATONIC[letter]


def diatonic_to_y(diatonic: int, hand: str, treble_top: int, bass_top: int, spacing: int) -> float:
    top_d = 38 if hand == "treble" else 26  # F5 or A3
    top_y = treble_top if hand == "treble" else bass_top
    return top_y + (top_d - diatonic) * (spacing / 2.0)


def render_video(trace_path: str, wav_path: str, mp4_path: str, shot_path: str):
    with open(trace_path, "r") as f:
        trace = json.load(f)

    song = trace["song"]
    env = trace["env"]
    metrics = trace["metrics"]
    frames_data = trace["frames"]
    expected = trace["expected"]  # [{id, midi, name, hand, beat, durationBeats, expectedMs, matched, matchedTimeMs}]
    spurious = trace["spurious"]  # [{midi, name, timeMs}]
    duration_sec = trace["durationSec"]
    lead_in_ms = trace["leadInMs"]
    bpm = song["bpm"]
    bpm_measure = song["timeSignature"][0] * (4.0 / song["timeSignature"][1])
    measures_per_sys = song["measuresPerSystem"]
    sys_beats = bpm_measure * measures_per_sys
    total_frames = max(1, int(math.ceil(duration_sec * FPS)))

    # Pipe raw RGB24 frames directly into ffmpeg (fast, zero temp PNG disk bloat!)
    cmd = [
        "ffmpeg",
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}",
        "-r", str(FPS),
        "-i", "-",
        "-i", wav_path,
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "22",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "160k",
        "-shortest",
        mp4_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    frame_ptr = 0
    shot_frame_idx = int(total_frames * 0.62)

    for f_idx in range(total_frames):
        t_ms = (f_idx / FPS) * 1000.0
        while frame_ptr + 1 < len(frames_data) and frames_data[frame_ptr + 1]["timeMs"] <= t_ms:
            frame_ptr += 1
        snap = frames_data[frame_ptr] if frames_data else {
            "timeMs": t_ms, "rmsDb": -70, "noiseFloorDb": -70, "estimatedA4Hz": 440.0,
            "tonalityScore": 0.0, "activeNotes": [], "chord": None, "noteEnergies": [0]*61,
        }

        img = Image.new("RGB", (W, H), BG_DARK)
        draw = ImageDraw.Draw(img)

        # --- TOP TELEMETRY BAR ---
        draw.rounded_rectangle([16, 12, W - 16, 76], radius=12, fill=CARD_DARK, outline=BORDER_DARK, width=1)
        short_title = song["title"][:28] + ("…" if len(song["title"]) > 28 else "")
        draw.text((30, 19), f"PIANO BUDDY EVAL  •  {short_title}", font=FONT_MED_B, fill=WHITE)
        draw.text((30, 46), f"{env['name']} | {env['globalDetuneCents']:+}¢ | Voices:{env.get('chatterSpeakers', 0)} | {env['sampleRate']//1000}kHz", font=FONT_SM, fill=CYAN)

        # Live Running TP / FP / F1 badges
        tp_so_far = sum(1 for e in expected if e["matched"] and e["matchedTimeMs"] <= t_ms)
        exp_so_far = sum(1 for e in expected if e["expectedMs"] + 155 <= t_ms)
        fp_so_far = sum(1 for s in spurious if s["timeMs"] <= t_ms)
        a4_now = snap.get("estimatedA4Hz", 440.0)
        rms_db = snap.get("rmsDb", -70.0)
        floor_db = snap.get("noiseFloorDb", -70.0)

        badges = [
            (f"AUTO-A4: {a4_now:.1f}Hz", AMBER),
            (f"SIG/FLR: {rms_db:.0f}/{floor_db:.0f}dB", SLATE),
            (f"TP: {tp_so_far}/{len(expected)}", EMERALD),
            (f"FP: {fp_so_far}", ROSE if fp_so_far > 2 else EMERALD),
            (f"FINAL F1: {metrics['f1']*100:.1f}%", EMERALD if metrics["f1"] >= 0.85 else AMBER),
        ]
        bx = W - 28
        for txt, col in reversed(badges):
            tw = draw.textlength(txt, font=FONT_SM_B) + 16
            bx -= int(tw)
            draw.rounded_rectangle([bx, 24, bx + int(tw), 58], radius=8, fill=(30, 41, 59), outline=col, width=1)
            draw.text((bx + 8, 34), txt, font=FONT_SM_B, fill=col)
            bx -= 8

        # --- CENTER: STATIC GRAND STAFF WITH MOVING PLAYHEAD ---
        sheet_x0, sheet_y0, sheet_x1, sheet_y1 = 16, 88, W - 16, 430
        draw.rounded_rectangle([sheet_x0, sheet_y0, sheet_x1, sheet_y1], radius=14, fill=PAPER, outline=(220, 214, 198), width=2)
        draw.rectangle([sheet_x0 + 2, sheet_y0 + 2, sheet_x1 - 2, sheet_y0 + 36], fill=PAPER_HDR)
        cur_beat = ((t_ms - lead_in_ms) / 1000.0) * (bpm / 60.0)
        sys_idx = max(0, int(max(0.0, cur_beat) // sys_beats)) if expected else 0
        sys_start_beat = sys_idx * sys_beats
        sys_end_beat = sys_start_beat + sys_beats

        chord_str = snap.get("chord") or (" ".join(n["name"] for n in snap.get("activeNotes", [])[:4]) or "—")
        draw.text((sheet_x0 + 16, sheet_y0 + 10), f"{song['title']}  •  {song['keyName']}  •  {song['timeSignature'][0]}/{song['timeSignature'][1]}  •  System {sys_idx + 1}", font=FONT_MED_B, fill=INK)
        draw.text((sheet_x1 - 280, sheet_y0 + 11), f"LIVE HEARD: {chord_str}", font=FONT_MED_B, fill=(2, 132, 199))

        spacing = 12
        treble_top = sheet_y0 + 96
        bass_top = sheet_y0 + 232
        staff_h = spacing * 4
        left_x = sheet_x0 + 42
        music_x0 = sheet_x0 + 138
        music_x1 = sheet_x1 - 36
        meas_w = (music_x1 - music_x0) / max(1, measures_per_sys)

        # Grand staff left bracket & lines
        draw.line([(left_x, treble_top), (left_x, bass_top + staff_h)], fill=INK, width=3)
        for i in range(5):
            y_t = treble_top + i * spacing
            y_b = bass_top + i * spacing
            draw.line([(left_x, y_t), (music_x1, y_t)], fill=STAFF_LINE, width=1)
            draw.line([(left_x, y_b), (music_x1, y_b)], fill=STAFF_LINE, width=1)
        draw.text((left_x + 10, treble_top + 10), "TREBLE", font=FONT_XS, fill=STAFF_LINE)
        draw.text((left_x + 10, bass_top + 14), "BASS", font=FONT_XS, fill=STAFF_LINE)
        draw.text((left_x + 64, treble_top + 6), str(song["timeSignature"][0]), font=FONT_MED_B, fill=INK)
        draw.text((left_x + 64, treble_top + 26), str(song["timeSignature"][1]), font=FONT_MED_B, fill=INK)
        draw.text((left_x + 64, bass_top + 6), str(song["timeSignature"][0]), font=FONT_MED_B, fill=INK)
        draw.text((left_x + 64, bass_top + 26), str(song["timeSignature"][1]), font=FONT_MED_B, fill=INK)

        for m in range(measures_per_sys + 1):
            bx_line = int(music_x0 + m * meas_w)
            draw.line([(bx_line, treble_top), (bx_line, bass_top + staff_h)], fill=INK, width=2 if m == measures_per_sys else 1)
            if m < measures_per_sys:
                draw.text((bx_line + 6, treble_top - 22), f"Bar {sys_idx * measures_per_sys + m + 1}", font=FONT_XS, fill=STAFF_LINE)

        def beat_to_x(b: float) -> float:
            lb = max(0.0, min(sys_beats, b - sys_start_beat))
            m_i = min(measures_per_sys - 1, int(lb // bpm_measure))
            bim = lb - m_i * bpm_measure
            return music_x0 + m_i * meas_w + 22 + (bim / bpm_measure) * (meas_w - 38)

        # Moving golden playhead bar
        if expected and sys_start_beat - 0.5 <= cur_beat <= sys_end_beat + 0.2:
            px = beat_to_x(max(sys_start_beat, cur_beat))
            draw.rectangle([px - 10, treble_top - 28, px + 10, bass_top + staff_h + 24], fill=(254, 243, 199))
            draw.line([(px, treble_top - 28), (px, bass_top + staff_h + 24)], fill=AMBER, width=4)
            draw.ellipse([px - 5, treble_top - 33, px + 5, treble_top - 23], fill=AMBER)

        # Draw static sheet notes in current system
        for n in expected:
            if not (sys_start_beat - 0.01 <= n["beat"] < sys_end_beat - 0.01):
                continue
            _, acc, _, diat = parse_diatonic(n["name"])
            nx = beat_to_x(n["beat"])
            ny = diatonic_to_y(diat, n["hand"], treble_top, bass_top, spacing)

            if n["matched"] and n["matchedTimeMs"] <= t_ms:
                col = EMERALD
            elif (not n["matched"]) and t_ms > n["expectedMs"] + 160:
                col = ROSE
            else:
                col = INK

            # Ledger lines
            top_d = 38 if n["hand"] == "treble" else 26
            bot_d = top_d - 8
            if diat < bot_d:
                for d in range(bot_d - 2, diat - 1, -2):
                    ly = diatonic_to_y(d, n["hand"], treble_top, bass_top, spacing)
                    draw.line([(nx - 12, ly), (nx + 12, ly)], fill=INK, width=1)
            elif diat > top_d:
                for d in range(top_d + 2, diat + 1, 2):
                    ly = diatonic_to_y(d, n["hand"], treble_top, bass_top, spacing)
                    draw.line([(nx - 12, ly), (nx + 12, ly)], fill=INK, width=1)

            if acc:
                draw.text((nx - 18, ny - 8), "#" if acc == "#" else "b", font=FONT_SM_B, fill=col)

            is_hollow = n["durationBeats"] >= 1.9
            is_whole = n["durationBeats"] >= 3.75
            draw.ellipse([nx - 7, ny - 5, nx + 7, ny + 5], fill=PAPER if is_hollow else col, outline=col, width=2)
            if not is_whole:
                mid_d = 34 if n["hand"] == "treble" else 22
                stem_up = diat < mid_d
                sx = nx + 6 if stem_up else nx - 6
                draw.line([(sx, ny), (sx, ny - 34 if stem_up else ny + 34)], fill=col, width=2)

        # Draw live detected ghost notes on staff
        ghost_x = beat_to_x(max(sys_start_beat, cur_beat)) if expected else (music_x0 + music_x1) * 0.5
        for an in snap.get("activeNotes", []):
            _, _, _, diat = parse_diatonic(an["name"])
            hand = "treble" if an["midi"] >= 60 else "bass"
            gy = diatonic_to_y(diat, hand, treble_top, bass_top, spacing)
            draw.ellipse([ghost_x - 9, gy - 7, ghost_x + 9, gy + 7], outline=CYAN, width=2)
            draw.text((ghost_x + 12, gy - 7), an["name"], font=FONT_XS, fill=(2, 132, 199))

        # --- BOTTOM LEFT: CRYSTALLINE 61-KEY PIANO SPECTRUM ---
        sp_x0, sp_y0, sp_x1, sp_y1 = 16, 444, 620, H - 16
        draw.rounded_rectangle([sp_x0, sp_y0, sp_x1, sp_y1], radius=12, fill=CARD_DARK, outline=BORDER_DARK, width=1)
        draw.text((sp_x0 + 14, sp_y0 + 10), f"CRYSTALLINE PIANO SPECTRUM (C2–C7)  •  Tonality: {snap.get('tonalityScore', 0)*100:.0f}%", font=FONT_SM_B, fill=WHITE)

        energies = snap.get("noteEnergies", [])
        active_set = {a["midi"] for a in snap.get("activeNotes", [])}
        bar_area_x0 = sp_x0 + 16
        bar_area_x1 = sp_x1 - 16
        bar_area_y0 = sp_y0 + 38
        bar_area_y1 = sp_y1 - 28
        num_bars = max(1, len(energies))
        bw = (bar_area_x1 - bar_area_x0) / num_bars
        for idx, val in enumerate(energies):
            midi = 36 + idx
            bh = max(2, int(val * (bar_area_y1 - bar_area_y0)))
            x_l = int(bar_area_x0 + idx * bw)
            x_r = max(x_l + 2, int(x_l + bw - 2))
            bcol = EMERALD if midi in active_set else (CYAN if val > 0.35 else (51, 65, 85))
            draw.rectangle([x_l, bar_area_y1 - bh, x_r, bar_area_y1], fill=bcol)
            if midi % 12 == 0:
                draw.text((x_l - 2, bar_area_y1 + 5), f"C{(midi//12)-1}", font=FONT_XS, fill=SLATE)

        # --- BOTTOM RIGHT: GROUND-TRUTH vs DETECTED ONSET ROLL ---
        rl_x0, rl_y0, rl_x1, rl_y1 = 636, 444, W - 16, H - 16
        draw.rounded_rectangle([rl_x0, rl_y0, rl_x1, rl_y1], radius=12, fill=CARD_DARK, outline=BORDER_DARK, width=1)
        draw.text((rl_x0 + 14, rl_y0 + 10), f"GROUND-TRUTH vs DETECTED ROLL  •  Mean Lat: {metrics['meanLatencyMs']:.0f}ms  •  OctErr: {metrics['octaveErrors']}", font=FONT_SM_B, fill=WHITE)

        rx0, ry0, rx1, ry1 = rl_x0 + 16, rl_y0 + 38, rl_x1 - 16, rl_y1 - 22
        total_ms = max(1000.0, duration_sec * 1000.0)
        midi_min, midi_max = 40, 84

        def map_roll(ms_val: float, m_val: int):
            x = rx0 + (max(0.0, min(total_ms, ms_val)) / total_ms) * (rx1 - rx0)
            y = ry1 - ((max(midi_min, min(midi_max, m_val)) - midi_min) / (midi_max - midi_min)) * (ry1 - ry0)
            return x, y

        # Roll playhead
        r_px, _ = map_roll(t_ms, 60)
        draw.line([(r_px, ry0), (r_px, ry1)], fill=AMBER, width=2)

        # Ground-truth rectangles
        for e in expected:
            x, y = map_roll(e["expectedMs"], e["midi"])
            w_px = max(6, ((e["durationBeats"] * 60000.0 / bpm) / total_ms) * (rx1 - rx0))
            col = EMERALD if (e["matched"] and e["matchedTimeMs"] <= t_ms) else ((ROSE if (not e["matched"] and t_ms > e["expectedMs"] + 160) else (71, 85, 105)))
            draw.rectangle([x, y - 4, min(rx1, x + w_px), y + 4], fill=col)

        # Detected onset markers (cyan diamond for TP, bright rose X for FP!)
        for e in expected:
            if e["matched"] and e["matchedTimeMs"] <= t_ms:
                x, y = map_roll(e["matchedTimeMs"], e["midi"])
                draw.ellipse([x - 3, y - 3, x + 3, y + 3], fill=WHITE)
        for sp in spurious:
            if sp["timeMs"] <= t_ms:
                x, y = map_roll(sp["timeMs"], sp["midi"])
                draw.line([(x - 4, y - 4), (x + 4, y + 4)], fill=ROSE, width=2)
                draw.line([(x - 4, y + 4), (x + 4, y - 4)], fill=ROSE, width=2)

        draw.text((rx0, ry1 + 4), "Legend: Green=TP Hit  White Dot=Detected Onset  Red Bar=Missed  Red X=False Positive", font=FONT_XS, fill=SLATE)

        if f_idx == shot_frame_idx:
            img.save(shot_path)

        proc.stdin.write(img.tobytes())

    proc.stdin.close()
    err = proc.stderr.read() if proc.stderr else b""
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {err.decode('utf-8', errors='ignore')}")
    print(f"Rendered {mp4_path} ({total_frames} frames) + {shot_path}")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        print("Usage: renderGradingVideo.py <trace.json> <audio.wav> <out.mp4> <out_shot.png>")
        sys.exit(1)
    render_video(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
