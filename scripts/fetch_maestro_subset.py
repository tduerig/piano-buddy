#!/usr/bin/env python3
"""
Fetches a curated ~3-hour real acoustic piano subset (WAV + aligned Disklavier MIDI)
directly from MAESTRO v3.0.0 on Google Cloud Storage using HTTP Range requests
against the ZIP64 Central Directory — downloading only ~1.6 GB instead of 108 GB!
"""

import io
import json
import os
import struct
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

ZIP_URL = "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0.zip"
META_URL = "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0.json"
OUT_DIR = Path("/tmp/maestro-3h")
TARGET_TRAIN_SEC = 2.5 * 3600  # 2.5 hours train
TARGET_VAL_SEC = 0.5 * 3600    # 0.5 hours val/test


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only file backed by HTTP Range requests with a tail/header buffer."""

    def __init__(self, url: str):
        self.url = url
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=15) as r:
            self.size = int(r.headers["Content-Length"])
        self.pos = 0
        # Pre-cache the last 2 MB (covers ZIP64 End of Central Directory + entire Central Directory!)
        self.tail_start = max(0, self.size - 2 * 1024 * 1024)
        self.tail_buf = self._fetch_range(self.tail_start, self.size - 1)

    def _fetch_range(self, start: int, end: int) -> bytes:
        for attempt in range(4):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    return r.read()
            except Exception as e:
                if attempt == 3:
                    raise
                time.sleep(1.5 * (attempt + 1))
        return b""

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        self.pos = max(0, min(self.size, self.pos))
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        if n is None or n < 0:
            end = self.size - 1
        else:
            end = min(self.size - 1, self.pos + n - 1)
        if end < self.pos:
            return b""
        if self.pos >= self.tail_start:
            rel_s = self.pos - self.tail_start
            rel_e = end - self.tail_start + 1
            data = self.tail_buf[rel_s:rel_e]
        else:
            data = self._fetch_range(self.pos, end)
        self.pos += len(data)
        return data

    def readinto(self, b: bytearray) -> int:
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def select_curated_tracks(meta: dict, target_train_sec: float, target_val_sec: float) -> list[dict]:
    """Selects diverse 2-6 min pieces across years & composers totaling target train + val hours."""
    keys = sorted(meta["audio_filename"].keys(), key=int)
    by_split = {"train": [], "validation": [], "test": []}
    for k in keys:
        dur = float(meta["duration"][k])
        if dur < 110 or dur > 390:
            continue
        sp = meta["split"][k]
        if sp in by_split:
            by_split[sp].append(
                {
                    "id": k,
                    "split": sp,
                    "year": int(meta["year"][k]),
                    "composer": meta["canonical_composer"][k],
                    "title": meta["canonical_title"][k],
                    "duration": dur,
                    "audio_filename": meta["audio_filename"][k],
                    "midi_filename": meta["midi_filename"][k],
                }
            )

    def pick_diverse(pool: list[dict], target_sec: float) -> list[dict]:
        # Round-robin across recording years so we get diverse Steinway rooms, mics & acoustics!
        years = sorted(set(t["year"] for t in pool))
        buckets = {y: [t for t in pool if t["year"] == y] for y in years}
        chosen = []
        total = 0.0
        idx = 0
        while total < target_sec:
            added_any = False
            for y in years:
                b = buckets[y]
                if idx < len(b):
                    chosen.append(b[idx])
                    total += b[idx]["duration"]
                    added_any = True
                    if total >= target_sec:
                        break
            if not added_any:
                break
            idx += 1
        return chosen

    train_tracks = pick_diverse(by_split["train"], target_train_sec)
    val_tracks = pick_diverse(by_split["validation"], target_val_sec)
    return train_tracks + val_tracks


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--train-hours", type=float, default=2.5)
    ap.add_argument("--val-hours", type=float, default=0.5)
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "maestro-v3.0.0.json"
    if not meta_path.exists():
        print("Downloading MAESTRO v3.0.0 metadata...")
        urllib.request.urlretrieve(META_URL, meta_path)

    meta = json.loads(meta_path.read_text())
    selected = select_curated_tracks(meta, args.train_hours * 3600.0, args.val_hours * 3600.0)
    total_sec = sum(t["duration"] for t in selected)
    train_sec = sum(t["duration"] for t in selected if t["split"] == "train")
    val_sec = sum(t["duration"] for t in selected if t["split"] != "train")
    print(
        f"Selected {len(selected)} diverse MAESTRO pieces: "
        f"total={total_sec/3600:.2f}h (train={train_sec/3600:.2f}h, val={val_sec/3600:.2f}h)",
        flush=True,
    )

    print("Opening remote MAESTRO v3.0.0 ZIP64 Central Directory via HTTP Range...", flush=True)
    t0 = time.time()
    rf = HttpRangeFile(ZIP_URL)
    zf = zipfile.ZipFile(rf)
    names = set(zf.namelist())
    print(f"Indexed {len(names)} zip entries in {time.time()-t0:.1f}s!", flush=True)

    manifest = []
    downloaded_bytes = 0
    for i, tr in enumerate(selected, 1):
        audio_member = f"maestro-v3.0.0/{tr['audio_filename']}"
        midi_member = f"maestro-v3.0.0/{tr['midi_filename']}"
        if audio_member not in names or midi_member not in names:
            print(f"  [SKIP] missing in zip: {audio_member}", flush=True)
            continue

        out_wav = out_dir / tr["audio_filename"]
        out_mid = out_dir / tr["midi_filename"]
        out_wav.parent.mkdir(parents=True, exist_ok=True)

        if not out_mid.exists():
            out_mid.write_bytes(zf.read(midi_member))
        if not out_wav.exists():
            data = zf.read(audio_member)
            out_wav.write_bytes(data)
            downloaded_bytes += len(data)
        else:
            downloaded_bytes += out_wav.stat().st_size

        manifest.append(
            {
                **tr,
                "local_wav": str(out_wav),
                "local_midi": str(out_mid),
            }
        )
        print(
            f"  [{i:02d}/{len(selected):02d}] {tr['split']:10s} | {tr['year']} | "
            f"{tr['duration']:5.1f}s | {downloaded_bytes/1e6:6.1f} MB | {tr['composer']} - {tr['title'][:38]}",
            flush=True,
        )

    (out_dir / "subset_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(
        f"DONE! Saved {len(manifest)} MAESTRO tracks ({total_sec/3600:.2f}h, {downloaded_bytes/1e6:.1f} MB) "
        f"to {out_dir} in {time.time()-t0:.1f}s.",
        flush=True,
    )


if __name__ == "__main__":
    main()
