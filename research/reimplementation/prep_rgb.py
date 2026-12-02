"""Crop each source video to the signer (boxes.json) and re-encode at 256x256 into data/rgb/<key>.mp4.

Default selection is what the first full-data runs need: train/front plus every val view.
Test videos are not prepared unless asked (--splits test) so the reserved signers stay untouched.
"""
import argparse
import csv
import json
import os
import subprocess
import tempfile
import zipfile
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent  # splits.csv sources are relative to research/
OUT = HERE / "data/rgb"
BOXES = None


def encode(row):
    dst = OUT / f"{row['key']}.mp4"
    if dst.exists():
        return None
    archive, member = row["source"].split("::")
    x, y, side, _, _ = BOXES[row["key"]]
    with zipfile.ZipFile(ROOT / archive) as z, tempfile.NamedTemporaryFile(suffix=".mp4", dir="/dev/shm") as src:
        src.write(z.read(member))
        src.flush()
        tmp = dst.with_suffix(".part.mp4")
        r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "2", "-i", src.name,
                            "-vf", f"crop={side}:{side}:{x}:{y},scale=256:256:flags=area",
                            "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                            "-pix_fmt", "yuv420p", str(tmp)], capture_output=True, text=True)
    if r.returncode:
        return f"{row['key']}: {r.stderr.strip()[:200]}"
    os.replace(tmp, dst)
    return None


def init(boxes):
    global BOXES
    BOXES = boxes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", nargs="+", default=["train:front", "val:front", "val:left", "val:right"],
                    help="split:view pairs")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    sel = {tuple(s.split(":")) for s in a.select}
    rows = [r for r in csv.DictReader(open(HERE / "data/splits.csv")) if (r["split"], r["view"]) in sel]
    OUT.mkdir(parents=True, exist_ok=True)
    boxes = json.load(open(HERE / "data/boxes.json"))
    rows = [r for r in rows if r["key"] in boxes]
    errors = []
    with Pool(a.workers, initializer=init, initargs=(boxes,)) as p:
        for i, e in enumerate(p.imap_unordered(encode, rows, chunksize=8)):
            if e:
                errors.append(e)
            if i % 1000 == 0:
                print(i, "/", len(rows), flush=True)
    print("done", len(rows), "errors", len(errors), *errors[:20], sep="\n")


if __name__ == "__main__":
    main()
