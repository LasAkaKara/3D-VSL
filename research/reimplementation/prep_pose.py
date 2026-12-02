"""Collect the RTMW native poses (data/native, from prepare_dataset.py pose) into data/poses.npz and crop boxes.

poses.npz: kp (sum T, 54, 3) float16 + keys + offsets (see data.load_poses);
  per clip = x, y (source pixels), score for
  11 upper-body COCO-WholeBody points + neck (shoulder midpoint) + 21 left + 21 right hand points
  (54 points, the SPOTER layout size).
boxes.json: {key: [x0, y0, side, W, H]} square signing-space crop from the keypoints.
"""
import csv
import json
from pathlib import Path

import numpy as np

from vsl.prep.pose import NATIVE

HERE = Path(__file__).resolve().parent
BODY = list(range(11))
HANDS = list(range(91, 133))


def to54(kp, sc):
    """RTMW 133-point (T, 133, 2) + scores -> (T, 54, 3) float16 x, y, score."""
    neck = kp[:, 5:7].mean(1, keepdims=True)
    nsc = sc[:, 5:7].min(1, keepdims=True)
    xy = np.concatenate([kp[:, BODY], neck, kp[:, HANDS]], 1)
    s = np.concatenate([sc[:, BODY], nsc, sc[:, HANDS]], 1)
    return np.concatenate([xy, s[..., None]], -1).astype(np.float16)


def crop_box(p, w, h):
    """Square signing-space crop: upper-body + hand keypoints (score > 0.3) over the clip, padded 15%."""
    pts = p[..., :2][p[..., 2] > 0.3].astype(np.float32)
    if len(pts) < 10:
        side = min(w, h)
        return [(w - side) // 2, (h - side) // 2, side, int(w), int(h)]
    x0, y0 = np.percentile(pts, 1, 0)
    x1, y1 = np.percentile(pts, 99, 0)
    side = int(min(max(x1 - x0, y1 - y0) * 1.15, w, h))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    x = int(np.clip(cx - side / 2, 0, w - side))
    y = int(np.clip(cy - side / 2, 0, h - side))
    return [x, y, side, int(w), int(h)]


def main():
    wanted = {r["key"] for r in csv.DictReader(open(HERE / "data/splits.csv"))}
    poses, boxes = {}, {}
    for key in sorted(wanted):
        vid, view = key.rsplit("_", 1)
        path = NATIVE / view / f"{vid}.npz"
        if not path.exists():
            continue
        f = np.load(path)
        poses[key] = to54(f["kp"], f["score"])
        boxes[key] = crop_box(poses[key], *f["wh"])
    missing = wanted - poses.keys()
    print(len(poses), "poses;", len(missing), "missing", sorted(missing)[:10])
    out = HERE / "data"
    keys = sorted(poses)
    lens = np.array([len(poses[k]) for k in keys])
    # plain arrays, not pickle: Kaggle's older NumPy cannot unpickle NumPy 2 arrays
    np.savez(out / "poses.npz", kp=np.concatenate([poses[k] for k in keys]), keys=np.array(keys),
             offsets=np.concatenate([[0], np.cumsum(lens)]))
    json.dump(boxes, open(out / "boxes.json", "w"))


if __name__ == "__main__":
    main()
