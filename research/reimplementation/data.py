import math
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from data_selection import read_rows, select_k

cv2.setNumThreads(1)


def segment_indices(n, k, train):
    """Multi-VSL 'segment' sampling: k equal segments, a random (train) or middle (eval) frame of each."""
    edges = np.linspace(0, n, k + 1)
    if train:
        idx = [random.uniform(a, b) for a, b in zip(edges[:-1], edges[1:])]
    else:
        idx = (edges[:-1] + edges[1:]) / 2
    return np.minimum(np.asarray(idx, int), n - 1)


class VideoDS(Dataset):
    def __init__(self, data, rows, frames, train, size=224):
        self.dir, self.rows, self.frames, self.train, self.size = Path(data) / "rgb", rows, frames, train, size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        cap = cv2.VideoCapture(str(self.dir / f"{r['key']}.mp4"))
        imgs = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            imgs.append(f)
        assert imgs, r["key"]
        x = np.stack([imgs[j] for j in segment_indices(len(imgs), self.frames, self.train)])[..., ::-1]
        h, s = x.shape[1], self.size
        oy, ox = ((random.randint(0, h - s), random.randint(0, h - s)) if self.train else ((h - s) // 2,) * 2)
        x = np.ascontiguousarray(x[:, oy:oy + s, ox:ox + s])
        return torch.from_numpy(x).permute(0, 3, 1, 2), r["label"]  # (T, 3, s, s) uint8 RGB


# Pose layout from prep_pose.py: 0-10 body, 11 neck, 12-32 left hand, 33-53 right hand.
LSH, RSH, NECK = 5, 6, 11
HANDS = (slice(12, 33), slice(33, 54))


def normalize_pose(p, train):
    """SPOTER-style normalisation: body by shoulder width around the neck, each hand in its own box."""
    xy, sc = p[..., :2].astype(np.float32), p[..., 2].astype(np.float32)
    if train:  # rotation / shear / scale about the neck, then speed jitter
        a, sh, s = math.radians(random.uniform(-13, 13)), random.uniform(-0.1, 0.1), random.uniform(0.9, 1.1)
        m = s * np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]) @ np.array([[1, sh], [0, 1]])
        c = xy[:, NECK].mean(0)
        xy = (xy - c) @ m.T + c
        t = len(xy)
        idx = np.linspace(0, t - 1, max(2, round(t * random.uniform(0.8, 1.2)))).round().astype(int)
        xy, sc = xy[idx], sc[idx]
    out = np.zeros_like(xy)
    ok = sc > 0.3
    sho = ok[:, LSH] & ok[:, RSH]
    if sho.any():
        center = np.median(xy[sho, NECK], 0)
        scale = np.median(np.linalg.norm(xy[sho, LSH] - xy[sho, RSH], axis=-1)) + 1e-6
        out[:, :12] = np.where(ok[:, :12, None], (xy[:, :12] - center) / (3 * scale), 0)
    for h in HANDS:
        hv = ok[:, h].mean(1) > 0.5
        pts = xy[hv, h]
        lo, hi = pts.min(1, keepdims=True), pts.max(1, keepdims=True)
        out[hv, h] = (pts - lo) / ((hi - lo).max(-1, keepdims=True) + 1e-6) - 0.5
    return out


def load_poses(data):
    f = np.load(Path(data) / "poses.npz")
    kp, o = f["kp"], f["offsets"]
    return {k: kp[o[i]:o[i + 1]] for i, k in enumerate(f["keys"].tolist())}


class PoseDS(Dataset):
    def __init__(self, data, rows, train, max_len=256, poses=None):
        self.rows, self.train, self.max_len = rows, train, max_len
        self.poses = poses if poses is not None else load_poses(data)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        x = normalize_pose(self.poses[r["key"]], self.train)
        if len(x) > self.max_len:
            x = x[np.linspace(0, len(x) - 1, self.max_len).astype(int)]
        return torch.from_numpy(x), r["label"]


def pad_collate(batch):
    xs, ys = zip(*batch)
    t = max(len(x) for x in xs)
    out = torch.zeros(len(xs), t, *xs[0].shape[1:])
    mask = torch.ones(len(xs), t, dtype=torch.bool)
    for i, x in enumerate(xs):
        out[i, :len(x)], mask[i, :len(x)] = x, False
    return (out, mask), torch.tensor(ys)
