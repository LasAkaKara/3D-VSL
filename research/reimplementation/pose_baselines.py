"""Learning-free nearest-template baselines using the existing pose cache and splits."""
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from data_selection import read_rows, select_k

HERE = Path(__file__).resolve().parent
METHODS = ("euclidean", "dtw", "soft_dtw")


def resample(x, frames):
    """Linear interpolation on normalized clip time, including both endpoints."""
    if frames < 1 or x.ndim != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty finite (time, coordinates) sequence")
    t = np.linspace(0, len(x) - 1, frames)
    lo, hi = np.floor(t).astype(int), np.ceil(t).astype(int)
    return np.ascontiguousarray(x[lo] + (x[hi] - x[lo]) * (t - lo)[:, None], dtype=np.float32)


def prepare_pose(p, max_frames=64, confidence=0.3):
    """Plain 54-point xy pose: clip-fixed shoulder center/scale, temporal imputation."""
    if max_frames < 1 or p.ndim != 3 or p.shape[1:] != (54, 3) or not len(p):
        raise ValueError("Expected a nonempty (frames, 54, 3) pose")
    xy = p[..., :2].astype(np.float32)
    ok = np.isfinite(p).all(-1) & (p[..., 2] > confidence)
    widths = np.linalg.norm(xy[:, 5] - xy[:, 6], axis=1)
    anchors = ok[:, 5] & ok[:, 6] & (widths > 1e-6)
    if not anchors.any():
        raise ValueError("No valid shoulder anchors")
    center = np.median((xy[anchors, 5] + xy[anchors, 6]) / 2, axis=0)
    scale = np.median(widths[anchors])
    out = np.zeros_like(xy)
    t = np.arange(len(p))
    for joint in range(54):
        valid = ok[:, joint]
        if valid.any():
            for axis in range(2):
                out[:, joint, axis] = (np.interp(t, t[valid], xy[valid, joint, axis]) - center[axis]) / scale
        # shortcut: an entirely unobserved joint stays zero; use masked costs for an occlusion-aware method.
    out = out.reshape(len(out), -1)
    return resample(out, max_frames) if len(out) > max_frames else np.ascontiguousarray(out)


def native_kernel():
    source = HERE / "pose_dtw.cpp"
    key = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    target = HERE / ".native" / f"pose_dtw_{key}.so"
    target.parent.mkdir(exist_ok=True)
    if not target.exists():
        temporary = target.with_suffix(f".{os.getpid()}.tmp.so")
        subprocess.run(["g++", "-O3", "-march=native", "-fopenmp-simd", "-std=c++17", "-shared", "-fPIC",
                        str(source), "-o", str(temporary)], check=True)
        temporary.replace(target)
    kernel = ctypes.CDLL(str(target)).pose_dtw
    array = lambda dtype: np.ctypeslib.ndpointer(dtype=dtype, flags="C_CONTIGUOUS")
    kernel.argtypes = [array(np.float32), ctypes.c_int, array(np.float32), array(np.int64),
                       ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_bool, ctypes.c_bool,
                       array(np.float64), array(np.float64)]
    kernel.restype = None
    return kernel


class Matcher:
    def __init__(self, gallery, methods=METHODS, frames=32, gamma=1.0):
        self.methods, self.frames, self.gamma = tuple(methods), frames, gamma
        if not self.methods or set(self.methods) - set(METHODS):
            raise ValueError("Unknown or empty method selection")
        if not np.isfinite(gamma) or gamma < 0 or frames < 1:
            raise ValueError("gamma must be finite and nonnegative; frames must be positive")
        if not gallery:
            raise ValueError("No valid gallery poses")
        self.dim = gallery[0].shape[1] if gallery[0].ndim == 2 else 0
        for x in gallery:
            if x.ndim != 2 or not len(x) or not self.dim or x.shape[1] != self.dim or not np.isfinite(x).all():
                raise ValueError("Gallery sequences must be finite, nonempty and share coordinate dimensions")
        self.gallery = np.ascontiguousarray(np.concatenate(gallery), dtype=np.float32)
        self.offsets = np.r_[0, np.cumsum([len(x) for x in gallery])].astype(np.int64)
        self.uniform = np.stack([resample(x, frames) for x in gallery]) if "euclidean" in methods else None
        self.kernel = native_kernel() if set(methods) & {"dtw", "soft_dtw"} else None

    def distances(self, query):
        query = np.ascontiguousarray(query, dtype=np.float32)
        if (query.ndim != 2 or not len(query) or query.shape[1] != self.dim
                or not np.isfinite(query).all()):
            raise ValueError("Query must be finite, nonempty and match gallery dimensions")
        result = {}
        if self.uniform is not None:
            q = resample(query, self.frames)
            # Small chunks keep full-gallery evaluation from allocating a huge difference tensor.
            result["euclidean"] = np.concatenate([
                np.sqrt(np.sum((self.uniform[i:i + 256].astype(np.float64) - q) ** 2, axis=(1, 2)))
                for i in range(0, len(self.uniform), 256)])
        if self.kernel is not None:
            hard, soft = np.empty(len(self.offsets) - 1), np.empty(len(self.offsets) - 1)
            self.kernel(query, len(query), self.gallery, self.offsets, len(hard), self.dim,
                        self.gamma, "dtw" in self.methods, "soft_dtw" in self.methods, hard, soft)
            if "dtw" in self.methods:
                result["dtw"] = hard
            if "soft_dtw" in self.methods:
                result["soft_dtw"] = soft
        return result


def label_scores(distances, labels, classes):
    scores = np.full(classes, np.inf)
    np.minimum.at(scores, labels, distances)
    return scores


def metrics(scores, truth):
    order = np.argsort(scores, axis=1, kind="stable")
    ranks = (order == truth[:, None]).argmax(axis=1)
    valid = np.isfinite(scores[np.arange(len(truth)), truth])
    correct = valid & (ranks < 1)
    return dict(n=len(truth), top1=float(np.mean(correct)), top5=float(np.mean(valid & (ranks < 5))),
                macro_top1=float(np.mean([np.mean(correct[truth == label]) for label in np.unique(truth)])),
                failed_queries=int((~np.isfinite(scores).any(axis=1)).sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=HERE / "data")
    ap.add_argument("--out", type=Path, required=True, help="New output directory")
    ap.add_argument("--method", choices=("all",) + METHODS, default="all")
    ap.add_argument("--k", type=int, default=1, help="Train/front templates per label; 0 = all")
    ap.add_argument("--eval-views", default="front,left,right")
    ap.add_argument("--max-frames", type=int, default=64)
    ap.add_argument("--frames", type=int, default=32, help="Uniform samples for Euclidean only")
    ap.add_argument("--gamma", type=float, default=1.0, help="Raw Soft-DTW smoothing; 0 = squared hard DTW")
    ap.add_argument("--confidence", type=float, default=0.3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="Smoke test: first N validation rows per view")
    a = ap.parse_args()
    views = a.eval_views.split(",")
    if (a.k < 0 or a.limit < 0 or min(a.max_frames, a.frames, a.workers) < 1
            or not np.isfinite(a.gamma) or a.gamma < 0 or not np.isfinite(a.confidence)
            or not 0 <= a.confidence <= 1 or len(set(views)) != len(views)
            or set(views) - {"front", "left", "right"}):
        ap.error("Invalid budget, sampling, worker, confidence, gamma or view setting")
    if a.out.exists() and any(a.out.iterdir()):
        ap.error("Output directory is not empty; choose a new --out")
    train = read_rows(a.data, "train", ["front"])
    validation = {v: read_rows(a.data, "val", [v]) for v in views}
    if not train or any(not rows for rows in validation.values()):
        ap.error("Missing train/front or requested validation rows")
    train_signers = {r["signer"] for r in train}
    if any(train_signers & {r["signer"] for r in rows} for rows in validation.values()):
        ap.error("Train and validation signers overlap")
    classes = max(r["label"] for r in train) + 1
    if {r["label"] for r in train} != set(range(classes)):
        ap.error("Train label IDs must be contiguous from zero")
    if any(not 0 <= r["label"] < classes for rows in validation.values() for r in rows):
        ap.error("Validation contains a label outside the training vocabulary")
    train = select_k(train, a.k) if a.k else train
    methods = METHODS if a.method == "all" else (a.method,)
    a.out.mkdir(parents=True, exist_ok=True)
    def write(name, value):
        (a.out / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    write("train_keys.json", sorted(r["key"] for r in train))
    write("protocol.json", dict(settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
         methods=methods, classes=classes, split="val", training="none; template enrollment only",
         split_sha256=hashlib.sha256((a.data / "splits.csv").read_bytes()).hexdigest(),
         code_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in (Path(__file__), HERE / "pose_dtw.cpp", HERE / "data_selection.py")}))
    started = time.monotonic()
    with np.load(a.data / "poses.npz", allow_pickle=False) as archive:
        poses, offsets = archive["kp"], archive["offsets"]
        index = {k: i for i, k in enumerate(archive["keys"].tolist())}
    errors = {}
    def feature(row):
        key = row["key"]
        if key not in index:
            errors[key] = "Missing pose cache entry"
            return None
        i = index[key]
        try:
            return prepare_pose(poses[offsets[i]:offsets[i + 1]], a.max_frames, a.confidence)
        except ValueError as error:
            errors[key] = str(error)
            return None
    gallery, gallery_labels = [], []
    for row in train:
        x = feature(row)
        if x is not None:
            gallery.append(x)
            gallery_labels.append(row["label"])
    matcher = Matcher(gallery, methods, a.frames, a.gamma)
    result = {m: {} for m in methods}
    for view, rows in validation.items():
        rows = rows[:a.limit] if a.limit else rows
        scores = {m: np.full((len(rows), classes), np.inf) for m in methods}
        def evaluate(row):
            q = feature(row)
            return {} if q is None else matcher.distances(q)
        with ThreadPoolExecutor(a.workers) as pool:
            for i, distances in enumerate(pool.map(evaluate, rows)):
                for method, values in distances.items():
                    scores[method][i] = label_scores(values, gallery_labels, classes)
                if (i + 1) % 100 == 0:
                    print(f"{view}: {i + 1}/{len(rows)} queries", flush=True)
        truth = np.array([r["label"] for r in rows])
        np.savez_compressed(a.out / f"val_{view}_scores.npz", keys=[r["key"] for r in rows],
                            y=truth, **scores)
        for method in methods:
            result[method][view] = metrics(scores[method], truth)
            print(method, view, result[method][view], flush=True)
        write("metrics.json", dict(results=result, gallery_selected=len(train), gallery_valid=len(gallery),
              labels_without_valid_templates=sorted(set(range(classes)) - set(gallery_labels)),
              smoke_test=bool(a.limit), seconds=time.monotonic() - started))
        write("input_errors.json", errors)


if __name__ == "__main__":
    main()
