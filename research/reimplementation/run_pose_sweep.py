"""Evaluate all three pose baselines at nested k=1/3/5/10/15, with query checkpoints."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

from pose_baselines import HERE, METHODS, Matcher, label_scores, metrics, prepare_pose
from data_selection import read_rows, select_k
import numpy as np

KS = (1, 3, 5, 10, 15)
VIEWS = ("front", "left", "right")


def write_json(path, value):
    temporary = path.with_suffix(".partial.json")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def reduce_budgets(distances, labels, membership, classes):
    return np.stack([np.stack([label_scores(distances[m][keep], labels[keep], classes)
                              for m in METHODS]) for keep in membership])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=HERE / "data")
    ap.add_argument("--out", type=Path, default=HERE / "runs/pose_baselines_k_sweep")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="Smoke test: queries per view; 0 = all")
    a = ap.parse_args()
    if a.workers < 1 or a.limit < 0:
        ap.error("workers must be positive and limit nonnegative")
    train = read_rows(a.data, "train", ["front"])
    validation = {v: read_rows(a.data, "val", [v]) for v in VIEWS}
    if not train or any(not rows for rows in validation.values()):
        ap.error("Missing train/front or validation rows")
    classes = max(r["label"] for r in train) + 1
    if {r["label"] for r in train} != set(range(classes)):
        ap.error("Train labels must be contiguous from zero")
    if any({r["signer"] for r in train} & {r["signer"] for r in rows}
           for rows in validation.values()):
        ap.error("Training and validation signers overlap")
    if any(not 0 <= r["label"] < classes for rows in validation.values() for r in rows):
        ap.error("Validation label outside the training vocabulary")
    selections = {k: select_k(train, k) for k in KS}
    selected_keys = {k: {r["key"] for r in rows} for k, rows in selections.items()}
    for small, large in zip(KS, KS[1:]):
        if not selected_keys[small] <= selected_keys[large]:
            raise ValueError("Gallery budgets are not nested")
    validation = {v: rows[:a.limit] if a.limit else rows for v, rows in validation.items()}
    a.out.mkdir(parents=True, exist_ok=True)
    protocol = dict(ks=KS, views=VIEWS, methods=METHODS, classes=classes, split="val",
                    gallery_view="front", gamma=1.0, max_frames=64, uniform_frames=32,
                    confidence=0.3, limit=a.limit, training="none; template enrollment only",
                    split_sha256=file_sha(a.data / "splits.csv"),
                    poses_sha256=file_sha(a.data / "poses.npz"),
                    code_sha256={p.name: file_sha(p) for p in
                                 (Path(__file__), HERE / "pose_baselines.py", HERE / "pose_dtw.cpp",
                                  HERE / "data_selection.py")})
    protocol = json.loads(json.dumps(protocol))
    pin = a.out / "protocol.json"
    if pin.exists() and json.loads(pin.read_text()) != protocol:
        ap.error("Existing output protocol differs; choose a new --out")
    write_json(pin, protocol)
    for k in KS:
        write_json(a.out / f"train_keys_k{k}.json", sorted(selected_keys[k]))
    started = time.monotonic()
    with np.load(a.data / "poses.npz", allow_pickle=False) as archive:
        poses, offsets = archive["kp"], archive["offsets"]
        index = {key: i for i, key in enumerate(archive["keys"].tolist())}
    all_rows = selections[max(KS)] + [r for rows in validation.values() for r in rows]
    features, errors = {}, {}
    for row in all_rows:
        key = row["key"]
        if key not in index:
            errors[key] = "Missing pose cache entry"
            features[key] = None
            continue
        i = index[key]
        try:
            features[key] = prepare_pose(poses[offsets[i]:offsets[i + 1]])
        except ValueError as error:
            errors[key] = str(error)
            features[key] = None
    del poses, offsets, index
    write_json(a.out / "input_errors.json", errors)
    valid_gallery = [r for r in selections[max(KS)] if features[r["key"]] is not None]
    labels = np.array([r["label"] for r in valid_gallery])
    membership = [np.array([r["key"] in selected_keys[k] for r in valid_gallery]) for k in KS]
    matcher = Matcher([features[r["key"]] for r in valid_gallery])
    gallery_summary = {str(k): dict(selected=len(selections[k]), valid=int(keep.sum()),
        labels_without_valid_templates=sorted(set(range(classes)) - set(labels[keep].tolist())))
        for k, keep in zip(KS, membership)}
    checkpoints = a.out / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    total = sum(map(len, validation.values()))
    completed, fresh = 0, 0
    result = {str(k): {method: {} for method in METHODS} for k in KS}
    matching_started = time.monotonic()
    print(f"Prepared {len(valid_gallery)} templates; {total} queries; workers={a.workers}", flush=True)

    def evaluate(row):
        path = checkpoints / f"{row['key']}.npz"
        shape = (len(KS), len(METHODS), classes)
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                scores = saved["scores"]
                if (str(saved["key"]) != row["key"] or int(saved["label"]) != row["label"]
                        or scores.shape != shape or np.isnan(scores).any()):
                    raise ValueError(f"Invalid query checkpoint: {path}")
            return scores, False
        q = features[row["key"]]
        scores = np.full(shape, np.inf) if q is None else reduce_budgets(
            matcher.distances(q), labels, membership, classes)
        temporary = path.with_suffix(".partial.npz")
        np.savez_compressed(temporary, scores=scores, key=row["key"], label=row["label"])
        temporary.replace(path)
        return scores, True

    for view, rows in validation.items():
        scores = np.full((len(rows), len(KS), len(METHODS), classes), np.inf)
        with ThreadPoolExecutor(a.workers) as pool:
            for i, (score, is_fresh) in enumerate(pool.map(evaluate, rows)):
                scores[i] = score
                completed += 1
                fresh += is_fresh
                if completed % 25 == 0 or completed == total:
                    elapsed = time.monotonic() - matching_started
                    eta = (total - completed) * elapsed / fresh if fresh else 0
                    progress = dict(completed=completed, total=total, view=view,
                                    seconds=time.monotonic() - started, eta_seconds=eta,
                                    checkpoints=len(list(checkpoints.glob("*.npz"))))
                    write_json(a.out / "progress.json", progress)
                    print(f"{completed}/{total} ({view}) elapsed={elapsed:.1f}s eta={eta / 60:.1f}min", flush=True)
        truth = np.array([r["label"] for r in rows])
        for ki, k in enumerate(KS):
            values = {m: scores[:, ki, mi] for mi, m in enumerate(METHODS)}
            np.savez_compressed(a.out / f"k{k}_val_{view}_scores.npz", keys=[r["key"] for r in rows],
                                y=truth, **values)
            for method in METHODS:
                result[str(k)][method][view] = metrics(values[method], truth)
                print(f"k={k} {method} {view}: {result[str(k)][method][view]}", flush=True)
        write_json(a.out / "metrics.json", dict(results=result, gallery=gallery_summary,
            smoke_test=bool(a.limit), completed=completed, total=total,
            seconds=time.monotonic() - started))
    write_json(a.out / "DONE.json", dict(completed=completed, total=total,
               seconds=time.monotonic() - started))


if __name__ == "__main__":
    main()
