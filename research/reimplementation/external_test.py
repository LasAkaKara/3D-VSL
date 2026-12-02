"""Score trained classifiers and the pose DTW baselines on external QIPEDC + VieSign queries.

--set v1: the 40-clip pilot (20 labels). --set v2: every exact VSL400 label match (1,034 clips, 177 labels).
Queries, videos and RTMW poses come from data/external/<set>. Every model/gallery is trained or
enrolled on VSL400 train/front only. Two rankings, as PROPOSAL.md section 6 asks: over all 400 VSL400 labels and
over the overlapping labels only. Writes runs/external_test[_v2]/results.json and per-method scores.npz.

    research/.venv-da3/bin/python research/reimplementation/external_test.py [--set v2] [runs/spoter_front ...]
"""
import argparse
import csv
import json
import subprocess
import sys
import unicodedata
from pathlib import Path

import numpy as np
import torch

from data import PoseDS, VideoDS, load_poses, pad_collate
from data_selection import read_rows, select_k
from models import build
from pose_baselines import METHODS, Matcher, label_scores, prepare_pose
from prep_pose import crop_box, to54
from train import NORM
from vsl.paths import EXTERNAL

HERE = Path(__file__).resolve().parent
EXT = None  # set in main()
KS = (1, 3, 5, 10, 15)
nfc = lambda s: unicodedata.normalize("NFC", s)


def queries(data):
    gloss = {nfc(r["gloss"]): int(r["label"]) for r in csv.DictReader(open(data / "splits.csv"))}
    rows, poses = [], {}
    for q in json.load(open(EXT / "selection.json"))["queries"]:
        f = np.load(EXT / "native" / f"{q['query_id']}.npz")
        key = f"ext_{q['query_id']}"
        poses[key] = to54(f["kp"], f["score"])
        rows.append(dict(key=key, label=gloss[nfc(q["label"])], source=q["source"], gloss=q["label"],
                         box=crop_box(poses[key], *f["wh"]), signer=q.get("signer"), in_v1=q.get("in_v1", True),
                         region=q.get("region_code"), prefix=q.get("id_prefix")))
    n = (40, 20) if EXT.name.endswith("v1") else (1034, 177)
    assert (len(rows), len({r["label"] for r in rows})) == n
    return rows, poses


def encode_rgb(data, rows):
    """Same signer crop and 256x256 re-encode as prep_rgb.py, into data/rgb/ext_<id>.mp4."""
    for r in rows:
        dst = data / "rgb" / f"{r['key']}.mp4"
        if dst.exists():
            continue
        x, y, side, _, _ = r["box"]
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(EXT / "videos" / f"{r['key'][4:]}.mp4"),
                        "-vf", f"crop={side}:{side}:{x}:{y},scale=256:256:flags=area", "-an", "-c:v", "libx264",
                        "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", str(dst)], check=True)


@torch.no_grad()
def model_logits(run, data, rows, poses):
    name = run.name.split("_front")[0]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = build(name, 400, None)
    net.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
    net.to(dev).eval()
    pose = name == "spoter"
    ds = PoseDS(data, rows, False, poses=poses) if pose else VideoDS(data, rows, 16, False)
    out = []
    for x, _ in torch.utils.data.DataLoader(ds, 1, collate_fn=pad_collate if pose else None):
        with torch.autocast(dev.type, torch.bfloat16):
            if pose:
                y = net(x[0].to(dev), x[1].to(dev))
            else:
                mean, std = (torch.tensor(v, device=dev).view(1, 1, 3, 1, 1) for v in NORM[name])
                y = net((x.to(dev).float() / 255 - mean) / std)
        out.append(y.float().cpu())
    return torch.cat(out).numpy()


def dtw_scores(data, rows, poses):
    """Negative label distances per k and method, from the largest nested front gallery."""
    pool = read_rows(data, "train", ["front"])
    gallery = select_k(pool, max(KS))
    train = load_poses(data)
    matcher = Matcher([prepare_pose(train[r["key"]]) for r in gallery])
    labels = np.array([r["label"] for r in gallery])
    member = {k: np.isin([r["key"] for r in gallery], [r["key"] for r in select_k(pool, k)]) for k in KS}
    d = [matcher.distances(prepare_pose(poses[r["key"]])) for r in rows]
    return {f"{m}_k{k}": -np.stack([label_scores(q[m][member[k]], labels[member[k]], 400) for q in d])
            for k in KS for m in METHODS}


def score(logits, rows, overlap, names):
    y = np.array([r["label"] for r in rows])
    res = {}
    for space, cols in (("all400", np.arange(400)), (f"overlap{len(overlap)}", overlap)):
        rank = cols[np.argsort(-logits[:, cols], 1, kind="stable")]
        for sub in ("all", "qipedc", "viesign"):
            m = np.array([sub in ("all", r["source"]) for r in rows])
            res[f"{space}_{sub}"] = dict(n=int(m.sum()), top1=int((rank[m, 0] == y[m]).sum()),
                                         top5=int((rank[m, :5] == y[m, None]).any(1).sum()))
        if space == "all400":
            res["top5_all400"] = {r["key"]: [names[i] for i in rank[j, :5]] for j, r in enumerate(rows)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", type=Path, help="run dirs with best.pt (default: every finished run)")
    ap.add_argument("--data", type=Path, default=HERE / "data")
    ap.add_argument("--set", choices=("v1", "v2"), default="v1")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    global EXT
    EXT = EXTERNAL / a.set
    a.out = a.out or HERE / ("runs/external_test" if a.set == "v1" else "runs/external_test_v2")
    runs = a.runs or sorted(p.parent for p in (HERE / "runs").glob("*_front*/best.pt") if (p.parent / "metrics.json").exists())
    rows, poses = queries(a.data)
    encode_rgb(a.data, rows)
    overlap = np.array(sorted({r["label"] for r in rows}))
    names = {int(r["label"]): r["gloss"] for r in csv.DictReader(open(a.data / "splits.csv"))}
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / "results.json"
    results = json.load(open(path)) if path.exists() else {}
    results["queries"] = [{k: r[k] for k in ("key", "label", "gloss", "source", "signer", "in_v1", "region", "prefix")}
                          for r in rows]
    npz = a.out / "scores.npz"
    scores = dict(np.load(npz)) if npz.exists() else {}
    for run in runs:
        scores[run.name] = model_logits(run, a.data, rows, poses)
        results[run.name] = score(scores[run.name], rows, overlap, names)
        print(run.name, results[run.name]["all400_all"], file=sys.stderr)
    for name, s in dtw_scores(a.data, rows, poses).items():
        scores[name] = s
        results[name] = score(s, rows, overlap, names)
    json.dump(results, open(path, "w"), indent=1, ensure_ascii=False)
    np.savez(npz, keys=np.array([r["key"] for r in rows]), **{k: v for k, v in scores.items() if k != "keys"})
    for name, r in results.items():
        if name != "queries":
            print(f"{name:20s}", " ".join(f"{s}: {r[s]['top1']}/{r[s]['top5']}" for s in
                                          ("all400_qipedc", "all400_viesign", "all400_all", f"overlap{len(overlap)}_all")))


if __name__ == "__main__":
    main()
