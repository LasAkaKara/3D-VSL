"""Naive all-view triangulation vs Stage 1 output, reprojected into all three views,
in the pitch-deck grid style. Take 002435, whose left camera file shows a different
moment from the front and right files.

Run from the repository root (see the two phases below).
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "presentation/pitch/tools"))
# Two phases because the pipeline venv has OpenCV but no matplotlib:
#   research/.venv/bin/python report/figures/make_stage1_consensus.py tiles
#   python3 report/figures/make_stage1_consensus.py
TILES = Path(__file__).parent / "stage1_consensus_tiles.npz"
VIEWS = ("front", "left", "right")

TAKE, T = "002091", 34
# The left frame is sampled by absolute timestamp, without the take's view
# offsets, so it comes from a different moment than front/right. This is an
# illustration of a time-mismatched view, not a dataset defect in take 002091.
ALIGN_VIEWS = False
TARGETS = [0, 5, 6, 7, 8, 9, 10, 11, 12] + list(range(91, 133))
INK, MUTED, RED = "#2b2b2b", "#7a7a76", "#d64535"


def view_indices(take, F, nat, t):
    """Native frame index per view for front-reference time t, applying the
    take's selected view offsets (q = tau_t - tau_F0 + delta_v - delta_F)."""
    import json
    plan = json.loads((ROOT / f"research/data/work/reconstruction_2x4l4_v1/plans/{take}.json").read_text())
    off = plan["timing"]["offsets_seconds"]
    out = []
    for v, n in zip(VIEWS, nat):
        q = F["front__times"][t] - F["front__times"][0] + off[v] - off["front"]
        ts = n["timestamps"] - n["timestamps"][0]
        out.append(int(np.argmin(np.abs(ts - q))))
    return out


def naive_triangulation(F, kps, scores):
    """Equal-weight DLT from every view that detected the joint (no consensus)."""
    X = np.full((133, 3), np.nan)
    Ps = [F["K"][v] @ np.hstack([F["R"][v], F["t"][v][:, None]]) for v in range(3)]
    for j in TARGETS:
        rows = []
        for v in range(3):
            if scores[v][j] > 3:
                u, w = kps[v][j]
                rows += [u * Ps[v][2] - Ps[v][0], w * Ps[v][2] - Ps[v][1]]
        if len(rows) >= 4:
            h = np.linalg.svd(np.array(rows))[2][-1]
            X[j] = h[:3] / h[3]
    return X


def tiles():
    from common import fused, native, frames, project, crop_box, draw_skeleton, hexbgr, TRAJ, SHAPE
    BAD = hexbgr("#D2423A")
    F = fused(TAKE)
    X = F["front__current_rts"]
    ft = F["front__times"]
    nat = [native(TAKE, v) for v in VIEWS]
    idx = (view_indices(TAKE, F, nat, T) if ALIGN_VIEWS else
           [int(np.argmin(np.abs(n["timestamps"] - ft[T]))) for n in nat])
    naive = naive_triangulation(F, [n["kp"][i] for n, i in zip(nat, idx)],
                                [n["score"][i] for n, i in zip(nat, idx)])
    rows = {"naive": [], "ours": []}
    for v, view in enumerate(VIEWS):
        vid = frames(TAKE, view)
        img = vid[min(int(nat[v]["source_frame_indices"][idx[v]]), len(vid) - 1)]
        H, W = img.shape[:2]
        ours = project(X, F["K"][v], F["R"][v], F["t"][v])
        nv = project(naive[None], F["K"][v], F["R"][v], F["t"][v])[0]
        x0, y0, x1, y1 = crop_box([ours[:, [0, 5, 6, 7, 8, 9, 10]], ours[:, 91:133]], W, H,
                                  pad=0.10, aspect=0.85)
        y1 = y0 + int((y1 - y0) * 0.62)  # upper body: the hands are what matters here
        import cv2
        S = 600 / (y1 - y0)

        def tile(P, body, hand):
            c = cv2.resize(img[y0:y1, x0:x1], (int((x1 - x0) * S), 600), interpolation=cv2.INTER_AREA)
            c = cv2.addWeighted(c, 0.8, np.full_like(c, 255), 0.2, 0)
            out = draw_skeleton(c, (P - [x0, y0]) * S, s=1.0, body=body, hand=hand, width=5)
            return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)

        rows["naive"].append(tile(nv, BAD, BAD))
        rows["ours"].append(tile(ours[T], TRAJ, SHAPE))
    np.savez_compressed(TILES, **{f"{k}_{i}": im for k, v in rows.items() for i, im in enumerate(v)})
    print("wrote", TILES)


def rounded(ax, im):
    shown = ax.imshow(im)
    h, w = im.shape[:2]
    box = FancyBboxPatch((-0.5, -0.5), w, h, boxstyle="round,pad=0,rounding_size=16",
                         transform=ax.transData, facecolor="none", edgecolor="none")
    ax.add_patch(box)
    shown.set_clip_path(box)
    ax.set_axis_off()


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    global FancyBboxPatch
    from matplotlib.patches import FancyBboxPatch
    z = np.load(TILES)
    rows = {k: [z[f"{k}_{i}"] for i in range(3)] for k in ("naive", "ours")}
    fig = plt.figure(figsize=(6.6, 3.1))
    grid = fig.add_gridspec(2, 3, left=0.2, right=0.995, top=0.90, bottom=0.03,
                            wspace=0.04, hspace=0.06)
    labels = {"naive": "All views",
              "ours": "Consensus\n+ EKF/RTS"}
    for r, key in enumerate(("naive", "ours")):
        for c, view in enumerate(VIEWS):
            ax = fig.add_subplot(grid[r, c])
            rounded(ax, rows[key][c])
            if r == 0:
                ax.set_title(f"{view.capitalize()} camera", fontsize=8, color=INK,
                             fontweight="bold", pad=4)
            if c == 0:
                ax.text(-0.06, 0.5, labels[key], transform=ax.transAxes, ha="right",
                        va="center", fontsize=7, color=RED if key == "naive" else MUTED,
                        fontweight="bold", linespacing=1.4)
    out = Path(__file__).parent / "stage1_consensus.pdf"
    fig.savefig(out, dpi=300)
    print("wrote", out)


if __name__ == "__main__":
    tiles() if sys.argv[1:] == ["tiles"] else main()
