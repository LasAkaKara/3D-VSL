"""Experiments chapter charts (report Sec. 7).

Run from the repository root:  python3 report/figures/make_results_figures.py
Numbers are copied from the logged runs, not recomputed, except the full-bank
front-view point (93.4 / 99.8), which follows the paper and pitch deck:
  research/experiments/bank_v2_experiments/ref19.log            (budget, curated/random)
  research/experiments/bank_v2_experiments/ABLATIONS.md sec. 6   (side cameras)
  research/reimplementation/RESULTS.md                                      (classifiers, external)
  research/experiments/bank_v2_experiments/external_pipeline_ref19_v2.json (ours, external)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).parent
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
OURS, OURS2, SPOTER, SWIN, I3D, SDTW = "#2a78d6", "#8fb8ea", "#eb6834", "#1baf7a", "#9b6bd6", "#8a8984"

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False,
})


def budget():
    k = [1, 2, 3, 5]
    cur1, cur10 = [80.85, 84.04, 85.62, 87.31], [98.14, 98.24, 98.78, 99.00]
    rnd1, rnd10 = [65.76, 75.06, 78.31, 82.26], [90.25, 96.24, 97.78, 98.75]
    x = [1, 2, 3, 4, 5.3]  # last slot = every eligible take (11-40 per gloss, median 19)
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    ax.plot(x[:4], cur1, "-o", color=OURS, label="Curated, Top-1")
    ax.plot(x[:4], rnd1, "--o", color=OURS, mfc="white", label="Random (mean of 5), Top-1")
    ax.plot(x[:4], cur10, "-s", color=SWIN, ms=4, label="Curated, Top-10")
    ax.plot(x[:4], rnd10, "--s", color=SWIN, ms=4, mfc="white", label="Random, Top-10")
    ax.plot([x[4]], [93.4], "o", color=OURS)
    ax.plot([x[4]], [99.8], "s", color=SWIN, ms=4)
    ax.axvline(4.65, color=MUTED, lw=0.6, ls=":")
    for xi, a, b in zip(x[:4], cur1, rnd1):
        ax.annotate(f"+{a - b:.1f}", (xi, (a + b) / 2), xytext=(5, 0), textcoords="offset points",
                    color=MUTED, fontsize=7.5, va="center")
    ax.set_xticks(x, [str(v) for v in k] + ["all"])
    ax.set_xlabel("Templates per gloss in the search bank ($k$)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(60, 101)
    ax.legend(loc="lower right", fontsize=7.5, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "exp_budget.pdf")


def classifiers():
    k = [3, 5, 10, 15]
    rows = [  # (label, colour, style, values at k, full-data value)
        ("Ours (curated)", OURS, "-o", [85.62, 87.31, None, None], 93.4),
        ("Ours (random)", OURS, "--o", [78.31, 82.26, None, None], None),
        ("SPOTER", SPOTER, "-^", [64.2, 76.0, 83.9, 88.1], 91.7),
        ("Swin3D-T", SWIN, "-s", [55.8, 75.3, 87.2, 90.3], 95.0),
        ("I3D", I3D, "-d", [23.0, 46.0, 64.5, 69.1], 88.3),
        ("Soft-DTW", SDTW, ":v", [38.1, 44.9, 52.7, 57.1], None),
    ]
    xs = k + [30]
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    ax.axvspan(2.6, 5.6, color=OURS, alpha=0.07, lw=0)
    ax.text(3.9, 16, "low-shot", color=OURS, ha="center", fontsize=7.5)
    for name, c, st, vals, full in rows:
        pts = [(x, v) for x, v in zip(k, vals) if v is not None]
        gap = len(pts) < len(k)  # ours has no 10/15 runs: do not draw a line through them
        if full is not None and not gap:
            pts.append((30, full))
        mfc = "white" if "--" in st else c
        ax.plot(*zip(*pts), st, color=c, mfc=mfc, ms=4.5, label=name)
        if full is not None and gap:
            ax.plot([30], [full], st[-1], color=c, ms=4.5)
    ax.set_xscale("log")
    ax.set_xticks(xs, ["3", "5", "10", "15", "all"])
    ax.minorticks_off()
    ax.set_xlabel("Clips (classifiers) or templates (ours) per gloss")
    ax.set_ylabel("Front-view Top-1 (%)")
    ax.set_ylim(10, 100)
    ax.legend(loc="lower right", fontsize=7.5, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "exp_classifiers.pdf")


def side():
    groups = ["Front", "Left", "Right"]
    bars = [  # all at k = 3 (clips or templates per gloss)
        ("Ours, projected 3D", OURS, [85.62, 74.47, 79.53]),
        ("Ours, frontal 2D", OURS2, [None, 61.56, 65.18]),
        ("SPOTER (3 clips)", SPOTER, [64.2, 46.0, 42.0]),
        ("Swin3D-T (3 clips)", SWIN, [55.8, 36.0, 36.5]),
        ("Soft-DTW (3)", SDTW, [38.1, 16.4, 16.2]),
    ]
    x = np.arange(len(groups))
    w = 0.16
    fig, ax = plt.subplots(figsize=(5.6, 2.9))
    for i, (name, c, vals) in enumerate(bars):
        for j, v in enumerate(vals):
            if v is None:
                continue
            pos = x[j] + (i - 2) * w
            ax.bar(pos, v, w, color=c, label=name if j == 1 else None)
            ax.text(pos, v + 1, f"{v:.0f}", ha="center", fontsize=6.5, color=MUTED)
    ax.set_xticks(x, groups)
    ax.set_xlabel("Query camera")
    ax.set_ylabel("Top-1 at $k=3$ (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "exp_side.pdf")


def external():
    groups = ["QIPEDC\nNorthern (47)", "QIPEDC\nCentral (47)", "QIPEDC\nSouthern (49)",
              "QIPEDC\nsingle (83)", "VieSign\n(808)"]
    bars = [
        ("Ours ($k=3$)", OURS, [17.0, 42.6, 51.0, 62.7, 26.4]),
        ("Swin3D-T (all)", SWIN, [12.8, 59.6, 67.3, 56.6, 25.5]),
        ("SPOTER (all)", SPOTER, [14.9, 34.0, 44.9, 45.8, 18.1]),
    ]
    x = np.arange(len(groups))
    w = 0.26
    fig, ax = plt.subplots(figsize=(5.8, 2.9))
    for i, (name, c, vals) in enumerate(bars):
        ax.bar(x + (i - 1) * w, vals, w, color=c, label=name)
    ax.set_xticks(x, groups, fontsize=7.5)
    ax.set_ylabel("Top-1 (%)")
    ax.set_ylim(0, 75)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "exp_external.pdf")


if __name__ == "__main__":
    budget()
    classifiers()
    side()
    external()
