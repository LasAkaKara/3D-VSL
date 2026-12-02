"""Ablation and error-analysis charts (report Sec. 8).

Run from the repository root:  python3 report/figures/make_ablation_figures.py
Build-up and single-channel numbers: research/experiments/bank_v2_experiments/ABLATIONS.md
sec. 3 and 4.4. Error analysis: error_ref19.json (written by error_ref19.py there).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).parent
ERR = Path("research/experiments/bank_v2_experiments/error_ref19.json")
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, GREEN, ORANGE, GREY, TEAL = "#2a78d6", "#1baf7a", "#eb6834", "#8a8984", "#14a3b8"
CH = {"shape": ORANGE, "traj": BLUE, "vel": TEAL}
CH_NAME = {"shape": "hand shape", "traj": "trajectory", "vel": "velocity"}

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False,
})


def waterfall():
    """k = 1, dev protocol (report signers), then the 19-signer bank."""
    steps = [("Plain channel\nDTW", 52.0), ("Learned\nweights", 51.9), ("Scaling, hub,\nmargin", 57.5),
             ("Hub search,\ncoverage", 58.5), ("Rest-pose\ntrim", 59.9), ("Per-channel\nKISSME", 70.8),
             ("Mirror pairs,\nrealign", 73.3), ("Shrinkage\n0.03", 72.9), ("19-signer\nbank", 80.9)]
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    prev = 0
    for i, (name, v) in enumerate(steps):
        if i == 0:
            ax.bar(i, v, color=GREY, width=0.65)
        else:
            d = v - prev
            ax.bar(i, abs(d), bottom=min(v, prev), width=0.65,
                   color=(GREEN if d > 0 else ORANGE) if i < len(steps) - 1 else BLUE)
            ax.plot([i - 1.33, i - 0.33], [prev, prev], color=MUTED, lw=0.6)
            ax.text(i, max(v, prev) + 0.6, f"{d:+.1f}", ha="center", fontsize=7.5, color=INK)
        prev = v
    ax.text(0, 52.6, "52.0", ha="center", fontsize=7.5)
    ax.text(len(steps) - 1, 77, "80.9", ha="center", fontsize=7.5, fontweight="bold", color="white")
    ax.set_xticks(range(len(steps)), [s for s, _ in steps], fontsize=6.5)
    ax.set_ylabel("Top-1 at $k=1$ (%)")
    ax.set_ylim(45, 85)
    ax.grid(axis="x", visible=False)
    ax.axvline(len(steps) - 1.5, color=MUTED, lw=0.6, ls=":")
    fig.tight_layout()
    fig.savefig(OUT / "abl_waterfall.pdf")


def confusions():
    """Top confused pairs at k = 1, coloured by the channel that most favoured the wrong word."""
    d = json.loads(ERR.read_text())["k"]["1"]
    rows = [x for x in d["rows"] if x["rank"] > 1]
    pairs = d["top_pairs"][:15]
    blame = {}
    for t, p, _ in pairs:
        b = [x.get("blame") for x in rows if x["truth"] == t and x["pred"] == p]
        blame[(t, p)] = max(set(b), key=b.count)
    fig, ax = plt.subplots(figsize=(5.6, 3.9))
    y = range(len(pairs))[::-1]
    for yi, (t, p, c) in zip(y, pairs):
        ax.barh(yi, c, color=CH.get(blame[(t, p)], GREY), height=0.65)
        ax.text(c + 0.1, yi, str(c), va="center", fontsize=7.5)
    ax.set_yticks(list(y), [f"{t} $\\rightarrow$ {p}" for t, p, _ in pairs], fontsize=7.5)
    ax.set_xlabel(f"Validation queries (of {len(d['rows']):,})")
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=c, label=CH_NAME[k]) for k, c in CH.items()], loc="upper center",
               ncol=3, fontsize=7.5, title="Channel", title_fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(OUT / "abl_confusions.pdf")


if __name__ == "__main__":
    waterfall()
    if ERR.exists():
        confusions()
