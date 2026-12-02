"""Dataset Analysis figures from VSL400 release metadata.

Run from the repository root:  python3 report/figures/make_data_figures.py
Reads research/data/VSL400/*.zip (metadata JSON only) and research/reimplementation/data/splits.csv.
"""
import collections
import csv
import glob
import json
import statistics
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).parent
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SPLIT_COLOR = {"reference": "#2a78d6", "validation": "#eb6834", "test": "#1baf7a"}
SPLIT_NAME = {"train": "reference", "val": "validation", "test": "test"}

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
})


def load_meta():
    rows = []
    for f in sorted(glob.glob("research/data/VSL400/*.zip")):
        z = zipfile.ZipFile(f)
        for name in z.namelist():
            if name.endswith("_view.json"):
                view = name.split("/")[-1].split("_")[0]
                for r in json.loads(z.read(name)):
                    r["view"] = view
                    rows.append(r)
    return rows


def load_splits():
    with open("research/reimplementation/data/splits.csv") as fh:
        return {r["signer"]: SPLIT_NAME[r["split"]] for r in csv.DictReader(fh)}


def bar_ends(ax):
    ax.tick_params(length=0)


def composition_figure(front, split_of):
    """One figure: (a) takes per signer by split, (b) clip length, (c) takes per gloss."""
    fig = plt.figure(figsize=(6.3, 4.4))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.1, 1])
    top = fig.add_subplot(grid[0, :])
    left, right = fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])

    per = collections.Counter(r["signer_id"] for r in front)
    ids = sorted(per)
    for i, s in enumerate(ids):
        top.bar(i, per[s], width=0.78, color=SPLIT_COLOR[split_of[s]], linewidth=0)
    top.set_xticks(range(len(ids)), ids, rotation=90, fontsize=7)
    top.set_ylabel("Takes")
    top.set_xlabel("Signer ID")
    for name, color in SPLIT_COLOR.items():
        n = sum(1 for s in ids if split_of[s] == name)
        top.bar(0, 0, color=color, label=f"{name} ({n} signers)")
    top.legend(frameon=False, fontsize=8, loc="upper left")

    frames = [r["num_frames"] for r in front]
    left.hist(frames, bins=range(30, 150, 4), color="#2a78d6", edgecolor="#fcfcfb", linewidth=0.8)
    med = statistics.median(frames)
    left.axvline(med, color=INK, linewidth=1)
    left.text(med + 2, left.get_ylim()[1] * 0.88, f"median {med:.0f} ({med/25:.1f} s)", color=INK, fontsize=8)
    left.set_xlabel("Front-view clip length (frames, 25 fps)")
    left.set_ylabel("Takes")

    per_gloss = list(collections.Counter(r["gloss"] for r in front).values())
    right.hist(per_gloss, bins=range(50, 96, 2), color="#2a78d6", edgecolor="#fcfcfb", linewidth=0.8)
    right.set_xlabel("Takes per gloss")
    right.set_ylabel("Glosses")

    for ax, tag in ((top, "(a)"), (left, "(b)"), (right, "(c)")):
        ax.grid(axis="x", visible=False)
        bar_ends(ax)
        ax.text(-0.02, 1.04, tag, transform=ax.transAxes, fontsize=9, color=INK, ha="right")
    fig.tight_layout()
    fig.savefig(OUT / "data_composition.pdf")


def view_mismatch_figure(rows):
    by = collections.defaultdict(dict)
    for r in rows:
        by[r["video_id"]][r["view"]] = r["num_frames"]
    spread = [max(v.values()) - min(v.values()) for v in by.values() if len(v) == 3]
    cap = 20
    counts = collections.Counter(min(s, cap) for s in spread)
    xs = list(range(cap + 1))
    fig, ax = plt.subplots(figsize=(6.3, 2.2))
    ax.bar(xs, [counts[x] for x in xs], width=0.8, color="#2a78d6", linewidth=0)
    ax.set_xticks(xs, [str(x) if x < cap else f"{cap}+" for x in xs], fontsize=7)
    ax.set_xlabel("Frame-count difference between longest and shortest view of a take")
    ax.set_ylabel("Takes")
    ax.grid(axis="x", visible=False)
    bar_ends(ax)
    fig.tight_layout()
    fig.savefig(OUT / "data_view_mismatch.pdf")
    equal = sum(1 for s in spread if s == 0)
    return len(spread), equal, statistics.median(spread)


def main():
    rows = load_meta()
    front = [r for r in rows if r["view"] == "front"]
    split_of = load_splits()
    assert set(r["signer_id"] for r in front) == set(split_of), "split file must cover every signer"
    composition_figure(front, split_of)
    n, equal, med = view_mismatch_figure(rows)
    print(f"files={len(rows)} takes={len(front)} glosses={len({r['gloss'] for r in front})} "
          f"signers={len(split_of)}; three-view takes={n}, equal length={equal}, median spread={med}")


if __name__ == "__main__":
    main()
