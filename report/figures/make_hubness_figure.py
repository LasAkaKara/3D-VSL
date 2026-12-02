"""Uncorrected-template hubness from existing ref19 distance caches.

Run with system Python: python3 report/figures/make_hubness_figure.py
No fitting or recognition rerun. Streams cached distances for validation rows,
using the archived k=3 weights and reference-only channel scales.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent
STUDY = ROOT / "research/experiments/bank_v2_experiments"
CACHE = STUDY / "cache_ref19"
REP = "pv2_trim_kiss_s0.03_m_r1"
CHANNELS = ("traj", "shape", "vel")


def main():
    rows = json.loads((CACHE / "takes.json").read_text())
    columns = np.load(CACHE / "L_columns.npy")
    signer = np.array([r["signer_id"] for r in rows])
    labels = np.array([r["gloss"] for r in rows])
    reference = sorted(set(signer[columns]))
    inner = np.flatnonzero(np.isin(signer, reference))[::2]
    queries = np.flatnonzero(np.isin(signer, ["013", "015", "016"]))
    cfg = next(x for x in json.loads((STUDY / "lowshot_ref19.json").read_text()) if x["k"] == 3)
    weights = np.array(cfg["weights"], np.float32)
    mats = {o: [np.load(CACHE / f"L_{REP}_{o}_{c}.npy", mmap_mode="r") for c in CHANNELS]
            for o in ("plain", "mirq")}
    assert len(queries) == 2789 and set(signer[columns]).isdisjoint(signer[queries])
    scales, fill = [], []
    for matrix in mats["plain"]:
        v = np.asarray(matrix[inner]).ravel()
        v = v[np.isfinite(v)]
        scale = np.median(v)
        assert np.isfinite(scale) and scale > 0
        scales.append(float(scale))
        fill.append(float(np.percentile(v, 95) / scale))
        del v
    counts = np.zeros(len(columns), int)
    winners = np.zeros(len(columns), int)
    wrong = np.zeros(len(columns), int)
    for start in range(0, len(queries), 128):
        q = queries[start:start + 128]
        scores = {}
        for orientation, matrices in mats.items():
            total = np.zeros((len(q), len(columns)), np.float32)
            for c, matrix in enumerate(matrices):
                v = np.asarray(matrix[q]) / np.float32(scales[c])
                v[~np.isfinite(v)] = fill[c]
                total += weights[c] * v
            scores[orientation] = total
        score = np.minimum(scores["plain"], scores["mirq"])
        near = np.argpartition(score, 9, axis=1)[:, :10]
        counts += np.bincount(near.ravel(), minlength=len(columns))
        win = score.argmin(1)
        winners += np.bincount(win, minlength=len(columns))
        bad = labels[columns[win]] != labels[q]
        wrong += np.bincount(win[bad], minlength=len(columns))
    assert counts.sum() == 10 * len(queries) and winners.sum() == len(queries)
    std = counts.std()
    skew = float(np.mean(((counts - counts.mean()) / std) ** 3)) if std else 0
    top = np.argsort(-wrong, kind="stable")[:10]
    head = np.argsort(-counts, kind="stable")[:int(np.ceil(.01 * len(columns)))]
    result = {
        "protocol": "ref19 validation, uncorrected fused channel distance, all research-bank columns",
        "representation": REP, "queries": len(queries), "templates": len(columns),
        "weights": weights.tolist(), "scales": scales, "missing_distance_fill": fill,
        "n10_skewness": skew, "zero_n10_templates": int((counts == 0).sum()),
        "max_n10": int(counts.max()), "max_wrong_wins": int(wrong.max()),
        "top_one_percent_n10_share": float(counts[head].sum() / counts.sum()),
        "top_one_percent_winner_share": float(winners[head].sum() / len(queries)),
        "top_wrong_templates": [
            {**rows[int(columns[c])], "column": int(c), "n10": int(counts[c]),
             "wins": int(winners[c]), "wrong_wins": int(wrong[c])} for c in top],
        "source": str(CACHE.relative_to(ROOT)),
        "note": "Template-level top-10, not ten distinct glosses. No hub correction or curation applied."
    }
    (OUT / "hubness_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    np.savez_compressed(OUT / "hubness_counts.npz", n10=counts, wins=winners, wrong_wins=wrong)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.3), gridspec_kw={"width_ratios": [1, 1.4]})
    axes[0].hist(counts, bins=np.arange(-.5, counts.max() + 1.5), color="#2f62d0")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Top-10 template appearances, $N_{10}$")
    axes[0].set_ylabel("Templates (log scale)")
    axes[0].set_title(f"(a) {len(columns):,} reference templates")
    axes[0].text(.97, .94, f"skewness {skew:.2f}\nmax $N_{{10}}$ = {counts.max()}",
                 transform=axes[0].transAxes, ha="right", va="top", fontsize=7)
    ids = np.arange(len(top))[::-1]
    axes[1].barh(ids, wrong[top], color="#e07a2e", height=.68)
    names = [f"{labels[columns[c]]} · {signer[columns[c]]}\n{rows[int(columns[c])]['take']}" for c in top]
    axes[1].set_yticks(ids, names, fontsize=6.6)
    axes[1].set_xlabel("Queries won with an incorrect gloss")
    axes[1].set_title("(b) Most frequent wrong winners")
    for y, val in zip(ids, wrong[top]):
        axes[1].text(val + .3, y, str(val), va="center", fontsize=7)
    axes[1].set_xlim(0, max(wrong[top]) * 1.18)
    fig.tight_layout(w_pad=2)
    fig.savefig(OUT / "data_hubness.pdf", bbox_inches="tight", pad_inches=.06)
    fig.savefig(OUT / "data_hubness.png", dpi=160, bbox_inches="tight", pad_inches=.06)
    plt.close(fig)
    print(json.dumps({k: result[k] for k in ["queries", "templates", "n10_skewness",
        "max_n10", "max_wrong_wins", "top_one_percent_n10_share"]}), flush=True)


if __name__ == "__main__":
    main()
