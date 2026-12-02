"""Summarize runs/external_test_v2: Top-1/Top-5 (%) with 95% CIs from a gloss-clustered bootstrap.

QIPEDC has no signer IDs, so the resampling unit is the gloss (all clips of a resampled gloss come along).
Subsets: all, qipedc, viesign, clean (excluding the 40 v1 pilot clips). Per-label = mean of per-gloss accuracy.

    research/.venv-da3/bin/python research/reimplementation/external_v2_summary.py > research/reimplementation/runs/external_test_v2/summary.md
"""
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent / "runs/external_test_v2"
B, RNG = 2000, np.random.default_rng(0)


def table():
    q = json.load(open(D / "results.json"))["queries"]
    S = np.load(D / "scores.npz")
    assert list(S["keys"]) == [r["key"] for r in q]
    y = np.array([r["label"] for r in q])
    groups = np.unique(y, return_inverse=True)[1]
    subsets = {"all": np.ones(len(q), bool), "qipedc": np.array([r["source"] == "qipedc" for r in q]),
               "viesign": np.array([r["source"] == "viesign" for r in q]), "clean": ~np.array([r["in_v1"] for r in q])}
    boot = [RNG.integers(0, groups.max() + 1, groups.max() + 1) for _ in range(B)]
    members = [np.where(groups == g)[0] for g in range(groups.max() + 1)]
    boot = [np.concatenate([members[g] for g in b]) for b in boot]
    out = []
    for name in sorted(k for k in S.files if k != "keys"):
        rank = np.argsort(-S[name], 1, kind="stable")[:, :5]
        hit = {1: rank[:, 0] == y, 5: (rank == y[:, None]).any(1)}
        row = [name]
        for sub, m in subsets.items():
            for k in (1, 5):
                h = hit[k]
                est = h[m].mean() * 100
                bs = []
                for idx in boot:
                    idx = idx[m[idx]]
                    bs.append(h[idx].mean() * 100)
                lo, hi = np.percentile(bs, [2.5, 97.5])
                row.append(f"{est:.1f} ({lo:.0f}–{hi:.0f})")
        per_label = np.mean([hit[1][ix].mean() for ix in members]) * 100
        row.append(f"{per_label:.1f}")
        out.append((hit[1].mean(), row))
    head = ["method"] + [f"{s} top{k}" for s in subsets for k in (1, 5)] + ["per-label top1"]
    print(f"n = {len(q)} clips, {groups.max() + 1} glosses; subsets: " +
          ", ".join(f"{s} {m.sum()}" for s, m in subsets.items()) + "\n")
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for _, row in sorted(out, key=lambda t: -t[0]):
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    table()
