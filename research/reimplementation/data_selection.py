"""Shared split reading and nested k-shot selection for classifiers and retrieval."""
import csv
import hashlib
from pathlib import Path


def read_rows(data, split, views):
    with (Path(data) / "splits.csv").open(newline="") as stream:
        return [dict(r, label=int(r["label"])) for r in csv.DictReader(stream)
                if r["split"] == split and r["view"] in views]


def select_k(rows, k, seed="vsl400-lowshot-20261125"):
    """Select k takes per label, round-robin over signers; budgets are nested."""
    if k < 1:
        raise ValueError("k must be positive")
    h = lambda s: hashlib.sha256(f"{seed}:{s}".encode()).hexdigest()
    by = {}
    for r in sorted(rows, key=lambda r: h(r["video_id"])):
        by.setdefault(r["label"], {}).setdefault(r["signer"], []).append(r)
    out = []
    for label, signers in by.items():
        queues = [signers[s] for s in sorted(signers, key=lambda s: h(f"{label}:{s}"))]
        picked = [q[i] for i in range(max(map(len, queues))) for q in queues if i < len(q)][:k]
        if len(picked) != k:
            raise ValueError(f"Label {label} has only {len(picked)} takes, requested {k}")
        out += picked
    return out
