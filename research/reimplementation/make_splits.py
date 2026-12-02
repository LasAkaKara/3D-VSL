"""Write research/reimplementation/data/splits.csv: the 19/3/4 signer split over every VSL400 clip.

Duplicate-affected takes are dropped everywhere; takes viewed during development
(reviews/known_exposure.json) are dropped from val/test; the 44-byte 019442/front is unusable.
Needs data/clips.json (scripts/prepare_dataset.py index).
"""
import csv
import json
from pathlib import Path

from vsl.paths import RESEARCH
from vsl.prep import index
from vsl.protocols import TEST, VALIDATION

BROKEN = {("019442", "front")}


def main():
    clips = index.load()
    exposed = set(json.loads((RESEARCH / "reviews/known_exposure.json").read_text())["takes"])
    labels = {g: i for i, g in enumerate(sorted({c["gloss"] for c in clips.values()}))}
    assert len(labels) == 400
    out = []
    for key, c in sorted(clips.items(), key=lambda kv: (kv[1]["take"], ("front", "left", "right").index(kv[1]["view"]))):
        split = "val" if c["signer"] in VALIDATION else "test" if c["signer"] in TEST else "train"
        if c["duplicate_affected"] or (split != "train" and c["take"] in exposed) or (c["take"], c["view"]) in BROKEN:
            continue
        out.append(dict(key=f"{c['take']}_{c['view']}", video_id=c["take"], view=c["view"], split=split,
                        signer=c["signer"], label=labels[c["gloss"]], gloss=c["gloss"],
                        source=f"data/VSL400/{c['archive']}::{c['member']}"))
    dst = Path(__file__).resolve().parent / "data/splits.csv"
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    takes = {s: len({o["video_id"] for o in out if o["split"] == s}) for s in ("train", "val", "test")}
    assert takes == {"train": 18367, "val": 2804, "test": 3484}, takes  # eligible takes per split
    print(takes, len(out), "videos")


if __name__ == "__main__":
    main()
