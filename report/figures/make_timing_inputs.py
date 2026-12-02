"""Extract a small optical-flow illustration using the existing research helper.

Run: research/.venv/bin/python report/figures/make_timing_inputs.py
The figure uses native encoded-frame lags, not hardware-verified capture times.
"""
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research/scripts"))
from multiview3d.timing_rgb import extract, compare

OUT = Path(__file__).parent
TAKE = "001090"
VIDEOS = ROOT / "research/data/VSL400/Part_1(1)/split_1"


def main():
    paths = {v: VIDEOS / f"{v}_view/{TAKE}.mp4" for v in ("front", "left")}
    assert all(p.is_file() for p in paths.values())
    signals = {v: extract(p) for v, p in paths.items()}
    result = compare(signals["front"], signals["left"])
    assert result["supported"] and np.isfinite(result["curve"][:, 1]).any()
    np.savez_compressed(OUT / "timing_example.npz",
                        front_flow=signals["front"], left_flow=signals["left"],
                        curve=result.pop("curve"), best_lag=result["best_lag"])
    meta = dict(take=TAKE, source_files={v: str(p.relative_to(ROOT)) for v, p in paths.items()},
                lag_units="native encoded frames", helper="research/scripts/multiview3d/timing_rgb.py",
                **result)
    (OUT / "timing_example.json").write_text(json.dumps(meta, indent=2))
    print(meta)


if __name__ == "__main__":
    main()
