"""Geometry and timing primitives shared by reusable review scripts."""
import json
from pathlib import Path

import numpy as np

from .cameras import project

EDGES = [(0, a) for a in (1, 5, 9, 13, 17)]+[(i, i+1) for a in (1, 5, 9, 13, 17) for i in range(a, a+3)]


def source_brackets(timestamps, query_seconds, max_gap_frames=2.5, development=False):
    times = np.asarray(timestamps)-timestamps[0]
    native = np.arange(len(times))
    allowed = native if development else native[native % 5 != 4]
    clock = np.round(times[allowed], 9)
    query = round(float(query_seconds), 9)
    pos = int(np.searchsorted(clock, query))
    hi = min(pos, len(clock)-1)
    lo = hi if clock[hi] == query else max(pos-1, 0)
    a, b = int(allowed[lo]), int(allowed[hi])
    if not (clock[lo] <= query <= clock[hi]) or clock[hi]-clock[lo] > max_gap_frames*np.median(np.diff(times)):
        return None
    ratio = float((query-clock[lo])/(clock[hi]-clock[lo])) if hi != lo else 0.
    return a, b, ratio


def project_hand(camera, view, xyz):
    pixels, depth = project(camera["K"], camera["R"], camera["t"], xyz)
    return np.where((depth[:, view] > 0)[:, None], pixels[:, view], np.nan)


def load_bundle(path):
    path = Path(path)
    meta = json.loads(path.read_text())
    if meta.get("schema") != "hand-review-v1":
        raise ValueError("Unsupported hand-review schema")
    with np.load(path.parent / meta["tracks_file"], allow_pickle=False) as p:
        arrays = {key: p[key] for key in p.files}
    return meta, arrays


def sample_review_trajectory(arrays, method, query_seconds):
    """Sample a review trajectory without interpolating across state restarts.

    Reset boundaries have no continuous state model. A fractional query there
    returns missing affected joints instead of inventing an intermediate hand.
    Exact native samples are unchanged. Old bundles retain their old sampling.
    """
    from . import sampling as batch
    xyz = arrays['front__'+method]
    sample = batch.sample_track((arrays['front__times'], xyz, np.isfinite(xyz).all(-1).astype(float)),
                               np.array([query_seconds]), development=True)
    result = sample[0][0].copy()
    prefix = method.rsplit('_', 1)[0]
    resets = arrays.get(prefix+'_reinitialized')
    a, b = sample[3][0]
    if resets is not None and a >= 0 and b > a:
        result[resets[a+1:b+1].any(0)] = np.nan
    return result


def save_json(path, value):
    def convert(x):
        if isinstance(x, dict):
            return {str(k): convert(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [convert(v) for v in x]
        if isinstance(x, np.ndarray):
            return convert(x.tolist())
        if isinstance(x, np.generic):
            return convert(x.item())
        if isinstance(x, float) and not np.isfinite(x):
            return None
        return x
    Path(path).write_text(json.dumps(convert(value), ensure_ascii=False, indent=2, allow_nan=False)+"\n")
