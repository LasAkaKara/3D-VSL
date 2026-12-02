"""Channel slicing, rest-pose trimming, left/right mirroring and learned-metric transforms."""
import numpy as np

CHANNELS = {'traj': slice(0, 32), 'shape': slice(32, 72), 'vel': slice(72, 76)}
ALL = {'all': slice(0, 76)}  # one joint metric / one DTW (ablation)
WRIST_COLS = (slice(8, 10), slice(10, 12))  # left / right wrist x, y in the trajectory block
TRAJ_SCALE = 1.0 / np.sqrt(32)              # trajectory block scale 1.0 over sqrt(block width)


def channel(p, s):
    if p is None:
        return None
    return {'features': np.ascontiguousarray(p['features'][:, s]), 'mask': np.ascontiguousarray(p['mask'][:, s]),
            'penalties': np.ascontiguousarray(p['penalties'][s])}


def trim(p, threshold=0.25, pad=1):
    """Drop rest-pose frames at both ends: keep from one frame before the first frame where a
    wrist is more than `threshold` shoulder widths from its rest position to one after the last."""
    if p is None:
        return None
    x, m = p['features'], p['mask'].astype(bool)
    n = len(x)
    dev = np.zeros(n)
    for c in WRIST_COLS:
        ok = m[:, c].all(1)
        ends = np.r_[np.arange(min(2, n)), np.arange(max(n - 2, 0), n)]
        ends = ends[ok[ends]]
        if not len(ends):
            continue
        rest = np.median(x[ends, c], axis=0)
        d = np.linalg.norm(x[:, c] - rest, axis=1) / TRAJ_SCALE
        dev = np.maximum(dev, np.where(ok, d, 0))
    active = np.flatnonzero(dev > threshold)
    if len(active) < 2:
        return p
    lo, hi = max(active[0] - pad, 0), min(active[-1] + pad + 1, n)
    if hi - lo < 4:
        return p
    return {**p, 'features': np.ascontiguousarray(x[lo:hi]), 'mask': np.ascontiguousarray(p['mask'][lo:hi])}


def mirror(p):
    """Left/right swap of the descriptor (x negated, left and right joints exchanged)."""
    if p is None:
        return None

    def swap(a):
        t = a[:, 0:32].reshape(len(a), 16, 2)[:, [1, 0, 3, 2, 5, 4] + list(range(11, 16)) + list(range(6, 11))].copy()
        return t, a[:, 32:72].reshape(len(a), 2, 10, 2)[:, ::-1].copy(), a[:, 72:76].reshape(len(a), 2, 2)[:, ::-1].copy()
    parts = swap(p['features'])
    for part in parts:
        part[..., 0] *= -1
    x = np.concatenate([part.reshape(len(part), -1) for part in parts], 1)
    m = np.concatenate([part.reshape(len(part), -1) for part in swap(p['mask'])], 1)
    x[m == 0] = 0
    return {**p, 'features': np.ascontiguousarray(x.astype(np.float32)), 'mask': np.ascontiguousarray(m.astype(np.uint8))}


def neutral_single(G, labels):
    """Cost of a frame with no jointly valid coordinates: median per-frame cost between two
    database takes of the same word, on one channel."""
    by_word = {}
    for j, g in enumerate(G):
        if g is not None:
            by_word.setdefault(labels[j], []).append(j)
    costs = []
    for ix in by_word.values():
        if len(ix) < 2:
            continue
        a, b = G[ix[0]], G[ix[1]]
        j = np.linspace(0, len(b['features']) - 1, len(a['features'])).round().astype(int)
        both = (a['mask'] & b['mask'][j]).astype(bool)
        n = both.sum(1)
        sq = ((a['features'] - b['features'][j]) ** 2 * both).sum(1) * both.shape[1] / np.maximum(n, 1)
        costs.append(sq[n > 0])
    return np.array([np.median(np.concatenate(costs))])


def impute(x, m):
    """Linear interpolation over time of unobserved coordinates."""
    x, bad = x.copy(), ~m.astype(bool)
    t = np.arange(len(x))
    for c in np.flatnonzero(bad.any(0)):
        ok = ~bad[:, c]
        if ok.any():
            x[bad[:, c], c] = np.interp(t[bad[:, c]], t[ok], x[ok, c])
    return x


def transform(p, L):
    """Apply a learned frame metric: x -> L x after imputation (every coordinate observed afterwards)."""
    if p is None:
        return None
    x = impute(p['features'], p['mask']) @ L.T
    return {'features': np.ascontiguousarray(x.astype(np.float32)), 'mask': np.ones(x.shape, np.uint8),
            'penalties': np.ones(x.shape[1], np.float32)}
