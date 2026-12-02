"""3D templates in a nose-free body frame, perspective projection to a query yaw, and yaw estimation."""
import numpy as np

from .skeleton import ANCHORS, HAND_ROOTS, KEEP
from .descriptor import CONFIG, anchor_medians, describe, temporal_samples

SANE = 4.0        # body-frame coordinates beyond this many shoulder widths are treated as invalid
YAW_STEP = 3.0    # projection yaw bin, degrees
YAW_ANCHORS = np.isin(ANCHORS, [0, 5, 6, 11, 12])  # nose, shoulders, hips (fused skeletons have no eyes/ears)


def body(f, config=CONFIG):
    """Fused take -> body-frame skeleton sampled on the descriptor time grid.

    Origin: clip-median shoulder centre. x: shoulder line. y: the front camera's down axis
    made orthogonal to x. z: x cross y. Unit: 3D shoulder width. Hand frames that came only
    from temporal smoothing (no camera evidence) are invalid. Returns None for too few frames.
    """
    X = f['front__current_rts']
    valid = np.isfinite(X).all(-1) & (f['current_observation_weights'].max(axis=1) > 0)
    for hand, root in enumerate(HAND_ROOTS):
        valid[:, root:root + 21] &= ~f['current_temporal_only_hands'][:, hand, None]
    both = valid[:, 5] & valid[:, 6]
    if both.sum() < config['minimum_frames']:
        return None
    s = np.median((X[:, 5] - X[:, 6])[both], axis=0)
    width = np.linalg.norm(s)
    x = s / width
    yv = np.array([0.0, 1.0, 0.0]) - x[1] * x
    yv /= np.linalg.norm(yv)
    basis = np.stack([x, yv, np.cross(x, yv)], axis=1)
    origin = np.median(((X[:, 5] + X[:, 6]) / 2)[both], axis=0)
    P = (X - origin) @ basis / width
    valid &= np.isfinite(P).all(-1) & (np.abs(np.nan_to_num(P, nan=1e9)) < SANE).all(-1)
    P[~valid] = 0.0
    try:
        pts, val, t = temporal_samples(P, valid, f['front__times'], config)
    except ValueError:
        return None
    return {'points': pts[:, KEEP].astype(np.float32), 'valid': val[:, KEEP], 'times': t.astype(np.float64),
            'distance': float(origin[2] / width)}


def raw_body(f):
    """Template skeleton from the raw multi-view triangulation (no EKF/RTS filter), for the ablation."""
    X = f['current_raw'].astype(float)
    X[~f['current_raw_valid']] = np.nan
    return body(dict(f, front__current_rts=X))


def expand(b):
    P = np.zeros((len(b['points']), 133, 3))
    V = np.zeros((len(b['points']), 133), bool)
    P[:, KEEP] = b['points']
    V[:, KEEP] = b['valid']
    return P, V


def view_matrix(yaw, pitch=0.0):
    a, b = np.radians(yaw), np.radians(pitch)
    ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    return rx @ ry


def project(P, yaw, distance, pitch=0.0):
    """Perspective image of body-frame points from a camera rotated about the body's vertical axis."""
    c = P @ view_matrix(yaw, pitch).T
    return c[..., :2] * (distance / (c[..., 2:] + distance))


def projected(b, yaw):
    """2D descriptor of a 3D template seen from `yaw` degrees."""
    if b is None:
        return None
    P, V = expand(b)
    return describe(project(P, yaw, b['distance']), V, b['times'])


def yaw_bin(yaw):
    """Projection angle for estimated yaws (NaN -> frontal)."""
    yaw = np.asarray(yaw, float)
    return np.where(np.isnan(yaw), 0.0, np.round(yaw / YAW_STEP) * YAW_STEP)


class YawEstimator:
    """Camera yaw of a 2D clip from its torso/head anchors and one canonical 3D torso."""

    def __init__(self, canonical, distance, yaws=np.arange(-60, 60.5, 1.0)):
        self.canonical, self.distance = canonical, distance
        self.yaws = yaws
        self.images = np.stack([project(canonical, a, distance) for a in yaws])  # (yaws, anchors, 2)

    @classmethod
    def from_bodies(cls, bodies):
        """Canonical torso = per-anchor median of the templates' clip-median anchors."""
        bodies = [b for b in bodies if b is not None]
        meds = [anchor_medians(*expand(b)) for b in bodies]
        canon = np.array([np.median([m[0][k] for m in meds if m[1][k]], axis=0) if any(m[1][k] for m in meds) else np.zeros(3)
                          for k in range(len(ANCHORS))])
        return cls(canon, float(np.median([b['distance'] for b in bodies])))

    def __call__(self, anchors, ok, use=YAW_ANCHORS):
        """(yaw degrees, residual); NaN when fewer than 4 usable anchors."""
        ok = ok if use is None else ok & use
        if ok.sum() < 4:
            return np.nan, np.nan
        b = anchors[ok, 0] + 1j * anchors[ok, 1]
        b = b - b.mean()
        a = self.images[:, ok, 0] + 1j * self.images[:, ok, 1]
        a = a - a.mean(1, keepdims=True)
        scale = (a.conj() * b).sum(1) / (np.abs(a) ** 2).sum(1)  # 2D similarity, no reflection
        residual = (np.abs(b - scale[:, None] * a) ** 2).sum(1) / (np.abs(b) ** 2).sum()
        i = int(residual.argmin())
        return float(self.yaws[i]), float(residual[i])
