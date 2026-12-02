"""Opt-in validity-guarded per-joint EKF/RTS (v2). Legacy ``hand_ekf`` is unchanged.

Differences from the legacy filter, each addressing a traced failure:

* finite innovation gate, re-evaluated against the *current* state before every
  sequential camera update (legacy: infinite gate, eligibility frozen on the
  prediction);
* every proposed state must lie inside a per-camera depth box (positive and not
  absurdly far) before it is accepted; a pinhole camera cannot tell a point from
  its reflection through the camera centre, so measurements alone never repair
  a crossing;
* restart is triggered by *disagreement* with a well-conditioned two-view
  triangulation of the same frame, not only by a gap of missed updates, so a
  single camera that keeps updating cannot pin a displaced state forever;
* unsupported prediction expires after ``max_age`` seconds and the output is
  left missing instead of emitting an extrapolated hand;
* RTS runs per segment and the smoothed output is validated again (depth box,
  bounded divergence from the forward filter).

Thresholds are development controls, not validated anatomical guarantees.
"""
import numpy as np

from .hand_ekf import PIXEL_SIGMA, TARGET, jacobian_and_pixel, projection_terms

DEFAULT_POLICY = {
    'gate_nis': 55.3,               # 4x chi-square(2 dof, 0.999): the 0.999 gate rejected fast genuine
                                    # signing in leave-one-camera-out tests; 4x matched no gate there
    'restart_mahalanobis': 16.27,   # chi-square, 3 dof, 0.999
    'restart_min_shoulders': .5,
    'init_max_sd_shoulders': .5,    # largest triangulation std. dev. for (re)initialisation
    'max_age_seconds': .25,
    'depth_floor_fraction': .2,     # of each camera's median raw depth
    'depth_ceiling_factor': 3.,
    'rts_max_divergence_shoulders': 1.,
    'max_finger_reach_shoulders': 1.,
    'restart_on_rejected_pair': True,
    'thresholds_validated': False,
}


class CameraInconsistent(ValueError):
    """A camera that supplies measurements sees every triangulated point behind it."""


def depth_box(camera, raw_xyz, policy=DEFAULT_POLICY, used=None):
    """Per-camera [low, high] depth limits from the take's own raw triangulation.

    Cameras without any measurement (``used`` False) get no limit: their
    calibration cannot be checked against this take, and they never update.
    """
    pts = raw_xyz.reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(-1)]
    depth = np.einsum('vc,nc->nv', camera['R'][:, 2], pts) + camera['t'][None, :, 2]
    used = np.ones(depth.shape[1], bool) if used is None else np.asarray(used, bool)
    box = np.tile([-np.inf, np.inf], (depth.shape[1], 1))
    for v in np.flatnonzero(used):
        positive = depth[:, v][depth[:, v] > 0]
        if not len(positive):
            raise CameraInconsistent(f'No positive raw depth for used camera {v}')
        median = float(np.median(positive))
        box[v] = policy['depth_floor_fraction'] * median, policy['depth_ceiling_factor'] * median
    return box


def inside(P, x, box):
    depth = P[:, 2, :3] @ x + P[:, 2, 3]
    # P = K[R|t]; K's last row is (0,0,1), so this row is camera depth.
    return bool(np.all(np.isfinite(depth)) and np.all(depth > box[:, 0]) and np.all(depth < box[:, 1]))


CHI2_999 = {2: 13.82, 4: 18.47, 6: 22.46}


def joint_update(P, xp, Pp, uv, w, box, policy=DEFAULT_POLICY):
    """Update with all usable cameras at once; drop the worst camera until the
    joint innovation passes the gate and the proposal stays in the depth box."""
    pix, J, depth = jacobian_and_pixel(P, xp[:3])
    views = [v for v in range(3) if w[v] > 0 and np.isfinite(uv[v]).all() and depth[v] > box[v, 0]]
    single = {}
    for v in views:
        H = np.zeros((2, 6)); H[:, :3] = J[v]
        S = H @ Pp @ H.T + np.eye(2) * PIXEL_SIGMA ** 2 / w[v]
        nu = uv[v] - pix[v]
        single[v] = float(nu @ np.linalg.solve(S, nu))
    scale = policy['gate_nis'] / CHI2_999[2]
    while views:
        H = np.zeros((2 * len(views), 6))
        R = np.zeros((2 * len(views), 2 * len(views)))
        nu = np.empty(2 * len(views))
        for i, v in enumerate(views):
            H[2 * i:2 * i + 2, :3] = J[v]
            R[2 * i:2 * i + 2, 2 * i:2 * i + 2] = np.eye(2) * PIXEL_SIGMA ** 2 / w[v]
            nu[2 * i:2 * i + 2] = uv[v] - pix[v]
        S = H @ Pp @ H.T + R
        if nu @ np.linalg.solve(S, nu) <= scale * CHI2_999[2 * len(views)]:
            K = Pp @ H.T @ np.linalg.inv(S)
            proposal = xp + K @ nu
            if inside(P, proposal[:3], box):
                I_KH = np.eye(6) - K @ H
                return proposal, I_KH @ Pp @ I_KH.T + K @ R @ K.T, views
        views = sorted(views, key=single.get)[:-1]
    return xp, Pp, []


def ekf_joint_v2(P, uv, w, times, xyz0, cov0, seeds, shoulder, accel, box, policy=DEFAULT_POLICY,
                 gap_motion=None, damping_seconds=.08):
    """One joint. ``seeds`` [T,3] marks cameras supporting the initializer xyz0."""
    T = len(xyz0)
    filt = np.full((T, 3), np.nan)
    smooth = np.full((T, 3), np.nan)
    accepted = np.zeros((T, 3), bool)
    events = np.zeros(T, np.int8)   # 1 init, 2 disagreement restart, 3 expiry, 4 left the depth box
    acc_var = (accel * shoulder) ** 2
    vel_var = (20 * shoulder) ** 2
    max_sd = policy['init_max_sd_shoulders'] * shoulder
    floor = (shoulder * 1e-6) ** 2
    segments, current = [], None
    x = Pk = None
    last = last_update = None

    def seedable(k):
        if seeds[k].sum() < 2 or not np.isfinite(xyz0[k]).all() or not np.isfinite(cov0[k]).all():
            return False
        sd = np.sqrt(max(np.linalg.eigvalsh(cov0[k])[-1], 0))
        return sd <= max_sd and inside(P, xyz0[k], box)

    for k in range(T):
        can_seed = seedable(k)
        if x is not None:
            dt = times[k] - times[last]
            F = np.eye(6)
            F[:3, 3:] = dt * np.eye(3)
            drift = np.zeros(6)
            measured = (w[k] > 0) & np.isfinite(uv[k]).all(-1)
            if gap_motion is not None and measured.sum() < 2 and np.isfinite(gap_motion[[last, k]]).all():
                damping = np.exp(-dt / damping_seconds)
                travel = damping_seconds * (1 - damping)
                wrist_velocity = (gap_motion[k] - gap_motion[last]) / dt
                F[:3, 3:] = travel * np.eye(3)
                F[3:, 3:] = damping * np.eye(3)
                drift[:3] = (dt - travel) * wrist_velocity
                drift[3:] = (1 - damping) * wrist_velocity
            Q = acc_var * np.kron(np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]]), np.eye(3))
            xp, Pp = F @ x + drift, F @ Pk @ F.T + Q
            if times[k] - times[last_update] > policy['max_age_seconds']:
                x, events[k] = None, 3
            elif not inside(P, xp[:3], box):
                x, events[k] = None, 4
            elif can_seed:
                d = xp[:3] - xyz0[k]
                m2 = d @ np.linalg.solve(Pp[:3, :3] + cov0[k] + floor * np.eye(3), d)
                if m2 > policy['restart_mahalanobis'] and np.linalg.norm(d) > policy['restart_min_shoulders'] * shoulder:
                    x, events[k] = None, 2
        if x is not None:
            x_pred, P_pred = xp.copy(), Pp.copy()
            xp, Pp, views = joint_update(P, xp, Pp, uv[k], w[k], box, policy)
            accepted[k, views] = True
            if policy['restart_on_rejected_pair'] and can_seed and len(views) < 2:
                # Two well-conditioned admissible cameras triangulate this joint,
                # but the state cannot accept both: the state, not the
                # triangulation, is treated as stale. Sequential single-view
                # acceptance would otherwise drag it along one camera's ray.
                accepted[k] = False
                x, events[k] = None, 2
        if x is not None:
            if accepted[k].any():
                last_update = k
            x, Pk = xp, Pp
            for key, value in (('idx', k), ('xf', x.copy()), ('Pf', Pk.copy()), ('xp', x_pred), ('Pp', P_pred), ('F', F)):
                current[key].append(value)
            last = k
        elif can_seed:
            x = np.r_[xyz0[k], np.zeros(3)]
            Pk = np.zeros((6, 6))
            Pk[:3, :3] = cov0[k] + floor * np.eye(3)
            Pk[3:, 3:] = vel_var * np.eye(3)
            current = {'idx': [k], 'xf': [x.copy()], 'Pf': [Pk.copy()], 'xp': [x.copy()], 'Pp': [Pk.copy()], 'F': [np.eye(6)]}
            segments.append(current)
            accepted[k] = seeds[k]
            events[k] = events[k] or 1
            last = last_update = k
    for seg in segments:
        idx = seg['idx']
        xs = [s.copy() for s in seg['xf']]
        for n in range(len(idx) - 2, -1, -1):
            A = np.linalg.solve(seg['Pp'][n + 1], seg['F'][n + 1] @ seg['Pf'][n]).T
            xs[n] = seg['xf'][n] + A @ (xs[n + 1] - seg['xp'][n + 1])
        for n, k in enumerate(idx):
            filt[k] = seg['xf'][n][:3]
            s = xs[n][:3]
            if inside(P, s, box) and np.linalg.norm(s - filt[k]) <= policy['rts_max_divergence_shoulders'] * shoulder:
                smooth[k] = s
    return filt, smooth, accepted, events


def fuse_hands_v2(camera, uv, weights, raw, times, shoulder, accel=100., policy=DEFAULT_POLICY):
    """All target joints; hand fingers use wrist-relative gap damping as in the legacy path.

    Returns forward/smoothed [T,133,3], accepted [T,133,3] and event codes [T,133].
    Frames the filter cannot support are NaN, never extrapolated hands.
    """
    from .ray_fallback import HANDS
    from .hand_recovery import soft_bone_bounds
    P = projection_terms(camera)
    box = depth_box(camera, raw['xyz'], policy, used=(weights > 0).any((0, 2)))
    T = len(uv)
    forward = np.full((T, 133, 3), np.nan)
    smooth = forward.copy()
    accepted = np.zeros((T, 133, 3), bool)
    events = np.zeros((T, 133), np.int8)
    seeds = raw['contributors'].astype(bool) & raw['valid'][..., None]
    fingers = {j for hand in HANDS.values() for j in hand[1:]}
    order = [j for j in TARGET if j not in fingers] + [j for hand in HANDS.values() for j in hand[1:]]
    for j in order:
        motion = None
        if j in fingers:
            wrist = 91 if j < 112 else 112
            motion = forward[:, wrist]
        f, s, a, e = ekf_joint_v2(P, uv[:, :, j], weights[:, :, j], times, raw['xyz'][:, j],
                                  raw['covariance'][:, j], seeds[:, j], shoulder, accel, box, policy,
                                  gap_motion=motion)
        forward[:, j], smooth[:, j], accepted[:, j], events[:, j] = f, s, a, e
    # Bone bounds use *accepted* support, not retained weights.
    support = accepted.transpose(0, 2, 1).astype(float)
    forward, _ = soft_bone_bounds(forward, raw, support)
    smooth, _ = soft_bone_bounds(smooth, raw, support)
    for out in (forward, smooth):
        for hand in HANDS.values():
            # A hand is about half a shoulder width long; a finger joint farther
            # than max_finger_reach from its own wrist is not a hand.
            reach = np.linalg.norm(out[:, hand[1:]] - out[:, hand[:1]], axis=-1)
            far = np.nan_to_num(reach, nan=0.) > policy['max_finger_reach_shoulders'] * shoulder
            block = out[:, hand[1:]]
            block[far] = np.nan
            out[:, hand[1:]] = block
        finite = np.isfinite(out).all(-1)
        for j in range(133):
            for k in np.flatnonzero(finite[:, j]):
                if not inside(P, out[k, j], box):
                    out[k, j] = np.nan
    return forward, smooth, accepted, events
