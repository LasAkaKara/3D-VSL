"""Per-joint pixel-space EKF and offline RTS smoothing with fixed cameras.

Legacy numerical path is retained for exact replay. Optional gap restarts and
wrist-relative damping support recovery trials. State is position and velocity;
there is no bone-length, depth-map or camera-fitting term in this filter core.
"""
import numpy as np

PIXEL_SIGMA = 2.0
TARGET = np.r_[0, np.arange(5, 13), np.arange(91, 133)]

def projection_terms(camera):
    P = camera["K"] @ np.concatenate([camera["R"], camera["t"][..., None]], axis=2)
    return P

def jacobian_and_pixel(P, x):
    h = P[:, :, :3] @ x + P[:, :, 3]
    uv = h[:, :2] / h[:, 2:3]
    J = (P[:, :2, :3] * h[:, 2, None, None] - h[:, :2, None] * P[:, 2:3, :3]) / h[:, 2, None, None] ** 2
    return uv, J, h[:, 2]

def ekf_joint(P, uv, w, times, xyz0, cov0, shoulder, accel, gate, reinit_after, floor, trace=None,
              restart_after_gap=False, gap_motion=None, damping_seconds=.08, initializer_views=None):
    """One joint; optional list records states without changing filter math."""
    if trace is not None and len(trace):
        raise ValueError('Trace list must be empty')
    if gap_motion is not None:
        gap_motion = np.asarray(gap_motion, float)
        if gap_motion.shape != (len(xyz0), 3) or damping_seconds <= 0:
            raise ValueError('Expected [T,3] wrist motion and positive damping time')
    if initializer_views is not None:
        initializer_views = np.asarray(initializer_views, bool)
        if initializer_views.shape != (len(xyz0), 3):
            raise ValueError('Expected [T,3] initializer contributors')
    T = len(xyz0)
    filt = np.full((T, 3), np.nan)
    smooth = np.full((T, 3), np.nan)
    accepted = np.zeros((T, 3), bool)
    reinit = np.zeros(T, bool)
    acc_var = (accel * shoulder) ** 2
    vel_var = (20 * shoulder) ** 2
    segments, current = [], None
    x = Pk = None
    last = None
    missed = 0
    for k in range(T):
        info = {'slot': k, 'missed_before': missed, 'initializer_xyz': xyz0[k].copy(),
                'weights': w[k].copy(), 'after_views': {}, 'initialized': False,
                'reinitialized': False} if trace is not None else None
        # Inspect the *preceding* gap before a returning update clears it.
        # Legacy mode remains available for exact replay of earlier experiments.
        seed_views = (w[k] > 0) & np.isfinite(uv[k]).all(-1)
        initializer_support = seed_views if initializer_views is None else seed_views & initializer_views[k]
        restart = (restart_after_gap and x is not None and missed > reinit_after
                   and initializer_support.sum() >= 2 and np.isfinite(xyz0[k]).all()
                   and np.isfinite(cov0[k]).all())
        if restart:
            x = None
        if x is not None:
            dt = times[k] - times[last]
            F = np.eye(6)
            F[:3, 3:] = dt * np.eye(3)
            drift = np.zeros(6)
            if (gap_motion is not None and seed_views.sum() < 2
                    and np.isfinite(gap_motion[[last, k]]).all()):
                # Dampen motion relative to the wrist, retaining its measured
                # translation. The wrist trajectory is a conditional prior;
                # its uncertainty is not represented in this per-joint state.
                damping = np.exp(-dt/damping_seconds)
                travel = damping_seconds*(1-damping)
                wrist_velocity = (gap_motion[k]-gap_motion[last])/dt
                F[:3, 3:] = travel*np.eye(3)
                F[3:, 3:] = damping*np.eye(3)
                drift[:3] = (dt-travel)*wrist_velocity
                drift[3:] = (1-damping)*wrist_velocity
                if info is not None:
                    info['gap_damped'] = True
            Q = acc_var * np.kron(np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]]), np.eye(3))
            xp, Pp = F @ x + drift, F @ Pk @ F.T + Q
            x_pred, P_pred = xp.copy(), Pp.copy()
            if info is not None:
                info['predicted_state'] = xp.copy()
                info['predicted_cov_diagonal'] = np.diag(Pp).copy()
            ok_views = []
            for v in range(3):
                if not (w[k, v] > 0 and np.isfinite(uv[k, v]).all()):
                    continue
                pix, J, depth = jacobian_and_pixel(P, xp[:3])
                if depth[v] <= 1e-6:
                    continue
                H = np.zeros((2, 6))
                H[:, :3] = J[v]
                S = H @ Pp @ H.T + np.eye(2) * PIXEL_SIGMA ** 2 / w[k, v]
                nu = uv[k, v] - pix[v]
                if nu @ np.linalg.solve(S, nu) <= gate:
                    ok_views.append(v)
            for v in ok_views:
                pix, J, _ = jacobian_and_pixel(P, xp[:3])
                H = np.zeros((2, 6))
                H[:, :3] = J[v]
                R = np.eye(2) * PIXEL_SIGMA ** 2 / w[k, v]
                S = H @ Pp @ H.T + R
                K = Pp @ H.T @ np.linalg.inv(S)
                xp = xp + K @ (uv[k, v] - pix[v])
                I_KH = np.eye(6) - K @ H
                Pp = I_KH @ Pp @ I_KH.T + K @ R @ K.T
                if info is not None:
                    info['after_views'][v] = {'state': xp.copy(), 'cov_diagonal': np.diag(Pp).copy(),
                                            'innovation_pixels': (uv[k, v]-pix[v]).copy()}
            accepted[k, ok_views] = True
            missed = 0 if ok_views else missed + 1
            if not restart_after_gap and missed > reinit_after and np.isfinite(xyz0[k]).all():
                x = np.r_[xyz0[k], np.zeros(3)]
                Pk = np.zeros((6, 6))
                Pk[:3, :3] = cov0[k] + floor * np.eye(3)
                Pk[3:, 3:] = vel_var * np.eye(3)
                current = {"idx": [k], "xf": [x.copy()], "Pf": [Pk.copy()], "xp": [x.copy()], "Pp": [Pk.copy()], "F": [np.eye(6)]}
                segments.append(current)
                reinit[k] = True
                if info is not None:
                    info['reinitialized'] = True
                missed = 0
            else:
                x, Pk = xp, Pp
                current["idx"].append(k)
                current["xf"].append(x.copy())
                current["Pf"].append(Pk.copy())
                current["xp"].append(x_pred)
                current["Pp"].append(P_pred)
                current["F"].append(F)
            last = k
        elif np.isfinite(xyz0[k]).all():
            x = np.r_[xyz0[k], np.zeros(3)]
            Pk = np.zeros((6, 6))
            Pk[:3, :3] = cov0[k] + floor * np.eye(3)
            Pk[3:, 3:] = vel_var * np.eye(3)
            current = {"idx": [k], "xf": [x.copy()], "Pf": [Pk.copy()], "xp": [x.copy()], "Pp": [Pk.copy()], "F": [np.eye(6)]}
            segments.append(current)
            last = k
            missed = 0
            if restart:
                reinit[k] = True
                accepted[k] = initializer_support
            if info is not None:
                info['initialized'] = not restart
                info['reinitialized'] = bool(restart)
                info['seed_views'] = initializer_support.copy()
        if info is not None:
            info['missed_after'] = missed
            info['accepted_views'] = accepted[k].copy()
            info['filtered_state'] = x.copy() if x is not None else np.full(6, np.nan)
            trace.append(info)
    for seg in segments:
        idx = seg["idx"]
        xs = [s.copy() for s in seg["xf"]]
        for n in range(len(idx) - 2, -1, -1):
            A = np.linalg.solve(seg["Pp"][n + 1], seg["F"][n + 1] @ seg["Pf"][n]).T
            xs[n] = seg["xf"][n] + A @ (xs[n + 1] - seg["xp"][n + 1])
        for n, k in enumerate(idx):
            filt[k] = seg["xf"][n][:3]
            smooth[k] = xs[n][:3]
    if trace is not None:
        for k in range(T):
            trace[k]['smoothed_position'] = smooth[k].copy()
    return filt, smooth, accepted, reinit

def fuse_pixels(camera, stage, unsealed, shoulder, accel, gate, restart_after_gap=False,
                diagnostics=None):
    """All target joints for one reconstruct-style stage dict."""
    P = projection_terms(camera)
    uv, weights, times = stage["uv"], stage["weights"], stage["times"]
    xyz0, cov0 = stage["xyz"], stage["cov"]
    T = len(uv)
    out_f = np.full((T, 133, 3), np.nan)
    out_s = out_f.copy()
    acc = np.zeros((T, 133, 3), bool)
    restarts = np.zeros((T, 133), bool)
    floor = (shoulder * 1e-6) ** 2
    for j in TARGET:
        initializer_views = stage['contributors'][:, j] if 'contributors' in stage else None
        f, s, a, r = ekf_joint(P, uv[:, :, j], weights[:, :, j], times, xyz0[:, j], cov0[:, j], shoulder,
                               accel, gate, 3, floor, restart_after_gap=restart_after_gap and j >= 91,
                               initializer_views=initializer_views)
        out_f[:, j], out_s[:, j], acc[:, j] = f, s, a
        restarts[:, j] = r
    if diagnostics is not None:
        diagnostics['reinitialized'] = restarts
    out_f[~unsealed] = np.nan
    out_s[~unsealed] = np.nan
    return out_f, out_s, acc
