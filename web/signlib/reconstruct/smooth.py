"""Timestamp-aware constant-velocity Kalman/RTS filtering without gap filling."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SmoothConfig:
    version: str = "rts-preservation-v1"
    acceleration_noise: tuple = (1., 3., 10.)
    max_missing_frames: int = 3
    max_median_increase_px: float = .5
    max_wrist_speed_change: float = .10
    max_event_shift_frames: int = 1
    initial_velocity_sigma_shoulders: float = 20.


def smooth_tracks(xyz, covariance, times, indices, shoulder, noise, config):
    """Smooth measured 2D or 3D positions; short holes allow internal prediction."""
    times, indices = np.asarray(times), np.asarray(indices)
    if (len(times) != len(xyz) or len(indices) != len(xyz) or not np.isfinite(times).all()
            or (np.diff(times) <= 0).any() or (np.diff(indices) <= 0).any()):
        raise ValueError("Expected monotonic reference indices and timestamps")
    if not np.isfinite(shoulder) or shoulder <= 0 or not np.isfinite(noise) or noise <= 0:
        raise ValueError("Expected positive shoulder scale and acceleration noise")
    out, uncertainty = xyz.copy(), covariance.copy()
    dims = xyz.shape[-1]
    identity = np.eye(dims)
    state_identity = np.eye(2 * dims)
    measurement_ok = np.isfinite(xyz).all(axis=-1) & np.isfinite(covariance).all(axis=(-1, -2))
    floor = (shoulder * 1e-6) ** 2
    velocity_variance = (config.initial_velocity_sigma_shoulders * shoulder) ** 2
    acceleration_variance = (noise * shoulder) ** 2
    for joint in range(xyz.shape[1]):
        observed = np.flatnonzero(measurement_ok[:, joint])
        cuts = np.flatnonzero(np.diff(indices[observed]) > config.max_missing_frames + 1) + 1
        for segment in np.split(observed, cuts):
            if len(segment) < 2:
                continue
            n = len(segment)
            states, predicted = np.zeros((n, 2 * dims)), np.zeros((n, 2 * dims))
            covs, prior_covs, transitions = np.zeros((3, n, 2 * dims, 2 * dims))
            first = segment[0]
            states[0, :dims] = xyz[first, joint]
            covs[0, :dims, :dims] = covariance[first, joint] + floor * identity
            covs[0, dims:, dims:] = velocity_variance * identity
            for k in range(1, n):
                frame = segment[k]
                dt = times[frame] - times[segment[k - 1]]
                F = state_identity.copy()
                F[:dims, dims:] = dt * identity
                Q = acceleration_variance * np.kron(np.array([[dt**4 / 4, dt**3 / 2], [dt**3 / 2, dt**2]]), identity)
                prediction = F @ states[k - 1]
                prior = F @ covs[k - 1] @ F.T + Q
                R = covariance[frame, joint] + floor * identity
                gain = np.linalg.solve(prior[:dims, :dims] + R, prior[:, :dims].T).T
                states[k] = prediction + gain @ (xyz[frame, joint] - prediction[:dims])
                update = state_identity.copy()
                update[:, :dims] -= gain
                covs[k] = update @ prior @ update.T + gain @ R @ gain.T
                predicted[k], prior_covs[k], transitions[k] = prediction, prior, F
            for k in range(n - 2, -1, -1):
                A = np.linalg.solve(prior_covs[k + 1], transitions[k + 1] @ covs[k]).T
                states[k] += A @ (states[k + 1] - predicted[k + 1])
                covs[k] += A @ (covs[k + 1] - prior_covs[k + 1]) @ A.T
            out[segment, joint] = states[:, :dims]
            positions = covs[:, :dims, :dims]
            values, vectors = np.linalg.eigh((positions + positions.transpose(0, 2, 1)) / 2)
            uncertainty[segment, joint] = (vectors * np.maximum(values, floor)[:, None]) @ vectors.transpose(0, 2, 1)
    return out, uncertainty


def derivatives(xyz, times, indices, order):
    """Differences at interval midpoints; gaps never enter motion statistics."""
    values, t = xyz.copy(), np.asarray(times)
    usable = np.isfinite(values).all(axis=-1)
    for degree in range(order):
        dt = np.diff(t)
        usable = usable[1:] & usable[:-1]
        if degree == 0:
            usable &= (np.diff(indices) == 1)[:, None]
        values = np.diff(values, axis=0) / dt[:, None, None]
        values[~usable] = np.nan
        t = (t[1:] + t[:-1]) / 2
    return values


def motion_summary(xyz, times, indices, shoulder):
    velocity = np.linalg.norm(derivatives(xyz[:, [9, 10, 91, 112]], times, indices, 1), axis=-1) / shoulder
    jerk = np.linalg.norm(derivatives(xyz, times, indices, 3), axis=-1) / shoulder
    finite = jerk[np.isfinite(jerk)]
    return {"wrist_speed_p95": {str(j): float(np.nanpercentile(velocity[:, i], 95)) if np.isfinite(velocity[:, i]).any() else None
                               for i, j in enumerate((9, 10, 91, 112))},
            "median_jerk": float(np.median(finite)) if len(finite) else None,
            "jerk_samples": len(finite)}


def event_locations(xyz, times, indices, events):
    """Observable phase proxies inside independently annotated windows."""
    locations = {}
    for event in events:
        lo, hi = event["window"]
        in_window = (indices >= lo) & (indices <= hi)
        points = xyz[:, event["joints"]]
        score = -points[..., 1].mean(axis=1)
        frames = indices
        if event["kind"] == "closest":
            score = -np.linalg.norm(points[:, 0] - points[:, 1], axis=-1)
        elif event["kind"] == "downward_peak":
            score = -np.diff(score) / np.diff(times)
            in_window = in_window[1:] & in_window[:-1] & (np.diff(indices) == 1)
            frames = indices[1:]
        elif event["kind"] != "highest":
            raise ValueError("Unknown event proxy")
        valid = in_window & np.isfinite(score)
        locations[event["name"]] = {"frame": int(frames[valid][np.argmax(score[valid])]) if valid.sum() >= 2 else None,
                                    "supported_samples": int(valid.sum())}
    return locations


def preservation(before_errors, after_errors, before_motion, after_motion, before_events, after_events,
                 new_invalid, config):
    reasons, pixel_deltas, speed_changes, shifts = [], {}, {}, {}
    for key, before in before_errors.items():
        after = after_errors[key]
        pixel_deltas[key] = None if before is None or after is None else after - before
    if not pixel_deltas or any(v is None or v > config.max_median_increase_px for v in pixel_deltas.values()):
        reasons.append("REPROJECTION_PRESERVATION_FAILED")
    for key, before in before_motion["wrist_speed_p95"].items():
        after = after_motion["wrist_speed_p95"][key]
        speed_changes[key] = None if before is None or after is None else abs(after - before) / max(before, 1e-8)
    if any(v is None or v > config.max_wrist_speed_change for v in speed_changes.values()):
        reasons.append("WRIST_SPEED_PRESERVATION_FAILED")
    for key, before in before_events.items():
        after = after_events[key]
        shifts[key] = None if before["frame"] is None or after["frame"] is None else abs(after["frame"] - before["frame"])
    if not shifts or any(v is None or v > config.max_event_shift_frames for v in shifts.values()):
        reasons.append("EVENT_PRESERVATION_FAILED")
    if new_invalid:
        reasons.append("NEW_INVALID_GEOMETRY")
    before, after = before_motion["median_jerk"], after_motion["median_jerk"]
    if before is None or after is None or after >= before:
        reasons.append("NO_JERK_REDUCTION")
    return {"passes": not reasons, "reasons": reasons, "reprojection_median_changes_px": pixel_deltas,
            "wrist_speed_relative_changes": speed_changes, "event_shifts_frames": shifts,
            "new_invalid_points": int(new_invalid)}
