"""Multi-view sampling on source clocks, observation weights, camera stage and triangulation."""
import cv2
import numpy as np

from .calibrate import CalibrationConfig, calibrate
from .cameras import CameraConfig, JOINTS, VIEWS, initialize_cameras, prepare_observations
from .triangulate import TriangulationConfig, full_reconstruction, usable_weights

CAMERA = CameraConfig()
CALIBRATION = CalibrationConfig()
TRIANGULATION = TriangulationConfig()


def sample_track(track, query, fit_only=False, development=False):
    """Sample a source's relative clock, preserving both native bracket identities."""
    time, uv, score = track
    native = np.arange(len(time))
    allowed = np.ones(len(native), bool) if development else (native % 5 < 3 if fit_only else native % 5 != 4)
    source = native[allowed]
    clock = time[source] - time[0]
    query = np.round(query, 9)
    clock = np.round(clock, 9)
    slot = np.searchsorted(clock, query)
    hi = np.clip(slot, 0, len(clock) - 1)
    lo = np.where(clock[hi] == query, hi, np.clip(slot - 1, 0, len(clock) - 1))
    a, b = source[lo], source[hi]
    max_gap = (1.5 if fit_only else 2.5) * np.median(np.diff(time))
    valid = (clock[lo] <= query) & (query <= clock[hi]) & (clock[hi] - clock[lo] <= max_gap)
    if fit_only and not development:
        valid &= b - a <= 1
    ratio = np.divide(query - clock[lo], clock[hi] - clock[lo], out=np.zeros_like(query), where=hi != lo)
    coords = (1 - ratio[:, None, None]) * uv[a] + ratio[:, None, None] * uv[b]
    brackets = np.column_stack((a, b))
    return (np.where(valid[:, None, None], coords, np.nan),
            np.where(valid[:, None], np.minimum(score[a], score[b]), 0),
            valid if development else valid & (a % 5 < 3) & (b % 5 < 3),
            np.where(valid[:, None], brackets, -1),
            np.where(valid[:, None], time[brackets], np.nan),
            np.where(valid, ratio, np.nan))


def align(tracks, indices, offsets, anchor, fit_only=False, development=False):
    clock = tracks[anchor][0]
    seconds = clock[indices] - clock[0]
    samples = [sample_track(track, seconds + lag - offsets[anchor], fit_only, development)
               for track, lag in zip(tracks, offsets, strict=True)]
    return tuple(np.stack(field, axis=1) for field in zip(*samples, strict=True))


def pose_weights(sample, dimensions, scales):
    uv, score = sample[:2]
    return usable_weights(uv, score, dimensions, scales, np.ones(uv.shape[:2], dtype=bool), TRIANGULATION)


def camera_stage(data):
    fit = data["masks"]["fit"]
    shoulder_counts = (data["weights"][fit, :, :2] > 0).all(axis=-1).sum(axis=0)
    info = {"matched_fit_frames": int(fit.sum()),
            "matched_validation_frames": int(data["masks"]["validation"].sum()),
            "fitting_shoulder_pairs_by_view": dict(zip(VIEWS, shoulder_counts.tolist()))}
    if not shoulder_counts.all():
        info.update(status="MISSING_FIT_VIEW_SUPPORT", candidate_count=0, retained_count=0)
        return None, info
    try:
        starts, search = initialize_cameras(data, CAMERA)
    except (ValueError, np.linalg.LinAlgError, cv2.error) as exc:
        info.update(status="CAMERA_INITIALIZATION_FAILED", error=str(exc),
                    candidate_count=0, retained_count=0)
        return None, info
    info.update({key: search[key] for key in ("status", "candidate_count", "retained_count")})
    if not starts:
        return None, info
    refinement = calibrate(data, starts, CALIBRATION)
    info["families"] = {name: {key: family[key] for key in
                             ("stable", "feasible_starts", "stability_reasons", "qualifies")}
                        for name, family in refinement["families"].items()}
    selected = refinement["selected"]
    info["selected_stable_refinement"] = selected is not None
    info["refinement_model"] = refinement["selected_model"]
    if selected is None:
        feasible = [r for r in refinement["families"]["fixed"]["results"] if not r["reasons"]]
        selected = min(feasible, key=lambda r: (r["solver"]["final_cost"], r["id"])) if feasible else starts[0]
        info["fallback"] = "fit-ranked fixed refinement" if feasible else "fit-ranked initializer"
    info["camera_id"] = selected["id"]
    return {key: selected[key] for key in ("K", "R", "t")}, info


def reconstruct(camera, uv, weights):
    output = full_reconstruction(uv, weights, [camera], TRIANGULATION)
    return {key: output[key][0] for key in ("xyz", "valid", "contributors", "covariance")}
