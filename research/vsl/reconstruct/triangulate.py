"""Stage 4: fixed-camera, unsmoothed whole-body triangulation and diagnostics.

Point validity is a local geometry filter, never clip/body/hand acceptance.
Uncertainty is conditional on fixed cameras and independent pixel noise;
it excludes calibration, synchronization, occlusion and pose-model bias.
"""
from dataclasses import asdict, dataclass
from itertools import combinations

import numpy as np

from .cameras import VIEWS, error_summary, project, triangulate

BODY = np.array([0, *range(5, 13)])
LEFT = np.arange(91, 112)
RIGHT = np.arange(112, 133)
TARGET = np.r_[BODY, LEFT, RIGHT]
GROUPS = {"body": BODY, "arms": np.arange(5, 11), "auxiliary_nose_hips": np.array([0, 11, 12]),
          "left_hand": LEFT, "right_hand": RIGHT}
HYPOTHESES = ((0, 1, 2), (0, 1), (0, 2), (1, 2))
REASONS = {0: "VALID", 1: "UNUSED_JOINT", 2: "INSUFFICIENT_VIEWS", 3: "NONFINITE_DLT",
           4: "NEGATIVE_DEPTH", 5: "LOW_RAY_ANGLE", 6: "ILL_CONDITIONED", 7: "INCONSISTENT_PROJECTION"}


@dataclass(frozen=True)
class TriangulationConfig:
    version: str = "triangulation-v1"
    score_cutoff: float = .25
    body_reprojection_limit_pixels: float = 20.
    hand_reprojection_limit_pixels: float = 25.
    min_ray_angle_degrees: float = 1.
    max_normal_condition: float = 1e6
    pixel_sigma: float = 2.
    min_depth: float = 1e-8

    def to_dict(self):
        return asdict(self)


def usable_weights(uv, scores, dimensions, scaling, mapping_valid, config):
    """Use stage-3 fit-only normalization; neither fingers nor test data refit it."""
    if uv.ndim != 4 or uv.shape[1:] != (3, 133, 2) or scores.shape != uv.shape[:-1]:
        raise ValueError("Expected full RTMW [T,3,133,2] pixels and matching scores")
    scales = np.asarray(scaling, dtype=float)
    if scales.shape != (3,) or not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("Invalid frozen score scales")
    weights = np.clip(np.nan_to_num(scores, nan=0., posinf=0., neginf=0.) / scales[None, :, None], 0, 1)
    valid = np.isfinite(uv).all(-1) & (weights >= config.score_cutoff) & mapping_valid[..., None]
    valid &= (uv[..., 0] >= 0) & (uv[..., 1] >= 0)
    valid &= (uv[..., 0] < dimensions[None, :, None, 0]) & (uv[..., 1] < dimensions[None, :, None, 1])
    valid[:, :, np.setdiff1d(np.arange(133), TARGET)] = False
    return np.where(valid, weights, 0)


def geometry(K, R, t, uv, contributors, xyz, config):
    """Ray-angle checks and first-order covariance in front-left baseline units."""
    rays = np.einsum("vij,nvj->nvi", np.linalg.inv(K), np.concatenate([np.nan_to_num(uv), np.ones((*uv.shape[:2], 1))], axis=-1))
    rays = np.einsum("vji,nvj->nvi", R, rays)
    rays /= np.maximum(np.linalg.norm(rays, axis=-1, keepdims=True), 1e-12)
    angles = []
    for a, b in combinations(range(3), 2):
        cosine = np.clip(abs(np.sum(rays[:, a] * rays[:, b], axis=-1)), 0, 1)
        angles.append(np.where((contributors[:, a] > 0) & (contributors[:, b] > 0), np.rad2deg(np.arccos(cosine)), np.nan))
    angles = np.stack(angles, axis=1)
    maximum = np.max(np.where(np.isfinite(angles), angles, 0), axis=1)
    minimum = np.min(np.where(np.isfinite(angles), angles, np.inf), axis=1)
    P = K @ np.concatenate([R, t[..., None]], axis=2)
    homogeneous = np.einsum("vij,nj->nvi", P, np.column_stack([np.nan_to_num(xyz), np.ones(len(xyz))]))
    denominator = np.where(abs(homogeneous[..., 2]) > 1e-12, homogeneous[..., 2], 1e-12)
    J = (P[None, :, :2, :3] * denominator[..., None, None]
         - homogeneous[..., :2, None] * P[None, :, None, 2, :3]) / denominator[..., None, None] ** 2
    precision = np.einsum("nvai,nvaj,nv->nij", J, J, contributors / config.pixel_sigma ** 2)
    values, vectors = np.linalg.eigh(precision)
    finite = np.isfinite(xyz).all(-1) & (values[:, 0] > 1e-12)
    condition = np.divide(values[:, -1], values[:, 0], out=np.full(len(xyz), np.inf), where=finite)
    reciprocal = np.divide(1., values, out=np.zeros_like(values), where=values > 1e-12)
    covariance = np.einsum("nik,nk,njk->nij", vectors, reciprocal, vectors)
    predicted, _ = project(K, R, t, xyz)
    error2 = np.sum((predicted - uv) ** 2, axis=-1)
    chi2 = np.sum(np.where(contributors > 0, np.nan_to_num(error2) * contributors / config.pixel_sigma ** 2, 0), axis=1)
    inflation = np.maximum(1., chi2 / np.maximum(2 * (contributors > 0).sum(axis=1) - 3, 1))
    covariance *= inflation[:, None, None]
    covariance[~finite] = np.nan
    std_max = np.sqrt(np.maximum(np.linalg.eigvalsh(np.nan_to_num(covariance))[:, -1], 0))
    std_max[~finite] = np.nan
    return maximum, minimum, condition, covariance, std_max


def reconstruct_points(K, R, t, uv, weights, limits, config):
    """Compare all three-view/pair hypotheses using fixed, per-point rules.

    Rank by consensus count, then truncated reliability-weighted error over all
    usable views; ties retain the three-view hypothesis. No cross-frame tuning.
    """
    count = len(uv)
    observed = (weights > 0) & np.isfinite(uv).all(-1)
    weights = np.where(observed, weights, 0)
    hypotheses = []
    for subset in HYPOTHESES:
        w = weights.copy()
        w[:, np.setdiff1d(np.arange(3), subset)] = 0
        X = triangulate(K, R, t, uv, w)
        predicted, depth = project(K, R, t, X)
        error = np.linalg.norm(predicted - uv, axis=-1)
        maximum, minimum, condition, covariance, std_max = geometry(K, R, t, uv, w, X, config)
        reason = np.zeros(count, dtype=np.uint8)
        reason[(w > 0).sum(axis=1) < 2] = 2
        reason[(reason == 0) & ~np.isfinite(X).all(-1)] = 3
        reason[(reason == 0) & ~((depth > config.min_depth) | ~observed).all(axis=1)] = 4
        reason[(reason == 0) & (maximum < config.min_ray_angle_degrees)] = 5
        reason[(reason == 0) & (~np.isfinite(condition) | (condition > config.max_normal_condition))] = 6
        inlier = observed & (error <= limits[:, None])
        reason[(reason == 0) & ((inlier & (w > 0)).sum(axis=1) < (w > 0).sum(axis=1))] = 7
        robust = np.minimum(np.nan_to_num(error, nan=1e6), limits[:, None]) ** 2
        cost = np.sum(weights * robust, axis=1) / np.maximum(weights.sum(axis=1), 1e-12)
        hypotheses.append({"xyz": X, "weights": w, "inliers": inlier, "error": error,
                           "ray_angle": maximum, "min_ray_angle": minimum, "condition": condition,
                           "covariance": covariance, "std_max": std_max,
                           "reason": reason, "consensus": inlier.sum(axis=1), "cost": cost})
    selected = np.full(count, -1, dtype=np.int8)
    consensus = np.full(count, -1)
    cost = np.full(count, np.inf)
    for index, hypothesis in enumerate(hypotheses):
        good = hypothesis["reason"] == 0
        better = good & ((hypothesis["consensus"] > consensus)
                         | ((hypothesis["consensus"] == consensus) & (hypothesis["cost"] < cost - 1e-10)))
        selected[better], consensus[better], cost[better] = index, hypothesis["consensus"][better], hypothesis["cost"][better]
    valid = selected >= 0
    # Furthest reached filter records why no hypothesis survived.
    reasons = np.stack([h["reason"] for h in hypotheses], axis=1)
    reason = reasons.max(axis=1)
    reason[valid] = 0
    result = {"valid": valid, "selected_hypothesis": selected, "reason_code": reason,
              "hypothesis_reason_code": reasons}
    shapes = {"xyz": (3,), "weights": (3,), "inliers": (3,), "error": (3,),
              "ray_angle": (), "min_ray_angle": (), "condition": (), "covariance": (3, 3), "std_max": ()}
    for key, shape in shapes.items():
        result[key] = np.full((count, *shape), np.nan) if key not in ("weights", "inliers") else np.zeros((count, *shape))
        for index, hypothesis in enumerate(hypotheses):
            match = selected == index
            result[key][match] = hypothesis[key][match]
    result["error"][~observed] = np.nan
    result["contributors"] = result.pop("weights") > 0
    result["inliers"] = result["inliers"].astype(bool)
    return result


def full_reconstruction(uv, weights, cameras, config):
    """All frames inferred, including sealed final-test frames; no camera changes."""
    frames = len(uv)
    observations = uv[:, :, TARGET].transpose(0, 2, 1, 3).reshape(-1, 3, 2)
    reliability = weights[:, :, TARGET].transpose(0, 2, 1).reshape(-1, 3)
    limit = np.tile(np.where(TARGET >= 91, config.hand_reprojection_limit_pixels,
                            config.body_reprojection_limit_pixels), frames)
    outputs = []
    for camera in cameras:
        result = reconstruct_points(camera["K"], camera["R"], camera["t"], observations, reliability, limit, config)
        fields = {}
        for key, value in result.items():
            shape = (frames, 133, *value.shape[1:])
            if key in ("reason_code", "hypothesis_reason_code"):
                full = np.full(shape, 1, dtype=np.uint8)
            elif key == "selected_hypothesis":
                full = np.full(shape, -1, dtype=np.int8)
            elif value.dtype == bool:
                full = np.zeros(shape, dtype=bool)
            else:
                full = np.full(shape, np.nan)
            full[:, TARGET] = value.reshape(frames, len(TARGET), *value.shape[1:])
            fields[key] = full
        outputs.append(fields)
    return {key: np.stack([item[key] for item in outputs]) for key in outputs[0]}


def group_metrics(output, weights, frame_mask):
    result = {}
    for name, joints in GROUPS.items():
        valid = output["valid"][frame_mask][:, joints]
        usable = weights[frame_mask][:, :, joints].transpose(0, 2, 1) > 0
        supported = usable.sum(axis=-1) >= 2
        error = output["error"][frame_mask][:, joints]
        contributors = output["contributors"][frame_mask][:, joints]
        reasons = output["reason_code"][frame_mask][:, joints]
        result[name] = {
            "joint_observations": int(valid.size), "two_view_supported": int(supported.sum()),
            "valid_raw_3d": int(valid.sum()), "coverage": float(valid.mean()) if valid.size else None,
            "coverage_of_supported": float(valid.sum() / supported.sum()) if supported.any() else None,
            "contributing_reprojection": error_summary(error[contributors]),
            "all_usable_reprojection": error_summary(error[usable]),
            "ray_angle_median_degrees": float(np.nanmedian(output["ray_angle"][frame_mask][:, joints])) if valid.any() else None,
            "std_max_median_baseline_units": float(np.nanmedian(output["std_max"][frame_mask][:, joints])) if valid.any() else None,
            "rejection_counts": {label: int((reasons == code).sum()) for code, label in REASONS.items() if code > 1}}
    return result


def validation_probes(uv, weights, cameras, reference_indices, config):
    """Held-out image coordinates cannot affect pair reconstruction or filtering."""
    mask = np.asarray(reference_indices) % 5 == 3
    observations = uv[mask][:, :, TARGET].transpose(0, 2, 1, 3).reshape(-1, 3, 2)
    reliability = weights[mask][:, :, TARGET].transpose(0, 2, 1).reshape(-1, 3)
    limits = np.tile(np.where(TARGET >= 91, config.hand_reprojection_limit_pixels,
                             config.body_reprojection_limit_pixels), int(mask.sum()))
    reports = []
    for camera in cameras:
        report = {}
        for heldout, view in enumerate(VIEWS):
            pair_weights = reliability.copy()
            pair_weights[:, heldout] = 0
            pair = reconstruct_points(camera["K"], camera["R"], camera["t"], observations, pair_weights, limits, config)
            prediction, depth = project(camera["K"], camera["R"], camera["t"], pair["xyz"])
            errors = np.linalg.norm(prediction[:, heldout] - observations[:, heldout], axis=1)
            evaluated = pair["valid"] & (reliability[:, heldout] > 0)
            report[view] = {}
            for name, joints in GROUPS.items():
                group = np.tile(np.isin(TARGET, joints), int(mask.sum()))
                selected = evaluated & group
                report[view][name] = {
                    **error_summary(errors[selected]), "possible_points": int(group.sum()),
                    "pair_valid_points": int((pair["valid"] & group).sum()),
                    "positive_heldout_depth_fraction": float((depth[selected, heldout] > 0).mean()) if selected.any() else None}
        reports.append(report)
    return reports
