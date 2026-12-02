"""Stage 3: fit-only camera seeds and diagnostic body initialization.

World-to-camera convention is Xc = R @ X + t. Front is the world gauge;
only the front-left baseline is normalized. No timing changes, bundle
adjustment, hand fitting, or camera acceptance happen in this module.
"""
from dataclasses import asdict, dataclass
from itertools import product

import cv2
import numpy as np
from scipy.optimize import least_squares

JOINTS = np.arange(5, 11)
VIEWS = ("front", "left", "right")


@dataclass(frozen=True)
class CameraConfig:
    version: str = "camera-init-v1"
    focal_factors: tuple = (1.0, 1.5, 2.0)
    yaw_degrees: tuple = (-60., -45., -30., 30., 45., 60.)
    retained_starts: int = 6
    score_cutoff: float = .25
    min_shoulder_pixels: float = 10.
    min_spatial_radius_shoulder_units: float = .15
    min_image_rank_ratio: float = .02
    min_fit_frames: int = 30
    min_validation_frames: int = 8
    min_test_frames: int = 8
    ransac_pixels: float = 3.
    ransac_probability: float = .999
    ransac_iterations: int = 2000
    min_essential_inliers: int = 20
    min_essential_inlier_fraction: float = .5
    epipolar_polish_max_evaluations: int = 100
    noise_pixels: float = 2.
    invalid_penalty_pixels: float = 200.
    distinct_rotation_degrees: float = 3.
    distinct_center_distance: float = .1
    distinct_log_focal: float = .1
    seed: int = 20261029

    def to_dict(self):
        return asdict(self)


def intrinsics(dimensions, factors):
    matrices = np.repeat(np.eye(3)[None], 3, axis=0)
    for v, ((width, height), factor) in enumerate(zip(dimensions, factors)):
        matrices[v, 0, 0] = matrices[v, 1, 1] = factor * width
        matrices[v, :2, 2] = (width / 2, height / 2)
    return matrices


def centers(rotations, translations):
    return -np.einsum("vji,vj->vi", rotations, translations)


def project(K, R, t, xyz):
    camera = np.einsum("vij,nj->nvi", R, xyz) + t[None]
    homogeneous = np.einsum("vij,nvj->nvi", K, camera)
    depth = camera[..., 2]
    denominator = np.where(abs(homogeneous[..., 2]) > 1e-12, homogeneous[..., 2], np.nan)
    return homogeneous[..., :2] / denominator[..., None], depth


def triangulate(K, R, t, uv, weight):
    """Weighted DLT for N points observed in V cameras, preserving missingness."""
    if len(uv) == 0:
        return np.empty((0, 3))
    valid = np.isfinite(uv).all(-1) & np.isfinite(weight) & (weight > 0)
    observations = np.nan_to_num(uv, nan=0., posinf=0., neginf=0.)
    extrinsic = np.concatenate([R, t[..., None]], axis=2)
    P = K @ extrinsic
    rows = observations[..., None] * P[None, :, None, 2] - P[None, :, :2]
    rows *= np.sqrt(np.where(valid, weight, 0))[..., None, None]
    rows = rows.reshape(len(uv), -1, 4)
    xyz = np.full((len(uv), 3), np.nan)
    usable = valid.sum(axis=1) >= 2
    if usable.any():
        _, _, vt = np.linalg.svd(rows[usable], full_matrices=False)
        homogeneous = vt[:, -1]
        finite = abs(homogeneous[:, 3]) > 1e-10
        selected = np.flatnonzero(usable)[finite]
        xyz[selected] = homogeneous[finite, :3] / homogeneous[finite, 3, None]
    return xyz


def prepare_observations(uv, score, dimensions, reference_indices, config):
    """Freeze score scaling on fitting frames; assess spatial support per frame.

    Informative here means all six joints have >=2 usable views, and >=2
    images show noncollapsed, noncollinear six-joint configurations. Static
    holds can qualify; temporal/3D identifiability remains a separate concern.
    This definition does not claim that G2 alone establishes calibration.
    """
    uv = np.asarray(uv, dtype=float)
    score = np.asarray(score, dtype=float)
    indices = np.asarray(reference_indices)
    dimensions = np.asarray(dimensions, dtype=float)
    n = len(indices)
    if uv.shape != (n, 3, 6, 2) or score.shape != (n, 3, 6) or dimensions.shape != (3, 2):
        raise ValueError("Expected [T,3,6,2] observations and [T,3,6] scores")
    if n < 2 or not np.issubdtype(indices.dtype, np.integer) or np.any(np.diff(indices) <= 0):
        raise ValueError("Reference indices must be increasing integers")
    if not np.isfinite(dimensions).all() or np.any(dimensions <= 0):
        raise ValueError("Invalid image dimensions")
    split = np.where(indices % 5 < 3, 0, np.where(indices % 5 == 3, 1, 2))
    if not np.any(split == 0):
        raise ValueError("No fitting frames")
    scaling = []
    weights = np.zeros_like(score)
    for view in range(3):
        values = score[split == 0, view]
        finite = values[np.isfinite(values) & (values > 0)]
        scale = max(float(np.percentile(finite, 95)) if len(finite) else 1., 1e-6)
        scaling.append(scale)
        weights[:, view] = np.clip(np.nan_to_num(score[:, view], nan=0., posinf=0., neginf=0.) / scale, 0, 1)
    valid = np.isfinite(uv).all(-1) & (weights >= config.score_cutoff)
    valid &= (uv[..., 0] >= 0) & (uv[..., 1] >= 0)
    valid &= (uv[..., 0] < dimensions[None, :, None, 0]) & (uv[..., 1] < dimensions[None, :, None, 1])
    weights = np.where(valid, weights, 0)
    spatial = np.zeros((n, 3), dtype=bool)
    for frame in range(n):
        for view in range(3):
            if not valid[frame, view].all():
                continue
            points = uv[frame, view]
            shoulder = np.linalg.norm(points[0] - points[1])
            centered = points - points.mean(axis=0)
            singular = np.linalg.svd(centered, compute_uv=False)
            radius = np.sqrt(np.mean(np.sum(centered ** 2, axis=1)))
            spatial[frame, view] = (
                shoulder >= config.min_shoulder_pixels
                and radius / shoulder >= config.min_spatial_radius_shoulder_units
                and singular[1] / max(singular[0], 1e-12) >= config.min_image_rank_ratio)
    informative = (valid.sum(axis=1) >= 2).all(axis=1) & (spatial.sum(axis=1) >= 2)
    masks = {name: (split == code) & informative for name, code in (("fit", 0), ("validation", 1), ("test", 2))}
    counts = {name: int(mask.sum()) for name, mask in masks.items()}
    minimums = {"fit": config.min_fit_frames, "validation": config.min_validation_frames, "test": config.min_test_frames}
    support = {name: (valid[mask].sum(axis=1) >= 2).sum(axis=0).tolist() for name, mask in masks.items()}
    return {"uv": uv, "weights": weights, "dimensions": dimensions,
            "reference_indices": indices, "split": split, "informative": informative,
            "spatial_support": spatial, "masks": masks,
            "report": {"counts": counts, "required_counts": minimums,
                       "raw_split_counts": {name: int((split == i).sum()) for i, name in enumerate(("fit", "validation", "test"))},
                       "two_view_joint_support_counts": support,
                       "score95_fit_only": scaling,
                       "G2_passed": all(counts[name] >= minimums[name] for name in minimums)}}


def flatten(data, mask):
    # Keep consistent point ordering: frame, then anatomical joint.
    return (data["uv"][mask].transpose(0, 2, 1, 3).reshape(-1, 3, 2),
            data["weights"][mask].transpose(0, 2, 1).reshape(-1, 3))


def rotation_y(angle):
    angle = np.deg2rad(angle)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def arc_seed(K, yaw_left, yaw_right, fit_uv):
    """Arc is only a seed. Align projected shoulder midpoint to fit-only means."""
    R = np.stack([np.eye(3), rotation_y(yaw_left), rotation_y(yaw_right)])
    depth = 1 / (2 * np.sin(np.deg2rad(abs(yaw_left)) / 2))
    shoulder_midpoints = fit_uv[:, :, :2].mean(axis=2)
    midpoint = np.nanmedian(shoulder_midpoints, axis=0)
    ray = np.linalg.solve(K[0], np.r_[midpoint[0], 1.])
    subject = ray * depth
    t = np.zeros((3, 3))
    for v, yaw in ((1, yaw_left), (2, yaw_right)):
        center = subject - rotation_y(-yaw) @ subject
        t[v] = -R[v] @ center
        projected_depth = (R[v] @ subject + t[v])[2]
        target_ray = np.linalg.solve(K[v], np.r_[midpoint[v], 1.])
        t[v, :2] = target_ray[:2] * projected_depth - (R[v] @ subject)[:2]
    baseline = np.linalg.norm(t[1])
    if baseline < 1e-8:
        raise ValueError("Degenerate left baseline")
    return R, t / baseline


def pair_pose(K, uv, weights, other, config):
    valid = (weights[:, 0] > 0) & (weights[:, other] > 0)
    if valid.sum() < config.min_essential_inliers:
        return None
    a, b = uv[valid, 0], uv[valid, other]
    a_norm = (a - K[0, :2, 2]) / K[0, (0, 1), (0, 1)]
    b_norm = (b - K[other, :2, 2]) / K[other, (0, 1), (0, 1)]
    cv2.setRNGSeed(config.seed + other)
    E, inliers = cv2.findEssentialMat(
        a_norm, b_norm, np.eye(3), method=cv2.RANSAC,
        prob=config.ransac_probability,
        threshold=config.ransac_pixels / min(K[0, 0, 0], K[other, 0, 0]),
        maxIters=config.ransac_iterations)
    if E is None or inliers is None:
        return None
    best = None
    for essential in E.reshape(-1, 3, 3):
        count, R, t, mask = cv2.recoverPose(essential, a_norm, b_norm, np.eye(3), mask=inliers.copy())
        if best is None or count > best[0]:
            best = count, R, t.ravel(), mask.ravel() > 0
    count, R, t, mask = best
    if count < max(config.min_essential_inliers, config.min_essential_inlier_fraction * valid.sum()):
        return None
    # RANSAC's minimal five-point hypothesis can be noisy even with correct
    # inliers. Refit its essential pose against those same fitting inliers,
    # using robust pixel Sampson residuals. This is pairwise epipolar fitting,
    # not the later three-view body/camera bundle adjustment.
    a_h = np.column_stack([a[mask], np.ones(mask.sum())])
    b_h = np.column_stack([b[mask], np.ones(mask.sum())])
    inv_a, inv_b = np.linalg.inv(K[0]), np.linalg.inv(K[other])
    reliability = np.sqrt(weights[valid, 0][mask] * weights[valid, other][mask])

    def unpack(params):
        rotation = cv2.Rodrigues(params[:3])[0]
        azimuth, elevation = params[3:]
        direction = np.array([np.cos(elevation) * np.cos(azimuth), np.sin(elevation),
                              np.cos(elevation) * np.sin(azimuth)])
        tx, ty, tz = direction
        skew = np.array([[0, -tz, ty], [tz, 0, -tx], [-ty, tx, 0]])
        return rotation, direction, skew @ rotation

    def residual(params):
        _, _, essential = unpack(params)
        F = inv_b.T @ essential @ inv_a
        line_b, line_a = a_h @ F.T, b_h @ F
        numerator = np.sum(b_h * line_b, axis=1)
        denominator = np.sqrt(np.sum(line_b[:, :2] ** 2 + line_a[:, :2] ** 2, axis=1))
        return numerator / np.maximum(denominator, 1e-12) * np.sqrt(reliability)

    params = np.r_[cv2.Rodrigues(R)[0].ravel(), np.arctan2(t[2], t[0]), np.arcsin(np.clip(t[1], -1, 1))]
    polish = least_squares(residual, params, method="trf", loss="soft_l1", f_scale=config.noise_pixels,
                           max_nfev=config.epipolar_polish_max_evaluations)
    _, _, essential = unpack(polish.x)
    refined_count, refined_R, refined_t, refined_mask = cv2.recoverPose(
        essential, a_norm, b_norm, np.eye(3), mask=inliers.copy())
    if refined_count >= max(config.min_essential_inliers, config.min_essential_inlier_fraction * valid.sum()):
        count, R, t, mask = refined_count, refined_R, refined_t.ravel(), refined_mask.ravel() > 0
    # Homography dominance is evidence of possible planar/pure-rotation ambiguity,
    # never an automatic claim that a recovered essential pose is trustworthy.
    cv2.setRNGSeed(config.seed + other)
    _, hmask = cv2.findHomography(a, b, cv2.RANSAC, config.ransac_pixels,
                                maxIters=config.ransac_iterations, confidence=config.ransac_probability)
    support = np.zeros(len(uv), dtype=bool)
    support[np.flatnonzero(valid)] = mask
    return {"R": R, "t": t, "support": support,
            "inliers": int(count), "pairs": int(valid.sum()),
            "homography_inlier_fraction": float(hmask.mean()) if hmask is not None else None}


def essential_seed(K, uv, weights, config, pairs=None):
    pair_left, pair_right = pairs if pairs is not None else (pair_pose(K, uv, weights, 1, config), pair_pose(K, uv, weights, 2, config))
    if pair_left is None or pair_right is None:
        return None
    R = np.stack([np.eye(3), pair_left["R"], pair_right["R"]])
    t = np.stack([np.zeros(3), pair_left["t"], pair_right["t"]])
    left_weights = weights.copy()
    left_weights[:, 2] = 0
    X = triangulate(K, R, t, uv, left_weights)
    usable = pair_left["support"] & pair_right["support"] & np.isfinite(X).all(-1)
    if usable.sum() < config.min_essential_inliers:
        return None
    right_ray = np.column_stack([(uv[usable, 2] - K[2, :2, 2]) / K[2, (0, 1), (0, 1)], np.ones(usable.sum())])
    Y = X[usable] @ R[2].T
    A = np.cross(right_ray, t[2])
    B = -np.cross(right_ray, Y)
    denominator = np.sum(A * A, axis=1)
    ratio = np.divide(np.sum(A * B, axis=1), denominator, out=np.full(len(A), np.nan), where=denominator > 1e-10)
    ratio = ratio[np.isfinite(ratio)]
    if len(ratio) < config.min_essential_inliers:
        return None
    scale = float(np.median(ratio))
    if not .05 < scale < 20:
        return None
    t[2] *= scale  # Crucial: do not normalize the right baseline independently.
    return R, t, {"relative_right_baseline": scale, "scale_support_points": len(ratio),
                  "left_inliers": pair_left["inliers"], "right_inliers": pair_right["inliers"],
                  "left_homography_fraction": pair_left["homography_inlier_fraction"],
                  "right_homography_fraction": pair_right["homography_inlier_fraction"]}


def error_summary(error):
    values = np.asarray(error)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"count": 0, "median_px": None, "p95_px": None}
    return {"count": len(values), "median_px": float(np.median(values)), "p95_px": float(np.percentile(values, 95))}


def score_candidate(K, R, t, uv, weights, config):
    X = triangulate(K, R, t, uv, weights)
    predicted, depth = project(K, R, t, X)
    observed = weights > 0
    finite = np.isfinite(X).all(-1)
    positive_point = finite & ((depth > 1e-8) | ~observed).all(axis=1)
    error = np.linalg.norm(predicted - uv, axis=2)
    errors = error[observed & finite[:, None]]
    # Missing/negative geometry cannot improve ranking by dropping observations.
    residual = np.where(np.isfinite(error), error, config.invalid_penalty_pixels)
    robust = 2 * config.noise_pixels * (np.sqrt(1 + (residual / config.noise_pixels) ** 2) - 1)
    cost = float(np.sum(np.where(observed, weights * robust, 0)) / max(weights.sum(), 1e-12))
    positive_fraction = float(positive_point.mean()) if len(X) else 0.
    cost += config.invalid_penalty_pixels * (1 - positive_fraction)
    metrics = {"rank_cost": cost, **error_summary(errors),
               "positive_depth_point_fraction": positive_fraction,
               "finite_point_fraction": float(finite.mean()) if len(X) else 0.,
               "per_view": {view: error_summary(error[observed[:, v] & finite, v]) for v, view in enumerate(VIEWS)}}
    return metrics, X


def rotation_difference(a, b):
    value = (np.trace(a @ b.T) - 1) / 2
    return float(np.rad2deg(np.arccos(np.clip(value, -1, 1))))


def distinct(first, second, config):
    rotation = max(rotation_difference(first["R"][v], second["R"][v]) for v in (1, 2))
    center_delta = np.max(np.linalg.norm(centers(first["R"], first["t"]) - centers(second["R"], second["t"]), axis=1))
    focal_delta = np.max(abs(np.log(first["K"][:, 0, 0] / second["K"][:, 0, 0])))
    return rotation >= config.distinct_rotation_degrees or center_delta >= config.distinct_center_distance or focal_delta >= config.distinct_log_focal


def third_view_probe(candidate, uv, weights):
    """Validation-only two-view triangulation predicts an unused third view."""
    result = {}
    for held_out, name in enumerate(VIEWS):
        pair_weights = weights.copy()
        pair_weights[:, held_out] = 0
        X = triangulate(candidate["K"], candidate["R"], candidate["t"], uv, pair_weights)
        prediction, depth = project(candidate["K"], candidate["R"], candidate["t"], X)
        valid = np.isfinite(X).all(-1) & (weights[:, held_out] > 0)
        positive = valid & (depth > 1e-8).all(-1)
        error = np.linalg.norm(prediction[:, held_out] - uv[:, held_out], axis=1)
        result[name] = {**error_summary(error[valid]),
                        "positive_depth_fraction": float(positive.sum() / valid.sum()) if valid.any() else None,
                        "supported_points": int(valid.sum()), "possible_points": len(uv)}
    return result


def initialize_cameras(data, config):
    fit = data["masks"]["fit"]
    uv, weights = flatten(data, fit)
    if len(uv) < config.min_essential_inliers:
        return [], {"status": "INSUFFICIENT_OBSERVATIONS", "candidate_count": 0, "retained_count": 0, "candidates": []}
    candidates = []
    pair_cache = {}
    for factors in product(config.focal_factors, repeat=3):
        K = intrinsics(data["dimensions"], factors)
        for left, right in product(config.yaw_degrees, repeat=2):
            R, t = arc_seed(K, left, right, data["uv"][fit])
            candidates.append({"K": K, "R": R, "t": t,
                               "origin": "arc", "seed": {"yaw_degrees": [left, right], "focal_factors": list(factors)}})
        pairs = []
        for other in (1, 2):
            key = (factors[0], factors[other], other)
            if key not in pair_cache:
                try:
                    pair_cache[key] = pair_pose(K, uv, weights, other, config)
                except cv2.error:
                    pair_cache[key] = None
            pairs.append(pair_cache[key])
        essential = essential_seed(K, uv, weights, config, pairs)
        if essential is not None:
            R, t, details = essential
            candidates.append({"K": K, "R": R, "t": t, "origin": "essential",
                               "seed": {"focal_factors": list(factors), **details}})
    for index, candidate in enumerate(candidates):
        candidate["id"] = f"seed_{index:04d}"
        candidate["metrics"], _ = score_candidate(candidate["K"], candidate["R"], candidate["t"], uv, weights, config)
    candidates.sort(key=lambda c: (c["metrics"]["rank_cost"], c["id"]))
    retained = []
    for candidate in candidates:
        if candidate["metrics"]["finite_point_fraction"] < .5 or candidate["metrics"]["positive_depth_point_fraction"] < .5:
            continue
        if all(distinct(candidate, previous, config) for previous in retained):
            retained.append(candidate)
        if len(retained) == config.retained_starts:
            break
    validation_uv, validation_weights = flatten(data, data["masks"]["validation"])
    for candidate in retained:
        candidate["validation_third_view_probe"] = third_view_probe(candidate, validation_uv, validation_weights)
    # Possible conflicting minima are warnings only; definitive G3 belongs to
    # post-refinement evaluation, not this coarse initializer.
    ambiguity = []
    if retained:
        best = retained[0]
        for candidate in retained[1:]:
            rotation = max(rotation_difference(best["R"][v], candidate["R"][v]) for v in (1, 2))
            near = candidate["metrics"]["rank_cost"] <= best["metrics"]["rank_cost"] * 1.05 + 1e-9
            if near and rotation > 5:
                ambiguity.append({"candidate": candidate["id"], "rotation_difference_degrees": rotation})
    summaries = [{"id": c["id"], "origin": c["origin"], "seed": c["seed"], **c["metrics"]} for c in candidates]
    return retained, {"status": "INITIALIZED" if retained else "NO_VALID_CAMERA_SEEDS",
                      "candidate_count": len(candidates), "arc_candidates": sum(c["origin"] == "arc" for c in candidates),
                      "essential_candidates": sum(c["origin"] == "essential" for c in candidates),
                      "retained_count": len(retained), "possible_conflicting_minima": ambiguity,
                      "ranking": "fitting-only robust pixel residual plus positive-depth penalty; validation never ranks seeds",
                      "final_test_evaluated": False, "candidates": summaries}


def save_initialization(path, data, candidates):
    """Save fit-only six-joint seeds in the full RTMW layout; other slots stay NaN."""
    n, count = len(data["reference_indices"]), len(candidates)
    X = np.full((count, n, 133, 3), np.nan)
    view_mask = np.zeros((count, n, 133, 3), dtype=bool)
    uv, weights = flatten(data, data["masks"]["fit"])
    fit_indices = np.flatnonzero(data["masks"]["fit"])
    for index, candidate in enumerate(candidates):
        points = triangulate(candidate["K"], candidate["R"], candidate["t"], uv, weights).reshape(-1, 6, 3)
        X[index, fit_indices[:, None], JOINTS[None]] = points
        view_mask[index, fit_indices[:, None], JOINTS[None]] = weights.reshape(-1, 6, 3) > 0
    np.savez_compressed(
        path, K=np.array([c["K"] for c in candidates]).reshape(count, 3, 3, 3),
        R=np.array([c["R"] for c in candidates]).reshape(count, 3, 3, 3),
        t=np.array([c["t"] for c in candidates]).reshape(count, 3, 3),
        candidate_ids=np.array([c["id"] for c in candidates]),
        xyz_fit_initial=X, finite=np.isfinite(X).all(-1), contributing_views=view_mask,
        reference_frame_indices=data["reference_indices"], split=data["split"],
        informative=data["informative"], spatial_support=data["spatial_support"],
        usable_weights=data["weights"], calibration_joints=JOINTS, views=np.array(VIEWS),
        image_dimensions_wh=data["dimensions"], source_to_observation_transform=np.repeat(np.eye(3)[None], 3, axis=0))
