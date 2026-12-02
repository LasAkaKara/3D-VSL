"""Joint three-camera/body refinement; all calibration observations are fit-only."""
from dataclasses import dataclass
from itertools import combinations
import time

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix

from .cameras import VIEWS, centers, error_summary, flatten, project, rotation_difference, triangulate

# Local indices in the six shoulder/elbow/wrist calibration joints.
BONES = np.array([(0, 1), (0, 2), (2, 4), (1, 3), (3, 5)])


@dataclass(frozen=True)
class CalibrationConfig:
    version: str = "camera-refinement-v1"
    pixel_sigma: float = 2.
    bone_log_sigma: float = .08
    min_depth: float = .02
    depth_penalty: float = 100.
    focal_limits: tuple = (.5, 4.)
    center_limit: float = .15
    max_evaluations: int = 2000
    solver_tolerance: float = 1e-6
    min_positive_fraction: float = .99
    min_validation_points: int = 12
    min_baseline: float = .05
    near_cost_fraction: float = .05
    max_rotation_difference_degrees: float = 5.
    max_wrist_depth_difference_shoulders: float = .1
    min_agreeing_starts: int = 2
    min_intrinsic_improvement: float = .10


class Bundle:
    """Sparse residuals and analytic Jacobian for one camera start.

    Variables: two side rotations, left translation direction, full right
    translation, optional intrinsics, independent per-frame XYZ and five
    shared bone lengths. The front camera and the left baseline are gauges.
    """

    def __init__(self, uv, weights, dimensions, start, config, focal=False, center=False):
        self.config = config
        self.dimensions = np.asarray(dimensions, dtype=float)
        self.K0 = np.asarray(start["K"], dtype=float).copy()
        self.frames = len(uv)
        pixels = uv.transpose(0, 2, 1, 3).reshape(-1, 3, 2)
        reliability = weights.transpose(0, 2, 1).reshape(-1, 3)
        self.supported = (reliability > 0).sum(axis=1) >= 2
        self.pixels = pixels[self.supported]
        self.weights = reliability[self.supported]
        X = triangulate(self.K0, start["R"], start["t"], self.pixels, self.weights)
        if not len(X) or not np.isfinite(X).all():
            raise ValueError("Start cannot initialize every supported fitting point")
        if "xyz" in start:
            warm = start["xyz"].reshape(-1, 3)[self.supported]
            if np.isfinite(warm).all():
                X = warm.copy()
        direction = np.asarray(start["t"][1]) / np.linalg.norm(start["t"][1])
        initial = [*cv2.Rodrigues(start["R"][1])[0].ravel(),
                   np.arctan2(direction[2], direction[0]), np.arcsin(np.clip(direction[1], -1., 1.)),
                   *cv2.Rodrigues(start["R"][2])[0].ravel(), *start["t"][2]]
        lower, upper = [-np.inf] * 11, [np.inf] * 11
        self.focal_col, self.center_col = None, None
        if focal:
            self.focal_col = len(initial)
            initial.extend(np.log(self.K0[:, 0, 0] / self.dimensions[:, 0]))
            lower.extend([np.log(config.focal_limits[0])] * 3)
            upper.extend([np.log(config.focal_limits[1])] * 3)
        if center:
            self.center_col = len(initial)
            initial.extend((self.K0[:, :2, 2] / self.dimensions - .5).ravel())
            lower.extend([-config.center_limit] * 6)
            upper.extend([config.center_limit] * 6)
        self.point_col = len(initial)
        initial.extend(X.ravel())
        lower.extend([-np.inf] * X.size)
        upper.extend([np.inf] * X.size)
        self.bone_col = len(initial)
        point_index = np.full(self.frames * 6, -1, dtype=int)
        point_index[self.supported] = np.arange(len(X))
        links = point_index.reshape(-1, 6)[:, BONES].reshape(-1, 2)
        types = np.tile(np.arange(len(BONES)), self.frames)
        keep = (links >= 0).all(axis=1)
        self.bone_points = links[keep]
        self.bone_types = types[keep]
        lengths = np.linalg.norm(X[self.bone_points[:, 0]] - X[self.bone_points[:, 1]], axis=1)
        for b in range(len(BONES)):
            if not np.any(self.bone_types == b):
                raise ValueError("A calibration bone has no fitting support")
            initial.append(np.log(max(np.median(lengths[self.bone_types == b]), 1e-6)))
        lower.extend([-np.inf] * len(BONES))
        upper.extend([np.inf] * len(BONES))
        self.x0 = np.asarray(initial)
        self.bounds = np.asarray(lower), np.asarray(upper)
        # Nested models can start at the previous model's boundary.
        self.x0 = np.clip(self.x0, self.bounds[0] + 1e-9, self.bounds[1] - 1e-9)
        self.observations = [np.flatnonzero(self.weights[:, v] > 0) for v in range(3)]

    def unpack(self, params):
        K, R, t = self.K0.copy(), np.repeat(np.eye(3)[None], 3, axis=0), np.zeros((3, 3))
        R[1], dleft = cv2.Rodrigues(params[:3])
        R[2], dright = cv2.Rodrigues(params[5:8])
        az, el = params[3:5]
        ca, sa, ce, se = np.cos(az), np.sin(az), np.cos(el), np.sin(el)
        t[1], t[2] = [ce * ca, se, ce * sa], params[8:11]
        dtranslation = np.array([[-ce * sa, -se * ca], [0, ce], [ce * ca, -se * sa]])
        if self.focal_col is not None:
            K[:, 0, 0] = K[:, 1, 1] = np.exp(params[self.focal_col:self.focal_col + 3]) * self.dimensions[:, 0]
        if self.center_col is not None:
            K[:, :2, 2] = (params[self.center_col:self.center_col + 6].reshape(3, 2) + .5) * self.dimensions
        X = params[self.point_col:self.bone_col].reshape(-1, 3)
        return K, R, t, X, (dleft.reshape(3, 3, 3), dright.reshape(3, 3, 3)), dtranslation

    def evaluate(self, params, jacobian=False):
        config = self.config
        K, R, t, X, rotation_jac, translation_jac = self.unpack(params)
        residuals, rows, cols, values = [], [], [], []
        offset = 0

        def add(row, col, value):
            r, c, val = np.broadcast_arrays(row, col, value)
            rows.append(r.ravel())
            cols.append(c.ravel())
            values.append(val.ravel())

        for v, indices in enumerate(self.observations):
            Y = X[indices] @ R[v].T + t[v]
            z = Y[:, 2]
            denominator = np.maximum(z, config.min_depth)
            f = K[v, (0, 1), (0, 1)]
            uv_centered = Y[:, :2] / denominator[:, None] * f
            confidence = np.sqrt(self.weights[indices, v]) / config.pixel_sigma
            pixel = (uv_centered + K[v, :2, 2] - self.pixels[indices, v]) * confidence[:, None]
            depth = np.minimum(z - config.min_depth, 0.) * config.depth_penalty
            residuals.append(np.column_stack([pixel, depth]).ravel())
            if jacobian:
                J = np.zeros((len(indices), 3, 3))
                for axis in (0, 1):
                    J[:, axis, axis] = f[axis] / denominator * confidence
                    J[:, axis, 2] = -uv_centered[:, axis] / denominator * confidence * (z > config.min_depth)
                J[:, 2, 2] = config.depth_penalty * (z < config.min_depth)
                row = offset + np.arange(3 * len(indices)).reshape(-1, 3)
                point_cols = self.point_col + 3 * indices[:, None] + np.arange(3)
                add(row[..., None], point_cols[:, None, :], J @ R[v])
                if v > 0:
                    dY = np.einsum("kij,nj->nik", rotation_jac[v - 1], X[indices])
                    add(row[..., None], np.arange(3) + (0 if v == 1 else 5), J @ dY)
                    if v == 1:
                        add(row[..., None], np.arange(3, 5), J @ translation_jac)
                    else:
                        add(row[..., None], np.arange(8, 11), J)
                if self.focal_col is not None:
                    add(row[:, :2], self.focal_col + v, uv_centered * confidence[:, None])
                if self.center_col is not None:
                    add(row[:, :2], self.center_col + 2 * v + np.arange(2), confidence[:, None] * self.dimensions[v])
            offset += 3 * len(indices)
        a, b = self.bone_points.T
        delta = X[a] - X[b]
        length2 = np.maximum(np.sum(delta ** 2, axis=1), 1e-16)
        bone = (.5 * np.log(length2) - params[self.bone_col + self.bone_types]) / config.bone_log_sigma
        residuals.append(bone)
        if not jacobian:
            return np.concatenate(residuals)
        row = offset + np.arange(len(bone))
        derivative = delta / length2[:, None] / config.bone_log_sigma
        add(row[:, None], self.point_col + 3 * a[:, None] + np.arange(3), derivative)
        add(row[:, None], self.point_col + 3 * b[:, None] + np.arange(3), -derivative)
        add(row, self.bone_col + self.bone_types, -1. / config.bone_log_sigma)
        return csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(offset + len(bone), len(params)))


def validation_metrics(camera, uv, weights, config):
    """Compare identical eligible points. The withheld view never fits XYZ."""
    eligible = (weights > 0).all(axis=1)
    errors, finite_errors, per_view, positive = [], [], {}, []
    for heldout, view in enumerate(VIEWS):
        pair = weights.copy()
        pair[:, heldout] = 0
        X = triangulate(camera["K"], camera["R"], camera["t"], uv, pair)
        predicted, depth = project(camera["K"], camera["R"], camera["t"], X)
        residual = np.linalg.norm(predicted[:, heldout] - uv[:, heldout], axis=1)
        supported = int(eligible.sum())
        good = eligible & np.isfinite(residual) & (depth > config.min_depth).all(axis=1)
        positive.append(float(good.sum() / supported) if supported else 0.)
        # Preserve the denominator for model selection even when depth fails.
        finite_errors.extend(residual[good].tolist())
        error = np.where(good[eligible], residual[eligible], 200.)
        errors.extend(error.tolist())
        per_view[view] = {**error_summary(error), "supported": supported,
                          "positive_finite_fraction": positive[-1],
                          "finite_only": error_summary(residual[good])}
    medians = [x["median_px"] for x in per_view.values() if x["median_px"] is not None]
    p95s = [x["p95_px"] for x in per_view.values() if x["p95_px"] is not None]
    # A model with any invalid predictions pays at least a fixed 200 px penalty
    # in summaries used for selection. Raw finite-only statistics are retained.
    return {"per_view": per_view, "finite_only": error_summary(finite_errors),
            "median_px": float(np.median(errors)) if errors else None,
            "worst_view_median_px": max(medians) if medians else None,
            "worst_view_p95_px": max(p95s) if p95s else None,
            "min_positive_fraction": min(positive), "eligible_points_per_view": int(eligible.sum())}


def refine_start(data, start, config, focal=False, center=False):
    fit, val = data["masks"]["fit"], data["masks"]["validation"]
    bundle = Bundle(data["uv"][fit], data["weights"][fit], data["dimensions"], start, config, focal, center)
    initial = bundle.evaluate(bundle.x0)
    started = time.perf_counter()
    solver = least_squares(bundle.evaluate, bundle.x0, jac=lambda x: bundle.evaluate(x, jacobian=True),
                           bounds=bundle.bounds, method="trf", tr_solver="lsmr", x_scale="jac",
                           tr_options={"atol": 1e-7, "btol": 1e-7, "maxiter": 200}, loss="soft_l1", f_scale=1.,
                           max_nfev=config.max_evaluations, ftol=config.solver_tolerance,
                           xtol=config.solver_tolerance, gtol=config.solver_tolerance)
    K, R, t, X, _, _ = bundle.unpack(solver.x)
    prediction, depth = project(K, R, t, X)
    observed = bundle.weights > 0
    positive = ((depth > config.min_depth) | ~observed).all(axis=1)
    errors = np.linalg.norm(prediction - bundle.pixels, axis=-1)[observed]
    fit_xyz = np.full((fit.sum() * 6, 3), np.nan)
    fit_xyz[bundle.supported] = X
    fit_xyz = fit_xyz.reshape(-1, 6, 3)
    shoulder = float(np.nanmedian(np.linalg.norm(fit_xyz[:, 0] - fit_xyz[:, 1], axis=1)))
    wrist_depth = float(np.nanmedian(fit_xyz[:, 4:6, 2]))
    bound = np.isfinite(bundle.bounds[0]) | np.isfinite(bundle.bounds[1])
    hit = np.flatnonzero(bound & ((solver.active_mask != 0)
                                | (solver.x - bundle.bounds[0] < 1e-4)
                                | (bundle.bounds[1] - solver.x < 1e-4)))
    camera = {"K": K, "R": R, "t": t, "xyz": fit_xyz, "id": start["id"]}
    val_uv, val_weights = flatten(data, val)
    probe = validation_metrics(camera, val_uv, val_weights, config)
    camera_centers = centers(R, t)
    baseline = min(float(np.linalg.norm(camera_centers[a] - camera_centers[b])) for a, b in combinations(range(3), 2))
    reasons = []
    if not solver.success:
        reasons.append("SOLVER_NOT_CONVERGED")
    if hit.size:
        reasons.append("INTRINSIC_BOUND_HIT")
    if not np.allclose(np.linalg.det(R), 1, atol=1e-8) or not np.allclose(R @ R.transpose(0, 2, 1), np.eye(3), atol=1e-8):
        reasons.append("INVALID_ROTATIONS")
    if baseline < config.min_baseline or shoulder <= 1e-8:
        reasons.append("COLLAPSED_GEOMETRY")
    if positive.mean() < config.min_positive_fraction or probe["min_positive_fraction"] < config.min_positive_fraction:
        reasons.append("INSUFFICIENT_POSITIVE_DEPTH")
    if probe["eligible_points_per_view"] < config.min_validation_points:
        reasons.append("INSUFFICIENT_VALIDATION_SUPPORT")
    camera.update({"fit": {**error_summary(errors), "positive_depth_fraction": float(positive.mean()),
                           "shoulder_width": shoulder, "median_wrist_depth": wrist_depth,
                           "min_baseline": baseline, "bone_lengths": np.exp(solver.x[bundle.bone_col:]).tolist()},
                   "validation": probe, "reasons": reasons, "bound_parameter_indices": hit.tolist(),
                   "solver": {"success": bool(solver.success), "status": int(solver.status), "message": solver.message,
                              "nfev": solver.nfev, "njev": solver.njev, "initial_cost": float(np.sum(np.hypot(1, initial) - 1)),
                              "final_cost": float(solver.cost), "optimality": float(solver.optimality),
                              "seconds": time.perf_counter() - started}})
    return camera


def assess_family(results, config):
    feasible = [r for r in results if not r["reasons"]]
    near = []
    if feasible:
        minimum = min(r["solver"]["final_cost"] for r in feasible)
        near = [r for r in feasible if r["solver"]["final_cost"] <= minimum * (1 + config.near_cost_fraction) + 1e-8]
    conflicts = []
    for a, b in combinations(near, 2):
        rotation = max(rotation_difference(a["R"][v], b["R"][v]) for v in (1, 2))
        width = (a["fit"]["shoulder_width"] + b["fit"]["shoulder_width"]) / 2
        wrist = abs(a["fit"]["median_wrist_depth"] - b["fit"]["median_wrist_depth"]) / max(width, 1e-8)
        if rotation > config.max_rotation_difference_degrees or wrist > config.max_wrist_depth_difference_shoulders:
            conflicts.append({"seeds": [a["id"], b["id"]], "rotation_degrees": rotation, "wrist_depth_shoulders": wrist})
    pool = [r for r in (near or results) if r["validation"]["median_px"] is not None]
    best = min(pool, key=lambda r: (r["validation"]["median_px"], r["id"])) if pool else None
    reasons = []
    if not feasible:
        reasons.append("NO_FEASIBLE_STARTS")
    if len(near) < config.min_agreeing_starts:
        reasons.append("INSUFFICIENT_AGREEING_STARTS")
    if conflicts:
        reasons.append("NEAR_COST_GEOMETRY_CONFLICT")
    return {"stable": len(near) >= config.min_agreeing_starts and not conflicts,
            "feasible_starts": len(feasible), "near_cost_starts": [r["id"] for r in near],
            "conflicts": conflicts, "best": best, "stability_reasons": reasons}


def improved(candidate, reference, minimum):
    if not candidate or not reference:
        return False
    keys = ("median_px", "worst_view_median_px", "worst_view_p95_px")
    if any(candidate[k] is None or reference[k] is None for k in keys):
        return False
    return (candidate["median_px"] < reference["median_px"]
            and candidate["median_px"] <= (1 - minimum) * reference["median_px"]
            and all(candidate[k] <= reference[k] for k in keys[1:]))


def calibrate(data, starts, config, progress=lambda *_: None):
    """Fit all retained starts per model; validation selects only stable upgrades."""
    vu, vw = flatten(data, data["masks"]["validation"])
    baseline = validation_metrics(starts[0], vu, vw, config)
    families, selected, selected_model = {}, None, None

    def run(name, seeds, focal, center, reference, threshold):
        results, failures = [], []
        for seed in seeds:
            try:
                result = refine_start(data, seed, config, focal=focal, center=center)
            except (ValueError, np.linalg.LinAlgError, cv2.error) as error:
                failures.append({"id": seed["id"], "error": str(error)})
                progress(name, seed["id"], None)
                continue
            results.append(result)
            progress(name, seed["id"], result)
        assessment = assess_family(results, config)
        passing = [r for r in results if r["id"] in assessment["near_cost_starts"]
                   and improved(r["validation"], reference, threshold) and improved(r["validation"], baseline, 0.)]
        chosen = min(passing, key=lambda r: (r["validation"]["median_px"], r["id"])) if assessment["stable"] and passing else None
        families[name] = {**assessment, "results": results, "failed_starts": failures,
                          "focal_free": focal, "center_free": center, "reference": reference,
                          "required_improvement": threshold, "qualifies": chosen is not None,
                          "validation_passing_starts": [r["id"] for r in passing],
                          "selected_start": chosen["id"] if chosen is not None else None}
        return chosen

    def warm(name):
        by_id = {r["id"]: r for r in families[name]["results"]}
        return [by_id.get(s["id"], s) for s in starts]

    fixed = run("fixed", starts, False, False, baseline, 0.)
    if fixed is not None:
        selected, selected_model = fixed, "fixed"
    fixed_reference = fixed or families["fixed"]["best"]
    focal = run("focal", warm("fixed"), True, False,
                fixed_reference["validation"] if fixed_reference else baseline, config.min_intrinsic_improvement)
    if focal is not None:
        selected, selected_model = focal, "focal"
    parent = "focal" if focal is not None else "fixed"
    center_reference = focal or fixed_reference
    center = run("center_extension", warm(parent), focal is not None, True,
                 center_reference["validation"] if center_reference else baseline, config.min_intrinsic_improvement)
    if center is not None:
        selected, selected_model = center, "center_extension"
    return {"baseline": baseline, "families": families, "selected": selected, "selected_model": selected_model}
