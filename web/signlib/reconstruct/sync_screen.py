"""Screen native RTMW pose tracks for constant relative time offsets."""

from itertools import combinations
import numpy as np

from .timing import VIEWS


FPS = 25
GRID = 0.1
MIN_OVERLAP = 0.75
MIN_CHANNEL_SUPPORT = 0.70
MIN_CORRELATION = 0.45
MIN_PEAK_MARGIN = 0.04
MAX_ESTIMATE_SPREAD = 1.0
MAX_CLOSURE = 0.5
PIXEL_BUDGET = 3.0
BOOTSTRAP_DRAWS = 200
BLOCK_FRAMES = 5
MIN_CHANNELS = 2
FAMILIES = ("arm_speed", "vertical_velocity")
PAIRS = tuple(combinations(VIEWS, 2))


def motion_channels(pose):
    """Measure arm motion in native frames, keeping unsupported samples missing."""
    points = np.asarray(pose["kp"], dtype=float)
    scores = np.asarray(pose["score"], dtype=float)
    times = np.asarray(pose["timestamps"], dtype=float)
    count = len(points)
    if points.shape != (count, 133, 2) or scores.shape != (count, 133):
        raise ValueError("Expected native RTMW WholeBody-133 points and scores")
    if (count < 2 or times.shape != (count,) or not np.isfinite(times).all()
            or not np.isclose(float(pose["fps"]), FPS)
            or not np.allclose(np.diff(times), 1 / FPS, atol=1e-6, rtol=0)
            or not np.array_equal(pose["source_frame_indices"], np.arange(count))):
        raise ValueError("Expected a dense native 25 FPS track with uniform local timestamps")

    positive = scores[np.isfinite(scores) & (scores > 0)]
    scale = np.percentile(positive, 95) if len(positive) else 1.0
    wh = np.asarray(pose["wh"])
    if wh.shape != (2,) or not np.isfinite(wh).all() or np.any(wh <= 0):
        raise ValueError("Expected positive native image width and height")
    supported = np.isfinite(scores) & (scores >= 0.25 * scale)
    supported &= np.isfinite(points).all(axis=-1)
    supported &= ((points >= 0) & (points < wh)).all(axis=-1)
    shoulders = points[:, 5:7]
    widths = np.linalg.norm(shoulders[:, 0] - shoulders[:, 1], axis=-1)
    valid_shoulders = supported[:, 5:7].all(axis=1) & (widths >= 1)
    body_scale = np.median(widths[valid_shoulders]) if valid_shoulders.any() else 1.0
    arms = (points[:, 7:11] - shoulders.mean(axis=1)[:, None]) / body_scale
    valid_arms = supported[:, 7:11] & valid_shoulders[:, None]
    arms = np.where(valid_arms[..., None], arms, np.nan)
    velocity = np.diff(arms, axis=0)
    # Symmetric smoothing on contiguous support only, with no endpoint shift.
    velocity[1:-1] = (velocity[:-2] + 2 * velocity[1:-1] + velocity[2:]) / 4
    velocity[[0, -1]] = np.nan
    channels = np.column_stack((np.linalg.norm(velocity, axis=-1), velocity[..., 1]))

    raw_speed = np.linalg.norm(np.diff(points, axis=0), axis=-1)
    raw_speed = np.where(supported[:-1] & supported[1:], raw_speed, np.nan)
    speed = {}
    for name, joints in (("body", slice(5, 11)), ("fingers", slice(91, 133))):
        values = raw_speed[:, joints]
        finite = values[np.isfinite(values)]
        speed[name] = float(np.percentile(finite, 95)) if len(finite) else None
    return channels, speed


def shifted_samples(length, second, lags):
    """Evaluate second[i + lag], using adjacent supported samples for fractions."""
    coordinates = np.round(np.arange(length)[None, :] + lags[:, None], 6)
    lo = np.floor(coordinates).astype(int)
    hi = np.ceil(coordinates).astype(int)
    weight = (coordinates - lo)[..., None]
    a = second[np.clip(lo, 0, len(second) - 1)]
    b = second[np.clip(hi, 0, len(second) - 1)]
    inside = (lo >= 0) & (hi < len(second))
    return np.where(inside[..., None], (1 - weight) * a + weight * b, np.nan), inside


def ncc_curves(first, second, lags, weights, minimum_overlap):
    """Weighted sliding NCC adapted from VinRobotics sync-work/align2.py.

    Weights index original first-view frames. Missing data are excluded per
    channel. The two channel families have equal weight in the combined score.
    """
    shifted, inside = shifted_samples(len(first), second, lags)
    valid = np.isfinite(shifted) & np.isfinite(first)
    x = np.where(valid, first, 0)
    y = np.where(valid, shifted, 0)
    overlap = weights @ inside.T

    def sum_samples(values):
        return (weights @ values.transpose(1, 0, 2).reshape(len(first), -1)).reshape(
            len(weights), len(lags), first.shape[1])

    n = sum_samples(valid)
    sx, sy = sum_samples(x), sum_samples(y)
    safe_n = np.maximum(n, 1)
    var_x = np.maximum(sum_samples(x * x) - sx * sx / safe_n, 0)
    var_y = np.maximum(sum_samples(y * y) - sy * sy / safe_n, 0)
    cov = sum_samples(x * y) - sx * sy / safe_n
    good = ((overlap >= minimum_overlap[:, None])[..., None]
            & (n >= np.maximum(6, MIN_CHANNEL_SUPPORT * overlap[..., None]))
            & (var_x > n * 1e-8) & (var_y > n * 1e-8))
    corr = np.divide(cov, np.sqrt(var_x * var_y), out=np.zeros_like(cov), where=good)
    by_family = corr.reshape(len(weights), len(lags), len(FAMILIES), -1)
    counts = good.reshape(by_family.shape).sum(axis=-1)
    family = np.divide(by_family.sum(axis=-1), counts, out=np.full(counts.shape, np.nan),
                       where=counts >= MIN_CHANNELS)
    return np.clip(family, -1, 1), counts, overlap


def peak(curve, lags):
    if not np.isfinite(curve).any():
        return None
    best = np.nanmax(curve)
    tied = np.flatnonzero(np.isclose(curve, best, rtol=0, atol=1e-10))
    return int(tied[np.argmin(np.abs(lags[tied]))])


def pair_screen(first, second, max_lag, seed):
    """Estimate one directed lag independently, then check signal stability."""
    length = min(len(first), len(second))
    if length < 12:
        return {"status": "REVIEW", "reasons": ["clip_too_short"]}
    max_lag = min(max_lag, length - int(np.ceil(MIN_OVERLAP * length)))
    steps = int(round(max_lag / GRID))
    lags = np.round(np.arange(-steps, steps + 1) * GRID, 1)
    # Bootstrap weights resample contiguous blocks on the original time axis.
    n = len(first)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - BLOCK_FRAMES + 1,
                         size=(BOOTSTRAP_DRAWS, int(np.ceil(n / BLOCK_FRAMES))))
    blocks = (starts[..., None] + np.arange(BLOCK_FRAMES)).reshape(BOOTSTRAP_DRAWS, -1)
    weights = [np.ones(n), *(np.bincount(row[:n], minlength=n) for row in blocks)]
    required = max(12, int(np.ceil(MIN_OVERLAP * length)))
    family, counts, overlap = ncc_curves(first, second, lags, np.asarray(weights, dtype=float),
                                        np.full(len(weights), required))
    combined = family.mean(axis=-1)
    best = peak(combined[0], lags)
    if best is None:
        return {"status": "REVIEW", "reasons": ["insufficient_shared_motion"]}

    offset = float(lags[best])
    alternatives = combined[0, (np.abs(lags - offset) > 1.0 + 1e-8) & np.isfinite(combined[0])]
    margin = float(combined[0, best] - alternatives.max()) if len(alternatives) else None

    # Partition the candidate's common interval so a genuine offset near the
    # overlap limit is still testable in both windows.
    lo = max(0, int(np.ceil(-offset)))
    hi = min(n, int(np.floor(len(second) - 1 - offset)) + 1)
    middle = (lo + hi) // 2
    windows = [(lo, middle), (middle, hi)]
    samples = np.arange(n)
    window_weights = np.asarray([(samples >= start) & (samples < stop)
                                 for start, stop in windows], dtype=float)
    window_overlap = np.array([max(8, int(np.ceil(MIN_OVERLAP * (stop - start))))
                               for start, stop in windows])
    window_family, _, _ = ncc_curves(first, second, lags, window_weights, window_overlap)

    def describe_peak(curve):
        idx = peak(curve, lags)
        return None if idx is None else {"offset_frames": float(lags[idx]),
                                          "correlation": float(curve[idx])}

    by_family = {name: describe_peak(family[0, :, col]) for col, name in enumerate(FAMILIES)}
    by_window = [describe_peak(curve) for curve in window_family.mean(axis=-1)]
    bootstrap = [peak(curve, lags) for curve in combined[1:]]
    bootstrap = [lags[idx] for idx in bootstrap if idx is not None]
    ci = np.percentile(bootstrap, [2.5, 97.5]).tolist() if len(bootstrap) >= 180 else None
    reasons = []
    if combined[0, best] < MIN_CORRELATION:
        reasons.append("low_correlation")
    if margin is None or margin < MIN_PEAK_MARGIN:
        reasons.append("ambiguous_peak")
    supported_lags = lags[np.isfinite(combined[0])]
    if offset in (supported_lags[0], supported_lags[-1]):
        reasons.append("peak_at_search_or_support_boundary")
    for name, estimates in (("channels", by_family.values()), ("windows", by_window)):
        if any(item is None or item["correlation"] < MIN_CORRELATION
               or abs(item["offset_frames"] - offset) > MAX_ESTIMATE_SPREAD + 1e-8
               for item in estimates):
            reasons.append(f"inconsistent_{name}")
    if ci is None or max(abs(end - offset) for end in ci) > MAX_ESTIMATE_SPREAD + 1e-8:
        reasons.append("unstable_bootstrap")
    zero = combined[0, steps]
    return {"status": "REVIEW" if reasons else "CONSISTENT_CANDIDATE",
            "reasons": reasons, "offset_frames": offset, "offset_ms": offset * 1000 / FPS,
            "correlation": float(combined[0, best]), "peak_margin_outside_one_frame": margin,
            "zero_offset_correlation": float(zero) if np.isfinite(zero) else None,
            "overlap_frames_at_peak": int(overlap[0, best]),
            "channels_at_peak": dict(zip(FAMILIES, counts[0, best].tolist())),
            "searched_lag_range_frames": [float(lags[0]), float(lags[-1])],
            "window_bounds_in_first_view": [[lo + 1, hi + 1] for lo, hi in windows],
            "family_peaks": by_family, "window_peaks": by_window,
            "bootstrap_ci95_frames": ci, "bootstrap_valid_draws": len(bootstrap),
            "lag_curve": [[float(lag), float(score)] for lag, score in zip(lags, combined[0])
                          if np.isfinite(score)]}


def screen_triple(poses, max_lag=20):
    """Score independent pairs and assemble a front-referenced candidate."""
    signals, speeds = {}, {}
    for view in VIEWS:
        signals[view], speeds[view] = motion_channels(poses[view])
    pairs = {f"{a}_{b}": pair_screen(signals[a], signals[b], max_lag, seed=20261111 + index)
             for index, (a, b) in enumerate(PAIRS)}
    reasons = [name for name, pair in pairs.items() if pair["status"] == "REVIEW"]
    front_offsets = closure = uncertainty = None
    if all("offset_frames" in pair for pair in pairs.values()):
        left, right, side = (pair["offset_frames"] for pair in pairs.values())
        closure = round(left + side - right, 6)
        front_offsets = {"front": 0.0, "left": left, "right": right}
        if abs(closure) > MAX_CLOSURE:
            reasons.append("pairwise_closure_exceeds_half_frame")
        intervals = [pair["bootstrap_ci95_frames"] for pair in pairs.values()]
        if all(interval is not None for interval in intervals):
            relative = (left, right, right - left)
            uncertainty = max(abs(bound - lag) for interval, lag in zip(intervals, relative)
                              for bound in interval) + GRID / 2

    displacement = {}
    for group in ("body", "fingers"):
        values = [speeds[view][group] for view in VIEWS]
        displacement[group] = (max(values) * uncertainty if uncertainty is not None
                               and all(value is not None for value in values) else None)
    return {"status": "REVIEW" if reasons else "CONSISTENT_CANDIDATE",
            "reasons": reasons, "strict_G1_passed": False,
            "frame_counts": {view: len(poses[view]["kp"]) for view in VIEWS},
            "front_referenced_candidate_frames": front_offsets,
            "signed_pairwise_closure_error_frames": closure,
            "pairs": pairs, "raw_speed_p95_px_per_frame": speeds,
            "candidate_uncertainty_screen_frames": uncertainty,
            "timing_displacement_screen_px": displacement,
            "within_3px_screen": {group: value <= PIXEL_BUDGET if value is not None else None
                                  for group, value in displacement.items()}}
