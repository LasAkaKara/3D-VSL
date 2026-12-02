"""Frame descriptor shared by 2D queries and projected 3D templates.

Each sampled frame has three blocks (paper Table "channels"):
  traj   16 body/arm joints and fingertips in a shoulder-width torso frame  (cols 0:32)
  shape  10 joints per hand relative to the wrist, palm-length scaled        (cols 32:72)
  vel    wrist velocity                                                     (cols 72:76)
"""
import numpy as np

from .skeleton import ANCHORS, BODY, HAND_ROOTS, SHAPE_JOINTS, TRAJECTORY_JOINTS, WRISTS

CONFIG = {
    'target_fps': 12.5, 'max_frames': 64, 'confidence_fraction': 0.25,
    'minimum_anchor_fraction': 0.5, 'minimum_trajectory_fraction': 0.5,
    'minimum_frames': 4, 'band_fraction': 0.15, 'missing_squared_cost': 4.0,
    'block_scales': [1.0, 0.25, 0.10],
}


def native_points(n, config=CONFIG):
    """2D keypoints of a native RTMW payload with the confidence/in-frame validity rule."""
    points, score = n['kp'].astype(float), n['score']
    positive = score[:, BODY]
    positive = positive[np.isfinite(positive) & (positive > 0)]
    threshold = config['confidence_fraction'] * (float(np.quantile(positive, 0.95)) if len(positive) else np.inf)
    valid = np.isfinite(points).all(-1) & np.isfinite(score) & (score > threshold)
    valid &= (points >= 0).all(-1) & (points < n['wh']).all(-1)
    return points, valid, n['timestamps']


def canonical_coordinates(points, valid, config=CONFIG):
    """Clip-fixed orthonormal torso basis and uniform shoulder-width scale."""
    anchors = valid[:, [0, 5, 6]].all(axis=1)
    width = np.linalg.norm(points[:, 5] - points[:, 6], axis=-1)
    anchors &= np.isfinite(width) & (width > 1e-6)
    if anchors.sum() < config['minimum_frames'] or anchors.mean() < config['minimum_anchor_fraction']:
        raise ValueError('Insufficient valid nose/shoulder anchors')
    origin = (points[:, 5] + points[:, 6]) / 2.0
    axis_x = np.median((points[:, 5] - points[:, 6])[anchors] / width[anchors, None], axis=0)
    axis_x /= np.linalg.norm(axis_x)
    axis_y = np.median((origin - points[:, 0])[anchors], axis=0)
    axis_y -= axis_x * np.dot(axis_y, axis_x)
    if np.linalg.norm(axis_y) < 1e-6:
        raise ValueError('Degenerate torso coordinate frame')
    axis_y /= np.linalg.norm(axis_y)
    axes = [axis_x, axis_y]
    if points.shape[-1] == 3:
        axes.append(np.cross(axis_x, axis_y))
    basis = np.stack(axes, axis=1)
    scale = float(np.median(width[anchors]))
    normalized = (points - origin[:, None]) @ basis / scale
    valid = valid & anchors[:, None] & np.isfinite(normalized).all(axis=-1)
    normalized[~valid] = 0.0
    return normalized, valid, {'anchor_fraction': float(anchors.mean()), 'shoulder_width': scale, 'basis': basis.tolist()}


def temporal_samples(points, valid, times, config=CONFIG):
    """Resample to target_fps (at most max_frames), linear in time; gaps over 2.5 frame steps stay invalid."""
    if len(times) < config['minimum_frames'] or not np.all(np.diff(times) > 0):
        raise ValueError('Insufficient or nonmonotonic native timestamps')
    times = times - times[0]
    count = min(config['max_frames'], int(np.floor(times[-1] * config['target_fps'])) + 1)
    if count < config['minimum_frames']:
        raise ValueError('Clip too short for temporal sampling')
    sampled_times = np.linspace(0, times[-1], count)
    upper = np.searchsorted(times, sampled_times, side='left').clip(0, len(times) - 1)
    lower = np.maximum(upper - 1, 0)
    exact = np.isclose(times[upper], sampled_times, atol=1e-8, rtol=0)
    lower[exact] = upper[exact]
    denominator = times[upper] - times[lower]
    alpha = np.divide(sampled_times - times[lower], denominator, out=np.zeros(count), where=denominator > 0)
    sampled = points[lower] * (1 - alpha[:, None, None]) + points[upper] * alpha[:, None, None]
    mask = valid[lower] & valid[upper]
    mask &= (denominator <= 2.5 * np.median(np.diff(times)))[:, None]
    sampled[~mask] = 0.0
    return sampled, mask, sampled_times


def descriptor(points, valid, times, config=CONFIG):
    """(payload, metadata): features [T, 76] float32, mask, times, per-dimension missing penalties;
    metadata['valid'] is False when too few frames have enough trajectory coordinates."""
    points, valid, normalization = canonical_coordinates(points, valid, config)
    points, valid, times = temporal_samples(points, valid, times, config)
    dimension = points.shape[-1]
    trajectory = points[:, TRAJECTORY_JOINTS].reshape(len(points), -1)
    trajectory_mask = np.repeat(valid[:, TRAJECTORY_JOINTS], dimension, axis=1)
    shape, shape_mask = [], []
    for root, joints in zip(HAND_ROOTS, SHAPE_JOINTS):
        palm_valid = valid[:, root] & valid[:, root + 9]
        lengths = np.linalg.norm(points[:, root + 9] - points[:, root], axis=-1)
        palm_scale = float(np.median(lengths[palm_valid])) if palm_valid.any() else 0.0
        mask = valid[:, joints] & valid[:, root, None] & (palm_scale > 1e-4)
        relative = (points[:, joints] - points[:, root, None]) / max(palm_scale, 1e-4)
        relative[~mask] = 0.0
        shape.append(relative.reshape(len(points), -1))
        shape_mask.append(np.repeat(mask, dimension, axis=1))
    wrist = points[:, WRISTS]
    velocity = np.zeros_like(wrist)
    velocity[1:] = np.diff(wrist, axis=0) / np.diff(times)[:, None, None]
    velocity_valid = np.zeros((len(points), 2), dtype=bool)
    velocity_valid[1:] = valid[1:, WRISTS] & valid[:-1, WRISTS]
    blocks = [trajectory, np.concatenate(shape, axis=1), velocity.reshape(len(points), -1)]
    masks = [trajectory_mask, np.concatenate(shape_mask, axis=1), np.repeat(velocity_valid, dimension, axis=1)]
    scales = np.concatenate([np.full(block.shape[1], scale / np.sqrt(block.shape[1]))
                             for block, scale in zip(blocks, config['block_scales'])])
    features = np.concatenate(blocks, axis=1) * scales
    mask = np.concatenate(masks, axis=1)
    features[~mask] = 0.0
    coverage = trajectory_mask.mean(axis=1)
    usable = int((coverage >= config['minimum_trajectory_fraction']).sum()) >= config['minimum_frames']
    if not np.isfinite(features).all():
        raise ValueError('Nonfinite feature values')
    metadata = {**normalization, 'valid': bool(usable), 'frames': len(points), 'dimensions': int(features.shape[1]),
                'trajectory_dimensions': trajectory.shape[1], 'block_coverage': [float(block.mean()) for block in masks],
                'duration_seconds': float(times[-1])}
    return {'features': features.astype(np.float32), 'mask': mask.astype(np.uint8), 'times': times,
            'penalties': (config['missing_squared_cost'] * scales ** 2).astype(np.float32)}, metadata


def clean(p):
    return None if p is None else {k: np.ascontiguousarray(p[k]) for k in ('features', 'mask', 'penalties')}


def describe(points, valid, times, config=CONFIG):
    """Descriptor without times, or None when the clip is rejected."""
    try:
        payload, metadata = descriptor(points, valid, times, config)
    except ValueError:
        return None
    return clean(payload) if metadata['valid'] else None


def anchor_medians(points, valid):
    """Clip-median torso/head anchors and which of them are usable (for yaw estimation)."""
    ok = valid[:, ANCHORS].mean(0) >= 0.5
    med = np.array([np.median(points[valid[:, j], j], axis=0) if o else np.zeros(points.shape[-1])
                    for j, o in zip(ANCHORS, ok)])
    return med, ok
