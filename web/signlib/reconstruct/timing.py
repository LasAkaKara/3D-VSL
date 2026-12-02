"""Explicit frame correspondence. This module never estimates or changes offsets."""
import numpy as np

VIEWS = ("front", "left", "right")


def integer_frame_map(timestamps, offsets):
    """Map source_index(view) = reference_index + supplied integer offset.

    Reference indices are on the front source clock, including any initial
    common-interval crop. Source timestamps retain their original local clocks;
    equal mapped indices do not establish equal physical exposure times.
    """
    if set(timestamps) != set(VIEWS) or set(offsets) != set(VIEWS):
        raise ValueError("Exactly front, left, right are required")
    if offsets["front"] != 0:
        raise ValueError("The front reference offset must be zero")
    times = {}
    for view in VIEWS:
        offset = offsets[view]
        if isinstance(offset, (bool, np.bool_)) or not isinstance(offset, (int, np.integer)):
            raise ValueError("Integer offsets required; fractional mappings need a separate adapter")
        times[view] = np.asarray(timestamps[view], dtype=float)
        t = times[view]
        if t.ndim != 1 or len(t) < 2 or not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
            raise ValueError(f"Missing, nonfinite, or nonmonotonic timestamps: {view}")
    start = max(0, *(-offsets[v] for v in VIEWS))
    end = min(len(times[v]) - offsets[v] for v in VIEWS)
    if end <= start:
        raise ValueError("No common interval")
    reference = np.arange(start, end, dtype=np.int64)
    source = np.column_stack([reference + offsets[v] for v in VIEWS])
    return {
        "views": np.array(VIEWS),
        "reference_frame_indices": reference,
        "source_frame_indices": source,
        "reference_timestamps": times["front"][reference],
        "source_timestamps": np.column_stack([times[v][source[:, i]] for i, v in enumerate(VIEWS)]),
        "valid": np.ones_like(source, dtype=bool),
    }


def select_pose(pose, mapping, view):
    """Select original observations exactly; do not interpolate keypoints or scores."""
    column = list(mapping["views"]).index(view)
    indices = mapping["source_frame_indices"][:, column]
    count = len(pose["kp"])
    if pose["kp"].shape != (count, 133, 2) or pose["score"].shape != (count, 133):
        raise ValueError("Expected native RTMW whole-body 133 layout")
    if not np.array_equal(pose["source_frame_indices"], np.arange(count)):
        raise ValueError("Input must contain the complete dense native-frame sequence")
    if len(pose["timestamps"]) != count or np.any(indices < 0) or np.any(indices >= count):
        raise ValueError("Invalid source frame indices or timestamps")
    if not np.array_equal(pose["timestamps"][indices], mapping["source_timestamps"][:, column]):
        raise ValueError("Source timestamps disagree with frozen mapping")
    result = {key: pose[key][indices] for key in ("kp", "score", "person_count") if key in pose}
    result.update({
        "wh": pose["wh"], "fps": pose["fps"],
        "timestamps": pose["timestamps"][indices],
        "source_frame_indices": indices,
        "reference_frame_indices": mapping["reference_frame_indices"],
        "reference_timestamps": mapping["reference_timestamps"],
        "original_provenance_json": pose["provenance_json"],
    })
    return result
