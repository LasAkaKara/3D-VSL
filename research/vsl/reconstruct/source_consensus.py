"""Diagnostic whole-hand consensus between three registered source 3D priors.

These are not measured 3D hands. Rejection means disagreement of estimates,
not a verified bad camera observation or an identified failure cause.
"""
from itertools import combinations

import numpy as np

VIEWS = ('front', 'left', 'right')
PAIRS = tuple(combinations(range(3), 2))


def classify_sources(xyz, shoulder_width, agreement_radius=.35,
                     separation_ratio=1.3, separation_margin=.05,
                     minimum_joints=15):
    """Allow any outlier only when two whole hands agree and third is separated.

    Distances are median corresponding-joint Euclidean distances divided by a
    fixed shoulder width. All pairs use the same commonly available joints.
    Hands are not independently centred, rotated, translated or scaled.
    """
    xyz = np.asarray(xyz, dtype=float)
    if xyz.shape != (3, 21, 3):
        raise ValueError('Expected three 21-joint XYZ hands')
    if (not np.isfinite(shoulder_width) or shoulder_width <= 0 or
            agreement_radius <= 0 or separation_ratio <= 1 or separation_margin < 0):
        raise ValueError('Invalid scale or consensus thresholds')
    common = np.isfinite(xyz).all(-1).all(0)
    result = {'state': 'insufficient_common_joints', 'rejected_view': None,
              'retained_views': [], 'common_joints': int(common.sum()),
              'pair_distances_shoulder_widths': {}}
    if common.sum() < minimum_joints:
        return result
    distances = {p: float(np.median(np.linalg.norm(xyz[p[0], common]-xyz[p[1], common], axis=-1))/shoulder_width)
                 for p in PAIRS}
    result['pair_distances_shoulder_widths'] = {
        VIEWS[a]+'_'+VIEWS[b]: d for (a, b), d in distances.items()}
    if max(distances.values()) <= agreement_radius:
        result.update(state='three_source_consensus', retained_views=list(VIEWS))
        return result
    pair = min(PAIRS, key=distances.get)
    near = distances[pair]
    outlier = next(v for v in range(3) if v not in pair)
    far = min(distances[tuple(sorted((outlier, v)))] for v in pair)
    result.update(closest_pair=[VIEWS[v] for v in pair],
                  closest_pair_distance=near, third_min_distance=far,
                  observed_separation_ratio=far/max(near, 1e-12))
    if near > agreement_radius:
        result['state'] = 'no_agreeing_pair'
    elif far >= separation_ratio*near and far >= near+separation_margin:
        result.update(state='reject_source_candidate', rejected_view=VIEWS[outlier],
                      retained_views=[VIEWS[v] for v in pair])
    else:
        result['state'] = 'ambiguous_source_consensus'
    return result
