"""Per-hand ray fallbacks when source-prior gating leaves no inputs.

The original unique-pair policy leaves multiple candidates unresolved. An
optional extension recovers unanimously agreeing hypotheses. Neither policy
uses learned Z or manual frame lists to select fused observations. Geometry
support and pair agreement are diagnostics, not anatomical ground truth.
"""
from itertools import combinations

import numpy as np

PAIRS = tuple(combinations(range(3), 2))
VIEWS = ('front', 'left', 'right')
HANDS = {'left': np.arange(91, 112), 'right': np.arange(112, 133)}


def restore_unique_pair(original, gated, pair_valid, factor=.25, minimum_joints=15):
    """Return new weights and decisions from three fixed-camera pair reconstructions.

    ``pair_valid`` has shape [3,T,133], in front-left/front-right/left-right
    order, after all existing triangulation checks at original confidence.
    Existing measured hands are unchanged. Unsupported joints of a restored
    hand remain without measurements and can only be predicted by the filter.
    """
    original = np.asarray(original, float)
    gated = np.asarray(gated, float)
    valid = np.asarray(pair_valid, bool)
    if original.ndim != 3 or original.shape[1:] != (3, 133) or gated.shape != original.shape:
        raise ValueError('Expected matching [T,3,133] weights')
    if valid.shape != (3, len(original), 133):
        raise ValueError('Expected [3,T,133] pair validity')
    if not 0 < factor <= 1 or not 1 <= minimum_joints <= 21:
        raise ValueError('Invalid fallback parameters')
    out = gated.copy()
    decisions = []
    for k in range(len(original)):
        for side, hand in HANDS.items():
            if (gated[k][:, hand] > 0).any():
                decisions.append({'slot': k, 'hand': side, 'state': 'existing_measurements', 'pair': None})
                continue
            # A valid triangulation must also have two real, usable observations.
            supported = np.stack([valid[p, k, hand] & (original[k, a, hand] > 0) & (original[k, b, hand] > 0)
                                  for p, (a, b) in enumerate(PAIRS)])
            counts = supported.sum(-1)
            candidates = np.flatnonzero((counts >= minimum_joints) & supported[:, 0])
            d = {'slot': k, 'hand': side, 'state': 'no_supported_pair', 'pair': None,
                 'pair_valid_joints': counts.tolist(), 'pair_wrist_valid': supported[:, 0].tolist(),
                 'qualifying_pairs': [[VIEWS[v] for v in PAIRS[p]] for p in candidates]}
            if len(candidates) == 1:
                p = int(candidates[0])
                joints = hand[supported[p]]
                for v in PAIRS[p]:
                    out[k, v, joints] = original[k, v, joints] * factor
                d.update(state='fallback_pair', pair=[VIEWS[v] for v in PAIRS[p]],
                         valid_joints=joints.tolist(), weight_factor=factor)
            elif len(candidates) > 1:
                d['state'] = 'multiple_supported_pairs'
            decisions.append(d)
    return out, decisions


def restore_agreeing_pairs(original, gated, pair_valid, pair_xyz, shoulder_width,
                          factor=.25, minimum_joints=15, median_radius=.15,
                          p90_radius=.25, wrist_radius=.15, shape_radius=.15):
    """Extend unique-pair fallback with unanimous whole-hand ray agreement.

    All qualifying hypotheses must agree; pair hypotheses are not independent
    votes. Distances use a fixed shoulder scale, without aligning the hands.
    Absolute position, wrist location and wrist-relative shape are checked.
    Only common valid, individually coherent joints supply camera updates.
    Each original camera observation is restored once, never once per pair.
    Existing measurements and unique-pair behavior remain exactly unchanged.
    Thresholds are development controls, not validated anatomical guarantees.
    """
    if not np.isfinite(shoulder_width) or shoulder_width <= 0:
        raise ValueError('Invalid shoulder width')
    radii = np.array([median_radius, p90_radius, wrist_radius, shape_radius])
    if not np.isfinite(radii).all() or (radii <= 0).any():
        raise ValueError('Invalid agreement radii')
    out, decisions = restore_unique_pair(original, gated, pair_valid, factor, minimum_joints)
    original = np.asarray(original, float)
    valid = np.asarray(pair_valid, bool)
    xyz = np.asarray(pair_xyz, float)
    if xyz.shape != (3, len(original), 133, 3):
        raise ValueError('Expected [3,T,133,3] pair XYZ')
    names = [[VIEWS[v] for v in pair] for pair in PAIRS]
    for d in decisions:
        if d['state'] != 'multiple_supported_pairs':
            continue
        k, hand = d['slot'], HANDS[d['hand']]
        candidates = [names.index(pair) for pair in d['qualifying_pairs']]
        X = xyz[candidates, k][:, hand]
        common = np.isfinite(X).all(-1).all(0)
        for p in candidates:
            a, b = PAIRS[p]
            common &= valid[p, k, hand] & (original[k, a, hand] > 0) & (original[k, b, hand] > 0)
        d['agreement_common_joints'] = int(common.sum())
        if common.sum() < minimum_joints or not common[0]:
            d['agreement_state'] = 'insufficient_common_joints_or_wrist'
            continue
        distances, shapes, wrists = [], [], []
        for a, b in combinations(range(len(candidates)), 2):
            distances.append(np.linalg.norm(X[a]-X[b], axis=-1)/shoulder_width)
            shapes.append(np.linalg.norm((X[a]-X[a, 0])-(X[b]-X[b, 0]), axis=-1)/shoulder_width)
            wrists.append(float(distances[-1][0]))
        distances, shapes = np.array(distances), np.array(shapes)
        maximum_median = float(np.max(np.median(distances[:, common], axis=1)))
        maximum_p90 = float(np.max(np.quantile(distances[:, common], .90, axis=1)))
        maximum_shape = float(np.max(np.median(shapes[:, common], axis=1)))
        maximum_wrist = max(wrists)
        d.update(agreement_max_median=maximum_median, agreement_max_p90=maximum_p90,
                 agreement_max_shape_median=maximum_shape, agreement_max_wrist=maximum_wrist)
        if (maximum_median > median_radius or maximum_p90 > p90_radius or
                maximum_shape > shape_radius or maximum_wrist > wrist_radius):
            d['agreement_state'] = 'conflicting_pair_hypotheses'
            continue
        coherent = common & (distances <= p90_radius).all(0) & (shapes <= p90_radius).all(0)
        if coherent.sum() < minimum_joints or not coherent[0]:
            d['agreement_state'] = 'insufficient_coherent_joints'
            continue
        joints = hand[coherent]
        views = sorted({v for p in candidates for v in PAIRS[p]})
        for view in views:
            out[k, view, joints] = original[k, view, joints]*factor
        d.update(state='fallback_agreeing_pairs', agreement_state='unanimous_ray_agreement',
                 retained_views=[VIEWS[v] for v in views], valid_joints=joints.tolist(), weight_factor=factor)
    return out, decisions
