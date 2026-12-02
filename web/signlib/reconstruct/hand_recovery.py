"""Opt-in hand recovery controls, independent of learned source depth.

Candidate scores are development heuristics, not calibrated correctness
probabilities. Pair hypotheses share camera measurements and never vote.
"""
import numpy as np

from .cameras import project
from .ray_fallback import HANDS, PAIRS, VIEWS
from .review_io import EDGES

TIPS = np.array([4, 8, 12, 16, 20])
LEGACY_SELECTION_POLICY = {
    'only_zero_input_hands': True, 'minimum_joints': 15,
    'minimum_tip_count': 3, 'weight_factor': .25,
    'reference_radius_seconds': .32, 'reference_minimum_joints': 18,
    'reference_minimum_tips': 4, 'reference_uses_future': True,
    'missing_tip_cost': 1., 'missing_joint_cost': .05,
    'contributing_residual_cost': .25, 'uncertainty_cost': .25,
    'bone_cost': .5, 'temporal_cost': .25,
    'maximum_cost': 2., 'minimum_absolute_margin': .25,
    'minimum_relative_margin': .20,
    'third_camera_can_veto': False, 'thresholds_validated': False,
}
SELECTION_POLICY = dict(LEGACY_SELECTION_POLICY, minimum_absolute_margin=0., minimum_relative_margin=.15)
MOTION_POLICY = {'relative_velocity_damping_seconds': .08,
                 'damp_only_with_fewer_than_two_input_views': True,
                 'wrist_translation_retained': True,
                 'bone_reference': 'up to eight earlier reliable retained-ray samples, minimum three',
                 'bone_interval': [.65, 1.5], 'bone_correction_fraction': .75,
                 'bone_correction_only_unmeasured_child': True,
                 'bone_correction_applied': 'output regularizer after forward/RTS; not a Kalman update',
                 'thresholds_validated': False}


def choose_pair(features, minimum_absolute_margin=None, minimum_relative_margin=None):
    """Select a clear minimum-cost candidate; zero disables the absolute margin.

    Defaults implement the current 15% relative-only policy. Historical callers
    pass their frozen margins explicitly. Maximum cost and tie rejection remain
    active in either mode.
    """
    absolute = SELECTION_POLICY['minimum_absolute_margin'] if minimum_absolute_margin is None else minimum_absolute_margin
    relative = SELECTION_POLICY['minimum_relative_margin'] if minimum_relative_margin is None else minimum_relative_margin
    if not np.isfinite(absolute) or absolute < 0:
        raise ValueError('Absolute winning margin must be finite and nonnegative')
    if not np.isfinite(relative) or not 0 <= relative < 1:
        raise ValueError('Relative winning margin must lie in [0,1)')
    good = sorted((f for f in features if f['eligible'] and np.isfinite(f['cost'])),
                  key=lambda f: f['cost'])
    if not good or good[0]['cost'] > SELECTION_POLICY['maximum_cost']:
        return None
    if len(good) > 1:
        margin = good[1]['cost']-good[0]['cost']
        if margin <= 0 or margin < max(absolute,
                        relative*good[1]['cost']):
            return None
    return good[0]['pair_index']


def bone_lengths(X):
    return np.stack([np.linalg.norm(X[..., a, :]-X[..., b, :], axis=-1) for a, b in EDGES], axis=-1)


def select_conflicting_pairs(z, uv, cam, shoulder, minimum_absolute_margin=None, minimum_relative_margin=None):
    """Resolve only missing hands; retain every existing observation exactly.

Shape and timing references use the immutable agreement-policy ray hands,
never the candidate's newly selected inputs or drifting EKF predictions.
Both temporal directions are available because this is an offline pipeline.
"""
    from . import sampling as batch
    original = z['ungated_observation_weights']
    base = z.get('agreement_observation_weights', z['barrier_observation_weights'])
    out = base.copy()
    baseline = batch.reconstruct(cam, uv, base)
    pairs = []
    for pair in PAIRS:
        w = original.copy()
        w[:, [v for v in range(3) if v not in pair]] = 0
        pairs.append(batch.reconstruct(cam, uv, w))
    times = z['front__times']
    records = []
    for side, hand in HANDS.items():
        reference_xyz = baseline['xyz'][:, hand]
        reference_valid = baseline['valid'][:, hand]
        reliable = ((reference_valid.sum(-1) >= 18) & reference_valid[:, 0]
                    & (reference_valid[:, TIPS].sum(-1) >= 4))
        for k in range(len(uv)):
            if (base[k][:, hand] > 0).any():
                continue
            nearby = np.flatnonzero(reliable & (np.abs(times-times[k]) <= .32))
            nearby = nearby[nearby != k]
            length_ref = np.nanmedian(bone_lengths(reference_xyz[nearby]), axis=0) if len(nearby) else None
            # Interpolate raw reliable anchors, not EKF velocity. Missing future
            # support increases the tolerance rather than extrapolating motion.
            temporal = None
            distance = None
            if len(nearby):
                before = nearby[nearby < k]
                after = nearby[nearby > k]
                if len(before) and len(after):
                    a, b = before[-1], after[0]
                    alpha = (times[k]-times[a])/(times[b]-times[a])
                    temporal = (1-alpha)*reference_xyz[a]+alpha*reference_xyz[b]
                    distance = min(times[k]-times[a], times[b]-times[k])
                else:
                    a = nearby[np.argmin(np.abs(times[nearby]-times[k]))]
                    temporal = reference_xyz[a]
                    distance = abs(times[k]-times[a])
            features = []
            for p, pair in enumerate(PAIRS):
                raw = pairs[p]
                X = raw['xyz'][k, hand]
                good = raw['valid'][k, hand] & np.isfinite(X).all(-1)
                count = int(good.sum())
                tips = int(good[TIPS].sum())
                eligible = bool(count >= 15 and good[0] and tips >= 3)
                f = {'pair_index': p, 'pair': [VIEWS[v] for v in pair], 'valid_joints': count,
                     'valid_tips': tips, 'eligible': eligible, 'cost': np.inf}
                if eligible:
                    projected = project(**cam, xyz=X)[0]
                    residual = np.linalg.norm(projected[:, pair]-uv[k, list(pair)][:, hand].transpose(1, 0, 2), axis=-1)
                    reprojection = float(np.nanmedian(residual[good]))
                    cov = raw['covariance'][k, hand][good]
                    uncertainty = float(np.median(np.sqrt(np.maximum(np.linalg.eigvalsh(cov)[:, -1], 0))))/shoulder
                    lengths = bone_lengths(X)
                    bone_error = 0.
                    if length_ref is not None:
                        valid_bones = np.isfinite(lengths) & np.isfinite(length_ref) & (length_ref > 1e-9) & (lengths > 1e-9)
                        if valid_bones.any():
                            bone_error = float(np.median(np.abs(np.log(lengths[valid_bones]/length_ref[valid_bones]))))
                    temporal_error = 0.
                    if temporal is not None:
                        delta = np.linalg.norm(X-temporal, axis=-1)/shoulder
                        temporal_error = float(np.nanmedian(delta[good]))/(.05+2*distance)
                    cost = ((5-tips) + .05*(21-count) + .25*min(reprojection/10, 4)
                            + .25*min(uncertainty/.05, 4) + .5*min(bone_error/.35, 4)
                            + .25*min(temporal_error, 4))
                    f.update(cost=float(cost), contributing_residual_pixels=reprojection,
                             uncertainty_shoulder_widths=uncertainty,
                             bone_log_error=bone_error, temporal_normalized_error=temporal_error)
                features.append(f)
            selected = choose_pair(features, minimum_absolute_margin=minimum_absolute_margin,
                                   minimum_relative_margin=minimum_relative_margin)
            record = {'slot': k, 'frame': int(z['indices'][k])+1, 'hand': side,
                      'state': 'ambiguous_or_unsupported', 'selected_pair': None,
                      'features': features, 'reference_frames': (z['indices'][nearby]+1).tolist()}
            if selected is not None:
                good = pairs[selected]['valid'][k, hand]
                for v in PAIRS[selected]:
                    out[k, v, hand[good]] = original[k, v, hand[good]]*.25
                record.update(state='best_pair_restored', selected_pair=[VIEWS[v] for v in PAIRS[selected]],
                              valid_local_joints=np.flatnonzero(good).tolist())
            records.append(record)
    # Confidence reduction can invalidate a marginal triangulation. Apply the
    # same final geometry check as the unanimous-pair recovery.
    final = batch.reconstruct(cam, uv, out)
    for d in records:
        if d['state'] != 'best_pair_restored':
            continue
        k, hand = d['slot'], HANDS[d['hand']]
        good = final['valid'][k, hand]
        if good.sum() < 15 or not good[0]:
            out[k][:, hand] = 0
            d['state'] = 'post_geometry_veto'
        else:
            out[k][:, hand[~good]] = 0
    assert np.array_equal(out[base > 0], base[base > 0])
    return out, records


def soft_bone_bounds(xyz, raw, weights):
    """Bound unobserved finger lengths using earlier reliable ray measurements.

    Wrist positions and measured child joints are never moved. References are
    causal and frame-local; no clip-wide fitted anatomy or future template.
    This output regularizer does not update EKF covariance or estimate angles.
    """
    out = xyz.copy()
    changed = np.zeros(xyz.shape[:2], bool)
    for hand in HANDS.values():
        reliable = raw['valid'][:, hand] & ((weights[:, :, hand] > 0).sum(1) >= 2)
        measured = (weights[:, :, hand] > 0).sum(1) >= 2
        lengths = bone_lengths(raw['xyz'][:, hand])
        # EDGES lists palm edges first, then each finger chain in parent order.
        for k in range(len(out)):
            for e, (a, b) in enumerate(EDGES):
                if measured[k, b]:
                    continue
                history = np.flatnonzero(reliable[:k, a] & reliable[:k, b])[-8:]
                if len(history) < 3:
                    continue
                reference = float(np.median(lengths[history, e]))
                delta = out[k, hand[b]]-out[k, hand[a]]
                length = np.linalg.norm(delta)
                if not np.isfinite(length) or length <= 1e-12 or not np.isfinite(reference):
                    continue
                target = np.clip(length, .65*reference, 1.5*reference)
                if abs(target-length) > 1e-12:
                    out[k, hand[b]] = out[k, hand[a]]+delta/length*(.25*length+.75*target)
                    changed[k, hand[b]] = True
    return out, changed


def constrain_motion(cam, uv, weights, raw, times, shoulder):
    """Run the same observations with wrist-relative damping and soft bones."""
    from .hand_ekf import ekf_joint, fuse_pixels, projection_terms
    diagnostic = {}
    stage = {'uv': uv, 'weights': weights, 'times': times, 'xyz': raw['xyz'], 'cov': raw['covariance'],
             'contributors': raw['contributors']}
    forward, smooth, accepted = fuse_pixels(cam, stage, np.ones(len(uv), bool), shoulder,
                                           100., np.inf, restart_after_gap=True, diagnostics=diagnostic)
    P = projection_terms(cam)
    damped = np.zeros((len(uv), 133), bool)
    for hand in HANDS.values():
        wrist = forward[:, hand[0]].copy()
        for j in hand[1:]:
            trace = []
            f, s, a, r = ekf_joint(P, uv[:, :, j], weights[:, :, j], times,
                                   raw['xyz'][:, j], raw['covariance'][:, j], shoulder,
                                   100., np.inf, 3, (shoulder*1e-6)**2,
                                   trace=trace, restart_after_gap=True, gap_motion=wrist,
                                   initializer_views=raw['contributors'][:, j])
            forward[:, j], smooth[:, j], accepted[:, j] = f, s, a
            diagnostic['reinitialized'][:, j] = r
            damped[:, j] = [t.get('gap_damped', False) for t in trace]
    forward, bounded_f = soft_bone_bounds(forward, raw, weights)
    smooth, bounded_s = soft_bone_bounds(smooth, raw, weights)
    diagnostic.update(gap_damped=damped, forward_bone_corrected=bounded_f,
                      smoothed_bone_corrected=bounded_s, accepted_updates=accepted)
    return forward, smooth, diagnostic
