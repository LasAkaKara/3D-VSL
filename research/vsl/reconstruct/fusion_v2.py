"""Opt-in reconstruction kernel (v2). ``current_fusion.fuse_current`` is unchanged.

Fix 1 - sources are judged per take, and recovery never re-admits a rejected view:
  * views whose aligned pixels are identical to another view's -> take held;
  * a view whose two pairs disagree with the best pair across the whole take is
    excluded for the whole take;
  * near-zero three-source consensus is flagged for review;
  * every fallback draws only from *admissible* observations (take-excluded
    views removed). Removing per-frame source-rejected views too is a switch,
    off by default after holdout tests (see SOURCE_POLICY).
Fix 2 - pair recovery has hard validity limits instead of capped additive costs:
  * the third camera can veto a pair whose hand does not reproject onto it;
  * temporal and bone errors beyond hard limits make a pair ineligible;
  * optional (off by default after holdout tests): with no temporal reference,
    require third-camera confirmation; send unique pairs through the selector.
Fix 3 - the validity-guarded filter in ``hand_ekf_v2``.

Thresholds are development controls chosen from corpus statistics and the
reviewed failures; they are not validated anatomical guarantees.
"""
import warnings

import numpy as np

from .cameras import project
from .hand_ekf_v2 import DEFAULT_POLICY as EKF_POLICY, CameraInconsistent, fuse_hands_v2
from .hand_recovery import TIPS, bone_lengths, choose_pair, constrain_motion
from .ray_fallback import HANDS, PAIRS, VIEWS, restore_agreeing_pairs
from .source_consensus import classify_sources

from . import sampling as batch

SOURCE_POLICY = {
    'duplicate_pixel_tolerance': .5, 'duplicate_fraction': .9, 'duplicate_max_lag': 6,
    'exclude_min_pair_median': 1.0, 'exclude_ratio': 1.3, 'exclude_min_samples': 10,
    'suspect_consensus_fraction': .02, 'agreement_radius': .35,
    'swap_min_fit': .25, 'swap_ratio': .3,
    # Off by default: per-frame source rejections are mostly occlusion, not bad
    # clips. Blocking them lowered holdout accuracy; bad clips are handled at
    # take level (automatic exclusion, reviewed overrides, duplicate/mirror holds).
    'block_rejected_view_in_recovery': False,
}
PAIR_POLICY = {
    'third_confirm': .35, 'third_veto': .75,   # median residual / hand pixel span
    'third_min_joints': 8, 'third_min_span_pixels': 20.,
    'max_temporal_error': 4., 'max_bone_log_error': .43,
    'weight_factor': .25,
    'third_view_veto': True, 'hard_limits': True,
    # Off by default: in leave-one-camera-out tests these two cost coverage
    # (clean 99.3% -> 91.6%) and accuracy, and the filter guards already stop
    # the failures they targeted. Kept as switches for ablation.
    'require_third_when_no_reference': False, 'defer_unique_pairs': False,
}


def duplicate_view_pairs(uv, policy=SOURCE_POLICY):
    """Pairs of views whose aligned 2D detections coincide at some small lag."""
    found = []
    L = policy['duplicate_max_lag']
    for a, b in PAIRS:
        best = 0.
        for lag in range(-L, L + 1):
            A = uv[max(0, lag):len(uv) + min(0, lag), a]
            B = uv[max(0, -lag):len(uv) - max(0, lag), b]
            ok = np.isfinite(A).all(-1) & np.isfinite(B).all(-1)
            if ok.sum():
                best = max(best, float((np.linalg.norm(A - B, axis=-1)[ok] < policy['duplicate_pixel_tolerance']).mean()))
        if best >= policy['duplicate_fraction']:
            found.append([VIEWS[a], VIEWS[b]])
    return found


def take_source_verdict(decisions, policy=SOURCE_POLICY):
    names = ('front_left', 'front_right', 'left_right')
    opposite = {'front_left': 'right', 'front_right': 'left', 'left_right': 'front'}
    samples = {p: [d['pair_distances_shoulder_widths'][p] for d in decisions
                   if d['pair_distances_shoulder_widths']] for p in names}
    medians = {p: float(np.median(v)) if len(v) >= policy['exclude_min_samples'] else None for p, v in samples.items()}
    consensus = float(np.mean([d['state'] == 'three_source_consensus' for d in decisions])) if decisions else 0.
    verdict = {'pair_medians': medians, 'consensus_fraction': consensus, 'excluded_view': None, 'flags': []}
    if None not in medians.values():
        best = min(names, key=medians.get)
        others = min(medians[p] for p in names if p != best)
        if others >= policy['exclude_min_pair_median'] and others >= policy['exclude_ratio'] * medians[best]:
            verdict['excluded_view'] = opposite[best]
            verdict['flags'].append('SOURCE_VIEW_EXCLUDED')
    if verdict['excluded_view'] is None and consensus <= policy['suspect_consensus_fraction']:
        verdict['flags'].append('SOURCE_SUSPECT_LOW_CONSENSUS')
    return verdict


def third_view_check(cam, uv, admissible, k, hand, pair, X, good, policy=PAIR_POLICY):
    third = next(v for v in range(3) if v not in pair)
    obs = uv[k, third][hand]
    seen = (admissible[k, third, hand] > 0) & np.isfinite(obs).all(-1)
    use = seen & good
    if use.sum() < policy['third_min_joints']:
        return 'unavailable', None
    projected = project(**cam, xyz=X[use])[0][:, third]
    residual = float(np.nanmedian(np.linalg.norm(projected - obs[use], axis=-1)))
    span = float(np.linalg.norm(np.ptp(obs[seen], axis=0)))
    score = residual / max(span, policy['third_min_span_pixels'])
    if not np.isfinite(score) or score > policy['third_veto']:
        return 'veto', score
    return ('confirm' if score <= policy['third_confirm'] else 'inconclusive'), score


def select_pairs_v2(admissible, base, uv, cam, shoulder, times, indices, policy=PAIR_POLICY):
    """Recover hands left without measurements, from admissible observations only."""
    out = base.copy()
    baseline = batch.reconstruct(cam, uv, base)
    pairs = []
    for pair in PAIRS:
        w = admissible.copy()
        w[:, [v for v in range(3) if v not in pair]] = 0
        pairs.append(batch.reconstruct(cam, uv, w))
    records = []
    for side, hand in HANDS.items():
        reference_xyz = baseline['xyz'][:, hand]
        reference_valid = baseline['valid'][:, hand]
        reliable = ((reference_valid.sum(-1) >= 18) & reference_valid[:, 0]
                    & (reference_valid[:, TIPS].sum(-1) >= 4))
        for k in range(len(uv)):
            if (base[k][:, hand] > 0).any():
                continue
            nearby = np.flatnonzero(reliable & (np.abs(times - times[k]) <= .32))
            nearby = nearby[nearby != k]
            length_ref = np.nanmedian(bone_lengths(reference_xyz[nearby]), axis=0) if len(nearby) else None
            temporal = distance = None
            if len(nearby):
                before, after = nearby[nearby < k], nearby[nearby > k]
                if len(before) and len(after):
                    a, b = before[-1], after[0]
                    alpha = (times[k] - times[a]) / (times[b] - times[a])
                    temporal = (1 - alpha) * reference_xyz[a] + alpha * reference_xyz[b]
                    distance = min(times[k] - times[a], times[b] - times[k])
                else:
                    a = nearby[np.argmin(np.abs(times[nearby] - times[k]))]
                    temporal, distance = reference_xyz[a], abs(times[k] - times[a])
            features = []
            for p, pair in enumerate(PAIRS):
                raw = pairs[p]
                X = raw['xyz'][k, hand]
                good = raw['valid'][k, hand] & np.isfinite(X).all(-1)
                count, tips = int(good.sum()), int(good[TIPS].sum())
                f = {'pair_index': p, 'pair': [VIEWS[v] for v in pair], 'valid_joints': count,
                     'valid_tips': tips, 'eligible': False, 'cost': np.inf, 'reasons': []}
                features.append(f)
                if not (count >= 15 and good[0] and tips >= 3):
                    f['reasons'].append('incomplete')
                    continue
                projected = project(**cam, xyz=X)[0]
                residual = np.linalg.norm(projected[:, pair] - uv[k, list(pair)][:, hand].transpose(1, 0, 2), axis=-1)
                reprojection = float(np.nanmedian(residual[good]))
                cov = raw['covariance'][k, hand][good]
                uncertainty = float(np.median(np.sqrt(np.maximum(np.linalg.eigvalsh(cov)[:, -1], 0)))) / shoulder
                bone_error = None
                if length_ref is not None:
                    lengths = bone_lengths(X)
                    ok = np.isfinite(lengths) & np.isfinite(length_ref) & (length_ref > 1e-9) & (lengths > 1e-9)
                    if ok.any():
                        bone_error = float(np.median(np.abs(np.log(lengths[ok] / length_ref[ok]))))
                temporal_error = None
                if temporal is not None:
                    delta = np.linalg.norm(X - temporal, axis=-1) / shoulder
                    temporal_error = float(np.nanmedian(delta[good])) / (.05 + 2 * distance)
                third, third_score = third_view_check(cam, uv, admissible, k, hand, pair, X, good, policy)
                f.update(contributing_residual_pixels=reprojection, uncertainty_shoulder_widths=uncertainty,
                         bone_log_error=bone_error, temporal_normalized_error=temporal_error,
                         third_view=third, third_view_score=third_score)
                if third == 'veto' and policy['third_view_veto']:
                    f['reasons'].append('third_view_veto')
                if policy['hard_limits'] and temporal_error is not None and temporal_error > policy['max_temporal_error']:
                    f['reasons'].append('temporal_limit')
                if policy['hard_limits'] and bone_error is not None and bone_error > policy['max_bone_log_error']:
                    f['reasons'].append('bone_limit')
                if policy['require_third_when_no_reference'] and temporal_error is None and third != 'confirm':
                    f['reasons'].append('no_reference_without_third_view_confirmation')
                if f['reasons']:
                    continue
                f['eligible'] = True
                f['cost'] = float((5 - tips) + .05 * (21 - count) + .25 * min(reprojection / 10, 4)
                                  + .25 * min(uncertainty / .05, 4) + .5 * min((bone_error or 0) / .35, 4)
                                  + .25 * min(temporal_error or 0, 4))
            selected = choose_pair(features)
            record = {'slot': k, 'frame': int(indices[k]) + 1, 'hand': side, 'state': 'ambiguous_or_unsupported',
                      'selected_pair': None, 'features': features}
            if selected is not None:
                good = pairs[selected]['valid'][k, hand]
                for v in PAIRS[selected]:
                    out[k, v, hand[good]] = admissible[k, v, hand[good]] * policy['weight_factor']
                record.update(state='best_pair_restored', selected_pair=[VIEWS[v] for v in PAIRS[selected]])
            records.append(record)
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
    return out, records


def vertical_signature(uv_view):
    """Elbow/wrist heights below the shoulder line, in torso lengths, [T,4].

    All three cameras sit near signer height, so vertical arm motion is roughly
    shared across views; horizontal motion is not.
    """
    sh = (uv_view[:, 5] + uv_view[:, 6]) / 2
    hip = (uv_view[:, 11] + uv_view[:, 12]) / 2
    torso = np.nanmedian(np.linalg.norm(sh - hip, axis=-1))
    if not np.isfinite(torso) or torso <= 0:
        return None
    return (uv_view[:, [7, 8, 9, 10], 1] - sh[:, None, 1]) / torso


def hand_label_swap_views(uv, policy=SOURCE_POLICY):
    """Views whose left/right arm labels fit the other two views only when swapped.

    That pattern indicates a mirrored clip (or a detector that swaps sides for
    the whole clip); a mirrored image cannot be triangulated, so the take is held.
    """
    sigs = [vertical_signature(uv[:, v]) for v in range(3)]
    if any(s is None for s in sigs):
        return []
    found = []
    for b in range(3):
        with np.errstate(all='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            others = np.nanmean(np.stack([sigs[v] for v in range(3) if v != b]), 0)
        ok = np.isfinite(others).all(-1) & np.isfinite(sigs[b]).all(-1)
        if ok.sum() < 10:
            continue
        fit = float(np.sqrt(np.mean((sigs[b][ok] - others[ok]) ** 2)))
        swapped = float(np.sqrt(np.mean((sigs[b][ok][:, [1, 0, 3, 2]] - others[ok]) ** 2)))
        if fit > policy['swap_min_fit'] and swapped < policy['swap_ratio'] * fit:
            found.append({'view': VIEWS[b], 'fit': fit, 'swapped_fit': swapped})
    return found


def fuse_v2(z, uv, override=None, filter='v2', ekf_policy=None, pair_policy=None, source_policy=None):
    """Returns (arrays or None, decisions, diagnostics, scales, flags).

    ``override`` is a reviewed per-take source decision, e.g.
    ``{'action': 'hold', 'reason': ...}`` or ``{'action': 'exclude', 'view': 'right', ...}``.
    A reviewed exclusion replaces the automatic take-level verdict.
    """
    pair_policy = dict(PAIR_POLICY, **(pair_policy or {}))
    source_policy = dict(SOURCE_POLICY, **(source_policy or {}))
    cam = {k: z[k] for k in ('K', 'R', 't')}
    original = np.asarray(z['ungated_observation_weights'], float)
    flags = []
    if override is not None and override['action'] == 'hold':
        return None, {'override': override}, {}, {}, ['HOLD_REVIEWED_SOURCE']
    duplicates = duplicate_view_pairs(uv)
    if duplicates:
        return None, {'duplicate_views': duplicates}, {}, {}, ['HOLD_DUPLICATE_VIEWS']
    swapped = hand_label_swap_views(uv)
    if swapped and (override is None or override['view'] not in [s['view'] for s in swapped]):
        return None, {'hand_label_swap': swapped}, {}, {}, ['HOLD_HAND_LABEL_SWAP']
    raw = batch.reconstruct(cam, uv, original)
    widths = np.linalg.norm(raw['xyz'][:, 5] - raw['xyz'][:, 6], axis=-1)
    motion_scale = float(np.nanmedian(widths))
    gate_scale = float(np.nanmedian(widths[z['indices'] % 5 < 3]))
    if not np.isfinite([motion_scale, gate_scale]).all() or min(motion_scale, gate_scale) <= 0:
        raise ValueError('No finite positive shoulder scale')
    source_decisions = []
    for k, index in enumerate(z['indices']):
        for side, hand in HANDS.items():
            d = classify_sources(z['aligned_source_xyz'][k][:, hand], gate_scale)
            d.update(slot=k, frame=int(index) + 1, hand=side)
            source_decisions.append(d)
    verdict = take_source_verdict(source_decisions)
    if override is not None and override['action'] == 'exclude':
        verdict.update(excluded_view=override['view'], automatic_excluded_view=verdict['excluded_view'],
                       flags=['SOURCE_VIEW_EXCLUDED_REVIEWED'], override=override)
    flags += verdict['flags']
    admissible = original.copy()
    strict = original.copy()
    excluded = verdict['excluded_view']
    if excluded is not None:
        e = VIEWS.index(excluded)
        admissible[:, e] = 0
        strict[:, e] = 0
        keep = '_'.join(v for v in VIEWS if v != excluded)
    for d in source_decisions:
        k, hand = d['slot'], HANDS[d['hand']]
        if excluded is not None:
            distance = d['pair_distances_shoulder_widths'].get(keep)
            if distance is None or distance > SOURCE_POLICY['agreement_radius']:
                strict[k][:, hand] = 0
            d['take_level_state'] = 'two_source_after_exclusion'
            continue
        if d['state'] == 'reject_source_candidate':
            v = VIEWS.index(d['rejected_view'])
            strict[k, v, hand] = 0
            if source_policy['block_rejected_view_in_recovery']:
                admissible[k, v, hand] = 0      # recovery may not re-admit it
        elif d['state'] != 'three_source_consensus':
            strict[k][:, hand] = 0
    initial = batch.reconstruct(cam, uv, strict)
    for d in source_decisions:
        k, hand = d['slot'], HANDS[d['hand']]
        good = initial['valid'][k, hand]
        d['geometry_supported'] = bool(good.sum() >= 15 and good[0])
        if not d['geometry_supported']:
            strict[k][:, hand] = 0
    pairs = []
    for pair in PAIRS:
        w = admissible.copy()
        w[:, [v for v in range(3) if v not in pair]] = 0
        pairs.append(batch.reconstruct(cam, uv, w))
    valid = np.stack([p['valid'] for p in pairs])
    pair_xyz = np.stack([p['xyz'] for p in pairs])
    agreement, agreement_decisions = restore_agreeing_pairs(admissible, strict, valid, pair_xyz, gate_scale)
    for d in agreement_decisions:
        if d['state'] == 'fallback_pair' and pair_policy['defer_unique_pairs']:
            # Unique pairs are re-validated by the v2 selector below.
            agreement[d['slot']][:, HANDS[d['hand']]] = strict[d['slot']][:, HANDS[d['hand']]]
            d['state'] = 'deferred_to_v2_selection'
    restored = batch.reconstruct(cam, uv, agreement)
    for d in agreement_decisions:
        if d['state'] != 'fallback_agreeing_pairs':
            continue
        k, hand = d['slot'], HANDS[d['hand']]
        good = restored['valid'][k, hand] & (agreement[k][:, hand] > 0).any(0)
        if good.sum() < 15 or not good[0]:
            agreement[k][:, hand] = 0
            d['state'] = 'agreement_post_geometry_veto'
        else:
            agreement[k][:, hand[~good]] = 0
    weights, selection = select_pairs_v2(admissible, agreement, uv, cam, motion_scale,
                                         z['front__times'], z['indices'], pair_policy)
    assert not (weights > admissible + 1e-12).any(), 'v2 restored a non-admissible observation'
    init = batch.reconstruct(cam, uv, weights)
    if filter == 'legacy':
        # Ablation: v2 source/selection decisions followed by the legacy filter.
        forward, smooth, diagnostic = constrain_motion(cam, uv, weights, init, z['front__times'], motion_scale)
        accepted = diagnostic['accepted_updates']
        events = diagnostic['reinitialized'].astype(np.int8)
    else:
        try:
            forward, smooth, accepted, events = fuse_hands_v2(cam, uv, weights, init, z['front__times'], motion_scale,
                                                              policy=ekf_policy or EKF_POLICY)
        except CameraInconsistent as error:
            return None, {'camera_inconsistent': str(error)}, {}, {}, flags + ['HOLD_CAMERA_INCONSISTENT']
    arrays = dict(
        front__current_ekf=forward, front__current_rts=smooth, current_raw=init['xyz'],
        current_raw_valid=init['valid'], current_observation_weights=weights,
        current_accepted_updates=accepted, current_filter_events=events,
        admissible_observation_weights=admissible, strict_barrier_observation_weights=strict,
        agreement_observation_weights=agreement)
    decisions = {'take_source_verdict': verdict, 'source_gate': source_decisions,
                 'agreement_recovery': agreement_decisions, 'selection': selection}
    return arrays, decisions, {'ekf_policy': EKF_POLICY, 'pair_policy': PAIR_POLICY, 'source_policy': SOURCE_POLICY}, \
        {'motion_scale': motion_scale, 'gate_scale': gate_scale}, flags
