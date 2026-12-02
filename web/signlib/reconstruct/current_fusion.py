"""Current reconstruction kernel shared by cached replay and fresh batch jobs.

Inputs contain fixed cameras, native aligned detections and registered RGB-only
source priors. This module neither chooses timing nor certifies those inputs.
"""
import numpy as np

from .hand_recovery import select_conflicting_pairs, constrain_motion
from .ray_fallback import HANDS, PAIRS, VIEWS, restore_agreeing_pairs
from .source_consensus import classify_sources

from . import sampling as batch


def fuse_current(z, uv, *, on_stage=None):
    cam = {k: z[k] for k in ('K', 'R', 't')}
    original = z['ungated_observation_weights']
    raw = batch.reconstruct(cam, uv, original)
    if 'front__raw' in z:
        np.testing.assert_array_equal(raw['xyz'], z['front__raw'])
    widths = np.linalg.norm(raw['xyz'][:, 5]-raw['xyz'][:, 6], axis=-1)
    motion_scale = float(np.nanmedian(widths))
    gate_scale = float(np.nanmedian(widths[z['indices'] % 5 < 3]))
    if not np.isfinite([motion_scale, gate_scale]).all() or min(motion_scale, gate_scale) <= 0:
        raise ValueError('No finite positive shoulder scale for current fusion')
    strict = original.copy()
    source_decisions = []
    for k, index in enumerate(z['indices']):
        for side, hand in HANDS.items():
            d = classify_sources(z['aligned_source_xyz'][k][:, hand], gate_scale)
            d.update(slot=k, frame=int(index)+1, hand=side)
            if d['state'] == 'reject_source_candidate':
                strict[k, VIEWS.index(d['rejected_view']), hand] = 0
            elif d['state'] != 'three_source_consensus':
                strict[k][:, hand] = 0
            source_decisions.append(d)
    initial = batch.reconstruct(cam, uv, strict)
    for d in source_decisions:
        k, hand = d['slot'], HANDS[d['hand']]
        good = initial['valid'][k, hand]
        if good.sum() < 15 or not good[0]:
            strict[k][:, hand] = 0
            d['geometry_supported'] = False
        else:
            d['geometry_supported'] = True
    if 'strict_barrier_observation_weights' in z:
        np.testing.assert_array_equal(strict, z['strict_barrier_observation_weights'])
    pairs = []
    for pair in PAIRS:
        w = original.copy()
        w[:, [v for v in range(3) if v not in pair]] = 0
        pairs.append(batch.reconstruct(cam, uv, w))
    valid = np.stack([p['valid'] for p in pairs])
    pair_xyz = np.stack([p['xyz'] for p in pairs])
    agreement, agreement_decisions = restore_agreeing_pairs(original, strict, valid, pair_xyz, gate_scale)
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
    if 'agreement_observation_weights' in z:
        np.testing.assert_array_equal(agreement, z['agreement_observation_weights'])
    inputs = dict(z, agreement_observation_weights=agreement, barrier_observation_weights=agreement,
                  fallback_pair_xyz=pair_xyz, fallback_pair_valid=valid)
    weights, selection_decisions = select_conflicting_pairs(inputs, uv, cam, motion_scale)
    init = batch.reconstruct(cam, uv, weights)
    if on_stage is not None:
        on_stage('agreement', dict(z, front__current_rts=init['xyz'],
            current_observation_weights=weights,
            current_temporal_only_hands=np.stack([~(weights[:, :, h] > 0).any((1, 2))
                                                  for h in HANDS.values()], axis=1)))
    forward, smooth, diagnostic = constrain_motion(cam, uv, weights, init, z['front__times'], motion_scale)
    accepted = diagnostic.pop('accepted_updates')
    segments = np.cumsum(diagnostic['reinitialized'], axis=0)
    segments[~np.isfinite(forward).all(-1)] = -1
    arrays = dict(
        front__current_ekf=forward, front__current_rts=smooth,
        current_raw=init['xyz'], current_raw_valid=init['valid'],
        current_raw_covariance=init['covariance'], current_observation_weights=weights,
        current_accepted_updates=accepted, current_reinitialized=diagnostic['reinitialized'],
        current_segment_ids=segments,
        current_temporal_only_hands=np.stack([~(weights[:, :, h] > 0).any((1, 2))
                                              for h in HANDS.values()], axis=1),
        strict_barrier_observation_weights=strict, agreement_observation_weights=agreement,
        barrier_observation_weights=weights, fallback_pair_xyz=pair_xyz, fallback_pair_valid=valid)
    decisions = {'source_gate': source_decisions, 'agreement_recovery': agreement_decisions,
                 'selection': selection_decisions}
    return arrays, decisions, diagnostic, {'motion_scale': motion_scale, 'gate_scale': gate_scale}
