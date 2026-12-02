"""Fresh-take reconstruction for live three-camera captures (web capture rooms): pose-NCC or
geometry timing, camera stage, prior registration and the current fusion policy."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from . import sampling as batch
from .cameras import CameraConfig, JOINTS, VIEWS, prepare_observations
from .current_fusion import fuse_current
from .hand_ekf import TARGET
from .priors import atomic_json, digest, register_priors
from .sync_screen import screen_triple


def postprocess_take(root, source_root, take, config_id, timing_override=None, timing_method="legacy", *, on_stage=None):
    """Run camera/registration/current fusion with selected or supplied timing.

    A supplied proposal retains its review flags and is frozen before camera
    fitting. Its identity is part of checkpoint compatibility.
    """
    root, source_root = Path(root), Path(source_root)
    folder = root/'takes'/take
    folder.mkdir(parents=True, exist_ok=True)
    final = folder/'result.json'
    if timing_method not in ("legacy", "geometry-current"):
        raise ValueError("Unknown timing method")
    timing_hash = (hashlib.sha256(json.dumps(timing_override, sort_keys=True,
                   allow_nan=False).encode()).hexdigest() if timing_override is not None else None)
    if final.exists():
        result = json.loads(final.read_text())
        if result.get('config_id') != config_id:
            raise ValueError('Incompatible reconstruction checkpoint: '+take)
        if result.get('timing_override_sha256') != timing_hash:
            raise ValueError('Timing differs from reconstruction checkpoint: '+take)
        if result.get('timing_method', 'legacy') != timing_method:
            raise ValueError('Timing method differs from reconstruction checkpoint: '+take)
        return result
    started = time.perf_counter()
    result = {'take': take, 'config_id': config_id, 'strict_G1_passed': False,
              'independent_accuracy_validated': False, 'final_test_eligible': False,
              'development_data': True, 'timing_override_sha256': timing_hash,
              'timing_method': timing_method}
    try:
        inputs = json.loads((root/'native'/take/'complete.json').read_text())
        poses, priors, sources = {}, {}, {}
        for view in VIEWS:
            pp = root/'native'/take/f'{view}.npz'
            with np.load(pp, allow_pickle=False) as q:
                poses[view] = {k: q[k] for k in ('kp','score','timestamps','fps','wh','source_frame_indices')}
                priors[view] = {'relative_z': q['relative_z']}
                provenance = json.loads(str(q['provenance_json']))
            video = source_root/take/f'{view}.mp4'
            if digest(video) != provenance['source_sha256']:
                raise ValueError('Source identity mismatch: '+str(video))
            sources[view] = {'video': str(video), 'pose': str(pp),
                             'video_sha256': provenance['source_sha256'], 'pose_sha256': digest(pp)}
        result.update(gloss=inputs['gloss'], signer_id=inputs['signer_id'])
        if timing_override is None and timing_method == "geometry-current":
            from .current_timing import select_timing
            timing = select_timing(poses, source_root, take, folder)
            timing['front_referenced_candidate_frames'] = timing.get('offsets_frames')
            timing['selection_source'] = 'current_geometry_and_rgb_timing'
        elif timing_override is None:
            timing = screen_triple(poses)
        else:
            timing = dict(timing_override)
            timing.setdefault('status', 'REVIEW')
            timing['front_referenced_candidate_frames'] = timing.get('offsets_frames')
            timing['selection_source'] = 'supplied_timing_proposal'
        atomic_json(folder/'timing.json', timing)
        if timing.get('source_excluded_views'):
            result.update(status='REVIEW_SOURCE_INCOMPATIBLE',
                          source_excluded_views=timing['source_excluded_views'])
            return result
        candidates = timing['front_referenced_candidate_frames']
        if candidates is None:
            result.update(status='REVIEW_SYNC_UNSUPPORTED', timing_status=timing['status'])
            return result
        missing = [view for view in VIEWS if view not in candidates]
        if missing:
            result.update(status='REVIEW_SYNC_PARTIAL', timing_status=timing['status'],
                          missing_timing_views=missing)
            return result
        if not np.isfinite([candidates[view] for view in VIEWS]).all():
            raise ValueError('Timing offsets must be finite for all camera views')
        result['offsets_frames'] = candidates
        offsets = np.array([candidates[v] for v in VIEWS], dtype=float)/25.
        tracks = [(poses[v]['timestamps'], poses[v]['kp'], poses[v]['score']) for v in VIEWS]
        indices = np.arange(len(tracks[0][0]))
        dims = np.array([poses[v]['wh'] for v in VIEWS])
        sample = batch.align(tracks, indices, offsets, 0, development=True)
        if on_stage is not None:
            on_stage('synchronized', dict(kp=sample[0], score=sample[1], wh=dims,
                                         timestamps=tracks[0][0], offsets_seconds=offsets))
        data = prepare_observations(sample[0][:, :, JOINTS], sample[1][:, :, JOINTS],
                                    dims, indices, CameraConfig())
        camera, camera_report = batch.camera_stage(data)
        camera_report['input_support'] = data['report']
        camera_report['mask_scope'] = 'Internal calibration fit/selection masks; no recognition test split'
        atomic_json(folder/'camera.json', camera_report)
        if camera is None:
            result.update(status='REVIEW_CAMERA_UNSUPPORTED', timing_status=timing['status'])
            return result
        scales = data['report']['score95_fit_only']
        xyz_tracks, registration = register_priors(poses, priors, tracks, dims, scales, camera, offsets)
        query = tracks[0][0]-tracks[0][0][0]
        aligned = np.stack([batch.sample_track(xyz_tracks[v], query+offsets[i]-offsets[0],
                           development=True)[0] for i, v in enumerate(VIEWS)], axis=1)
        weights = batch.pose_weights(sample, dims, scales)
        arrays = dict(camera, indices=indices, offsets_seconds=offsets,
                      front__times=tracks[0][0], ungated_observation_weights=weights,
                      aligned_source_xyz=aligned, aligned_pixels=sample[0],
                      aligned_source_brackets=sample[3], aligned_source_later_fraction=sample[5])
        current, decisions, diagnostics, geometry_scales = fuse_current(arrays, sample[0], on_stage=on_stage)
        arrays.update(current)
        if on_stage is not None:
            on_stage('final', arrays)
        target = folder/'fusion_trajectories.npz'
        temp = folder/'fusion_trajectories.partial.npz'
        np.savez_compressed(temp, **arrays)
        temp.replace(target)
        meta = dict(result, schema='hand-review-v1', frame_mode='development',
                    source_root=str(root), sources=sources, tracks_file=target.name,
                    reference_view='front', views=VIEWS, active_method='current_rts',
                    methods=[{'key':'current_rts','name':'Current 15% fusion, diagnostic upstream'}],
                    source_registration=registration, geometry_scales=geometry_scales,
                    timing_policy=('Geometry timing and RGB evidence with current fallback controls'
                                   if timing_method == 'geometry-current' else
                                   'Supplied timing proposal frozen before camera fitting'
                                   if timing_override is not None else
                                   'Pose-NCC candidate frozen before camera fitting; not exposure certified'),
                    timing_override_sha256=timing_hash,
                    timing_status=timing['status'], camera_stable=bool(camera_report.get('selected_stable_refinement')),
                    confidence_normalization='Frozen internal calibration fitting-mask body scores',
                    raw_sources='Original native RGB; no depth sensor',
                    policy_file=str(root/'run_policy.json'))
        atomic_json(folder/'fusion_bundle.json', meta)
        atomic_json(folder/'decisions.json', decisions)
        atomic_json(folder/'diagnostics.json', diagnostics)
        shared = np.isfinite(sample[0][:, :, 5:11]).all((1, 2, 3))
        result.update(status='RECONSTRUCTED_DIAGNOSTIC', timing_status=timing['status'],
                      camera_stable=meta['camera_stable'], frames=len(indices),
                      shared_frames=int(shared.sum()),
                      finite_target_joint_fraction=float(np.isfinite(current['front__current_rts'][:, TARGET]).all(-1).mean()),
                      zero_input_hand_frames=current['current_temporal_only_hands'].sum(0).tolist(),
                      geometry_scales=geometry_scales)
    except Exception as error:
        import traceback
        result.update(status='FAILED_POSTPROCESS', error=f'{type(error).__name__}: {error}',
                      traceback=traceback.format_exc())
    finally:
        result['seconds'] = time.perf_counter()-started
        atomic_json(final, result)
    return result
