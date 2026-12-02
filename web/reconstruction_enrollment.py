"""Run the existing three-view pipeline on recorded, labeled application takes."""
import hashlib
import json
from pathlib import Path
import shutil
from unittest.mock import patch

import cv2
import numpy as np

from capture_preview import draw_pose
from processing import CHECKPOINTS, ClipError, atomic_json, encode_preview, file_hash, prepare_capture_recording, probe_clip
from projected import body, expand, projected, trim, visibility
from projected_gallery import ASSETS, prepare_views
from reference_skeleton import fit_pose
from retrieval_core.observations import observation_masks

PRIOR_NAME = 'rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.onnx'
PRIOR_SHA256 = '4a289c0e99d47eb595e99679d9d4a2d1def1b4241f9adcbafba44b9ff585ebcd'
ROLES = ('front', 'left', 'right')


class ReconstructionEnrollment:
    def __init__(self, processor, checkpoints):
        self.processor, self.checkpoints = processor, Path(checkpoints)
        self.prior = None

    def available(self):
        return self.processor.projected is not None and (self.checkpoints / PRIOR_NAME).is_file()

    def load_prior(self):
        if self.prior is not None:
            return self.prior
        import onnxruntime as ort
        from rtmlib import RTMPose3d
        path = self.checkpoints / PRIOR_NAME
        if not path.is_file() or file_hash(path) != PRIOR_SHA256:
            raise ClipError('The verified RTMW3D reconstruction checkpoint is missing. Install it before processing a 3D word.')
        constructor = ort.InferenceSession
        device = self.processor.device

        def session(*args, **kwargs):
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            options.log_severity_level = 3
            kwargs['sess_options'] = options
            kwargs['providers'] = ([('CUDAExecutionProvider', {'use_tf32': '0',
                'gpu_mem_limit': str(1536 * 1024**2), 'arena_extend_strategy': 'kSameAsRequested'}),
                'CPUExecutionProvider'] if device == 'cuda' else ['CPUExecutionProvider'])
            return constructor(*args, **kwargs)

        with self.processor.inference_lock, patch.object(ort, 'InferenceSession', session):
            prior = RTMPose3d(str(path), model_input_size=(288, 384), device=device)
            if device == 'cuda' and prior.session.get_providers()[0] != 'CUDAExecutionProvider':
                raise ClipError('The 3D pose model could not initialize on CUDA.')
            prior.session.disable_fallback()
            self.prior = prior
        return prior

    def extract(self, source, destination, role, progress):
        info = probe_clip(source)
        prior = self.load_prior()
        count = info['frames']
        kp = np.full((count, 133, 2), np.nan, np.float32)
        scores = np.zeros((count, 133), np.float32)
        depth = np.full((count, 133), np.nan, np.float32)
        capture = cv2.VideoCapture(str(source))
        try:
            for index in range(count):
                ok, image = capture.read()
                if not ok or image.shape[:2] != (info['height'], info['width']):
                    raise ClipError(f'The {role} video could not be decoded completely.')
                with self.processor.inference_lock:
                    boxes = self.processor.pose.det_model(image)
                    if len(boxes) > 1:
                        raise ClipError(f'More than one person appears in the {role} camera. Record one signer only.')
                    if len(boxes) == 1:
                        points, confidence = self.processor.pose.pose_model(image, bboxes=boxes)
                        raw, _, _, _ = prior(image, bboxes=boxes)
                        kp[index], scores[index], depth[index] = points[0], confidence[0], raw[0, :, 2]
                progress(stage='extracting', message=f'Extracting {role} body, hands and depth priors',
                         completed=index + 1, total=count)
            if capture.read()[0]:
                raise ClipError(f'The {role} video frame count changed during extraction.')
        finally:
            capture.release()
        provenance = dict(source_sha256=file_hash(source), models={**CHECKPOINTS, PRIOR_NAME: PRIOR_SHA256},
                          input='RGB only', inference=self.processor.inference_config)
        np.savez_compressed(destination, kp=kp, score=scores, relative_z=depth,
                            wh=np.array([info['width'], info['height']], np.int32),
                            timestamps=info['timestamps'], fps=np.float64(25.),
                            source_frame_indices=np.arange(count, dtype=np.int64),
                            provenance_json=json.dumps(provenance, sort_keys=True))

    def process(self, take, source_directory, directory, label, progress):
        if not self.available():
            raise ClipError('3D reconstruction is unavailable. Start the projected library and install its RTMW3D checkpoint.')
        directory, source_directory = Path(directory), Path(source_directory)
        native = directory / 'native' / take['id']
        sources = directory / 'sources' / take['id']
        native.mkdir(parents=True)
        sources.mkdir(parents=True)
        atomic_json(directory / 'source-manifest.json', take)
        for role in ROLES:
            view = take['views'][role]
            source = source_directory / view['file']
            if file_hash(source) != view['sha256']:
                raise ClipError(f'The original {role} recording changed. Record the take again.')
            progress(stage='preparing', message=f'Trimming one second from both ends of the {role} recording', completed=0, total=0)
            prepare_capture_recording(source, sources / f'{role}.mp4', fps=25)
            self.extract(sources / f'{role}.mp4', native / f'{role}.npz', role, progress)
        atomic_json(native / 'complete.json', dict(gloss=label, signer_id=take['signer'] or 'application'))
        poses = {}
        for role in ROLES:
            with np.load(native / f'{role}.npz', allow_pickle=False) as data:
                poses[role] = {key: data[key] for key in ('kp', 'score', 'wh', 'timestamps')}
        self.pose_preview(poses, directory, 'native.mp4')
        progress(stage='synchronizing', message='Estimating time synchronization between the three views',
                 completed=0, total=0, stage_preview=dict(key='native', title='Native pose estimation · three views', asset='native.mp4'))

        def on_stage(stage, arrays):
            if stage == 'synchronized':
                aligned = {role: dict(kp=arrays['kp'][:, i], score=arrays['score'][:, i],
                    wh=arrays['wh'][i], timestamps=arrays['timestamps'] + arrays['offsets_seconds'][i])
                    for i, role in enumerate(ROLES)}
                self.pose_preview(aligned, directory, 'synchronized.mp4')
                title, message = 'Time synchronization · three aligned views', 'Fitting cameras and resolving camera agreement'
            else:
                skeleton = body(arrays)
                if skeleton is None:
                    raise ClipError(f'The {stage} reconstruction has too few supported shoulder frames.')
                self.preview(skeleton, directory, f'{stage}.mp4')
                title, message = (('Camera agreement · before filtering', 'Running EKF and RTS motion smoothing')
                                  if stage == 'agreement' else
                                  ('Final skeleton · EKF + RTS', 'Checking reconstruction and preparing retrieval views'))
            progress(stage=stage, message=message, completed=0, total=0,
                     stage_preview=dict(key=stage, title=title, asset=f'{stage}.mp4'))

        identity = hashlib.sha256(json.dumps(dict(take=take, label=label,
            model=PRIOR_SHA256, trim_start_seconds=1., trim_end_seconds=1.), sort_keys=True).encode()).hexdigest()
        progress(stage='reconstructing', message='Synchronizing views, fitting cameras and fusing the 3D sign', completed=0, total=0)
        from signlib.reconstruct.capture import postprocess_take
        result = postprocess_take(directory, directory / 'sources', take['id'], identity,
                                  timing_method='geometry-current', on_stage=on_stage)
        if result['status'] != 'RECONSTRUCTED_DIAGNOSTIC':
            raise ClipError('This take could not produce a usable reconstruction (' + result['status'] +
                            '). Keep cameras fixed, show both hands and include a common timing marker; then record again.')
        trajectories = directory / 'takes' / take['id'] / 'fusion_trajectories.npz'
        with np.load(trajectories, allow_pickle=False) as arrays:
            skeleton = body(dict(arrays))
        if skeleton is None:
            raise ClipError('Reconstruction has too few supported shoulder frames. Record again with all cameras fixed.')
        check = visibility.check_query(trim(projected(skeleton, 0.)), 0.)
        if check['status'] == 'reject' or len(check['gates']) == 2:
            raise ClipError('The reconstructed sign has too few reliable hand/body observations. Keep hands visible and record again.')
        progress(stage='encoding', message='Preparing all 164 retrieval views and the review preview', completed=0, total=0)
        np.savez_compressed(directory / 'body.npz', **skeleton)
        prepare_views(directory, skeleton, self.processor.projected)
        shutil.copyfile(directory / 'final.mp4', directory / 'preview.mp4')
        shutil.copyfile(trajectories, directory / 'fusion_trajectories.npz')
        for role in ROLES:
            shutil.copyfile(sources / f'{role}.mp4', directory / f'{role}.mp4')
        warnings = ['Camera timing and fitted geometry are estimates. Review the reconstructed motion before publishing.']
        if not result['camera_stable']:
            warnings.append('Camera fitting used a fallback solution; inspect the turned skeleton carefully.')
        warnings.extend(check['reasons'])
        review = dict(label=label, frames=len(skeleton['times']), duration=float(skeleton['times'][-1] - skeleton['times'][0]),
                      warnings=warnings, reconstruction=result,
                      model_run_id=self.processor.projected.run_id, source_hashes={r: take['views'][r]['sha256'] for r in ROLES},
                      trim_start_seconds=1., trim_end_seconds=1.,
                      input_conversion='One second trimmed from each end, then 25 FPS processing copies with lossless video encoding; originals retained. Repeated frames are not independent observations.')
        atomic_json(directory / 'review.json', review)
        return dict(review, hashes={name: file_hash(directory / name) for name in ASSETS})

    def pose_preview(self, views, directory, filename):
        views = {role: dict(view, score=np.where(observation_masks(
            view['kp'], view['score'], view['wh'], self.processor.recognizer.config)[1], view['score'], 0))
            for role, view in views.items()}
        temporary = directory / (filename + '.raw.mp4')
        writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*'mp4v'), 25., (1440, 480))
        if not writer.isOpened():
            raise ClipError('Could not create the three-view pose preview.')
        try:
            for index in range(max(len(view['kp']) for view in views.values())):
                panels = []
                for role in ROLES:
                    view = views[role]
                    panel = np.full((480, 480, 3), 28, np.uint8)
                    if index < len(view['kp']):
                        scale = min(464 / view['wh'][0], 432 / view['wh'][1])
                        offset = (np.array([480, 432]) - view['wh'] * scale) / 2 + [0, 40]
                        panel = draw_pose(panel, view['kp'][index] * scale + offset,
                                          view['score'][index], self.processor.recognizer.config)
                        title = f"{role.title()} | {view['timestamps'][index]:.2f} s"
                    else:
                        title = role.title() + ' | no frame'
                    cv2.putText(panel, title, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, .6, (235, 235, 235), 1, cv2.LINE_AA)
                    panels.append(panel)
                writer.write(np.concatenate(panels, axis=1))
        finally:
            writer.release()
        encode_preview(temporary, directory / filename)
        temporary.unlink()

    def preview(self, skeleton, directory, filename='preview.mp4'):
        from signlib.projection import project
        points, valid = expand(skeleton)
        poses = [fit_pose(project(points, yaw, skeleton['distance']), valid, skeleton['times']) for yaw in (0., 60.)]
        frames = [np.asarray(pose['kp'], dtype=float) for pose in poses]
        temporary = directory / (filename + '.raw.mp4')
        writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*'mp4v'),
                                 1 / float(np.median(np.diff(skeleton['times']))), (1280, 400))
        if not writer.isOpened():
            raise ClipError('Could not create the 3D review preview.')
        try:
            for index in range(len(skeleton['times'])):
                panels = []
                for panel, title in zip(frames, ('Front', 'Turned 60 degrees')):
                    image = np.full((400, 640, 3), 28, np.uint8)
                    score = np.isfinite(panel[index]).all(-1).astype(float)
                    image = draw_pose(image, panel[index], score, self.processor.recognizer.config)
                    cv2.putText(image, title, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, .65, (235, 235, 235), 1, cv2.LINE_AA)
                    panels.append(image)
                writer.write(np.concatenate(panels, axis=1))
        finally:
            writer.release()
        encode_preview(temporary, directory / filename)
        temporary.unlink()
