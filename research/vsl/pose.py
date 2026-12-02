"""Stage `pose`: native-frame RTMW whole-body 2D pose and the RTMW3D relative-depth prior for every clip.

Per frame: YOLOX-m person boxes -> RTMW-X (133 COCO-WholeBody keypoints, source pixels); the highest-scoring
person is kept; RTMW3D-X is run in that person's box for relative Z. Every native frame and its
presentation timestamp are kept (no resampling). FP32 on CUDA, TF32 off.

Output: data/native/<view>/<take>.npz with kp, score, wh, fps, timestamps, source_frame_indices, boxes,
person_count, full_image_fallback, rgb3d_kp, relative_z, rgb3d_score, provenance_json.

Multi-GPU: one worker process per (GPU, slot); clips are sharded round-robin. Each GPU can host several
workers (--per-gpu) to overlap video decoding with inference. Finished clips are skipped, so a run resumes.
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from fractions import Fraction
from pathlib import Path

import numpy as np

from .data import clips as load_clips, read_video
from .paths import DATA

NATIVE = DATA / 'native'
SCHEMA = 'native-rgb-independent-stages-v2'
MODELS = {  # rtmlib checkpoints (downloaded to ~/.cache/rtmlib/hub/checkpoints by rtmlib on first use)
    'det': ('yolox_m_8xb8-300e_humanart-c2c7a14a.onnx', '3dea6513388889f0fff4b77bf7a26013600321b9eb9ceb0e9a400a82572f5f23'),
    'pose': ('rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.onnx', 'bd033156e5104c4f5d2edfe0453e02661e30a2f3da453ec93c8764d561b83054'),
    'rgb3d': ('rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.onnx', '4a289c0e99d47eb595e99679d9d4a2d1def1b4241f9adcbafba44b9ff585ebcd'),
}
DEFAULT_MODELS = Path.home() / '.cache/rtmlib/hub/checkpoints'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def output_path(clip):
    return NATIVE / clip['view'] / f"{clip['take']}.npz"


def load_models(models=DEFAULT_MODELS, device='cuda', gpu_mem_gb=1.5):
    """(whole-body 2D, RTMW3D prior, model identity). device='cpu' runs ONNX Runtime on CPU instead."""
    import cv2
    import onnxruntime as ort
    import rtmlib
    cv2.setNumThreads(1)
    paths = {k: Path(models) / name for k, (name, _) in MODELS.items()}
    for k, p in paths.items():
        if sha(p) != MODELS[k][1]:
            raise ValueError(f'checkpoint {p} differs from the published model')
    cls = getattr(rtmlib, 'RTMW', None) or rtmlib.Wholebody
    whole = cls(det=str(paths['det']), pose=str(paths['pose']), det_input_size=(640, 640), pose_input_size=(288, 384),
                backend='onnxruntime', device='cpu', to_openpose=False)
    prior = rtmlib.RTMPose3d(str(paths['rgb3d']), model_input_size=(288, 384), device='cpu')
    if device == 'cuda':
        if hasattr(ort, 'preload_dlls'):
            ort.preload_dlls()
        if 'CUDAExecutionProvider' not in ort.get_available_providers():
            raise RuntimeError('onnxruntime-gpu with CUDA is required (or pass --device cpu)')
        provider = {'device_id': '0', 'gpu_mem_limit': str(int(gpu_mem_gb * 1024 ** 3)), 'arena_extend_strategy': 'kSameAsRequested',
                    'cudnn_conv_algo_search': 'HEURISTIC', 'cudnn_conv_use_max_workspace': '0', 'use_tf32': '0'}
        for tool, path in ((whole.det_model, paths['det']), (whole.pose_model, paths['pose']), (prior, paths['rgb3d'])):
            options = ort.SessionOptions()
            options.intra_op_num_threads, options.inter_op_num_threads, options.log_severity_level = 2, 1, 3
            tool.session = ort.InferenceSession(str(path), sess_options=options,
                                                providers=[('CUDAExecutionProvider', provider), 'CPUExecutionProvider'])
            tool.session.disable_fallback()
            tool.device = 'cuda'
            if tool.session.get_providers()[0] != 'CUDAExecutionProvider':
                raise RuntimeError(f'CUDA initialization failed for {path.name}')
    from importlib.metadata import version
    identity = {'rtmlib': version('rtmlib'), 'onnxruntime': ort.__version__, 'device': device,
                'precision': 'FP32; TF32 disabled', 'models': {k: {'name': n, 'sha256': h} for k, (n, h) in MODELS.items()}}
    return whole, prior, identity


def probe(source, clip):
    result = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_frames', '-show_streams',
                             '-show_entries', 'stream=width,height,avg_frame_rate:frame=best_effort_timestamp_time',
                             '-of', 'json', str(source)], capture_output=True, text=True, check=True, timeout=120)
    data = json.loads(result.stdout)
    times = np.array([float(f['best_effort_timestamp_time']) for f in data['frames']], np.float64)
    stream = data['streams'][0]
    fps = float(Fraction(stream['avg_frame_rate']))
    if not len(times) or not np.isfinite(times).all() or not (np.diff(times) > 0).all() or fps <= 0:
        raise ValueError('invalid presentation timestamps')
    flags = dict(metadata_fps_mismatch=not np.isclose(fps, clip['fps']), metadata_frame_count_mismatch=len(times) != clip['frames'],
                 nonuniform_pts=not np.allclose(np.diff(times), 1 / fps, atol=1e-5, rtol=0))
    return times, fps, (stream['width'], stream['height']), flags


def infer(whole, prior, source, times, fps, wh):
    import cv2
    n = len(times)
    out = dict(kp=np.full((n, 133, 2), np.nan, np.float32), score=np.zeros((n, 133), np.float32), wh=np.array(wh, np.int32),
               fps=np.float64(fps), timestamps=times, source_frame_indices=np.arange(n, dtype=np.int64),
               boxes=np.full((n, 4), np.nan, np.float32), person_count=np.zeros(n, np.int32),
               full_image_fallback=np.zeros(n, bool), rgb3d_kp=np.full((n, 133, 2), np.nan, np.float32),
               relative_z=np.full((n, 133), np.nan, np.float32), rgb3d_score=np.zeros((n, 133), np.float32))
    cap = cv2.VideoCapture(str(source))
    try:
        for i in range(n):
            ok, image = cap.read()
            if not ok or image.shape[:2] != (wh[1], wh[0]):
                raise ValueError('decode / dimension mismatch')
            boxes = whole.det_model(image)
            points, scores = whole.pose_model(image, bboxes=boxes)
            out['person_count'][i] = len(boxes)
            if len(points):
                best = int(np.nanmean(scores, axis=1).argmax())
                box = boxes[best] if len(boxes) else [0, 0, wh[0], wh[1]]
                out['kp'][i], out['score'][i], out['boxes'][i] = points[best], scores[best], box
                out['full_image_fallback'][i] = not len(boxes)
                raw, s3, _, xy = prior(image, bboxes=[box])
                out['rgb3d_kp'][i], out['relative_z'][i], out['rgb3d_score'][i] = xy[0], raw[0, :, 2], s3[0]
        if cap.read()[0]:
            raise ValueError('extra decoded frames')
    finally:
        cap.release()
    if not np.isfinite(out['score']).all() or not np.isfinite(out['rgb3d_score']).all():
        raise ValueError('nonfinite confidence')
    return out


def extract_clip(whole, prior, identity, clip, tmp):
    target = output_path(clip)
    raw = read_video(clip)
    source = Path(tmp) / 'clip.mp4'
    source.write_bytes(raw)
    times, fps, wh, flags = probe(source, clip)
    arrays = infer(whole, prior, source, times, fps, wh)
    provenance = dict(schema=SCHEMA, source_sha256=hashlib.sha256(raw).hexdigest(), source_bytes=clip['bytes'],
                      archive=clip['archive'], archive_member=clip['member'], archive_crc32=clip['crc32'],
                      metadata={k: clip[k] for k in ('take', 'view', 'signer', 'gloss', 'frames', 'fps')}, model=identity,
                      native_all_frames=True, timestamp_flags=flags, input='RGB only; no depth map',
                      score_semantics='Unbounded SimCC peaks')
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.stem + '.partial.npz')
    np.savez_compressed(partial, **arrays, provenance_json=json.dumps(provenance, sort_keys=True, ensure_ascii=False))
    partial.replace(target)
    return len(times)


def worker(rank, world, keys, models, device, gpu_mem_gb):
    clips = load_clips()
    todo = [k for i, k in enumerate(keys) if i % world == rank and not output_path(clips[k]).exists()]
    if not todo:
        return
    whole, prior, identity = load_models(models, device, gpu_mem_gb)
    started, frames = time.time(), 0
    with tempfile.TemporaryDirectory() as tmp:
        for n, key in enumerate(todo, 1):
            try:
                frames += extract_clip(whole, prior, identity, clips[key], tmp)
            except Exception as error:
                err = NATIVE / 'errors' / f"{key.replace('/', '_')}.json"
                err.parent.mkdir(parents=True, exist_ok=True)
                err.write_text(json.dumps({'key': key, 'error': str(error), 'traceback': traceback.format_exc()}))
            if n % 50 == 0 or n == len(todo):
                print(f'[worker {rank}] {n}/{len(todo)} clips, {frames / (time.time() - started):.1f} frames/s', flush=True)


def run(keys=None, gpus=('0',), per_gpu=1, models=DEFAULT_MODELS, device='cuda', gpu_mem_gb=1.5, python=sys.executable, log=print):
    """Extract every catalogued clip (or `keys`), one subprocess per GPU slot. `python`: an interpreter with
    rtmlib and onnxruntime(-gpu), if the calling one lacks them."""
    clips = load_clips()
    keys = sorted(clips) if keys is None else list(keys)
    slots = [g for g in gpus for _ in range(per_gpu)] if device == 'cuda' else [None] * per_gpu
    todo = sum(not output_path(clips[k]).exists() for k in keys)
    log(f'{todo} of {len(keys)} clips to extract on {len(slots)} worker(s)')
    jobs = Path(tempfile.mkdtemp()) / 'keys.json'
    jobs.write_text(json.dumps(keys))
    procs = []
    for rank, gpu in enumerate(slots):
        env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
        if gpu is not None:
            env['CUDA_VISIBLE_DEVICES'] = str(gpu)
        code = (f'import json; from vsl import pose; pose.worker({rank}, {len(slots)}, json.load(open({str(jobs)!r})), '
                f'{str(models)!r}, {device!r}, {gpu_mem_gb})')
        procs.append(subprocess.Popen([python, '-c', code], env=env))
    failed = [p.wait() for p in procs]
    errors = list((NATIVE / 'errors').glob('*.json')) if (NATIVE / 'errors').exists() else []
    log(f'done; worker exit codes {failed}; {len(errors)} clip error file(s) in {NATIVE / "errors"}')


def native_from_video(path, whole, prior):
    """Native pose payload of any video file (for recognising a new clip)."""
    clip = {'fps': 25.0, 'frames': -1}  # metadata flags are not needed for a query
    times, fps, wh, _ = probe(path, clip)
    return infer(whole, prior, path, times, fps, wh)
