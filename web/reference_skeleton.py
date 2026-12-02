"""Read the actual winning skeleton; never accept arbitrary template/file paths."""
from collections import OrderedDict
import hashlib
import io
import json
from pathlib import Path
import threading
import zipfile

import numpy as np
from processing import ClipError
from retrieval_core.observations import observation_masks


def fit_pose(points, valid, timestamps):
    points, valid = points.copy(), valid.copy()
    keep = np.r_[np.arange(13), np.arange(91, 133)]
    shown = np.zeros_like(valid); shown[:, keep] = valid[:, keep]
    shown &= np.isfinite(points).all(-1)
    if not shown.any():
        raise ClipError('The matched reference has no displayable skeleton.')
    observed = points[shown]
    lower, upper = observed.min(0), observed.max(0)
    scale = float(np.min(np.array([592., 352.]) / np.maximum(upper-lower, 1e-6)))
    points = (points-(lower+upper)/2)*scale + [320., 200.]
    rendered = points.astype(object); rendered[~np.broadcast_to(shown[..., None], points.shape)] = None
    return {'timestamps': (timestamps-timestamps[0]).tolist(), 'wh': [640, 400], 'kp': rendered.tolist()}


class ReferenceSkeletons:
    def __init__(self, processor):
        self.processor = processor
        self.cache = OrderedDict()
        self.lock = threading.Lock()

    def get(self, result, rank):
        if not 1 <= rank <= min(5, len(result.get('ranking', []))):
            raise ClipError('Choose one of this capture\'s Top-5 references.')
        candidate = result['ranking'][rank-1]
        backend, take = result.get('backend', 'native'), candidate['template_take']
        yaw = float(result.get('quality', {}).get('projection_yaw_degrees') or 0.)
        key = (result['model_run_id'], backend, take, yaw)
        with self.lock:
            if candidate.get('template_source') == 'application_projected':
                engine = getattr(self.processor, 'projected', None)
                gallery = getattr(engine, 'application_gallery', None)
                if gallery is None:
                    raise ClipError('The reconstructed 3D library is unavailable on this server.')
                gallery.body(take)
            if candidate.get('template_source') == 'application' and self.processor.application_gallery.asset(take, 'pose.json') is None:
                self.cache.pop(key, None)
                raise ClipError('This saved reference was removed or replaced.')
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
            payload = self.load(result, candidate, yaw)
            payload.update(label=candidate['label'], template_take=take, backend=backend,
                           notice='Full reference skeleton. Playback is normalized in time; it is not a DTW alignment.')
            self.cache[key] = payload
            while len(self.cache) > 16:
                self.cache.popitem(last=False)
            return payload

    def load(self, result, candidate, yaw):
        take = candidate['template_take']
        if result.get('backend') == 'projected':
            from projected import ROOT, body, expand, sha
            from signlib.projection import project
            engine = getattr(self.processor, 'projected', None)
            if engine is None or engine.run_id != result['model_run_id']:
                raise ClipError('This reference belongs to a different model deployment.')
            row = next((row for row in engine.records if row['take'] == take), None)
            if row is None:
                raise ClipError('Matched reference is not available in this deployment.')
            if row.get('source') == 'application_projected':
                skeleton = engine.application_gallery.body(take)
            else:
                path = (ROOT / row['bank'] / row['path']).resolve()
                if not path.is_relative_to(ROOT) or sha(path) != row['sha256']:
                    raise ClipError('Matched reference skeleton differs from its verified source.')
                with np.load(path, allow_pickle=False) as arrays:
                    source = {key: arrays[key] for key in ('front__current_rts', 'current_observation_weights', 'current_temporal_only_hands', 'front__times')}
                skeleton = body(source)
            if skeleton is None:
                raise ClipError('Matched reference skeleton is unavailable.')
            points, valid = expand(skeleton)
            payload = fit_pose(project(points, yaw, skeleton['distance']), valid, skeleton['times'])
            payload.update(projection_yaw_degrees=yaw, representation='Projected reconstructed 3D')
            return payload
        core = self.processor.recognizer
        if core.bundle['run_id'] != result['model_run_id']:
            raise ClipError('This reference belongs to a different model deployment.')
        if candidate.get('template_source') == 'application':
            path = self.processor.application_gallery.asset(take, 'pose.json')
            if path is None:
                raise ClipError('This saved reference was removed or replaced.')
            saved = json.loads(path.read_text())
            points = np.array(saved['kp'], dtype=float)
            return dict(fit_pose(points, np.isfinite(points).all(-1), np.array(saved['timestamps'])), representation='Saved 2D skeleton')
        row = next((row for row in core.templates if row['take'] == take), None)
        if row is None or not row.get('cache'):
            raise ClipError('Matched native reference is unavailable.')
        root = core.root
        path = (root / row['cache']['archive']).resolve()
        if not path.is_relative_to(root):
            raise ClipError('Matched native reference is unavailable.')
        with zipfile.ZipFile(path) as archive:
            member = archive.getinfo(row['cache']['member'])
            if member.file_size > 50*1024*1024:
                raise ClipError('Matched reference skeleton is too large.')
            raw = archive.read(member)
        if hashlib.sha256(raw).hexdigest() != row['cache']['output_sha256']:
            raise ClipError('Matched native reference differs from its verified source.')
        with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
            points, valid, _, _ = observation_masks(arrays['kp'], arrays['score'], arrays['wh'], core.config)
            return dict(fit_pose(points, valid, arrays['timestamps']), representation='Native 2D skeleton')
