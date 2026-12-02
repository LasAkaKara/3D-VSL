"""Reviewed 3D additions, encoded with the frozen projected deployment metrics."""
import copy
from datetime import datetime, timezone
from pathlib import Path
import shutil
import uuid

import numpy as np

from gallery import GalleryConflict, GalleryStore, normalize_label
from processing import ClipError, file_hash
from projected import CHANNELS, channel, pack, projected, transform, trim, visibility
from projected_views import GATES, YAWS, view_key

ASSETS = ('body.npz', 'views.npz', 'review.json', 'source-manifest.json',
          'fusion_trajectories.npz', 'preview.mp4', 'front.mp4', 'left.mp4', 'right.mp4')


def feature_key(yaw, gates, name):
    return view_key(yaw, gates) + ':' + name


def prepare_views(directory, skeleton, engine):
    values = {}
    for yaw in YAWS:
        descriptor = trim(projected(skeleton, float(yaw)))
        if descriptor is None or len(descriptor['features']) < 4:
            raise ClipError('Reconstruction has too few reliable body frames. Keep shoulders and hands visible and record again.')
        for gates in GATES:
            metric = engine.gated_metrics[gates] if gates else engine.metric
            gated = visibility.gate(descriptor, gates)
            for name, dimensions in CHANNELS.items():
                if name in metric:
                    payload = transform(channel(gated, dimensions), metric[name])
                    if not np.isfinite(payload['features']).all():
                        raise ClipError('Reconstruction produced invalid retrieval features. Record again.')
                    values[feature_key(yaw, gates, name)] = payload['features']
    np.savez_compressed(Path(directory) / 'views.npz', **values)


class ProjectedEnrollmentGallery(GalleryStore):
    def __init__(self, root, engine, read_only=False):
        self.engine = engine
        super().__init__(root, {'run_id': engine.run_id,
                               'deployment_sha256': engine.manifest['artifacts']['deployment.pkl'],
                               'encoding': 'projected-application-views-v1'}, read_only)

    def label(self, value):
        label = normalize_label(value)
        with self.lock:
            known = list(self.engine.labels) + [row['label'] for row in self.snapshot[0]['entries']]
            return next((item for item in known if item.casefold() == label.casefold()), label)

    def build_snapshot(self, manifest):
        bodies, encoded, labels = {}, [], set()
        for entry in manifest['entries']:
            if (not self.valid_id(entry['id']) or normalize_label(entry['label']) != entry['label'] or
                    entry['label'].casefold() in labels or set(entry['hashes']) != set(ASSETS)):
                raise ValueError('Invalid reconstructed application template manifest')
            labels.add(entry['label'].casefold())
            directory = self.root / 'templates' / entry['id']
            for name, expected in entry['hashes'].items():
                if file_hash(directory / name) != expected:
                    raise ValueError('Reconstructed application template integrity check failed')
            with np.load(directory / 'body.npz', allow_pickle=False) as data:
                skeleton = {key: data[key] for key in ('points', 'valid', 'times', 'distance')}
            points, valid, times = (skeleton[key] for key in ('points', 'valid', 'times'))
            if (points.shape != (len(times), 55, 3) or valid.shape != points.shape[:2] or
                    len(times) < 4 or not np.isfinite(points).all() or not np.isfinite(times).all() or
                    not (np.diff(times) > 0).all() or not np.isfinite(skeleton['distance']) or skeleton['distance'] <= 0):
                raise ValueError('Invalid reconstructed application skeleton')
            bodies[entry['id']] = skeleton
            with np.load(directory / 'views.npz', allow_pickle=False) as data:
                arrays = {key: data[key] for key in data.files}
            expected = set()
            for yaw in YAWS:
                for gates in GATES:
                    metric = self.engine.gated_metrics[gates] if gates else self.engine.metric
                    lengths = set()
                    for name, matrix in metric.items():
                        key = feature_key(yaw, gates, name)
                        expected.add(key)
                        value = arrays.get(key)
                        if (value is None or value.ndim != 2 or value.dtype != np.float32 or
                                value.shape[1] != matrix.shape[0] or len(value) < 4 or not np.isfinite(value).all()):
                            raise ValueError('Invalid reconstructed application view features')
                        lengths.add(len(value))
                    if len(lengths) != 1:
                        raise ValueError('Reconstructed view channels have different frame counts')
            if set(arrays) != expected:
                raise ValueError('Reconstructed application view set is incomplete')
            encoded.append(arrays)
        views = {}
        if encoded:
            for yaw in YAWS:
                for gates in GATES:
                    metric = self.engine.gated_metrics[gates] if gates else self.engine.metric
                    views[view_key(yaw, gates)] = {
                        name: pack([dict(features=row[feature_key(yaw, gates, name)],
                                         mask=np.ones_like(row[feature_key(yaw, gates, name)], dtype=np.uint8))
                                    for row in encoded]) for name in metric}
        return copy.deepcopy(manifest), views, bodies

    def status(self):
        with self.lock:
            manifest = self.snapshot[0]
            return {'version': manifest['version'], 'templates': [
                {key: row[key] for key in ('id', 'label', 'published_at', 'frames', 'duration')}
                for row in manifest['entries']]}

    def publish(self, directory, job, expected_version, replace_id=None):
        directory = Path(directory)
        if job.get('state') != 'review' or job.get('model_run_id') != self.engine.run_id:
            raise ClipError('Process and review this take with the current 3D model before publishing.')
        with self.engine.lock, self.lock:
            self.check_version(expected_version)
            label = self.label(job['label'])
            entries = self.snapshot[0]['entries']
            existing = next((row for row in entries if row['label'].casefold() == label.casefold()), None)
            if (existing and replace_id != existing['id']) or (not existing and replace_id is not None):
                raise GalleryConflict('This word already has a saved 3D template, or it changed. Review and confirm replacement.')
            if set(job.get('hashes', {})) != set(ASSETS) or any(
                    file_hash(directory / name) != job['hashes'][name] for name in ASSETS):
                raise ClipError('Processed take changed. Process and review it again.')
            template_id = uuid.uuid4().hex
            destination = self.root / 'templates' / template_id
            destination.mkdir()
            try:
                for name in ASSETS:
                    shutil.copyfile(directory / name, destination / name)
                entry = dict(id=template_id, job_id=job['id'], label=label,
                             published_at=datetime.now(timezone.utc).isoformat(),
                             frames=job['frames'], duration=job['duration'], hashes=job['hashes'])
                result = self.commit(sorted([row for row in entries if row['label'].casefold() != label.casefold()] +
                                            [entry], key=lambda row: row['label'].casefold()))
                self.engine.sync_application_gallery()
                return result
            except Exception:
                if not any(row['id'] == template_id for row in self.snapshot[0]['entries']):
                    shutil.rmtree(destination, ignore_errors=True)
                raise

    def body(self, template_id):
        with self.lock:
            skeleton = self.snapshot[2].get(template_id)
            if skeleton is None:
                raise ClipError('This saved 3D reference was removed or replaced.')
            return skeleton
