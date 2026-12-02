"""Verified, memory-mapped views for the projected recognizer.

The frozen gallery and scorer are also available for replaying historical jobs.
"""
from pathlib import Path
import json
import math
import threading
import time

import numpy as np

from projected import ProjectedRecognizer, DEFAULT_ARTIFACTS, sha

FORMAT_VERSION = 1
YAWS = tuple(range(-60,61,3))
GATES = ((),(0,),(1,),(0,1))
DEFAULT_VIEWS = DEFAULT_ARTIFACTS/'views'
STUDIO_SCORE_POLICY = 'projected_negative_hub_fallback_v1'


def view_key(yaw,gates):
    gates = tuple(sorted(gates))
    if not math.isfinite(float(yaw)) or float(yaw) not in YAWS or gates not in GATES:
        raise ValueError('Unsupported projected view; expected a 3-degree bin from -60 to 60 and a known hand pattern.')
    return f'{int(yaw):+04d}:' + (''.join(map(str,gates)) or 'none')


class ViewStore:
    def __init__(self,directory,base_manifest_sha256,base_run_id,templates,
                 required_yaws=YAWS):
        self.directory = Path(directory).resolve()
        path = self.directory/'manifest.json'
        if not path.is_file():
            raise ValueError('Precomputed projected views are missing. Run web/build_projected_views.py first.')
        self.manifest_sha256 = sha(path)
        self.manifest = json.loads(path.read_text())
        m = self.manifest
        if (m['format_version']!=FORMAT_VERSION or not m['complete'] or
            m['base_manifest_sha256']!=base_manifest_sha256 or m['base_run_id']!=base_run_id or
            m['templates']!=templates):
            raise ValueError('Precomputed views do not match the current projected deployment; rebuild them.')
        expected = {view_key(yaw,gates) for yaw in required_yaws for gates in GATES}
        if set(m['views'])!=expected:
            raise ValueError('Precomputed view set is incomplete or contains unsupported entries.')
        self.verified = {}
        self.lock = threading.RLock()
        # No multi-gigabyte read at startup: verify presence/size now and checksum
        # each immutable payload on its first load. Changed files are rechecked.
        for entry in m['views'].values():
            for descriptor in [entry['offsets'],*entry['channels'].values()]:
                p = self.path(descriptor)
                if not p.is_file() or p.stat().st_size!=descriptor['bytes']:
                    raise ValueError(f'Missing or truncated precomputed view: {p.name}')

    def path(self,descriptor):
        path = (self.directory/descriptor['path']).resolve()
        if not path.is_relative_to(self.directory):
            raise ValueError('Invalid precomputed view path')
        return path

    def checked_path(self,descriptor):
        path = self.path(descriptor)
        stat = path.stat()
        signature = (stat.st_ino,stat.st_mtime_ns,stat.st_size)
        if self.verified.get(path)!=signature:
            if stat.st_size!=descriptor['bytes'] or sha(path)!=descriptor['sha256']:
                raise ValueError(f'Precomputed view integrity failure: {path.name}')
            self.verified[path] = signature
        return path

    def load(self,yaw,gates,dimensions):
        with self.lock:
            key = view_key(yaw,gates)
            entry = self.manifest['views'][key]
            if set(entry['channels'])!=set(dimensions):
                raise ValueError('Precomputed channel set differs from fitted metric')
            offsets = np.load(self.checked_path(entry['offsets']),allow_pickle=False)
            if (offsets.dtype!=np.int64 or offsets.shape!=(self.manifest['templates']+1,) or
                offsets[0]!=0 or (np.diff(offsets)<0).any()):
                raise ValueError('Invalid precomputed template offsets')
            offsets.setflags(write=False)
            packed = {}
            for name,width in dimensions.items():
                features = np.load(self.checked_path(entry['channels'][name]),mmap_mode='r',allow_pickle=False)
                if features.dtype!=np.float32 or features.shape!=(int(offsets[-1]),width) or not features.flags.c_contiguous:
                    raise ValueError('Invalid precomputed feature shape or dtype')
                # The research transform imputes then returns all-one masks.
                # Recreate those exact bytes in RAM; do not store redundant masks.
                mask = np.ones(features.shape,np.uint8);mask.setflags(write=False)
                packed[name] = dict(features=features,mask=mask,offsets=offsets)
            return packed

    def discard_file_pages(self,yaw,gates):
        """Advisory eviction of only this view's files, for cold-load benchmarks."""
        import os
        if not hasattr(os,'posix_fadvise') or not hasattr(os,'POSIX_FADV_DONTNEED'):
            return False
        entry = self.manifest['views'][view_key(yaw,gates)]
        for descriptor in [entry['offsets'],*entry['channels'].values()]:
            with self.path(descriptor).open('rb') as stream:
                os.posix_fadvise(stream.fileno(),0,0,os.POSIX_FADV_DONTNEED)
        return True


class PrecomputedProjectedRecognizer(ProjectedRecognizer):
    def __init__(self,directory=DEFAULT_ARTIFACTS,threads=4,cache_entries=4,views_directory=None,
                 gallery_directory=None):
        started = time.perf_counter()
        super().__init__(directory,threads,cache_entries)
        try:
            self.view_store = ViewStore(views_directory or self.directory/'views',
                sha(self.directory/'manifest.json'),self.run_id,len(self.records))
        except Exception:
            self.close()
            raise
        self._view_sources = []
        # Query-time scoring needs prepared features, not the source skeletons.
        self.bodies = None
        self.base_records, self.base_hub, self.base_alpha = self.records, self.hub, self.alpha
        self.application_gallery = None
        self.application_version = -1
        self.application_views = {}
        self.application_ids = set()
        if gallery_directory is not None:
            from projected_gallery import ProjectedEnrollmentGallery
            try:
                self.application_gallery = ProjectedEnrollmentGallery(gallery_directory, self)
                self.sync_application_gallery()
            except Exception:
                self.close()
                raise
        self.startup_seconds = time.perf_counter()-started

    def close(self):
        gallery = getattr(self, 'application_gallery', None)
        if gallery is not None:
            gallery.close()
        super().close()

    def sync_application_gallery(self):
        with self.lock, self.application_gallery.lock:
            manifest, views, _ = self.application_gallery.snapshot
            if manifest['version'] == self.application_version:
                return
            entries = manifest['entries']
            self.records = self.base_records + [dict(take=row['id'], gloss=row['label'],
                signer_id='application enrollment', source='application_projected') for row in entries]
            self.labels = sorted({row['gloss'] for row in self.records})
            self.groups = np.array([self.labels.index(row['gloss']) for row in self.records])
            self.hub = np.concatenate([self.base_hub, np.zeros((len(entries), 3), np.float32)])
            # New words have no frozen cross-signer hub calibration; compare all
            # templates with the same unadjusted distance instead of inventing it.
            self.alpha = 0. if entries else self.base_alpha
            self.application_version = manifest['version']
            self.application_views = views
            self.application_ids = {row['id'] for row in entries}
            self.cache.clear()

    def gallery(self,yaw,gates):
        key = (float(yaw),tuple(sorted(gates)))
        if key in self.cache:
            self.cache.move_to_end(key)
            self._view_sources.append('memory')
            return self.cache[key],True
        metric = self.gated_metrics[tuple(sorted(gates))] if gates else self.metric
        packed = self.view_store.load(yaw,gates,{name:value.shape[0] for name,value in metric.items()})
        extra = self.application_views.get(view_key(yaw,gates))
        if extra:
            packed = {name: dict(
                features=np.ascontiguousarray(np.concatenate([value['features'], extra[name]['features']])),
                mask=np.ascontiguousarray(np.concatenate([value['mask'], extra[name]['mask']])),
                offsets=np.r_[value['offsets'], extra[name]['offsets'][1:] + value['offsets'][-1]])
                for name, value in packed.items()}
        self.cache[key] = packed
        while len(self.cache)>self.cache_entries:
            self.cache.popitem(last=False)
        self._view_sources.append('disk')
        return packed,False

    def recognize(self,native,topk=5,*,score_guard=False):
        with self.lock:
            self._view_sources = []
            result = super().recognize(native,topk)
            additions = bool(getattr(self, 'application_ids', ()))
            if score_guard and result['status'] == 'ranked':
                ranking = result['ranking'][self.method]
                retry = bool(ranking and ranking[0]['distance'] < 0)
                if retry:
                    original = result
                    # A negative score means the gallery adjustment outweighed the actual match distance.
                    alpha = self.alpha
                    self.alpha = 0.
                    try:
                        result = super().recognize(native,topk)
                    finally:
                        self.alpha = alpha
                    result['seconds'] += original['seconds']
                    for key in ('preprocessing', 'projection', 'dtw', 'gallery_cache_hits'):
                        result['latency'][key] = original['latency'][key] + result['latency'][key]
                result['score_policy'] = STUDIO_SCORE_POLICY
                result['quality']['hub_correction_applied'] = not retry
            if additions:
                result['score_policy'] = 'projected_application_common_distance_v1'
                result['quality']['hub_correction_applied'] = False
                result['application_gallery_version'] = self.application_version
                for candidate in result.get('ranking', {}).get(self.method, []):
                    if candidate['template_take'] in self.application_ids:
                        candidate['template_source'] = 'application_projected'
            result['view_manifest_sha256'] = self.view_store.manifest_sha256
            if 'latency' in result:
                result['latency'].update(view_sources=self._view_sources.copy(),
                    view_load_seconds=result['latency']['projection'],on_demand_projection=False)
            return result
