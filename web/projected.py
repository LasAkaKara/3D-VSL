"""Server adapter for the newer independent-channel projected-v2 research method.

Frozen research files are read-only. Deployment artifacts and calibration live
under web/data/projected-7940; queries never fit metrics or select parameters.
"""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import threading
import time

import numpy as np

from signlib import visibility
from signlib.channels import CHANNELS, channel, mirror, trim
from signlib.descriptor import CONFIG as CFG, anchor_medians, clean, describe, native_points
KERNELS = Path(__file__).parent / "signlib"
from signlib.projection import YAW_ANCHORS as USE, YAW_STEP, YawEstimator, body, expand, projected
from signlib.skeleton import ANCHORS

ROOT = Path(__file__).resolve().parents[1]  # deployment records store bank paths relative to the repository
# research outputs this deployment is built from (research/data, or VSL_DATA)
RESEARCH_DATA = Path(os.environ.get('VSL_DATA', ROOT / 'research/data'))
ARTIFACTS, BANK, RESULTS = RESEARCH_DATA / 'artifacts', RESEARCH_DATA / 'bank', ROOT / 'research/results'
# full 400-word library if built, otherwise the 20-word sample shipped with the submission
DEFAULT_ARTIFACTS = next((path for path in (Path(__file__).parent / 'data/projected-7940', Path(__file__).parent / 'data/projected-sample')
                          if (path / 'manifest.json').exists()), Path(__file__).parent / 'data/projected-7940')
REP = 'pv2_trim_kiss_s0.03_m_r1'
REF19 = ARTIFACTS / 'ref19'
CANDIDATES = Path(__file__).parent / 'deployment/reference-candidates.json'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def atomic_pickle(path, value):
    temporary = path.with_suffix('.partial')
    with temporary.open('wb') as stream:
        pickle.dump(value, stream, protocol=5)
    temporary.replace(path)


def transform(payload, metric):
    """Exact query_variants.transform, without importing training entry points."""
    if payload is None:
        return None
    x, mask = payload['features'].copy(), payload['mask'].astype(bool)
    t = np.arange(len(x))
    for c in np.flatnonzero((~mask).any(0)):
        ok = mask[:, c]
        if ok.any():
            x[~ok, c] = np.interp(t[~ok], t[ok], x[ok, c])
    x = x @ metric.T
    return {'features': np.ascontiguousarray(x.astype(np.float32)),
            'mask': np.ones(x.shape, np.uint8), 'penalties': np.ones(x.shape[1], np.float32)}


def pack(payloads):
    lengths = [0 if p is None else len(p['features']) for p in payloads]
    keep = [p for p in payloads if p is not None]
    return dict(features=np.ascontiguousarray(np.concatenate([p['features'] for p in keep]), np.float32),
                mask=np.ascontiguousarray(np.concatenate([p['mask'] for p in keep]), np.uint8),
                offsets=np.r_[0, np.cumsum(lengths)].astype(np.int64))


class Kernel:
    """Original research recurrence; parallelize independent template slices."""
    def __init__(self, directory, threads=4):
        self.threads = threads
        self.pool = ThreadPoolExecutor(max_workers=threads, thread_name_prefix='projected-dtw')
        source = KERNELS / 'dtw_valid.cpp'
        directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
        library = directory / (sha(source)[:16] + '.so')
        if not library.exists():
            temporary = library.with_suffix('.partial.so')
            subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(source),'-o',str(temporary)],
                           check=True,capture_output=True)
            temporary.replace(library)
        self.function = ctypes.CDLL(str(library)).dtw_valid
        ptr = lambda dtype: np.ctypeslib.ndpointer(dtype=dtype,flags='C_CONTIGUOUS')
        self.function.argtypes = [ptr(np.float32),ptr(np.uint8),ctypes.c_int,ptr(np.float32),ptr(np.uint8),
            ptr(np.int64),ctypes.c_int,ctypes.c_int,ptr(np.int32),ctypes.c_int,ptr(np.float64),ctypes.c_double,ptr(np.float64)]
        self.function.restype = None

    def one(self, q, gallery):
        n = len(gallery['offsets'])-1
        out = np.full(n,np.inf)
        if q is None:
            return out
        # Learned transforms impute before fitting/application, so all retained
        # transformed coordinates are observed. Zero-length gallery rows stay inf.
        self.function(q['features'],q['mask'],len(q['features']),gallery['features'],gallery['mask'],
            gallery['offsets'],n,q['features'].shape[1],np.array([q['features'].shape[1]],np.int32),
            1,np.zeros(1,np.float64),CFG['band_fraction'],out)
        out[np.diff(gallery['offsets'])==0] = np.inf
        return out

    def distances(self, q, gallery):
        n = len(gallery['offsets'])-1
        bounds = np.linspace(0,n,self.threads+1,dtype=int)
        def chunk(pair):
            lo,hi = pair; offsets = gallery['offsets'][lo:hi+1]
            start,stop = int(offsets[0]),int(offsets[-1])
            part = dict(features=gallery['features'][start:stop],mask=gallery['mask'][start:stop],
                        offsets=np.ascontiguousarray(offsets-start))
            return self.one(q,part)
        return np.concatenate(list(self.pool.map(chunk,zip(bounds[:-1],bounds[1:]))))

    def batch(self, queries, gallery):
        return np.array(list(self.pool.map(lambda q:self.one(q,gallery),queries)))

    def close(self):
        self.pool.shutdown()


class ProjectedRecognizer:
    method = 'projected'

    def __init__(self, directory=DEFAULT_ARTIFACTS, threads=4, cache_entries=4):
        started = time.perf_counter()
        self.directory = Path(directory)
        manifest_path = self.directory/'manifest.json'
        if not manifest_path.exists():
            raise ValueError('Projected artifacts missing. Run web/build_projected.py first.')
        self.manifest = json.loads(manifest_path.read_text())
        for filename,expected in self.manifest['artifacts'].items():
            if sha(self.directory/filename)!=expected:
                raise ValueError(f'Projected artifact integrity failure: {filename}')
        with (self.directory/'deployment.pkl').open('rb') as stream:
            data = pickle.load(stream)
        self.records,self.bodies = data['records'],data['bodies']
        self.labels = sorted({r['gloss'] for r in self.records})
        self.groups = np.array([self.labels.index(r['gloss']) for r in self.records])
        self.metric,self.gated_metrics = data['metric'],data['gated_metrics']
        self.scales,self.fill,self.hub = data['scales'],data['fill'],data['hub']
        self.factors,self.weights,self.alpha = data['factors'],data['weights'],data['alpha']
        self.estimator = YawEstimator(data['canonical'],data['distance'])
        self.run_id = self.manifest['run_id']
        self.kernel = Kernel(self.directory/'native',threads)
        self.cache = OrderedDict(); self.cache_entries = cache_entries
        self.lock = threading.RLock()
        self.startup_seconds = time.perf_counter()-started

    def close(self):
        self.kernel.close()

    def clear_cache(self):
        with self.lock:
            self.cache.clear()

    def gallery(self, yaw, gates):
        key = (float(yaw),tuple(sorted(gates)))
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key], True
        metric = self.gated_metrics[tuple(sorted(gates))] if gates else self.metric
        descriptors = [visibility.gate(trim(projected(b,yaw)),gates) for b in self.bodies]
        packed = {name:pack([transform(channel(p,s),metric[name]) for p in descriptors])
                  for name,s in CHANNELS.items() if name in metric}
        self.cache[key] = packed
        while len(self.cache)>self.cache_entries:
            self.cache.popitem(last=False)
        return packed, False

    def recognize(self, native, topk=5):
        with self.lock:
            return self._recognize(native,topk)

    def _recognize(self, native, topk):
        tick = time.perf_counter()
        pts,valid,times = native_points(native)
        try:
            q = trim(clean(describe(pts,valid,times)))
            yaw = self.estimator(*anchor_medians(pts,valid),USE)[0]
        except (ValueError,FloatingPointError):
            q,yaw = None,np.nan
        check = visibility.check_query(q,yaw)
        quality = dict(visibility_status=check['status'],warnings=check['reasons'],
            hands=check['hands'],gated_hands=sorted(check['gates']),
            estimated_yaw_degrees=float(yaw) if np.isfinite(yaw) else None,
            frames=0 if q is None else len(q['features']))
        if check['status']=='reject':
            return dict(status='unusable',reason='; '.join(check['reasons']),quality=quality,
                        ranking={},run_id=self.run_id,seconds=time.perf_counter()-tick,backend='projected')
        angle = 0. if not np.isfinite(yaw) else float(np.round(yaw/YAW_STEP)*YAW_STEP)
        quality['projection_yaw_degrees'] = angle
        gates = frozenset(check['gates'])
        preprocess = time.perf_counter()-tick
        matrices,cache_hits = [],[]
        projection_seconds,dtw_seconds = 0.,0.
        for mirrored in (False,True):
            orient = mirror(q) if mirrored else q
            gs = visibility.mirrored_gates(gates) if mirrored else gates
            metric = self.gated_metrics[tuple(sorted(gs))] if gs else self.metric
            start = time.perf_counter()
            gallery,hit = self.gallery(angle,gs); cache_hits.append(hit)
            projection_seconds += time.perf_counter()-start
            values = np.zeros((len(self.records),3),np.float32)
            for c,(name,s) in enumerate(CHANNELS.items()):
                if name not in metric:
                    continue
                transformed = transform(channel(visibility.gate(orient,gs),s),metric[name])
                start = time.perf_counter()
                d = self.kernel.distances(transformed,gallery[name])
                dtw_seconds += time.perf_counter()-start
                values[:,c] = d * (self.factors[tuple(sorted(gs))][c] if gs else 1.)
            values /= self.scales
            for c in range(3):
                values[~np.isfinite(values[:,c]),c] = self.fill[c]
            matrices.append(values)
        w = self.weights.copy()
        if len(gates)==2:
            w[1] = 0.; w /= w.sum()
        # Per-channel hub is independent of query orientation, as in score_gated.
        distances = np.minimum(matrices[0]@w,matrices[1]@w) - self.alpha*(self.hub@w)
        label_scores = np.full(len(self.labels),np.inf,np.float32)
        np.minimum.at(label_scores,self.groups,distances)
        order = np.argsort(label_scores,kind='stable')[:topk]
        ranking = []
        for rank,index in enumerate(order,1):
            choices = np.flatnonzero(self.groups==index)
            winner = int(choices[np.argmin(distances[choices])])
            row = self.records[winner]
            ranking.append(dict(rank=rank,label=self.labels[index],distance=float(label_scores[index]),
                                template_take=row['take'],template_signer=row['signer_id']))
        return dict(status='ranked',ranking={self.method:ranking},method=self.method,backend='projected',
                    run_id=self.run_id,gallery_labels=len(self.labels),gallery_templates=len(self.records),
                    application_gallery_version=0,quality=quality,seconds=time.perf_counter()-tick,
                    latency=dict(preprocessing=preprocess,projection=projection_seconds,dtw=dtw_seconds,
                                 gallery_cache_hits=cache_hits),
                    notice='Ranked 3D reference matches. Scores are not confidence probabilities.')
