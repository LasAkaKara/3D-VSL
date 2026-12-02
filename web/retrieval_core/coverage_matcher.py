"""Optional hand-coverage costs and stateful poor-template hold constraints.

The original Matcher and its frozen artifacts are unchanged. Weighted DTW,
when requested, retains its original behavior. Only learned DTW is guarded.
"""
from dataclasses import asdict, dataclass
import ctypes
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess

import numpy as np

from .matcher import Matcher, clean, mirror


@dataclass(frozen=True)
class CoveragePolicy:
    hand_missing_cost: float = 0.
    maximum_poor_template_hold: int = 0
    minimum_query_hand_coverage: float = .5
    minimum_common_query_hand_fraction: float = .5

    def __post_init__(self):
        if not np.isfinite(self.hand_missing_cost) or self.hand_missing_cost < 0:
            raise ValueError('Hand missing-evidence cost must be finite and nonnegative')
        if type(self.maximum_poor_template_hold) is not int or not 0 <= self.maximum_poor_template_hold <= 64:
            raise ValueError('Poor-template hold limit must be an integer from 0 to 64')
        for value in [self.minimum_query_hand_coverage, self.minimum_common_query_hand_fraction]:
            if not np.isfinite(value) or not 0 < value <= 1:
                raise ValueError('Hand coverage thresholds must be in (0, 1]')

    def to_dict(self): return asdict(self)


class CoverageMatcher(Matcher):
    def __init__(self, metric, cache, policy=CoveragePolicy(), threads=4, band_fraction=.3):
        super().__init__(metric, cache, threads, band_fraction)
        if not isinstance(policy, CoveragePolicy): raise TypeError('Expected CoveragePolicy')
        self.policy = policy
        source = Path(__file__).with_name('coverage_dtw.cpp')
        signature = hashlib.sha256(source.read_bytes()).hexdigest()[:20]
        directory = Path(cache); library = directory / f'coverage_{signature}.so'
        with (directory / 'coverage_compile.lock').open('w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not library.exists():
                temporary = library.with_name(library.name + f'.{os.getpid()}.partial')
                subprocess.run(['g++', '-O3', '-march=native', '-std=c++17', '-shared', '-fPIC',
                    '-fopenmp', str(source), '-o', str(temporary)], check=True, capture_output=True)
                temporary.replace(library)
        self.coverage_library = ctypes.CDLL(str(library))
        ptr = lambda dtype: np.ctypeslib.ndpointer(dtype=dtype, flags='C_CONTIGUOUS')
        f32, u8, f64, i64 = map(ptr, [np.float32, np.uint8, np.float64, np.int64])
        self.coverage_library.coverage_many.argtypes = [f32,u8,f64,ctypes.c_int,
            f32,u8,f64,i64,ctypes.c_int,f64,f64,ctypes.c_double,ctypes.c_double,
            ctypes.c_double,ctypes.c_double,ctypes.c_double,ctypes.c_double,
            ctypes.c_int,ctypes.c_int,f64]
        self.coverage_library.coverage_many.restype = None

    def distances(self, query, gallery, methods=('learned',), mirror_query=True):
        if not methods or set(methods) - {'weighted','learned'}: raise ValueError('Unknown matching method')
        result = {}
        if 'weighted' in methods:
            result.update(super().distances(query, gallery, ('weighted',), mirror_query))
        if 'learned' not in methods: return result
        values = np.full(len(gallery['offsets']) - 1, np.inf)
        branches = [query, mirror(query)] if mirror_query else [query]
        for branch in branches:
            x, mask = clean(branch)
            projected = np.ascontiguousarray(x.astype(float) @ self.metric.transform.T)
            candidate_values = np.empty_like(values)
            self.coverage_library.coverage_many(x,mask,projected,len(x),gallery['features'],
                gallery['mask'],gallery['projected'],gallery['offsets'],len(values),
                self.metric.matrix,self.metric.importance,self.metric.missing_prior,
                self.metric.minimum_common_reliability,self.band_fraction,
                self.policy.hand_missing_cost,self.policy.minimum_query_hand_coverage,
                self.policy.minimum_common_query_hand_fraction,self.policy.maximum_poor_template_hold,
                self.threads,candidate_values)
            np.minimum(values,candidate_values,out=values)
        result['learned'] = values
        return result
