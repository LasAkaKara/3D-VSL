"""C++ DTW kernels (compiled once with g++ into paths.BUILD) and a threaded query x template driver.

dtw_valid: banded, length-normalised DTW; per frame, each channel block is averaged over coordinates valid on
both sides (a frame with nothing jointly valid costs `neutral`). dtw_path: the alignment path of one pair.
dtw_cover: dtw_valid with the coverage guard (ablation)."""
import ctypes
import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .paths import BUILD
BAND = 0.15  # Sakoe-Chiba band as a fraction of the longer sequence

HERE = Path(__file__).resolve().parent
_libs = {}


def _library(name):
    """Compile <name>.cpp once per source hash; returns the loaded CDLL."""
    if name not in _libs:
        source = HERE / f'{name}.cpp'
        library = BUILD / f'{name}_{hashlib.sha256(source.read_bytes()).hexdigest()[:16]}.so'
        if not library.exists():
            BUILD.mkdir(parents=True, exist_ok=True)
            partial = library.with_suffix(f'.{id(library)}.partial')
            subprocess.run(['g++', '-O3', '-std=c++17', '-shared', '-fPIC', str(source), '-o', str(partial)],
                           check=True, capture_output=True, text=True)
            partial.replace(library)
        _libs[name] = ctypes.CDLL(str(library))
    return _libs[name]


def _ptr(dtype):
    return np.ctypeslib.ndpointer(dtype=dtype, flags='C_CONTIGUOUS')


def pack(items):
    """Concatenate template payloads; offsets[j]:offsets[j+1] are template j's frames."""
    return {'features': np.ascontiguousarray(np.concatenate([p['features'] for p in items]), np.float32),
            'mask': np.ascontiguousarray(np.concatenate([p['mask'] for p in items]), np.uint8),
            'offsets': np.cumsum([0] + [len(p['features']) for p in items], dtype=np.int64)}


class Kernel:
    """Valid-normalised banded DTW. neutral: per-block cost of a frame with nothing jointly valid."""

    def __init__(self, neutral=None, workers=6, band=BAND):
        f = _library('dtw_valid').dtw_valid
        f.argtypes = [_ptr(np.float32), _ptr(np.uint8), ctypes.c_int, _ptr(np.float32), _ptr(np.uint8), _ptr(np.int64),
                      ctypes.c_int, ctypes.c_int, _ptr(np.int32), ctypes.c_int, _ptr(np.float64), ctypes.c_double,
                      _ptr(np.float64)]
        f.restype = None
        self.f = f
        self.neutral = np.zeros(3) if neutral is None else np.asarray(neutral, float)
        self.workers, self.band = workers, band

    def one(self, q, g, ends):
        out = np.empty(len(g['offsets']) - 1)
        self.f(q['features'], q['mask'], len(q['features']), g['features'], g['mask'], g['offsets'], len(out),
               q['features'].shape[1], ends, len(ends), self.neutral, self.band, out)
        return out

    def distances(self, Qs, Gs, ends):
        """[len(Qs), len(Gs)]; a None query or template gives inf. ends: int32 block end columns."""
        ends = np.asarray(ends, np.int32)
        keep = [j for j, g in enumerate(Gs) if g is not None]
        D = np.full((len(Qs), len(Gs)), np.inf)
        if not keep:
            return D
        g = pack([Gs[j] for j in keep])

        def row(i):
            if Qs[i] is not None:
                D[i, keep] = self.one(Qs[i], g, ends)
        with ThreadPoolExecutor(self.workers) as pool:
            list(pool.map(row, range(len(Qs))))
        return D


def align(a, b, neutral, band=BAND):
    """DTW path (query frames, template frames) for one pair under the same frame cost."""
    f = _library('dtw_path').dtw_path
    f.argtypes = [_ptr(np.float32), _ptr(np.uint8), ctypes.c_int, _ptr(np.float32), _ptr(np.uint8), ctypes.c_int,
                  ctypes.c_int, _ptr(np.int32), ctypes.c_int, _ptr(np.float64), ctypes.c_double, _ptr(np.int32),
                  _ptr(np.int32)]
    f.restype = ctypes.c_int
    pa = np.empty(len(a['features']) + len(b['features']), np.int32)
    pb = np.empty_like(pa)
    ends = np.array([a['features'].shape[1]], np.int32)
    k = f(a['features'], a['mask'], len(a['features']), b['features'], b['mask'], len(b['features']),
          a['features'].shape[1], ends, 1, np.asarray(neutral, np.float64), band, pa, pb)
    return pa[:k], pb[:k]
