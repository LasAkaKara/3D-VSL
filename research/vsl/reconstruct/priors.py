"""Registration of the RTMW3D relative-Z prior to the fitted rig (one robust body-only scale per view)."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import least_squares

from .cameras import VIEWS, project
from .review_io import save_json

from . import sampling as batch
TARGET = np.r_[0, np.arange(5, 13), np.arange(91, 133)]


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.partial.json')
    save_json(temporary, value)
    temporary.replace(path)


def lift(camera, view, xy, depth):
    ray = np.c_[xy, np.ones(len(xy))] @ np.linalg.inv(camera['K'][view]).T
    camera_xyz = ray / ray[:, 2:3] * depth[:, None]
    xyz = (camera_xyz-camera['t'][view]) @ camera['R'][view]
    xyz[~(np.isfinite(xy).all(-1) & np.isfinite(depth) & (depth > 0))] = np.nan
    return xyz


def register_priors(poses, priors, tracks, dims, scales, camera, offsets):
    """Reuse the body-only positive-scale registration from runner 47."""
    xyz_tracks, registration = {}, {}
    for v, view in enumerate(VIEWS):
        indices = np.arange(len(tracks[v][0]))
        sample = batch.align(tracks, indices, offsets, v, development=True)
        raw = batch.reconstruct(camera, sample[0], batch.pose_weights(sample, dims, scales))
        body = raw['xyz'] @ camera['R'][v].T + camera['t'][v]
        net_z = priors[view]['relative_z']
        model_relative = net_z[:, 5:11]-net_z[:, [5, 6]].mean(-1)[:, None]
        rig_relative = body[:, 5:11, 2]-body[:, [5, 6], 2].mean(-1)[:, None]
        eligible = np.isfinite(model_relative) & np.isfinite(rig_relative)
        widths = np.linalg.norm(raw['xyz'][:, 5]-raw['xyz'][:, 6], axis=-1)
        width = float(np.nanmedian(widths))
        x, y = model_relative[eligible], rig_relative[eligible]
        if len(x) < 20 or not np.isfinite(width) or width <= 0 or np.max(np.abs(x)) < 1e-8:
            raise ValueError(f'Insufficient body registration support: {view}')
        alpha = float(least_squares(lambda a: (a[0]*x-y)/width, [1.],
                      bounds=([1e-8], [np.inf]), loss='soft_l1', f_scale=.1).x[0])
        depth = body[:, [5, 6], 2].mean(-1)[:, None] + alpha*(
            net_z-net_z[:, [5, 6]].mean(-1)[:, None])
        xyz = np.full((*poses[view]['kp'].shape[:2], 3), np.nan)
        for k in indices:
            xyz[k, TARGET] = lift(camera, v, poses[view]['kp'][k, TARGET], depth[k, TARGET])
            good = np.isfinite(xyz[k, TARGET]).all(-1)
            if good.any():
                pixels = project(**camera, xyz=xyz[k, TARGET][good])[0][:, v]
                np.testing.assert_allclose(pixels, poses[view]['kp'][k, TARGET][good], atol=1e-7)
        xyz_tracks[view] = (tracks[v][0], xyz, np.isfinite(xyz).all(-1).astype(float))
        registration[view] = {'relative_z_scale': alpha, 'body_points': len(x),
                              'native_ray_roundtrip_passed': True,
                              'scope': 'One positive robust body-only scale; no per-hand fitting'}
    return xyz_tracks, registration
