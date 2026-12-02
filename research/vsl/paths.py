"""Data locations. Set VSL_DATA to put the data folder elsewhere.

data/
  VSL400/                  the installed VSL400 release (zips)
  poses/<take>/<view>.npz  native RTMW whole-body 2D pose (+ RTMW3D relative Z) per video
  bank/index.json          one row per take: gloss, signer, status, experiment_eligible
  bank/takes/<take>.npz    the fused, EKF+RTS-smoothed 3D skeleton of a take
  artifacts/<protocol>/    retrieval inputs and distance matrices (rebuildable)
  external/                QIPEDC / VieSign queries for the cross-corpus test
"""
import os
from pathlib import Path

RESEARCH = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get('VSL_DATA', RESEARCH / 'data'))
VSL400 = DATA / 'VSL400'
POSES = DATA / 'poses'
BANK = DATA / 'bank'
ARTIFACTS = DATA / 'artifacts'
EXTERNAL = DATA / 'external'
RESULTS = RESEARCH / 'results'   # small JSON results written by the notebooks (committed)
BUILD = Path(os.environ.get('VSL_BUILD', Path.home() / '.cache' / 'vsl'))  # compiled kernels
