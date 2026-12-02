"""Reading the prepared data: clip index and videos, native poses, fused takes, the bank index."""
import json
import zipfile

import numpy as np

from .paths import BANK, DATA, POSES, VSL400

CLIPS = DATA / 'clips.json'
_clips = None


def clips():
    """data/clips.json ({"<view>/<take>": clip}), read once per process."""
    global _clips
    if _clips is None:
        _clips = json.loads(CLIPS.read_text())
    return _clips


def read_video(clip, root=VSL400):
    """Raw MP4 bytes of a clip, checked against the catalogue."""
    with zipfile.ZipFile(root / clip['archive']) as archive:
        info = archive.getinfo(clip['member'])
        if (info.CRC, info.file_size) != (clip['crc32'], clip['bytes']):
            raise ValueError(f"archive changed for {clip['view']}/{clip['take']}")
        return archive.read(info)


def load_pose(take, view):
    """Native RTMW pose of a take's (mapped) camera view."""
    with np.load(POSES / take / f'{view}.npz', allow_pickle=False) as a:
        return {k: a[k] for k in a.files}


def load_fused(take):
    """Fused 3D arrays of a bank take."""
    with np.load(BANK / 'takes' / f'{take}.npz') as a:
        return {k: a[k] for k in a.files}


def bank_rows(signers):
    """Experiment-eligible bank takes of the given signers, sorted by take (test signers refused)."""
    from .protocols import TEST
    assert not set(signers) & set(TEST), 'test signers are held out'
    index = json.loads((BANK / 'index.json').read_text())['takes']
    return [r for r in index if r['experiment_eligible'] and r['signer_id'] in signers]
