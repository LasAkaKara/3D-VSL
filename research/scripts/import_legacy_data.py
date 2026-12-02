"""One-off: expose this machine's pre-restructure stage-1 outputs in the vsl data layout.

Creates symlinks (no copies) under data/poses and data/bank, extracting only the few pilot
native caches that exist solely inside zip checkpoints. Every native file is checked against
the SHA-256 recorded by the run that produced it. New machines run `prepare_dataset.py` instead.

  data/poses/<take>/<view>.npz   logical view (after the reviewed camera-file mapping)
  data/bank/takes/<take>.npz     fusion_trajectories.npz of the frozen v2 bank
  data/bank/index.json           continuation rows take precedence over pilot rows
"""
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vsl.paths import BANK, DATA, POSES  # noqa: E402
from vsl.skeleton import VIEWS  # noqa: E402

WORK = DATA / 'work'
CONT = WORK / 'reconstruction_2x4l4_v1'
PILOT = WORK / 'kaggle_pilot_20pct_v1'
BANKS = {'pilot': WORK / 'frozen_bank_v2_pilot', 'continuation': WORK / 'frozen_bank_v2'}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def link(target, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink() or path.exists():
        path.unlink()
    path.symlink_to(os.path.relpath(target.resolve(), path.parent.resolve()))


def pilot_zip_index():
    out = {}
    for z in sorted((PILOT / 'downloaded').glob('*.zip')):
        with zipfile.ZipFile(z) as archive:
            for name in archive.namelist():
                if name.startswith('native/') and name.endswith('/complete.json'):
                    out[name.split('/')[1]] = z
    return out


def continuation_poses(plan):
    for view in VIEWS:
        key = plan.get('mapping', {}).get(view)
        native = CONT / 'inputs/native' / f'{key}.npz'
        if key is None or not native.exists():
            continue  # held or missing view: retrieval treats it as absent
        source = plan.get('sources', {}).get(view)
        if source:
            assert sha(native.read_bytes()) == source['native_sha256'], native
        link(native, POSES / plan['take'] / f'{view}.npz')


def pilot_poses(take, zips):
    """Returns the number of files extracted from zip checkpoints."""
    folder = PILOT / 'retimed_reconstruction_v1/native' / take
    if (folder / 'complete.json').exists():
        complete = json.loads((folder / 'complete.json').read_text())
        raws = {v: folder / f'{v}.npz' for v in VIEWS}
    else:
        with zipfile.ZipFile(zips()[take]) as archive:
            complete = json.loads(archive.read(f'native/{take}/complete.json'))
            raws = {v: archive.read(f'native/{take}/{v}.npz') for v in VIEWS}
    extracted = 0
    for clip in complete['clips']:
        v = clip['view']
        raw = raws[v].read_bytes() if isinstance(raws[v], Path) else raws[v]
        assert sha(raw) == clip['output_sha256'], (take, v)
        path = POSES / take / f'{v}.npz'
        if path.is_symlink() or path.exists():
            path.unlink()
        if isinstance(raws[v], Path):
            link(raws[v], path)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            extracted += 1
    return extracted


def import_bank():
    """Per take, the continuation row unless only the pilot row is experiment-eligible
    (the rule the published experiments used). Returns {take: cohort}."""
    index = {c: {e['take']: e for e in json.loads((BANKS[c] / 'frozen_index.json').read_text())['takes']} for c in BANKS}
    rows, cohorts = [], {}
    for take in sorted(set(index['pilot']) | set(index['continuation'])):
        c, p = index['continuation'].get(take), index['pilot'].get(take)
        cohort = 'pilot' if p and (c is None or (not c['experiment_eligible'] and p['experiment_eligible'])) else 'continuation'
        e = index[cohort][take]
        cohorts[take] = cohort
        rows.append({**{k: e[k] for k in ('take', 'gloss', 'signer_id', 'status', 'experiment_eligible')},
                     'cohort': cohort, 'sha256': e.get('sha256')})
        path = BANK / 'takes' / f'{take}.npz'
        if e.get('path'):
            link(BANKS[cohort] / e['path'], path)
        elif path.is_symlink():
            path.unlink()
    BANK.mkdir(parents=True, exist_ok=True)
    (BANK / 'index.json').write_text(json.dumps({'takes': rows}, indent=0, ensure_ascii=False))
    print('bank takes', len(rows), 'eligible', sum(r['experiment_eligible'] for r in rows), flush=True)
    return cohorts


def import_poses(cohorts):
    """Poses follow the bank row's cohort; takes outside the bank use the continuation plan if any."""
    plans = {p.stem: p for p in (CONT / 'plans').glob('*.json')}
    entries = json.loads((PILOT / 'retimed_reconstruction_v1/reconstruction_index.json').read_text())['entries']
    zindex = {}
    zips = lambda: zindex or zindex.update(pilot_zip_index()) or zindex
    counts = {'continuation': 0, 'pilot': 0, 'extracted': 0}
    for take in sorted(set(plans) | {e['take'] for e in entries}):
        if cohorts.get(take, 'continuation' if take in plans else 'pilot') == 'pilot':
            counts['extracted'] += pilot_poses(take, zips)
            counts['pilot'] += 1
        else:
            continuation_poses(json.loads(plans[take].read_text()))
            counts['continuation'] += 1
    print(counts, flush=True)


def import_external():
    """data/external/<set>/{selection.json, native/} for the cross-corpus test (v1: 40-clip pilot, v2: 1,034 clips)."""
    from vsl.paths import EXTERNAL
    for name in ('v1', 'v2'):
        src = WORK / f'external_queries_{name}'
        for part in ('selection.json', 'native', 'videos'):
            link(src / part, EXTERNAL / name / part)
    print('external sets linked', flush=True)


def import_matrices():
    """Link the published runs' distance matrices and metrics (same rows and columns as the new code)."""
    from vsl.paths import ARTIFACTS
    old = Path(__file__).resolve().parents[1] / 'archive/experiments/bank_v2_experiments'
    for f in sorted((old / 'cache').iterdir()):
        name = f.name
        if name.startswith('L_pv2_trim_swap_'):
            link(f, ARTIFACTS / 'swap' / name.replace('pv2_trim_swap', 'pv2_trim'))
        elif (name.startswith(('L_', 'kissme_')) and not name.startswith('L_columns')) or name in ('yaw.npy', 'raw_bodies.pkl'):
            link(f, ARTIFACTS / 'dev' / name)
            if name == 'yaw.npy':
                link(f, ARTIFACTS / 'swap' / name)
    for f in sorted((old / 'cache_ref19').iterdir()):
        if f.name.startswith('kissme_') and '_gate' in f.name and not (ARTIFACTS / 'ref19' / f.name).exists():
            link(f, ARTIFACTS / 'ref19' / f.name)
    print('matrices linked', flush=True)


if __name__ == '__main__':
    import sys as _sys
    if 'external' in _sys.argv:
        import_external()
    elif 'matrices' in _sys.argv:
        import_matrices()
    else:
        import_poses(import_bank())
        import_external()
        import_matrices()
