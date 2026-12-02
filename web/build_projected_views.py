"""Precompute all 41 yaw bins and four visibility patterns without refitting.

Resumable per yaw. All-one masks are reconstructed losslessly by the loader;
float32 features and int64 offsets are saved uncompressed for memory mapping.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import time

import numpy as np

from projected import (ProjectedRecognizer,DEFAULT_ARTIFACTS,sha,projected,trim,visibility,
                       transform,channel,CHANNELS,pack)
from projected_views import YAWS,GATES,FORMAT_VERSION,view_key

ENGINE = None
OUTPUT = None
IDENTITY = None


def atomic_json(path,value):
    temporary = path.with_suffix('.partial.json')
    temporary.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2))
    temporary.replace(path)


def save_array(path,value,output):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_suffix('.partial.npy')
    with temporary.open('wb') as stream:
        np.save(stream,value,allow_pickle=False)
        stream.flush();os.fsync(stream.fileno())
    temporary.replace(path)
    loaded = np.load(path,mmap_mode='r',allow_pickle=False)
    np.testing.assert_array_equal(loaded,value)
    assert loaded.dtype==value.dtype and loaded.shape==value.shape
    return dict(path=str(path.relative_to(output)),sha256=sha(path),bytes=path.stat().st_size,
                dtype=value.dtype.str,shape=list(value.shape))


def initialize(base,output,identity):
    global ENGINE,OUTPUT,IDENTITY
    ENGINE = ProjectedRecognizer(base,threads=1)
    OUTPUT,IDENTITY = Path(output),identity


def one(yaw):
    tick = time.perf_counter()
    progress = OUTPUT/'progress'/f'{yaw:+04d}.json'
    if progress.exists():
        saved = json.loads(progress.read_text())
        if saved['identity']!=IDENTITY:
            raise ValueError('Partial view build belongs to different inputs')
        for entry in saved['views'].values():
            for descriptor in [entry['offsets'],*entry['channels'].values()]:
                path = OUTPUT/descriptor['path']
                if not path.is_file() or path.stat().st_size!=descriptor['bytes'] or sha(path)!=descriptor['sha256']:
                    raise ValueError(f'Partial precomputed view failed integrity: {path}')
        return dict(yaw=yaw,views=saved['views'],seconds=saved['seconds'],resumed=True)
    # Original gallery() projects and trims before gating. Reuse this immutable
    # prefix across visibility patterns; gate() copies its features/masks.
    descriptors = [trim(projected(b,float(yaw))) for b in ENGINE.bodies]
    entries = {}
    offsets_descriptor = None
    for gates in GATES:
        key = view_key(yaw,gates)
        directory = OUTPUT/f'{yaw:+04d}'/('gate-'+(''.join(map(str,gates)) or 'none'))
        metric = ENGINE.gated_metrics[gates] if gates else ENGINE.metric
        gated = [visibility.gate(p,gates) for p in descriptors]
        channels = {}
        for name,s in CHANNELS.items():
            if name not in metric:continue
            packed = pack([transform(channel(p,s),metric[name]) for p in gated])
            assert np.all(packed['mask']==1), 'Storage format requires the original all-one transform masks'
            assert np.isfinite(packed['features']).all()
            if offsets_descriptor is None:
                offsets_descriptor = save_array(OUTPUT/f'{yaw:+04d}'/'offsets.npy',packed['offsets'],OUTPUT)
                offsets = packed['offsets'].copy()
            else:
                np.testing.assert_array_equal(packed['offsets'],offsets)
            channels[name] = save_array(directory/(name+'.npy'),packed['features'],OUTPUT)
            del packed
        entries[key] = dict(yaw=yaw,gated_hands=list(gates),offsets=offsets_descriptor,channels=channels)
    result = dict(yaw=yaw,identity=IDENTITY,views=entries,seconds=time.perf_counter()-tick)
    progress.parent.mkdir(exist_ok=True)
    atomic_json(progress,result)
    return dict(yaw=yaw,views=entries,seconds=result['seconds'],resumed=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,default=DEFAULT_ARTIFACTS)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--yaw',type=int,choices=YAWS,help='Diagnostic single-yaw build; not valid for serving')
    args = parser.parse_args()
    output = args.output or args.base/'views';output.mkdir(parents=True,exist_ok=True)
    manifest = json.loads((args.base/'manifest.json').read_text())
    identity = dict(format_version=FORMAT_VERSION,base_manifest_sha256=sha(args.base/'manifest.json'),
        base_run_id=manifest['run_id'],deployment_sha256=manifest['artifacts']['deployment.pkl'],
        builder_code_sha256=sha(Path(__file__)),templates=manifest['templates'],yaws=list(YAWS),
        gates=[list(g) for g in GATES],storage='Uncompressed float32 features / int64 offsets; exact all-one masks reconstructed')
    identity_path = output/'identity.json'
    if identity_path.exists():
        if json.loads(identity_path.read_text())!=identity:
            raise ValueError('View build inputs changed; use a fresh --output directory')
    else:atomic_json(identity_path,identity)
    # Conservative upper bound before trimming: existing source bodies plus
    # all fitted transformed dimensions, with no quantization/compression.
    import pickle
    with (args.base/'deployment.pkl').open('rb') as stream:data=pickle.load(stream)
    frames = sum(len(b['times']) for b in data['bodies'])
    dimensions = sum(v.shape[0] for v in data['metric'].values())+sum(v.shape[0] for m in data['gated_metrics'].values() for v in m.values())
    upper = len(YAWS)*frames*dimensions*4
    used = sum(p.stat().st_size for p in output.rglob('*.npy') if '.partial.' not in p.name)
    if shutil.disk_usage(output).free < max(0,upper-used)+2*1024**3:
        raise ValueError(f'Insufficient free space for views (upper bound {upper/1024**3:.2f} GiB plus 2 GiB headroom)')
    del data
    started = time.perf_counter();angles=[args.yaw] if args.yaw is not None else list(YAWS)
    views = {};timings=[]
    context = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=context,
            initializer=initialize,initargs=(args.base,output,identity)) as pool:
        for i,result in enumerate(pool.map(one,angles),1):
            views.update(result['views']);timings.append(dict(yaw=result['yaw'],seconds=result['seconds'],resumed=result['resumed']))
            print(f"{i}/{len(angles)} yaw {result['yaw']:+d}: 4 patterns, {result['seconds']:.2f}s"+(' (verified resume)' if result['resumed'] else ''),flush=True)
    complete = args.yaw is None and len(views)==len(YAWS)*len(GATES)
    files = {d['path']:d for entry in views.values() for d in [entry['offsets'],*entry['channels'].values()]}
    final = dict(identity,complete=complete,views=views,bytes=sum(d['bytes'] for d in files.values()),
                 files=len(files),elapsed_seconds=time.perf_counter()-started,per_yaw=timings)
    atomic_json(output/'manifest.json',final)
    print(json.dumps(dict(complete=complete,views=len(views),files=final['files'],gib=final['bytes']/1024**3,
                         elapsed_seconds=final['elapsed_seconds'])),flush=True)


if __name__=='__main__':main()
