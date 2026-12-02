"""Build a cleaned, reference-only deployment of the newer projected-3D method."""
import argparse
import json
from pathlib import Path
import pickle
import time

import numpy as np

from projected import (REP,REF19,BANK,RESULTS,CANDIDATES,DEFAULT_ARTIFACTS,sha,atomic_pickle,
    body,projected,expand,anchor_medians,ANCHORS,CHANNELS,trim,channel,transform,pack,Kernel,visibility,CFG)
from projected import ARTIFACTS


def read(path): return json.loads(path.read_text())


REFERENCE = {'001','002','003','004','006','007','008','009','010','011','014','018','021','022','024','025','026','027','028'}
VALIDATION = {'013','015','016'}


def ref19_rows():
    """Rows of the research ref19 protocol (artifacts/inputs/takes.json order) and their per-take inputs."""
    rows = read(ARTIFACTS/'inputs/takes.json')
    keep = [i for i,r in enumerate(rows) if r['signer_id'] in REFERENCE|VALIDATION]
    return [rows[i] for i in keep], keep


def ref19_items(keep):
    items = []
    for path in sorted((ARTIFACTS/'inputs').glob('inputs_*.pkl')):
        with path.open('rb') as stream: items += pickle.load(stream)
    return [items[i] for i in keep]


def prepare_rows(candidates):
    rows,bodies = [],[]
    for i,row in enumerate(candidates,1):
        path = BANK/'takes'/f"{row['take']}.npz"
        assert sha(path)==row['sha256'], f"Source changed: {row['take']}"
        with np.load(path,allow_pickle=False) as a:
            b = body({k:a[k] for k in ('front__current_rts','current_observation_weights',
                                       'current_temporal_only_hands','front__times')})
        assert b is not None and trim(projected(b,0.)) is not None
        rows.append(row); bodies.append(b)
        if i%1000==0: print(f'Prepared {i}/{len(candidates)} source bodies',flush=True)
    return rows,bodies


def calibration(directory,records):
    """Recompute scale/fill/hub from cleaned reference rows AND columns only."""
    rows,_ = ref19_rows()
    take_indices = {r['take']:i for i,r in enumerate(rows)}
    old_columns = np.flatnonzero([r['signer_id'] in REFERENCE for r in rows])
    col_lookup = {int(j):i for i,j in enumerate(old_columns)}
    indices = np.array([take_indices[r['take']] for r in records])
    columns = np.array([col_lookup[int(i)] for i in indices])
    signers = np.array([r['signer_id'] for r in records])
    scales,fill = [],[]
    hub = np.empty((len(records),3),np.float32)
    source_hashes = {}
    for c,name in enumerate(CHANNELS):
        paths = [REF19/f'L_{REP}_{o}_{name}.npy' for o in ('plain','mirq')]
        arrays = [np.load(p,mmap_mode='r') for p in paths]
        source_hashes.update({p.name:sha(p) for p in paths})
        # Research scale uses every second reference row, all reference columns.
        values = np.asarray(arrays[0][np.ix_(indices[::2],columns)])
        finite = values[np.isfinite(values)]
        scale = np.float32(np.median(finite)); missing = np.float32(np.percentile(finite,95)/scale)
        assert np.isfinite(scale) and scale>0 and np.isfinite(missing)
        scales.append(scale); fill.append(missing)
        del values,finite
        for lo in range(0,len(records),128):
            hi = min(lo+128,len(records)); mapped = columns[lo:hi]
            parts = []
            for array in arrays:
                x = np.asarray(array[np.ix_(indices,mapped)],np.float32)/scale
                x[~np.isfinite(x)] = missing; parts.append(x)
            best = np.minimum(*parts)
            for j in range(hi-lo):
                v = best[signers!=signers[lo+j],j]
                hub[lo+j,c] = np.partition(v,20)[:20].mean()
        print(f'Calibrated cleaned {name} scales and 20-neighbor cross-signer hub',flush=True)
    return np.array(scales,np.float32),np.array(fill,np.float32),hub,source_hashes,indices


def factor_calibration(directory,records,bodies,metric,gated_metrics,indices,kernel):
    sample = np.random.default_rng(1).choice(len(records),150,replace=False)
    items = ref19_items(ref19_rows()[1])
    queries = [trim(items[int(indices[j])]['F2']['front']) for j in sample]
    frontal = [trim(projected(b,0.)) for b in bodies]
    factors = {():np.ones(3,np.float32)}
    base_medians = {}
    for gs,gm in gated_metrics.items():
        saved = directory/('factor-'+''.join(map(str,gs))+'.pkl')
        if saved.exists():
            with saved.open('rb') as stream: factors[gs] = pickle.load(stream)
            continue
        values = np.ones(3,np.float32)
        for c,(name,s) in enumerate(CHANNELS.items()):
            if name not in gm: continue
            if name not in base_medians:
                G = pack([transform(channel(g,s),metric[name]) for g in frontal])
                Q = [transform(channel(q,s),metric[name]) for q in queries]
                d = kernel.batch(Q,G); d[np.arange(len(sample)),sample] = np.nan
                base_medians[name] = np.nanmedian(d[np.isfinite(d)])
            G = pack([transform(channel(visibility.gate(g,gs),s),gm[name]) for g in frontal])
            Q = [transform(channel(visibility.gate(q,gs),s),gm[name]) for q in queries]
            d = kernel.batch(Q,G); d[np.arange(len(sample)),sample] = np.nan
            values[c] = base_medians[name]/np.nanmedian(d[np.isfinite(d)])
            assert np.isfinite(values[c]) and values[c]>0
            print(f'Calibrated hand gate {gs} / {name}: {values[c]:.7g}',flush=True)
        factors[gs] = values; atomic_pickle(saved,values)
    return factors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT_ARTIFACTS)
    parser.add_argument('--threads',type=int,default=4)
    args = parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    candidate_path = CANDIDATES
    candidates = read(candidate_path)
    assert len(candidates)==7940 and len({r['take'] for r in candidates})==7940
    assert len({r['gloss'] for r in candidates})==400
    assert not ({r['signer_id'] for r in candidates}&{'012','013','015','016','019','020','023'})
    assert '008038' not in {r['take'] for r in candidates}
    config_path = RESULTS/'main_results.json'  # written by research/src/05_main_results.ipynb
    config = next(r for r in read(config_path)['configurations'] if r['k']==3 and r['rep']==REP)
    assert config['hub']=='channel'
    model_paths = [REF19/f'kissme_{REP}{suffix}.npz' for suffix in ('','_gateL','_gateR','_gateLR')]
    identity = dict(candidates_sha256=sha(candidate_path),
        trained_metric_sha256={p.name:sha(p) for p in model_paths},
        configuration=config,
        descriptor_settings=CFG,template_selection='all 7940 verified reference templates',
        calibration='Cleaned reference rows/columns only; 150 reference queries for visibility-pattern scale factors',
        yaw_canonical='Cleaned reference templates only; validation/test poses excluded')
    identity_path = args.output/'identity.json'
    if identity_path.exists():
        assert read(identity_path)==identity,'Build inputs changed; use a fresh --output directory'
    else: identity_path.write_text(json.dumps(identity,ensure_ascii=False,indent=2))
    if (args.output/'manifest.json').exists():
        print('Deployment already complete; integrity checked by ProjectedRecognizer.',flush=True)
        return
    started = time.perf_counter()
    prepared_path = args.output/'prepared.pkl'
    if prepared_path.exists():
        with prepared_path.open('rb') as stream: records,bodies = pickle.load(stream)
    else:
        records,bodies = prepare_rows(candidates); atomic_pickle(prepared_path,(records,bodies))
    cal_path = args.output/'calibration.pkl'
    if cal_path.exists():
        with cal_path.open('rb') as stream: scales,fill,hub,hashes,indices = pickle.load(stream)
    else:
        scales,fill,hub,hashes,indices = calibration(args.output,records)
        atomic_pickle(cal_path,(scales,fill,hub,hashes,indices))
    with np.load(model_paths[0],allow_pickle=False) as a: metric = dict(a)
    gated = {}
    for gs,path in zip(((0,),(1,),(0,1)),model_paths[1:]):
        with np.load(path,allow_pickle=False) as a: gated[gs] = dict(a)
    kernel = Kernel(args.output/'native',args.threads)
    try: factors = factor_calibration(args.output,records,bodies,metric,gated,indices,kernel)
    finally: kernel.close()
    medians = [anchor_medians(*expand(b)) for b in bodies]
    canonical = np.array([np.median([m[0][j] for m in medians if m[1][j]],axis=0)
                          if any(m[1][j] for m in medians) else np.zeros(3) for j in range(len(ANCHORS))])
    deployment = dict(records=records,bodies=bodies,metric=metric,gated_metrics=gated,
        scales=scales,fill=fill,hub=hub,factors=factors,weights=np.array(config['weights'],np.float32),
        alpha=config['alpha'],canonical=canonical,distance=float(np.median([b['distance'] for b in bodies])))
    atomic_pickle(args.output/'deployment.pkl',deployment)
    manifest = dict(identity,run_id=sha(identity_path),source_distance_sha256=hashes,
        artifacts={'deployment.pkl':sha(args.output/'deployment.pkl')},
        templates=len(records),labels=400,build_seconds=time.perf_counter()-started,
        visibility_scale_factors={str(k):v.tolist() for k,v in factors.items()})
    temporary = args.output/'manifest.partial.json'
    temporary.write_text(json.dumps(manifest,ensure_ascii=False,allow_nan=False,indent=2))
    temporary.replace(args.output/'manifest.json')
    print(f'Built {len(records)}-template projected deployment in {manifest["build_seconds"]:.1f}s',flush=True)


if __name__=='__main__': main()
