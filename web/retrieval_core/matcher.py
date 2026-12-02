"""Masked weighted and full-matrix learned DTW, with support-only calibration."""
from dataclasses import dataclass,field
import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import numpy as np

BLOCKS=(slice(0,32),slice(32,72),slice(72,76))
AMPLITUDES=(1.,4.,3.)


def clean(payload):
    x=np.asarray(payload['features'],np.float32)
    mask=np.asarray(payload['mask'],np.uint8)
    if x.ndim!=2 or x.shape[1]!=76 or x.shape!=mask.shape or len(x)<1:
        raise ValueError('Expected nonempty [frames,76] features and matching mask')
    if not np.isin(mask,[0,1]).all() or not np.isfinite(x[mask.astype(bool)]).all():
        raise ValueError('Invalid visibility mask or nonfinite observed coordinates')
    # Storage placeholder only: every missing coordinate remains explicitly masked.
    return np.ascontiguousarray(np.where(mask,x,0),dtype=np.float32),np.ascontiguousarray(mask)


def mirror(payload):
    x,m=clean(payload);n=len(x)
    order=[1,0,3,2,5,4]+list(range(11,16))+list(range(6,11))
    def parts(a):return [a[:,:32].reshape(n,16,2)[:,order].copy(),a[:,32:72].reshape(n,2,10,2)[:,::-1].copy(),a[:,72:].reshape(n,2,2)[:,::-1].copy()]
    xp=parts(x)
    for p in xp:p[...,0]*=-1
    return dict(features=np.ascontiguousarray(np.concatenate([p.reshape(n,-1) for p in xp],1)),
                mask=np.ascontiguousarray(np.concatenate([p.reshape(n,-1) for p in parts(m)],1)))


@dataclass
class MaskedMetric:
    transform:np.ndarray
    importance:np.ndarray
    block_neutral:np.ndarray
    missing_prior:float
    minimum_common_reliability:float=.1
    metadata:dict=field(default_factory=dict)

    def __post_init__(self):
        self.transform=np.ascontiguousarray(self.transform,dtype=np.float64)
        if self.transform.shape!=(76,76) or not np.isfinite(self.transform).all():raise ValueError('Invalid full metric transform')
        self.matrix=np.ascontiguousarray(self.transform.T@self.transform)
        self.importance=np.ascontiguousarray(self.importance,dtype=np.float64)
        self.block_neutral=np.ascontiguousarray(self.block_neutral,dtype=np.float64)
        if self.importance.shape!=(76,) or (self.importance<0).any() or not np.isfinite(self.importance).all() or self.importance.sum()<=0:
            raise ValueError('Invalid coordinate reliability weights')
        self.importance/=self.importance.sum()
        if self.block_neutral.shape!=(3,) or not np.isfinite(self.block_neutral).all() or (self.block_neutral<=0).any():raise ValueError('Invalid missing-block calibration')
        if not np.isfinite(self.missing_prior) or self.missing_prior<=0 or not 0<self.minimum_common_reliability<=1:raise ValueError('Invalid missing-evidence policy')

    @classmethod
    def calibrate(cls,checkpoint,features,labels,seed=20261122,pairs=24000):
        """Keep the full trained transform; calibrate unknown evidence on support only."""
        with np.load(checkpoint) as a:
            transform=a['transform'].astype(float)
            variance=(np.diag(a['same_covariance'])+np.diag(a['different_covariance']))/2
        matrix=transform.T@transform
        importance=np.diag(matrix)*np.maximum(variance,1e-12)
        importance=np.maximum(importance,1e-12);importance/=importance.sum()
        rng=np.random.default_rng(seed);left=[];right=[]
        while len(left)<pairs:
            i,j=map(int,rng.integers(0,len(features),size=2))
            if labels[i]==labels[j]:continue
            left.append((i,int(rng.integers(len(features[i]['features'])))))
            right.append((j,int(rng.integers(len(features[j]['features'])))))
        x=np.array([features[i]['features'][t] for i,t in left],float)
        y=np.array([features[i]['features'][t] for i,t in right],float)
        common=np.array([features[i]['mask'][t] for i,t in left],bool)&np.array([features[i]['mask'][t] for i,t in right],bool)
        delta=np.where(common,x-y,0);reliability=common@importance
        energy=np.einsum('ni,ij,nj->n',delta,matrix,delta,optimize=True)
        enough=reliability>=.5
        if enough.sum()<100:raise ValueError('Insufficient support-only calibration overlap')
        prior=max(float(np.median(np.maximum(0,energy[enough])/reliability[enough])),1e-9)
        neutral=[]
        for block,amplitude in zip(BLOCKS,AMPLITUDES):
            count=common[:,block].sum(1);eligible=count>=(block.stop-block.start)/2
            costs=(delta[:,block]**2).sum(1)*amplitude**2*(block.stop-block.start)/np.maximum(count,1)
            neutral.append(max(float(np.median(costs[eligible])),1e-6))
        with Path(checkpoint).open('rb') as f:checkpoint_hash=hashlib.file_digest(f,'sha256').hexdigest()
        return cls(transform,importance,np.array(neutral),prior,metadata=dict(
            transform_checkpoint_sha256=checkpoint_hash,seed=seed,negative_frame_pairs=pairs,
            eligible_full_metric_pairs=int(enough.sum()),calibration_scope='support only',query_data_used=False,
            policy='Exact PSD full matrix on jointly observed coordinates; reliability normalization and unknown-evidence prior'))

    def save(self,path):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        temporary=path.with_suffix('.partial.npz')
        np.savez_compressed(temporary,transform=self.transform,importance=self.importance,block_neutral=self.block_neutral,
            missing_prior=self.missing_prior,minimum_common_reliability=self.minimum_common_reliability,metadata_json=json.dumps(self.metadata,sort_keys=True))
        temporary.replace(path)

    @classmethod
    def load(cls,path):
        with np.load(path) as a:return cls(a['transform'],a['importance'],a['block_neutral'],float(a['missing_prior']),
            float(a['minimum_common_reliability']),json.loads(str(a['metadata_json'])))


def pack_gallery(payloads,metric):
    arrays=[clean(p) for p in payloads]
    if not arrays:raise ValueError('No usable gallery observations')
    x=np.ascontiguousarray(np.concatenate([a[0] for a in arrays]))
    mask=np.ascontiguousarray(np.concatenate([a[1] for a in arrays]))
    # Used only for pairs with all 76 coordinates observed. Partial pairs use
    # the exact common-coordinate principal submatrix instead.
    projected=np.ascontiguousarray(x.astype(float)@metric.transform.T)
    offsets=np.cumsum([0]+[len(a[0]) for a in arrays],dtype=np.int64)
    return dict(features=x,mask=mask,projected=projected,offsets=offsets)


class Matcher:
    def __init__(self,metric,cache,threads=4,band_fraction=.3):
        self.metric=metric;self.threads=int(threads);self.band_fraction=float(band_fraction)
        if self.threads<1 or not 0<=self.band_fraction<=1:raise ValueError('Invalid matcher parameters')
        source=Path(__file__).with_name('masked_dtw.cpp');signature=hashlib.sha256(source.read_bytes()).hexdigest()[:20]
        cache=Path(cache);cache.mkdir(parents=True,exist_ok=True);library=cache/f'masked_{signature}.so'
        with (cache/'compile.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not library.exists():
                temporary=library.with_name(library.name+f'.{os.getpid()}.partial')
                subprocess.run(['g++','-O3','-march=native','-std=c++17','-shared','-fPIC','-fopenmp',str(source),'-o',str(temporary)],check=True,capture_output=True)
                temporary.replace(library)
        self.library=ctypes.CDLL(str(library))
        def ptr(dtype):return np.ctypeslib.ndpointer(dtype=dtype,flags='C_CONTIGUOUS')
        f32,u8,f64,i64=ptr(np.float32),ptr(np.uint8),ptr(np.float64),ptr(np.int64)
        self.library.masked_many.argtypes=[f32,u8,f64,ctypes.c_int,f32,u8,f64,i64,ctypes.c_int,
            f64,f64,f64,ctypes.c_double,ctypes.c_double,ctypes.c_double,ctypes.c_int,ctypes.c_int,f64]
        self.library.masked_many.restype=None

    def distances(self,query,gallery,methods=('weighted','learned'),mirror_query=True):
        modes=(1 if 'weighted' in methods else 0)|(2 if 'learned' in methods else 0)
        if not modes or set(methods)-{'weighted','learned'}:raise ValueError('Unknown matching method')
        result=np.full((2,len(gallery['offsets'])-1),np.inf)
        branches=[query,mirror(query)] if mirror_query else [query]
        for branch in branches:
            x,m=clean(branch);projected=np.ascontiguousarray(x.astype(float)@self.metric.transform.T)
            values=np.empty_like(result)
            self.library.masked_many(x,m,projected,len(x),gallery['features'],gallery['mask'],gallery['projected'],gallery['offsets'],
                values.shape[1],self.metric.matrix,self.metric.importance,self.metric.block_neutral,self.metric.missing_prior,
                self.metric.minimum_common_reliability,self.band_fraction,self.threads,modes,values)
            np.minimum(result,values,out=result)
        return {name:result[i] for i,name in enumerate(['weighted','learned']) if modes&(1<<i)}

    def rank(self,query,gallery,template_labels,label_order=None,methods=('weighted','learned')):
        if len(template_labels)!=len(gallery['offsets'])-1:raise ValueError('Gallery labels do not match features')
        labels=list(label_order) if label_order is not None else sorted(set(template_labels))
        if len(labels)!=len(set(labels)):raise ValueError('Duplicate label IDs')
        lookup={label:i for i,label in enumerate(labels)}
        groups=np.array([lookup[label] for label in template_labels])
        output={}
        for name,d in self.distances(query,gallery,methods).items():
            values=np.full(len(labels),np.inf)
            np.minimum.at(values,groups,d)
            order=np.argsort(values,kind='stable')
            output[name]=dict(label_scores=values,template_distances=d,
                ranking=[dict(label=labels[j],distance=float(values[j]),rank=i+1) for i,j in enumerate(order)])
        return output
