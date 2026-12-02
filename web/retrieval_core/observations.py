"""Single-view observation processing shared by queries and support templates."""
from dataclasses import asdict, dataclass
import hashlib
import json
import numpy as np
from signlib import descriptor as representation
from signlib.skeleton import BODY


@dataclass(frozen=True)
class ObservationConfig:
    confidence_fraction: float = .25
    maximum_root_wrist_distance: float = .35
    duplicate_hand_radius: float = .20
    fill_gap_seconds: float = 0.
    smooth: bool = False
    trim: bool = False
    target_fps: float = 12.5
    max_frames: int = 64

    def identity(self):
        return hashlib.sha256(json.dumps(asdict(self),sort_keys=True).encode()).hexdigest()


def observation_masks(kp,score,wh,config):
    points=np.asarray(kp,dtype=np.float64).copy()
    scores=np.asarray(score)
    positive=scores[:,BODY]
    positive=positive[np.isfinite(positive)&(positive>0)]
    threshold=config.confidence_fraction*(float(np.quantile(positive,.95)) if positive.size else np.inf)
    valid=np.isfinite(points).all(-1)&np.isfinite(scores)&(scores>threshold)
    valid &= (points>=0).all(-1)&(points<wh).all(-1)
    initial=valid.copy()
    widths=np.linalg.norm(points[:,5]-points[:,6],axis=-1)
    anchors=valid[:,5]&valid[:,6]&(widths>1e-6)
    scale=float(np.median(widths[anchors])) if anchors.any() else 1.
    roots=(91,112);wrists=(9,10)
    root_valid=initial[:,roots]
    body_valid=initial[:,wrists]
    separation=np.linalg.norm(points[:,9]-points[:,10],axis=-1)/scale
    root_separation=np.linalg.norm(points[:,91]-points[:,112],axis=-1)/scale
    counts=[]
    for hand,(root,wrist) in enumerate(zip(roots,wrists)):
        other=1-hand
        own_distance=np.linalg.norm(points[:,root]-points[:,wrist],axis=-1)/scale
        other_distance=np.linalg.norm(points[:,root]-points[:,wrists[other]],axis=-1)/scale
        anchored_other=np.linalg.norm(points[:,roots[other]]-points[:,wrists[other]],axis=-1)/scale
        inconsistent=root_valid[:,hand]&body_valid[:,hand]&(own_distance>config.maximum_root_wrist_distance)
        duplicate=(root_valid[:,hand]&root_valid[:,other]&body_valid[:,other]
                   &(separation>.5)&(root_separation<config.duplicate_hand_radius)
                   &(other_distance<.25)&(anchored_other<.20)&(own_distance>.5)
                   &~body_valid[:,hand])
        accepted=root_valid[:,hand]&~inconsistent&~duplicate
        # A hand with no trusted root cannot contribute independent fingertips
        # to global trajectories, even when those individual tips score highly.
        valid[:,root:root+21] &= accepted[:,None]
        counts.append(dict(root_unavailable_frames=int((~root_valid[:,hand]).sum()),
                           inconsistent_root_frames=int(inconsistent.sum()),
                           duplicate_root_frames=int(duplicate.sum())))
    return points,valid,initial,dict(threshold=threshold,shoulder_width=scale,hand_gates=counts)


def _fill_short_gaps(points,valid,times,wh,maximum):
    filled=np.zeros_like(valid)
    if maximum<=0:return filled
    interval=float(np.median(np.diff(times)))
    for root,wrist in [(91,9),(112,10)]:
        for joint in range(root,root+21):
            good=np.flatnonzero(valid[:,joint])
            for lo,hi in zip(good[:-1],good[1:]):
                if hi==lo+1:continue
                idx=np.arange(lo+1,hi)
                if times[hi]-times[lo] > maximum+interval+1e-8:continue
                if not valid[idx,wrist].all():continue
                weight=(times[idx]-times[lo])/(times[hi]-times[lo])
                values=points[lo,joint]+weight[:,None]*(points[hi,joint]-points[lo,joint])
                inside=(values>=0).all(-1)&(values<wh).all(-1)
                points[idx[inside],joint]=values[inside]
                valid[idx[inside],joint]=True;filled[idx[inside],joint]=True
    return filled


def trim_features(payload):
    velocity=payload['features'][:,72:].reshape(-1,2,2)
    valid=payload['mask'][:,72:].reshape(-1,2,2).all(-1)
    speed=np.where(valid,np.linalg.norm(velocity,axis=-1),0).sum(-1)
    speed=np.convolve(speed,np.ones(5)/5,'same')
    indices=np.flatnonzero(speed>.15*speed.max())
    lo,hi=(max(0,int(indices[0])-1),min(len(velocity),int(indices[-1])+2)) if len(indices) else (0,len(velocity))
    if hi-lo<4:lo,hi=0,len(velocity)
    return {k:(np.ascontiguousarray(v[lo:hi]) if k!='penalties' else v) for k,v in payload.items()},[lo,hi]


def extract_features(native,config=ObservationConfig()):
    times=np.asarray(native['timestamps'],np.float64)
    if len(times)<4 or not np.isfinite(times).all() or not (np.diff(times)>0).all():
        raise ValueError('Insufficient or invalid native timestamps')
    wh=np.asarray(native['wh'])
    points,valid,original,details=observation_masks(native['kp'],native['score'],wh,config)
    filled=_fill_short_gaps(points,valid,times,wh,config.fill_gap_seconds)
    if config.smooth and len(points)>=3:
        spacing=np.diff(times);continuous=(spacing[:-1]<=1.5*np.median(spacing))&(spacing[1:]<=1.5*np.median(spacing))
        permitted=valid[:-2]&valid[1:-1]&valid[2:]&continuous[:,None]
        average=(points[:-2]+2*points[1:-1]+points[2:])/4
        points[1:-1]=np.where(permitted[:,:,None],average,points[1:-1])
    settings={**representation.CONFIG,'target_fps':config.target_fps,'max_frames':config.max_frames}
    payload,metadata=representation.descriptor(points,valid,times,settings)
    if not metadata['valid']:raise ValueError('Insufficient reliable arm/hand observations')
    bounds=[0,len(payload['features'])]
    if config.trim:payload,bounds=trim_features(payload)
    metadata.update(details,observation_config=asdict(config),observation_config_id=config.identity(),
        native_frames=len(times),filled_point_observations=int(filled.sum()),
        rejected_point_observations=int((original&~valid).sum()),trim_bounds=bounds,
        native_hand_visibility=[float(valid[:,r:r+21].mean()) for r in [91,112]])
    provenance=dict(kp=points,valid=valid,observed=valid&~filled,filled=filled,timestamps=times,wh=wh)
    return payload,metadata,provenance
