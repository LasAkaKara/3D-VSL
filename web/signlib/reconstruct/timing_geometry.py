"""Geometry timing search promoted from the verified full-pilot audit.

Fit camera geometry on training time blocks, select timing on separate blocks,
and check the selected solution on confirmation blocks. All are development
diagnostics, not independent exposure ground truth. A source-identity veto is
external evidence and must never be represented as an automatic detection.
"""
from dataclasses import asdict, dataclass
from itertools import combinations
import warnings

import cv2
import numpy as np

from .sync_screen import motion_channels, ncc_curves, peak
from .timing_proposal import reconcile

VIEWS=('front','left','right')
PAIRS=tuple(combinations(VIEWS,2))
JOINTS=np.arange(5,11)
MOVING=np.arange(2,6)  # Elbows/wrists in the six-joint subset.


@dataclass(frozen=True)
class Config:
    minimum_overlap:float=.75
    coarse_step:float=1.
    fine_step:float=.1
    refine_basins:int=5
    robust_pixels:float=3.
    max_ransac_iterations:int=1200
    minimum_fit_frames:int=8
    minimum_evaluation_frames:int=4
    block_frames:int=4
    motion_weight:float=.25
    pixel_scale:float=3.
    confirmation_p50_max:float=3.
    confirmation_p90_max:float=10.
    minimum_motion_ncc:float=.45
    window_spread_max_frames:float=1.
    seed:int=20261115


def normalize_pose(pose):
    kp=np.asarray(pose['kp'],float);scores=np.asarray(pose['score'],float)
    wh=np.asarray(pose['wh'],float)
    valid=np.isfinite(kp).all(-1)&np.isfinite(scores)
    positive=scores[np.isfinite(scores)&(scores>0)]
    threshold=(np.percentile(positive,95) if len(positive) else 1.)*.25
    valid&=(scores>=threshold)&(kp>=0).all(-1)&(kp<wh).all(-1)
    return np.where(valid[...,None],kp,np.nan)


def sample(values,query):
    """Linear sampling of native tracks, with no endpoint extrapolation."""
    query=np.round(np.asarray(query,float),9)
    lo=np.floor(query).astype(int);hi=np.ceil(query).astype(int)
    valid=(lo>=0)&(hi<len(values));fraction=(query-lo)[:,None,None]
    a=values[np.clip(lo,0,len(values)-1)];b=values[np.clip(hi,0,len(values)-1)]
    result=(1-fraction)*a+fraction*b
    return np.where(valid[:,None,None],result,np.nan)


def active_frames(points):
    moving=points[:,7:11]
    diff=np.linalg.norm(np.diff(moving,axis=0),axis=-1)
    finite=np.isfinite(diff)
    speed=np.divide(np.where(finite,diff,0).sum(-1),finite.sum(-1),
                    out=np.zeros(len(diff)),where=finite.any(-1))
    speed=np.r_[speed[0],speed]
    width=np.linalg.norm(points[:,5]-points[:,6],axis=-1)
    shoulder=np.nanmedian(width)
    threshold=max(.012*shoulder,.15*np.percentile(speed,95))
    return speed>threshold,speed,threshold


def sampson(F,a,b):
    aa=np.concatenate((a,np.ones((*a.shape[:-1],1))),-1)
    bb=np.concatenate((b,np.ones((*b.shape[:-1],1))),-1)
    fa=aa@F.T;ftb=bb@F
    denominator=np.sqrt((fa[...,:2]**2).sum(-1)+(ftb[...,:2]**2).sum(-1))
    return np.divide((bb*fa).sum(-1),denominator,
                     out=np.full(denominator.shape,np.nan),where=denominator>1e-12)


def fit_fundamental(a,b,config):
    a=np.asarray(a,float).reshape(-1,2);b=np.asarray(b,float).reshape(-1,2)
    good=np.isfinite(a).all(-1)&np.isfinite(b).all(-1);a=a[good];b=b[good]
    if len(a)<16:return None
    cv2.setRNGSeed(config.seed)
    F,mask=cv2.findFundamentalMat(a,b,cv2.USAC_MAGSAC,config.robust_pixels,.999,
                                 config.max_ransac_iterations)
    if F is None or F.shape!=(3,3) or not np.isfinite(F).all():return None
    F/=np.linalg.norm(F)
    if np.linalg.svd(F,compute_uv=False)[1]<1e-5:return None
    return F


def metrics(errors,frame_mask):
    values=np.abs(errors[frame_mask][:,MOVING])
    valid=np.isfinite(values)
    frame_count=int((valid.sum(-1)>=2).sum())
    values=values[valid]
    if not len(values):return {'frames':0,'points':0,'p50':None,'p90':None,'inlier_fraction_3px':None,'score':None}
    p50,p90=np.percentile(values,[50,90])
    # Upper tail matters; static shoulders cannot dominate this score.
    return {'frames':frame_count,'points':int(len(values)),'p50':float(p50),'p90':float(p90),
            'inlier_fraction_3px':float((values<=3).mean()),'score':float(p50+.25*p90)}


def motion_curve(first,second,config,allowed_reference_frames=None):
    a=motion_channels(first)[0];b=motion_channels(second)[0]
    need=max(12,int(np.ceil(config.minimum_overlap*min(len(a),len(b)))))
    grid=np.round(np.arange(-(len(a)-need)*10,(len(b)-need)*10+1)/10,1)
    weights=np.ones(len(a))
    required=need
    if allowed_reference_frames is not None:
        # Each smoothed velocity uses native samples i-1 through i+2. Keep the
        # confirmation frame coordinates out of the motion selection score too.
        allowed=np.asarray(allowed_reference_frames,bool)
        weights=np.array([all(allowed[max(0,i-1):min(len(allowed),i+3)]) for i in range(len(a))],float)
        required=max(6,int(np.ceil(need*weights.mean())))
    family,_,_=ncc_curves(a,b,grid,weights[None],np.array([required]))
    return grid,family[0].mean(-1)


def separated_minima(rows,count,separation=2.):
    result=[]
    for row in sorted(rows,key=lambda r:r['objective']):
        if all(abs(row['lag']-r['lag'])>=separation for r in result):result.append(row)
        if len(result)>=count:break
    return result


def pair_search(first,second,config=Config(),include_lags=()):
    points_a=normalize_pose(first);points_b=normalize_pose(second)
    a=points_a[:,JOINTS];b=points_b[:,JOINTS]
    active,speed,threshold=active_frames(points_a)
    n=len(a);native=np.arange(n)
    # Native frames are all retained. Blocks are solely internal development
    # fit/selection/confirmation roles, not a new recognition evaluation split.
    role=(native//config.block_frames)%4
    masks={'fit':role<2,'selection':role==2,'confirmation':role==3}
    grid,whole_clip_ncc=motion_curve(first,second,config)
    _,ncc=motion_curve(first,second,config,allowed_reference_frames=role!=3)
    finite=np.isfinite(ncc);supported_curve=np.isfinite(whole_clip_ncc)
    if not supported_curve.any() or not finite.any():return {'status':'REVIEW','reasons':['no_supported_motion_curve']}
    lower,upper=float(grid[supported_curve][0]),float(grid[supported_curve][-1])
    cache={}

    def evaluate(lag):
        lag=round(float(lag),4)
        if lag in cache:return cache[lag]
        aligned=sample(b,native+lag)
        valid=np.isfinite(a).all(-1)&np.isfinite(aligned).all(-1)
        supported=(valid.sum(-1)>=4)&active
        train=supported&masks['fit']
        selection=supported&masks['selection']
        if train.sum()<config.minimum_fit_frames or selection.sum()<config.minimum_evaluation_frames:return None
        F=fit_fundamental(a[train],aligned[train],config)
        if F is None:return None
        errors=sampson(F,a,aligned)
        scores={key:metrics(errors,supported&mask) for key,mask in masks.items()}
        if scores['selection']['score'] is None:return None
        correlation=float(np.interp(lag,grid[finite],ncc[finite]))
        objective=scores['selection']['score']/config.pixel_scale+config.motion_weight*(1-correlation)
        row={'lag':lag,'objective':float(objective),'ncc':correlation,'F':F,
             'scores':scores,'active_shared_frames':int(supported.sum()),
             'active_reference_coverage':float(supported.sum()/max(active.sum(),1))}
        cache[lag]=row
        return row

    coarse=np.arange(np.ceil(lower),np.floor(upper)+.01,config.coarse_step)
    # Include separated motion peaks as proposals; geometry also scans the full
    # coarse range so it need not inherit an incorrect motion-only basin.
    motion_proposals=[]
    for k in np.argsort(np.where(finite,ncc,-np.inf))[::-1]:
        lag=float(grid[k])
        if all(abs(lag-other)>2 for other in motion_proposals):motion_proposals.append(lag)
        if len(motion_proposals)>=config.refine_basins:break
    for lag in np.unique(np.r_[coarse,motion_proposals,[v for v in include_lags if lower<=v<=upper]]):evaluate(lag)
    eligible=lambda r:r['ncc']>=config.minimum_motion_ncc and r['active_reference_coverage']>=.65
    pool=[r for r in cache.values() if eligible(r)]
    basins=separated_minima(pool or list(cache.values()),config.refine_basins)
    for basin in basins:
        for lag in np.arange(max(lower,basin['lag']-1),min(upper,basin['lag']+1)+.001,config.fine_step):evaluate(lag)
    if not cache:return {'status':'REVIEW','reasons':['insufficient_active_fit_or_selection_frames'],
                         'active_frames':int(active.sum()),'search_range':[lower,upper]}
    pool=[r for r in cache.values() if eligible(r)]
    pool=pool or list(cache.values())
    best=min(pool,key=lambda r:r['objective'])
    competitor=next((r for r in sorted(pool,key=lambda r:r['objective'])
                     if abs(r['lag']-best['lag'])>1.),None)
    margin=None if competitor is None else competitor['objective']-best['objective']
    # A confirmation window may reject a selected candidate, but is never used
    # to switch the candidate to a better-looking offset.
    reasons=[];confirmation=best['scores']['confirmation']
    if confirmation['frames']<config.minimum_evaluation_frames:reasons.append('insufficient_confirmation_motion')
    elif confirmation['p50']>config.confirmation_p50_max or confirmation['p90']>config.confirmation_p90_max:
        reasons.append('confirmation_geometry_error')
    if best['ncc']<config.minimum_motion_ncc:reasons.append('weak_motion_agreement')
    if margin is None or margin<.05:reasons.append('ambiguous_geometric_peak')
    if best['active_reference_coverage']<.65:reasons.append('inadequate_motion_coverage')
    # Probe timing independently in three contiguous motion windows, holding the
    # selected training F fixed. Same-camera detector error remains a confound.
    window_reports,spread=fixed_windows(best['F'],a,b,active,[lower,upper],config)
    if spread is None or spread>config.window_spread_max_frames:reasons.append('inconsistent_motion_windows')
    selected={k:v for k,v in best.items()}
    return {'status':'REVIEW' if reasons else 'GEOMETRY_CANDIDATE','reasons':reasons,
            'strict_G1_passed':False,'selected':selected,'search_range':[lower,upper],
            'active_frames':int(active.sum()),'motion_threshold_pixels_per_frame':float(threshold),
            'selection_margin_outside_one_frame':margin,'motion_proposals':motion_proposals,
            'window_checks':window_reports,'window_lag_spread_frames':spread,
            'candidates':sorted(cache.values(),key=lambda r:r['lag']),
            'motion_curve_excluding_confirmation':np.c_[grid,ncc],
            'whole_clip_motion_curve_proposals_only':np.c_[grid,whole_clip_ncc],'config':asdict(config)}



def fixed_windows(F,a,b,active,limits,config):
    """Vectorized equivalent of the prototype's fixed-F three-window check."""
    lags=np.round(np.arange(limits[0],limits[1]+.001,.1),1)
    query=np.round(np.arange(len(a))[None,:]+lags[:,None],9)
    lo=np.floor(query).astype(int);hi=np.ceil(query).astype(int)
    inside=(lo>=0)&(hi<len(b));fraction=(query-lo)[...,None,None]
    aligned=(1-fraction)*b[np.clip(lo,0,len(b)-1)]+fraction*b[np.clip(hi,0,len(b)-1)]
    aligned=np.where(inside[...,None,None],aligned,np.nan)
    errors=np.abs(sampson(F,a[None],aligned))[:,:,MOVING]
    windows=[]
    for indices in np.array_split(np.flatnonzero(active),3):
        if not len(indices):windows.append(None);continue
        values=errors[:,indices]
        frame_counts=(np.isfinite(values).sum(-1)>=2).sum(-1)
        eligible=np.flatnonzero(frame_counts>=config.minimum_evaluation_frames)
        if not len(eligible):windows.append(None);continue
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            quantiles=np.nanpercentile(values[eligible],[50,90],axis=(1,2))
        scores=quantiles[0]+.25*quantiles[1]
        slot=int(np.argmin(scores));index=eligible[slot]
        windows.append({'reference_frame_bounds':[int(indices[0])+1,int(indices[-1])+1],
                        'best_lag':float(lags[index]),'geometry_score':float(scores[slot])})
    peaks=[w['best_lag'] for w in windows if w is not None]
    return windows,None if len(peaks)!=3 else float(max(peaks)-min(peaks))




def fixed_check(first,second,lag,report,config):
    full=normalize_pose(first);a=full[:,JOINTS];b=normalize_pose(second)[:,JOINTS]
    native=np.arange(len(a));aligned=sample(b,native+lag)
    active=active_frames(full)[0]
    supported=active&((np.isfinite(a).all(-1)&np.isfinite(aligned).all(-1)).sum(-1)>=4)
    role=(native//config.block_frames)%4
    train=supported&(role<2)
    if train.sum()<config.minimum_fit_frames:return {'status':'REVIEW','lag':float(lag),'reasons':['insufficient_joint_fit_support']}
    F=fit_fundamental(a[train],aligned[train],config)
    if F is None:return {'status':'REVIEW','lag':float(lag),'reasons':['no_joint_F_fit']}
    errors=sampson(F,a,aligned)
    confirmation=metrics(errors,supported&(role==3))
    windows,spread=fixed_windows(F,a,b,active,report['search_range'],config)
    curve=np.array(report['motion_curve_excluding_confirmation'],float)
    valid=np.isfinite(curve[:,1]);correlation=float(np.interp(lag,curve[valid,0],curve[valid,1])) if valid.any() else None
    coverage=float(supported.sum()/max(active.sum(),1));reasons=[]
    if confirmation['frames']<config.minimum_evaluation_frames:reasons.append('insufficient_joint_confirmation')
    elif confirmation['p50']>config.confirmation_p50_max or confirmation['p90']>config.confirmation_p90_max:
        reasons.append('joint_confirmation_geometry_error')
    if spread is None or spread>config.window_spread_max_frames:reasons.append('joint_inconsistent_motion_windows')
    if correlation is None or correlation<config.minimum_motion_ncc:reasons.append('joint_weak_motion_agreement')
    if coverage<.65:reasons.append('joint_inadequate_motion_coverage')
    return {'status':'JOINT_GEOMETRY_SCREEN_PASS' if not reasons else 'REVIEW','reasons':reasons,
            'lag':float(lag),'F':F,'confirmation':confirmation,'window_checks':windows,
            'window_lag_spread_frames':spread,'motion_ncc':correlation,'active_reference_coverage':coverage}

