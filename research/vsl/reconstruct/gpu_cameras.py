"""Batched FP64 camera refinement across takes (GPU, or torch on CPU), reusing the production
family selection of calibrate.py; only the least-squares optimizer is replaced."""
from unittest.mock import patch

from . import calibrate as cal
from .cameras import flatten
from .gpu_refine import SolverOptions, solve_bundles  # noqa: F401  (re-exported for callers)


def chosen_camera(refinement,starts):
    selected=refinement['selected']
    if selected is None:
        feasible=[r for r in refinement['families']['fixed']['results'] if not r['reasons']]
        selected=min(feasible,key=lambda r:(r['solver']['final_cost'],r['id'])) if feasible else starts[0]
    return selected


def compact(refinement,starts,data,config):
    chosen=chosen_camera(refinement,starts)
    vu,vw=flatten(data,data['masks']['validation'])
    return {'selected_model':refinement['selected_model'],'stable_upgrade':refinement['selected'] is not None,
            'selected_seed':chosen['id'],'validation':cal.validation_metrics(chosen,vu,vw,config),
            'families':{name:{'stable':f['stable'],'near_cost_starts':f['near_cost_starts'],
                        'starts':[{'id':r['id'],'cost':r['solver']['final_cost'],
                                   'success':r['solver']['success'],'nfev':r['solver']['nfev'],
                                   'reasons':r['reasons'],'validation':r['validation']} for r in f['results']]}
                        for name,f in refinement['families'].items()},
            'gpu_profiles':refinement.get('gpu_profiles',[])}


def many_gpu(cases,options):
    config=cal.CalibrationConfig()
    states=[]
    for data,starts in cases:
        vu,vw=flatten(data,data['masks']['validation'])
        states.append({'data':data,'starts':starts,'baseline':cal.validation_metrics(starts[0],vu,vw,config),
                       'families':{},'selected':None,'selected_model':None})
    profiles=[]
    for name in ('fixed','focal','center_extension'):
        groups={}
        for state in states:
            families,starts=state['families'],state['starts']
            if name=='fixed':
                seeds=starts; focal=False; center=False
                reference=state['baseline']; threshold=0.
            else:
                parent='focal' if name=='center_extension' and families['focal']['chosen'] is not None else 'fixed'
                by_id={r['id']:r for r in families[parent]['results']}
                seeds=[by_id.get(s['id'],s) for s in starts]
                focal=name=='focal' or parent=='focal'; center=name=='center_extension'
                ref=families[parent]['chosen'] or families['fixed']['best']
                reference=ref['validation'] if ref else state['baseline']
                threshold=config.min_intrinsic_improvement
            state['pending']=(seeds,focal,center,reference,threshold)
            groups.setdefault((focal,center),[]).append(state)
        for (focal,center),group in groups.items():
            bundles=[]
            for state in group:
                data=state['data']; fit=data['masks']['fit']
                bundles.extend(cal.Bundle(data['uv'][fit],data['weights'][fit],data['dimensions'],s,config,focal,center)
                               for s in state['pending'][0])
            solutions,profile=solve_bundles(bundles,options)
            profiles.append(dict(profile,model=name,focal=focal,takes=len(group)))
            offset=0
            for state in group:
                data=state['data']; seeds,_,_,reference,threshold=state.pop('pending')
                results=[]
                for seed,solution in zip(seeds,solutions[offset:offset+len(seeds)]):
                    with patch.object(cal,'least_squares',lambda *a,_s=solution,**kw:_s):
                        results.append(cal.refine_start(data,seed,config,focal,center))
                offset+=len(seeds)
                assessment=cal.assess_family(results,config)
                passing=[r for r in results if r['id'] in assessment['near_cost_starts']
                         and cal.improved(r['validation'],reference,threshold)
                         and cal.improved(r['validation'],state['baseline'],0.)]
                chosen=min(passing,key=lambda r:(r['validation']['median_px'],r['id'])) if assessment['stable'] and passing else None
                state['families'][name]={**assessment,'results':results,'chosen':chosen}
                if chosen is not None:state['selected'],state['selected_model']=chosen,name
    return states,profiles
