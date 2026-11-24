"""Separate common physical error admission from same-operator qualification.

Uncertainty is the observed reference refinement change, not a rigorous bound
on the exact solution. Boundary cases are deferred, never rounded into a pass.
"""
from __future__ import annotations
import numpy as np


def metrics(candidate, reference):
    x,y=np.asarray(candidate),np.asarray(reference)
    if x.shape!=y.shape or x.ndim!=2 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Metrics require matching finite channel arrays')
    norms=np.linalg.norm(y,axis=1); error=np.linalg.norm(x-y,axis=1)
    nonzero=norms>0
    relative=[float(a/b) if b else None for a,b in zip(error,norms)]
    total=float(np.linalg.norm(y))
    return dict(global_relative_l2=float(np.linalg.norm(x-y)/total) if total else None,
                max_channel_relative_l2=max((v for v in relative if v is not None),default=None),
                per_channel_relative_l2=relative,
                per_channel_absolute_rms=(error/np.sqrt(y.shape[1])).tolist(),
                global_absolute_rms=float(np.linalg.norm(x-y)/np.sqrt(y.size)),
                zero_channels=np.flatnonzero(~nonzero).tolist(),
                reference_channel_energy=(norms**2).tolist())


def _passes(m,target,uncertainty=0.):
    if uncertainty<0 or not np.isfinite(uncertainty):
        raise ValueError('Reference refinement change must be finite and nonnegative')
    if m['global_relative_l2'] is not None and m['global_relative_l2']+uncertainty>target['global']:
        return False
    if m['max_channel_relative_l2'] is not None and m['max_channel_relative_l2']+uncertainty>target['per_channel']:
        return False
    absolute=target.get('zero_absolute_rms')
    if m['zero_channels'] and (absolute is None or any(
            m['per_channel_absolute_rms'][r]>absolute for r in m['zero_channels'])):
        return False
    return True


def _pair_metrics(candidate,reference):
    if candidate['case_sha256']!=reference['case_sha256']:
        raise ValueError('Case identity mismatch')
    result={}
    for kind,shape in [('H',(32,149)),('D',(32,256))]:
        x,y=np.asarray(candidate[kind+'_sc']),np.asarray(reference[kind+'_sc'])
        if x.shape!=shape or y.shape!=shape:
            raise ValueError('Incomplete acquisition')
        if kind=='D' and (np.iscomplexobj(x) or np.iscomplexobj(y)):
            raise ValueError('RF must be signed real samples')
        result[kind]=metrics(x,y)
    return result


def grade(candidate,reference,target,same_operator_reference=None):
    if not 0<target['global']<=target['per_channel']:
        raise ValueError('Invalid error target')
    observed=_pair_metrics(candidate,reference)
    raw_pass=all(_passes(m,target) for m in observed.values())
    uncertainty=reference.get('uncertainty',{})
    stable_pass=all(_passes(m,target,float(uncertainty.get(k,0.))) for k,m in observed.items())
    if not reference.get('qualified',False):
        status='reference_unqualified'
    elif not candidate.get('numerical_control_qualified',False):
        status='numerical_unqualified'
    elif not raw_pass:
        status='common_error_exceeded'
    elif not stable_pass:
        status='reference_refinement_required'
    else:
        status='pass'
    same_status='not_checked'; same_metrics=None
    if same_operator_reference is not None:
        same_metrics=_pair_metrics(candidate,same_operator_reference)
        same_target={'global':.01,'per_channel':.02,
                     'zero_absolute_rms':target.get('zero_absolute_rms')}
        if not same_operator_reference.get('qualified',False):
            same_status='reference_unqualified'
        elif not candidate.get('same_operator_control_qualified',False):
            same_status='quadrature_unqualified'
        elif not all(_passes(m,same_target) for m in same_metrics.values()):
            same_status='error_exceeded'
        elif not all(_passes(m,same_target,float(same_operator_reference.get('uncertainty',{}).get(k,0.)))
                     for k,m in same_metrics.items()):
            same_status='reference_refinement_required'
        else:
            same_status='pass'
    common=status=='pass'; same=same_status=='pass'
    is_ka=candidate.get('backend') in ('cuda_cpp','ka','muss')
    return dict(status=status,common_qualified=common,same_operator_qualified=same,
                same_operator_status=same_status,paper_qualified=common and (same if is_ka else True),
                case_sha256=candidate['case_sha256'],settings_sha256=candidate['settings_sha256'],
                reference_sha256=reference['reference_sha256'],target=dict(target),
                metrics=observed,same_operator_metrics=same_metrics,
                same_operator_reference_sha256=(same_operator_reference or {}).get('reference_sha256'))


def select_configurations(records,policy):
    subset=policy.get('subset','common')
    if subset not in ('common','paper'):
        raise ValueError('Selection subset must be common or paper')
    selected={}
    for row in records:
        if not row.get(subset+'_qualified',False):
            continue
        cost=float(row['rf_seconds'])
        if not np.isfinite(cost) or cost<=0:
            raise ValueError('Selection requires positive measured pilot cost')
        key=(row.get('case_sha256',''),row['backend'])
        tie=(cost,row['config_id'])
        if key not in selected or tie<(selected[key]['rf_seconds'],selected[key]['config_id']):
            selected[key]=dict(row)
    return [selected[k] for k in sorted(selected)]
