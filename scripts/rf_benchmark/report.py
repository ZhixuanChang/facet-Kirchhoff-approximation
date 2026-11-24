"""Produce ratios only from complete, same-contract, qualified repetitions."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import statistics
import numpy as np
from .supervisor import file_sha,receipt_valid
from .identity import validate_execution_identity

PHASES=('preparation_seconds','assemble_seconds','incident_seconds','solve_seconds',
        'receive_seconds','response_seconds','synthesis_seconds')


def model_limits(surface,full_wave,global_tolerance=.01,channel_tolerance=.02):
    from .qualification import metrics
    if not surface.get('qualified') or not full_wave.get('qualified'):
        raise ValueError('Both independent references must be qualified')
    if surface['case_sha256']!=full_wave['case_sha256']:
        raise ValueError('Model comparison case mismatch')
    out=dict(case_sha256=surface['case_sha256'],surface_reference_sha256=surface['reference_sha256'],
             full_wave_reference_sha256=full_wave['reference_sha256'],
             global_numerical_tolerance=global_tolerance,channel_numerical_tolerance=channel_tolerance)
    for k in ('H','D'):
        s,f=surface[k+'_sc'],full_wave[k+'_sc'];m=metrics(s,f)
        if m['global_relative_l2'] is None or m['zero_channels']:
            raise ValueError('Relative conditional bounds require nonzero full-wave channels')
        ratio=float(np.linalg.norm(s)/np.linalg.norm(f))
        channel_ratios=np.linalg.norm(s,axis=1)/np.linalg.norm(f,axis=1)
        out[k]=dict(metrics=m,norm_ratio=ratio,
                    global_lower_bound=max(0.,m['global_relative_l2']-global_tolerance*ratio),
                    channel_lower_bounds=np.maximum(0.,np.array(m['per_channel_relative_l2'])-
                        channel_tolerance*channel_ratios).tolist(),
                    surface_reference_observed_change=surface.get('uncertainty',{}).get(k),
                    full_wave_reference_observed_change=full_wave.get('uncertainty',{}).get(k))
    return out


def summarize_reference_pairs(directory):
    from .campaign import load_reference
    root=Path(directory)
    names={2:('qualified-S-ka2-v1','ka2-formal-fullwave-4x8-extra16'),
           5:('qualified-S-ka5-v1','formal-fullwave-4x8-extra16')}
    rows=[]
    for ka,(s,f) in names.items():
        row=model_limits(load_reference(root/s),load_reference(root/f))
        row.update(ka=ka,surface_directory=s,full_wave_directory=f)
        rows.append(row)
    return dict(schema_version='matched-sphere-reference-summary-v1',cases=rows,
                interpretation='Conditional bounds against archived qualified references; refinement changes are empirical, not rigorous continuum error bounds.')


def _cell(rows,subset):
    if len(rows)!=3 or sorted(r['repeat'] for r in rows)!=[1,2,3]:
        raise ValueError('Exactly three distinct complete repetitions required')
    first=rows[0]
    values=[]
    for row in rows:
        identity=validate_execution_identity(row.get('execution_identity'))
        selection=row.get('selection_sha256')
        if not isinstance(selection,str) or len(selection)!=64 or any(c not in '0123456789abcdef' for c in selection):
            raise ValueError('Missing or invalid frozen selection SHA')
        if selection!=first.get('selection_sha256'):
            raise ValueError('Cell mixes frozen selection identities')
        if any(identity[k+'_sha256']!=first['execution_identity'][k+'_sha256']
               for k in ('host','policy','source','build')):
            raise ValueError('Cell mixes execution identities')
        if row['status']!='completed' or not row.get(subset+'_qualified',False):
            raise ValueError('Unqualified/failed repetitions cannot supply a ratio')
        if any(row[k]!=first[k] for k in ('case_sha256','reference_sha256','settings_sha256','target','backend')):
            raise ValueError('Cell mixes acquisition/reference/configuration identities')
        try:
            rf_seconds=float(row['rf_seconds'])
            phases={k:float(v) for k,v in row['stages'].items()}
        except (KeyError,TypeError,ValueError) as exc:
            raise ValueError('Invalid RF cost or stage value') from exc
        if not math.isfinite(rf_seconds) or rf_seconds<=0 or any(
            not math.isfinite(v) or v<0 for v in phases.values()):
            raise ValueError('RF cost must be positive and all stages finite/nonnegative')
        if 'synthesis_seconds' not in phases:
            raise ValueError('RF synthesis cost missing')
        total=sum(phases.get(k,0.) for k in PHASES)
        if not math.isfinite(total) or abs(total-rf_seconds)>max(.01,.001*rf_seconds):
            raise ValueError('Phase sum does not reproduce RF-ready total')
        values.append(rf_seconds)
    return dict(backend=first['backend'],settings_sha256=first['settings_sha256'],
                selection_sha256=first['selection_sha256'],execution_identity=first['execution_identity'],
                median_seconds=statistics.median(values),range_seconds=[min(values),max(values)])


def matched_ratio(bem_rows,ka_rows,subset='common'):
    if subset not in ('common','paper'):raise ValueError('Unknown qualification subset')
    bem,ka=_cell(bem_rows,subset),_cell(ka_rows,subset)
    if bem['selection_sha256']!=ka['selection_sha256'] or any(
        bem['execution_identity'][k+'_sha256']!=ka['execution_identity'][k+'_sha256']
        for k in ('host','policy')):
        raise ValueError('Compared methods have different frozen selection, host or execution policy')
    if any(bem_rows[0][k]!=ka_rows[0][k] for k in ('case_sha256','reference_sha256','target')):
        raise ValueError('Compared methods have different physical cases or accuracy targets')
    if ka['backend']!='cuda_cpp' or bem['backend'] not in ('dense64','dense128','fmm'):
        raise ValueError('Expected one BEM backend and one KA backend')
    return dict(case_sha256=bem_rows[0]['case_sha256'],reference_sha256=bem_rows[0]['reference_sha256'],
                selection_sha256=bem['selection_sha256'],
                host_sha256=bem['execution_identity']['host_sha256'],
                policy_sha256=bem['execution_identity']['policy_sha256'],
                target=bem_rows[0]['target'],subset=subset,bem=bem,ka=ka,
                ratio=bem['median_seconds']/ka['median_seconds'])


def summarize_matched_campaign(directory):
    groups={};incomplete=[]
    for path in sorted(Path(directory).rglob('grade.json')):
        row=json.loads(path.read_text(encoding='utf-8'))
        if not receipt_valid(path.parent) or row.get('result_sha256')!=file_sha(path.parent/'result.json'):
            incomplete.append(str(path.parent));continue
        key=(row['case_sha256'],row['reference_sha256'],json.dumps(row['target'],sort_keys=True),
             row['backend'],row['settings_sha256'])
        groups.setdefault(key,[]).append(row)
    ratios=[];rejected=[]
    for key,ka in groups.items():
        if key[3]!='cuda_cpp':continue
        for bkey,bem in groups.items():
            if bkey[:3]!=key[:3] or bkey[3]=='cuda_cpp':continue
            for subset in ('common','paper'):
                try:ratios.append(matched_ratio(bem,ka,subset))
                except ValueError as exc:rejected.append(dict(ka=key[4],bem=bkey[4],subset=subset,reason=str(exc)))
    return dict(ratios=ratios,rejected=rejected,incomplete=incomplete,
                note='An empty ratio list is a valid negative/incomplete outcome, never an implied speedup.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory');p.add_argument('--references',action='store_true');args=p.parse_args()
    result=summarize_reference_pairs(args.directory) if args.references else summarize_matched_campaign(args.directory)
    print(json.dumps(result,indent=2))
