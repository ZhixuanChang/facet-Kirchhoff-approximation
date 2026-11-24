"""Replay independent sphere reference qualification from frozen source bytes.

Run: python -m rf_benchmark.reference_campaign --contract case.json --output NEW_DIR
Resume qualification only: same command with --qualify-only (output must exist).
Audit an existing selected bundle: --audit-bundle BUNDLE_DIR (read only).
The compute recipe is deliberately fixed: exact modal tails, independent
Legendre cross, cap polar/tail/aperture refinements and direct global S cross.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import numpy as np

_SOURCE_BYTES=Path(__file__).read_bytes()
NUMERICAL_FILES=('__init__.py','contract.py','reference.py','reference_cap.py')
BUDGET=.0005


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()).hexdigest()

def file_hash(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_once(path,value):
    path=Path(path)
    if path.exists():
        if json.loads(path.read_text())!=value: raise ValueError(f'Immutable receipt differs: {path}')
    else:
        with path.open('x',encoding='utf-8') as stream: json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def qualify_checks(case_sha256,checks,required,budget=BUDGET):
    """Fail closed on missing/foreign checks; retain measured budget failures."""
    missing=set(required)-set(checks)
    if missing: raise ValueError(f'Missing reference checks: {sorted(missing)}')
    if any(checks[k].get('case_sha256')!=case_sha256 for k in required):
        raise ValueError('Reference check case identity mismatch')
    if not 0<budget<=.001: raise ValueError('Invalid reference budget')
    uncertainty={}
    for field in ('H','D'):
        values=[checks[key][field][name] for key in required for name in ('global_relative_l2','max_channel_relative_l2')]
        if not all(np.isfinite(v) and v>=0 for v in values): raise ValueError('Invalid numerical check')
        uncertainty[field]=float(max(values))
    result=dict(qualified=all(v<=budget for v in uncertainty.values()),case_sha256=case_sha256,
                qualification_budget_fraction=budget,uncertainty=uncertainty,checks=checks,
                uncertainty_interpretation='maximum observed global/per-channel refinement and cross change; empirical, not rigorous error bound')
    result['reference_sha256']=digest(result)
    return result


def audit_bundle(directory):
    directory=Path(directory); q=json.loads((directory/'qualification.json').read_text())
    if q['reference_sha256']!=digest({k:v for k,v in q.items() if k!='reference_sha256'}): raise ValueError('Qualification identity mismatch')
    if q['response_sha256']!=file_hash(directory/'response.npz'): raise ValueError('Response hash mismatch')
    result=json.loads((directory/'result.json').read_text())
    if result['case_sha256']!=q['case_sha256'] or result['response_sha256']!=q['response_sha256']: raise ValueError('Result identity mismatch')
    arrays=np.load(directory/'response.npz')
    if arrays['H_sc'].shape!=(32,149) or arrays['D_sc'].shape!=(32,256): raise ValueError('Incomplete response')
    if np.iscomplexobj(arrays['D_sc']) or not all(np.isfinite(arrays[k]).all() for k in ('H_sc','D_sc')): raise ValueError('Invalid response arrays')
    return q


def _load_snapshot(folder):
    name='_rf_reference_snapshot_'+digest(str(Path(folder).resolve()))[:16]
    spec=importlib.util.spec_from_file_location(name,Path(folder)/'__init__.py',submodule_search_locations=[str(folder)])
    package=importlib.util.module_from_spec(spec);sys.modules[name]=package;spec.loader.exec_module(package)
    from importlib import import_module
    return tuple(import_module(name+'.'+part) for part in ('contract','reference','reference_cap'))


def _specifications():
    specs={}
    for aperture in ('4x8','8x16'):
        for extra in (0,8,16): specs[f'fw-{aperture}-extra{extra}']=dict(kind='full_wave',method='modal',aperture=aperture,extra=extra)
    specs['fw-4x8-legendre']=dict(kind='full_wave',method='legendre',aperture='4x8',extra=0)
    for polar in (12,18,24): specs[f'S-4x8-polar{polar}']=dict(kind='S',method='cap',aperture='4x8',polar=polar,extra=0)
    specs['S-8x16-polar24']=dict(kind='S',method='cap',aperture='8x16',polar=24,extra=0)
    for extra in (8,16): specs[f'S-4x8-polar24-extra{extra}']=dict(kind='S',method='cap',aperture='4x8',polar=24,extra=extra)
    specs['S-4x8-global128']=dict(kind='S',method='global',aperture='4x8',polar=128,extra=0)
    return specs


def _pairs():
    return {'full_wave':{'tail0to8':('fw-4x8-extra0','fw-4x8-extra8'),'tail8to16':('fw-4x8-extra8','fw-4x8-extra16'),'aperture4x8to8x16':('fw-4x8-extra16','fw-8x16-extra16'),'independent_legendre':('fw-4x8-extra16','fw-4x8-legendre')},
            'S':{'polar12to18':('S-4x8-polar12','S-4x8-polar18'),'polar18to24':('S-4x8-polar18','S-4x8-polar24'),'aperture4x8to8x16':('S-4x8-polar24','S-8x16-polar24'),'harmonic_tail0to8':('S-4x8-polar24','S-4x8-polar24-extra8'),'harmonic_tail8to16':('S-4x8-polar24-extra8','S-4x8-polar24-extra16'),'independent_global128':('S-4x8-polar24','S-4x8-global128')}}


def prepare(contract_path,output,source_snapshot=None):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    if Path(__file__).read_bytes()!=_SOURCE_BYTES: raise ValueError('Driver changed since import')
    origin=Path(source_snapshot) if source_snapshot else Path(__file__).parent
    folder=output/'source'/'rf_benchmark';folder.mkdir(parents=True)
    source_hashes={}
    for name in NUMERICAL_FILES:
        payload=(origin/name).read_bytes();(folder/name).write_bytes(payload)
        source_hashes['source/rf_benchmark/'+name]=hashlib.sha256(payload).hexdigest()
    (output/'source'/'reference_campaign.py').write_bytes(_SOURCE_BYTES)
    source_hashes['source/reference_campaign.py']=hashlib.sha256(_SOURCE_BYTES).hexdigest()
    contract,_,_=_load_snapshot(folder)
    canonical=contract.load_contract(contract_path)
    if canonical['array']['aperture_order']!=[4,8]:
        raise ValueError('Replay requires supplied common 4x8 acquisition')
    # Canonical pulse/FFT values are evidence, not values to regenerate on this
    # host: FFT implementations can differ by one ULP across platforms.
    refined=copy.deepcopy(canonical)
    array=refined['array']
    nodes,weights=contract._ports(array['centers_m'],array['width_m'],array['height_m'],(8,16))
    array['aperture_order']=[8,16]
    refined['tx_nodes_m']=nodes.tolist()
    refined['rx_nodes_m']=nodes.tolist()
    refined['aperture_weights']=weights.tolist()
    refined['case_sha256']=contract.contract_digest(refined)
    contract.validate_contract(refined)
    contracts={'4x8':canonical,'8x16':refined}
    for name,value in contracts.items():write_once(output/f'contract-{name}.json',value)
    recipe=dict(schema_version='independent-reference-replay-v1',case_sha256=canonical['case_sha256'],contracts={k:v['case_sha256'] for k,v in contracts.items()},source_snapshots=source_hashes,artifacts=_specifications(),pairs=_pairs(),budget=BUDGET)
    write_once(output/'recipe.json',recipe)
    return recipe


def verify_snapshot(output,recipe):
    for name,identity in recipe['source_snapshots'].items():
        if file_hash(Path(output)/name)!=identity: raise ValueError('Frozen source identity mismatch: '+name)


def validate_recipe(output,recipe):
    if (recipe.get('schema_version')!='independent-reference-replay-v1' or
        recipe.get('artifacts')!=_specifications() or digest(recipe.get('pairs'))!=digest(_pairs()) or
        recipe.get('budget')!=BUDGET):
        raise ValueError('Reference recipe omits or changes required checks/settings')
    verify_snapshot(output,recipe)
    contract,_,_=_load_snapshot(Path(output)/'source'/'rf_benchmark')
    for aperture in ('4x8','8x16'):
        value=contract.load_contract(Path(output)/f'contract-{aperture}.json')
        if value['case_sha256']!=recipe['contracts'][aperture]: raise ValueError('Contract identity mismatch')
    if recipe['case_sha256']!=recipe['contracts']['4x8']: raise ValueError('Selected case identity mismatch')


def compute(output,recipe):
    output=Path(output);validate_recipe(output,recipe)
    contract,reference,cap=_load_snapshot(output/'source'/'rf_benchmark')
    for key,spec in recipe['artifacts'].items():
        destination=output/key
        if destination.exists(): raise ValueError('Fresh computation cannot reuse artifact directory: '+key)
        destination.mkdir();c=contract.load_contract(output/f"contract-{spec['aperture']}.json")
        started=time.perf_counter()
        if spec['method']=='modal':h=reference.modal_transfer(c,spec['extra'])
        elif spec['method']=='legendre':h=reference.legendre_transfer(c,spec['extra'])
        elif spec['method']=='cap':h=cap.cap_harmonic_transfer(c,spec['polar'],spec['extra'])
        else:h=reference.smooth_s_transfer(c,spec['polar'])
        d=contract.synthesize_scattered(h,c);seconds=time.perf_counter()-started
        verify_snapshot(output,recipe)
        np.savez(destination/'response.npz',H_sc=h,D_sc=d,frequencies=c['frequencies_hz'],time=c['time_s'])
        receipt=dict(status='completed',kind=spec['kind'],case_sha256=c['case_sha256'],settings=spec,source_snapshots=recipe['source_snapshots'],response_sha256=file_hash(destination/'response.npz'),seconds=seconds)
        write_once(destination/'result.json',receipt);print(json.dumps(dict(artifact=key,seconds=seconds)),flush=True)


def qualify(output,recipe):
    output=Path(output);validate_recipe(output,recipe)
    _,reference,_=_load_snapshot(output/'source'/'rf_benchmark')
    loaded={}
    for key,spec in recipe['artifacts'].items():
        directory=output/key
        if not (directory/'result.json').exists(): raise ValueError('Missing completed artifact: '+key)
        result=json.loads((directory/'result.json').read_text())
        if result.get('status')!='completed' or result.get('case_sha256')!=recipe['contracts'][spec['aperture']] or result.get('settings')!=spec or result.get('source_snapshots')!=recipe['source_snapshots']: raise ValueError('Artifact identity mismatch: '+key)
        if result['response_sha256']!=file_hash(directory/'response.npz'): raise ValueError('Artifact response hash mismatch: '+key)
        a=np.load(directory/'response.npz')
        if a['H_sc'].shape!=(32,149) or a['D_sc'].shape!=(32,256) or np.iscomplexobj(a['D_sc']):raise ValueError('Incomplete or unsigned acquisition: '+key)
        loaded[key]={k:a[k].copy() for k in ('H_sc','D_sc')}
    bundles=[]
    for kind,pairs in recipe['pairs'].items():
        checks={name:dict(case_sha256=recipe['case_sha256'],artifacts=list(pair),**{k:reference.error_metrics(loaded[pair[0]][k+'_sc'],loaded[pair[1]][k+'_sc']) for k in ('H','D')})for name,pair in pairs.items()}
        q=qualify_checks(recipe['case_sha256'],checks,list(pairs),recipe['budget'])
        selected='fw-4x8-extra16' if kind=='full_wave' else 'S-4x8-polar24'
        q.update(kind=kind,selected_response='.',source_snapshots=recipe['source_snapshots'],response_sha256=file_hash(output/selected/'response.npz'),recipe_sha256=digest(recipe))
        q.pop('reference_sha256');q['reference_sha256']=digest(q)
        write_once(output/selected/'qualification.json',q);bundles.append(dict(directory=selected,qualified=q['qualified'],reference_sha256=q['reference_sha256'],uncertainty=q['uncertainty']))
    return bundles


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--contract');parser.add_argument('--output');parser.add_argument('--source-snapshot',help='directory containing frozen numerical package files')
    parser.add_argument('--qualify-only',action='store_true');parser.add_argument('--plan-only',action='store_true');parser.add_argument('--audit-bundle')
    args=parser.parse_args(argv)
    if args.audit_bundle:
        q=audit_bundle(args.audit_bundle);print(json.dumps(dict(qualified=q['qualified'],reference_sha256=q['reference_sha256'])));return 0
    if not args.output:parser.error('--output is required')
    output=Path(args.output)
    if args.qualify_only:
        recipe=json.loads((output/'recipe.json').read_text())
    else:
        if not args.contract:parser.error('--contract is required for a fresh replay')
        recipe=prepare(args.contract,output,args.source_snapshot)
        if args.plan_only:return 0
        compute(output,recipe)
    print(json.dumps(qualify(output,recipe),indent=2));return 0

if __name__=='__main__':raise SystemExit(main())
