"""Replayable campaign stages; qualification precedes frozen timing selection."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
import numpy as np

from .contract import build_contract,load_contract,settings_digest
from .qualification import grade,metrics,select_configurations,_passes
from .supervisor import atomic_json,file_sha,run_worker


def load_response(directory):
    directory=Path(directory)
    result=json.loads((directory/'result.json').read_text(encoding='utf-8'))
    if result.get('status') not in ('completed','ok'):
        raise ValueError('Incomplete numerical result')
    if result.get('response_sha256')!=file_sha(directory/'response.npz'):
        raise ValueError('Response hash mismatch')
    with np.load(directory/'response.npz',allow_pickle=False) as z:
        result.update(H_sc=z['H_sc'].copy(),D_sc=z['D_sc'].copy())
        for name,alias in [('frequencies','frequencies_hz'),('time','time_s')]:
            if name in z:result[name]=z[name].copy()
            elif alias in z:result[name]=z[alias].copy()
    return result


def load_reference(directory):
    result=load_response(directory)
    q=json.loads((Path(directory)/'qualification.json').read_text(encoding='utf-8'))
    expected=settings_digest({k:v for k,v in q.items() if k!='reference_sha256'})
    if q.get('reference_sha256')!=expected:
        raise ValueError('Reference qualification identity mismatch')
    if result['case_sha256']!=q['case_sha256']:
        raise ValueError('Reference qualification case mismatch')
    # The reference builder binds its selected array and controls in this receipt.
    if q.get('response_sha256')!=result['response_sha256']:
        raise ValueError('Reference qualification array mismatch')
    result.update(q)
    return result


def check_control_settings(original,refined):
    permitted={'triangle_order','edge_order','frequency_block','tx_block','workspace_mb',
               'quadrature','gmres_tol','gmres_restart','gmres_maxiter','fmm_order','fmm_ncrit'}
    changes={k for k in set(original)|set(refined) if original.get(k)!=refined.get(k)}
    if not changes or changes-permitted:
        raise ValueError('Numerical control must preserve geometry, operator, precision and backend')


def control_margin(candidate,control,reference,target):
    """Reserve observed control changes in the actual reference normalization."""
    details={};passed=True
    for kind in ('H','D'):
        x,y,z=(v[kind+'_sc'] for v in (candidate,control,reference))
        observed=metrics(x,z);refined=metrics(y,z)
        # Shift the difference by z so metrics uses ||z||, never ||control||.
        delta=metrics(z+x-y,z)
        reserved=dict(observed)
        name='global_relative_l2'
        reserved[name]=observed[name]+delta[name] if observed[name] is not None else None
        per=[None if a is None else a+b for a,b in
             zip(observed['per_channel_relative_l2'],delta['per_channel_relative_l2'])]
        reserved['per_channel_relative_l2']=per
        reserved['max_channel_relative_l2']=max((v for v in per if v is not None),default=None)
        reserved['per_channel_absolute_rms']=[a+b for a,b in
            zip(observed['per_channel_absolute_rms'],delta['per_channel_absolute_rms'])]
        uncertainty=float(reference.get('uncertainty',{}).get(kind,0.))
        ok=_passes(refined,target,uncertainty) and _passes(reserved,target,uncertainty)
        details[kind]=dict(qualified=ok,refined_metrics=refined,control_change=delta,
                           reserved_metrics=reserved)
        passed &= ok
    return dict(qualified=bool(passed),metrics=details)


def qualify_directory(directory,reference_dir,target,*,control_dir,same_reference_dir=None):
    directory=Path(directory);candidate=load_response(directory);control=load_response(control_dir)
    if candidate['case_sha256']!=control['case_sha256']:
        raise ValueError('Fixed-geometry control case mismatch')
    check_control_settings(candidate['settings'],control['settings'])
    stability={kind:metrics(candidate[kind+'_sc'],control[kind+'_sc']) for kind in ('H','D')}
    budget=min(.01,target['global']/5)
    zero=target.get('zero_absolute_rms')
    candidate['numerical_control_qualified']=all(_passes(m,
        {'global':budget,'per_channel':2*budget,'zero_absolute_rms':zero}) for m in stability.values())
    candidate['same_operator_control_qualified']=all(_passes(m,
        {'global':.001,'per_channel':.001,'zero_absolute_rms':zero}) for m in stability.values())
    reference=load_reference(reference_dir)
    same=load_reference(same_reference_dir) if same_reference_dir else None
    result=grade(candidate,reference,target,same)
    common_margin=control_margin(candidate,control,reference,target)
    if result['common_qualified'] and not common_margin['qualified']:
        result.update(common_qualified=False,paper_qualified=False,status='control_refinement_required')
    same_margin=None
    if same is not None:
        same_margin=control_margin(candidate,control,same,
            {'global':.01,'per_channel':.02,'zero_absolute_rms':zero})
        if result['same_operator_qualified'] and not same_margin['qualified']:
            result.update(same_operator_qualified=False,paper_qualified=False,
                          same_operator_status='control_refinement_required')
    result.update(config_id=candidate['settings_sha256'][:16],backend=candidate['backend'],
        rf_seconds=candidate['rf_seconds'],settings=candidate['settings'],
        response_sha256=candidate['response_sha256'],control_response_sha256=control['response_sha256'],
        stability=stability,numerical_control_qualified=candidate['numerical_control_qualified'],
        same_operator_control_qualified=candidate['same_operator_control_qualified'],
        common_control_margin=common_margin,same_operator_control_margin=same_margin,
        execution_identity=candidate.get('execution_identity'),
        result_sha256=file_sha(directory/'result.json'),pilot_directory=str(directory.resolve()),
        control_directory=str(Path(control_dir).resolve()),
        control_result_sha256=file_sha(Path(control_dir)/'result.json'),
        same_reference_directory=str(Path(same_reference_dir).resolve()) if same_reference_dir else None)
    target_id=settings_digest(target)[:12]
    atomic_json(directory/f'qualification-{target_id}.json',result)
    return result


def seal_selection(value):
    result={k:v for k,v in value.items() if k!='selection_sha256'}
    result['selection_sha256']=settings_digest(result)
    return result


def validate_selection(selection,case_sha256,reference_sha256):
    from .identity import validate_execution_identity
    if seal_selection(selection)['selection_sha256']!=selection.get('selection_sha256'):
        raise ValueError('Selection changed after freezing')
    if selection['case_sha256']!=case_sha256 or selection['reference_sha256']!=reference_sha256:
        raise ValueError('Selection case/reference mismatch')
    subset=selection.get('subset')
    if subset not in ('common','paper'):raise ValueError('Selection subset must be explicit')
    ids=[];backends=set();shared=None
    for c in selection['configurations']:
        if not c.get(subset+'_qualified') or not c.get('common_qualified') or c['settings_sha256']!=settings_digest(c['settings']):
            raise ValueError('Timing requires frozen qualified configurations')
        if any(c.get(k)!=selection[k] for k in ('case_sha256','reference_sha256','target')):
            raise ValueError('Configuration case/reference/target differs from selection')
        identity=c.get('execution_identity')
        if not identity:raise ValueError('Formal timing requires frozen execution identity')
        validate_execution_identity(identity)
        common=(identity['host_sha256'],identity['policy_sha256'])
        if shared is not None and common!=shared:raise ValueError('Selection mixes hosts or timing policies')
        shared=common
        if c['settings'].get('backend')!=c['backend']:raise ValueError('Backend differs from frozen settings')
        backends.add(c['backend'])
        ids.append(c['config_id'])
    if len(set(ids))!=len(ids):raise ValueError('Duplicate frozen configuration')
    if 'cuda_cpp' not in backends or not backends.intersection(('dense64','dense128','fmm')):
        raise ValueError('Formal repeats require a jointly qualified KA/BEM pair')
    if backends-{'cuda_cpp','dense64','dense128','fmm'}:raise ValueError('Unsupported timing backend')
    return selection


def validate_pilot(config):
    """Bind replay and control inputs to the files used for frozen selection."""
    from .identity import validate_execution_identity
    pilot=load_response(config['pilot_directory'])
    for k in ('case_sha256','settings_sha256','response_sha256','backend','execution_identity'):
        if pilot.get(k)!=config.get(k):raise ValueError('Frozen pilot identity changed: '+k)
    if file_sha(Path(config['pilot_directory'])/'result.json')!=config['result_sha256']:
        raise ValueError('Frozen pilot receipt changed')
    validate_execution_identity(pilot['execution_identity'])
    control=load_response(config['control_directory'])
    if (control['response_sha256']!=config['control_response_sha256'] or
        file_sha(Path(config['control_directory'])/'result.json')!=config['control_result_sha256']):
        raise ValueError('Frozen control changed')
    return pilot


def worker_command(settings,contract_path,settings_path,directory,*,scripts_root,
                   bem_python=None,ka_python=None,gpu_lock=None):
    root=Path(scripts_root);backend=settings['backend']
    if backend=='cuda_cpp':
        cmd=[ka_python or str(Path.home()/'muss/.venv/bin/python'),
             str(root/'muss-benchmark/run_muss_sphere_rf.py'),'worker','--level',str(settings['mesh_level']),
             '--directory',str(directory)]
    else:
        cmd=[bem_python or str(Path.home()/'bempp-cl/.venv/bin/python'),
             str(root/'bempp-benchmark/run_bempp_benchmark.py'),'worker','--backend',backend,
             '--case',f"n{settings['mesh_level']}",'--directory',str(directory)]
    cmd+=['--contract',str(contract_path),'--settings',str(settings_path)]
    return ['flock',str(gpu_lock)]+cmd if gpu_lock else cmd


def time_selection(selection,contract_path,reference_dir,out,*,scripts_root,gpu_lock=None):
    contract=load_contract(contract_path);reference=load_reference(reference_dir)
    validate_selection(selection,contract['case_sha256'],reference['reference_sha256'])
    if not reference['qualified']:raise ValueError('Reference remains unqualified')
    pilots={config['config_id']:validate_pilot(config) for config in selection['configurations']}
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    for repeat in range(1,4):
        for config in selection['configurations']:
            directory=out/f"{config['config_id']}-rep{repeat}"
            settings_path=out/f"{config['config_id']}-settings.json"
            if settings_path.exists():
                if json.loads(settings_path.read_text())!=config['settings']:
                    raise ValueError('Frozen settings file mismatch')
            else:atomic_json(settings_path,config['settings'])
            identity_path=out/f"{config['config_id']}-execution-identity.json"
            atomic_json(identity_path,config['execution_identity'])
            cmd=worker_command(config['settings'],contract_path,settings_path,directory,
                               scripts_root=scripts_root,gpu_lock=gpu_lock)
            receipt=run_worker(cmd,directory,env=dict(os.environ,
                RF_BENCH_EXPECTED_IDENTITY=str(identity_path.resolve())))
            if receipt['status']!='completed':continue
            value=load_response(directory)
            if value['settings_sha256']!=config['settings_sha256']:
                raise ValueError('Timed worker settings changed')
            if value.get('execution_identity')!=config['execution_identity']:
                raise ValueError('Timed source/build/host/policy changed')
            same_dir=config.get('same_reference_directory')
            if same_dir and load_reference(same_dir)['reference_sha256']!=config['same_operator_reference_sha256']:
                raise ValueError('Frozen same-operator reference changed')
            graded=qualify_directory(directory,reference_dir,selection['target'],
                control_dir=config['control_directory'],same_reference_dir=same_dir)
            pilot=pilots[config['config_id']]
            replay={k:metrics(value[k+'_sc'],pilot[k+'_sc']) for k in ('H','D')}
            replay_ok=all(_passes(m,{'global':1e-5,'per_channel':1e-5,
                'zero_absolute_rms':selection['target'].get('zero_absolute_rms')}) for m in replay.values())
            graded['common_qualified'] &= replay_ok
            graded['paper_qualified'] &= replay_ok
            graded.update(repeat=repeat,config_id=config['config_id'],backend=config['backend'],
                          qualification_status=graded['status'],status=receipt['status'],
                          rf_seconds=value['rf_seconds'],stages=value['stages'],
                          replay=replay,selection_sha256=selection['selection_sha256'],
                          result_sha256=file_sha(directory/'result.json'))
            atomic_json(directory/'grade.json',graded)


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('freeze');p.add_argument('--ka',type=float,default=5);p.add_argument('--out',type=Path,required=True)
    p=sub.add_parser('status');p.add_argument('directory',type=Path)
    p=sub.add_parser('reference');p.add_argument('--contract',required=True);p.add_argument('--out',required=True)
    p.add_argument('--kind',choices=['full_wave','S'],default='full_wave');p.add_argument('--surface-order',type=int,default=32)
    p=sub.add_parser('qualify');p.add_argument('--run',required=True);p.add_argument('--reference',required=True)
    p.add_argument('--control',required=True);p.add_argument('--same-reference');p.add_argument('--target',nargs=2,type=float,default=[.1,.2])
    p=sub.add_parser('select');p.add_argument('--rows',required=True);p.add_argument('--out',required=True)
    p.add_argument('--subset',choices=['common','paper'],default='common')
    p=sub.add_parser('time');p.add_argument('--selection',required=True);p.add_argument('--contract',required=True)
    p.add_argument('--reference',required=True);p.add_argument('--out',required=True)
    p.add_argument('--scripts-root',default=str(Path(__file__).resolve().parents[1]));p.add_argument('--gpu-lock')
    args=parser.parse_args()
    if args.command=='freeze':
        if args.out.exists():raise ValueError('Frozen contract already exists')
        atomic_json(args.out,build_contract({'ka':args.ka},(4,8)))
    elif args.command=='status':
        for p in sorted(args.directory.rglob('receipt.json')):
            r=json.loads(p.read_text());print(p.parent.name,r['status'],r.get('process_seconds'))
    elif args.command=='reference':
        from .reference import run
        print(json.dumps(run(load_contract(args.contract),args.out,args.kind,args.surface_order)))
    elif args.command=='qualify':
        print(json.dumps(qualify_directory(args.run,args.reference,dict(zip(('global','per_channel'),args.target)),
                         control_dir=args.control,same_reference_dir=args.same_reference),indent=2))
    elif args.command=='select':
        records=json.loads(Path(args.rows).read_text());chosen=select_configurations(records,{'subset':args.subset})
        if not chosen:raise ValueError('No configurations qualify; record negative outcome instead of timing')
        first=chosen[0]
        if any((r['case_sha256'],r['reference_sha256'],r['target'])!=
               (first['case_sha256'],first['reference_sha256'],first['target']) for r in chosen):
            raise ValueError('Selection mixes case/reference/targets')
        value=seal_selection(dict(case_sha256=first['case_sha256'],reference_sha256=first['reference_sha256'],
                                  target=first['target'],subset=args.subset,configurations=chosen))
        validate_selection(value,first['case_sha256'],first['reference_sha256'])
        atomic_json(args.out,value)
    elif args.command=='time':
        time_selection(json.loads(Path(args.selection).read_text()),args.contract,args.reference,args.out,
                       scripts_root=args.scripts_root,gpu_lock=args.gpu_lock)


if __name__=='__main__':main()
