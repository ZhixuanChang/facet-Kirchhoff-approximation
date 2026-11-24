"""Qualify repaired geometry acquisitions without rewriting the old campaign."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
from s_bvh_campaign.core import sha256, json_write, signed_rf
from s_bvh_campaign.summarize import comparison, confirm_ladder, verify


def validate_run(actual, expected):
    if actual.get('status')!='completed' or actual.get('identity_stable') is not True:
        raise ValueError('Incomplete or unstable acquisition')
    if actual['source']['source_dirty']:
        raise ValueError('Uncommitted runtime source')
    for key in ('source_revision','runtime_source_sha256','binary_sha256','build_manifest_sha256'):
        if actual['source'][key]!=expected['source'][key]:
            raise ValueError('Runtime identity mismatch: '+key)
    for key in ('contract_sha256','mesh_sha256','runner_sha256','order','algorithm','scope'):
        if actual[key]!=expected[key]:
            raise ValueError('Acquisition identity mismatch: '+key)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--old-root',type=Path,required=True)
    p.add_argument('--report',type=Path,required=True)
    p.add_argument('--current',type=Path,required=True)
    args=p.parse_args();root=args.root.resolve();old=args.old_root.resolve()
    baseline=root/'baseline/data/provenance/s-bvh-accuracy.json'
    previous=json.loads(baseline.read_text(encoding='utf8'))
    preflight=json.loads((root/'preflight.json').read_text(encoding='utf8'))
    assert sha256(old/'manifest.json')==preflight['old_root_manifest_sha256']
    old_manifest=json.loads((old/'manifest.json').read_text())
    assert sha256(baseline)==old_manifest['reproducibility-01/paper/data/provenance/s-bvh-accuracy.json']['sha256']
    copies=json.loads((root/'copies.json').read_text(encoding='utf8'))
    for rel,row in copies.items():
        assert (root/rel).stat().st_size==row['bytes'] and sha256(root/rel)==row['sha256'],rel
    expected_source=preflight['source'];requests=json.loads((root/'requests.json').read_text())
    metas={};arrays={};verified={}
    for request in requests:
        av=request['arguments']
        def option(key,default=None):
            return av[av.index(key)+1] if key in av else default
        folder=Path(option('--output'));name=folder.name
        assert folder.parent==root
        verified[name]=dict(payload_files=verify(folder),manifest_sha256=sha256(folder/'manifest.json'))
        meta=json.loads((folder/'result.json').read_text());metas[name]=meta
        contract_path=Path(option('--contract'));mesh_path=Path(option('--mesh'))
        module=request['module'].split('.')[-1]
        expected=dict(source=expected_source,contract_sha256=sha256(contract_path),mesh_sha256=sha256(mesh_path),
                      runner_sha256=sha256(root/f'reproducibility/scripts/s_bvh_campaign/{module}.py'),
                      order=int(option('--order')),algorithm=option('--algorithm','bvh' if module=='scene_native' else 'auto'),
                      scope=option('--scope','scene' if module=='scene_native' else 'target'))
        validate_run(meta,expected)
        c=json.loads(contract_path.read_text())
        if not meta.get('mask_run'):
            with np.load(folder/'response.npz') as z: a={k:z[k] for k in z.files}
            assert all(np.isfinite(v).all() for v in a.values())
            assert np.array_equal(a['frequencies'],c['frequencies_hz'])
            assert np.array_equal(a['time'],c['time_s'])
            assert a['H_tx'].shape==(len(c['source_weights']),len(c['source_weights']),len(c['frequencies_hz']))
            assert np.array_equal(np.einsum('t,trf->rf',c['source_weights'],a['H_tx']),a['H_sc'])
            assert np.array_equal(signed_rf(a['H_sc'],c),a['D_sc'])
            arrays[name]=a
    assert len(metas)==preflight['intended_runs']==14
    # Reuse only the qualified original-surface reference with matching bytes.
    assert all(r['passed'] for r in previous['references'].values())
    for path,digest in previous['references']['cylinder']['reused_files'].items():
        assert sha256(path)==digest,path
    primary_path=next(Path(path) for path in previous['references']['cylinder']['reused_files'] if path.endswith('cyl-ref-q40.npz'))
    with np.load(primary_path) as z: primary=dict(H_sc=z['H_S'],D_sc=z['D_S'])
    controls={}
    for name,old_name in [('control-cylinder-strips-G0-q4','native-cylinder-strips-G0-q4'),
                          ('control-cylinder-hull-G4-q24','native-cyl-hull-G4-q24-pilot')]:
        verify(old/old_name)
        control_meta=json.loads((old/old_name/'result.json').read_text())
        for key in ('contract_sha256','mesh_sha256','order','algorithm','scope'):
            assert control_meta[key]==metas[name][key],key
        with np.load(old/old_name/'response.npz') as z:
            equality={k:bool(np.array_equal(arrays[name][k],z[k])) for k in z.files}
        assert all(equality.values()),name
        controls[name]=dict(old_path=str(old/old_name),bitwise_equal=equality)
    report=dict(schema=1,status='passed',scope='Repaired-input numerical qualification; no performance measurements',
        root=str(root),baseline_root=str(old),source_revision=expected_source['source_revision'],
        binary_sha256=expected_source['binary_sha256'],geometry_sha256=preflight['geometry_sha256'],
        runs=len(metas),complete_acquisitions=len(arrays),mask_runs=len(metas)-len(arrays),
        gates=dict(overall=.01,channel=.02,quadrature=.001,implementation_relative=1e-6),
        baseline_summary_sha256=sha256(baseline),verified_runs=verified,controls=controls,finite={},cpu_cross_checks=[])
    current=deepcopy(previous)
    current['schema']=2
    current['independent_finite_historical']=current.pop('independent_finite')
    current['independent_finite']={}
    for value in current['finite'].values(): value['archive_root']=str(old)
    for level in (1,3):
        mesh=f'cylinder-strips-G{level}';rows=[];samples=[]
        orders=(4,16,24,32,40) if level==1 else (16,24,32,40)
        for order in orders:
            name=f'native-{mesh}-q{order}';a=arrays[name];meta=metas[name]
            row=dict(order=order,path=name,accuracy=comparison(a,primary),
                     integration_nodes=meta['stats']['workload']['integration_nodes'])
            if samples:row['refinement']=comparison(samples[-1],a,.001)
            rows.append(row);samples.append(a)
            if order!=4:
                cpu=old/f'remote-01/facet-cpu-{mesh}-q{order}';verify(cpu)
                cpu_meta=json.loads((cpu/'result.json').read_text())
                assert cpu_meta['status']=='completed' and cpu_meta['native_cuda_output'] is False
                for key in ('contract_sha256','mesh_sha256','order','facets'):
                    assert cpu_meta[key]==meta[key],key
                with np.load(cpu/'response.npz') as z:
                    assert np.array_equal(z['frequencies'],a['frequencies']) and np.array_equal(z['time'],a['time'])
                    check=comparison(a,z,1e-6)
                assert check['passed'],name
                report['cpu_cross_checks'].append(dict(mesh=mesh,order=order,native_path=str(root/name),
                    cpu_path=str(cpu),cpu_manifest_sha256=sha256(cpu/'manifest.json'),comparison=check))
        selected=confirm_ladder(rows,samples)
        assert rows[-1]['quadrature_qualified'],mesh
        item=dict(facets=metas[name]['facets'],method='strips',level=level,results=rows,
                  minimum_passing_order=selected,qualified_pass=selected is not None,
                  archive_root=str(root),source_revision=expected_source['source_revision'])
        report['finite'][mesh]=item;current['finite'][mesh]=deepcopy(item)
    bvh=arrays['scene-two-grid-G2-q4-bvh'];brute=arrays['scene-two-grid-G2-q4-brute']
    equal={k:bool(np.array_equal(bvh[k],brute[k])) for k in bvh}
    assert all(equal.values())
    reuse={name:metas[name]['reuse'] for name in ('scene-two-grid-G2-q4-bvh','scene-two-grid-G2-q4-brute')}
    assert all(len(rows)==1 and rows[0]['H_equal'] and rows[0]['D_equal'] for rows in reuse.values())
    masks=metas['scene-two-grid-G2-q4-masks']['masks']
    assert len(masks['targets'])==2 and all(t['exact_equal'] for t in masks['targets'])
    for stats in masks['stats']:
        assert stats['visibility']['failed_queries']==stats['visibility']['fallback_queries']==0
    for key in ('queries','blocked_queries'):
        assert masks['stats'][0]['visibility'][key]==masks['stats'][1]['visibility'][key]
    verify(old/'scene-ref-two-direct-q32')
    reference_meta=json.loads((old/'scene-ref-two-direct-q32/result.json').read_text())
    assert reference_meta['contract_sha256']==metas['scene-two-grid-G2-q4-bvh']['contract_sha256']
    with np.load(old/'scene-ref-two-direct-q32/response.npz') as ref: accuracy=comparison(bvh,ref)
    report['scene']=dict(order=4,total_facets=640,bitwise_equal=equal,reuse=reuse,
        comparison=comparison(bvh,brute,1e-6),accuracy=accuracy,quadrature_qualified=False,
        masks=dict(rays=sum(t['rays'] for t in masks['targets']),targets=masks['targets'],
                   blocked_queries=masks['stats'][0]['visibility']['blocked_queries']),
        use='Input/solver/query regression only; excluded from accuracy-qualified performance selection')
    report['max_cpu_relative_difference']=max(c['comparison'][k][metric]
        for c in report['cpu_cross_checks'] for k in ('H_sc','D_sc')
        for metric in ('relative_l2','max_channel_relative_l2'))
    report['script_sha256']=sha256(__file__)
    current['geometry_fix_update']=dict(report_path=str(args.report),root=str(root),
        source_revision=expected_source['source_revision'],baseline_summary_sha256=sha256(baseline),
        baseline_root=str(old),scope='Only native cylinder-strips-G1/G3 replaced; historical CPU curves retained as controls')
    json_write(args.report,report)
    current['geometry_fix_update']['report_sha256']=sha256(args.report)
    json_write(args.current,current)
    print(json.dumps(dict(status=report['status'],runs=len(metas),max_cpu_relative_difference=report['max_cpu_relative_difference'],
        masks_rays=report['scene']['masks']['rays'],finite={k:v['minimum_passing_order'] for k,v in report['finite'].items()})))


if __name__=='__main__': main()
