"""Recompute acceptance decisions from archived complex spectra and signed RF."""
import argparse
import json
from pathlib import Path
import numpy as np
from s_bvh_campaign.core import metrics,sha256,json_write,signed_rf


def comparison(a,b,threshold=None,keys=('H_sc','D_sc')):
    out={}
    for key in keys:
        m=metrics(a[key],b[key],threshold or .01,threshold or .02)
        out[key]={k:v for k,v in m.items() if k!='channel_relative_l2'}
    out['passed']=all(v['passed'] for v in out.values())
    return out


def verify(folder):
    rows=json.loads((folder/'manifest.json').read_text());files=[]
    for name,row in rows.items():
        if not isinstance(row,dict): raise ValueError('Expected campaign manifest')
        p=folder/name
        assert p.stat().st_size==row['bytes'] and sha256(p)==row['sha256'],str(p)
        files.append(p)
    actual=[p for p in folder.rglob('*') if p.is_file() and p.name!='manifest.json']
    assert set(files)==set(actual),str(folder)
    return len(files)


def confirm_ladder(rows,arrays):
    """Confirm lower orders against a result with two stable refinements."""
    if any(b['order']<=a['order'] for a,b in zip(rows[:-1],rows[1:])):
        raise ValueError('Quadrature orders must be strictly increasing')
    for i,row in enumerate(rows):
        row['quadrature_qualified']=i>=2 and all(rows[j]['refinement']['passed'] for j in (i-1,i))
    for j,row in enumerate(rows):
        row['quadrature_confirmed']=False
        for i in range(j,len(rows)):
            if not rows[i]['quadrature_qualified']:continue
            check=comparison(arrays[j],arrays[i],.001)
            if check['passed']:
                row.update(quadrature_confirmed=True,confirmed_against_order=rows[i]['order'],confirmation=check)
                break
    eligible=[r['order'] for r in rows if r['quadrature_confirmed'] and r['accuracy']['passed']]
    return min(eligible) if eligible else None


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args();root=args.root
    summary=dict(schema=1,scope='Numerical S accuracy; accuracy-run timings are not performance measurements',
        gates=dict(reference_and_quadrature=.001,overall=.01,channel=.02),references={},farfield={},finite={},scenes={},
        verified_payload_files=0,verified_archives={},independent_finite={},script_sha256=sha256(__file__))
    for folder in [root/'canonical-inputs-01',root/'scene-inputs-01',root/'scene-extra-inputs-01',*sorted((root/'remote-01').iterdir()),
                   *sorted(root.glob('scene-ref-*')),*sorted(root.glob('native-*')),*sorted(root.glob('scene-accuracy-*'))]:
        if (folder/'manifest.json').exists():
            n=verify(folder);summary['verified_payload_files']+=n
            summary['verified_archives'][folder.relative_to(root).as_posix()]=dict(files=n,manifest_sha256=sha256(folder/'manifest.json'))
    sphere=root/'remote-01';steps=[]
    for method in ('harmonic','cap'):
        for a,b in ((16,24),(24,32)):
            steps.append(dict(method=method,orders=[a,b],comparison=comparison(np.load(sphere/f'sphere-{method}-q{a}/response.npz'),np.load(sphere/f'sphere-{method}-q{b}/response.npz'),.001)))
    steps.append(dict(method='independent_cross',comparison=comparison(np.load(sphere/'sphere-harmonic-q32/response.npz'),np.load(sphere/'sphere-cap-q32/response.npz'),.001)))
    summary['references']['sphere']=dict(passed=all(s['comparison']['passed'] for s in steps),steps=steps)
    old=root.parents[1]/'evidence/reports/2026-11-01-04-facet-v2-rigid-operator-qualification-assets/data'
    steps=[];c=json.loads((root/'canonical-inputs-01/cylinder-contract.json').read_text())
    for method in ('ref','cross'):
        for a,b in ((24,32),(32,40)):
            steps.append(dict(method=method,orders=[a,b],comparison=comparison(np.load(old/f'cyl-{method}-q{a}.npz'),np.load(old/f'cyl-{method}-q{b}.npz'),.001,keys=('H_S','D_S'))))
    primary=np.load(old/'cyl-ref-q40.npz')
    for method in ('cross','density'):
        steps.append(dict(method='independent_'+method,comparison=comparison(np.load(old/f'cyl-{method}-q40.npz'),primary,.001,keys=('H_S','D_S'))))
    assert np.array_equal(primary['frequencies'],c['frequencies_hz']) and np.array_equal(primary['time'],c['time_s'])
    assert np.array_equal(signed_rf(primary['H_S'],c),primary['D_S'])
    assert np.allclose(np.einsum('t,trf->rf',c['source_weights'],primary['K_S']),primary['H_S'],rtol=1e-13,atol=1e-12)
    summary['references']['cylinder']=dict(passed=all(s['comparison']['passed'] for s in steps),steps=steps,
        reuse_checks='Frozen frequencies/time and signed RF exact; full S matrix contracted after reciprocity; geometry and aperture parameters audited against archived worker',
        reused_files={str(old/name):sha256(old/name) for name in ['cyl-ref-q24.npz','cyl-ref-q32.npz','cyl-ref-q40.npz','cyl-cross-q24.npz','cyl-cross-q32.npz','cyl-cross-q40.npz','cyl-density-q40.npz']})
    for name in ('single','two'):
        steps=[]
        for method in ('direct','cross'):
            for a,b in ((12,20),(20,32)):
                steps.append(dict(method=method,orders=[a,b],comparison=comparison(np.load(root/f'scene-ref-{name}-{method}-q{a}/response.npz'),np.load(root/f'scene-ref-{name}-{method}-q{b}/response.npz'),.001)))
        steps.append(dict(method='independent_cross',comparison=comparison(np.load(root/f'scene-ref-{name}-direct-q32/response.npz'),np.load(root/f'scene-ref-{name}-cross-q32/response.npz'),.001)))
        summary['references']['scene_'+name]=dict(passed=all(s['comparison']['passed'] for s in steps),steps=steps)
    for shape in ('plane','sphere','cylinder'):
        folder=sphere/('far-'+shape);data=json.loads((folder/'result.json').read_text())
        if shape=='sphere':
            assert len(data['sphere_monostatic_relative_errors'])==2
            assert all(e<.001 for e in data['sphere_monostatic_relative_errors'])
        rows=[]
        for row in data['results']:
            row=dict(row);row.pop('seconds')
            for comp in row['comparisons']:
                for key in ('H','D'): comp[key].pop('channel_relative_l2')
            row['passed']=all(comp[k]['passed'] for comp in row['comparisons'] for k in ('H','D'))
            rows.append(row)
        summary['farfield'][shape]=dict(configs=data['configs'],reference_passed=all(m[k]['passed'] for s in data['qualification'] for m in s for k in ('H','D')),
            monostatic_errors=data['sphere_monostatic_relative_errors'],results=rows,raw_result_sha256=sha256(folder/'result.json'))
    meshes=json.loads((root/'canonical-inputs-01/meshes.json').read_text())
    for mesh in meshes:
        rows=[];previous=[]
        ref=np.load(sphere/'sphere-harmonic-q32/response.npz') if mesh['shape']=='sphere' else dict(H_sc=primary['H_S'],D_sc=primary['D_S'])
        folders=list(root.glob('native-'+mesh['id']+'-q*'))
        if mesh['id']=='cylinder-hull-G4': folders+=list(root.glob('native-cyl-hull-G4-q24-pilot'))
        data=[]
        for folder in folders:
            if not (folder/'manifest.json').exists() or not (folder/'response.npz').exists():continue
            meta=json.loads((folder/'result.json').read_text());data.append((meta['order'],folder,meta))
        for order,folder,meta in sorted(data):
            arrays=np.load(folder/'response.npz');row=dict(order=order,path=folder.name,accuracy=comparison(arrays,ref),
                integration_nodes=meta['stats']['workload']['integration_nodes'])
            if previous: row['refinement']=comparison(previous[-1][1],arrays,.001)
            rows.append(row);previous.append((order,arrays))
        selected=confirm_ladder(rows,[a for _,a in previous])
        summary['finite'][mesh['id']]=dict(facets=mesh['audit']['faces'],method=mesh['method'],level=mesh['level'],results=rows,
            minimum_passing_order=selected,qualified_pass=selected is not None)
    cpu_controls=[('cylinder-strips-G0',4,'native-cylinder-strips-G0-q4'),
                  ('cylinder-hull-G4',24,'native-cyl-hull-G4-q24-pilot')]
    checks=[]
    for mesh,order,native in cpu_controls:
        folder=sphere/f'facet-cpu-{mesh}-q{order}'
        if not (folder/'manifest.json').exists():continue
        check=comparison(np.load(folder/'response.npz'),np.load(root/native/'response.npz'),1e-6)
        assert check['passed'],folder
        checks.append(dict(mesh=mesh,order=order,native=native,comparison=check))
    summary['independent_finite_controls']=checks
    if len(checks)==len(cpu_controls):
        for mesh in ('cylinder-strips-G1','cylinder-strips-G3'):
            rows=[];arrays=[]
            for folder in sorted(sphere.glob(f'facet-cpu-{mesh}-q*'),key=lambda f:int(f.name.rsplit('q',1)[1])):
                if not (folder/'manifest.json').exists():continue
                meta=json.loads((folder/'result.json').read_text());a=np.load(folder/'response.npz')
                assert meta['native_cuda_output'] is False
                row=dict(order=meta['order'],path=folder.relative_to(root).as_posix(),integration_nodes=meta['integration_nodes'],
                    accuracy=comparison(a,dict(H_sc=primary['H_S'],D_sc=primary['D_S'])))
                if arrays:row['refinement']=comparison(arrays[-1],a,.001)
                rows.append(row);arrays.append(a)
            selected=confirm_ladder(rows,arrays)
            summary['independent_finite'][mesh]=dict(results=rows,minimum_passing_order=selected,qualified_pass=selected is not None,
                native_cuda_input_accepted=False,backend='independent_numpy_facet_integral')
    groups={}
    for folder in root.glob('scene-accuracy-*'):
        if not (folder/'manifest.json').exists() or not (folder/'response.npz').exists():continue
        meta=json.loads((folder/'result.json').read_text());name=folder.name.rsplit('-q',1)[0]
        groups.setdefault(name,[]).append((meta['order'],folder,meta))
    for name,data in sorted(groups.items()):
        shape='two' if '-two-' in name else 'single';ref=np.load(root/f'scene-ref-{shape}-direct-q32/response.npz');rows=[];previous=None;all_arrays=[]
        for order,folder,meta in sorted(data):
            arrays=np.load(folder/'response.npz');row=dict(order=order,path=folder.name,facets=meta['facets'],accuracy=comparison(arrays,ref))
            if previous is not None: row['refinement']=comparison(previous,arrays,.001)
            rows.append(row);previous=arrays;all_arrays.append(arrays)
        selected=confirm_ladder(rows,all_arrays)
        summary['scenes'][name]=dict(results=rows,minimum_passing_order=selected,qualified_pass=selected is not None)
    json_write(args.output,summary)
    print(json.dumps(dict(output=str(args.output),verified_payload_files=summary['verified_payload_files'],references={k:v['passed'] for k,v in summary['references'].items()},finite_qualified=sum(v['qualified_pass'] for v in summary['finite'].values()),scenes_qualified=sum(v['qualified_pass'] for v in summary['scenes'].values()))))


if __name__=='__main__': main()
