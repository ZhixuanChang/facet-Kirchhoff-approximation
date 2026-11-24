"""Freeze performance requests only after each original-surface accuracy gate."""
import argparse
import json
from pathlib import Path
import numpy as np
from s_bvh_campaign.core import json_write,sha256
from s_bvh_campaign.summarize import comparison
ROOT = Path(__file__).resolve().parents[2]


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args();root=args.root.resolve()
    args.output.mkdir(parents=True,exist_ok=False);selected=[];checks=[]
    for name in ('single','two'):
        for level in (3,4,5):
            prefix=f'scene-accuracy-{name}-cylinder-hull-G{level}'
            arrays={q:np.load(root/f'{prefix}-q{q}/response.npz') for q in (8,12,16)}
            reference=np.load(root/f'scene-ref-{name}-direct-q32/response.npz')
            proof=dict(case=f'{name}-G{level}',order=8,
                accuracy=comparison(arrays[8],reference),
                refinement_8_12=comparison(arrays[8],arrays[12],.001),
                refinement_12_16=comparison(arrays[12],arrays[16],.001),
                selected_8_to_converged_16=comparison(arrays[8],arrays[16],.001),
                sources={f'{prefix}-q{q}':sha256(root/f'{prefix}-q{q}/response.npz') for q in (8,12,16)})
            assert all(proof[k]['passed'] for k in ('accuracy','refinement_8_12','refinement_12_16','selected_8_to_converged_16')),prefix
            checks.append(proof)
            mesh=root/('scene-extra-inputs-01' if level==5 else 'canonical-inputs-01')/f'cylinder-hull-G{level}.npz'
            selected.append(dict(case=f'{name}-G{level}',name=name,level=level,mesh=str(mesh),
                contract=str(root/'scene-inputs-01'/(name+'-contract.json')),scope='scene' if name=='two' else 'target'))
    base=root/'formal-01';logs=base/'logs';timed=[];diagnostics=[];mask=[];memory=[]
    def request(case,tag,algorithm,extra):
        return dict(module='s_bvh_campaign.scene_native',arguments=['--muss-root',str(ROOT),
            '--contract',case['contract'],'--mesh',case['mesh'],'--order','8','--algorithm',algorithm,
            '--scope',case['scope'],'--output',str(base/tag),*extra],log=str(logs/(tag+'.log')))
    for case in selected:
        mask.append(request(case,'masks-'+case['case'],'bvh',['--check-masks']))
        modes=['brute_force','bvh','auto'] if case['name']=='single' else ['brute_force','bvh']
        for algorithm in modes:
            diagnostics.append(request(case,'diagnostics-'+case['case']+'-'+algorithm,algorithm,['--diagnostics']))
            if case['level']==5: memory.append(request(case,'memory-'+case['case']+'-'+algorithm,algorithm,['--memory']))
    # Independent processes, cyclic order within each case; no statistical CI
    # from these three repetitions. Every first call also has one reuse sweep.
    for repeat in range(3):
        for case in selected:
            modes=['brute_force','bvh','auto'] if case['name']=='single' else ['brute_force','bvh']
            order=modes[repeat%len(modes):]+modes[:repeat%len(modes)]
            for algorithm in order:
                timed.append(request(case,f"timed-{case['case']}-{algorithm}-r{repeat}",algorithm,['--reuse','1']))
    json_write(args.output/'selection.json',dict(cases=selected,qualification=checks,replicates=3,
        boundary='prepare through owned H and signed RF; excludes imports, input loading/descriptor construction, archival and close',
        selected_order_rule='q8 accuracy passes; q8->12 and q12->16 each below0.1%, and q8 differs from converged q16 by below0.1%'))
    for name,requests in [('masks',mask),('diagnostics',diagnostics),('memory',memory),('timed',timed)]:
        json_write(args.output/(name+'-requests.json'),requests)
    print(json.dumps(dict(cases=len(selected),timed_processes=len(timed),mask_processes=len(mask),diagnostic_processes=len(diagnostics),memory_processes=len(memory))))


if __name__=='__main__':main()
