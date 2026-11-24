"""Serialize the gated visibility acceptance and independent timing processes."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from s_bvh_campaign.core import json_write,manifest,sha256
from s_bvh_campaign.summarize import comparison,verify


def output_path(request):
    args=request['arguments'];return Path(args[args.index('--output')+1])


def run_stage(requests):
    for request in requests:
        folder=output_path(request);log=Path(request['log']);log.parent.mkdir(parents=True,exist_ok=True)
        print('start',folder.name,flush=True)
        with log.open('x') as stream:
            process=subprocess.run([sys.executable,'-m',request['module'],*request['arguments']],stdout=stream,stderr=subprocess.STDOUT)
        if process.returncode:raise RuntimeError(f'{folder.name}: exit {process.returncode}; see {log}')
        assert json.loads((folder/'result.json').read_text())['status']=='completed'
        verify(folder);print('complete',folder.name,flush=True)


def consistent(base,selection,prefix,repeat=None):
    rows=[]
    for case in selection['cases']:
        stem=f"{prefix}-{case['case']}-";suffix='' if repeat is None else f'-r{repeat}'
        reference=np.load(base/(stem+'brute_force'+suffix)/'response.npz')
        for mode in (['bvh','auto'] if case['name']=='single' else ['bvh']):
            folder=base/(stem+mode+suffix);arrays=np.load(folder/'response.npz')
            result=comparison(arrays,reference,1e-6)
            assert result['passed'],folder.name
            assert np.allclose(arrays['H_tx'],reference['H_tx'],rtol=1e-6,atol=0),folder.name
            rows.append(dict(case=case['case'],mode=mode,repeat=repeat,comparison=result,
                H_tx_max_absolute=float(np.max(abs(arrays['H_tx']-reference['H_tx'])))))
    return rows


def main():
    p=argparse.ArgumentParser();p.add_argument('--selection',type=Path,required=True)
    p.add_argument('--accuracy-requests',type=Path,required=True);p.add_argument('--root',type=Path,required=True)
    args=p.parse_args();root=args.root.resolve();base=root/'formal-01'
    selection=json.loads((args.selection/'selection.json').read_text())
    dependencies=json.loads(args.accuracy_requests.read_text())
    print('Waiting for accuracy queue to finish; no performance run overlaps it',flush=True)
    while True:
        pending=[]
        for request in dependencies:
            path=output_path(request)/'result.json'
            if not path.exists():pending.append(path)
            else:
                status=json.loads(path.read_text())['status']
                if status!='completed':raise RuntimeError(f'Accuracy dependency {path}: {status}')
        if not pending:break
        time.sleep(5)
    # The extra acquisition was allowed to finish after its queue was stopped.
    assert json.loads((root/'native-sphere-icosphere-G5-q8/result.json').read_text())['status']=='completed'
    base.mkdir(parents=True,exist_ok=False)
    json_write(base/'selection.json',selection)
    print('Accuracy dependencies complete; formal GPU sequence begins',flush=True)
    for stage in ('masks','diagnostics'):
        run_stage(json.loads((args.selection/(stage+'-requests.json')).read_text()))
    proof=consistent(base,selection,'diagnostics')
    json_write(base/'diagnostic-consistency.json',proof)
    run_stage(json.loads((args.selection/'memory-requests.json').read_text()))
    run_stage(json.loads((args.selection/'timed-requests.json').read_text()))
    proof=[]
    for repeat in range(3):proof.extend(consistent(base,selection,'timed',repeat))
    json_write(base/'timed-consistency.json',proof)
    for folder in base.glob('timed-*'):
        if not folder.is_dir():continue
        result=json.loads((folder/'result.json').read_text())
        assert not result['diagnostics'] and not result['memory_run'] and not result['mask_run']
        assert all(r['H_equal'] and r['D_equal'] for r in result['reuse']),folder.name
    json_write(base/'completion.json',dict(status='passed',timed_processes=45,mask_cases=6,
        diagnostic_cases=15,memory_cases=5,accuracy_dependency_sha256=sha256(args.accuracy_requests),
        selection_sha256=sha256(args.selection/'selection.json'),runner_sha256=sha256(__file__)))
    print('formal manifest payloads',manifest(base),flush=True)


if __name__=='__main__':main()
