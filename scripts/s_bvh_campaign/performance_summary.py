"""Analyze only the exclusive, independent-process BVH measurement archive."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import numpy as np
from s_bvh_campaign.core import json_write,sha256
from s_bvh_campaign.summarize import comparison,verify


def distribution(values):
    return dict(values=values,median=statistics.median(values),minimum=min(values),maximum=max(values),n=len(values))


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--table',type=Path,required=True);args=p.parse_args()
    root=args.root/'formal-01';complete=json.loads((root/'completion.json').read_text());assert complete['status']=='passed'
    verified=verify(root);selection=json.loads((root/'selection.json').read_text());rows=[];cases={};identities=set();pids=set()
    for case in selection['cases']:
        modes=['brute_force','bvh','auto'] if case['name']=='single' else ['brute_force','bvh'];by_mode={};diagnostics={};memory={}
        qualified_path=args.root/f"scene-accuracy-{case['name']}-cylinder-hull-G{case['level']}-q8"
        qualified=np.load(qualified_path/'response.npz')
        qualified_meta=json.loads((qualified_path/'result.json').read_text())
        def same_inputs_and_build(result):
            for key in ('contract_sha256','mesh_sha256','order','subdivisions','scope','precision','runner_sha256'):
                assert result[key]==qualified_meta[key],(case['case'],key)
            for key in ('binary_sha256','build_manifest_sha256','source_revision','runtime_source_sha256'):
                assert result['source'][key]==qualified_meta['source'][key],(case['case'],key)
        observed_consistency=[]
        for mode in modes:
            values=[]
            for repeat in range(3):
                folder=root/f"timed-{case['case']}-{mode}-r{repeat}";result=json.loads((folder/'result.json').read_text())
                assert result['status']=='completed' and result['identity_stable'] and not result['diagnostics'] and not result['memory_run']
                same_inputs_and_build(result)
                check=comparison(np.load(folder/'response.npz'),qualified,1e-6)
                assert check['passed'],folder.name
                observed_consistency.append(dict(mode=mode,repeat=repeat,comparison=check))
                v=result['stats']['visibility'];assert v['resolved_algorithm']==('convex' if mode=='auto' else mode)
                reuse=result['reuse'][0];assert reuse['H_equal'] and reuse['D_equal']
                identities.add((result['source']['binary_sha256'],result['source']['build_manifest_sha256'],result['runner_sha256']))
                pids.add(result['pid'])
                row=dict(case=case['case'],algorithm=mode,repeat=repeat,facets=result['facets'],order=result['order'],pid=result['pid'],
                    complete_seconds=result['timings']['complete_seconds'],prepare_seconds=result['timings']['prepare_seconds'],
                    response_seconds=result['timings']['response_seconds'],rf_seconds=result['timings']['rf_seconds'],
                    visibility_seconds=v['response_visibility_seconds'],build_seconds=v['tree_build_seconds'],upload_seconds=v['tree_upload_seconds'],
                    reuse_seconds=reuse['total_seconds'],reuse_visibility_seconds=result['final_stats']['visibility']['response_visibility_seconds']-v['response_visibility_seconds'],
                    owned_device_bytes=result['stats']['owned_device_bytes'],owned_host_bytes=result['stats']['owned_host_bytes'],
                    workspace_peak_bytes=result['stats']['workspace_peak_bytes'],source_result_sha256=sha256(folder/'result.json'))
                rows.append(row);values.append(row)
            by_mode[mode]={key:distribution([v[key] for v in values]) for key in ('complete_seconds','prepare_seconds','visibility_seconds','build_seconds','upload_seconds','reuse_seconds','reuse_visibility_seconds')}
            diag=json.loads((root/f"diagnostics-{case['case']}-{mode}/result.json").read_text());v=diag['stats']['visibility']
            same_inputs_and_build(diag)
            assert comparison(np.load(root/f"diagnostics-{case['case']}-{mode}/response.npz"),qualified,1e-6)['passed']
            diagnostics[mode]={key:v[key] for key in ('queries','cached_queries','blocked_queries','box_tests','triangle_tests','fallback_queries','failed_queries','brute_force_queries','bvh_queries','convex_queries','bvh_nodes','bvh_depth','bvh_device_bytes')}
            diagnostics[mode]['cache']={key:diag['stats'][key] for key in ('cache_hits','cache_bytes','cache_capacity_bytes','budget_bytes')}
            assert diagnostics[mode]['failed_queries']==0
            if case['level']==5:
                m=json.loads((root/f"memory-{case['case']}-{mode}/result.json").read_text())
                same_inputs_and_build(m)
                memory[mode]=dict(owned_host_bytes=m['stats']['owned_host_bytes'],owned_device_bytes=m['stats']['owned_device_bytes'],
                    reported_combined_workspace_peak_bytes=m['stats']['workspace_peak_bytes'],
                    sampled_process_rss_max_bytes=max(s['host_rss_bytes'] for s in m['memory_samples']),
                    sampled_global_device_used_max_mib=max(x for s in m['memory_samples'] for x in s['all_device_used_mib']))
        for key in ('queries','cached_queries','blocked_queries'):
            assert diagnostics['brute_force'][key]==diagnostics['bvh'][key],(case['case'],key)
        assert diagnostics['brute_force']['cache']['cache_hits']==diagnostics['bvh']['cache']['cache_hits']
        ratios={}
        for key in ('complete_seconds','visibility_seconds','reuse_seconds'):
            a=by_mode['brute_force'][key]['values'];b=by_mode['bvh'][key]['values']
            assert all(v>0 for v in b)
            ratios[key]=distribution([x/y for x,y in zip(a,b)])
            ratios[key]['ratio_of_medians']=statistics.median(a)/statistics.median(b)
        cases[case['case']]=dict(name=case['name'],level=case['level'],facets=values[0]['facets'],scope=case['scope'],
            by_algorithm=by_mode,paired_brute_over_bvh=ratios,diagnostics=diagnostics,memory=memory,
            consistency_with_qualified_acquisition=observed_consistency)
    assert len(identities)==1 and len(rows)==45
    # PIDs may be recycled by Windows; independent subprocess records and the
    # archived launch logs, rather than globally unique PID values, define n.
    summary=dict(schema=1,status='passed',verified_payload_files=verified,independent_processes=len(rows),distinct_pid_values=len(pids),
        build_identities=[list(v) for v in identities],timing_boundary=selection['boundary'],cases=cases,
        estimator='Median and observed min/max of three independent processes; speedup is median paired brute/BVH ratio; no confidence interval',
        memory_scope='Owned bytes are plan-reported after first response; workspace peak combines managed host/device; RSS and global device values are phase samples, not continuous peak measurements',
        completion_sha256=sha256(root/'completion.json'),archive_manifest_sha256=sha256(root/'manifest.json'),script_sha256=sha256(__file__))
    with args.table.open('x',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0],delimiter='\t');writer.writeheader();writer.writerows(rows)
    json_write(args.output,summary)
    print(json.dumps(dict(verified_payload_files=verified,cases={k:round(v['paired_brute_over_bvh']['complete_seconds']['median'],4) for k,v in cases.items()})))


if __name__=='__main__':main()
