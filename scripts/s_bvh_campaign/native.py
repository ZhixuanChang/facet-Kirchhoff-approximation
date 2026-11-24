"""One immutable complete finite-aperture S acquisition on accepted CUDA."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
from s_bvh_campaign.core import signed_rf, sha256, json_write, manifest


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--muss-root',type=Path,required=True)
    parser.add_argument('--contract',type=Path,required=True)
    parser.add_argument('--mesh',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--order',type=int,required=True)
    parser.add_argument('--algorithm',choices=['auto','brute_force','bvh'],default='auto')
    parser.add_argument('--scope',choices=['target','scene'],default='target')
    parser.add_argument('--diagnostics',action='store_true')
    parser.add_argument('--reuse',type=int,default=0)
    args=parser.parse_args()
    sys.path.insert(0,str(args.muss_root))
    from muss.sim.layered_facet_v2 import BoundaryScene,BoundaryTarget,Layer,Medium,Ports,Path as AcousticPath,Event,Record,V2Policy
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
    from tools.layered_v2_cpp_validation.bvh_acceptance import environment_identity
    args.output.mkdir(parents=True,exist_ok=False)
    c=json.loads(args.contract.read_text())
    source=environment_identity()
    if Path(source['binary_path']).resolve().parent!=(args.muss_root/'src/muss/sim').resolve():
        raise RuntimeError('Unexpected native binary')
    with np.load(args.mesh) as mesh:
        triangles=mesh['vertices'][mesh['faces']]*c['geometry']['radius_m']
    centers=np.asarray(c['array']['centers_m'])
    body=BoundaryTarget('target','water',triangles,'rigid',topology='closed_convex',features='literal_polyhedron')
    scene=BoundaryScene(Medium((Layer('water',c['medium']['c0_m_s'],c['medium']['rho0_kg_m3']),),()),
                        Ports(centers,c['array']['width_m'],c['array']['height_m'],u=c['port_u'],v=c['port_v']),
                        (body,),(AcousticPath('direct',(Event('scatter','target'),)),))
    record=Record(c['sampling_hz'],c['fft_size'],c['center_frequency_hz'],bandwidth=60.,t0=0.)
    policy=V2Policy(triangle_order=args.order,edge_order=2,aperture_order=tuple(c['array']['aperture_order']),
                    frequency_block=32,tx_block=8,workspace_mb=1024.,temporal_spreading_order=0,
                    spectral_threshold=1e-8,integration_chunk_size=max(128,args.order**2))
    frequencies=np.asarray(c['frequencies_hz'])
    weights=np.asarray(c['source_weights'])
    payload=dict(contract_sha256=sha256(args.contract),mesh_sha256=sha256(args.mesh),source=source,
                 runner_sha256=sha256(__file__),order=args.order,facets=len(triangles),algorithm=args.algorithm,
                 scope=args.scope,diagnostics=args.diagnostics,precision='mixed',status='running',
                 python=sys.executable,pid=os.getpid())
    started=time.perf_counter()
    try:
        with prepare_layered_facet_v2_cuda_cpp(scene,record,policy,precision='mixed',
                visibility_algorithm=args.algorithm,occlusion_scope=args.scope,mechanisms=('surface',),
                visibility_diagnostics=args.diagnostics) as plan:
            prepared=time.perf_counter()
            def sweep():
                matrix=np.empty((len(centers),len(centers),len(frequencies)),complex)
                for t in range(0,len(centers),policy.tx_block):
                    tx=tuple(range(t,min(t+policy.tx_block,len(centers))))
                    for fi in range(0,len(frequencies),policy.frequency_block):
                        fs=frequencies[fi:fi+policy.frequency_block]
                        result=plan.response_block(fs,tx)
                        assert result.shape==(1,1,len(tx),len(centers),len(fs))
                        matrix[t:t+len(tx),:,fi:fi+len(fs)]=result[0,0]
                h=np.einsum('t,trf->rf',weights,matrix)
                return matrix,h,signed_rf(h,c)
            matrix,h,d=sweep()
            finished=time.perf_counter()
            payload.update(metadata=plan.metadata,stats=plan.stats(),timings=dict(
                prepare_seconds=prepared-started,response_and_rf_seconds=finished-prepared,
                complete_seconds=finished-started),reuse=[])
            for repeat in range(args.reuse):
                before=time.perf_counter(); _,again,dr=sweep(); elapsed=time.perf_counter()-before
                payload['reuse'].append(dict(seconds=elapsed,H_equal=bool(np.array_equal(h,again)),D_equal=bool(np.array_equal(d,dr))))
            payload['final_stats']=plan.stats()
        assert np.isfinite(h).all() and np.isfinite(d).all()
        np.savez_compressed(args.output/'response.npz',H_tx=matrix,H_sc=h,D_sc=d,
                            frequencies=frequencies,time=c['time_s'])
        after=environment_identity()
        for key in ('source_revision','runtime_source_sha256','binary_sha256','build_manifest_sha256'):
            assert source[key]==after[key],key
        assert payload['contract_sha256']==sha256(args.contract) and payload['mesh_sha256']==sha256(args.mesh)
        payload.update(status='completed',identity_stable=True)
    except Exception as error:
        payload.update(status='failed',error_type=type(error).__name__,error=str(error))
        raise
    finally:
        json_write(args.output/'result.json',payload)
        manifest(args.output)
    print(json.dumps({'output':str(args.output),'status':payload['status'],'timings':payload['timings']}),flush=True)


if __name__=='__main__': main()
