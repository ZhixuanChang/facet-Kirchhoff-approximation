"""Complete same-backend S scene acquisitions and exhaustive mask checks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
from s_bvh_campaign.core import signed_rf,sha256,json_write,manifest


def setup(c,mesh,order,subdivisions):
    from muss.sim.layered_facet_v2 import BoundaryScene,BoundaryTarget,Layer,Medium,Ports,Path as APath,Event,Record,V2Policy
    with np.load(mesh) as data: triangles=data['vertices'][data['faces']]*c['geometry']['radius_m']
    # Coplanar subdivision changes triangle count, never the represented surface.
    for _ in range(subdivisions):
        a,b,d=triangles[:,0],triangles[:,1],triangles[:,2]
        ab,bd,da=(a+b)/2,(b+d)/2,(d+a)/2
        triangles=np.concatenate([np.stack(x,axis=1) for x in [(a,ab,da),(ab,b,bd),(da,bd,d),(ab,bd,da)]])
    bodies=tuple(BoundaryTarget('body'+str(i),'water',triangles+center,'rigid',
        topology='closed_convex',features='literal_polyhedron') for i,center in enumerate(c['geometry']['centers_m']))
    scene=BoundaryScene(Medium((Layer('water',c['medium']['c0_m_s'],c['medium']['rho0_kg_m3']),),()),
        Ports(c['array']['centers_m'],c['array']['width_m'],c['array']['height_m'],u=c['port_u'],v=c['port_v']),
        bodies,tuple(APath(body.id,(Event('scatter',body.id),)) for body in bodies))
    record=Record(c['sampling_hz'],c['fft_size'],c['center_frequency_hz'],bandwidth=60.,t0=0.)
    policy=V2Policy(triangle_order=order,edge_order=2,aperture_order=tuple(c['array']['aperture_order']),
        frequency_block=32,tx_block=len(c['source_weights']),workspace_mb=256.,temporal_spreading_order=0,
        spectral_threshold=1e-8,integration_chunk_size=max(512,order**2))
    return scene,record,policy


def masks(scene,record,policy,scope):
    from muss.sim._layered_facet_v2_cpp_inputs import snapshot_inputs
    from muss.sim.layered_facet_v2_cuda_cpp import _load_v2_native
    from muss.sim._layered_facet_v2_cpp_nodes import streamed_surface_chunks
    native=_load_v2_native();handles=[];result=[]
    try:
        for algorithm in ('brute_force','bvh'):
            packet=snapshot_inputs(scene,record,policy,visibility_algorithm=algorithm,occlusion_scope=scope,
                                   mechanisms=('surface',),visibility_diagnostics=True)
            handles.append(native.create_layered_v2_plan(packet.native_geometry(),packet.native_controls(precision='mixed',device=0)))
        for target_index,target in enumerate(scene.targets):
            hashes={key:hashlib.sha256() for key in ('valid','front','visible','lit')};node_count=0;ray_count=0
            for points,normals,weights,patch in streamed_surface_chunks(target,policy):
                chunk=dict(points=np.ascontiguousarray(points),normals=np.ascontiguousarray(normals),
                    weights=np.ascontiguousarray(weights),patch_ids=np.full(len(weights),patch,dtype=np.int64))
                outputs=[native._v2_test_trace_chunk(handle,target_index,'surface',chunk,0) for handle in handles]
                for key in hashes:
                    if not np.array_equal(outputs[0][key],outputs[1][key]): raise AssertionError('Mask mismatch: '+key)
                    hashes[key].update(np.asarray(outputs[0][key]).tobytes())
                node_count+=len(weights);ray_count+=np.asarray(outputs[0]['lit']).size
            result.append(dict(target=target.id,nodes=node_count,rays=ray_count,exact_equal=True,
                               mask_sha256={key:h.hexdigest() for key,h in hashes.items()}))
        return dict(targets=result,stats=[handle.stats() for handle in handles],
                    coverage='All surface nodes and all common TX/RX aperture nodes; direct route 0')
    finally:
        for handle in handles: handle.close()


def main():
    p=argparse.ArgumentParser();p.add_argument('--muss-root',type=Path,required=True)
    p.add_argument('--contract',type=Path,required=True);p.add_argument('--mesh',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--order',type=int,required=True)
    p.add_argument('--algorithm',choices=['auto','brute_force','bvh'],default='bvh')
    p.add_argument('--scope',choices=['target','scene'],default='scene')
    p.add_argument('--subdivisions',type=int,default=0);p.add_argument('--reuse',type=int,default=0)
    p.add_argument('--diagnostics',action='store_true');p.add_argument('--check-masks',action='store_true')
    p.add_argument('--memory',action='store_true');args=p.parse_args();sys.path.insert(0,str(args.muss_root))
    from tools.layered_v2_cpp_validation.bvh_acceptance import environment_identity,memory_sample
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
    args.output.mkdir(parents=True,exist_ok=False);c=json.loads(args.contract.read_text());source=environment_identity()
    scene,record,policy=setup(c,args.mesh,args.order,args.subdivisions)
    payload=dict(status='running',contract_sha256=sha256(args.contract),mesh_sha256=sha256(args.mesh),
        runner_sha256=sha256(__file__),source=source,pid=os.getpid(),order=args.order,subdivisions=args.subdivisions,
        facets=sum(len(t.triangles) for t in scene.targets),algorithm=args.algorithm,scope=args.scope,
        diagnostics=args.diagnostics,memory_run=args.memory,mask_run=args.check_masks,precision='mixed')
    try:
        if args.check_masks: payload['masks']=masks(scene,record,policy,args.scope)
        else:
            memory=[]
            if args.memory: memory.append(memory_sample('before_prepare'))
            started=time.perf_counter()
            with prepare_layered_facet_v2_cuda_cpp(scene,record,policy,precision='mixed',visibility_algorithm=args.algorithm,
                    occlusion_scope=args.scope,mechanisms=('surface',),visibility_diagnostics=args.diagnostics) as plan:
                prepared=time.perf_counter();freq=np.asarray(c['frequencies_hz']);sw=np.asarray(c['source_weights']);ne=len(sw)
                if args.memory: memory.append(memory_sample('prepared'))
                def sweep():
                    began=time.perf_counter();matrix=np.empty((ne,ne,len(freq)),complex)
                    for fi in range(0,len(freq),policy.frequency_block):
                        fs=freq[fi:fi+policy.frequency_block]
                        block=plan.response_block(fs,tuple(range(ne)))
                        assert block.shape==(1,len(scene.targets),ne,ne,len(fs))
                        matrix[:,:,fi:fi+len(fs)]=block[0].astype(complex).sum(axis=0)
                    h=np.einsum('t,trf->rf',sw,matrix);responded=time.perf_counter();d=signed_rf(h,c);finished=time.perf_counter()
                    return matrix,h,d,dict(response_seconds=responded-began,rf_seconds=finished-responded,total_seconds=finished-began)
                matrix,h,d,timings=sweep();finished=time.perf_counter()
                payload.update(metadata=plan.metadata,stats=plan.stats(),timings=dict(prepare_seconds=prepared-started,
                    complete_seconds=finished-started,**timings),reuse=[])
                if args.memory: memory.append(memory_sample('responded'))
                for repeat in range(args.reuse):
                    _,again,dr,t=sweep();payload['reuse'].append(dict(**t,H_equal=bool(np.array_equal(h,again)),D_equal=bool(np.array_equal(d,dr))))
                payload['final_stats']=plan.stats()
            if args.memory: memory.append(memory_sample('closed'))
            payload['memory_samples']=memory
            np.savez_compressed(args.output/'response.npz',H_tx=matrix,H_sc=h,D_sc=d,frequencies=freq,time=c['time_s'])
        after=environment_identity()
        for key in ('source_revision','runtime_source_sha256','binary_sha256','build_manifest_sha256'):
            assert source[key]==after[key],key
        payload.update(status='completed',identity_stable=True)
    except Exception as error:
        payload.update(status='failed',error_type=type(error).__name__,error=str(error));raise
    finally:
        json_write(args.output/'result.json',payload);manifest(args.output)
    print(json.dumps(dict(output=str(args.output),status=payload['status'],timings=payload.get('timings'))),flush=True)


if __name__=='__main__': main()
