"""Freeze canonical mesh inputs without importing a production CUDA package."""
import argparse
import copy
from pathlib import Path
import sys
import numpy as np
from rf_benchmark.contract import build_contract, contract_digest
from s_bvh_campaign.core import json_write, manifest, sha256


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--legacy-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args=parser.parse_args()
    sys.path.insert(0, str(args.legacy_root))
    from tools.facet_v2_ka_mesh import rotation, audit
    from tools.facet_v2_ka_convergence import refined_mesh
    args.output.mkdir(parents=True, exist_ok=False)
    common=build_contract(aperture_order=(2,2))
    rot=rotation()
    center=np.asarray(common['geometry']['center_m'])
    for key in ('tx_nodes_m','rx_nodes_m'):
        common[key]=((np.asarray(common[key])-center)@rot).tolist()
    common['array']['centers_m']=((np.asarray(common['array']['centers_m'])-center)@rot).tolist()
    common['port_u']=(np.array([1.,0.,0.])@rot).tolist()
    common['port_v']=(np.array([0.,1.,0.])@rot).tolist()
    common['geometry']['center_m']=[0.,0.,0.]
    common['body_to_world']={'rotation':rot.tolist(),'translation_m':center.tolist()}
    common['schema_version']='reciprocal-s-canonical-v1'
    common['source_identity']={name:sha256(args.legacy_root/name) for name in
        ('tools/facet_v2_ka_mesh.py','tools/facet_v2_ka_convergence.py')}
    summary=[]
    for shape,methods,levels in [('sphere',('icosphere','fibonacci'),range(2,6)),
                                 ('cylinder',('grid','hull'),range(1,5)),
                                 ('cylinder',('strips',),range(4))]:
        for method in methods:
            for level in levels:
                v,f=refined_mesh(shape,method,level)
                name=f'{shape}-{method}-G{level}'
                np.savez_compressed(args.output/(name+'.npz'),vertices=v,faces=f)
                summary.append(dict(id=name,shape=shape,method=method,level=level,
                                    mesh_sha256=sha256(args.output/(name+'.npz')),
                                    audit=audit(shape,v,f)))
    for shape in ('sphere','cylinder'):
        contract=copy.deepcopy(common)
        contract['geometry']['kind']=shape
        if shape=='cylinder': contract['geometry']['length_m']=4*contract['geometry']['radius_m']
        contract['case_sha256']=contract_digest(contract)
        json_write(args.output/(shape+'-contract.json'),contract)
    json_write(args.output/'meshes.json',summary)
    print('Frozen meshes:',len(summary),'manifest payloads:',manifest(args.output))


if __name__=='__main__': main()
