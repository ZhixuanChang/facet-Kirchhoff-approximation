"""Freeze a bounded parallel-cylinder sonar acquisition for BVH ablation."""
import argparse
import copy
from pathlib import Path
import numpy as np
from rf_benchmark.contract import build_contract,_ports,contract_digest
from s_bvh_campaign.core import json_write,manifest


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    common=build_contract(aperture_order=(2,2))
    centers=np.array([[-.0015,-.0004,0.],[.0015,.0004,0.]])
    nodes,weights=_ports(centers,.0003,.0005,(2,2))
    common['schema_version']='reciprocal-s-cylinder-scene-v1'
    common['array'].update(elements=2,centers_m=centers.tolist(),width_m=.0003,height_m=.0005,pitch_m=None)
    common.update(tx_nodes_m=nodes.tolist(),rx_nodes_m=nodes.tolist(),aperture_weights=weights.tolist(),
                  source_weights=[.7,.3],port_u=[1.,0.,0.],port_v=[0.,1.,0.])
    for name,positions in [('single',[[0.,0.,.010]]),('two',[[.0006,0.,.006],[0.,0.,.010]])]:
        c=copy.deepcopy(common)
        c['geometry']=dict(kind='parallel_cylinders',boundary='rigid',radius_m=.001,length_m=.004,
                           centers_m=positions,center_m=[0.,0.,0.],ka=2*np.pi*750000*.001/1500)
        c['case_sha256']=contract_digest(c)
        json_write(args.output/(name+'-contract.json'),c)
    print('manifest_payloads',manifest(args.output))


if __name__=='__main__': main()
