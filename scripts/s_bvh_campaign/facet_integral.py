"""Independent finite-aperture S on a convex planar triangulation.

This path evaluates the declared integral without the production descriptor
compiler. It does not qualify rejected inputs as native CUDA acquisitions.
"""
import argparse
import json
from pathlib import Path
import platform
import time
import numpy as np
import scipy
from s_bvh_campaign.core import signed_rf,json_write,manifest,sha256


def triangle_rule(triangle,order):
    t=np.asarray(triangle,float);normal=np.cross(t[1]-t[0],t[2]-t[0]);twice=np.linalg.norm(normal)
    if twice==0:raise ValueError('Degenerate triangle')
    ordered=t[np.lexsort((t[:,2],t[:,1],t[:,0]))]
    if np.dot(np.cross(ordered[1]-ordered[0],ordered[2]-ordered[0]),normal)<0:ordered=ordered[[0,2,1]]
    q,w=np.polynomial.legendre.leggauss(order);q=(q+1)/2;w=w/2
    u,v=np.meshgrid(q,q,indexing='ij');wu,wv=np.meshgrid(w,w,indexing='ij')
    a,b,c=ordered
    points=a+u.ravel()[:,None]*(b-a)+((1-u)*v).ravel()[:,None]*(c-a)
    return points,np.tile(normal/twice,(len(points),1)),(twice*wu*wv*(1-u)).ravel()


def integrate(c,triangles,order):
    ports=np.asarray(c['tx_nodes_m']);aw=np.asarray(c['aperture_weights']);sw=np.asarray(c['source_weights'])
    if not np.array_equal(ports,np.asarray(c['rx_nodes_m'])):raise ValueError('Common aperture basis required')
    rho=c['medium']['rho0_kg_m3'];ks=2*np.pi*np.asarray(c['frequencies_hz'])/c['medium']['c0_m_s']
    h=np.zeros((len(ports),len(ks)),complex)
    for index,triangle in enumerate(triangles):
        p,n,w=triangle_rule(triangle,order)
        # Every integration point lies on this plane. Convex front-facing
        # illumination is therefore constant over a facet for each port node.
        lit=np.einsum('eqi,i->eq',ports-triangle[0],n[0])>0
        if not np.any(lit):continue
        for first in range(0,len(p),256):
            x=p[first:first+256];normal=n[first:first+256];area=w[first:first+256]
            delta=x[None,None,:,:]-ports[:,:,None,:];distance=np.linalg.norm(delta,axis=-1)
            cosine=np.einsum('eqni,ni->eqn',delta,normal)/distance
            for fi in range(0,len(ks),16):
                k=ks[fi:fi+16]
                g=rho*np.exp(1j*distance[...,None]*k)/(4*np.pi*distance[...,None])
                d=np.einsum('q,eqnf->enf',aw,g*(1j*k-1/distance[...,None])*cosine[...,None])
                l=np.einsum('q,eqnf->enf',aw,g*lit[:,:,None,None])
                incident=np.einsum('e,enf->nf',sw,l);derivative=np.einsum('e,enf->nf',sw,d)
                h[:,fi:fi+len(k)]+=np.einsum('enf,n->ef',d*incident+l*derivative,area)/rho
        if index%128==0:print('facet',index,'of',len(triangles),flush=True)
    return h


def main():
    p=argparse.ArgumentParser();p.add_argument('--contract',type=Path,required=True);p.add_argument('--mesh',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--order',type=int,required=True);args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False);c=json.loads(args.contract.read_text())
    with np.load(args.mesh) as data:triangles=data['vertices'][data['faces']]*c['geometry']['radius_m']
    started=time.perf_counter();h=integrate(c,triangles,args.order);d=signed_rf(h,c)
    assert np.isfinite(h).all() and np.isfinite(d).all()
    np.savez_compressed(args.output/'response.npz',H_sc=h,D_sc=d,frequencies=c['frequencies_hz'],time=c['time_s'])
    json_write(args.output/'result.json',dict(status='completed',backend='independent_numpy_facet_integral',native_cuda_output=False,
        order=args.order,facets=len(triangles),integration_nodes=len(triangles)*args.order**2,
        seconds=time.perf_counter()-started,contract_sha256=sha256(args.contract),mesh_sha256=sha256(args.mesh),
        sources={str(Path(__file__)):sha256(__file__),'core.py':sha256(Path(__file__).with_name('core.py'))},
        host=platform.node(),numpy=np.__version__,scipy=scipy.__version__))
    print('manifest_payloads',manifest(args.output),flush=True)


if __name__=='__main__':main()
