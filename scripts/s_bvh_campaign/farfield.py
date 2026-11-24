"""Reciprocal S plane-wave mesh ladders, independent of native CUDA."""
import argparse
import json
import os
from pathlib import Path
import platform
import sys
import time
import numpy as np
from numpy.polynomial.legendre import leggauss
from s_bvh_campaign.core import reciprocal_farfield, signed_rf, metrics, json_write, manifest, sha256


def original_surface(shape, di, order):
    q,w=leggauss(order)
    if shape=='plane':
        x,y=np.meshgrid(q,2*q,indexing='ij')
        p=np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]
        return p,np.tile([0.,0.,-1.],(len(p),1)),(2*w[:,None]*w).ravel()
    if shape=='sphere':
        mu=(q+1)/2; phi=(np.arange(2*order)+.37)*np.pi/order
        z,ph=np.meshgrid(mu,phi,indexing='ij')
        e1=np.cross(di,np.eye(3)[np.argmin(abs(di))]); e1/=np.linalg.norm(e1)
        e2=np.cross(di,e1)
        p=(-z[...,None]*di+np.sqrt(1-z*z)[...,None]*(np.cos(ph)[...,None]*e1+np.sin(ph)[...,None]*e2)).reshape(-1,3)
        return p,p.copy(),np.repeat(w/2,2*order)*np.pi/order
    phi=np.arctan2(di[2],di[0])+np.pi+q*np.pi/2
    ph,y=np.meshgrid(phi,2*q,indexing='ij')
    p=np.c_[np.cos(ph).ravel(),y.ravel(),np.sin(ph).ravel()]
    n=p.copy();n[:,1]=0
    weights=(np.pi*w[:,None]*w).ravel()
    if abs(di[1])>0:
        radius=(q+1)/2; angle=(np.arange(2*order)+.37)*np.pi/order
        r,ph=np.meshgrid(radius,angle,indexing='ij'); sign=-np.sign(di[1])
        cap=np.c_[(r*np.cos(ph)).ravel(),np.full(r.size,sign*2),(r*np.sin(ph)).ravel()]
        p=np.vstack([p,cap]);n=np.vstack([n,np.tile([0,sign,0],(len(cap),1))])
        weights=np.r_[weights,np.repeat(w/2*radius,2*order)*np.pi/order]
    return p,n,weights


def direct_integral(shape,di,obs,k,order):
    p,n,w=original_surface(shape,di,order)
    answer=[]
    for o in obs:
        out=np.zeros(len(k),complex)
        for start in range(0,len(p),1024):
            x=p[start:start+1024];normal=n[start:start+1024]
            weight=w[start:start+1024]*(normal@o)*(normal@di<0)
            out+=weight@np.exp(1j*(x@(di-o))[:,None]*k)
        answer.append(out)
    return np.asarray(answer)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--legacy-root',type=Path,required=True)
    p.add_argument('--inputs',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--shape',choices=['sphere','cylinder','plane'],required=True)
    args=p.parse_args();sys.path.insert(0,str(args.legacy_root))
    from tools.facet_v2_ka_mesh import views,rotation,panel_response,analytic_response,sphere_monostatic,mesh,audit
    args.output.mkdir(parents=True,exist_ok=False)
    c=json.loads((args.inputs/'sphere-contract.json').read_text())
    freq=np.asarray(c['frequencies_hz']);di,obs=views()
    configs=[(ka,pose) for ka in (2,5) for pose in (0,1)]
    def evaluate(mode,order=72,v=None,f=None):
        out=[]
        for ka,pose in configs:
            radius=ka*1500/(2*np.pi*750000);k=2*np.pi*freq/1500*radius
            rot=rotation() if pose else np.eye(3);inc=di@rot;observers=obs@rot
            if mode=='mesh':
                directed=lambda d,o:panel_response(v,f,d,o,k)
            elif mode=='cross':
                directed=lambda d,o:direct_integral(args.shape,d,o,k,order)
            else:
                directed=lambda d,o:analytic_response(args.shape,d,o,k,order)
            integral=reciprocal_farfield(directed,inc,observers)
            out.append(-1j*freq/1500*radius**2*integral*np.exp(2j*np.pi*freq*20e-6))
        h=np.asarray(out);d=np.asarray([signed_rf(x,c) for x in h])
        return h,d
    results=[];arrays={};refs=[]
    for order in (48,72,96):
        h,d=evaluate('reference',order);refs.append((h,d))
        arrays[f'reference_H_q{order}']=h;arrays[f'reference_D_q{order}']=d
    reference_h,reference_d=refs[-1]
    def compare(h,d,rh=reference_h,rd=reference_d,threshold=.001):
        return [dict(H=metrics(a,b,threshold,threshold),D=metrics(x,y,threshold,threshold))
                for a,b,x,y in zip(h,rh,d,rd)]
    qualification=[compare(*refs[i],*refs[i+1]) for i in range(2)]
    cross_h,cross_d=evaluate('cross',80)
    arrays['cross_H_q80']=cross_h;arrays['cross_D_q80']=cross_d
    qualification.append(compare(cross_h,cross_d))
    mono=[]
    if args.shape=='sphere':
        for ka in (2,5):
            k=2*np.pi*freq/1500*(ka*1500/(2*np.pi*750000))
            value=reciprocal_farfield(lambda d,o:analytic_response('sphere',d,o,k,96),di,-di[None,:])[0]
            mono.append(float(np.linalg.norm(value-sphere_monostatic(k))/np.linalg.norm(value)))
    candidates=[r for r in json.loads((args.inputs/'meshes.json').read_text()) if r['shape']==args.shape]
    if args.shape=='plane':
        candidates=[dict(id=f'plane-{method}-G{level}',method=method,level=level) for method in ('grid','delaunay','strips') for level in range(4)]
    for row in candidates:
        started=time.perf_counter()
        if args.shape=='plane': v,f=mesh('plane',row['method'],row['level'])
        else:
            with np.load(args.inputs/(row['id']+'.npz')) as data: v,f=data['vertices'],data['faces']
        h,d=evaluate('mesh',v=v,f=f)
        arrays[row['id']+'_H']=h;arrays[row['id']+'_D']=d
        measured=[dict(H=metrics(a,b),D=metrics(x,y)) for a,b,x,y in zip(h,reference_h,d,reference_d)]
        results.append(dict(id=row['id'],method=row['method'],level=row['level'],facets=len(f),audit=audit(args.shape,v,f),
                            seconds=time.perf_counter()-started,comparisons=measured))
        print(json.dumps(results[-1]),flush=True)
    np.savez_compressed(args.output/'response.npz',**arrays,frequencies=freq,time=c['time_s'])
    json_write(args.output/'result.json',dict(status='completed',operator='S',shape=args.shape,
        configs=configs,incidence=di.tolist(),observers=obs.tolist(),qualification=qualification,
        sphere_monostatic_relative_errors=mono,results=results,host=platform.node(),pid=os.getpid(),
        sources={str(x):sha256(x) for x in [Path(__file__),args.legacy_root/'tools/facet_v2_ka_mesh.py']},
        input_manifest_sha256=sha256(args.inputs/'manifest.json')))
    print('manifest_payloads',manifest(args.output),flush=True)


if __name__=='__main__': main()
