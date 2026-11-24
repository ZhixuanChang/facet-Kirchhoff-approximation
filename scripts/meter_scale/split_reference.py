"""Direct original-surface spot reference with independently placed shadow boundaries."""
import argparse
import json
import socket
import time
from pathlib import Path

import numpy as np
from scipy.special import roots_legendre

from array_control import area_nodes,digest
from geometry import case,original


def lit_nodes(shape, source, order):
    model=case(shape)
    rot=model.target_transform[:3,:3]
    center=model.target_transform[:3,3]
    local=(source-center)@rot
    g,w=roots_legendre(order)
    phi=(np.arange(2*order)+.5)*np.pi/order
    if shape=='cylinder':
        r=model.radius
        azimuth=np.arctan2(local[2],local[0])
        half=np.arccos(r/np.hypot(local[0],local[2]))
        ang=azimuth+g*half
        a,y=np.meshgrid(ang,2*r*g,indexing='ij')
        norms=np.stack([np.cos(a),np.zeros_like(a),np.sin(a)],axis=-1).reshape(-1,3)
        xyz=norms*r
        xyz[:,1]=y.ravel()
        area=(np.outer(w,w)*(half*2*r*r)).ravel()
        for sign in (-1,1):
            if sign*local[1]<=2*r:
                continue
            rr,angle=np.meshgrid(r*(g+1)/2,phi,indexing='ij')
            cap=np.stack([rr*np.cos(angle),np.full_like(rr,sign*2*r),rr*np.sin(angle)],axis=-1).reshape(-1,3)
            xyz=np.concatenate([xyz,cap])
            norms=np.concatenate([norms,np.broadcast_to([0.,sign,0.],cap.shape)])
            area=np.r_[area,(rr*w[:,None]*r/2*np.pi/order).ravel()]
    else:
        if shape=='sphere':
            scale=model.radius
            direction=local/scale
        else:
            scale,centroid=original._shape_scale(model)
            direction=(local/scale+centroid)/np.array([1.,.8,1.2])
        norm=np.linalg.norm(direction)
        axis=direction/norm
        side=np.cross(axis,[0.,1.,0.])
        side/=np.linalg.norm(side)
        transverse=np.cos(phi)[:,None]*side+np.sin(phi)[:,None]*np.cross(axis,side)
        # Tangency in the pre-stretch support-function coordinates: n·source=h(n).
        edge=np.full(len(phi),1/norm)
        if shape=='ovoid':
            for _ in range(12):
                t=edge*axis[2]+np.sqrt(1-edge**2)*transverse[:,2]
                edge=(1+.025*(5*t**3-3*t))/norm
        t=edge[:,None]+(1-edge[:,None])*(g+1)/2
        unit=(t[:,:,None]*axis+np.sqrt(1-t**2)[:,:,None]*transverse[:,None,:]).reshape(-1,3)
        area=((1-edge[:,None])*w[None,:]*np.pi/(2*order)).ravel()*scale**2
        if shape=='sphere':
            xyz=scale*unit
            norms=unit
        else:
            raw,norms,jac=original._egg_raw(unit)
            xyz=(raw-centroid)*scale
            area*=jac
    return xyz@rot.T+center,norms@rot.T,area


def integrate(shape,frequencies,indices,order,aperture):
    offsets,aw=area_nodes(*aperture)
    xy=np.stack([(indices-63.5)*.0003,np.zeros(len(indices))],axis=-1)
    ports=np.zeros((len(indices),len(aw),3))
    ports[:,:,:2]=xy[:,None,:]+offsets
    k=2*np.pi*frequencies/1500
    directed=np.zeros((len(indices),len(indices),len(k)),complex)
    for i,tx in enumerate(ports):
        for source,weight in zip(tx,aw):
            xyz,normals,area=lit_nodes(shape,source,order)
            for first in range(0,len(area),1024):
                points=xyz[first:first+1024]
                nt=normals[first:first+1024]
                d=np.linalg.norm(points-source,axis=1)
                incident=weight*area[first:first+1024,None]*np.exp(1j*d[:,None]*k)/(4*np.pi*d[:,None])
                for j,rx in enumerate(ports):
                    delta=points[:,None,:]-rx
                    distance=np.linalg.norm(delta,axis=-1)
                    cosine=np.einsum('nqi,ni->nq',delta,nt)/distance
                    derivative=1000*np.exp(1j*distance[:,:,None]*k)*(1j*k-1/distance[:,:,None])/(4*np.pi*distance[:,:,None])
                    directed[i,j]+=np.einsum('nf,nqf,nq,q->f',incident,derivative,cosine,aw)
    return directed+directed.transpose(1,0,2)


def main(folder,shape,orders,aperture):
    folder.mkdir(exist_ok=False)
    ports=np.array([0,63,127])
    frequencies=np.unique(np.r_[[1.4e6,2e6,2.6e6],np.round(np.array([1.4e6,2e6,2.6e6])*4096/20e6)*20e6/4096])
    previous=None
    rows=[]
    for q in orders:
        start=time.perf_counter()
        h=integrate(shape,frequencies,ports,q,aperture)
        row=dict(q=q,seconds=time.perf_counter()-start,aperture=aperture)
        if previous is not None:
            row['relative_norm']=float(np.linalg.norm(h-previous)/np.linalg.norm(h))
            row['max_channel_relative_norm']=float(np.max(np.linalg.norm(h-previous,axis=2)/np.linalg.norm(h,axis=2)))
        rows.append(row)
        np.savez(folder/f'q{q}.npz',H=h,ports=ports,frequencies_hz=frequencies)
        print(shape,row,flush=True)
        previous=h
    (folder/'report.json').write_text(json.dumps(dict(host=socket.gethostname(),rows=rows,shape=shape,
          scope='selected channels and frequencies, illuminated original-surface quadrature',program_sha256=digest(Path(__file__))),indent=2))
    (folder/'manifest.json').write_text(json.dumps({p.name:dict(bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(folder.iterdir())},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('shape',choices=['cylinder','sphere','ovoid'])
    parser.add_argument('--orders',nargs='+',type=int,default=[128,176,224])
    parser.add_argument('--aperture',nargs=2,type=int,default=[2,4])
    args=parser.parse_args()
    main(args.folder,args.shape,args.orders,args.aperture)
