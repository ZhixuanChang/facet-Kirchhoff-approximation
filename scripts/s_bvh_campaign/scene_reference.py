"""Original parallel-cylinder S integral with exact angular shadow boundaries.

All cylinders share the same axial interval; every aperture node is strictly
inside that interval. Thus segment/cylinder occlusion depends only on x,z.
Caps have zero incident illumination. No production mesh/BVH code is used.
"""
import argparse
import json
from pathlib import Path
import platform
import time
import numpy as np
from numpy.polynomial.legendre import leggauss
from s_bvh_campaign.core import signed_rf,json_write,manifest,sha256


def blocked(origin,endpoints,center,radius):
    delta=np.asarray(endpoints)-origin
    fraction=np.einsum('ni,i->n',delta,center-origin)/np.einsum('ni,ni->n',delta,delta)
    nearest=origin+np.clip(fraction,0,1)[:,None]*delta
    return np.sum((nearest-center)**2,axis=1)<radius**2*(1-1e-13)


def visibility(theta,body,centers,ports,radius):
    normals=np.c_[np.cos(theta),np.sin(theta)]
    points=centers[body]+radius*normals
    visible=(ports-centers[body])@normals.T>radius
    for j,center in enumerate(centers):
        if j!=body:
            for k,port in enumerate(ports): visible[k]&=~blocked(port,points,center,radius)
    return visible


def arc_breaks(body,centers,ports,radius):
    ends=list(np.linspace(0,2*np.pi,5))
    for port in ports:
        u=port-centers[body];distance=np.linalg.norm(u)
        if distance<=radius: raise ValueError('Exterior aperture required')
        angle=np.arctan2(u[1],u[0]);half=np.arccos(radius/distance)
        ends.extend([np.mod(angle-half,2*np.pi),np.mod(angle+half,2*np.pi)])
        for j,center in enumerate(centers):
            if j==body: continue
            u=center-port;distance=np.linalg.norm(u)
            angle=np.arctan2(u[1],u[0]);half=np.arcsin(radius/distance)
            for alpha in (angle-half,angle+half):
                ray=np.array([np.cos(alpha),np.sin(alpha)]);v=centers[body]-port
                projection=v@ray;disc=projection**2-v@v+radius**2
                if disc<=0: continue
                for reach in (projection-np.sqrt(disc),projection+np.sqrt(disc)):
                    if reach>0:
                        p=port+reach*ray-centers[body]
                        ends.append(np.mod(np.arctan2(p[1],p[0]),2*np.pi))
    ends=np.sort(ends)
    return ends[np.r_[True,np.diff(ends)>1e-12]]


def rule(c,order,rational=False):
    radius=c['geometry']['radius_m'];length=c['geometry']['length_m']
    centers=np.asarray(c['geometry']['centers_m']);ports=np.asarray(c['tx_nodes_m'])
    if np.any(abs(ports[...,1])>=length/2) or np.any(centers[:,1]!=0):
        raise ValueError('Reference requires aligned axial spans and interior port y coordinates')
    if not np.array_equal(ports,np.asarray(c['rx_nodes_m'])): raise ValueError('Common ports required')
    if np.any(np.linalg.norm(centers[:,None,:]-centers[None,:,:],axis=-1)[~np.eye(len(centers),dtype=bool)]<=2*radius):
        raise ValueError('Separated cylinders required')
    q,w=leggauss(order);flat=ports.reshape(-1,3);parts=[]
    for body in range(len(centers)):
        ends=arc_breaks(body,centers[:,[0,2]],flat[:,[0,2]],radius)
        for lo,hi in zip(ends[:-1],ends[1:]):
            middle=(lo+hi)/2
            visible=visibility(np.array([middle]),body,centers[:,[0,2]],flat[:,[0,2]],radius)[:,0]
            if not np.any(visible): continue
            if rational:
                scale=np.tan((hi-lo)/4);v=scale*q
                theta=middle+2*np.arctan(v);aw=2*scale*w/(1+v*v)
            else: theta=middle+(hi-lo)/2*q;aw=(hi-lo)/2*w
            angle,y=np.meshgrid(theta,length/2*q,indexing='ij')
            normals=np.c_[np.cos(angle).ravel(),np.zeros(angle.size),np.sin(angle).ravel()]
            points=centers[body]+radius*normals;points[:,1]=y.ravel()
            area=(radius*length/2*aw[:,None]*w).ravel()
            parts.append((points,normals,area,visible))
    return parts


def integrate(c,order,cross=False):
    ports=np.asarray(c['tx_nodes_m']);aw=np.asarray(c['aperture_weights']);sw=np.asarray(c['source_weights'])
    rho=c['medium']['rho0_kg_m3'];ks=2*np.pi*np.asarray(c['frequencies_hz'])/c['medium']['c0_m_s']
    h=np.zeros((len(ports),len(ks)),complex)
    nodes=0
    for points,normals,area,visible in rule(c,order,rational=cross):
        nodes+=len(points)
        for start in range(0,len(points),256):
            p=points[start:start+256];n=normals[start:start+256];weights=area[start:start+256]
            delta=p[None,None,:,:]-ports[:,:,None,:]
            distance=np.linalg.norm(delta,axis=-1);projection=np.einsum('eqni,ni->eqn',delta,n)/distance
            if cross:
                # Independent quadratic segment roots, evaluated at actual nodes.
                lit=projection<0
                for body_center in np.asarray(c['geometry']['centers_m']):
                    own=np.isclose(np.linalg.norm(p[:,[0,2]]-body_center[[0,2]],axis=1),c['geometry']['radius_m'],rtol=1e-12,atol=1e-15)
                    if np.all(own): continue
                    d=delta[...,[0,2]];o=ports[:,:,None,[0,2]]-body_center[[0,2]]
                    aa=np.sum(d*d,axis=-1);bb=2*np.sum(d*o,axis=-1)
                    cc=np.sum(o*o,axis=-1)-c['geometry']['radius_m']**2
                    disc=bb*bb-4*aa*cc;root=np.sqrt(np.maximum(disc,0))
                    enter=(-bb-root)/(2*aa);leave=(-bb+root)/(2*aa)
                    lit&=~((disc>0)&(leave>1e-12)&(enter<1-1e-12))
            else: lit=visible.reshape(len(ports),len(aw),1)
            for fi,k in enumerate(ks):
                g=rho*np.exp(1j*k*distance)/(4*np.pi*distance)
                d=np.einsum('q,eqn->en',aw,g*(1j*k-1/distance)*projection)
                l=np.einsum('q,eqn->en',aw,g*lit)
                if cross:
                    directed=(2/rho)*(d*weights)@l.T
                    h[:,fi]+=.5*(directed+directed.T)@sw
                else:
                    h[:,fi]+=((d*(sw@l)+l*(sw@d))@weights)/rho
    return h,nodes


def main():
    p=argparse.ArgumentParser();p.add_argument('--contract',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--order',type=int,required=True)
    p.add_argument('--cross',action='store_true');args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False);c=json.loads(args.contract.read_text())
    started=time.perf_counter();h,nodes=integrate(c,args.order,args.cross);d=signed_rf(h,c)
    np.savez_compressed(args.output/'response.npz',H_sc=h,D_sc=d,frequencies=c['frequencies_hz'],time=c['time_s'])
    json_write(args.output/'result.json',dict(status='completed',operator='S',order=args.order,cross=args.cross,
        nodes=nodes,seconds=time.perf_counter()-started,contract_sha256=sha256(args.contract),
        runner_sha256=sha256(__file__),host=platform.node()))
    print('manifest_payloads',manifest(args.output),flush=True)


if __name__=='__main__': main()
