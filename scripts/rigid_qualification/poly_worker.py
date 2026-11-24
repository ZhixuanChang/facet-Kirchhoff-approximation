"""Six-plane, twelve-line integral. All solver calls enter through runner.py."""
import argparse
import itertools
import json
import os
import time

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import roots_legendre, zeta
from numba import njit

from bridge_common import DATA, case_pulse, emit
from tools.facet_v2_validation.geometry import port_rule


def unit(v):
    return v / np.linalg.norm(v)


def geometry(case, cross):
    keys = list(itertools.product(range(2), repeat=3))
    plane_keys = list(itertools.product(range(3), range(2)))
    scale = (4*np.pi/72)**(1/3)*case.radius
    rot = case.target_transform[:3, :3]
    center = np.array([.025, .0375, .0075])
    origin = case.target_transform[:3, 3]
    # Plane equations n.x = d in the unscaled solid frame.
    raw_n = np.array([[-1,0,0],[1,0,0],[0,-1,0],[0,1,0],[0,0,-1],[-.3,-.2,1.]])
    d = np.array([1.,1.,1.5,1.5,2.,2.])
    xyz = {}
    for i,j,k in keys:
        if cross:
            planes = [i,2+j,4+k]
            body = np.linalg.solve(raw_n[planes], d[planes])
        else:
            x,y = 2*i-1,3*j-1.5
            body = np.array([x,y,2+.3*x+.2*y if k else -2.])
        xyz[i,j,k] = origin + rot @ ((body-center)*scale)
    faces = {}
    normals = {}
    for n,key in zip(raw_n, plane_keys):
        axis, side = key
        points = np.array([xyz[k] for k in keys if k[axis] == side])
        faces[key] = points
        normal = unit(np.cross(points[1]-points[0], points[2]-points[0]))
        if normal @ (points[0]-origin)<0:
            normal = -normal
        normals[key] = normal if cross else rot @ unit(n)
    return xyz, faces, normals


def face_nodes(corners, q, cross):
    a,b,c,d = corners
    if cross:
        g, w = roots_legendre(q)
    else:
        g, w = leggauss(q)
    u,v = [a_.reshape(-1,1) for a_ in np.meshgrid((g+1)/2, (g+1)/2, indexing="ij")]
    weight = np.outer(w, w).ravel()/4
    if not cross:
        points = (1-u)*(1-v)*a + (1-u)*v*b + u*(1-v)*c + u*v*d
        jac = np.linalg.norm(np.cross((1-v)*(c-a)+v*(d-b), (1-u)*(b-a)+u*(d-c)), axis=1)
        return points, weight*jac
    center = corners.mean(axis=0)
    points, weights = [], []
    for first, last in ((a,b),(b,d),(d,c),(c,a)):
        one, two = first-center, last-center
        points.append(center + u*one + (1-u)*v*two)
        weights.append(weight*(1-u[:,0])*np.linalg.norm(np.cross(one,two)))
    return np.concatenate(points), np.concatenate(weights)


def surface(case, ports, aw, k, q, faces, normals, cross):
    accum = np.zeros((len(k),len(ports),len(ports)),complex)
    direct = np.zeros_like(accum)
    for key,corners in faces.items():
        normal = normals[key]
        if np.all((ports - corners[0]) @ normal <= 0):
            continue
        points, wt = face_nodes(corners,q,cross)
        for start in range(0,len(wt),192):
            dots = points[start:start+192]
            weight = wt[start:start+192]
            ray = ports[:,:,None,:]-dots
            radius = np.linalg.norm(ray,axis=-1)
            proj = (ray @ normal)/radius
            inv = 1/radius
            for i in range(0,len(k),12):
                kk = k[i:i+12,None,None,None]
                G = np.exp(1j*kk*radius)*(inv/(4*np.pi))
                A = np.sum(G*(aw[None,:,None]*(proj>0)),axis=2)
                B = np.sum(G*((1j*kk-inv)*(-proj)*aw[None,:,None]),axis=2)
                part = (A*weight) @ B.swapaxes(1,2)
                accum[i:i+len(kk)] += part
                if cross:
                    # Each node contributes the two terms of a reciprocal bilinear density.
                    lhs = np.concatenate((A*weight,B*weight),axis=2)
                    rhs = np.concatenate((B,A),axis=2)
                    direct[i:i+len(kk)] += lhs @ rhs.swapaxes(1,2)
    F = (2*case.rho0*accum).transpose(1,2,0)
    S = (case.rho0*direct).transpose(1,2,0) if cross else (F+F.swapaxes(0,1))/2
    return F,S


def phi(rate, delta, eta, mask, cross):
    arg = np.where(mask, delta, 1.)
    if cross:
        return np.where(mask,(rate/np.tan(rate*(arg+1j*eta)/2)).real,0.)
    decay = np.exp(-rate*eta)
    denominator = np.expm1(-rate*eta)**2+4*decay*np.sin(rate*arg/2)**2
    return np.where(mask,2*rate*decay*np.sin(rate*arg)/denominator,0.)


def pair(c,d,nu,delta,eta,cross):
    small = np.hypot(delta,eta) < (.08 if cross else .15)
    val = c*phi(nu,delta,eta,~small & (c!=0),cross)+d*phi(1.,delta,eta,~small & (d!=0),cross)
    z = np.where(small, delta+1j*eta, 0.)
    if cross:
        # Partial fractions of cot, expanded around the common pole (zeta sum).
        local = np.zeros_like(z)
        for m in range(1,7):
            local -= 4*zeta(2*m,1)*(nu**(2*m)-1)*z**(2*m-1)/(2*np.pi)**(2*m)
    else:
        local = (-(nu**2-1)*z/6-(nu**4-1)*z**3/360
                 -(nu**6-1)*z**5/15120-(nu**8-1)*z**7/604800
                 -(nu**10-1)*z**9/23950080)
    residue = c+d
    if np.any(small & (residue!=0) & (delta==0) & (eta==0)):
        raise ValueError("Unmatched exact pole")
    return val + c*local.real + residue*phi(1.,delta,eta,small & (residue!=0),cross)


def edge_fields(points, ports, start, stop, adj, faces, normals, cross, split):
    first, second = adj
    n0,n1 = normals[first],normals[second]
    tangent = unit(stop-start)
    middle = (stop+start)/2
    if cross:
        e0 = unit(np.cross(tangent,n0))
        if e0 @ (faces[first].mean(axis=0)-middle)<0:
            e0 = -e0
        e1 = unit(np.cross(tangent,n1))
        if e1 @ (faces[second].mean(axis=0)-middle)<0:
            e1 = -e1
        beta = 2*np.pi-np.arccos(np.clip(e0@e1,-1.,1.))
    else:
        inward = faces[first].mean(axis=0)-middle
        e0 = unit(inward-(inward@tangent)*tangent)
        beta = np.pi+np.arccos(np.clip(n0@n1,-1.,1.))
    ray = ports.reshape(1,-1,3)-points[:,None,:]
    radius = np.linalg.norm(ray,axis=-1)
    transverse = np.hypot(ray@e0,ray@n0)
    if cross:
        angle = np.arccos(np.clip((ray@e0)/transverse,-1,1))
        angle = np.where(ray@n0>=0,angle,2*np.pi-angle)
        axial = np.arcsinh((ray@tangent)/transverse)
        eta = abs(axial[:,:,None]+axial[:,None,:])
    else:
        angle = np.angle(ray@e0 + 1j*(ray@n0))%(2*np.pi)
        co,si = (ray@tangent)/radius,transverse/radius
        ct,cr,st,sr = co[:,:,None],co[:,None,:],si[:,:,None],si[:,None,:]
        eta = 2*np.arcsinh(abs(ct+cr)/np.sqrt(2*st*sr*(1+ct*cr+st*sr)))
    lt, lr = [(ray@normal>0).astype(float) for normal in (n0,n1)]
    vis = ((lt+lr)>0)&(angle>1e-13)&(angle<beta-1e-13)
    c = -(vis[:,:,None]&vis[:,None,:]).astype(float)
    ts,tr = angle[:,:,None],angle[:,None,:]
    angles = (np.pi+ts+tr-2*beta,np.pi+ts-tr,np.pi-ts+tr,np.pi-ts-tr)
    a = ((lt-lr)[:,None,:]-(lt-lr)[:,:,None])/2
    select = abs(angles[1])<=abs(angles[2])
    ds = ((lr[:,:,None]+lr[:,None,:])/2,
          np.where(select,-a,0.),np.where(select,0.,a),(lt[:,:,None]+lt[:,None,:])/2)
    nu = np.pi/beta
    matched = np.zeros_like(eta)
    canonical = np.zeros_like(eta) if split else None
    overlap = np.zeros_like(eta) if split else None
    singular = np.zeros(eta.shape,bool)
    for angle, d in zip(angles,ds):
        matched += pair(c,d,nu,angle,eta,cross)
        if split:
            # Separate terms exist only at ordinary nodes. Flag any nonzero
            # singular coefficient, including other periods of either cot.
            near_c = np.hypot(2*np.sin(nu*angle/2)/nu,eta)<1e-11
            near_d = np.hypot(2*np.sin(angle/2),eta)<1e-11
            singular |= (near_c & (c!=0)) | (near_d & (d!=0))
            canonical += c*phi(nu,angle,eta,~near_c & (c!=0),cross)
            overlap -= d*phi(1.,angle,eta,~near_d & (d!=0),cross)
    return radius,matched,canonical,overlap,singular,beta


@njit(cache=False)
def integrate_line(coef, g, w):
    nq, nap, nf = g.shape
    result = np.zeros((nap//4,nap//4,nf), np.complex128)
    for q in range(nq):
        for t in range(nap):
            for r in range(nap):
                weight = w[q]*coef[q,t,r]
                if weight != 0:
                    for f in range(nf):
                        result[t//4,r//4,f] += weight*g[q,t,f]*g[q,r,f]
    return result


def edges(case,ports,aw,k,q,xyz,faces,normals,cross,split):
    if cross:
        x,w = roots_legendre(q)
        x = np.r_[(x-1)/2,(x+1)/2]
        w = np.tile(w/2,2)
    else:
        x,w = leggauss(q)
    vals, cans, overs, masks, edge_labels, betas = [], [], [], [], [], []
    for i,j in itertools.combinations(xyz,2):
        adj = [face for face in faces if i[face[0]] == j[face[0]] == face[1]]
        if len(adj)!=2:
            continue
        edge_labels.append([i,j])
        start,stop = (xyz[j],xyz[i]) if cross else (xyz[i],xyz[j])
        if cross:
            adj.reverse()
        length = np.linalg.norm(stop-start)
        nodes = (start+stop + x[:,None]*(stop-start))/2
        r,coef,can,over,singular,beta = edge_fields(
            nodes,ports,start,stop,adj,faces,normals,cross,split)
        g = np.exp(1j*r[:,:,None]*k)/(4*np.pi*r[:,:,None])
        g *= np.tile(aw,len(ports))[None,:,None]
        ww = w*length*case.rho0/2
        vals.append(integrate_line(coef,g,ww))
        if split:
            # For a flagged pair its separated *integral* is undefined.
            mask = singular.reshape(len(x),32,4,32,4).any(axis=(0,2,4))
            ca = integrate_line(can,g,ww)
            ov = integrate_line(over,g,ww)
            ca[mask] = np.nan
            ov[mask] = np.nan
            cans.append(ca)
            overs.append(ov)
            masks.append(mask)
        betas.append(beta)
    assert len(vals)==12
    arrays = dict(K_edge=np.array(vals),edge_corners=edge_labels,beta=betas)
    if split:
        arrays.update(K_canonical=cans,K_overlap=overs,singular_port_pair=masks)
    return arrays


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case",choices=["p2","p5"])
    parser.add_argument("method",choices=["ref","cross"])
    parser.add_argument("order",type=int)
    args = parser.parse_args()
    case,_,freq = case_pulse(args.case)
    k=2*np.pi*freq/case.c0
    ports,aw=port_rule(case,(2,2))
    cross = args.method=="cross"
    split = args.order==40 and not cross
    name = f"{args.case}-{args.method}-q{args.order}"
    verts,faces,normals = geometry(case,cross)
    start = time.perf_counter()
    F,S = surface(case,ports,aw,k,args.order,faces,normals,cross)
    print("surface seconds",time.perf_counter()-start,flush=True)
    arrays = edges(case,ports,aw,k,args.order,verts,faces,normals,cross,split)
    print("surface+edges seconds",time.perf_counter()-start,flush=True)
    dest = DATA/(name+"-edges.npz")
    with dest.open("xb") as stream:
        np.savez_compressed(stream,**arrays,frequencies=freq,tx=np.arange(32),rx=np.arange(32))
    emit(name+".npz",args.case,forward=F,S=S,E=np.sum(arrays["K_edge"],axis=0))
    print(name,"complete",time.perf_counter()-start,flush=True)


if __name__=="__main__":
    main()
