"""Independent Fejer chord/line integration and complete-path edge spectrum."""
import itertools
import sys

import numpy as np
from numba import njit

from bridge_common import DATA, case_pulse, emit
from poly_worker import geometry
from tools.facet_v2_validation.geometry import port_rule


def fejer(n, panels):
    # Open Fejer-I quadrature integrates Chebyshev modes via cosine orthogonality.
    th=(np.arange(n)+.5)*np.pi/n
    harmonic=np.arange(2,n,2)
    w=(1+2*(np.cos(th[:,None]*harmonic)@(1/(1-harmonic**2))))/n
    x=(1-np.cos(th))/2
    return ((np.arange(panels)[:,None]+x)/panels).ravel(),np.tile(w/panels,panels)


def chords(face):
    # Walk across the quadrilateral, then use straight chords between its sides.
    a,b,c,d=face
    u,wu=fejer(16,2)
    v,wv=fejer(16,2)
    side0=a+u[:,None]*(c-a)
    side1=b+u[:,None]*(d-b)
    chord=side1-side0
    normal=np.cross(c-a,b-a)
    normal/=np.linalg.norm(normal)
    dvdu=(1-v[:,None])*(c-a)+v[:,None]*(d-b)
    jac=abs(np.cross(dvdu[None,:,:],chord[:,None,:])@normal)
    return (side0[:,None,:]+v[None,:,None]*chord[:,None,:]).reshape(-1,3),(jac*wu[:,None]*wv).ravel()


def pressure(pair_radius,angle,denominator):
    # Real/imaginary synthesis of an outgoing monopole and receiver derivative.
    return (np.cos(angle)+1j*np.sin(angle))*denominator


def planes(source,ports,aw,frequency,faces,normals):
    nf=len(frequency)
    directed=np.zeros((nf,32,32),complex)
    bidirectional=np.zeros_like(directed)
    wave=2*np.pi*frequency/source.c0
    for key,face in faces.items():
        n=normals[key]
        # A planar face has a constant signed normal offset for each sub-port.
        h=(face[0]-ports)@n
        illuminated=h<0
        if not illuminated.any():
            continue
        xyz,area=chords(face)
        for first in range(0,len(area),128):
            points=xyz[first:first+128]
            weight=area[first:first+128]
            r=np.linalg.norm(points[None,None,:,:]-ports[:,:,None,:],axis=-1)
            base=aw[None,:,None]/(4*np.pi*r)
            for start in range(0,nf,8):
                block=wave[start:start+8,None,None,None]
                phase=block*r
                cs,sn=np.cos(phase),np.sin(phase)
                # dG/dn = h*(ikR-1)*exp(ikR)/(4*pi*R^3).
                deriv_r=-cs-phase*sn
                deriv_i=phase*cs-sn
                der=np.sum((deriv_r+1j*deriv_i)*(base*h[:,:,None]/r**2),axis=2)
                inc=np.sum((cs+1j*sn)*(base*illuminated[:,:,None]),axis=2)
                lhs=np.concatenate((inc,der),axis=2)
                rhs=np.concatenate((der*weight,inc*weight),axis=2)
                bidirectional[start:start+len(block)] += lhs @ rhs.swapaxes(1,2)
                directed[start:start+len(block)] += inc @ (der*weight).swapaxes(1,2)
    return (2*source.rho0*directed).transpose(1,2,0),(source.rho0*bidirectional).transpose(1,2,0)


def density(points,start,stop,face_ids,normals,ports):
    n0,n1=(normals[f] for f in face_ids)
    beta=np.pi+np.arctan2(np.linalg.norm(np.cross(n0,n1)),n0@n1)
    axis=(stop-start)/np.linalg.norm(stop-start)
    zero=np.cross(n0,axis)
    # The interior ray of face zero points into the halfspace of the other face.
    if zero@n1>0:
        zero=-zero
    rays=ports.reshape(1,-1,3)-points[:,None,:]
    r=np.linalg.norm(rays,axis=-1)
    height=rays@axis
    # Simply-connected unwrapped angles from the chosen exterior face.
    theta=np.mod(np.arctan2(rays@n0,rays@zero),2*np.pi)
    radial=np.linalg.norm(rays-height[:,:,None]*axis,axis=-1)
    rapid=np.arcsinh(height/radial)
    eta=abs(rapid[:,:,None]+rapid[:,None,:])
    a,b=theta[:,:,None],theta[:,None,:]
    # Compute source and receiver face illumination from angles, independently
    # of the dot-product test used by the primary reference.
    lit0=(np.sin(theta)>0).astype(float)
    lit1=(np.sin(beta-theta)>0).astype(float)
    vis=(theta>1e-13)&(theta<beta-1e-13)&((lit0+lit1)>0)
    both=(vis[:,:,None]&vis[:,None,:]).astype(float)
    n=np.pi/beta
    direct=((lit0-lit1)[:,None,:]-(lit0-lit1)[:,:,None])/2
    image_terms=[
        (np.pi-(a+b),(lit0[:,:,None]+lit0[:,None,:])/2),
        (np.pi+a+b-2*beta,(lit1[:,:,None]+lit1[:,None,:])/2),
        (np.pi+a-b,np.where(b>=a,-direct,0.)),
        (np.pi+b-a,np.where(a>b,direct,0.))]
    value=np.zeros_like(eta)
    for delta,d in image_terms:
        z=delta+1j*eta
        local=abs(z)<.12
        # The two meromorphic poles have the same residue. Evaluate their
        # analytic difference near zero using the Euler partial fractions.
        nz=np.where(local & (abs(z)>0),z,1.)
        zz=np.where(local,z,0.)
        p=-(n**2-1)*zz/6-(n**4-1)*zz**3/360-(n**6-1)*zz**5/15120-(n**8-1)*zz**7/604800
        rem=d-both
        if np.any(local & (abs(z)==0) & (rem!=0)):
            raise ValueError("Non-removable singularity in independent reference")
        val=-both*p.real+np.where(local & (rem!=0),rem*(1/np.tan(nz/2)).real,0.)
        ordinary=~local
        # Complex sine/cosine ratios on ordinary points.
        zc=np.where(ordinary & (both!=0),n*z/2,1.)
        zo=np.where(ordinary & (d!=0),z/2,1.)
        val+=np.where(ordinary,-both*n*(np.cos(zc)/np.sin(zc)).real+d*(np.cos(zo)/np.sin(zo)).real,0.)
        value+=val
    return r,value,beta


@njit(cache=False)
def harmonic_sum(r,coef,wt,aw,dk,nf,rho):
    # Direct path at each aperture pair, using the archive's consecutive FFT bins.
    out=np.zeros((32,32,nf),np.complex128)
    for tx in range(32):
        for rx in range(32):
            for branch in range(16):
                aa,bb=branch//4,branch%4
                t,s=4*tx+aa,4*rx+bb
                ap=rho*aw[aa]*aw[bb]/(16*np.pi**2)
                for j in range(len(wt)):
                    c=coef[j,t,s]
                    if c==0:
                        continue
                    d1,d2=r[j,t],r[j,s]
                    weight=wt[j]*ap*c/(d1*d2)
                    step=np.exp(1j*dk*(d1+d2))
                    p=weight*step
                    for m in range(nf):
                        out[tx,rx,m]+=p
                        p*=step
    return out


def main(key):
    case,_,f=case_pulse(key)
    ports,aw=port_rule(case,(2,2))
    verts,faces,norms=geometry(case,True)
    F,S=planes(case,ports,aw,f,faces,norms)
    print("Independent surface complete",flush=True)
    u,w=fejer(32,2)
    fields=[]
    ids=[]
    betas=[]
    for i,j in itertools.combinations(verts,2):
        adjacent=[a for a in reversed(faces) if i[a[0]]==a[1]==j[a[0]]]
        if len(adjacent)!=2:
            continue
        start,end=verts[j],verts[i]
        nodes=start+(end-start)*u[:,None]
        r,c,beta=density(nodes,start,end,adjacent,norms,ports)
        fields.append(harmonic_sum(r,c,w*np.linalg.norm(end-start),aw,2*np.pi*f[0]/case.c0,len(f),case.rho0))
        ids.append([i,j])
        betas.append(beta)
    assert len(fields)==12
    name=key+"-cross-q32"
    with (DATA/(name+"-edges.npz")).open("xb") as out:
        np.savez_compressed(out,K_edge=fields,edge_corners=ids,beta=betas,frequencies=f,tx=np.arange(32),rx=np.arange(32))
    emit(name+".npz",key,forward=F,S=S,E=sum(fields))
    print("Independent edge and surface matrices stored",flush=True)


if __name__=="__main__":
    main(sys.argv[1])
