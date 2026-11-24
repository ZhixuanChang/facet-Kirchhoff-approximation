"""Independent analytic-sphere references; physical exp(-i omega t) phasors.

Modal aggregation follows the addition theorem of pinned facet_v2_validation
reference.py; the point Legendre sum is a separate cross implementation.
S uses analytic sphere normals and direct reciprocal surface integration.
The cross computes oriented K matrices separately before symmetrizing them;
no production facet, visibility, quadrature or candidate kernel is imported.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import spherical_jn, spherical_yn, sph_harm_y, eval_legendre

_SOURCE_BYTES = Path(__file__).read_bytes()
_SOURCE_SHA256 = hashlib.sha256(_SOURCE_BYTES).hexdigest()


def _inputs(c):
    a=float(c['geometry']['radius_m']); center=np.asarray(c['geometry']['center_m'])
    tx=np.asarray(c['tx_nodes_m'],float); rx=np.asarray(c['rx_nodes_m'],float)
    w=np.asarray(c['aperture_weights'],float); source=np.asarray(c['source_weights'],float)
    return a,center,tx,rx,w,source,np.asarray(c['frequencies_hz']),float(c['medium']['c0_m_s']),float(c['medium']['rho0_kg_m3'])


def _h(n,x): return spherical_jn(n,x)+1j*spherical_yn(n,x)
def _ratio(n,x):
    j=spherical_jn(n,x,True)
    return j/(j+1j*spherical_yn(n,x,True))
def _order(k,a,extra): return int(np.ceil(k*a+4*(k*a)**(1/3)+12))+extra


def modal_transfer(c,extra_terms=0):
    """Coherent finite-aperture exact rigid-sphere scattered transfer."""
    a,center,tx,rx,w,sw,frequencies,c0,rho=_inputs(c)
    tf=(tx-center).reshape(-1,3); rf=(rx-center).reshape(-1,3)
    tr=np.linalg.norm(tf,axis=1); rr=np.linalg.norm(rf,axis=1)
    if min(tr.min(),rr.min())<=a: raise ValueError('Aperture intersects sphere')
    same=np.array_equal(tf,rf)
    theta=np.arccos(tf[:,2]/tr); phi=np.arctan2(tf[:,1],tf[:,0])
    rtheta=np.arccos(rf[:,2]/rr); rphi=np.arctan2(rf[:,1],rf[:,0])
    output=np.zeros((len(rx),len(frequencies)),complex)
    source=(sw[:,None]*w).ravel()
    ks=2*np.pi*frequencies/c0
    for n in range(max(_order(k,a,extra_terms) for k in ks)+1):
        m=np.arange(-n,n+1)
        ty=sph_harm_y(n,m[:,None],theta[None,:],phi[None,:])
        ry=ty if same else sph_harm_y(n,m[:,None],rtheta[None,:],rphi[None,:])
        for j,k in enumerate(ks):
            if n>_order(k,a,extra_terms): continue
            source_modes=(ty.conj()*(_h(n,k*tr)*source)[None,:]).sum(axis=1)
            receive=(ry*_h(n,k*rr)[None,:]).reshape(len(m),len(rx),len(w))@w
            output[:,j] += -1j*rho*k*_ratio(n,k*a)*(receive.T@source_modes)
    if not np.isfinite(output).all(): raise FloatingPointError('Nonfinite modal result')
    return output


def legendre_transfer(c,extra_terms=0,receiver_chunk=32):
    """Independent point-pair partial-wave sum; expensive full-aperture cross."""
    a,center,tx,rx,w,sw,freqs,c0,rho=_inputs(c)
    tf=(tx-center).reshape(-1,3); rf=(rx-center).reshape(-1,3)
    tr=np.linalg.norm(tf,axis=1); rr=np.linalg.norm(rf,axis=1)
    source=(sw[:,None]*w).ravel(); result=np.empty((len(rf),len(freqs)),complex)
    for first in range(0,len(rf),receiver_chunk):
        last=min(first+receiver_chunk,len(rf)); r=rr[first:last]
        cosine=np.clip(rf[first:last]@tf.T/(r[:,None]*tr),-1,1)
        for j,f in enumerate(freqs):
            k=2*np.pi*f/c0; total=np.zeros((len(r),len(tf)),complex)
            for n in range(_order(k,a,extra_terms)+1):
                total += (-1j*rho*k/(4*np.pi))*(2*n+1)*_ratio(n,k*a)*(_h(n,k*r)[:,None]*_h(n,k*tr)[None,:])*eval_legendre(n,cosine)
            result[first:last,j]=total@source
    return np.einsum('eqf,q->ef',result.reshape(len(rx),len(w),len(freqs)),w)


def sphere_rule(a,center,order,phase=.5):
    t,w=leggauss(order); phi=(np.arange(2*order)+phase)*np.pi/order
    t,phi=np.meshgrid(t,phi,indexing='ij'); r=np.sqrt(1-t*t)
    n=np.column_stack(((r*np.cos(phi)).ravel(),(r*np.sin(phi)).ravel(),t.ravel()))
    return center+a*n,n,np.repeat(w,2*order)*(np.pi/order)*a*a


def smooth_s_transfer(c,surface_order,node_chunk=128):
    """Direct reciprocal integral, coherent reduction before integration."""
    a,center,tx,rx,w,sw,freqs,c0,rho=_inputs(c)
    if not np.array_equal(tx,rx): raise ValueError('This reciprocal acquisition requires common TX/RX nodes')
    points,normals,area=sphere_rule(a,center,surface_order)
    result=np.zeros((len(rx),len(freqs)),complex)
    for first in range(0,len(points),node_chunk):
        last=min(first+node_chunk,len(points)); p=points[first:last]; normal=normals[first:last]
        delta=p[None,None,:,:]-tx[:,:,None,:]; dist=np.linalg.norm(delta,axis=-1)
        cosine=np.einsum('eqni,ni->eqn',delta,normal)/dist
        lit=cosine<0
        for j,f in enumerate(freqs):
            k=2*np.pi*f/c0; g=rho*np.exp(1j*k*dist)/(4*np.pi*dist)
            d=g*(1j*k-1/dist)*cosine
            dg=np.einsum('q,eqn->en',w,d); gl=np.einsum('q,eqn->en',w,g*lit)
            incident=sw@gl; derivative=sw@dg
            result[:,j]+=(np.einsum('en,n,n->e',dg,incident,area[first:last])+np.einsum('en,n,n->e',gl,derivative,area[first:last]))/rho
    return result


def oriented_s_cross(c,surface_order,node_chunk=128,phase=.5):
    """Independent full oriented K construction followed by reciprocity.

    Deliberately uses loops over individual finite-port nodes, independently
    builds visibility via n dot (port-center)>a, and constructs K before
    coherent source reduction. Use small apertures or selected-bin crosses.
    """
    a,center,tx,rx,w,sw,freqs,c0,rho=_inputs(c)
    points,normals,area=sphere_rule(a,center,surface_order,phase)
    result=np.zeros((len(rx),len(freqs)),complex)
    for fi,f in enumerate(freqs):
        k=2*np.pi*f/c0; matrix=np.zeros((len(rx),len(tx)),complex)
        for first in range(0,len(points),node_chunk):
            last=min(first+node_chunk,len(points)); p=points[first:last]; n=normals[first:last]
            incoming=np.zeros((len(tx),len(p)),complex); outgoing=np.zeros_like(incoming)
            for e in range(len(tx)):
                for q,weight in enumerate(w):
                    displacement=p-tx[e,q]; distance=np.sqrt(np.sum(displacement**2,axis=1))
                    g=rho*np.exp(1j*k*distance)/(4*np.pi*distance)
                    visible=n@(tx[e,q]-center)>a
                    incoming[e]+=weight*g*visible
                    outward=np.sum(displacement*n,axis=1)/distance
                    outgoing[e]+=weight*g*(1j*k-1/distance)*outward
            matrix+=(2/rho)*(outgoing*area[None,first:last])@incoming.T
        result[:,fi]=.5*(matrix+matrix.T)@sw
    return result


def error_metrics(value,reference):
    delta=np.asarray(value)-reference; denom=np.linalg.norm(reference,axis=1)
    if np.any(denom==0): raise ValueError('Zero reference channel energy')
    channels=np.linalg.norm(delta,axis=1)/denom
    return {'global_relative_l2':float(np.linalg.norm(delta)/np.linalg.norm(reference)), 'max_channel_relative_l2':float(channels.max()),'per_channel_relative_l2':channels.tolist()}


def run(c,out,kind='full_wave',surface_order=32,extra_terms=0,cross=False):
    from rf_benchmark.contract import synthesize_scattered,contract_digest
    if Path(__file__).read_bytes()!=_SOURCE_BYTES: raise RuntimeError('Reference source changed since import')
    out=Path(out); out.mkdir(parents=True,exist_ok=False)
    (out/'source.py').write_bytes(_SOURCE_BYTES)
    start=time.perf_counter()
    h=(legendre_transfer(c,extra_terms) if cross else modal_transfer(c,extra_terms)) if kind=='full_wave' else (cap_s_cross(c,surface_order) if cross else smooth_s_transfer(c,surface_order))
    d=synthesize_scattered(h,c); elapsed=time.perf_counter()-start
    if Path(__file__).read_bytes()!=_SOURCE_BYTES: raise RuntimeError('Reference source changed during acquisition')
    np.savez(out/'response.npz',H_sc=h,D_sc=d,frequencies=c['frequencies_hz'],time=c['time_s'],frequencies_hz=c['frequencies_hz'],time_s=c['time_s'])
    receipt={'status':'completed','kind':kind,'case_sha256':contract_digest(c),'surface_order':surface_order,'extra_terms':extra_terms,'cross':cross,'seconds':elapsed,'source_sha256':_SOURCE_SHA256,'response_sha256':hashlib.sha256((out/'response.npz').read_bytes()).hexdigest(),'convergence':'not_checked'}
    (out/'result.json').write_text(json.dumps(receipt,indent=2)+'\n'); return receipt


def cap_s_cross(c,surface_order=16,frequency_block=8):
    """Oriented K integrated on source-aligned exact visible spherical caps.

    For each source node, n dot source/r > a/r analytically defines a cap.
    Polar Gauss nodes map to [a/r,1], with periodic azimuth about that source.
    This quadrature has no illumination mask and shares no grid with the
    global-axis direct reciprocal reference. K is averaged over finite source
    and receiver apertures, then symmetrized before coherent TX reduction.
    """
    a,center,tx,rx,w,sw,freqs,c0,rho=_inputs(c)
    if not np.array_equal(tx,rx): raise ValueError('Common apertures required')
    q,qw=leggauss(surface_order); phi=(np.arange(2*surface_order)+.37)*np.pi/surface_order
    rf=rx.reshape(-1,3); matrices=np.zeros((len(freqs),len(rx),len(tx)),complex)
    for source_element in range(len(tx)):
        for source_node,source_weight in zip(tx[source_element],w):
            axis=source_node-center; radius=np.linalg.norm(axis); axis=axis/radius
            helper=np.array([0.,1.,0.]) if abs(axis[1])<.9 else np.array([1.,0.,0.])
            e1=np.cross(axis,helper); e1/=np.linalg.norm(e1); e2=np.cross(axis,e1)
            lower=a/radius; t=lower+(q+1)*(1-lower)/2
            normal=(t[:,None,None]*axis+np.sqrt(1-t*t)[:,None,None]*(np.cos(phi)[None,:,None]*e1+np.sin(phi)[None,:,None]*e2)).reshape(-1,3)
            area=np.repeat(qw*(1-lower)/2,2*surface_order)*(np.pi/surface_order)*a*a
            points=center+a*normal; source_distance=np.linalg.norm(points-source_node,axis=1)
            delta=points[None,:,:]-rf[:,None,:]; distance=np.linalg.norm(delta,axis=-1)
            projection=np.einsum('pni,ni->pn',delta,normal)/distance
            for first in range(0,len(freqs),frequency_block):
                last=min(first+frequency_block,len(freqs)); k=2*np.pi*freqs[first:last]/c0
                receive=rho*np.exp(1j*distance[...,None]*k)/(4*np.pi*distance[...,None])
                receive*= (1j*k-1/distance[...,None])*projection[...,None]
                receive=np.einsum('eqnf,q->enf',receive.reshape(len(rx),len(w),len(points),len(k)),w)
                incoming=rho*np.exp(1j*source_distance[:,None]*k)/(4*np.pi*source_distance[:,None])
                integral=(2/rho)*source_weight*np.einsum('enf,nf,n->fe',receive,incoming,area)
                matrices[first:last,:,source_element]+=integral
    return np.einsum('fre,e->rf',.5*(matrices+matrices.transpose(0,2,1)),sw)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--contract',required=True); parser.add_argument('--out',required=True); parser.add_argument('--kind',choices=['full_wave','S'],default='full_wave'); parser.add_argument('--surface-order',type=int,default=32); parser.add_argument('--extra-terms',type=int,default=0); parser.add_argument('--cross',action='store_true')
    args=parser.parse_args(); print(json.dumps(run(json.loads(Path(args.contract).read_text()),args.out,args.kind,args.surface_order,args.extra_terms,args.cross)))
