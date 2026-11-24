"""Independent source-aligned cap integral via analytic azimuth integration.

Funk-Hecke identity integrates azimuth exactly. The remaining 1D polar
integral uses Gauss-Legendre nodes on each source's exact visible cap.
This shares no surface grid, mask or facet evaluator with the direct S path.
"""
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import sph_harm_y,spherical_jn,eval_legendre
from .reference import _inputs,_h,_order


def cap_harmonic_transfer(c,polar_order=16,extra_terms=0):
    a,center,tx,rx,w,sw,freqs,c0,rho=_inputs(c)
    tf=(tx-center).reshape(-1,3); rf=(rx-center).reshape(-1,3)
    tr=np.linalg.norm(tf,axis=1); rr=np.linalg.norm(rf,axis=1)
    if min(tr.min(),rr.min())<=a: raise ValueError('Exterior ports required')
    theta=np.arccos(tf[:,2]/tr); phi=np.arctan2(tf[:,1],tf[:,0])
    rtheta=np.arccos(rf[:,2]/rr); rphi=np.arctan2(rf[:,1],rf[:,0])
    q,qw=leggauss(polar_order); lower=a/tr
    t=lower[:,None]+(q[None,:]+1)*(1-lower[:,None])/2
    weights=qw[None,:]*(1-lower[:,None])/2
    distance=np.sqrt(a*a+tr[:,None]**2-2*a*tr[:,None]*t)
    ks=2*np.pi*freqs/c0
    matrices=np.zeros((len(freqs),len(rx),len(tx)),complex)
    for n in range(max(_order(k,a,extra_terms) for k in ks)+1):
        m=np.arange(-n,n+1)
        ty=sph_harm_y(n,m[:,None],theta[None,:],phi[None,:])
        ry=ty if np.array_equal(tf,rf) else sph_harm_y(n,m[:,None],rtheta[None,:],rphi[None,:])
        p=eval_legendre(n,t)
        for fi,k in enumerate(ks):
            if n>_order(k,a,extra_terms): continue
            integral=np.sum(weights*np.exp(1j*k*distance)/distance*p,axis=1)
            source=(ty*integral[None,:]).reshape(len(m),len(tx),len(w))@w
            receive=(ry.conj()*_h(n,k*rr)[None,:]).reshape(len(m),len(rx),len(w))@w
            matrices[fi]+=1j*rho*k*k*a*a*spherical_jn(n,k*a,True)*(receive.T@source)
    return np.einsum('fre,e->rf',.5*(matrices+matrices.transpose(0,2,1)),sw)
