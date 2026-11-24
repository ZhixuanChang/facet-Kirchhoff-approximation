"""Reciprocal scalar KA and same-baseline canonical edge-source matching."""
from dataclasses import dataclass
import numpy as np


def _own(a):
    a=np.ascontiguousarray(a,dtype=float)
    return np.frombuffer(a.tobytes(),dtype=float).reshape(a.shape)


@dataclass(frozen=True)
class EdgeFrame:
    sector: object
    tangent: object
    basis: object

    def __post_init__(self):
        sector=np.asarray(self.sector,float);t=np.asarray(self.tangent,float);b=np.asarray(self.basis,float)
        if np.any(~np.isfinite(sector)) or np.any((sector<=np.pi)|(sector>2*np.pi+1e-12)):
            raise ValueError('Canonical fluid sector must be convex or a half-plane screen')
        if t.shape[-1:]!=(3,) or b.shape[-2:]!=(2,3) or not np.isfinite(t).all() or not np.isfinite(b).all():
            raise ValueError('Invalid physical edge frame')
        if not np.allclose(np.linalg.norm(t,axis=-1),1.,atol=1e-12,rtol=0.) or not np.allclose(np.linalg.norm(b,axis=-1),1.,atol=1e-12,rtol=0.):
            raise ValueError('Edge frame must be orthonormal')
        if not np.allclose(np.cross(t,b[...,0,:]),b[...,1,:],atol=1e-12,rtol=0.):
            raise ValueError('Edge frame orientation is inconsistent')
        object.__setattr__(self,'sector',float(sector) if sector.ndim==0 else _own(sector))
        object.__setattr__(self,'tangent',_own(t));object.__setattr__(self,'basis',_own(b))


def _material(rho,material):
    if not np.isfinite(rho) or rho<=0 or material not in ('soft','rigid'):
        raise ValueError('Positive target density and scalar boundary material required')
    return -1. if material=='soft' else 1.


def ka_surface(u,du,v,dv,chi_u,chi_v,rho,material):
    """Bilinear reciprocal KA before coherent aperture averaging."""
    _material(rho,material)
    if material=='soft':return -(chi_u*v*du+chi_v*u*dv)/rho
    return (chi_u*u*dv+chi_v*v*du)/rho


def _angular(s,r,feature):
    s,r=np.asarray(s,float),np.asarray(r,float)
    if s.shape[-1:]!=(3,) or r.shape[-1:]!=(3,) or not np.isfinite(s).all() or not np.isfinite(r).all():
        raise ValueError('Edge directions must be finite vectors')
    ns,nr=np.linalg.norm(s,axis=-1),np.linalg.norm(r,axis=-1)
    if not np.allclose(ns,1.,atol=1e-12,rtol=0.) or not np.allclose(nr,1.,atol=1e-12,rtol=0.):
        raise ValueError('Edge directions must have unit length')
    s=s/ns[...,None];r=r/nr[...,None]
    e0,e1=feature.basis[...,0,:],feature.basis[...,1,:]
    cs=np.sum(s*feature.tangent,axis=-1);cr=np.sum(r*feature.tangent,axis=-1)
    ss=np.linalg.norm(s-cs[...,None]*feature.tangent,axis=-1)
    sr=np.linalg.norm(r-cr[...,None]*feature.tangent,axis=-1)
    if np.any(ss<=1e-12) or np.any(sr<=1e-12):raise ValueError('Unsupported along-edge grazing')
    theta_s=np.arctan2(np.sum(s*e1,axis=-1),np.sum(s*e0,axis=-1))%(2*np.pi)
    theta_r=np.arctan2(np.sum(r*e1,axis=-1),np.sum(r*e0,axis=-1))%(2*np.pi)
    # This exact identity avoids loss of eta near the Keller cone.
    denominator=np.sqrt(2*ss*sr*(1+cs*cr+ss*sr))
    eta=2*np.arcsinh(abs(cs+cr)/denominator)
    total=theta_s+theta_r;difference=theta_s-theta_r
    delta=(np.pi+total-2*np.asarray(feature.sector),np.pi+difference,
           np.pi-difference,np.pi-total)
    return theta_s,theta_r,eta,delta


def _visibility(visible,theta_s,theta_r,sector):
    visible=np.broadcast_to(np.asarray(visible,bool),np.broadcast_shapes(np.shape(theta_s),np.shape(theta_r),np.shape(sector)))
    inside=(theta_s>1e-13)&(theta_s<sector-1e-13)&(theta_r>1e-13)&(theta_r<sector-1e-13)
    if np.any(visible&~inside):raise ValueError('Direction outside the local canonical fluid sector')
    return visible


def _weighted_f(weight,nu,delta,eta):
    weight,nu,delta,eta=np.broadcast_arrays(weight,nu,delta,eta)
    active=weight!=0
    reduced=(nu*delta+np.pi)%(2*np.pi)-np.pi
    denominator=2*(np.sinh(nu*eta/2)**2+np.sin(reduced/2)**2)
    if np.any(active&(denominator==0)):
        raise ValueError('Unmatched canonical pole; use a jointly matched fringe limit')
    value=np.divide(nu*np.sin(reduced),denominator,out=np.zeros_like(denominator),where=active&(denominator>0))
    return weight*value


def _paired(canonical_weight,overlap_weight,nu,delta,eta):
    """Return c*f_nu+d*f_1 with exact common-pole cancellation."""
    c,d,nu,delta,eta=np.broadcast_arrays(canonical_weight,overlap_weight,nu,delta,eta)
    small=np.hypot(delta,eta)<.05
    z=delta+1j*eta
    difference=np.real(-(nu**2-1)*z/6-(nu**4-1)*z**3/360
        -(nu**6-1)*z**5/15120-(nu**8-1)*z**7/604800)
    # Hide only the unused algebraic branch, never an unmatched physical pole.
    direct=_weighted_f(np.where(small,0.,c),nu,delta,eta)+_weighted_f(np.where(small,0.,d),1.,delta,eta)
    stable=c*difference+_weighted_f(np.where(small,c+d,0.),1.,delta,eta)
    return np.where(small,stable,direct)


def canonical_edge(s,r,feature,rho,material):
    """Corrected Hewett-Morris 3D scalar edge-source density (m^3/kg)."""
    _material(rho,material)
    ts,tr,eta,delta=_angular(s,r,feature)
    _visibility(True,ts,tr,feature.sector)
    nu=np.pi/np.asarray(feature.sector)
    signs=(-1.,1.,1.,-1.) if material=='soft' else (1.,1.,1.,1.)
    return -sum(_weighted_f(sign,nu,angle,eta) for sign,angle in zip(signs,delta))/rho


def _overlap_weights(chi_u,chi_v,rho,material):
    reflection=_material(rho,material)
    cu,cv=np.asarray(chi_u,float),np.asarray(chi_v,float)
    if cu.shape[-1:]!=(2,) or cv.shape[-1:]!=(2,) or not np.isfinite(cu).all() or not np.isfinite(cv).all():
        raise ValueError('Two adjacent oriented face illumination weights required')
    if np.any((cu<0)|(cu>1)) or np.any((cv<0)|(cv>1)):
        raise ValueError('Illumination weights must be in [0,1]')
    a=(cv-cu)/2;b=-reflection*(cu+cv)/2
    return a[...,0]-a[...,1],b[...,0],b[...,1]


def ka_overlap(s,r,feature,chi_u,chi_v,rho,material):
    """Exact spherical-Green planar boundary overlap of the chosen KA."""
    _,_,eta,delta=_angular(s,r,feature)
    a,b0,b1=_overlap_weights(chi_u,chi_v,rho,material)
    # Select the physical direct-shadow pole without independent angle wrapping.
    choose2=abs(delta[1])<=abs(delta[2])
    direct=_weighted_f(np.where(choose2,a,0.),1.,delta[1],eta)
    direct+=_weighted_f(np.where(choose2,0.,-a),1.,delta[2],eta)
    return (direct+_weighted_f(b0,1.,delta[3],eta)+_weighted_f(b1,1.,delta[0],eta))/rho


def fringe_edge(s,r,feature,chi_u,chi_v,rho,material,canonical_visible=True):
    """Canonical visible edge minus the same surface overlap, paired at poles."""
    ts,tr,eta,delta=_angular(s,r,feature)
    visible=_visibility(canonical_visible,ts,tr,feature.sector).astype(float)
    a,b0,b1=_overlap_weights(chi_u,chi_v,rho,material)
    signs=(-1.,1.,1.,-1.) if material=='soft' else (1.,1.,1.,1.)
    c=[-visible*sign for sign in signs];nu=np.pi/np.asarray(feature.sector)
    choose2=abs(delta[1])<=abs(delta[2])
    return (_paired(c[0],-b1,nu,delta[0],eta)
        +_paired(c[1],np.where(choose2,-a,0.),nu,delta[1],eta)
        +_paired(c[2],np.where(choose2,0.,a),nu,delta[2],eta)
        +_paired(c[3],-b0,nu,delta[3],eta))/rho