"""Analytic endpoint derivatives of fixed-route layered Green fields."""
from dataclasses import dataclass
import numpy as np
from ._layered_facet_rays import trace_leg


def _owned(value):
    a=np.ascontiguousarray(value)
    return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)


def _frequencies(value):
    f=np.asarray(value,float)
    if f.ndim!=1 or not np.isfinite(f).all() or np.any(f<0):
        raise ValueError('Frequencies must be finite and nonnegative')
    return f


@dataclass(frozen=True)
class BoundaryRayBundle:
    base: object
    amplitude_gradient: np.ndarray
    loss_gradient: np.ndarray
    time_gradient: np.ndarray
    travel_hessian: np.ndarray

    def __getattr__(self,name):
        return getattr(self.base,name)

    def field(self,frequencies):
        return self.base.green(frequencies)

    def field_gradient(self,frequencies):
        f=_frequencies(frequencies)
        phase=np.exp((2j*np.pi*self.tau[...,None]-self.attenuation[...,None])*f)
        symbol=self.amplitude_gradient[...,None,:]+self.amplitude[...,None,None]*(
            2j*np.pi*f[None,None,:,None]*self.time_gradient[...,None,:]
            -f[None,None,:,None]*self.loss_gradient[...,None,:])
        return phase[...,None]*symbol

    def normal_derivative(self,normals,frequencies):
        f=_frequencies(frequencies)
        normal=np.broadcast_to(np.asarray(normals,float),self.time_gradient.shape)
        if not np.isfinite(normal).all():raise ValueError('Normals must be finite')
        da=np.sum(self.amplitude_gradient*normal,axis=-1)
        dt=np.sum(self.time_gradient*normal,axis=-1)
        dl=np.sum(self.loss_gradient*normal,axis=-1)
        phase=np.exp((2j*np.pi*self.tau[...,None]-self.attenuation[...,None])*f)
        return phase*(da[...,None]+self.amplitude[...,None]*(2j*np.pi*dt[...,None]-dl[...,None])*f)


def _interface_derivatives(p,incident,other):
    ci=np.sqrt(1-(incident.c*p)**2+0j)
    co=np.sqrt(1-(other.c*p)**2+0j)
    # Unsupported critical branches are evaluated at p=0 by the caller.
    di=-(incident.c**2)*p/ci;do=-(other.c**2)*p/co
    zi,zo=incident.rho*incident.c,other.rho*other.c
    denominator=zo*ci+zi*co;d_den=zo*di+zi*do
    numerator=zo*ci-zi*co;d_num=zo*di-zi*do
    reflection=numerator/denominator
    d_reflection=(d_num*denominator-numerator*d_den)/denominator**2
    transmission=2*zo*ci/denominator
    d_transmission=2*zo*(di*denominator-ci*d_den)/denominator**2
    return reflection,transmission,d_reflection,d_transmission


def trace_boundary_leg(medium,sources,points,events,**guards):
    """Differentiate one physical route without changing V1 RayBundle fields.

    time_gradient is the endpoint gradient of travel time (s/m). Invalid
    branches retain explicit base statuses; their derivative placeholders
    are finite zeros, never valid physical zero responses.
    """
    sources=np.asarray(sources,float);points=np.asarray(points,float);events=tuple(events)
    base=trace_leg(medium,sources,points,events,**guards)
    shape=base.tau.shape;normal=medium.normal;eye=np.eye(3)
    delta=points[None]-sources[:,None];distance=np.linalg.norm(delta,axis=-1)
    conversion=100/1e6*np.log(10)/20
    source_id=medium.layer_at(sources[0]);source_layer=medium.layer(source_id)
    if not events:
        direction=base.directions_end
        grad_a=-base.amplitude[...,None]*direction/distance[...,None]
        grad_l=source_layer.attenuation*conversion*direction
        grad_t=direction/source_layer.c
        hessian=(eye-direction[..., :,None]*direction[...,None,:])/(source_layer.c*distance[...,None,None])
    else:
        ids=[source_id];current=source_id
        for event in events:
            boundary=medium.boundary(event.ref)
            if event.kind=='transmit':
                current=boundary.below if current==boundary.above else boundary.above
            ids.append(current)
        layers=[medium.layer(label) for label in ids]
        speeds=np.array([layer.c for layer in layers])[:,None,None]
        depth=medium.depth(base.vertices)
        differences=np.diff(depth,axis=-1)
        heights=abs(differences).transpose(2,0,1)
        sigma=np.sign(differences[...,-1])
        horizontal=delta-np.sum(delta*normal,axis=-1)[...,None]*normal
        radius=np.linalg.norm(horizontal,axis=-1)
        axial=radius<=64*np.finfo(float).eps*np.maximum(distance,1e-30)
        radial=np.divide(horizontal,radius[...,None],out=np.zeros_like(horizontal),where=~axial[...,None])
        start=base.directions_start
        sine=np.linalg.norm(start-np.sum(start*normal,axis=-1)[...,None]*normal,axis=-1)
        p=np.where(base.valid & ~axial,sine/source_layer.c,0.)
        vertical=np.sqrt(np.maximum(speeds**-2-p[None]**2,np.finfo(float).tiny))
        b=np.sum(heights/vertical,axis=0)
        c=np.sum(heights/vertical**3,axis=0)
        d=np.sum(heights/vertical**5,axis=0)
        a=b+p*p*c
        db=p*c;da=3*p*c+3*p**3*d
        w=radial-(sigma*p/vertical[-1])[...,None]*normal
        grad_p=w/a[...,None]
        grad_t=p[...,None]*radial+(sigma*vertical[-1])[...,None]*normal
        horizontal_projector=eye-np.outer(normal,normal)
        transverse=horizontal_projector-radial[..., :,None]*radial[...,None,:]
        hessian=w[..., :,None]*w[...,None,:]/a[...,None,None]+transverse/b[...,None,None]
        a0=source_layer.rho/(4*np.pi*vertical[0]*np.sqrt(a*b))
        log_p=p/vertical[0]**2-.5*(da/a+db/b)
        height_term=-.5*sigma*(speeds[-1]**-2/(vertical[-1]**3*a)+1/(vertical[-1]*b))
        grad_log=log_p[...,None]*grad_p+height_term[...,None]*normal
        coefficient=np.ones(shape,complex);d_coefficient=np.zeros(shape,complex)
        current=source_id
        for event in events:
            boundary=medium.boundary(event.ref)
            if boundary.kind=='fluid':
                other_id=boundary.below if current==boundary.above else boundary.above
                r,t,dr,dt=_interface_derivatives(p,medium.layer(current),medium.layer(other_id))
                value,derivative=(r,dr) if event.kind=='reflect' else (t,dt)
                if event.kind=='transmit':current=other_id
            else:
                value=-1. if boundary.kind=='soft' else 1.;derivative=0.
            d_coefficient=d_coefficient*value+coefficient*derivative
            coefficient=coefficient*value
        grad_a=a0[...,None]*(coefficient[...,None]*grad_log+d_coefficient[...,None]*grad_p)
        attenuation=np.array([layer.attenuation for layer in layers])[:,None,None]
        loss_p=np.sum(attenuation*heights*p[None]/(speeds*vertical**3),axis=0)
        loss_height=sigma*attenuation[-1]/(speeds[-1]*vertical[-1])
        grad_l=conversion*(loss_p[...,None]*grad_p+loss_height[...,None]*normal)
    valid=base.valid[...,None]
    grad_a=np.where(valid,grad_a,0j)
    grad_l=np.where(valid,grad_l,0.)
    grad_t=np.where(valid,grad_t,0.)
    hessian=np.where(valid[...,None],hessian,0.)
    return BoundaryRayBundle(base,_owned(grad_a),_owned(grad_l),_owned(grad_t),_owned(hessian))