"""Finite V2 integration geometry and separately owned incident masks."""
from dataclasses import dataclass
import numpy as np
from ._layered_facet_integral import triangle_rule,aperture_rule,build_bvh
from ._facet_bvh import segments_blocked_cpu
from ._layered_facet_v2_geometry import compile_boundary
from ._layered_facet_v2_rays import trace_boundary_leg
from ._layered_facet_v2_kernels import EdgeFrame,fringe_edge



def surface_rule(target,policy):
    """Deterministic triangle parameterization, retaining physical orientation."""
    boundary=compile_boundary(target);triangles=np.array(target.triangles,copy=True)
    reference=boundary.patch_normals[0]
    for index,triangle in enumerate(triangles):
        order=np.lexsort((triangle[:,2],triangle[:,1],triangle[:,0]))
        ordered=triangle[order]
        original=np.cross(triangle[1]-triangle[0],triangle[2]-triangle[0])
        desired=reference if target.topology=='screen' else original
        if np.dot(np.cross(ordered[1]-ordered[0],ordered[2]-ordered[0]),desired)<0:
            ordered=ordered[[0,2,1]]
        triangles[index]=ordered
    points,normals,weights,facets=triangle_rule(triangles,policy.triangle_order,policy.triangle_subdivisions)
    if target.topology=='screen':
        points=np.concatenate((points,points));normals=np.concatenate((normals,-normals));weights=np.tile(weights,2)
    return points,normals,weights


def guards(policy):
    return dict(min_cos=policy.min_cos,critical_cos=policy.critical_cos,min_interface_distance=policy.min_interface_distance)


def segment_visibility(rays,triangles,tree,enabled=True):
    """Self-occlusion on the terminal incident segment only.

    Earlier interface-route segments belong to the unoccluded background.
    Masking their target crossings would mix target/interface feedback into
    the nominated single target interaction. The final segment still rejects
    illumination through another face of the same finite target.
    """
    active=rays.valid.copy()
    if enabled:
        rows,cols=np.nonzero(active)
        if len(rows):
            excluded=np.full((len(rows),2),-1,dtype=np.int64)
            blocked=segments_blocked_cpu(triangles,tree,rays.vertices[rows,cols,-2],rays.vertices[rows,cols,-1],excluded)
            active[rows[blocked],cols[blocked]]=False
    return active


def edge_partition(target,medium,ports,events,maximum_frequency,policy):
    """Count panels using small probes, before allocating integration arrays."""
    edges=compile_boundary(target).edges;panels=[]
    for index,(a,b) in enumerate(edges.ends):
        start,end=edges.vertices[a],edges.vertices[b];length=np.linalg.norm(end-start);tangent=edges.tangent[index]
        probes=start+np.array([.001,.5,.999])[:,None]*(end-start)
        slope=0.;curvature=0.
        for route in events:
            rays=trace_boundary_leg(medium,ports,probes,route,**guards(policy))
            if not rays.valid.all():raise ValueError('unsupported propagation in edge refinement: '+str(np.unique(rays.status)))
            slope=max(slope,float(np.max(abs(rays.time_gradient@tangent))))
            curvature=max(curvature,float(np.max(abs(np.einsum('i,...ij,j->...',tangent,rays.travel_hessian,tangent)))))
        phase=2*np.pi*maximum_frequency
        count=max(2**policy.edge_subdivisions,int(np.ceil(2*phase*length*slope/policy.edge_phase_step)),int(np.ceil(np.sqrt(2*phase*length*length*curvature/policy.edge_curvature_step))),1)
        if count>policy.max_edge_panels:raise ValueError('Edge refinement exceeds max_edge_panels; increase explicit policy')
        panels.append(count)
    return tuple(panels)


def edge_nodes(target,panels,order):
    edges=compile_boundary(target).edges;nodes,weights=np.polynomial.legendre.leggauss(order)
    points=[];length_weights=[];ids=[]
    for index,((a,b),count) in enumerate(zip(edges.ends,panels)):
        start,end=edges.vertices[a],edges.vertices[b];length=np.linalg.norm(end-start)
        fractions=(np.arange(count)[:,None]+(nodes[None,:]+1)/2)/count
        points.append(start+fractions.ravel()[:,None]*(end-start))
        length_weights.append(np.tile(weights,count)*length/(2*count));ids.extend([index]*(count*len(nodes)))
    return np.concatenate(points),np.concatenate(length_weights),np.asarray(ids)


@dataclass
class SurfaceLeg:
    tau: np.ndarray
    amplitude: np.ndarray
    attenuation: np.ndarray
    normal_amplitude: np.ndarray
    normal_delay: np.ndarray
    normal_loss: np.ndarray
    lit: np.ndarray
    aperture_weights: np.ndarray
    diagnostics: dict

    def fields(self,frequencies):
        phase=np.exp((2j*np.pi*self.tau[...,None]-self.attenuation[...,None])*frequencies)
        g=self.amplitude[...,None]*phase
        dg=phase*(self.normal_amplitude[...,None]+self.amplitude[...,None]*(2j*np.pi*self.normal_delay[...,None]-self.normal_loss[...,None])*frequencies)
        average=lambda a:np.einsum('a,eaqf->eqf',self.aperture_weights,a,optimize=True)
        # Expand each incident term before averaging. Never divide by G.
        return average(g),average(dg),average(g*self.lit[...,None]),average(dg*self.lit[...,None])


@dataclass
class EdgeLeg:
    tau: np.ndarray
    amplitude: np.ndarray
    attenuation: np.ndarray
    outward: np.ndarray
    lit: np.ndarray
    canonical_visible: np.ndarray
    diagnostics: dict

    def field(self,frequencies):
        return self.amplitude[...,None]*np.exp((2j*np.pi*self.tau[...,None]-self.attenuation[...,None])*frequencies)


def _counts(rays,lit,shape,visible,front):
    trace_shape=shape+lit.shape[2:]
    extra=(None,)*(lit.ndim-rays.valid.ndim)
    valid=rays.valid[(...,)+extra]
    return dict(valid_ray_count=rays.valid.reshape(shape).sum(axis=(1,2)),
                unsupported_ray_count=(~rays.valid).reshape(shape).sum(axis=(1,2)),
                occluded_ray_count=(rays.valid&~visible).reshape(shape).sum(axis=(1,2)),
                backfacing_trace_count=(valid&~front).reshape(trace_shape).sum(axis=tuple(range(1,len(trace_shape)))),
                illuminated_trace_count=lit.reshape(trace_shape).sum(axis=tuple(range(1,len(trace_shape)))))



def surface_leg(scene,target,points,normals,flat_ports,shape,events,weights,policy,convex_direct=False,front_override=None):
    rays=trace_boundary_leg(scene.medium,flat_ports,points,events,**guards(policy))
    if not rays.valid.all():raise ValueError('unsupported target propagation: '+str(np.unique(rays.status)))
    front=-np.sum(rays.directions_end*normals[None],axis=-1)>0
    if front_override is not None:front=np.broadcast_to(front_override,front.shape)
    if convex_direct and target.topology=='closed_convex':
        visible=front if policy.visibility else rays.valid
    else:
        tree=build_bvh(target.triangles)
        visible=segment_visibility(rays,target.triangles,tree,policy.visibility)
    lit=visible&front
    project=lambda a:np.sum(a*normals[None],axis=-1).reshape(shape)
    return SurfaceLeg(rays.tau.reshape(shape),rays.amplitude.reshape(shape),rays.attenuation.reshape(shape),project(rays.amplitude_gradient),project(rays.time_gradient),project(rays.loss_gradient),lit.reshape(shape),weights,_counts(rays,lit,shape,visible,front))


def edge_leg(scene,target,points,edge_ids,flat_ports,shape,events,policy,convex_direct=False,front_override=None):
    boundary=compile_boundary(target);edges=boundary.edges
    rays=trace_boundary_leg(scene.medium,flat_ports,points,events,**guards(policy))
    if not rays.valid.all():raise ValueError('unsupported edge propagation: '+str(np.unique(rays.status)))
    outward=-rays.directions_end
    normals=boundary.patch_normals[edges.adjacent[edge_ids]]
    front=np.einsum('sqc,qfc->sqf',outward,normals)>0
    if front_override is not None:front=np.broadcast_to(front_override,front.shape)
    if convex_direct and target.topology=='closed_convex':
        visible=np.any(front,axis=-1) if policy.visibility else rays.valid
    else:
        visible=segment_visibility(rays,target.triangles,build_bvh(target.triangles),policy.visibility)
    lit=visible[...,None]&front
    e0,e1=edges.basis[edge_ids,0],edges.basis[edge_ids,1]
    theta=np.arctan2(np.sum(outward*e1,axis=-1),np.sum(outward*e0,axis=-1))%(2*np.pi)
    canonical=visible&(theta>1e-13)&(theta<edges.sector[edge_ids]-1e-13)
    return EdgeLeg(rays.tau.reshape(shape),rays.amplitude.reshape(shape),rays.attenuation.reshape(shape),outward.reshape(shape+(3,)),lit.reshape(shape+(2,)),canonical.reshape(shape),_counts(rays,lit,shape,visible,front))


def surface_response(a,b,weights,rho,material):
    u,du,lu,ldu=a;v,dv,lv,ldv=b;rows=[]
    # Keep each TX reduction identical across initial acquisition and resume.
    for index in range(len(u)):
        if material=='soft':
            row=-(np.einsum('qf,rqf,q->rf',ldu[index],v,weights,optimize=True)+np.einsum('qf,rqf,q->rf',u[index],ldv,weights,optimize=True))/rho
        else:
            row=(np.einsum('qf,rqf,q->rf',lu[index],dv,weights,optimize=True)+np.einsum('qf,rqf,q->rf',du[index],lv,weights,optimize=True))/rho
        rows.append(row)
    return np.stack(rows)


def surface_response_batched(a,b,weights,rho,material):
    """Bilinear KA contractions grouped by frequency for spatial streaming."""
    if material=='soft':
        left0,left1,right0,right1,sign=a[3],a[0],b[0],b[3],-1.
    else:
        left0,left1,right0,right1,sign=a[2],a[1],b[1],b[2],1.
    weighted=lambda value:(value*weights[None,:,None]).transpose(2,0,1)
    first=np.matmul(weighted(left0),right0.transpose(2,1,0))
    second=np.matmul(weighted(left1),right1.transpose(2,1,0))
    return (sign/rho*(first+second)).transpose(1,2,0)



def edge_coefficients(a,b,batch,features,edge_ids,rho,material):
    """One bounded TX block of frequency-independent aperture-pair density."""
    na=a.amplitude.shape[1]
    frame=EdgeFrame(features.sector[edge_ids],features.tangent[edge_ids],features.basis[edge_ids])
    values=np.empty((na,na,len(batch),len(b.amplitude),len(edge_ids)),float)
    for ia in range(na):
        for ib in range(na):
            s=a.outward[list(batch),ia,None,:,:];r=b.outward[None,:,ib,:,:]
            cu=a.lit[list(batch),ia,None,:,:];cv=b.lit[None,:,ib,:,:]
            canonical=a.canonical_visible[list(batch),ia,None,:]&b.canonical_visible[None,:,ib,:]
            values[ia,ib]=fringe_edge(s,r,frame,cu,cv,rho,material,canonical)
    return values


def edge_response(a,b,batch,frequencies,weights,features,edge_ids,aperture_weights,rho,material,pair_cache=None):
    """Coherent aperture sum with bounded receiver-aperture intermediates."""
    ga,gb=a.field(frequencies),b.field(frequencies)
    response=np.zeros((len(batch),len(gb),len(frequencies)),complex)
    frame=EdgeFrame(features.sector[edge_ids],features.tangent[edge_ids],features.basis[edge_ids])
    for ib,wb in enumerate(aperture_weights):
        if pair_cache is None:
            rows=[]
            for ia in range(len(aperture_weights)):
                s=a.outward[list(batch),ia,None,:,:];r=b.outward[None,:,ib,:,:]
                cu=a.lit[list(batch),ia,None,:,:];cv=b.lit[None,:,ib,:,:]
                canonical=a.canonical_visible[list(batch),ia,None,:]&b.canonical_visible[None,:,ib,:]
                rows.append(fringe_edge(s,r,frame,cu,cv,rho,material,canonical))
            coefficient=np.stack(rows)
        else:coefficient=pair_cache[:,ib]
        # A single C contraction expands the source aperture. Do not reduce or
        # approximate the direction-dependent physical edge density.
        partial=np.einsum('abrq,baqf,a->brqf',coefficient,ga[list(batch)],aperture_weights,optimize=False)
        for index in range(len(batch)):
            response[index]+=wb*np.einsum('rqf,rqf,q->rf',partial[index],gb[:,ib],weights,optimize=True)
    return response


def stationary_edge_diagnostics(scene,target,tx_events,reverse_rx_events,frequency,policy):
    """Center-port stationary points from nine actual layered-delay probes.

    Interpolated bracket and Hessian diagnostics do not replace the finite
    integral. Fresnel halfwidth uses phase increment pi: sqrt(1/(f*tau''));
    NaN denotes a nonstationary finite segment, never a physical RF response.
    """
    edges=compile_boundary(target).edges;result={}
    for index,(a,b) in enumerate(edges.ends):
        start,end=edges.vertices[a],edges.vertices[b];length=np.linalg.norm(end-start);tangent=edges.tangent[index]
        distances=np.linspace(0,length,9);points=start+distances[:,None]*tangent
        bundles=[trace_boundary_leg(scene.medium,scene.ports.centers,points,events,**guards(policy)) for events in (tx_events,reverse_rx_events)]
        if any(not rays.valid.all() for rays in bundles):raise ValueError('unsupported edge diagnostic propagation')
        slopes=[rays.time_gradient@tangent for rays in bundles]
        curves=[np.einsum('i,...ij,j->...',tangent,rays.travel_hessian,tangent) for rays in bundles]
        slope=slopes[0][:,None,:]+slopes[1][None,:,:]
        curve=curves[0][:,None,:]+curves[1][None,:,:]
        has=(slope[:,:,0]<=0)&(slope[:,:,-1]>=0)
        low=np.clip(np.sum(slope<0,axis=-1)-1,0,7);high=low+1
        take=lambda array,indices:np.take_along_axis(array,indices[...,None],axis=-1)[...,0]
        left,right=take(slope,low),take(slope,high)
        fraction=np.divide(-left,right-left,out=np.zeros_like(left),where=right!=left)
        root=distances[low]+fraction*(length/8)
        curvature=take(curve,low)*(1-fraction)+take(curve,high)*fraction
        width=np.sqrt(np.divide(1.,frequency*curvature,out=np.full_like(curvature,np.nan),where=curvature>0))
        result[edges.ids[index]]=dict(has_stationary_point=has,stationary_distance_m=np.where(has,root,np.nan),
            nearest_endpoint_m=np.where(has,np.minimum(root,length-root),np.nan),fresnel_halfwidth_m=np.where(has,width,np.nan))
    return result
