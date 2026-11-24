"""Bounded CPU scalar KA/fringe FMC, separately versioned from V1."""
from dataclasses import dataclass,replace
import time
import numpy as np
from ._layered_facet_plan import Record,Policy,StructureCache
from ._layered_facet_rays import trace_leg
from ._layered_facet_integral import triangle_rule,aperture_rule
from ._layered_facet_v2_geometry import BoundaryScene,compile_boundary
from ._layered_facet_v2_integral import (guards,surface_rule,edge_partition,edge_nodes,surface_leg,edge_leg,surface_response,edge_response,edge_coefficients,stationary_edge_diagnostics)


@dataclass(frozen=True)
class V2Policy(Policy):
    temporal_spreading_order: int=12
    cache_edge_pairs: bool=True
    edge_order: int=8
    edge_subdivisions: int=0
    edge_phase_step: float=4.
    edge_curvature_step: float=1.
    max_edge_panels: int=4096
    integration_chunk_size: int=0
    surface_max_edge: float=0.
    max_surface_panels: int=1000000

    def __post_init__(self):
        super().__post_init__()
        value=self.temporal_spreading_order
        if isinstance(value,bool) or not isinstance(value,int) or (value!=0 and (value<8 or value>20 or value%2)):raise ValueError('temporal_spreading_order must be0 or even in[8,20]')
        if not isinstance(self.cache_edge_pairs,bool):raise ValueError('cache_edge_pairs must be boolean')
        for name,low,high in [('edge_order',2,64),('edge_subdivisions',0,12),('max_edge_panels',1,65536)]:
            value=getattr(self,name)
            if isinstance(value,bool) or not isinstance(value,int) or not low<=value<=high:raise ValueError('Invalid '+name)
        for name in ('edge_phase_step','edge_curvature_step'):
            if not np.isfinite(getattr(self,name)) or getattr(self,name)<=0:raise ValueError('Invalid '+name)
        if isinstance(self.integration_chunk_size,bool) or not isinstance(self.integration_chunk_size,int) or self.integration_chunk_size<0:
            raise ValueError('integration_chunk_size must be a nonnegative integer')
        if self.integration_chunk_size and self.integration_chunk_size<max(self.triangle_order**2,self.edge_order):
            raise ValueError('integration_chunk_size must hold one complete quadrature panel')
        if not np.isfinite(self.surface_max_edge) or self.surface_max_edge<0:
            raise ValueError('surface_max_edge must be finite and nonnegative')
        if self.surface_max_edge and not self.integration_chunk_size:
            raise ValueError('surface_max_edge requires streamed integration')
        if isinstance(self.max_surface_panels,bool) or not isinstance(self.max_surface_panels,int) or self.max_surface_panels<1:
            raise ValueError('max_surface_panels must be a positive integer')
        if self.integration_chunk_size and self.temporal_spreading_order:
            raise ValueError('Streamed integration requires temporal_spreading_order=0')


@dataclass(frozen=True)
class FiringV2:
    tx: int
    time: np.ndarray
    rf: np.ndarray
    spectrum: np.ndarray
    component_rf: np.ndarray|None
    mechanism_rf: np.ndarray|None
    metadata: dict


def _requested(scene):
    requested=set()
    for path in scene.paths:
        tx,target,rx=path.split()
        if target is not None:requested.update(((target,tx),(target,tuple(reversed(rx)))))
    return requested


def _estimate(scene,record,policy,node_counts,active_count,direct_response=False):
    ne=len(scene.ports.centers);na=int(np.prod(policy.aperture_order));nt=record.nfft*policy.frequency_oversample
    batch=min(ne,policy.tx_block);paths=len(scene.paths);requested=_requested(scene)
    pairs=sum(ne*na*sum(node_counts.get(target,(0,0))) for target,_ in requested)
    largest=max((ne*na*sum(node_counts.get(target,(0,0))) for target,_ in requested),default=0)
    edge_pairs=batch*ne*na*na*sum(node_counts.get(p.split()[1],(0,0))[1] for p in scene.paths if p.split()[1] is not None)*8 if policy.cache_edge_pairs else 0
    # Retained scalar/derivative caches, tracer scratch (vertices + derivatives),
    # per-leg frequency fields, edge pair kernels and all FFT/component outputs.
    fast=not direct_response and bool(policy.temporal_spreading_order) and all(layer.attenuation==0 for layer in scene.medium.layers)
    frequencies=0 if fast else pairs*policy.frequency_block*8*16
    maximum_nodes=max((max(v) for v in node_counts.values()),default=0)
    spreading_pairs=min(4,batch)*min(4,ne)*na*na*maximum_nodes*128 if fast else 0
    # Ray and endpoint derivative tensors retain an axis per route segment.
    # Predict surface nodes even in the first preflight, before edge probes.
    targets={target.id:target for target in scene.targets}
    trace_scratch=0
    for target,events in requested:
        surface=len(compile_boundary(targets[target]).triangles)*4**policy.triangle_subdivisions*policy.triangle_order**2
        nodes=max(surface,*node_counts.get(target,(0,0)),3)
        ray_pairs=max(ne*na*nodes,9*ne)
        trace_scratch=max(trace_scratch,ray_pairs*(len(events)+2)*256)
    for path in scene.paths:
        events,target,_=path.split()
        if target is None:
            trace_scratch=max(trace_scratch,batch*ne*na*na*(len(events)+2)*256)
    edge=max((node_counts.get(target,(0,0))[1] for target,_ in requested),default=0)
    kernel=batch*ne*edge*1024
    diagnostics=ne*ne*sum(len(compile_boundary(t).edges.ends) for t in scene.targets)*max(1,paths)*80
    structure=batch*na*ne*na
    spreading_scratch=2*min(4,batch)*min(4,ne)*8*nt*16 if policy.temporal_spreading_order else 0
    return int(trace_scratch+spreading_pairs+spreading_scratch+edge_pairs+diagnostics+nt*80+pairs*160+largest*768+frequencies+kernel+
               structure*(768+32*policy.frequency_block)*max(1,paths)+
               3*paths*batch*ne*active_count*16+min(4,batch)*(3*paths+paths+8)*ne*nt*16)


def estimate_layered_v2_workspace(scene,record,policy=None):
    """Use only frequency/aperture arrays and three probe nodes per edge."""
    policy=V2Policy() if policy is None else policy
    if policy.integration_chunk_size:
        from ._layered_facet_v2_streaming import estimate_workspace
        return estimate_workspace(scene,record,policy)
    minimum=_estimate(scene,record,policy,{},1)
    if minimum>policy.workspace_mb*1024**2:return minimum
    internal=replace(record,nfft=record.nfft*policy.frequency_oversample)
    active=np.flatnonzero(abs(internal.pulse_spectrum())>=policy.spectral_threshold)
    ports,_=aperture_rule(scene.ports,policy.aperture_order);flat=ports.reshape(-1,3)
    requested=_requested(scene);counts={}
    for target in scene.targets:
        routes=[events for label,events in requested if label==target.id]
        if not routes:continue
        panels=edge_partition(target,scene.medium,flat,routes,float(internal.frequencies[active].max()),policy)
        counts[target.id]=(len(compile_boundary(target).triangles)*4**policy.triangle_subdivisions*policy.triangle_order**2,sum(panels)*policy.edge_order)
    return _estimate(scene,record,policy,counts,len(active))


class V2Plan:
    def __init__(self,scene,record,policy):
        if policy.integration_chunk_size:
            from ._layered_facet_v2_streaming import initialize
            initialize(self,scene,record,policy)
            return
        if not isinstance(scene,BoundaryScene):raise ValueError('V2 requires BoundaryScene')
        self.scene,self.record,self.policy=scene,record,policy;self.closed=False
        started=time.perf_counter();self.ne=len(scene.ports.centers);self.na=int(np.prod(policy.aperture_order))
        self.transform_nfft=record.nfft*policy.frequency_oversample
        minimum=_estimate(scene,record,policy,{},1)
        if minimum>policy.workspace_mb*1024**2:raise MemoryError('V2 workspace budget insufficient before quadrature allocation')
        internal=replace(record,nfft=self.transform_nfft);pulse=internal.pulse_spectrum()
        self.active=np.flatnonzero(abs(pulse)>=policy.spectral_threshold)
        self.pulse=pulse[self.active];self.frequencies=internal.frequencies[self.active]
        self.auxiliary_factor=2**int(np.ceil(np.log2(max(2.,float(self.frequencies.max())/(.08*record.fs)))))
        self.aperture_points,self.aperture_weights=aperture_rule(scene.ports,policy.aperture_order)
        flat=self.aperture_points.reshape(-1,3);requested=_requested(scene);selected={key[0] for key in requested}
        self.targets={};self.surface_legs={};self.edge_legs={};counts={};edge_data={}
        # Small ray probes determine counts, before the large caches or FFT arrays.
        for target in scene.targets:
            if target.id not in selected:continue
            routes=[events for label,events in requested if label==target.id]
            edge_data[target.id]=edge_partition(target,scene.medium,flat,routes,float(self.frequencies.max()),policy)
            counts[target.id]=(len(compile_boundary(target).triangles)*4**policy.triangle_subdivisions*policy.triangle_order**2,sum(edge_data[target.id])*policy.edge_order)
        self._node_counts=counts
        self.estimated_bytes=_estimate(scene,record,policy,counts,len(self.active))
        if self.estimated_bytes>policy.workspace_mb*1024**2:raise MemoryError(f'V2 plan needs approximately {self.estimated_bytes/1024**2:.1f} MiB; budget {policy.workspace_mb:.1f} MiB')
        for target in scene.targets:
            if target.id not in selected:continue
            boundary=compile_boundary(target)
            points,normals,weights=surface_rule(target,policy)
            panels=edge_data[target.id]
            ep,ew,ei=edge_nodes(target,panels,policy.edge_order)
            self.targets[target.id]=dict(target=target,boundary=boundary,points=points,normals=normals,weights=weights,edge_points=ep,edge_weights=ew,edge_ids=ei,edge_panels=panels)
        maximum=0.;minimum=np.inf
        for target_id,events in sorted(requested,key=lambda x:(x[0],repr(x[1]))):
            item=self.targets[target_id];target=item['target'];points=item['points']
            shape=(self.ne,self.na,len(points))
            leg=surface_leg(scene,target,points,item['normals'],flat,shape,events,self.aperture_weights,policy)
            edge=edge_leg(scene,target,item['edge_points'],item['edge_ids'],flat,(self.ne,self.na,len(item['edge_points'])),events,policy)
            self.surface_legs[target_id,events]=leg;self.edge_legs[target_id,events]=edge
        for path in scene.paths:
            tx,target,rx=path.split()
            if target is not None:
                for legs in (self.surface_legs,self.edge_legs):
                    a,b=legs[target,tx],legs[target,tuple(reversed(rx))]
                    maximum=max(maximum,float(a.tau.max()+b.tau.max()));minimum=min(minimum,float(a.tau.min()+b.tau.min()))
            else:
                for start in range(0,len(flat),32):
                    rays=trace_leg(scene.medium,flat[start:start+32],flat,tx,**guards(policy))
                    if not rays.valid.all():raise ValueError('unsupported background propagation: '+str(np.unique(rays.status)))
                    maximum=max(maximum,float(rays.tau.max()));minimum=min(minimum,float(rays.tau.min()))
        if record.t0>minimum+1e-12 or record.t0+record.nfft/record.fs<=maximum+2*record.pulse_center:raise ValueError('record truncates V2 propagation or pulse support')
        self.edge_diagnostics={}
        for path in scene.paths:
            tx,target_id,rx=path.split()
            if target_id is not None:
                self.edge_diagnostics[path.id]=stationary_edge_diagnostics(scene,self.targets[target_id]['target'],tx,tuple(reversed(rx)),record.fc,policy)
        self.metadata=dict(model='layered_facet_ka_fringe_v2',units='kg/m^4',source_convention='scalar_green_unit_source',
            green_source='div(rho^-1 grad G)+omega^2/(rho*c^2)G=-delta',time_convention='exp(-i*omega*t); numpy spectra conjugate propagation',
            temporal_backend='lossless periodic delay spreading' if policy.temporal_spreading_order and all(layer.attenuation==0 for layer in scene.medium.layers) else 'direct frequency sum',
            temporal_spreading_order=policy.temporal_spreading_order,auxiliary_sampling_factor=self.auxiliary_factor,
            path_ids=scene.path_ids,mechanism_labels=('background','surface','fringe'),pulse_center=record.pulse_center,max_delay=maximum,
            estimated_workspace_bytes=self.estimated_bytes,transform_nfft=self.transform_nfft,record_samples=record.nfft,
            frequency_spacing_hz=record.fs/self.transform_nfft,spectral_threshold=policy.spectral_threshold,
            edge_panels={key:value['edge_panels'] for key,value in self.targets.items()},
            approximation='local first-order KA plus matched scalar edge; finite ends and layered substitution approximate; no vertex or intertarget coupling',
            edge_diagnostic_definition='center ports; nine layered-delay probes with linearly interpolated root/Hessian; Fresnel phase increment pi; NaN means no stationary point',
            background_unoccluded=True,preparation_seconds=time.perf_counter()-started)

    def __enter__(self):
        if self.closed:raise RuntimeError('Plan is closed')
        return self

    def __exit__(self,*args):self.close()

    def close(self):
        self.closed=True;self.surface_legs.clear();self.edge_legs.clear();self.targets.clear();self.edge_diagnostics.clear()

    def response_block(self,frequencies,tx_indices):
        """Unexcited exp(-i omega t) mechanism response for one bounded block."""
        if self.policy.integration_chunk_size:
            from ._layered_facet_v2_streaming import response_block
            return response_block(self,frequencies,tx_indices)
        if self.closed:raise RuntimeError('Plan is closed')
        f=np.asarray(frequencies,float);batch=tuple(tx_indices)
        if f.ndim!=1 or not len(f) or len(f)>self.policy.frequency_block or not np.isfinite(f).all() or np.any(f<0) or np.any(f>self.frequencies.max()):
            raise ValueError('Frequencies exceed prepared bounded block or refined edge band')
        if not batch or len(batch)>self.policy.tx_block or len(set(batch))!=len(batch) or any(isinstance(i,bool) or not isinstance(i,(int,np.integer)) or not 0<=i<self.ne for i in batch):
            raise ValueError('TX indices exceed prepared bounded block')
        # Exact frequency calls have their own peak even on a spreading plan.
        direct_policy=replace(self.policy,frequency_block=len(f),tx_block=len(batch))
        required=_estimate(self.scene,self.record,direct_policy,self._node_counts,len(f),direct_response=True)
        if max(required,self.estimated_bytes)>self.policy.workspace_mb*1024**2:
            raise MemoryError(f'V2 response block needs approximately {required/1024**2:.1f} MiB; reduce frequency block or increase budget')
        response=np.zeros((3,len(self.scene.paths),len(batch),self.ne,len(f)),complex)
        fields={key:leg.fields(f) for key,leg in self.surface_legs.items()}
        for j,path in enumerate(self.scene.paths):
            tx,target_id,rx=path.split()
            if target_id is None:
                rays=trace_leg(self.scene.medium,self.aperture_points[list(batch)].reshape(-1,3),self.aperture_points.reshape(-1,3),tx,**guards(self.policy))
                if not rays.valid.all():raise ValueError('unsupported background propagation')
                values=rays.green(f).reshape(len(batch),self.na,self.ne,self.na,len(f))
                response[0,j]=np.stack([np.einsum('a,d,ardf->rf',self.aperture_weights,self.aperture_weights,row,optimize=True) for row in values])
            else:
                item=self.targets[target_id];target=item['target'];rho=self.scene.medium.layer(target.layer).rho
                keya,keyb=(target_id,tx),(target_id,tuple(reversed(rx)))
                response[1,j]=surface_response(tuple(x[list(batch)] for x in fields[keya]),fields[keyb],item['weights'],rho,target.material)
                response[2,j]=edge_response(self.edge_legs[keya],self.edge_legs[keyb],batch,f,item['edge_weights'],item['boundary'].edges,item['edge_ids'],self.aperture_weights,rho,target.material)
        return response

    def iter_fmc(self,tx_indices,return_components=True,return_mechanisms=True):
        if self.closed:raise RuntimeError('Plan is closed')
        if self.policy.integration_chunk_size:
            from ._layered_facet_v2_streaming import iter_fmc
            yield from iter_fmc(self,tx_indices,return_components,return_mechanisms)
            return
        if self.policy.temporal_spreading_order and all(layer.attenuation==0 for layer in self.scene.medium.layers):
            from ._layered_facet_v2_spreading import iter_spread_fmc
            yield from iter_spread_fmc(self,tx_indices,return_components,return_mechanisms)
        else:
            yield from self._iter_spectral_fmc(tx_indices,return_components,return_mechanisms)

    def _iter_spectral_fmc(self,tx_indices,return_components=True,return_mechanisms=True):
        if self.closed:raise RuntimeError('Plan is closed')
        indices=tuple(tx_indices)
        if not indices or len(set(indices))!=len(indices) or any(isinstance(i,bool) or not isinstance(i,(int,np.integer)) or not 0<=i<self.ne for i in indices):raise ValueError('TX indices must be unique valid integers')
        flat=self.aperture_points.reshape(-1,3)
        for start in range(0,len(indices),self.policy.tx_block):
            batch=indices[start:start+self.policy.tx_block]
            spectra=np.zeros((3,len(self.scene.paths),len(batch),self.ne,len(self.active)),complex);structures={}
            for j,path in enumerate(self.scene.paths):
                events,target,_=path.split()
                if target is None:
                    rays=trace_leg(self.scene.medium,self.aperture_points[list(batch)].reshape(-1,3),flat,events,**guards(self.policy))
                    if not rays.valid.all():raise ValueError('unsupported background propagation')
                    structures[j]=rays
            edge_pairs={}
            if self.policy.cache_edge_pairs:
                for j,path in enumerate(self.scene.paths):
                    tx,target_id,rx=path.split()
                    if target_id is None:continue
                    item=self.targets[target_id];target=item['target'];rho=self.scene.medium.layer(target.layer).rho
                    edge_pairs[j]=edge_coefficients(self.edge_legs[target_id,tx],self.edge_legs[target_id,tuple(reversed(rx))],batch,item['boundary'].edges,item['edge_ids'],rho,target.material)
            for first in range(0,len(self.active),self.policy.frequency_block):
                last=min(first+self.policy.frequency_block,len(self.active));f=self.frequencies[first:last]
                fields={key:leg.fields(f) for key,leg in self.surface_legs.items()}
                for j,path in enumerate(self.scene.paths):
                    tx,target_id,rx=path.split()
                    if target_id is None:
                        values=structures[j].green(f).reshape(len(batch),self.na,self.ne,self.na,len(f))
                        response=np.stack([np.einsum('a,d,ardf->rf',self.aperture_weights,self.aperture_weights,row,optimize=True) for row in values])
                        spectra[0,j,:,:,first:last]=np.conj(response)*self.pulse[None,None,first:last]
                    else:
                        item=self.targets[target_id];target=item['target'];rho=self.scene.medium.layer(target.layer).rho
                        keya,keyb=(target_id,tx),(target_id,tuple(reversed(rx)))
                        a=tuple(x[list(batch)] for x in fields[keya]);b=fields[keyb]
                        response=surface_response(a,b,item['weights'],rho,target.material)
                        spectra[1,j,:,:,first:last]=np.conj(response)*self.pulse[None,None,first:last]
                        response=edge_response(self.edge_legs[keya],self.edge_legs[keyb],batch,f,item['edge_weights'],item['boundary'].edges,item['edge_ids'],self.aperture_weights,rho,target.material,pair_cache=edge_pairs.get(j))
                        spectra[2,j,:,:,first:last]=np.conj(response)*self.pulse[None,None,first:last]
            for i,tx_index in enumerate(batch):
                full=np.zeros((3,len(self.scene.paths),self.ne,self.transform_nfft//2+1),complex);full[:,:,:,self.active]=spectra[:,:,i]
                mechanisms=np.fft.irfft(full,n=self.transform_nfft,axis=-1)[...,:self.record.nfft].copy()
                component=mechanisms.sum(axis=0);total_spectrum=full.sum(axis=(0,1))
                rf=np.fft.irfft(total_spectrum,n=self.transform_nfft,axis=-1)[...,:self.record.nfft].copy()
                error=float(np.linalg.norm(rf-component.sum(axis=0))/max(np.linalg.norm(rf),np.finfo(float).tiny))
                diagnostics={}
                for j,path in enumerate(self.scene.paths):
                    tx,target,rx=path.split();row={}
                    if target is not None:
                        for label,legs in [('surface',self.surface_legs),('edge',self.edge_legs)]:
                            a,b=legs[target,tx],legs[target,tuple(reversed(rx))]
                            row[label]={name:int(a.diagnostics[name][tx_index]+b.diagnostics[name].sum()) for name in a.diagnostics}
                    row['mechanism_rf_l2']=[float(np.linalg.norm(mechanisms[m,j])) for m in range(3)];diagnostics[path.id]=row
                metadata=dict(self.metadata,component_sum_relative_error=error,path_diagnostics=diagnostics)
                yield FiringV2(int(tx_index),self.record.time,rf,total_spectrum,component if return_components else None,mechanisms if return_mechanisms else None,metadata)


def prepare_layered_facet_v2(scene,record,policy=None):
    return V2Plan(scene,record,V2Policy() if policy is None else policy)
