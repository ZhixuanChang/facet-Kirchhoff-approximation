"""High-order periodic delay spreading for lossless V2 FMC.

This accelerates the same finite sum C0*exp(iw*tau)+f*C1*exp(iw*tau).
An adaptive auxiliary time grid controls spreading interpolation error.
The exact frequency evaluator remains available for controls and attenuation.
"""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import math
import numpy as np
from numba import njit
from ._layered_facet_rays import trace_leg
from ._layered_facet_v2_integral import guards,edge_coefficients
from ._layered_facet_v2_kernels import EdgeFrame,fringe_edge


@lru_cache(maxsize=8)
def _table(order):
    resolution=4096
    offsets=np.arange(-order//2+1,order//2+1)
    values=np.ones((resolution+4,order))
    fractions=(np.arange(resolution+4)-1)/resolution
    for j in range(order):
        for m in range(order):
            if m!=j:values[:,j]*=(fractions-offsets[m])/(offsets[j]-offsets[m])
    return values


@njit(cache=True,nogil=True)
def _deposit(positions,constant,slope,table,train,derivative):
    order=table.shape[1];resolution=table.shape[0]-4;size=len(train)
    has_slope=len(slope)>0
    for index in range(len(positions)):
        c=constant[index];d=slope[index] if has_slope else 0j
        if c==0j and d==0j:continue
        coordinate=positions[index];cell=int(math.floor(coordinate));fraction=coordinate-cell
        fine=fraction*resolution;base=int(fine);t=fine-base
        wm=-t*(t-1)*(t-2)/6;w0=(t+1)*(t-1)*(t-2)/2
        w1=-(t+1)*t*(t-2)/2;w2=(t+1)*t*(t-1)/6
        for j in range(order):
            weight=wm*table[base,j]+w0*table[base+1,j]+w1*table[base+2,j]+w2*table[base+3,j]
            location=(cell-order//2+1+j)%size
            train[location]+=c*weight
            if has_slope:derivative[location]+=d*weight


def _response(plan,delay,constant,slope=None):
    size=plan.auxiliary_factor*plan.transform_nfft
    train=np.zeros(size,complex)
    derivative=np.zeros(size,complex) if slope is not None else np.empty(0,complex)
    _deposit(np.ascontiguousarray(delay.ravel()*(plan.auxiliary_factor*plan.record.fs)),np.ascontiguousarray(constant.ravel()),
             np.ascontiguousarray(slope.ravel()) if slope is not None else np.empty(0,complex),
             _table(plan.policy.temporal_spreading_order),train,derivative)
    field=np.fft.ifft(train)[plan.active]*size
    if slope is not None:field+=np.fft.ifft(derivative)[plan.active]*size*plan.frequencies
    return field


def _surface_channel(plan,a,b,tx,rx,item):
    u=a.amplitude[tx,:,None,:];v=b.amplitude[rx,None,:,:]
    au=a.normal_amplitude[tx,:,None,:];av=b.normal_amplitude[rx,None,:,:]
    tu=a.normal_delay[tx,:,None,:];tv=b.normal_delay[rx,None,:,:]
    cu=a.lit[tx,:,None,:];cv=b.lit[rx,None,:,:]
    target=item['target'];rho=plan.scene.medium.layer(target.layer).rho
    if target.material=='soft':constant=-(cu*v*au+cv*u*av)/rho;slope=-2j*np.pi*u*v*(cu*tu+cv*tv)/rho
    else:constant=(cu*u*av+cv*v*au)/rho;slope=2j*np.pi*u*v*(cu*tv+cv*tu)/rho
    weights=plan.aperture_weights[:,None,None]*plan.aperture_weights[None,:,None]*item['weights'][None,None,:]
    delay=a.tau[tx,:,None,:]+b.tau[rx,None,:,:]
    return _response(plan,delay,constant*weights,slope*weights)


def _edge_channel(plan,a,b,tx,rx,item,coefficients):
    target=item['target'];rho=plan.scene.medium.layer(target.layer).rho
    if coefficients is None:
        features=item['boundary'].edges;ids=item['edge_ids']
        frame=EdgeFrame(features.sector[ids],features.tangent[ids],features.basis[ids])
        coefficient=fringe_edge(a.outward[tx,:,None,:,:],b.outward[rx,None,:,:,:],frame,
            a.lit[tx,:,None,:,:],b.lit[rx,None,:,:,:],rho,target.material,
            a.canonical_visible[tx,:,None,:]&b.canonical_visible[rx,None,:,:])
    else:coefficient=coefficients[:,:,rx,:]
    constant=coefficient*a.amplitude[tx,:,None,:]*b.amplitude[rx,None,:,:]
    weights=plan.aperture_weights[:,None,None]*plan.aperture_weights[None,:,None]*item['edge_weights'][None,None,:]
    delay=a.tau[tx,:,None,:]+b.tau[rx,None,:,:]
    return _response(plan,delay,constant*weights)


def _iter_spread_serial(plan,tx_indices,return_components,return_mechanisms):
    from ._layered_facet_v2_plan import FiringV2
    indices=tuple(tx_indices)
    if not indices or len(set(indices))!=len(indices) or any(isinstance(i,bool) or not isinstance(i,(int,np.integer)) or not 0<=i<plan.ne for i in indices):raise ValueError('TX indices must be unique valid integers')
    # Warm the no-GIL kernel before starting independent receiver channels.
    _deposit(np.empty(0),np.empty(0,complex),np.empty(0,complex),_table(plan.policy.temporal_spreading_order),np.zeros(1,complex),np.empty(0,complex))
    with ThreadPoolExecutor(max_workers=min(4,plan.ne)) as executor:
        for tx_index in indices:
            spectra=np.zeros((3,len(plan.scene.paths),plan.ne,len(plan.active)),complex)
            for j,path in enumerate(plan.scene.paths):
                tx,target_id,rx=path.split()
                if target_id is None:
                    rays=trace_leg(plan.scene.medium,plan.aperture_points[tx_index],plan.aperture_points.reshape(-1,3),tx,**guards(plan.policy))
                    if not rays.valid.all():raise ValueError('unsupported background propagation')
                    tau=rays.tau.reshape(plan.na,plan.ne,plan.na);amplitude=rays.amplitude.reshape(plan.na,plan.ne,plan.na)
                    weights=plan.aperture_weights[:,None]*plan.aperture_weights[None,:]
                    def background(receiver):return _response(plan,tau[:,receiver],amplitude[:,receiver]*weights)
                    spectra[0,j]=np.stack(list(executor.map(background,range(plan.ne))))
                else:
                    item=plan.targets[target_id];keya,keyb=(target_id,tx),(target_id,tuple(reversed(rx)))
                    a,b=plan.surface_legs[keya],plan.surface_legs[keyb]
                    def surface(receiver):return _surface_channel(plan,a,b,tx_index,receiver,item)
                    spectra[1,j]=np.stack(list(executor.map(surface,range(plan.ne))))
                    a,b=plan.edge_legs[keya],plan.edge_legs[keyb];target=item['target'];rho=plan.scene.medium.layer(target.layer).rho
                    coefficients=edge_coefficients(a,b,(tx_index,),item['boundary'].edges,item['edge_ids'],rho,target.material)[:,:,0] if plan.policy.cache_edge_pairs else None
                    def edge(receiver):return _edge_channel(plan,a,b,tx_index,receiver,item,coefficients)
                    spectra[2,j]=np.stack(list(executor.map(edge,range(plan.ne))))
                    del coefficients
            full=np.zeros((3,len(plan.scene.paths),plan.ne,plan.transform_nfft//2+1),complex)
            full[:,:,:,plan.active]=spectra.conj()*plan.pulse[None,None,None,:]
            mechanisms=np.fft.irfft(full,n=plan.transform_nfft,axis=-1)[...,:plan.record.nfft].copy()
            component=mechanisms.sum(axis=0);spectrum=full.sum(axis=(0,1));rf=np.fft.irfft(spectrum,n=plan.transform_nfft,axis=-1)[...,:plan.record.nfft].copy()
            error=float(np.linalg.norm(rf-component.sum(axis=0))/max(np.linalg.norm(rf),np.finfo(float).tiny))
            diagnostics={}
            for j,path in enumerate(plan.scene.paths):
                tx,target_id,rx=path.split();row={}
                if target_id is not None:
                    for name,legs in [('surface',plan.surface_legs),('edge',plan.edge_legs)]:
                        a,b=legs[target_id,tx],legs[target_id,tuple(reversed(rx))]
                        row[name]={key:int(a.diagnostics[key][tx_index]+b.diagnostics[key].sum()) for key in a.diagnostics}
                row['mechanism_rf_l2']=[float(np.linalg.norm(mechanisms[m,j])) for m in range(3)];diagnostics[path.id]=row
            metadata=dict(plan.metadata,temporal_backend='lossless high-order periodic delay spreading',component_sum_relative_error=error,path_diagnostics=diagnostics)
            yield FiringV2(int(tx_index),plan.record.time,rf,spectrum,component if return_components else None,mechanisms if return_mechanisms else None,metadata)

def iter_spread_fmc(plan,tx_indices,return_components,return_mechanisms):
    """Bound concurrency by the existing TX block and finish before yielding."""
    indices=tuple(tx_indices)
    if not indices or len(set(indices))!=len(indices) or any(isinstance(i,bool) or not isinstance(i,(int,np.integer)) or not 0<=i<plan.ne for i in indices):raise ValueError('TX indices must be unique valid integers')
    size=min(4,plan.policy.tx_block)
    if size==1:
        yield from _iter_spread_serial(plan,indices,return_components,return_mechanisms)
        return
    def execute(tx):return next(_iter_spread_serial(plan,(tx,),return_components,return_mechanisms))
    with ThreadPoolExecutor(max_workers=size) as executor:
        for start in range(0,len(indices),size):
            # Complete the bounded block before first yield so close() cannot
            # clear shared immutable caches while another firing still uses them.
            firings=list(executor.map(execute,indices[start:start+size]))
            yield from firings
