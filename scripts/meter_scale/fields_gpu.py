"""Run the retarded-time GPU solver or a directly comparable field-probe study."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import platform
import time

import numpy as np
from scipy.fft import rfft, ifft

from fields import (C, RHO, FC, EVENTS, PULSE_CENTER, delays, digest, direct, inside_target,
                    ports, pulse, seal, surface_rule, write_json)
from geometry import case, original


def front_target(shape):
    model=case(shape)
    rot=model.target_transform[:3,:3]
    center=model.target_transform[:3,3]
    normal=np.array([0.,0.,-1.])@rot
    if shape=='sphere':
        return center+[0,0,-model.radius]
    if shape=='cylinder':
        local=model.radius*normal/np.linalg.norm(normal[[0,2]])
        local[1]=np.sign(normal[1])*2*model.radius
    else:
        pre=normal*np.array([1.,.8,1.2])
        raw=original._egg_raw((pre/np.linalg.norm(pre))[None])[0][0]
        scale,centroid=original._shape_scale(model)
        local=(raw-centroid)*scale
    return local@rot.T+center


def field_rule(shape, order, tilt=0., mirror=False):
    p,n,a=surface_rule(shape,order)
    if tilt:
        if shape!='sphere':
            raise ValueError('Only the sphere permits a free quadrature rotation')
        t=np.deg2rad(tilt)
        rotation=np.array([[np.cos(t),0,np.sin(t)],[0,1,0],[-np.sin(t),0,np.cos(t)]])
        p=(p-[0,0,1])@rotation.T+[0,0,1]
        n=n@rotation.T
    if mirror:
        if order%2:
            raise ValueError('Even orders avoid mirror-plane nodes')
        keep=p[:,1]>0
        if np.count_nonzero(keep)*2!=len(p):
            raise ValueError('Quadrature is not paired across y=0')
        p,n,a=p[keep],n[keep],2*a[keep]
    return p,n,a


class Solver:
    def __init__(self, geom, ap, fs, so):
        self.fs = fs
        self.lib = ct.CDLL(str(so.resolve()))
        double_array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        self.lib.field_error.restype = ct.c_char_p
        self.lib.initialize.argtypes = [double_array,ct.c_int,double_array,ct.c_int,ct.c_double,ct.c_int]
        self.lib.observe.argtypes = [double_array,ct.c_int,ct.c_int,double_array]
        p,n,a = geom
        self.geometry = np.ascontiguousarray(np.column_stack((p,n,a)))
        tx,w = ports(np.arange(128),ap)
        tx = np.column_stack((tx.reshape(-1,3),np.tile(w,128),
                              np.repeat(delays(),len(w)),np.repeat(np.arange(128)==63,len(w))))
        # The source excess travel time is bounded by aperture extent and target radius.
        width = int(np.ceil(fs*1.05e-6))+8
        self.workspace_bytes = len(p)*(width*24+64)
        self.check(self.lib.initialize(self.geometry,len(p),tx,len(tx),fs,width))

    def check(self,code):
        if code:
            raise RuntimeError(self.lib.field_error().decode())

    def close(self):
        self.check(self.lib.release())

    def impulse(self, pos):
        n = int(round(self.fs*204.8e-6))
        center_distance = 1+np.linalg.norm(pos - [0,0,1.],axis=1)
        starts = np.floor(center_distance/C*self.fs).astype(np.int64)-n//2
        q=np.ascontiguousarray(np.column_stack((pos,starts)))
        h=np.empty((len(pos),2,2,n),np.float64)
        self.check(self.lib.observe(q,len(pos),n,h))
        return starts,h


def acoustic_transfer(h, starts, frequencies, fs):
    """Evaluate the impulse polynomials at arbitrary physical frequencies."""
    omega=2*np.pi*frequencies
    e=np.exp(1j*np.outer(np.arange(h.shape[-1])/fs,omega))
    return (h[:,:,0]@e+(h[:,:,1]@e)*(1j*omega/C))*np.exp(1j*np.outer(starts/fs,omega))[:,None]


def analytical_rf(h, fs):
    """Positive analytic signal, in the local observer frame; no DC or Nyquist."""
    f=np.fft.rfftfreq(h.shape[-1],1/fs)
    spec=(rfft(h[:,:,0],axis=-1)-2j*np.pi*f/C*rfft(h[:,:,1],axis=-1))*pulse(f,fs)
    two=np.zeros(h.shape[:2]+(h.shape[-1],),complex)
    two[:,:,1:len(f)-1]=2*spec[:,:,1:-1]
    return ifft(two,axis=-1)


def reference_error(actual, previous):
    return np.linalg.norm(actual-previous,axis=-1)/np.maximum(np.linalg.norm(actual,axis=-1),1e-300)


def facts(args):
    here=Path(__file__).resolve().parent
    return dict(shape=args.shape, surface_order=args.order, aperture_rule=args.ap,
        internal_fs_hz=args.fs, events=EVENTS, medium_c_m_s=C, medium_density=RHO,
        pulse_center_s=PULSE_CENTER, observer_window_s=204.8e-6,
        delay_interpolation='six-node Lagrange independently on exact spherical TX/RX distances',
        surface_storage='float32 TX leg, float64 geometry, RX and accumulated histogram',
        host=platform.node(),sources={name:digest(here/name) for name in
        ['fields_cuda.cu','fields_gpu.py','fields.py','geometry.py','historical_geometry.py']},
        binary_sha256=digest(args.lib))


def probe(args):
    args.out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    if args.mesh_level is None:
        geometry=field_rule(args.shape,args.order,args.tilt)
    else:
        from channels import facet_rule, prism_rule
        geometry=(prism_rule(args.mesh_level,args.order) if args.shape=='cylinder' else
                  facet_rule(args.shape,args.mesh_level,args.order))
    init=time.perf_counter()-start
    freq=np.array([1.4e6,2e6,2.6e6])
    front=front_target(args.shape)
    points=np.array([[0,0,.95],[.01,0,.96],[0,0,.75],[0,0,.25],
                     [front[0],0,front[2]-.002],[front[0]+.002,0,front[2]-.001],
                     [.3,0,.8],[-.75,0,.85],[.2,0,1.35]])
    # Actual quadrature points of an aperture constitute an area-average control.
    port_points,w=ports(np.array([63]), args.ap)
    obs=np.concatenate((points,port_points[0]))
    h=None
    solve=0.
    device_bytes=0
    block=650000 if args.fs<=40e6 else 450000
    for first in range(0,len(geometry[0]),block):
        tick=time.perf_counter()
        solver=Solver(tuple(x[first:first+block] for x in geometry),args.ap,args.fs,args.lib)
        init+=time.perf_counter()-tick
        tick=time.perf_counter()
        starts,part=solver.impulse(obs)
        solver.close()
        if h is None:
            h=part
        else:
            h+=part
        solve+=time.perf_counter()-tick
        device_bytes=max(device_bytes,solver.workspace_bytes)
    spectral=acoustic_transfer(h,starts,freq,args.fs).transpose(1,0,2)
    waveform=analytical_rf(h,args.fs)
    f=np.fft.rfftfreq(h.shape[-1],1/args.fs)
    envelope=np.abs(pulse(f,args.fs))
    bins=np.flatnonzero(envelope>=1e-8*envelope.max())
    f=f[bins]
    k=2*np.pi*f/C
    acoustic=(rfft(h[:,:,0],axis=-1)[:,:,bins].conj()
              +1j*k*rfft(h[:,:,1],axis=-1)[:,:,bins].conj())
    acoustic*=np.exp(2j*np.pi*starts[:,None,None]/args.fs*f)
    np.savez_compressed(args.out/'probe.npz',observers=obs,start_samples=starts,frequency_hz=freq,
          H_S=spectral, RF_S=waveform.real[:,:,::round(args.fs/20e6)],fs_output_hz=20.e6,
          port_weights=w, receive_port63_H=np.einsum('eof,o->ef',spectral[:,len(points):],w),
          f_common=f, aperture63_common=np.einsum('oef,o->ef',acoustic[len(points):],w),
          point_H_common=acoustic[:len(points)])
    info=facts(args)
    info.update(sphere_grid_tilt_deg=args.tilt,init_s=init,observe_s=solve,n_nodes=len(geometry[0]),
                n_observers=len(obs),device_static_workspace_bytes=device_bytes)
    if args.mesh_level is not None:
        info.update(mesh_level=args.mesh_level,mesh_rule_source=digest(Path(__file__).with_name('channels.py')))
    if args.direct:
        _, ref=direct(args.shape,args.order,args.ap,obs,freq)
        info['FP64_direct_frequency_relative_l2_by_event_observer']=reference_error(ref,spectral).tolist()
    write_json(args.out/'run.json',info)
    seal(args.out)
    print(json.dumps(info),flush=True)


def parser():
    cli=argparse.ArgumentParser()
    cli.add_argument('--shape',choices=['sphere','ovoid','cylinder'],default='sphere')
    cli.add_argument('--order',type=int,required=True)
    cli.add_argument('--ap',nargs=2,type=int,default=[2,4])
    cli.add_argument('--fs',type=float,default=40.e6)
    cli.add_argument('--tilt',type=float,default=0.)
    cli.add_argument('--mesh-level',type=int)
    cli.add_argument('--lib',type=Path,default=Path('fields_solver.so'))
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--direct',action='store_true')
    return cli


if __name__=='__main__':
    probe(parser().parse_args())
