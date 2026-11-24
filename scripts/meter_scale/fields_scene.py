"""Generate a polar envelope overview and a Cartesian signed-pressure detail.

The overview is a peak analytic envelope in each physical-time gate. The detail
stores signed RF on the transmit clock; neither uses display interpolation in time.
"""
import json
from pathlib import Path
import time

import numpy as np
from scipy.fft import ifft,rfft

from fields import (C, RHO, PULSE_CENTER, delays, digest, inside_target, ports, pulse,
                    seal, write_json)
from fields_gpu import Solver, analytical_rf, facts, field_rule, front_target, parser


def incident(points, ap, fs):
    """Finite-aperture point Green function on the same trigger clock."""
    tx, w = ports(np.arange(128), ap)
    r = np.linalg.norm(points[:,None,None]-tx[None],axis=-1)
    n=int(round(51.2e-6*fs))
    starts=np.floor(np.linalg.norm(points,axis=1)/C*fs).astype(int)-n//2
    h=np.zeros((len(points),2,n))
    for ev in range(2):
        rr=r[:,63:64] if ev==0 else r
        t=(rr/C + (0. if ev==0 else delays()[None,:,None]))*fs-starts[:,None,None]
        i=np.floor(t).astype(int)-2
        if i.min()<0 or i.max()+6>n:
            raise ValueError('Incident impulse outside window')
        df=t-np.floor(t)
        ampl=RHO/(4*np.pi*rr)*w/(1 if ev==0 else 128)
        off=np.arange(len(points))[:,None,None]*n
        for j in range(6):
            lag=np.ones_like(t)
            for k in range(6):
                if k!=j:
                    lag*= (df+2-k)/(j-k)
            h[:,ev]+=np.bincount((off+i+j).ravel(),weights=(ampl*lag).ravel(),
                                   minlength=len(points)*n).reshape(len(points),n)
    f=np.fft.rfftfreq(n,1/fs)
    spec=rfft(h,axis=-1)*pulse(f,fs)
    two=np.zeros_like(h,dtype=complex)
    two[:,:,1:len(f)-1]=2*spec[:,:,1:-1]
    return starts,ifft(two,axis=-1)


def geometry_views(shape,detail_step):
    # Allocate fine angular sampling to the broadside beam in every target.
    theta=np.unique(np.r_[np.arange(-45.,45.1,2.5),np.arange(-6.,6.01,.25)])
    radius=np.linspace(.025,1.5,119)
    rad,ang=np.meshgrid(radius,np.deg2rad(theta),indexing='ij')
    overview=np.stack((rad*np.sin(ang),np.zeros_like(rad),rad*np.cos(ang)),axis=-1)
    # A documented 35 mm spherical exclusion covers the solid and its neighborhood.
    valid=np.linalg.norm(overview-[0,0,1],axis=-1)>.035
    front=front_target(shape)
    x=front[0]+np.linspace(-.003,.003,1+round(.006/detail_step))
    z=front[2]+np.linspace(-.005,-.001,1+round(.004/detail_step))
    gz,gx=np.meshgrid(z,x,indexing='ij')
    detail=np.stack([gx,np.zeros_like(gz),gz],axis=-1)
    if np.any(inside_target(shape,detail)):
        raise ValueError('Signed field detail includes interior points')
    return radius,theta,overview,valid,x,z,detail,front


def combine(starts, wave, direct_starts, incident_wave, fs):
    """Embed the two solved windows on the absolute sample clock for coherent sums."""
    nrec=round(.0021*fs)
    total=np.zeros((len(starts),2,nrec),np.complex64)
    for i,(s,d) in enumerate(zip(starts,direct_starts)):
        for offset,term in [(s,wave[i]),(d,incident_wave[i])]:
            a,b=max(0,offset),min(nrec,offset+term.shape[-1])
            if b>a:
                total[i,:,a:b]+=term[:,a-offset:b-offset]
    return total


def run(args):
    args.out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    radius,theta,overview,valid,x,z,detail,front=geometry_views(args.shape,args.detail_step)
    geom=field_rule(args.shape,args.order,args.tilt,mirror=True)
    solver=Solver(geom,args.ap,args.fs,args.lib)
    fs=args.fs
    ratio=round(fs/20e6)
    if abs(ratio-fs/20e6)>1e-10:
        raise ValueError('Internal clock must be an integer multiple of 20 MHz')
    gate_samples=round(fs*15.e-6)
    gate_count=round(.0021*fs)//gate_samples
    tdetail0=round((np.linalg.norm(front)/C+PULSE_CENTER-5.e-6)*fs)
    time_detail=np.arange(tdetail0,tdetail0+round(13.e-6*fs),ratio)
    if args.probe_only:
        ovpoints=overview[valid][::157]
        localpoints=detail[::8,::8].reshape(-1,3)
    else:
        ovpoints=overview[valid]
        localpoints=detail.reshape(-1,3)
    sources=(('overview',ovpoints),('detail',localpoints))
    init=time.perf_counter()-start
    np.savez(args.out/'axes.npz',r_m=radius,angle_deg=theta,overview_valid=valid,
        x_detail_m=x,z_detail_m=z,front_m=front,detail_time_s=time_detail/fs,
        time_gate_edges_s=np.arange(gate_count+1)*gate_samples/fs,
        overview_xyz=ovpoints,detail_xyz=localpoints)
    for name,points in sources:
        stage=time.perf_counter()
        result=np.lib.format.open_memmap(args.out/(name+'.npy'),mode='w+',dtype='float32',
                    shape=(len(points),2,2,gate_count if name=='overview' else len(time_detail)))
        # Decimated raw signed results retain sample offsets in the original clock.
        ns=round(204.8e-6*20e6)
        nd=round(51.2e-6*20e6)
        scatter=np.lib.format.open_memmap(args.out/(name+'-scattered-rf.npy'),mode='w+',
                    dtype='float32',shape=(len(points),2,ns))
        background=np.lib.format.open_memmap(args.out/(name+'-incident-rf.npy'),mode='w+',
                    dtype='float32',shape=(len(points),2,nd))
        offsets=np.empty((len(points),2),np.int64)
        for i in range(0,len(points),args.batch):
            p=points[i:i+args.batch]
            s,h=solver.impulse(p)
            wave=analytical_rf(h,fs)
            d,inc=incident(p,(4,12),fs)
            total=combine(s,wave,d,inc,fs)
            for j in range(len(p)):
                ms=int((-s[j])%ratio)
                md=int((-d[j])%ratio)
                offsets[i+j]=[(s[j]+ms)//ratio,(d[j]+md)//ratio]
                scatter[i+j]=wave[j,:,ms::ratio].real
                background[i+j]=inc[j,:,md::ratio].real
                if name=='overview':
                    result[i+j,:,0]=np.abs(total[j]).reshape(2,gate_count,gate_samples).max(axis=-1)
                    buf=np.zeros((2,gate_count*gate_samples),dtype=np.float32)
                    buf[:,s[j]:s[j]+wave.shape[-1]]=np.abs(wave[j])
                    result[i+j,:,1]=buf.reshape(2,gate_count,gate_samples).max(axis=-1)
                else:
                    result[i+j,:,0]=total[j][:,time_detail].real
                    result[i+j,:,1]=wave[j][:,time_detail-s[j]].real
            if i and i%(args.batch*24)==0:
                print(name,i,'/',len(points),round(time.perf_counter()-stage,1),flush=True)
        result.flush();scatter.flush();background.flush()
        np.save(args.out/(name+'-start-20MHz-samples.npy'),offsets)
    solver.close()
    info=facts(args)
    info.update(status='computed exterior-point pressure; qualification in separate controls',
        signed_RF_axis='observer,event,sample; per-observer absolute 20 MHz start stored',
        plotted_axis='observer,event,quantity(total,S),frame',
        global_domain='angular sector in y=0; observation range 0.025–1.5 m, exclusion radius 0.035 m about target center',
        overview_envelope='maximum absolute analytic signal in 15 us absolute time gates',
        detail='x within 3 mm of minimum-z support point; z from 5 to 1 mm in front',
        incident_aperture_order=[4,12],surface_quadrature_tilt_deg=args.tilt,
        quadrature_mirror='positive y nodes doubled for symmetric finite aperture and y=0 section',
        overview_count=len(ovpoints),detail_count=len(localpoints),detail_mesh_m=args.detail_step,
        internal_fs_hz=fs,seconds=time.perf_counter()-start,init_s=init,
        gpu_persistent_bytes=solver.workspace_bytes,observer_batch=args.batch,
        probe_only=args.probe_only,scene_script_sha256=digest(__file__))
    write_json(args.out/'run.json',info)
    seal(args.out)
    print(json.dumps(info),flush=True)


if __name__=='__main__':
    cli=parser()
    cli.add_argument('--detail-step',type=float,default=.0001)
    cli.add_argument('--batch',type=int,default=24)
    cli.add_argument('--probe-only',action='store_true')
    run(cli.parse_args())
