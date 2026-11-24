"""Check interpolation, aperture and clock at fixed grid and interleaved field samples."""
import time
import numpy as np

from fields import C, PULSE_CENTER, digest, seal, write_json
from fields_gpu import Solver, analytical_rf, facts, field_rule, parser
from fields_scene import combine, geometry_views, incident


def run(a):
    a.out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    r,theta,ov,valid,x,z,detail,front=geometry_views(a.shape,.0001)
    ii,jj=np.meshgrid(np.arange(4,115,12),np.arange(2,len(theta)-1,9),indexing='ij')
    ii,jj=ii.ravel(),jj.ravel()
    near=valid[ii,jj]&valid[ii+1,jj]&valid[ii,jj+1]&valid[ii+1,jj+1]
    ii,jj=ii[near],jj[near]
    ovp=ov[ii,jj]
    rr=(r[ii]+r[ii+1])/2;aa=np.deg2rad((theta[jj]+theta[jj+1])/2)
    ovm=np.column_stack((rr*np.sin(aa),np.zeros(len(aa)),rr*np.cos(aa)))
    iz,ix=np.meshgrid(np.arange(3,39,6),np.arange(3,59,7),indexing='ij')
    iz,ix=iz.ravel(),ix.ravel()
    dp=detail[iz,ix]
    dm=(detail[iz,ix]+detail[iz+1,ix+1])/2
    points=np.concatenate([ovp,ovm,dp,dm])
    geom=field_rule(a.shape,a.order,a.tilt,mirror=True)
    sdf=np.zeros((len(points),2,2,round(a.fs*204.8e-6)))
    maxblock=450000 if a.fs>=80e6 else 650000
    for first in range(0,len(geom[0]),maxblock):
        solver=Solver(tuple(x[first:first+maxblock] for x in geom),a.ap,a.fs,a.lib)
        start_samples=np.empty(len(points),int)
        for j in range(0,len(points),16):
            inds=slice(j,min(j+16,len(points)))
            s,h=solver.impulse(points[inds])
            sdf[inds]+=h
            start_samples[inds]=s
        solver.close()
    gates=round(15.e-6*a.fs)
    nframe=140
    global_values=np.zeros((2*len(ovp),2,2,nframe))
    # Save twice the production display cadence to check its interpolated mid-times.
    t0=round((np.linalg.norm(front)/C+PULSE_CENTER-5.e-6)*40e6)/40e6
    local_time=t0+np.arange(520)/40e6
    local_values=np.zeros((2*len(dp),2,2,len(local_time)))
    for j in range(0,len(points),8):
        ids=slice(j,min(j+8,len(points)))
        sw=analytical_rf(sdf[ids],a.fs)
        sd=start_samples[ids]
        d,iw=incident(points[ids],tuple(a.inc_ap),a.fs)
        total=combine(sd,sw,d,iw,a.fs)
        for k,idx in enumerate(range(ids.start,ids.stop)):
            if idx<2*len(ovp):
                global_values[idx,:,0]=np.abs(total[k]).reshape(2,nframe,gates).max(axis=-1)
                buf=np.zeros((2,nframe*gates))
                buf[:,sd[k]:sd[k]+sw.shape[-1]]=np.abs(sw[k])
                global_values[idx,:,1]=buf.reshape(2,nframe,gates).max(axis=-1)
            else:
                kt=np.rint(local_time*a.fs).astype(int)
                local_values[idx-2*len(ovp),:,0]=total[k][:,kt].real
                local_values[idx-2*len(ovp),:,1]=sw[k][:,kt-sd[k]].real
    np.savez_compressed(a.out/'samples.npz',overview_pairs=np.column_stack((ii,jj)),
        detail_pairs=np.column_stack((iz,ix)),overview=global_values,detail=local_values,
        points=points,local_time=local_time)
    rec=facts(a)
    rec.update(driver_sha256=digest(__file__),incident_aperture=a.inc_ap,seconds=time.perf_counter()-start,
        sample_axes='first half common original samples; second half physical cell centers; event, quantity, time')
    write_json(a.out/'run.json',rec)
    seal(a.out)


if __name__=='__main__':
    p=parser()
    p.add_argument('--inc-ap',nargs=2,type=int,default=[4,12])
    run(p.parse_args())
