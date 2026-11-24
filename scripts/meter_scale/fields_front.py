"""Independently resample the approaching and returning packets near the displayed gate."""
import time
import numpy as np

from fields import digest,seal,write_json
from fields_gpu import Solver, analytical_rf, facts, field_rule, parser
from fields_scene import incident


def run(a):
    a.out.mkdir(exist_ok=False,parents=True)
    t=time.perf_counter()
    # Separate radial windows bracket receiver-side return and outgoing radiation.
    radii=np.r_[np.arange(700,861),np.arange(1140,1281)]*.001
    angles=np.array([-3.,0.,3.])
    r,th=np.meshgrid(radii,np.deg2rad(angles),indexing='ij')
    xyz=np.stack((r*np.sin(th),np.zeros_like(r),r*np.cos(th)),axis=-1).reshape(-1,3)
    geometry=field_rule(a.shape,a.order,a.tilt,mirror=True)
    solver=Solver(geometry,a.ap,a.fs,a.lib)
    centers=np.array([787.5,802.5,817.5])*1e-6
    offsets=np.arange(-30,31)
    inds=np.rint(centers*a.fs).astype(int)[:,None]+offsets
    out=np.zeros((len(xyz),2,3,len(centers)))
    for j in range(0,len(xyz),24):
        pts=xyz[j:j+24]
        s,h=solver.impulse(pts)
        sw=analytical_rf(h,a.fs)
        d,iw=incident(pts,(4,12),a.fs)
        for k in range(len(pts)):
            i=inds-s[k];v=(i>=0)&(i<sw.shape[-1])
            w=sw[k][:,i.clip(0,sw.shape[-1]-1)]*v
            i=inds-d[k];v=(i>=0)&(i<iw.shape[-1])
            inc=iw[k][:,i.clip(0,iw.shape[-1]-1)]*v
            out[j+k,:,0]=np.abs(w+inc).max(axis=-1)
            out[j+k,:,1]=np.abs(w).max(axis=-1)
            out[j+k,:,2]=np.abs(inc).max(axis=-1)
    solver.close()
    out=out.reshape(len(radii),len(angles),2,3,len(centers))
    peaks={}
    for label,choose,quantity in [('return_S',radii<1.,1),('outgoing_total',radii>1.,0)]:
        rr=radii[choose]
        amap=out[choose,:,:,quantity,:]
        peak=rr[np.argmax(amap,axis=0)]
        peaks[label]=dict(radius_m_by_angle_event_time=peak.tolist(),
            corresponding_amplitude=np.max(amap,axis=0).tolist())
    np.savez_compressed(a.out/'ridges.npz',amplitude=out,angles_deg=angles,radii_m=radii,
                        time_centers_s=centers)
    rec=facts(a)
    rec.update(numeric_axes='radius,angle,event,quantity(total,S,incident),time',
        narrow_gate_width_us=1.5,ridge=peaks,seconds=time.perf_counter()-t,
        source_sha256=digest(__file__))
    write_json(a.out/'run.json',rec)
    seal(a.out)


if __name__=='__main__':
    run(parser().parse_args())
