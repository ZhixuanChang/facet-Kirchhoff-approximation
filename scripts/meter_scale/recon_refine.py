"""Repeat failed image sampling tests on denser grids with the same acquisitions."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
os.environ.setdefault('NUMBA_CACHE_DIR',str(Path(__file__).resolve().parents[2]/'.scratch'/'meter-recon-numba'))
import numpy as np
from numba import set_num_threads
from muss.tools import utils

from recon_core import (FS, FC, ELEMENTS, C, Record, archive, centered_grid, dump,
                        fmc_analytic, focus_rf, frequency_indices, full_analytic, scan_line,
                        refinement, sha256, steering, tfm)
from recon_scene import peak, xy_refinement


def tx_extrema(angle,delay,record,ranges):
    """On the radial line, the difference of the two spherical TX distances
    has its only interior stationary point at x=0. Thus the extrema on the
    4N-point virtual TX aperture occur at the center pair or the ends.
    Check the residual from muss's cubic interpolation over all 4N TX points.
    """
    n=len(ELEMENTS)
    sample=np.linspace(0,n-1,4*n)
    xx=utils.interp1(ELEMENTS,sample,'cubic')
    tau=utils.interp1(delay,sample,'spline')
    k=np.array([0,2*n-1,2*n,4*n-1])
    theta=np.deg2rad(angle)
    r=np.r_[ranges[::max(1,len(ranges)//157)],.999999999,1.,1.000000001,ranges[-1]]
    z=r[:,None]*np.cos(theta)
    d=np.hypot(r[:,None]*np.sin(theta)-xx,z)/C + tau
    delta=float(np.max(np.abs(d[:,k].min(axis=1)-d.min(axis=1)))*FS)
    if delta>1e-6:
        raise ValueError(f"TX radial extremum shortcut failed: {delta} samples")
    return xx[k],tau[k],delta


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,default=4)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    set_num_threads(args.threads)
    source=json.loads((args.source/'contract.json').read_text(encoding='utf8'))
    inputs=source['input']
    def array(name):
        return np.load(inputs[name]['path'],mmap_mode='r')
    record=Record(FS,source['nfft'],FC,t0=source['t0_s'])
    all_angles=centered_grid(-45,45,.0625)
    delay=steering(all_angles)
    ranges=centered_grid(.4,1.5,.00003125)
    x=centered_grid(-.06,.06,.00003125)
    z=centered_grid(.94,1.06,.00003125)
    contract=dict(shape=source['shape'],initial_run=str(args.source.resolve()),
                  initial_manifest_sha256=sha256(args.source/'manifest.json'),source=inputs,
                  refinement='native direct DAS on each new angular, range, x and z lattice; bilinear/linear remap to every fine node; original spatial and angular test failures retained',
                  lattice=dict(angle_deg=.0625,range_mm=.03125,tfm_xy_mm=.03125),
                  nominal_scan='361 beams at 0.25 degrees; additional angles solely for sampling controls',
                  clock_and_beamforming=source,
                  source_sha256={s:sha256(Path(__file__).with_name(s)) for s in
                                 ['recon_core.py','recon_scene.py','recon_refine.py']})
    dump(args.out/'contract.json',contract)
    np.savez(args.out/'axes.npz',angle_deg=all_angles,range_m=ranges,x_m=x,z_m=z)
    base_rf=np.load(args.source/'focused_rf.npy',mmap_mode='r')
    h=np.ascontiguousarray(array('H.npy').transpose(2,0,1))
    bins=frequency_indices(record,array('frequencies_hz.npy'))
    extra=np.lib.format.open_memmap(args.out/'additional_focused_rf.npy','w+',np.float32,
                                     (len(all_angles)//2,128,record.nfft))
    for first in range(0,len(extra),16):
        end=min(first+16,len(extra))
        extra[first:end]=focus_rf(h,bins,record,delay[2*first+1:2*end:2])
    extra.flush()
    del h
    sector=np.lib.format.open_memmap(args.out/'sector.npy','w+',np.float32,
                                      (len(ranges),len(all_angles)),fortran_order=True)
    max_tx=0.
    for j,angle in enumerate(all_angles):
        rf=(extra if j%2 else base_rf)[j//2]
        iq=full_analytic(rf,record)
        xx,tau,delta=tx_extrema(angle,delay[j],record,ranges)
        max_tx=max(max_tx,delta)
        sector[:,j]=scan_line(iq,ranges,np.deg2rad(angle),xx,tau,ELEMENTS,
                              record.pulse_center*FS)
        if j%200==0:
            print(f'fine sector {j+1}/{len(all_angles)}',flush=True)
    sector.flush()
    del extra,base_rf,iq
    native=np.load(args.source/'sector.npy',mmap_mode='r')
    reproduce=float(np.linalg.norm(native-sector[::4,::2])/np.linalg.norm(native))
    if reproduce>1e-6:
        raise ValueError(f'Grid nesting mismatch, relative L2 {reproduce}')
    sector_s=time.perf_counter()-start
    analytic=fmc_analytic(array('rf.npy'),record)
    print('fine TFM ROI',flush=True)
    image=tfm(analytic,x,z,record)
    np.save(args.out/'tfm.npy',image)
    base_tfm=np.load(args.source/'tfm.npy',mmap_mode='r')
    tfm_match=float(np.linalg.norm(image[::4,::4]-base_tfm)/np.linalg.norm(base_tfm))
    if tfm_match>1e-6:
        raise ValueError(f'TFM nesting mismatch, relative L2 {tfm_match}')
    result=dict(max_tx_interpolation_discrepancy_samples=max_tx,
                original_sector_grid_relative_l2=reproduce,original_tfm_grid_relative_l2=tfm_match,
                angle_0125_to_00625_deg=refinement(sector[:,::2],sector,1),
                range_0125_to_00625_mm=refinement(sector[::4,::4],sector[::2,::4],0),
                range_00625_to_003125_mm=refinement(sector[::2,::4],sector[:,::4],0),
                tfm_0125_to_00625_mm=xy_refinement(image[::4,::4],image[::2,::2]),
                tfm_00625_to_003125_mm=xy_refinement(image[::2,::2],image),
                focused_peak_361=peak(sector[:,::4],ranges,all_angles[::4]),
                focused_peak_721=peak(sector[:,::2],ranges,all_angles[::2]),
                focused_peak_1441=peak(sector,ranges,all_angles),
                tfm_peak_00625_mm=peak(image[::2,::2],z[::2],x[::2]),tfm_peak_003125_mm=peak(image,z,x),
                wall_s=dict(fine_sector=sector_s,tfm_and_metrics=time.perf_counter()-start-sector_s))
    dump(args.out/'summary.json',result)
    print(result,flush=True)
    print('verified',archive(args.out,'contract.json'),flush=True)


if __name__=='__main__':
    main()
