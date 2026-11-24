"""Reconstruct one complete target, keeping all 721 focused events and RF axes.

Run once per completed channel solve in a fresh output directory. Record the
source solve's qualification status separately from reconstruction stability.
"""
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
from scipy.fft import irfft

from recon_core import (C, FS, FC, ELEMENTS, FULL_N, Record, archive, centered_grid,
                        dump, fmc_analytic, focus_rf, frequency_indices, full_analytic,
                        refinement, sector_line, sha256, steering, tfm)


def xy_refinement(coarse, fine):
    interpolated = np.empty_like(fine)
    interpolated[::2,::2] = coarse
    interpolated[::2,1::2] = .5*(coarse[:,:-1]+coarse[:,1:])
    interpolated[1::2] = .5*(interpolated[:-1:2]+interpolated[2::2])
    err = float(np.linalg.norm(interpolated-fine)/np.linalg.norm(fine))
    return dict(relative_l2=err, passes_1pct=(err<=.01))


def peak(values, row, col):
    i,j = np.unravel_index(np.argmax(values),values.shape)
    return dict(row=float(row[i]),column=float(col[j]),amplitude=float(values[i,j]))


def ringdown(rf):
    """Largest per-channel RMS fraction in the first/last 5 us of the local window."""
    n = round(5e-6*FS)
    total = np.sum(np.square(rf,dtype=np.float64),axis=-1)
    ends = np.sum(np.square(rf[...,:n],dtype=np.float64),axis=-1)
    ends += np.sum(np.square(rf[...,-n:],dtype=np.float64),axis=-1)
    ratio = np.zeros_like(ends)
    np.divide(ends,total,out=ratio,where=total>0)
    return float(np.sqrt(ratio.max()))


def cross_check_rf(H, indices, rf, record):
    # Check all ordered pairs. Decode H independently before accepting the clocks,
    # sign, axes and scaling used by the channel and reconstruction scripts.
    top = denominator = 0.
    channel_max = worst_tail = 0.
    pulse = record.pulse_spectrum()[indices]
    for tx in range(len(ELEMENTS)):
        spectrum = np.zeros((len(ELEMENTS),record.nfft//2+1),dtype=np.complex128)
        spectrum[:,indices] = H[tx].conj()*pulse
        expected = irfft(spectrum,n=record.nfft)
        actual = rf[:,:,tx].T
        worst_tail = max(worst_tail,ringdown(actual))
        residual = np.sum((expected-actual)**2,axis=1)
        energy = np.sum(expected**2,axis=1)
        if np.any((energy==0)&(residual!=0)):
            raise ValueError("Nonzero signed FMC from a zero reference channel.")
        ratio = np.zeros_like(energy)
        np.divide(residual,energy,out=ratio,where=energy>0.)
        top += residual.sum()
        denominator += energy.sum()
        channel_max = max(channel_max,float(np.sqrt(np.max(ratio))))
    if denominator <= 0 or not np.isfinite(top+denominator):
        raise ValueError("No finite nonzero complete FMC evidence.")
    result = dict(global_relative_l2=float(np.sqrt(top/denominator)),
                  max_channel_relative_l2=channel_max,
                  max_channel_first_last_5us_rms_fraction=worst_tail)
    if channel_max > 1e-4:
        raise ValueError(f"RF is inconsistent with the spectral input: {result}")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--h',type=Path,required=True)
    p.add_argument('--rf',type=Path,required=True)
    p.add_argument('--frequencies',type=Path,required=True)
    p.add_argument('--t0',type=float,required=True)
    p.add_argument('--shape',choices=['sphere','cylinder','ovoid'],required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--block',type=int,default=16)
    args = p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    begin = time.perf_counter()
    set_num_threads(args.threads)
    rf = np.load(args.rf,mmap_mode='r',allow_pickle=False)
    H = np.load(args.h,mmap_mode='r',allow_pickle=False)
    freq = np.load(args.frequencies,allow_pickle=False)
    if H.shape != (128,128,len(freq)) or rf.shape[1:] != (128,128):
        raise ValueError("Mismatched frequency or port axes.")
    record = Record(FS,rf.shape[0],FC,bandwidth=60.,t0=args.t0)
    bins = frequency_indices(record,freq)
    meta_path = args.h.parent/'metadata.json'
    metadata = json.loads(meta_path.read_text(encoding='utf8'))
    required = dict(shape=args.shape, H_axes=['TX','RX','frequency'], RF_axes=['time','RX','TX'],
                    t0_s=args.t0, fs_hz=FS, nfft=record.nfft, dc_included=False,
                    nyquist_included=False, H_phase='absolute acoustic exp(+ikR); no pulse or receive response')
    if (any(metadata[k]!=v for k,v in required.items()) or
            not np.isclose(metadata['pulse_center_s'],record.pulse_center,rtol=1e-13,atol=0)):
        raise ValueError("Channel metadata is incompatible with the reconstruction contract.")
    angles = centered_grid(-45,45,.125)
    delays = steering(angles)
    ranges = centered_grid(.4,1.5,.000125)
    xs = centered_grid(-.06,.06,.000125)
    zs = centered_grid(.94,1.06,.000125)
    source = {p.name:dict(path=str(p.resolve()),sha256=sha256(p)) for p in
              (args.h,args.rf,args.frequencies,meta_path)}
    contract = dict(shape=args.shape,input=source,full_clock_n=FULL_N,fs_hz=FS,
                    c_m_s=C,fc_hz=FC,bandwidth_percent=60.,nfft=record.nfft,t0_s=args.t0,
                    pulse_peak_s=record.pulse_center,
                    outside_stored_window='zero-extension of signed RF onto a 0–2.1 ms nominal trigger record',
                    analytic='Hilbert transform along full zero-extended receive trace before coherent interpolation and sum',
                    tfm='128 x 128 ordered paths; no aperture mask or apodization; unit receive weight; linear interpolation at (d_tx + d_rx)/c + t_peak; return abs(sum)',
                    focused='muss txdelay to 1 m on each ray, equal 1/128 drives; muss dasmtx interpolation of delay profile (4N), min over transmit arrivals and dynamic full RX; abs(sum), linear interpolation',
                    ranges='0.4 to 1.5 m inclusive',roi='x=-60 to +60 mm and z=0.94 to 1.06 m inclusive',
                    axes=dict(focused_rf='[beam (−45° to +45° by 0.125°),receiver,local time]',sector='[range,beam]',tfm='[z,x]'),
                    refinement='linear/bilinear interpolation of native coarse values to every fine node, endpoint inclusive. Coarse lattice is the even-index subgrid of direct calculations',
                    input_status='qualification recorded by the source channel campaign',
                    source_sha256={s:sha256(Path(__file__).with_name(s))
                                   for s in ('recon_core.py','recon_scene.py')})
    dump(args.out/'contract.json',contract)
    fmc_check = cross_check_rf(H,bins,rf,record)
    print('FMC all-pair clock and amplitude cross-check',fmc_check,flush=True)
    np.savez(args.out/'axes.npz',angle_deg=angles,range_m=ranges,x_m=xs,z_m=zs,
             local_time_s=record.time,delay_s=delays,frequency_hz=freq)
    fmc_check_s = time.perf_counter()-begin
    Hf = np.ascontiguousarray(H.transpose(2,0,1))
    focused = np.lib.format.open_memmap(args.out/'focused_rf.npy','w+',np.float32,
                                       (len(angles),128,record.nfft))
    sector = np.empty((len(ranges),len(angles)),dtype=np.float32)
    max_focused_tail = 0.
    for first in range(0,len(angles),args.block):
        end = min(first+args.block,len(angles))
        block = focus_rf(Hf,bins,record,delays[first:end])
        max_focused_tail = max(max_focused_tail,ringdown(block))
        focused[first:end] = block
        for j in range(first,end):
            iq = full_analytic(block[j-first],record)
            sector[:,j] = sector_line(iq,ranges,angles[j],delays[j],record)
        if first%(8*args.block) == 0:
            print(f'focused events {end}/{len(angles)}',flush=True)
    focused.flush()
    np.save(args.out/'sector.npy',sector)
    np.savez(args.out/'representative_rf.npz',local_time_s=record.time,
             focused_beam_deg=np.array(0.),focused_signed=focused[len(angles)//2].T,
             fmc_tx=np.array(63),fmc_signed=rf[:,:,63],rx_x_m=ELEMENTS)
    focused_s = time.perf_counter()-begin-fmc_check_s
    del Hf, block, focused, iq
    print('starting full TFM ROI',flush=True)
    analytic_fmc = fmc_analytic(rf,record)
    tfm_map = tfm(analytic_fmc,xs,zs,record)
    np.save(args.out/'tfm.npy',tfm_map)
    coarse_tfm = tfm_map[::2,::2]
    summary = dict(shape=args.shape, fmc= fmc_check,
                   focused_edge_rms_fraction=max_focused_tail,
                   sector_range_refinement=refinement(sector[::2,::2],sector[:,::2],0),
                   sector_angle_refinement=refinement(sector[::2,::2],sector[::2,:],1),
                   tfm_xy_refinement=xy_refinement(coarse_tfm,tfm_map),
                   sector_coarse_peak=peak(sector[::2,::2],ranges[::2],angles[::2]),
                   sector_radial_fine_peak=peak(sector[:,::2],ranges,angles[::2]),
                   sector_angular_fine_peak=peak(sector[::2,:],ranges[::2],angles),
                   tfm_coarse_peak=peak(coarse_tfm,zs[::2],xs[::2]),
                   tfm_fine_peak=peak(tfm_map,zs,xs),
                   wall_s=dict(fmc_contract_check=fmc_check_s,focused_rf_and_images=focused_s,
                               tfm_and_grid_checks=time.perf_counter()-begin-fmc_check_s-focused_s))
    if not (np.isfinite(tfm_map).all() and np.isfinite(sector).all()
            and tfm_map.max()>0 and sector.max()>0):
        raise ValueError("Invalid finite linear image envelope.")
    dump(args.out/'summary.json',summary)
    print(summary,flush=True)
    print('verified',archive(args.out,'contract.json'),flush=True)


if __name__ == '__main__':
    main()
