"""Independent analytic point-clock checks of signed RF, focused DAS and TFM."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import time

os.environ.setdefault('NUMBA_CACHE_DIR',str(Path(__file__).resolve().parents[2]/'.scratch'/'meter-recon-numba'))

import numpy as np
from numba import set_num_threads
from scipy.fft import irfft
from scipy.signal import hilbert
from muss.recon.dasmtx import dasmtx
from muss.recon.common import ImageGrid
from muss.recon.fmc2d_das import (Fmc2dDasSpecificModeParam, fmc2d_das_specific_mode_create,
                                  fmc2d_das_specific_mode_exec)

from recon_core import (C, FS, FC, ELEMENTS, FULL_N, Record, archive, centered_grid,
                        dump, focus_rf, full_analytic, param_for_scan, sector_line, sha256,
                        steering, tfm_grid)


def gaussian(t, record):
    phase = t-record.pulse_center
    return np.exp(-.5*(2*np.pi*record.sigma_frequency*phase)**2)*np.cos(2*np.pi*FC*phase)


def true_fmc(record, distances):
    """Evaluate the continuous pulse directly for every ordered center-port pair."""
    out = np.empty((record.nfft,len(distances),len(distances)), dtype=np.float32)
    for tx, incident in enumerate(distances):
        t = record.time[:, None] - (distances+incident)/C
        out[:, :, tx] = gaussian(t,record)/(distances*incident)
    return out


def projected_point_rf(record, acoustic_legs, delay):
    # Separate exact point legs allow testing all 128 channels and many angles
    # without physically building 721 copies of a rank-one tensor.
    transmit = np.exp(2j*np.pi*record.frequencies[:,None]*delay[None,:])
    sent = np.mean(acoustic_legs*transmit, axis=1)
    return irfft((sent[:, None]*acoustic_legs).conj()*record.pulse_spectrum()[:,None],
                 n=record.nfft, axis=0).T


def reference_api(record, distances, rf, focused_rf, delay, angle, r):
    # Small physical sub-aperture for the memory-intensive reference implementation.
    ids = np.arange(60,68)
    elements = ELEMENTS[ids]
    xs = centered_grid(-.001,.001,.00025)+r*np.sin(np.deg2rad(angle))
    zs = centered_grid(-.001,.001,.00025)+r*np.cos(np.deg2rad(angle))
    full_time = np.arange(FULL_N)/FS - record.pulse_center
    sub = np.zeros((FULL_N,8,8), dtype=np.float32)
    begin = round(record.t0*FS)
    sub[begin:begin+record.nfft] = rf[:,ids[0]:ids[-1]+1,ids[0]:ids[-1]+1]
    grid = ImageGrid(hx=len(xs)*.00025, hz=len(zs)*.00025, dx=.00025, dz=.00025,
                     px=np.mean(xs), pz=np.mean(zs))
    p = Fmc2dDasSpecificModeParam(np.column_stack([elements,np.zeros(8)]), [C], full_time, grid)
    h = fmc2d_das_specific_mode_create(p)
    actual = fmc2d_das_specific_mode_exec(h, sub, normalize=False).copy()
    iq = np.ascontiguousarray(hilbert(sub.astype(float),axis=0).transpose(2,1,0))
    fast = tfm_grid(iq, xs, zs, elements, record.pulse_center*FS, FS)
    angles = np.deg2rad(angle)
    ranges = centered_grid(r-.002,r+.002,.000125)
    p = param_for_scan()
    p.t0 = np.array([[ -record.pulse_center ]])
    d = dasmtx(np.array([FULL_N,128]), ranges*np.sin(angles), ranges*np.cos(angles),
               delay, p, 'linear')
    analytic = full_analytic(focused_rf,record)
    actual_scan = np.abs(d @ analytic.ravel())
    adapted_scan = sector_line(analytic, ranges, angle, delay, record)
    return dict(tfm_muss_full_clock_subarray_n=8,
                tfm_relative_l2=float(np.linalg.norm(actual-fast)/np.linalg.norm(actual)),
                focused_muss_full_clock_aperture_n=128,
                focused_relative_l2=float(np.linalg.norm(actual_scan-adapted_scan) /
                                           np.linalg.norm(actual_scan)))


def point(out, r, angle, compare_api):
    start = time.perf_counter()
    x, z = r*np.sin(np.deg2rad(angle)), r*np.cos(np.deg2rad(angle))
    d = np.hypot(x-ELEMENTS,z)
    record = Record(FS,2048,FC,t0=round((2*r/C-46e-6)*FS)/FS)
    rf = true_fmc(record,d)
    # The analytic transform is linear: keeping every complex trace through
    # interpolation/summation and taking its magnitude last preserves phase.
    iq = np.empty((128,128,record.nfft),dtype=np.complex64)
    for tx in range(128):
        iq[tx] = full_analytic(rf[:,:,tx].T, record,local_only=True)
    xs = x + centered_grid(-.003,.003,.000125)
    zs = z + centered_grid(-.003,.003,.000125)
    local = tfm_grid(iq, xs,zs,ELEMENTS,(record.pulse_center-record.t0)*FS,FS)
    j,i = np.unravel_index(np.argmax(local),local.shape)

    legs = np.exp(2j*np.pi*record.frequencies[:,None]*d[None,:]/C)/d[None,:]
    angles = centered_grid(max(-45,angle-2),min(45,angle+2),.125)
    ranges = centered_grid(r-.003,r+.003,.000125)
    delays = steering(angles)
    scan = np.empty((len(ranges),len(angles)))
    selected_rx = np.array([0,63,127])
    for k,(look,delay) in enumerate(zip(angles,delays)):
        signal = projected_point_rf(record,legs,delay)
        scan[:,k] = sector_line(full_analytic(signal,record),ranges,look,delay,record)
        if look == angle:
            direct = np.stack([np.mean(gaussian(record.time[:,None]-delay-(dj+d)/C,record)
                                       /(dj*d),axis=1) for dj in d[selected_rx]])
            # The design excludes DC. Remove the same known DFT component for
            # comparison with the rFFT reconstruction of the continuous pulse.
            direct -= direct.mean(axis=1,keepdims=True)
            native = signal[selected_rx]
            analytic_vs_spectral = float(np.linalg.norm(direct-native)/np.linalg.norm(direct))
            focused_reference = signal
            onaxis_delay = delay
    ir,ia = np.unravel_index(scan.argmax(),scan.shape)
    peak_id = np.argmax(np.abs(rf[:,63,63]))
    pulse_error = float(record.time[peak_id]-(2*d[63]/C+record.pulse_center))
    result = dict(radius_m=r, steering_deg=angle, target_xz_m=[float(x),float(z)],
                  physical_points='isotropic unit-strength point with 1/(d_tx d_rx) spreading',
                  actual_channel_count=128**2, sector_peak_angle_deg=float(angles[ia]),
                  sector_peak_range_m=float(ranges[ir]), tfm_peak_xz_m=[float(xs[i]),float(zs[j])],
                  tfm_peak_error_m=float(np.hypot(xs[i]-x,zs[j]-z)),
                  rf_ch63_sample_peak_error_seconds=pulse_error,
                  independent_focused_rf_relative_l2=analytic_vs_spectral,
                  local_start_s=record.t0, local_samples=record.nfft)
    if compare_api:
        result['muss_api_comparison'] = reference_api(record,d,rf,focused_reference,onaxis_delay,angle,r)
        # The production full tensor multiply must reproduce independent direct
        # time-domain evaluation on the complete physical TX aperture.
        bins = np.arange(1,len(record.frequencies)-1)
        H = legs[bins,:,None] * legs[bins][:,None,selected_rx]
        product = focus_rf(H,bins,record,onaxis_delay[None])[0]
        result['full_matrix_drive_relative_l2'] = float(np.linalg.norm(product-direct) /
                                                        np.linalg.norm(direct))
    np.savez_compressed(out/f'point-r{round(1000*r)}-a{angle:+g}.npz',ranges_m=ranges,
                        angles_deg=angles,sector_envelope=scan,x_m=xs,z_m=zs,tfm_envelope=local,
                        absolute_time_s=record.time,rx_ids=selected_rx,
                        focused_rx_signed=focused_reference[selected_rx],
                        fmc_tx63_rx_signed=rf[:,selected_rx,63].T)
    result['wall_s'] = time.perf_counter()-start
    api = result.get('muss_api_comparison',{})
    result['checks_pass'] = bool(abs(angles[ia]-angle) <= .125 and
                                 abs(ranges[ir]-r) <= .000126 and
                                 result['tfm_peak_error_m'] <= .000251 and
                                 abs(pulse_error) <= .5/FS and analytic_vs_spectral < .001 and
                                 result.get('full_matrix_drive_relative_l2',0) < .001 and
                                 max(api.get('tfm_relative_l2',0),api.get('focused_relative_l2',0)) < 1e-6)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--threads',type=int,default=4)
    args = p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    set_num_threads(args.threads)
    contract = dict(steering_angles_deg=[-45,-30,0,30,45], off_focus_radius_m=[.7,1.3],
                    full_rf_duration_s=FULL_N/FS, fs_hz=FS, c_m_s=C,
                    pulse_center_s=Record(FS,2048,FC).pulse_center,
                    reconstruction='muss txdelay; full receive aperture; first-arrival focused TX; per-pair direct TFM; linear analytic RF interpolation',
                    criteria='sector peak within 0.125 deg and 0.125 mm; local TFM within 0.251 mm; signed peak within half a sample; independent drive RMS error <0.1%; muss API agreement <1e-6',
                    source_sha256={s:sha256(Path(__file__).with_name(s)) for s in
                                   ('recon_core.py','recon_controls.py')})
    dump(args.out/'contract.json',contract)
    results = []
    for r,angle in [(1.,0),(.7,0),(1.3,0),(1.,-30),(1.,30),(1.,-45),(1.,45)]:
        row = point(args.out,r,angle,(r==1. and angle==0))
        dump(args.out/f'point-r{round(1000*r)}-a{angle:+g}.json',row)
        print(row,flush=True)
        results.append(row)
    dump(args.out/'summary.json',dict(rows=results,all_pass=all(a['checks_pass'] for a in results)))
    print('verified', archive(args.out,'contract.json'),flush=True)


if __name__ == '__main__':
    main()
