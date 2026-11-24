"""CPU reconstruction of the meter-scale linear-array acquisition in SI units.

Use the muss Python environment. Signed RF stays on its absolute trigger
clock. The reconstruction time origin is adjusted by the known pulse center.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

# Compiling cached functions imported from a read-only muss checkout requires a
# writable cache. Use this workspace's ignored scratch directory.
os.environ.setdefault('NUMBA_CACHE_DIR',str(Path(__file__).resolve().parents[2]/'.scratch'/'meter-recon-numba'))

import numpy as np
from numba import njit, prange
from scipy.fft import irfft
from scipy.signal import hilbert

from muss.recon.txdelay import txdelay
from muss.sim._layered_facet_plan import Record
from muss.tools import utils


C = 1500.
FS = 20_000_000.
FC = 2_000_000.
PITCH = .00030
ELEMENTS = (np.arange(128) - 63.5) * PITCH
FULL_N = 42000


def centered_grid(begin, end, step):
    n = round((end-begin)/step)
    if not np.isclose(n*step, end-begin, rtol=0., atol=1e-12):
        raise ValueError("Grid bounds must be separated by whole sampling steps.")
    return np.linspace(begin, end, n+1)


def param_for_scan(count=128):
    return utils.Param(Nelements=count, pitch=PITCH, c=C, radius=np.inf,
                       fs=FS, fc=FC, fnumber=0)


def steering(angles):
    radians = np.deg2rad(np.asarray(angles))
    return txdelay(np.sin(radians), np.cos(radians), param_for_scan())


def frequency_indices(record, frequencies):
    inds = np.rint(frequencies*record.nfft/record.fs).astype(int)
    if (not np.all(np.diff(inds) > 0) or inds[0] <= 0 or inds[-1] >= record.nfft//2
            or not np.allclose(record.frequencies[inds], frequencies, rtol=0., atol=1e-6)):
        raise ValueError("Expected ordered, interior native rFFT bins in Hz.")
    return inds


def focus_rf(acoustic_by_frequency, indices, record, delays):
    """Inputs [f,tx,rx], output [beam,rx,t]. Linear drives sum to one."""
    f = record.frequencies[indices]
    digital_weights = np.exp(-2j*np.pi*f[:, None, None]*delays[None, :, :])
    digital_weights = np.asarray(digital_weights / delays.shape[1], dtype=np.complex64)
    spectrum = digital_weights @ acoustic_by_frequency.conj()
    spectrum *= record.pulse_spectrum()[indices, None, None]
    bins = np.zeros((delays.shape[0], acoustic_by_frequency.shape[2],
                     record.nfft//2 + 1), dtype=np.complex64)
    bins[:, :, indices] = spectrum.transpose(1, 2, 0)
    return irfft(bins, n=record.nfft, axis=-1)


def full_analytic(rf_rx_time, record, *, local_only=False):
    """Hilbert transform after placing unchanged signed samples on 0–2.1 ms clock."""
    start = round(record.t0*record.fs)
    if (abs(start - record.t0*record.fs) > 1e-7 or start < 0
            or start + record.nfft > FULL_N):
        raise ValueError("RF must lie on the declared 2.1 ms acquisition clock.")
    frame = np.zeros((len(rf_rx_time), FULL_N), dtype=rf_rx_time.dtype)
    frame[:, start:start + record.nfft] = rf_rx_time
    analytic = hilbert(frame, axis=-1)
    if local_only:
        return np.ascontiguousarray(analytic[:, start:start + record.nfft])
    return analytic


def fmc_analytic(rf, record):
    """Make a contiguous analytic RF slice for the local TFM ROI."""
    if rf.shape != (record.nfft, len(ELEMENTS), len(ELEMENTS)):
        raise ValueError("FMC RF axes must be [time,receiver,transmitter].")
    iq = np.empty((len(ELEMENTS),len(ELEMENTS),record.nfft), dtype=np.complex64)
    for tx_index in range(len(ELEMENTS)):
        iq[tx_index] = full_analytic(rf[:, :, tx_index].T, record, local_only=True)
    return iq


@njit(parallel=True, cache=True)
def tfm_grid(iq, xs, zs, elements, sample_offset, fs):
    """Uniform-time, direct/direct full-aperture linear DAS. Output [z,x]."""
    out = np.empty((len(zs),len(xs)))
    nt = iq.shape[2]
    ns = len(elements)
    for iz in prange(len(zs)):
        tof = np.empty((ns,len(xs)))
        for i in range(ns):
            for ix in range(len(xs)):
                tof[i,ix] = np.sqrt((xs[ix]-elements[i])**2 + zs[iz]**2) * (fs/C)
        acc = np.zeros(len(xs), dtype=np.complex128)
        for i in range(ns):
            for j in range(ns):
                for ix in range(len(xs)):
                    tick = tof[i,ix]+tof[j,ix]+sample_offset
                    if 0 <= tick < nt-1:
                        t = int(tick)
                        acc[ix] += iq[i,j,t] + (tick-t)*(iq[i,j,t+1]-iq[i,j,t])
        out[iz] = np.abs(acc)
    return out


def tfm(iq, xs, zs, record, elements=ELEMENTS):
    """Require the entire TFM grid to be supported by the retained IQ slice."""
    if (2*np.min(zs)/C + record.pulse_center < record.t0 or
            2*np.hypot(np.max(np.abs(xs))+np.max(np.abs(elements)), np.max(zs))/C
            + record.pulse_center >= record.t0 + (record.nfft-1)/FS):
        raise ValueError("TFM pixels extend outside the absolute-time analytic RF slice.")
    return tfm_grid(iq, xs, zs, elements, (record.pulse_center-record.t0)*FS, FS)


@njit(cache=True)
def scan_line(iq, ranges, theta, tx_x, tx_delay, elements, pulse_tick):
    """muss dasmtx first-arrival TX and full-aperture dynamic RX, f-number zero."""
    out = np.empty(len(ranges))
    for ir in range(len(ranges)):
        x, z = ranges[ir]*np.sin(theta), ranges[ir]*np.cos(theta)
        tx_distance = np.inf
        for i in range(len(tx_x)):
            tx_distance = min(tx_distance, tx_delay[i]*C + np.sqrt((x-tx_x[i])**2+z*z))
        acc = 0j
        for j in range(len(elements)):
            tick = (tx_distance+np.sqrt((x-elements[j])**2+z*z))*(FS/C) + pulse_tick
            if 0 <= tick < iq.shape[1]-1:
                t = int(tick)
                acc += iq[j,t] + (tick-t)*(iq[j,t+1]-iq[j,t])
        out[ir] = abs(acc)
    return out


def sector_line(iq_full, ranges, angle, delay, record, elements=ELEMENTS):
    # Match the muss dasmtx cubic interpolation of the physical TX aperture.
    sample = np.linspace(0, len(elements)-1, 4*len(elements))
    tx_x = utils.interp1(elements, sample, 'cubic')
    tx_delay = utils.interp1(delay, sample, 'spline')
    return scan_line(iq_full, ranges, np.deg2rad(angle), tx_x, tx_delay,
                     elements, record.pulse_center*record.fs)


def refinement(coarse, fine, axis):
    """Evaluate coarse piecewise-linear samples at fine nodes, including midpoints."""
    small = np.moveaxis(coarse, axis, 0)
    large = np.moveaxis(fine, axis, 0)
    if (large.shape[0] != 2*small.shape[0]-1
            or large.shape[1:] != small.shape[1:]):
        raise ValueError("Refinement must use coincident endpoints and a 2x lattice.")
    even = np.linalg.norm(small-large[::2])
    odd = np.linalg.norm((small[:-1]*.5+small[1:]*.5)-large[1::2])
    err = float(np.hypot(even,odd)/np.linalg.norm(large))
    return dict(relative_l2=err, passes_1pct=(err <= .01))


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def dump(path, value):
    with Path(path).open('x', encoding='utf8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def archive(out, contract):
    entries = []
    for p in sorted(out.rglob('*')):
        if p.is_file():
            entries.append(dict(path=p.relative_to(out).as_posix(), bytes=p.stat().st_size,
                                sha256=sha256(p), status='generated', contract=contract))
    manifest = out/'manifest.json'
    dump(manifest, entries)
    verify(out)
    return len(entries), sha256(manifest)


def verify(out):
    manifest = out/'manifest.json'
    rows = json.loads(manifest.read_text(encoding='utf8'))
    expected = {r['path'] for r in rows}
    actual = {p.relative_to(out).as_posix() for p in out.rglob('*')
              if p.is_file() and p != manifest}
    if actual != expected or len(rows) != len(expected):
        raise ValueError("Archive file inventory mismatch.")
    for r in rows:
        p = out/r['path']
        if p.stat().st_size != r['bytes'] or sha256(p) != r['sha256']:
            raise ValueError(f"Size/hash mismatch for {p}")
