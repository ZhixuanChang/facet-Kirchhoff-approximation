"""Exterior pressure for the manuscript's reciprocal S kernel in homogeneous water."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import roots_legendre

try:
    from .geometry import inside_target, surface_rule
except ImportError:
    from geometry import inside_target, surface_rule


C = 1500.
RHO = 1000.
FC = 2.e6
SIGMA = .6 * FC / (2 * np.sqrt(2 * np.log(2)))
PULSE_CENTER = 6 / (2 * np.pi * SIGMA)
ELEMENTS = (np.arange(128) - 63.5) * .00030
EVENTS = ["element-63", "beam-180"]


def ports(indices, order):
    """Tensor Gauss points in a 0.25 by 10 mm rectangle, weights sum to one."""
    qx, wx = roots_legendre(order[0])
    qy, wy = roots_legendre(order[1])
    dx, dy = np.meshgrid(qx * .000125, qy * .005, indexing='ij')
    points = np.zeros((len(indices), dx.size, 3))
    points[:, :, 0] = ELEMENTS[indices, None] + dx.ravel()
    points[:, :, 1] = dy.ravel()
    return points, np.outer(wx, wy).ravel() / 4


def delays():
    distance = np.hypot(1., ELEMENTS)
    return (distance.max() - distance) / C


def weighted_legs(surface, normals, points, weights, frequency, delay):
    """Return illuminated Green and full outward derivative (no density scaling)."""
    d = surface[None] - points[:, None]
    r = np.linalg.norm(d, axis=-1)
    cosine = np.einsum('qni,ni->qn', d, normals) / r
    g = np.exp(2j * np.pi * frequency * (r / C + delay[:, None])) / r
    return (weights @ (g * (cosine < 0)),
            weights @ (g * cosine * (2j * np.pi * frequency / C - 1 / r)))


def direct(shape, order, aperture_order, observers, frequencies, facet=None):
    """Independent FP64 frequency-domain check, including finite transmitted apertures."""
    if np.any(inside_target(shape, observers)):
        raise ValueError('Field observers must be outside the solid')
    if facet is None:
        p, n, area = surface_rule(shape, order)
    else:
        p, n, area = facet
    tx, w = ports(np.arange(128), aperture_order)
    txf = tx.reshape(-1, 3)
    txw = np.tile(w / 128, 128)
    txd = np.repeat(delays(), len(w))
    out = np.zeros((2, len(observers), len(frequencies)), complex)
    inc = np.empty_like(out)
    for fi, f in enumerate(frequencies):
        for event, (sources, weights, delay) in enumerate([
                (tx[63], w, np.zeros_like(w)), (txf, txw, txd)]):
            for offset in range(0, len(p), 128):
                pos, normal, a = p[offset:offset+128], n[offset:offset+128], area[offset:offset+128]
                light, deriv = weighted_legs(pos, normal, sources, weights, f, delay)
                delta = pos[None] - observers[:, None]
                r = np.linalg.norm(delta, axis=-1)
                cosine = np.einsum('oni,ni->on', delta, normal) / r
                g = np.exp(2j * np.pi * f * r / C) / r
                out[event, :, fi] += (g * (cosine * (2j*np.pi*f/C - 1/r) * light
                    + (cosine < 0) * deriv)) @ a
            distances = np.linalg.norm(observers[:, None] - sources[None], axis=-1)
            if np.any(distances == 0):
                inc[event, :, fi] = np.nan  # Coplanar sources are outside the background probe control.
            else:
                inc[event, :, fi] = ((np.exp(2j*np.pi*f*(distances/C+delay))
                                      / distances) @ weights) * RHO / (4*np.pi)
    return inc, out * RHO / (4*np.pi)**2


def pulse(f, fs, t0=0.):
    amplitude = np.exp(-.5*((f - FC)/SIGMA)**2) + np.exp(-.5*((f + FC)/SIGMA)**2)
    amplitude *= fs / (2 * SIGMA * np.sqrt(2*np.pi))
    digital = amplitude * np.exp(-2j*np.pi*f*(PULSE_CENTER - t0))
    digital[(f == 0) | (f == fs / 2)] = 0
    return digital


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, record):
    with Path(path).open('x', encoding='utf8') as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write('\n')


def seal(directory):
    files = sorted(p for p in directory.rglob('*') if p.is_file())
    entries = {p.relative_to(directory).as_posix(): [p.stat().st_size, digest(p)] for p in files}
    write_json(directory/'manifest.json', entries)
    verify(directory)


def verify(directory):
    records = json.loads((directory/'manifest.json').read_text())
    names = {p.relative_to(directory).as_posix() for p in directory.rglob('*') if p.is_file()}
    if names != set(records) | {'manifest.json'}:
        raise ValueError('Run manifest count or inventory mismatch')
    for name, (size, checksum) in records.items():
        p = directory/name
        if p.stat().st_size != size or digest(p) != checksum:
            raise ValueError(f'Run manifest hash/size mismatch: {name}')


def pilot(output):
    output.mkdir(parents=True, exist_ok=False)
    positions = np.array([[0,0,.95], [.01,0,.96], [0,0,.75], [0,0,.25]])
    frequencies = np.array([1.4e6, 2.e6, 2.6e6])
    elapsed = []
    for order in (12, 24):
        tick = time.perf_counter()
        inc, scat = direct('sphere', order, (2, 3), positions, frequencies)
        elapsed.append(time.perf_counter()-tick)
        np.savez(output/f'order-{order}.npz', p_inc=inc, p_S=scat, points_m=positions,
                 frequency_hz=frequencies, events=EVENTS)
    write_json(output/'run.json', dict(stage='bounded direct complex-pressure pilot', events=EVENTS,
        surface_orders=[12,24], aperture_order=[2,3], seconds=elapsed, host=platform.node(),
        status='feasibility only; coarse surface quadrature', source_sha256=digest(__file__)))
    seal(output)
    print(json.dumps(dict(directory=str(output), seconds=elapsed)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    pilot(parser.parse_args().output)
