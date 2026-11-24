"""Compare an emitted focused wave at the surface with synthesis from FMC."""
import argparse
import json
from pathlib import Path

import numpy as np

from array_control import area_nodes, digest
from geometry import surface_rule


def run(shape, order):
    frequencies = np.round(np.array([1.4e6, 2e6, 2.6e6])*4096/20e6)*20e6/4096
    x = (np.arange(128)-63.5)*.00030
    phi = np.deg2rad([0., 30., 45.])
    rx = [0, 63, 127]
    offsets, w = area_nodes(2, 4)
    xy = np.zeros((len(x), len(w), 2))
    xy[:, :, 0] = x[:, None]
    xy += offsets
    distance = np.hypot(np.sin(phi[:, None])-x, np.cos(phi[:, None]))
    extra = distance.max(axis=1, keepdims=True)-distance
    xyz, normals, area = surface_rule(shape, order)
    emitted = np.zeros((len(phi), len(rx), len(frequencies)), complex)
    matrix = np.zeros((128, len(rx), len(frequencies)), complex)
    for start in range(0, len(area), 96):
        sel = slice(start, start+96)
        p, n = xyz[sel], normals[sel]
        dx = p[:, None, None, 0]-xy[None, :, :, 0]
        dy = p[:, None, None, 1]-xy[None, :, :, 1]
        dz = p[:, None, None, 2]
        d = np.sqrt(dx*dx+dy*dy+dz*dz)
        cosine = (dx*n[:, None, None, 0]+dy*n[:, None, None, 1]+dz*n[:, None, None, 2])/d
        base = w/(4*np.pi*d)
        for idx, f in enumerate(frequencies):
            k = 2*np.pi*f/1500
            common = np.exp(1j*k*d)*base
            der = cosine*(1j*k-1/d)
            lit = cosine < 0
            u = np.sum(common*lit, axis=2)
            du = np.sum(common*der, axis=2)
            ur = u[:, rx] * (1000*area[sel, None])
            dur = du[:, rx] * (1000*area[sel, None])
            matrix[:, :, idx] += u.T@dur + du.T@ur
            for j, delay in enumerate(extra):
                wave = np.exp(1j*k*(d+delay[None, :, None]))*(base/128.)
                drive = np.sum(wave*lit, axis=(1, 2))
                gradient = np.sum(wave*der, axis=(1, 2))
                emitted[j, :, idx] += drive@dur + gradient@ur
    phase = np.exp(2j*np.pi*frequencies[None, None, :]*extra[:, :, None]/1500)/128
    synthesized = np.einsum('btf,trf->brf', phase, matrix)
    return dict(emitted=emitted, synthesized=synthesized, frequency_hz=frequencies,
                rx=rx, steering_deg=np.rad2deg(phi))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--order', type=int, default=64)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    rows = {}
    for shape in ('sphere', 'cylinder', 'ovoid'):
        values = run(shape, a.order)
        delta = values['emitted']-values['synthesized']
        rows[shape] = dict(overall=float(np.linalg.norm(delta)/np.linalg.norm(values['emitted'])),
            largest_channel=float((np.linalg.norm(delta,axis=-1)/
                np.linalg.norm(values['emitted'],axis=-1)).max()))
        np.savez(a.output/(shape+'.npz'), **values)
    (a.output/'report.json').write_text(json.dumps(dict(comparisons=rows,
        scope='Finite-discretization linearity/sign control only', order=a.order,
        code_sha256=digest(Path(__file__))), indent=2), encoding='utf-8')
    (a.output/'manifest.json').write_text(json.dumps({f.name: dict(bytes=f.stat().st_size,
        sha256=digest(f)) for f in sorted(a.output.iterdir())}, indent=2), encoding='utf-8')
    print(json.dumps(rows, indent=2))
