"""Independent quadrature on the original indexed G4 facets."""
import functools
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
from numba import njit
from numpy.polynomial.legendre import leggauss

from bridge_common import SOURCE, case_pulse, sha
from cyl_worker import finish
from tools.facet_v2_ka_mesh import rotation
from tools.facet_v2_validation.geometry import port_rule


@functools.lru_cache(None)
def rule(q):
    x, w = leggauss(q)
    return (x+1)/2, w/2


def facet_nodes(triangles, a, order, receivers):
    """Duffy coordinates with the shortest edge as the transverse coordinate."""
    nodes = {"side": [], "cap": []}
    counts = {"side": 0, "cap": 0}
    orders = set()
    minimum = max(3, math.ceil(order / 4))
    for tri in triangles:
        normal = np.cross(tri[1]-tri[0], tri[2]-tri[0])
        jac = np.linalg.norm(normal)
        normal /= jac
        if normal @ tri.mean(axis=0) <= 0:
            raise ValueError("Invalid archive winding")
        if not ((receivers-tri[0]) @ normal > 0).any():
            continue
        label = "cap" if np.ptp(tri[:, 1]) == 0 else "side"
        counts[label] += 1
        lengths = np.linalg.norm(np.roll(tri, -1, axis=0)-tri, axis=1)
        i = lengths.argmin()
        first, second, apex = tri[[i, (i+1) % 3, (i+2) % 3]]
        q_long, q_short = [min(order, math.ceil(minimum + (order-minimum)*s/(4*a)))
                           for s in (lengths.max(), lengths.min())]
        orders.add((q_long, q_short))
        u, wu = rule(q_long)
        v, wv = rule(q_short)
        base = first + v[:, None]*(second-first)
        points = (apex + u[:, None, None]*(base-apex)).reshape(-1, 3)
        weights = (jac*(wu*u)[:, None]*wv).ravel()
        np.testing.assert_allclose(weights.sum(), jac/2, rtol=4e-14, atol=0)
        nodes[label].append((points, np.broadcast_to(normal, points.shape), weights))
    print("visible facets", counts, "quadrature orders", sorted(orders), flush=True)
    return {key: tuple(np.concatenate(col) for col in zip(*rows, strict=True))
            for key, rows in nodes.items()}


@njit
def port_legs(points, normals, area, aperture, aw, wave):
    """Accumulate four physical Green functions per element before the BLAS contraction."""
    count = len(points)
    lit = np.zeros((count, 32, len(wave)), np.complex128)
    deriv = np.zeros_like(lit)
    for n in range(count):
        for e in range(32):
            for a in range(len(aw)):
                rx = points[n, 0]-aperture[e, a, 0]
                ry = points[n, 1]-aperture[e, a, 1]
                rz = points[n, 2]-aperture[e, a, 2]
                radius = math.sqrt(rx*rx + ry*ry + rz*rz)
                cosine = (rx*normals[n, 0]+ry*normals[n, 1]+rz*normals[n, 2])/radius
                step = np.exp(1j * (wave[1]-wave[0])*radius)
                g = np.exp(1j * wave[0]*radius)*aw[a]/radius
                for m in range(len(wave)):
                    if cosine < 0:
                        lit[n, e, m] += g
                    deriv[n, e, m] += g*cosine*(1j*wave[m]-1/radius)*area[n]
                    g *= step
    return lit, deriv


def main(order):
    mesh = SOURCE/"examples/data/facet-v2-20261031-ka-convergence-a/finite-cylinder-hull-G4/arrays.npz"
    target_hash = "cec478597a4b96d0e6fad136bc2a8e90eb47026d880c500295b824b1b2bd1d03"
    if sha(mesh) != target_hash:
        raise ValueError("Fixed G4 archive SHA-256 mismatch")
    case, _, frequencies = case_pulse("cyl")
    ports, aw = port_rule(case, (2, 2))
    local = (ports - [0., 0., .012]) @ rotation()
    with np.load(mesh, allow_pickle=False) as f:
        triangles = (f["vertices"]*case.radius)[f["faces"]]
        np.testing.assert_array_equal(f["frequencies"], frequencies)
    if triangles.shape != (1020, 3, 3):
        raise ValueError("Unexpected literal facet count")
    parts = {}
    info = {"order": order, "mesh_sha256": target_hash, "nodes": {}}
    for name, (points, normals, weights) in facet_nodes(
            triangles, case.radius, order, local.reshape(-1, 3)).items():
        print(name, len(points), "nodes", flush=True)
        info["nodes"][name] = len(points)
        raw = np.zeros((len(frequencies), 32, 32), complex)
        for start in range(0, len(points), 256):
            span = slice(start, start+256)
            lit, deriv = port_legs(points[span], normals[span], weights[span], local, aw,
                                   2*np.pi*frequencies/case.c0)
            incident = np.ascontiguousarray(lit.transpose(2, 1, 0))
            normal_derivative = np.ascontiguousarray(deriv.transpose(2, 0, 1))
            raw += incident @ normal_derivative
        parts[name] = raw.transpose(1, 2, 0)*(case.rho0/(8*np.pi**2))
    finish("proxy", order, **parts)
    (Path(os.environ["BRIDGE_JOB"])/"quadrature.json").write_text(
        json.dumps(info, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main(int(sys.argv[1]))
