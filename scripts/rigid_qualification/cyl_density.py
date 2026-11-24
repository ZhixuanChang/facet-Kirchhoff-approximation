"""Joint illumination partition for a direct evaluation of both reciprocal terms."""
import math
import sys

import numpy as np
from numpy.polynomial.legendre import leggauss

from bridge_common import case_pulse, emit
from cyl_proxy import port_legs
from tools.facet_v2_ka_mesh import rotation
from tools.facet_v2_validation.geometry import port_rule


def partition(a, ports, order):
    """Split at every aperture tangency, including both sides of the periodic seam."""
    flat = ports.reshape(-1, 3)
    radius = np.hypot(flat[:, 0], flat[:, 2])
    if np.any(radius <= a):
        raise ValueError("Joint partition expects every source outside the infinite side")
    phi = np.arctan2(flat[:, 2], flat[:, 0])
    half = np.arccos(a/radius)
    ends = np.unique(np.r_[0., np.mod(phi-half, 2*np.pi), np.mod(phi+half, 2*np.pi), 2*np.pi])
    y, wy = leggauss(order)
    parts = []
    for lo, hi in zip(ends[:-1], ends[1:]):
        mid = (hi+lo)/2
        n0 = np.array([np.cos(mid), 0, np.sin(mid)])
        if np.all(flat @ n0 <= a):
            continue
        # tan((phi-mid)/2) stays single-valued on each selected arc.
        degree = max(4, math.ceil(order*(hi-lo)/np.pi))
        x, wa = leggauss(degree)
        scale = np.tan((hi-lo)/4)
        v = scale*x
        cos = (1-v*v)/(1+v*v)
        sin = 2*v/(1+v*v)
        normal = cos[:, None]*n0 + sin[:, None]*np.array([-n0[2], 0., n0[0]])
        n = np.repeat(normal, order, axis=0)
        p = a*n
        p[:, 1] = np.tile(2*a*y, degree)
        area = (2*a*scale*wa/(1+v*v))[:, None]*(2*a*wy)
        parts.append((p, n, area.ravel()))
    side = tuple(np.concatenate(c) for c in zip(*parts, strict=True))
    cap_parts = []
    for sign in (-1, 1):
        if np.all(sign*flat[:, 1] <= 2*a):
            continue
        u = np.pi*y/2
        xx, zz = np.broadcast_arrays(a*np.sin(u)[:, None], a*np.cos(u)[:, None]*y)
        p = np.c_[xx.ravel(), np.full(xx.size, sign*2*a), zz.ravel()]
        n = np.broadcast_to(np.array([0., sign, 0.]), p.shape)
        area = np.pi/2*a*a*(wy*np.cos(u)**2)[:, None]*wy
        np.testing.assert_allclose(area.sum(), np.pi*a*a)
        cap_parts.append((p, n, area.ravel()))
    cap = tuple(np.concatenate(c) for c in zip(*cap_parts, strict=True))
    return {"side": side, "cap": cap}


def integrate(case, ports, aw, freq, order, tag):
    scale = case.rho0/(8*np.pi**2)
    forward = {}
    both = {}
    for name, (points, normals, area) in partition(case.radius, ports, order).items():
        print(tag, name, len(points), "nodes", flush=True)
        f = np.zeros((len(freq), 32, 32), complex)
        s = np.zeros_like(f)
        for start in range(0, len(points), 256):
            span = slice(start, start+256)
            lit, deriv = port_legs(points[span], normals[span], area[span], ports, aw,
                                   2*np.pi*freq/case.c0)
            l = np.ascontiguousarray(lit.transpose(2, 0, 1))
            d = np.ascontiguousarray(deriv.transpose(2, 0, 1))
            first = l.swapaxes(1, 2) @ d
            second = d.swapaxes(1, 2) @ l
            f += first
            s += (first + second)/2
        forward[name] = f.transpose(1, 2, 0)*scale
        both[name] = s.transpose(1, 2, 0)*scale
    emit(f"cyl-{tag}-q{order}.npz", "cyl", S=both["side"]+both["cap"],
         forward=forward["side"]+forward["cap"], forward_side=forward["side"],
         forward_cap=forward["cap"], **both)


if __name__ == "__main__":
    case, _, freq = case_pulse("cyl")
    world, aw = port_rule(case, (2, 2))
    ports = (world - [0., 0., .012]) @ rotation()
    order = int(sys.argv[1])
    mode = sys.argv[2]
    if mode == "point":
        ports = ports.mean(axis=1, keepdims=True)
        aw = np.ones(1)
    elif mode != "density":
        raise ValueError("Unknown control")
    integrate(case, ports, aw, freq, order, mode)
