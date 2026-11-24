"""Source-resolved analytic illumination domains for independent finite KA."""
import numpy as np
from numpy.polynomial.legendre import leggauss


def clipped_nodes(shape, radius, sources, source_weights, order):
    q, w = leggauss(order)
    points, normals, weights, origins = [], [], [], []
    a = radius
    for source, amplitude in zip(sources, source_weights):
        pieces = []
        if shape == 'sphere':
            rs = np.linalg.norm(source)
            if rs <= a:
                raise ValueError('Sphere source must be outside the sphere')
            axis = source/rs
            e1 = np.cross(axis, np.eye(3)[np.argmin(abs(axis))]); e1 /= np.linalg.norm(e1)
            e2 = np.cross(axis, e1)
            lower = a/rs
            mu = lower+(q+1)/2*(1-lower)
            phi = (np.arange(2*order)+.5)*np.pi/order
            mu2, ph = np.meshgrid(mu, phi, indexing='ij')
            n = (mu2[..., None]*axis+np.sqrt(1-mu2*mu2)[..., None]
                 *(np.cos(ph)[..., None]*e1+np.sin(ph)[..., None]*e2)).reshape(-1, 3)
            pieces.append((a*n, n, np.repeat(w*(1-lower)/2, 2*order)*np.pi/order*a*a))
        elif shape == 'cylinder':
            transverse = np.linalg.norm(source[[0, 2]])
            if transverse <= a and abs(source[1]) <= 2*a:
                raise ValueError('Cylinder source must be outside the cylinder')
            if transverse > a:
                half = np.arccos(a/transverse)
                phi = np.arctan2(source[2], source[0])+q*half
                ph, y = np.meshgrid(phi, 2*a*q, indexing='ij')
                n = np.column_stack([np.cos(ph).ravel(), np.zeros(ph.size), np.sin(ph).ravel()])
                p = a*n; p[:, 1] = y.ravel()
                pieces.append((p, n, (w[:, None]*w*(2*a*a*half)).ravel()))
            phi, radial = np.meshgrid((np.arange(2*order)+.5)*np.pi/order,
                                      a*np.sqrt((q+1)/2), indexing='ij')
            for sign in (-1., 1.):
                if sign*(sign*2*a-source[1]) < 0:
                    p = np.column_stack([(radial*np.cos(phi)).ravel(), np.full(phi.size, sign*2*a),
                                         (radial*np.sin(phi)).ravel()])
                    pieces.append((p, np.tile([0., sign, 0.], (len(p), 1)),
                                   np.tile(w, 2*order)*a*a*np.pi/(4*order)))
        else:
            raise ValueError('Source-clipped reference supports sphere and finite cylinder')
        for p, n, area in pieces:
            points.append(p); normals.append(n); weights.append(area*amplitude)
            origins.append(np.broadcast_to(source, p.shape))
    if not points:
        raise ValueError('No illuminated analytic domain')
    return np.vstack(points), np.vstack(normals), np.concatenate(weights), np.vstack(origins)


def resolved_response(nodes, ports, aperture_weights, frequencies):
    points, normals, weights, origins = nodes
    ne, na = ports.shape[:2]
    receivers = ports.reshape(-1, 3)
    frequencies = np.asarray(frequencies)
    if len(frequencies) > 2 and not np.allclose(np.diff(frequencies), np.diff(frequencies)[0], rtol=1e-12):
        raise ValueError('Recurrence requires a uniform frequency grid')
    k = 2*np.pi*frequencies/1500
    dk = k[1]-k[0] if len(k) > 1 else 0.
    out = np.zeros((len(receivers), len(k)), complex)
    for begin in range(0, len(points), 256):
        p, n = points[begin:begin+256], normals[begin:begin+256]
        rt = np.linalg.norm(p-origins[begin:begin+256], axis=1)
        displacement = p[:, None]-receivers[None]
        rr = np.linalg.norm(displacement, axis=-1)
        cosine = np.sum(displacement*n[:, None], axis=-1)/rr
        if np.any(rt <= 0) or np.any(rr <= 0):
            raise ValueError('Sources and receivers must be away from the surface')
        gt = 1000/(4*np.pi*rt)*np.exp(1j*k[0]*rt)
        gr = 1000/(4*np.pi*rr)*np.exp(1j*k[0]*rr)
        step_t, step_r = np.exp(1j*dk*rt), np.exp(1j*dk*rr)
        factor = .002*weights[begin:begin+256]
        for index, wave_number in enumerate(k):
            out[:, index] += (gr*(1j*wave_number-1/rr)*cosine).T @ (factor*gt)
            gt *= step_t; gr *= step_r
    return np.einsum('eaf,a->ef', out.reshape(ne, na, len(k)), aperture_weights)
