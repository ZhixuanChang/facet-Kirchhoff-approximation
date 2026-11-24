"""Planar-facet refinement and independent controls for classical KA."""
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.spatial import ConvexHull
from tools.facet_v2_ka_mesh import mesh, _orient, relative


def refined_mesh(shape, method, level, seed=11):
    if type(level) is not int or not 0 <= level <= 6:
        raise ValueError('Refinement level must be an integer from zero to six')
    if level <= 3:
        return mesh(shape, method, level, seed)
    if shape == 'sphere' and method == 'icosphere':
        v, f = mesh(shape, method, 3, seed)
        for _ in range(3, level):
            edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
            edges, inverse = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True)
            p = v[edges].sum(axis=1); p /= np.linalg.norm(p, axis=1)[:, None]
            ab, bc, ca = (inverse+len(v)).reshape(3, -1)
            a, b, c = f.T
            f = np.vstack([np.c_[a, ab, ca], np.c_[ab, b, bc], np.c_[ca, bc, c], np.c_[ab, bc, ca]])
            v = np.vstack([v, p])
        return _orient(v, f)
    if shape == 'sphere' and method == 'fibonacci':
        count = 10*4**level+2
        z = 1-2*(np.arange(count)+.5)/count
        phi = np.arange(count)*np.pi*(3-np.sqrt(5))+2*np.pi*seed/100
        v = np.c_[np.sqrt(1-z*z)*np.cos(phi), np.sqrt(1-z*z)*np.sin(phi), z]
        return _orient(v, ConvexHull(v).simplices)
    if shape == 'cylinder' and method in ('grid', 'hull'):
        na, ny = 8*2**level, 2**level
        ring = []
        for i, y in enumerate(np.linspace(-2, 2, ny+1)):
            offset = seed/100+(i % 2)*.43 if method == 'hull' else 0.
            phi = (np.arange(na)+offset)*2*np.pi/na
            ring.extend(np.c_[np.cos(phi), np.full(na, y), np.sin(phi)])
        v = np.array(ring)
        if method == 'hull':
            return _orient(v, ConvexHull(v).simplices)
        v = np.vstack([v, [0., -2., 0.], [0., 2., 0.]])
        f = []
        for i in range(ny):
            for j in range(na):
                a, b = i*na+j, i*na+(j+1) % na
                f.extend([(a, b, b+na), (a, b+na, a+na)])
        for j in range(na):
            k = (j+1) % na
            f.extend([(len(v)-2, j, k), (len(v)-1, ny*na+k, ny*na+j)])
        return _orient(v, f)
    raise ValueError('Unsupported refined geometry')


def integration_cells(triangles, max_edge):
    if max_edge <= 0:
        raise ValueError('Maximum edge must be positive')
    pending = np.asarray(triangles).copy(); accepted_cells = []
    while len(pending):
        edge = np.linalg.norm(pending-np.roll(pending, -1, axis=1), axis=2)
        split = edge.max(axis=1) > max_edge
        accepted_cells.append(pending[~split])
        pending = pending[split]
        if not len(pending):
            break
        longest = edge[split].argmax(axis=1)
        t = np.stack([np.roll(p, -int(i), axis=0) for p, i in zip(pending, longest)])
        mid = (t[:, 0]+t[:, 1])/2
        pending = np.concatenate([np.stack([t[:, 0], mid, t[:, 2]], axis=1),
                                  np.stack([mid, t[:, 1], t[:, 2]], axis=1)])
    return np.concatenate(accepted_cells)


def compare(candidate, reference):
    a, b = np.asarray(candidate), np.asarray(reference)
    total = relative(a, b)
    per = [relative(x, y) for x, y in zip(a, b)]
    return dict(global_=total, **{'global': total}, per_channel=per,
                max_channel=max((x for x in per if x is not None), default=None),
                undefined_channels=[i for i, x in enumerate(per) if x is None],
                absolute_rms=np.sqrt(np.mean(abs(a-b)**2, axis=1)).tolist(),
                reference_energy=np.sum(abs(b)**2, axis=1).tolist())


def accepted(metrics):
    return (metrics['global'] is not None and metrics['max_channel'] is not None
            and not metrics['undefined_channels']
            and metrics['global'] <= .01 and metrics['max_channel'] <= .02)


def qualified(history):
    return len(history) >= 3 and all(
        row.get(k) is not None and row[k] < .001 for row in history[-2:] for k in ('field', 'rf'))


def independent_nodes(shape, radius, sources, amplitudes, order):
    """Polar-angle sphere and Gauss-angle cap control; no mesh quadrature."""
    x, w = leggauss(order); xp, wp = leggauss(2*order)
    angle, wa = np.pi*(xp+1), np.pi*wp
    points, normals, weights, origins = [], [], [], []
    a = radius
    for source, amplitude in zip(sources, amplitudes):
        pieces = []
        if shape == 'sphere':
            r = np.linalg.norm(source)
            if r <= a:
                raise ValueError('Source must lie outside sphere')
            axis = source/r
            u = np.eye(3)[np.argmin(abs(axis))]
            u = u-axis*np.dot(u, axis); u /= np.linalg.norm(u)
            v = np.cross(axis, u)
            limit = np.arccos(a/r)
            theta = (x+1)*limit/2
            n = (np.cos(theta)[:, None, None]*axis
                 + np.sin(theta)[:, None, None]*(np.cos(angle)[None, :, None]*u
                                                 + np.sin(angle)[None, :, None]*v))
            n = n.reshape(-1, 3)
            area = (w[:, None]*limit/2*np.sin(theta)[:, None]*wa*a*a).ravel()
            pieces.append((a*n, n, area))
        elif shape == 'cylinder':
            transverse = np.hypot(source[0], source[2])
            if transverse > a:
                half = np.arccos(a/transverse)
                angle_side = np.arctan2(source[2], source[0])+x*half
                phi, y = np.meshgrid(angle_side, 2*a*x, indexing='ij')
                n = np.c_[np.cos(phi).ravel(), np.zeros(phi.size), np.sin(phi).ravel()]
                p = a*n; p[:, 1] = y.ravel()
                pieces.append((p, n, (w[:, None]*w*2*a*a*half).ravel()))
            for sign in [-1., 1.]:
                if sign*source[1] > 2*a:
                    radial = a*(x+1)/2
                    rr, pp = np.meshgrid(radial, angle, indexing='ij')
                    p = np.c_[(rr*np.cos(pp)).ravel(), np.full(rr.size, sign*2*a), (rr*np.sin(pp)).ravel()]
                    pieces.append((p, np.tile([0., sign, 0.], (len(p), 1)),
                                   (w[:, None]*a/2*radial[:, None]*wa).ravel()))
        else:
            raise ValueError('Unsupported reference shape')
        for p, n, area in pieces:
            points.append(p); normals.append(n); weights.append(area*amplitude)
            origins.append(np.broadcast_to(source, p.shape))
    return np.vstack(points), np.vstack(normals), np.concatenate(weights), np.vstack(origins)


def direct_resolved(nodes, ports, aperture_weights, frequencies):
    """Independent direct total-path phase, with no frequency recurrence."""
    points, normals, weights, sources = nodes
    receivers = ports.reshape(-1, 3)
    out = np.zeros((len(receivers), len(frequencies)), complex)
    k = 2*np.pi*np.asarray(frequencies)/1500
    for i in range(0, len(points), 128):
        p, n = points[i:i+128], normals[i:i+128]
        rt = np.linalg.norm(p-sources[i:i+128], axis=1)
        dr = p[:, None]-receivers
        rr = np.linalg.norm(dr, axis=-1)
        if np.any(rt <= 0) or np.any(rr <= 0):
            raise ValueError('Ports must be disjoint from target')
        dot = np.einsum('nrc,nc->nr', dr, n)
        amplitude = 1000/(8*np.pi**2)*weights[i:i+128, None]*dot/(rt[:, None]*rr**2)
        for j in range(0, len(k), 8):
            wave = k[j:j+8]
            value = (amplitude[..., None]*(1j*wave-1/rr[..., None])
                     * np.exp(1j*(rt[:, None]+rr)[..., None]*wave))
            out[:, j:j+8] += value.sum(axis=0)
    return np.einsum('eaf,a->ef', out.reshape(*ports.shape[:2], len(k)), aperture_weights)
