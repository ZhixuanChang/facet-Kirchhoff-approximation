"""Independent classical KA primitives for a bounded canonical mesh study.

No production scattering, meshing, visibility or quadrature code is imported.
Body coordinates have unit radius, cylinder length four, rectangle size 2 by 4.
"""
from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.spatial import ConvexHull, Delaunay
from scipy.special import j0, j1


def relative(value, reference):
    a, b = np.asarray(value), np.asarray(reference)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Metrics require matching finite arrays')
    den = np.linalg.norm(b)
    return float(np.linalg.norm(a-b)/den) if den else None


def rotation():
    a, b = np.deg2rad([25., 17.])
    rx = np.array([[1., 0., 0.], [0., np.cos(a), -np.sin(a)], [0., np.sin(a), np.cos(a)]])
    rz = np.array([[np.cos(b), -np.sin(b), 0.], [np.sin(b), np.cos(b), 0.], [0., 0., 1.]])
    return rx @ rz


def views():
    di = np.array([0., np.sin(np.deg2rad(20)), np.cos(np.deg2rad(20))])
    angles = np.deg2rad(np.r_[np.arange(-60, 61, 4), 75.])
    obs = np.stack([-np.array([[np.cos(t), 0., np.sin(t)], [0., 1., 0.],
                             [-np.sin(t), 0., np.cos(t)]]) @ di for t in angles])
    return di, obs


def _orient(v, f, plane=False):
    f = np.asarray(f, dtype=np.int64).copy()
    t = v[f]
    c = np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0])
    flip = c[:, 2] > 0 if plane else np.sum(c*t.mean(axis=1), axis=1) < 0
    f[flip] = f[flip][:, [0, 2, 1]]
    return np.asarray(v, float), f


def _grid(nx, ny, jitter=False, seed=11):
    x, y = np.meshgrid(np.linspace(-1, 1, nx+1), np.linspace(-2, 2, ny+1), indexing='ij')
    v = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    if jitter:
        rng = np.random.default_rng(seed)
        inside = (abs(v[:, 0]) < 1) & (abs(v[:, 1]) < 2)
        v[inside, :2] += rng.uniform(-.25, .25, (inside.sum(), 2))*[2/nx, 4/ny]
        f = Delaunay(v[:, :2]).simplices
    else:
        f = []
        for i in range(nx):
            for j in range(ny):
                a = i*(ny+1)+j
                b, c, d = a+ny+1, a+ny+2, a+1
                f.extend([(a, b, c), (a, c, d)])
    return _orient(v, f, True)


def mesh(shape, method, level, seed=11):
    if type(level) is not int or not 0 <= level <= 3:
        raise ValueError('The campaign defines four integer levels from zero to three')
    if shape == 'plane':
        if method not in ('grid', 'delaunay', 'strips'):
            raise ValueError('Unknown plane mesh method')
        nx, ny = (2*2**level, 5*2**level) if method != 'strips' else (2**level, 10*2**level)
        return _grid(nx, ny, method == 'delaunay', seed)
    if shape == 'sphere':
        if method == 'icosphere':
            phi = (1+np.sqrt(5))/2
            v = np.array([(0, s, t*phi) for s in (-1, 1) for t in (-1, 1)]
                         + [(s, t*phi, 0) for s in (-1, 1) for t in (-1, 1)]
                         + [(t*phi, 0, s) for s in (-1, 1) for t in (-1, 1)], float)
            v /= np.linalg.norm(v, axis=1)[:, None]
            v, f = _orient(v, ConvexHull(v).simplices)
            for _ in range(level):
                values, cache, faces = list(v), {}, []
                def edge(a, b):
                    key = tuple(sorted((int(a), int(b))))
                    if key not in cache:
                        p = v[a]+v[b]
                        cache[key] = len(values)
                        values.append(p/np.linalg.norm(p))
                    return cache[key]
                for a, b, c in f:
                    ab, bc, ca = edge(a, b), edge(b, c), edge(c, a)
                    faces.extend([(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)])
                v, f = np.asarray(values), np.asarray(faces)
            return _orient(v, f)
        if method == 'fibonacci':
            count = 10*4**level+2
            z = 1-2*(np.arange(count)+.5)/count
            phi = np.arange(count)*np.pi*(3-np.sqrt(5))+2*np.pi*seed/100
            v = np.column_stack([np.sqrt(1-z*z)*np.cos(phi), np.sqrt(1-z*z)*np.sin(phi), z])
            return _orient(v, ConvexHull(v).simplices)
        if method == 'uv':
            nt, np_ = 2**(level+1)+1, 5*2**level
            theta, phi = np.meshgrid(np.arange(1, nt)*np.pi/nt,
                                     np.arange(np_)*2*np.pi/np_, indexing='ij')
            v = np.vstack([[0., 0., 1.], np.column_stack([np.sin(theta).ravel()*np.cos(phi).ravel(),
                           np.sin(theta).ravel()*np.sin(phi).ravel(), np.cos(theta).ravel()]), [0., 0., -1.]])
            f = []
            for j in range(np_):
                k = (j+1) % np_
                f.extend([(0, 1+j, 1+k), (len(v)-1, 1+(nt-2)*np_+k, 1+(nt-2)*np_+j)])
            for i in range(nt-2):
                for j in range(np_):
                    a, b = 1+i*np_+j, 1+i*np_+(j+1) % np_
                    f.extend([(a, a+np_, b+np_), (a, b+np_, b)])
            return _orient(v, f)
        raise ValueError('Unknown sphere mesh method')
    if shape == 'cylinder':
        if method not in ('grid', 'hull', 'strips'):
            raise ValueError('Unknown cylinder mesh method')
        np_, ny = (8*2**level, 2**level) if method != 'strips' else ([8, 24, 80, 288][level], 1)
        rings = []
        for i, y in enumerate(np.linspace(-2, 2, ny+1)):
            shift = (seed/100 + (i % 2)*.43) if method == 'hull' else 0.
            phi = (np.arange(np_)+shift)*2*np.pi/np_
            rings.extend(np.column_stack([np.cos(phi), np.full(np_, y), np.sin(phi)]))
        v = np.asarray(rings)
        if method == 'hull':
            return _orient(v, ConvexHull(v).simplices)
        v = np.vstack([v, [0., -2., 0.], [0., 2., 0.]])
        f = []
        for i in range(ny):
            for j in range(np_):
                a, b = i*np_+j, i*np_+(j+1) % np_
                f.extend([(a, b, b+np_), (a, b+np_, a+np_)])
        for j in range(np_):
            k = (j+1) % np_
            f.extend([(len(v)-2, j, k), (len(v)-1, ny*np_+k, ny*np_+j)])
        return _orient(v, f)
    raise ValueError('Unknown canonical shape')


def audit(shape, v, f):
    t = v[f]
    cross = np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0])
    twice = np.linalg.norm(cross, axis=1)
    n = cross/np.maximum(twice[:, None], 1e-300)
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    keys, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    directed = {tuple(e) for e in edges.tolist()}
    lengths = np.linalg.norm(t-np.roll(t, 1, axis=1), axis=2)
    area = float(twice.sum()/2)
    exact = {'plane': 8., 'sphere': 4*np.pi, 'cylinder': 10*np.pi}[shape]
    centroid = t.mean(axis=1)
    if shape == 'sphere':
        sag = 1-np.linalg.norm(centroid, axis=1)
        real_n = centroid/np.linalg.norm(centroid, axis=1)[:, None]
    elif shape == 'cylinder':
        radial = centroid.copy(); radial[:, 1] = 0
        side = abs(n[:, 1]) < .99
        sag = np.where(side, 1-np.linalg.norm(radial, axis=1), 0.)
        real_n = n.copy()
        real_n[side] = radial[side]/np.linalg.norm(radial[side], axis=1)[:, None]
    else:
        sag = np.zeros(len(t)); real_n = n
    return dict(vertices=len(v), faces=len(f), degenerate_faces=int((twice <= 1e-15).sum()),
                boundary_edges=int((counts == 1).sum()), nonmanifold_edges=int((counts > 2).sum()),
                bad_winding_edges=sum(1 for a, b in keys[counts == 2] if (a, b) not in directed or (b, a) not in directed),
                area=area, area_relative_error=abs(area-exact)/exact,
                volume=float(np.sum(t[:, 0]*np.cross(t[:, 1], t[:, 2]))/6),
                max_edge=float(lengths.max()),
                max_circumradius=float(np.max(np.prod(lengths, axis=1)/(2*np.maximum(twice, 1e-300)))),
                max_slenderness=float(np.max(np.max(lengths, axis=1)**2/np.maximum(twice, 1e-300))),
                sampled_max_sag=float(max(sag)),
                max_normal_degrees=float(np.rad2deg(np.arccos(np.clip(np.sum(n*real_n, axis=1), -1, 1))).max()))


def duffy_surface(triangles, order):
    q, w = leggauss(order)
    q, w = (q+1)/2, w/2
    u, v = np.meshgrid(q, q, indexing='ij')
    wu, wv = np.meshgrid(w, w, indexing='ij')
    bary = np.stack([1-u, u*v, u*(1-v)], axis=-1).reshape(-1, 3)
    weights = (wu*wv*u).ravel()
    cross = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    twice = np.linalg.norm(cross, axis=1)
    if np.any(twice <= 0):
        raise ValueError('Triangle integration requires nondegenerate faces')
    return (np.einsum('qi,tij->tqj', bary, triangles).reshape(-1, 3),
            np.repeat(cross/twice[:, None], len(weights), axis=0),
            (twice[:, None]*weights).ravel())


def panel_response(vertices, faces, incidence, observers, wave_numbers):
    """Return integral (n dot observer)*exp(ik*(incident-observer) dot x)."""
    t = vertices[faces]
    cross = np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0])
    twice = np.linalg.norm(cross, axis=1)
    n = cross/twice[:, None]
    lit = n @ incidence < 0
    t, n, twice = t[lit], n[lit], twice[lit]
    k = np.asarray(wave_numbers)
    answer = np.zeros((len(observers), len(k)), complex)
    diameter = np.linalg.norm(t-np.roll(t, 1, axis=1), axis=2).max(axis=1)
    for ch, obs in enumerate(observers):
        s = incidence-obs
        tangential2 = np.maximum(np.dot(s, s)-(n @ s)**2, 0.)
        den = tangential2[:, None]*k[None, :]**2
        numerator = np.zeros_like(den, dtype=complex)
        for j in range(3):
            edge = t[:, (j+1) % 3]-t[:, j]
            midpoint = (t[:, (j+1) % 3]+t[:, j])/2
            flux = np.cross(edge, n) @ s
            numerator += flux[:, None]*k*np.sinc((edge @ s)[:, None]*k/(2*np.pi))*np.exp(1j*(midpoint @ s)[:, None]*k)
        value = np.divide(-1j*numerator, den, out=np.zeros_like(numerator), where=den > 0)
        small = np.sqrt(tangential2)[:, None]*abs(k)*diameter[:, None] < .2
        ti, fi = np.nonzero(small)
        if len(ti):
            p, _, w = duffy_surface(t, 4)
            p, w = p.reshape(len(t), 16, 3), w.reshape(len(t), 16)
            value[ti, fi] = np.sum(w[ti]*np.exp(1j*(p[ti] @ s)*k[fi, None]), axis=1)
        answer[ch] = np.sum((n @ obs)[:, None]*value, axis=0)
    return answer


def sphere_monostatic(k):
    z = -2j*np.asarray(k)
    out = np.empty_like(z, dtype=complex)
    small = abs(z) < .1
    term, total = np.ones_like(z[small]), np.zeros_like(z[small])
    for m in range(20):
        total += term/(m+2)
        term *= z[small]/(m+1)
    out[small] = total
    out[~small] = ((z[~small]-1)*np.exp(z[~small])+1)/z[~small]**2
    return 2*np.pi*out


def analytic_response(shape, incidence, observers, wave_numbers, order):
    """Analytic rectangle; reduced sphere and finite-cylinder KA integrals."""
    k = np.asarray(wave_numbers)
    out = np.zeros((len(observers), len(k)), complex)
    q, w = leggauss(order)
    for ch, obs in enumerate(observers):
        d = incidence-obs
        if shape == 'plane':
            if incidence[2] > 0:
                out[ch] = -obs[2]*8*np.sinc(k*d[0]/np.pi)*np.sinc(2*k*d[1]/np.pi)
        elif shape == 'sphere':
            mu, wm = (q+1)/2, w/2
            co = np.clip(-np.dot(incidence, obs), -1, 1)
            si = np.sqrt(max(0., 1-co*co))
            radial = np.sqrt(1-mu*mu)
            b = k[:, None]*si*radial
            out[ch] = 2*np.pi*np.sum(wm*np.exp(-1j*k[:, None]*(1+co)*mu)
                        *(co*mu*j0(b)-1j*si*radial*j1(b)), axis=1)
        elif shape == 'cylinder':
            phi = np.arctan2(incidence[2], incidence[0])+np.pi+q*np.pi/2
            projection = obs[0]*np.cos(phi)+obs[2]*np.sin(phi)
            phase = d[0]*np.cos(phi)+d[2]*np.sin(phi)
            out[ch] = (np.exp(1j*k[:, None]*phase) @ (w*np.pi/2*projection))*4*np.sinc(2*k*d[1]/np.pi)
            z = k*np.linalg.norm(d[[0, 2]])
            disk = np.ones_like(z)
            np.divide(2*j1(z), z, out=disk, where=abs(z) > 1e-12)
            for sign in (-1., 1.):
                if sign*incidence[1] < 0:
                    out[ch] += np.pi*sign*obs[1]*disk*np.exp(2j*sign*k*d[1])
        else:
            raise ValueError('Unknown analytic geometry')
    return out


def finite_response(surface, ports, aperture_weights, tx_weights, frequencies):
    """Classical finite-aperture KA, no receive-side illumination mask."""
    points, normals, weights = surface
    ne, na = ports.shape[:2]
    flat = ports.reshape(-1, 3)
    tx = (tx_weights[:, None]*aperture_weights).ravel()
    response = np.zeros((ne, len(frequencies)), complex)
    for first in range(0, len(points), 128):
        x = points[first:first+128]
        delta = x[:, None, :]-flat[None]
        radius = np.linalg.norm(delta, axis=-1)
        if np.any(radius <= 0):
            raise ValueError('Source and target must be disjoint')
        cosine = np.sum(delta*normals[first:first+128, None], axis=-1)/radius
        lit = cosine < 0
        for begin in range(0, len(frequencies), 8):
            k = 2*np.pi*np.asarray(frequencies[begin:begin+8])/1500
            green = 1000/(4*np.pi*radius[..., None])*np.exp(1j*radius[..., None]*k)
            incoming = np.einsum('npf,p->nf', green*lit[..., None], tx)
            dg = green*(1j*k-1/radius[..., None])*cosine[..., None]
            average = np.einsum('neaf,a->nef', dg.reshape(len(x), ne, na, len(k)), aperture_weights)
            response[:, begin:begin+len(k)] += .002*np.einsum('nef,nf,n->ef', average, incoming, weights[first:first+128])
    return response
