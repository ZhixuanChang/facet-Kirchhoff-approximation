"""Analytic convex surfaces, their polyhedral proxies, and area-average ports."""
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.spatial import ConvexHull


def _unit_rule(order):
    t, weights = leggauss(order)
    phi = (np.arange(2*order)+.5)*np.pi/order
    t, phi = np.meshgrid(t, phi, indexing='ij')
    radius = np.sqrt(1-t*t)
    normals = np.column_stack((radius.ravel()*np.cos(phi).ravel(),
                               radius.ravel()*np.sin(phi).ravel(), t.ravel()))
    weights = np.repeat(weights, 2*order)*np.pi/order
    return normals, weights


def _egg_raw(normals):
    t = normals[:, 2]
    p = (5*t**3-3*t)/2
    dp = (15*t*t-3)/2
    axis = np.zeros_like(normals)
    axis[:, 2] = 1
    points = (1+.05*p)[:, None]*normals+.05*dp[:, None]*(axis-t[:, None]*normals)
    stretch = np.array([1., .8, 1.2])
    points *= stretch
    inverse_normal = normals/stretch
    factor = np.linalg.norm(inverse_normal, axis=1)
    transformed_normals = inverse_normal/factor[:, None]
    r1 = 1-.25*t**3
    r2 = 1+.05*(15*t-20*t**3)
    jacobian = r1*r2*np.prod(stretch)*factor
    return points, transformed_normals, jacobian


@lru_cache(maxsize=1)
def _egg_properties():
    normals, omega = _unit_rule(32)
    points, normals, jacobian = _egg_raw(normals)
    weights = omega*jacobian
    volume = np.sum(np.sum(points*normals, axis=1)*weights)/3
    centroid = .5*np.sum(points**2*normals*weights[:, None], axis=0)/volume
    return float(volume), centroid


def _oriented(vertices, faces):
    faces = np.array(faces, dtype=np.int64, copy=True)
    triangle = vertices[faces]
    cross = np.cross(triangle[:, 1]-triangle[:, 0], triangle[:, 2]-triangle[:, 0])
    reverse = np.sum(cross*(triangle.mean(axis=1)-vertices.mean(axis=0)), axis=1) < 0
    faces[reverse] = faces[reverse][:, [0, 2, 1]]
    return faces


@lru_cache(maxsize=1)
def _polyhedron_properties():
    vertices = []
    for u in (-1., 1.):
        for v in (-1.5, 1.5):
            vertices.extend(((u, v, -2.), (u, v, 2+.3*u+.2*v)))
    vertices = np.asarray(vertices)
    faces = _oriented(vertices, ConvexHull(vertices).simplices)
    triangle = vertices[faces]
    six_volume = np.einsum('ij,ij->i', triangle[:, 0], np.cross(triangle[:, 1], triangle[:, 2]))
    volume = six_volume.sum()/6
    centroid = np.sum(six_volume[:, None]*triangle.sum(axis=1), axis=0)/(24*volume)
    return vertices, faces, float(volume), centroid


def _shape_scale(case):
    volume, centroid = (_egg_properties() if case.shape == 'egg'
                        else _polyhedron_properties()[2:])
    scale = (4*np.pi*case.radius**3/(3*volume))**(1/3)
    return scale, centroid


def _to_world(case, points, normals=None):
    rotation = case.target_transform[:3, :3]
    points = points@rotation.T+case.target_transform[:3, 3]
    return points if normals is None else (points, normals@rotation.T)


def surface_rule(case, order):
    """Return exact-geometry positions, outward normals, and physical areas."""
    if order < 2:
        raise ValueError('Surface order must be at least two')
    a = case.radius
    if case.shape in ('sphere', 'egg'):
        normals, weights = _unit_rule(order)
        if case.shape == 'sphere':
            points, weights = a*normals, a*a*weights
        else:
            points, normals, jacobian = _egg_raw(normals)
            scale, centroid = _shape_scale(case)
            points = (points-centroid)*scale
            weights = weights*jacobian*scale**2
    elif case.shape == 'cylinder':
        q, w = leggauss(order)
        phi = (np.arange(2*order)+.5)*np.pi/order
        phi_grid, y = np.meshgrid(phi, 2*a*q, indexing='ij')
        points = np.column_stack((a*np.cos(phi_grid).ravel(), y.ravel(),
                                  a*np.sin(phi_grid).ravel()))
        normals = np.column_stack((np.cos(phi_grid).ravel(), np.zeros(y.size),
                                   np.sin(phi_grid).ravel()))
        weights = np.tile(w*2*a, 2*order)*a*np.pi/order
        radial = a*np.sqrt((q+1)/2)
        phi_grid, radial_grid = np.meshgrid(phi, radial, indexing='ij')
        for sign in (-1., 1.):
            cap = np.column_stack((radial_grid.ravel()*np.cos(phi_grid).ravel(),
                                   np.full(radial_grid.size, sign*2*a),
                                   radial_grid.ravel()*np.sin(phi_grid).ravel()))
            points = np.concatenate((points, cap))
            normals = np.concatenate((normals, np.tile([0., sign, 0.], (len(cap), 1))))
            weights = np.r_[weights, np.tile(w, 2*order)*a*a/4*np.pi/order]
    else:
        vertices, faces = target_mesh(case, 0)
        return triangle_rule(vertices[faces], order)
    points, normals = _to_world(case, points, normals)
    return points, normals, weights


def triangle_rule(triangles, order):
    """Independent Duffy product rule; no production quadrature dependency."""
    q, w = leggauss(order)
    q, w = (q+1)/2, w/2
    u, v = np.meshgrid(q, q, indexing='ij')
    wu, wv = np.meshgrid(w, w, indexing='ij')
    barycentric = np.column_stack(((1-u).ravel(), (u*(1-v)).ravel(), (u*v).ravel()))
    weight = (wu*wv*u).ravel()
    cross = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    length = np.linalg.norm(cross, axis=1)
    points = np.einsum('qi,tij->tqj', barycentric, triangles).reshape(-1, 3)
    normals = np.repeat(cross/length[:, None], len(weight), axis=0)
    weights = (length[:, None]*weight).ravel()
    return points, normals, weights


@lru_cache(maxsize=5)
def _unit_mesh(level):
    phi = (1+np.sqrt(5))/2
    vertices = np.array([(0, s, t*phi) for s in (-1, 1) for t in (-1, 1)]
                        +[(s, t*phi, 0) for s in (-1, 1) for t in (-1, 1)]
                        +[(t*phi, 0, s) for s in (-1, 1) for t in (-1, 1)], dtype=float)
    vertices /= np.linalg.norm(vertices, axis=1)[:, None]
    faces = _oriented(vertices, ConvexHull(vertices).simplices)
    for _ in range(level):
        values, midpoint, refined = list(vertices), {}, []
        def edge(a, b):
            key = tuple(sorted((int(a), int(b))))
            if key not in midpoint:
                value = vertices[a]+vertices[b]
                midpoint[key] = len(values)
                values.append(value/np.linalg.norm(value))
            return midpoint[key]
        for a, b, c in faces:
            ab, bc, ca = edge(a, b), edge(b, c), edge(c, a)
            refined.extend(((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)))
        vertices, faces = np.asarray(values), np.asarray(refined)
    return vertices, faces


def target_mesh(case, level):
    if not isinstance(level, int) or not 0 <= level <= 5:
        raise ValueError('Mesh level must be an integer between zero and five')
    a = case.radius
    if case.shape in ('sphere', 'egg'):
        unit, faces = _unit_mesh(level)
        if case.shape == 'sphere':
            vertices = a*unit
        else:
            vertices = _egg_raw(unit)[0]
            scale, centroid = _shape_scale(case)
            vertices = (vertices-centroid)*scale
            # Tessellate samples of a proven convex analytic surface.
            faces = _oriented(vertices, ConvexHull(vertices).simplices)
    elif case.shape == 'cylinder':
        count = 16*2**level
        phi = np.arange(count)*2*np.pi/count
        rings = [np.column_stack((a*np.cos(phi), np.full(count, y), a*np.sin(phi)))
                 for y in (-2*a, 2*a)]
        vertices = np.concatenate((*rings, [[0., -2*a, 0.], [0., 2*a, 0.]]))
        faces = []
        for j in range(count):
            following = (j+1)%count
            faces.extend(((j, following, count+following), (j, count+following, count+j),
                          (2*count, following, j), (2*count+1, count+j, count+following)))
        faces = _oriented(vertices, faces)
    else:
        vertices, faces, _, _ = _polyhedron_properties()
        scale, centroid = _shape_scale(case)
        vertices = (vertices-centroid)*scale
    return _to_world(case, vertices), np.array(faces, copy=True)


def port_rule(case, order):
    ox, oy = (order, order) if isinstance(order, int) else order
    x, wx = leggauss(ox)
    y, wy = leggauss(oy)
    x, y = np.meshgrid(x*case.array.width/2, y*case.array.height/2, indexing='ij')
    wx, wy = np.meshgrid(wx/2, wy/2, indexing='ij')
    points = np.tile(np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size))),
                     (case.array.elements, 1, 1))
    points[:, :, 0] += ((np.arange(case.array.elements)-(case.array.elements-1)/2)*case.array.pitch)[:, None]
    return points, (wx*wy).ravel()


def inside_target(case, points):
    points = np.asarray(points)
    original_shape = points.shape[:-1]
    local = (points.reshape(-1, 3)-case.target_transform[:3, 3])@case.target_transform[:3, :3]
    a = case.radius
    if case.shape == 'sphere':
        inside = np.sum(local*local, axis=1) <= a*a
    elif case.shape == 'cylinder':
        inside = (np.sum(local[:, [0, 2]]**2, axis=1) <= a*a)&(abs(local[:, 1]) <= 2*a)
    else:
        scale, centroid = _shape_scale(case)
        raw = local/scale+centroid
        if case.shape == 'polyhedron':
            u, v, w = raw.T
            inside = (abs(u) <= 1)&(abs(v) <= 1.5)&(w >= -2)&(w <= 2+.3*u+.2*v)
        else:
            raw = raw/np.array([1., .8, 1.2])
            t = np.linspace(-1, 1, 32769)
            h, dp = 1+.025*(5*t**3-3*t), .025*(15*t*t-3)
            z = h*t+dp*(1-t*t)
            radial = (h-t*dp)*np.sqrt(1-t*t)
            boundary = np.interp(raw[:, 2], z, radial, left=-1, right=-1)
            inside = np.linalg.norm(raw[:, :2], axis=1) <= boundary
    return inside.reshape(original_shape)
