"""Finite triangle/aperture rules and physical segment visibility."""
import numpy as np
from ._facet_bvh import build_bvh, segments_blocked_cpu


def check_winding(triangles):
    _, inverse = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3)
    directed = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    edges, groups, counts = np.unique(np.sort(directed, axis=1), axis=0, return_inverse=True, return_counts=True)
    orientation = np.where(directed[:, 0] < directed[:, 1], 1, -1)
    sums = np.bincount(groups, weights=orientation)
    if np.any(counts > 2) or np.any((counts == 2) & (sums != 0)):
        raise ValueError("Target mesh has inconsistent winding or nonmanifold edges")
    # Face connectivity, not one signed volume for the entire triangle soup.
    parent = np.arange(len(triangles))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    edge_order = np.argsort(groups)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    face_ids = np.tile(np.arange(len(triangles)), 3)
    for begin, count in zip(starts, counts):
        if count == 2:
            a, b = face_ids[edge_order[begin:begin+2]]
            parent[root(a)] = root(b)
    roots = np.array([root(i) for i in range(len(triangles))])
    open_components = {roots[face_ids[edge_order[begin]]]
                       for begin, count in zip(starts, counts) if count != 2}
    for component in np.unique(roots):
        if component in open_components:
            continue
        faces = triangles[roots == component]
        reference = faces[0, 0]
        shifted = faces-reference
        volume = np.einsum("ij,ij->i", shifted[:, 0],
                           np.cross(shifted[:, 1], shifted[:, 2])).sum()/6
        if volume <= 0:
            raise ValueError("Each closed component winding must point outward")


def triangle_rule(triangles, order=4, subdivisions=0):
    """Positive Duffy-Gauss integration, retaining physical facet IDs."""
    triangles = np.asarray(triangles, dtype=float)
    if not isinstance(order, int) or isinstance(order, bool) or not 1 <= order <= 64:
        raise ValueError("Triangle order must be an integer in [1,64]")
    if not isinstance(subdivisions, int) or not 0 <= subdivisions <= 6:
        raise ValueError("Triangle subdivisions must be in [0,6]")
    check_winding(triangles)
    original_ids = np.arange(len(triangles))
    for _ in range(subdivisions):
        a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
        ab, bc, ca = (a+b)/2, (b+c)/2, (c+a)/2
        triangles = np.stack((np.stack((a, ab, ca), axis=1),
                              np.stack((ab, b, bc), axis=1),
                              np.stack((ca, bc, c), axis=1),
                              np.stack((ab, bc, ca), axis=1)), axis=1).reshape(-1, 3, 3)
        original_ids = np.repeat(original_ids, 4)
    nodes, weights = np.polynomial.legendre.leggauss(order)
    nodes, weights = (nodes+1)/2, weights/2
    u, v = np.meshgrid(nodes, nodes, indexing="ij")
    wu, wv = np.meshgrid(weights, weights, indexing="ij")
    u, v, w = u.ravel(), v.ravel(), (wu*wv*(1-u)).ravel()
    a = triangles[:, 0]
    cross = np.cross(triangles[:, 1]-a, triangles[:, 2]-a)
    twice_area = np.linalg.norm(cross, axis=1)
    normals = cross/twice_area[:, None]
    points = a[:, None]+u[None, :, None]*(triangles[:, 1]-a)[:, None]+(
        (1-u)*v)[None, :, None]*(triangles[:, 2]-a)[:, None]
    count = len(u)
    return (points.reshape(-1, 3), np.repeat(normals, count, axis=0),
            (twice_area[:, None]*w).ravel(), np.repeat(original_ids, count))


def aperture_rule(ports, order):
    """Uniform area-averaged rectangular aperture; no extra sinc multiplier."""
    if len(order) != 2 or any(not isinstance(o, int) or isinstance(o, bool) or not 1 <= o <= 64 for o in order):
        raise ValueError("Aperture orders must be two integers in [1,64]")
    x, wx = np.polynomial.legendre.leggauss(order[0])
    y, wy = np.polynomial.legendre.leggauss(order[1])
    xx, yy = np.meshgrid(x, y, indexing="ij")
    ww = np.outer(wx, wy).ravel()/4
    points = ports.centers[:, None]+(
        ports.widths[:, None, None]*xx.ravel()[None, :, None]*ports.u[:, None]/2+
        ports.heights[:, None, None]*yy.ravel()[None, :, None]*ports.v[:, None]/2)
    return points, ww


def illumination(rays, normals, all_triangles, tree, facet_ids, visibility=True):
    """Reciprocal one-leg sqrt-cosine factor with all segment occluders."""
    mu = np.maximum(-np.sum(rays.directions_end*normals[None], axis=-1), 0.)
    active = (mu > 0) & rays.valid
    if visibility:
        for segment in range(rays.vertices.shape[2]-1):
            rows, cols = np.nonzero(active)
            if not len(rows):
                break
            exclusions = np.full((len(rows), 2), -1, dtype=np.int64)
            if segment == rays.vertices.shape[2]-2:
                exclusions[:, 0] = facet_ids[cols]
            blocked = segments_blocked_cpu(
                all_triangles, tree, rays.vertices[rows, cols, segment],
                rays.vertices[rows, cols, segment+1], exclusions)
            active[rows[blocked], cols[blocked]] = False
    return np.sqrt(mu)*active


def structure_visibility(rays, triangles, tree):
    """Mask complete reflected paths that intersect any target."""
    active = rays.valid.copy()
    if len(triangles):
        for segment in range(rays.vertices.shape[2]-1):
            rows, cols = np.nonzero(active)
            if not len(rows):
                break
            exclusions = np.full((len(rows), 2), -1, dtype=np.int64)
            blocked = segments_blocked_cpu(triangles, tree,
                rays.vertices[rows, cols, segment], rays.vertices[rows, cols, segment+1], exclusions)
            active[rows[blocked], cols[blocked]] = False
    return active
