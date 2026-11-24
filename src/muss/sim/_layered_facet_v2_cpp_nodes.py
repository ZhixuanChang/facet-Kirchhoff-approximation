"""Bounded versions of the reference's pure geometry quadrature rules."""
import numpy as np
from ._layered_facet_integral import check_winding
from ._layered_facet_v2_geometry import compile_boundary
from ._layered_facet_v2_streaming import _panel_shape
from ._layered_facet_v2_cpp_inputs import _owned


def triangles(target, policy, *, enforce_limit=True):
    boundary = compile_boundary(target)
    roots = np.array(target.triangles, copy=True)
    for index, triangle in enumerate(roots):
        original = np.cross(triangle[1]-triangle[0], triangle[2]-triangle[0])
        wanted = boundary.patch_normals[0] if target.topology == "screen" else original
        ordered = triangle[np.lexsort((triangle[:, 2], triangle[:, 1], triangle[:, 0]))]
        if np.dot(np.cross(ordered[1]-ordered[0], ordered[2]-ordered[0]), wanted) < 0:
            ordered = ordered[[0, 2, 1]]
        roots[index] = ordered
    check_winding(roots)
    if enforce_limit and len(roots)*4**policy.triangle_subdivisions > policy.max_surface_panels:
        raise ValueError("Surface refinement exceeds max_surface_panels")
    def children(triangle, depth):
        if not depth:
            yield triangle
            return
        a, b, c = triangle
        ab, bc, ca = (a+b)/2, (b+c)/2, (c+a)/2
        for child in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)):
            yield from children(np.array(child), depth-1)
    for root in roots:
        yield from children(root, policy.triangle_subdivisions)


def pack_chunks(chunks, size):
    pending, count = [], 0
    for item in chunks:
        first = 0
        while first < len(item["weights"]):
            take = min(size-count, len(item["weights"])-first)
            pending.append({key: value[first:first+take] for key, value in item.items()})
            first += take
            count += take
            if count == size:
                yield {key: _owned(np.concatenate([p[key] for p in pending]), pending[0][key].dtype) for key in item}
                pending, count = [], 0
    if pending:
        yield {key: _owned(np.concatenate([p[key] for p in pending]), pending[0][key].dtype) for key in pending[0]}


def cached_surface_chunks(target, policy, max_nodes):
    nodes, weights = np.polynomial.legendre.leggauss(policy.triangle_order)
    nodes, weights = (nodes+1)/2, weights/2
    u, v = np.meshgrid(nodes, nodes, indexing="ij")
    wu, wv = np.meshgrid(weights, weights, indexing="ij")
    u, v, w = u.ravel(), v.ravel(), (wu*wv*(1-u)).ravel()
    step = max_nodes//len(w)*len(w)
    if not step:
        raise MemoryError("One complete surface panel is required")
    def panels():
        for sign in ((1, -1) if target.topology == "screen" else (1,)):
            for triangle in triangles(target, policy, enforce_limit=False):
                a = triangle[0]
                cross = np.cross(triangle[1]-a, triangle[2]-a)
                twice_area = np.linalg.norm(cross[None], axis=1)[0]
                normal = cross/twice_area
                points = a + u[:, None]*(triangle[1]-a) + ((1-u)*v)[:, None]*(triangle[2]-a)
                yield dict(points=points, normals=np.repeat((normal*sign)[None], len(w), axis=0),
                           weights=twice_area*w, patch_ids=np.full(len(w), -1, dtype=np.int64))
    yield from pack_chunks(panels(), step)


def surface_count(target, policy):
    count = 0
    for triangle in triangles(target, policy):
        _, nu, nv = _panel_shape(triangle, policy.surface_max_edge)
        count += nu*nv
        if count > policy.max_surface_panels:
            raise ValueError("Surface refinement exceeds max_surface_panels")
    return count*policy.triangle_order**2*(2 if target.topology == "screen" else 1)


def streamed_surface_chunks(target, policy):
    nodes, weights = np.polynomial.legendre.leggauss(policy.triangle_order)
    nodes, weights = (nodes+1)/2, weights/2
    u0, v0 = np.meshgrid(nodes, nodes, indexing="ij")
    wu, wv = np.meshgrid(weights, weights, indexing="ij")
    u0, v0, w0 = u0.ravel(), v0.ravel(), (wu*wv).ravel()
    per_chunk = max(1, policy.integration_chunk_size//len(w0))
    boundary = compile_boundary(target)
    panels = 0
    for face, triangle in enumerate(triangles(target, policy)):
        triangle, nu, nv = _panel_shape(triangle, policy.surface_max_edge)
        panels += nu*nv
        if panels > policy.max_surface_panels:
            raise ValueError("Surface refinement exceeds max_surface_panels")
        a, b, c = triangle
        cross = np.cross(b-a, c-a)
        twice_area = np.linalg.norm(cross)
        normal = cross/twice_area
        patch = int(np.argmax(boundary.patch_normals@normal)) if target.topology == "screen" else int(boundary.patch_ids[face//4**policy.triangle_subdivisions])
        for first in range(0, nu*nv, per_chunk):
            ids = np.arange(first, min(first+per_chunk, nu*nv))
            u = (ids[:, None]//nv+u0)/nu
            v = (ids[:, None] % nv+v0)/nv
            points = (a+u[..., None]*(b-a)+((1-u)*v)[..., None]*(c-a)).reshape(-1, 3)
            w = (twice_area*(1-u)*w0/(nu*nv)).ravel()
            normals = np.broadcast_to(normal, points.shape)
            yield points, normals, w, patch
            if target.topology == "screen":
                yield points, -normals, w, int(np.argmax(boundary.patch_normals@(-normal)))
