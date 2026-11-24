"""Conservative float64 segment BVH, retaining exhaustive leaf semantics."""

import numpy as np
from numba import njit, prange

from .facetgeom import ray_triangle_hit


def build_bvh(triangles, *, leaf_size=8):
    """Return owned bounds, (escape, offset, count) links and original IDs.

    Triangle bounds include the leaf test's 1e-10 barycentric acceptance band.
    Sixteen roundoff units cover bound construction; nextafter rounds outwards.
    Tree construction uses bounded preallocated arrays, not per-node objects.
    """
    tri = np.asarray(triangles, dtype=np.float64)
    if tri.ndim != 3 or tri.shape[1:] != (3, 3) or not np.isfinite(tri).all():
        raise ValueError('Triangles must be finite arrays shaped (N, 3, 3)')
    n = len(tri)
    if not isinstance(leaf_size, int) or leaf_size < 1:
        raise ValueError('Leaf size must be a positive integer')
    if n > (np.iinfo(np.int32).max-1)//2:
        raise ValueError('BVH node count exceeds int32 capacity')
    if not n:
        return np.empty((0, 2, 3)), np.empty((0, 3), np.int32), np.empty(0, np.int32)
    low, high = tri.min(axis=1), tri.max(axis=1)
    with np.errstate(over='ignore', invalid='ignore'):
        padding = 2e-10*np.abs(tri[:, 1:]-tri[:, :1]).sum(axis=1)
        padding += 16*np.finfo(float).eps*np.maximum(np.abs(low), np.abs(high))
        low = np.nextafter(low-padding, -np.inf)
        high = np.nextafter(high+padding, np.inf)
        centers = tri[:, 0]/3.+tri[:, 1]/3.+tri[:, 2]/3.
    bounds = np.empty((2*n, 2, 3), np.float64)
    links = np.zeros((2*n, 3), np.int32)
    ordered = np.empty(n, np.int32)
    node_count = 0
    id_count = 0

    def visit(ids):
        nonlocal node_count, id_count
        node = node_count
        node_count += 1
        bounds[node, 0] = low[ids].min(axis=0)
        bounds[node, 1] = high[ids].max(axis=0)
        if len(ids) <= leaf_size:
            links[node, 1:] = (id_count, len(ids))
            ordered[id_count:id_count+len(ids)] = ids
            id_count += len(ids)
        else:
            with np.errstate(over='ignore', invalid='ignore'):
                axis = np.argmax(np.ptp(centers[ids], axis=0))
            ids = ids[np.argsort(centers[ids, axis], kind='stable')]
            half = len(ids)//2
            visit(ids[:half])
            visit(ids[half:])
        links[node, 0] = node_count

    visit(np.arange(n, dtype=np.int32))
    links[links[:, 0] == node_count, 0] = -1
    return bounds[:node_count].copy(), links[:node_count].copy(), ordered


@njit(cache=True, error_model='numpy')
def _box_hit_cpu(origin, direction, box):
    lo, hi = 1e-9, 1.-1e-9
    for a in range(3):
        if direction[a] == 0.:
            if origin[a] < box[0, a] or origin[a] > box[1, a]:
                return False
        else:
            first = (box[0, a]-origin[a])/direction[a]
            second = (box[1, a]-origin[a])/direction[a]
            # Widen quotients by one ulp instead of culling a rounded boundary.
            lower = np.nextafter(min(first, second), -np.inf)
            upper = np.nextafter(max(first, second), np.inf)
            lo = max(lo, lower)
            hi = min(hi, upper)
            if hi < lo:
                return False
    return True


@njit(cache=True, error_model='numpy')
def _blocked_cpu(origin, end, tris, bounds, links, ids, skip0, skip1, use_bvh):
    direction = end-origin
    if np.dot(direction, direction) < 1e-30:
        return False
    length = np.max(np.abs(direction))
    magnitude = max(np.max(np.abs(origin)), np.max(np.abs(end)))
    # Extreme subtraction conditioning or overflowing bounds cannot justify
    # broad-phase rejection. Keep the unchanged exhaustive leaf calculation.
    if not use_bvh or not np.isfinite(length) or magnitude > 1e12*length:
        for f in range(len(tris)):
            if f != skip0 and f != skip1:
                t = ray_triangle_hit(origin, direction, tris[f])
                if 1e-9 < t < 1.-1e-9:
                    return True
        return False
    if not len(bounds):
        return False
    node = 0
    while node >= 0:
        if not _box_hit_cpu(origin, direction, bounds[node]):
            node = links[node, 0]
        elif links[node, 2] == 0:
            node += 1
        else:
            first, count = links[node, 1], links[node, 2]
            for j in range(first, first+count):
                f = ids[j]
                if f != skip0 and f != skip1:
                    t = ray_triangle_hit(origin, direction, tris[f])
                    if 1e-9 < t < 1.-1e-9:
                        return True
            node = links[node, 0]
    return False


@njit(cache=True, parallel=True)
def _segments_kernel(tris, bounds, links, ids, origins, ends, skips, use_bvh, out):
    for i in prange(len(origins)):
        out[i] = _blocked_cpu(origins[i], ends[i], tris, bounds, links, ids,
                              skips[i, 0], skips[i, 1], use_bvh)


def segments_blocked_cpu(triangles, tree, origins, ends, exclusions):
    """Return one bool per segment; exclusions have two original facet IDs."""
    origins = np.ascontiguousarray(origins, dtype=np.float64)
    ends = np.ascontiguousarray(ends, dtype=np.float64)
    exclusions = np.ascontiguousarray(exclusions, dtype=np.int64)
    if origins.ndim != 2 or origins.shape[1] != 3 or ends.shape != origins.shape:
        raise ValueError('Segment endpoints must be equal arrays shaped (Q, 3)')
    if exclusions.shape != (len(origins), 2):
        raise ValueError('Segment exclusions must have shape (Q, 2)')
    if not np.isfinite(origins).all() or not np.isfinite(ends).all():
        raise ValueError('Segment endpoints must be finite')
    out = np.empty(len(origins), bool)
    _segments_kernel(np.ascontiguousarray(triangles), *tree, origins, ends,
                     exclusions, bool(np.isfinite(tree[0]).all()), out)
    return out
