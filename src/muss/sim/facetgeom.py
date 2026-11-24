import numpy as np
from numba import njit, prange


@njit(cache=True)
def ray_triangle_hit(orig, dir_vec, tri):
    """Moller-Trumbore intersection. Returns t in units of dir_vec (t > 0 hit,
    -1.0 miss). dir_vec need not be normalized: with dir_vec = end - orig, t
    spans the segment (0, 1)."""
    e1x = tri[1][0] - tri[0][0]; e1y = tri[1][1] - tri[0][1]; e1z = tri[1][2] - tri[0][2]
    e2x = tri[2][0] - tri[0][0]; e2y = tri[2][1] - tri[0][1]; e2z = tri[2][2] - tri[0][2]
    px = dir_vec[1] * e2z - dir_vec[2] * e2y
    py = dir_vec[2] * e2x - dir_vec[0] * e2z
    pz = dir_vec[0] * e2y - dir_vec[1] * e2x
    det = e1x * px + e1y * py + e1z * pz
    if abs(det) < 1e-30:
        return -1.0
    inv = 1.0 / det
    sx = orig[0] - tri[0][0]; sy = orig[1] - tri[0][1]; sz = orig[2] - tri[0][2]
    u = (sx * px + sy * py + sz * pz) * inv
    if u < -1e-10 or u > 1.0 + 1e-10:
        return -1.0
    qx = sy * e1z - sz * e1y
    qy = sz * e1x - sx * e1z
    qz = sx * e1y - sy * e1x
    v = (dir_vec[0] * qx + dir_vec[1] * qy + dir_vec[2] * qz) * inv
    if v < -1e-10 or u + v > 1.0 + 1e-10:
        return -1.0
    t = (e2x * qx + e2y * qy + e2z * qz) * inv
    return t if t > 1e-9 else -1.0


@njit(cache=True)
def mirror_specular_point(src, rcv, tri, normal):
    """Mirror-source specular point of the (src, rcv) pair on the facet plane.

    Returns (found, x, y, z); found=False when degenerate or when the point
    falls outside the triangle (tolerance 1e-9). Plane crossings beyond the
    receiver (t > 1) are accepted and relied on to be culled by shadowing
    for closed meshes."""
    p0 = tri[0]
    dsrc = (src[0] - p0[0]) * normal[0] + (src[1] - p0[1]) * normal[1] + (src[2] - p0[2]) * normal[2]
    if abs(dsrc) < 1e-15:
        return False, 0.0, 0.0, 0.0
    mx = src[0] - 2.0 * dsrc * normal[0]
    my = src[1] - 2.0 * dsrc * normal[1]
    mz = src[2] - 2.0 * dsrc * normal[2]
    vx = mx - rcv[0]; vy = my - rcv[1]; vz = mz - rcv[2]
    denom = vx * normal[0] + vy * normal[1] + vz * normal[2]
    if abs(denom) < 1e-30:
        return False, 0.0, 0.0, 0.0
    t = ((p0[0] - rcv[0]) * normal[0] + (p0[1] - rcv[1]) * normal[1] + (p0[2] - rcv[2]) * normal[2]) / denom
    if t <= 1e-9:
        return False, 0.0, 0.0, 0.0
    x = rcv[0] + t * vx; y = rcv[1] + t * vy; z = rcv[2] + t * vz
    e1x = tri[1][0] - tri[0][0]; e1y = tri[1][1] - tri[0][1]; e1z = tri[1][2] - tri[0][2]
    e2x = tri[2][0] - tri[0][0]; e2y = tri[2][1] - tri[0][1]; e2z = tri[2][2] - tri[0][2]
    a11 = e1x * e1x + e1y * e1y + e1z * e1z
    a12 = e1x * e2x + e1y * e2y + e1z * e2z
    a22 = e2x * e2x + e2y * e2y + e2z * e2z
    det = a11 * a22 - a12 * a12
    if abs(det) < 1e-30:
        return False, 0.0, 0.0, 0.0
    sx = x - tri[0][0]; sy = y - tri[0][1]; sz = z - tri[0][2]
    b1 = sx * e1x + sy * e1y + sz * e1z
    b2 = sx * e2x + sy * e2y + sz * e2z
    u = (b1 * a22 - b2 * a12) / det
    w = (b2 * a11 - b1 * a12) / det
    if u < -1e-9 or w < -1e-9 or u + w > 1.0 + 1e-9:
        return False, 0.0, 0.0, 0.0
    return True, x, y, z


@njit(cache=True, parallel=True)
def specular_points_kernel(src, rcvs, tris, normals, out):
    for r in prange(rcvs.shape[0]):
        for f in range(tris.shape[0]):
            found, x, y, z = mirror_specular_point(src, rcvs[r], tris[f], normals[f])
            if found:
                out[r, f, 0] = x
                out[r, f, 1] = y
                out[r, f, 2] = z


@njit(cache=True)
def _segment_blocked(orig, end, tris, skip_facet):
    segx = end[0] - orig[0]; segy = end[1] - orig[1]; segz = end[2] - orig[2]
    if segx * segx + segy * segy + segz * segz < 1e-30:
        return False
    for b in range(tris.shape[0]):
        if b == skip_facet:
            continue
        t = ray_triangle_hit(orig, np.array([segx, segy, segz]), tris[b])
        if t > 1e-9 and t < 1.0 - 1e-9:
            return True
    return False


@njit(cache=True, parallel=True)
def shadow_mask_kernel(spec_pts, src, rcvs, tris, out_ok):
    for r in prange(spec_pts.shape[0]):
        for f in range(tris.shape[0]):
            ok = 0
            if not np.isnan(spec_pts[r, f, 0]):
                X = np.array([spec_pts[r, f, 0], spec_pts[r, f, 1], spec_pts[r, f, 2]])
                if not (_segment_blocked(src, X, tris, f) or _segment_blocked(X, rcvs[r], tris, f)):
                    ok = 1
            out_ok[r, f] = ok


def specular_points(mesh, src, rcvs):
    """(M, N, 3) specular points for rcvs (M, 3) against N facets; NaN if none."""
    rcvs = np.ascontiguousarray(np.asarray(rcvs, dtype=np.float64).reshape(-1, 3))
    src = np.ascontiguousarray(np.asarray(src, dtype=np.float64).ravel())
    out = np.full((rcvs.shape[0], mesh.triangles.shape[0], 3), np.nan)
    specular_points_kernel(src, rcvs, np.ascontiguousarray(mesh.triangles),
                           np.ascontiguousarray(mesh.normals), out)
    return out


def visible_mask(mesh, src, rcvs, spec_pts):
    """(M, N) bool: True where a specular point exists and both segments
    (src->point, point->rcv) are unblocked."""
    rcvs = np.ascontiguousarray(np.asarray(rcvs, dtype=np.float64).reshape(-1, 3))
    src = np.ascontiguousarray(np.asarray(src, dtype=np.float64).ravel())
    out_ok = np.zeros(spec_pts.shape[:2], dtype=np.uint8)
    shadow_mask_kernel(np.ascontiguousarray(spec_pts), src, rcvs,
                       np.ascontiguousarray(mesh.triangles), out_ok)
    return out_ok.astype(bool)
