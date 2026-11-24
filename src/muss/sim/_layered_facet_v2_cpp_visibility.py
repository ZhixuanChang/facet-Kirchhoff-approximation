"""Immutable CUDA visibility controls and conservative scene-domain checks."""
import hashlib
from dataclasses import asdict
import numpy as np
from ._layered_facet_v2_geometry import compile_boundary


def visibility_controls(algorithm, scope, mechanisms, diagnostics):
    if not isinstance(algorithm, str) or algorithm not in ("auto", "brute_force", "bvh"):
        raise ValueError("visibility_algorithm must be auto, brute_force or bvh")
    if not isinstance(scope, str) or scope not in ("target", "scene"):
        raise ValueError("occlusion_scope must be target or scene")
    if mechanisms is not None and (not isinstance(mechanisms, (tuple, list)) or tuple(mechanisms) != ("surface",)):
        raise ValueError("mechanisms must be None or ('surface',)")
    if not isinstance(diagnostics, (bool, np.bool_)):
        raise ValueError("visibility_diagnostics must be boolean")
    surface_only = mechanisms is not None
    if scope == "scene" and not surface_only:
        raise ValueError("scene occlusion requires explicit mechanisms=('surface',)")
    return algorithm, scope, surface_only, bool(diagnostics)


def _clip_polygon(polygon, normals, offsets, tolerance):
    """Clip a finite polygon against expanded convex halfspaces, including contact."""
    polygon = np.asarray(polygon, dtype=np.float64)
    for normal, offset in zip(normals, offsets):
        if not len(polygon):
            break
        distance = polygon @ normal - offset - tolerance
        inside = distance <= 0
        if inside.all():
            continue
        if not inside.any():
            return np.empty((0, 3))
        result = []
        for i in range(len(polygon)):
            j = (i+1) % len(polygon)
            if inside[i]:
                result.append(polygon[i])
            if inside[i] != inside[j]:
                fraction = distance[i]/(distance[i]-distance[j])
                result.append(polygon[i] + fraction*(polygon[j]-polygon[i]))
        polygon = np.asarray(result)
    return polygon


def validate_scene_visibility(scene, policy):
    if not policy.visibility:
        raise ValueError("scene occlusion requires visibility=True")
    if scene.medium.interfaces or len(scene.medium.layers) != 1:
        raise ValueError("scene occlusion supports a homogeneous medium without interfaces")
    if not scene.targets or any(t.topology != "closed_convex" or t.material != "rigid" for t in scene.targets):
        raise ValueError("scene occlusion requires rigid closed_convex bodies, including unselected occluders")
    if any(tx or rx or target is None for tx, target, rx in (p.split() for p in scene.paths)):
        raise ValueError("scene occlusion supports direct single-target-scatter paths")
    boundaries = tuple(compile_boundary(t) for t in scene.targets)
    coordinates = max((max(abs(float(t.triangles.min())), abs(float(t.triangles.max()))) for t in scene.targets), default=0.)
    extent = max((float(np.ptp(t.triangles.reshape(-1, 3), axis=0).max()) for t in scene.targets), default=0.)
    tolerance = 256*np.finfo(float).eps*max(coordinates, extent, 1e-8)
    for i, first in enumerate(scene.targets):
        a = first.triangles.reshape(-1, 3)
        for j in range(i):
            other, boundary = scene.targets[j], boundaries[j]
            b = other.triangles.reshape(-1, 3)
            if np.any(a.max(axis=0) < b.min(axis=0)-2*tolerance) or np.any(b.max(axis=0) < a.min(axis=0)-2*tolerance):
                continue
            own = boundaries[i]
            # Detect containment of the second body before clipping the first
            # body's surface; a contained body need not intersect that surface.
            if np.all(b[0] @ own.patch_normals.T <= own.patch_offsets+tolerance):
                raise ValueError(f"scene bodies touch, intersect or nest: {first.id}, {other.id}")
            if any(len(_clip_polygon(triangle, boundary.patch_normals, boundary.patch_offsets, tolerance))
                   for triangle in first.triangles):
                raise ValueError(f"scene bodies touch, intersect or nest: {first.id}, {other.id}")
    signs = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
    ports = scene.ports
    for i, center in enumerate(ports.centers):
        corners = center + signs[:, :1]*ports.widths[i]*ports.u[i]/2 + signs[:, 1:]*ports.heights[i]*ports.v[i]/2
        for target, boundary in zip(scene.targets, boundaries):
            if len(_clip_polygon(corners, boundary.patch_normals, boundary.patch_offsets, tolerance)):
                raise ValueError(f"finite aperture {i} touches or intersects scene body {target.id}")
    return float(tolerance)


def scene_validation_scratch_bytes(scene):
    """Bound clipping arrays/list ownership before touching geometry-sized work."""
    largest = max((len(t.triangles) for t in scene.targets), default=0)
    # A clipped convex polygon has at most one added vertex per halfspace.
    # Reserve old/new polygons, vector temporaries and Python vertex/list
    # ownership, plus descriptor/aperture bookkeeping. No full abs-array copy.
    return 8192 + largest*1024 + len(scene.targets)*1024 + len(scene.ports.centers)*2048


def visibility_identity(geometry, algorithm, scope, surface_only, diagnostics, policy, labels=()):
    digest = hashlib.sha256()
    def update(value):
        if isinstance(value, np.ndarray):
            digest.update(repr((value.dtype.str, value.shape)).encode("ascii"))
            if value.size:
                digest.update(memoryview(value).cast("B"))
        elif isinstance(value, dict):
            for key in sorted(value):
                update(key)
                update(value[key])
        elif isinstance(value, (tuple, list)):
            digest.update(str(len(value)).encode("ascii"))
            for item in value:
                update(item)
        else:
            digest.update(repr(value).encode("utf8"))
    update((algorithm, scope, surface_only, diagnostics, labels, asdict(policy), geometry))
    return digest.hexdigest()
