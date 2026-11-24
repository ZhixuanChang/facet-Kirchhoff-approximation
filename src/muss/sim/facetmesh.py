import struct
from dataclasses import dataclass

import numpy as np


@dataclass
class FacetMesh:
    """Closed or open triangle mesh used as a facet scatterer.

    triangles: (N, 3, 3) vertex coordinates, counter-clockwise when viewed
        from the +normal side (right-hand rule, as produced by from_triangles
        and standard STL loaders).
    normals: (N, 3) unit facet normals; areas: (N,); centroids: (N, 3).
    """

    triangles: np.ndarray
    normals: np.ndarray
    areas: np.ndarray
    centroids: np.ndarray

    @classmethod
    def from_triangles(cls, triangles):
        triangles = np.ascontiguousarray(triangles, dtype=np.float64)
        assert triangles.ndim == 3 and triangles.shape[1:] == (3, 3), \
            "triangles must have shape (N, 3, 3)"
        normals, areas = facet_normals_areas(triangles)
        centroids = triangles.mean(axis=1)
        return cls(triangles, normals, areas, centroids)


def facet_normals_areas(triangles):
    v1 = triangles[:, 1] - triangles[:, 0]
    v2 = triangles[:, 2] - triangles[:, 0]
    cross = np.cross(v1, v2)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    norm = np.linalg.norm(cross, axis=1, keepdims=True)
    normals = np.divide(cross, norm, out=np.zeros_like(cross), where=norm > 0)
    return normals, areas


def _quad(a, b, c, d):
    return [list(a), list(b), list(c)], [list(a), list(c), list(d)]


def make_box(center, size):
    """Axis-aligned closed box (12 triangles, outward normals)."""
    cx, cy, cz = center
    sx, sy, sz = (s / 2.0 for s in size)
    x0, x1 = cx - sx, cx + sx
    y0, y1 = cy - sy, cy + sy
    z0, z1 = cz - sz, cz + sz
    v = {
        "000": (x0, y0, z0), "100": (x1, y0, z0), "110": (x1, y1, z0), "010": (x0, y1, z0),
        "001": (x0, y0, z1), "101": (x1, y0, z1), "111": (x1, y1, z1), "011": (x0, y1, z1),
    }
    tris = []
    for quad in (
        _quad(v["001"], v["101"], v["111"], v["011"]),  # +z
        _quad(v["100"], v["000"], v["010"], v["110"]),  # -z
        _quad(v["101"], v["100"], v["110"], v["111"]),  # +x
        _quad(v["000"], v["001"], v["011"], v["010"]),  # -x
        _quad(v["111"], v["110"], v["010"], v["011"]),  # +y
        _quad(v["000"], v["100"], v["101"], v["001"]),  # -y
    ):
        tris.extend(quad)
    return FacetMesh.from_triangles(np.array(tris, dtype=np.float64))


def savestl(path, mesh):
    """Write a binary STL (little-endian, standard 50-byte facet records)."""
    tris = np.asarray(mesh.triangles, dtype=np.float32)
    normals = np.asarray(mesh.normals, dtype=np.float32)
    with open(path, "wb") as fh:
        fh.write(b"MUSS facet mesh".ljust(80, b"\0"))
        fh.write(struct.pack("<I", tris.shape[0]))
        for i in range(tris.shape[0]):
            rec = np.concatenate((normals[i].ravel(), tris[i].ravel()))
            fh.write(struct.pack("<12f", *rec))
            fh.write(struct.pack("<H", 0))


def _load_stl_ascii(path):
    values = []
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            parts = line.split()
            if parts and parts[0] == "vertex":
                values.append([float(x) for x in parts[1:4]])
    tris = np.array(values, dtype=np.float64).reshape(-1, 3, 3)
    return FacetMesh.from_triangles(tris)


def loadstl(path):
    """Load a binary or ASCII STL file into a FacetMesh."""
    size = path.stat().st_size
    with open(path, "rb") as fh:
        head = fh.read(84)
        if len(head) >= 84:
            count = struct.unpack("<I", head[80:84])[0]
            if count > 0 and size == 84 + 50 * count:
                data = np.fromfile(path, dtype=np.uint8, offset=84)
                rec = data.reshape(count, 50)
                floats = rec[:, :48].copy().view("<f4").reshape(count, 12)
                tris = floats[:, 3:12].astype(np.float64).reshape(count, 3, 3)
                return FacetMesh.from_triangles(tris)
    return _load_stl_ascii(path)


def backface_mask(normals, view_dirs):
    """True where the facet faces the viewpoint.

    normals: (N, 3); view_dirs: (M, 3) unit vectors from the viewpoint toward
    the facet. A facet is visible when normal . view_dir < 0.
    Returns a boolean (M, N) mask.
    """
    return np.asarray(view_dirs) @ np.asarray(normals).T < 0


def weld_vertices(triangles):
    """Weld coincident vertices of a triangle soup into an indexed mesh.

    triangles: (N, 3, 3) vertex coordinates. Returns (vertices, faces):
    unique vertices (V, 3) and 0-based face indices (N, 3). Duplicate
    vertices are merged by exact coordinate match (np.unique), which
    recovers the shared topology of tessellators that reuse edge nodes
    across adjacent faces (OCCT BRepMesh conformal edge polygons, indexed
    STL/OBJ after vertex merging).
    """
    triangles = np.ascontiguousarray(triangles, dtype=np.float64)
    flat = triangles.reshape(-1, 3)
    vertices, inverse = np.unique(flat, axis=0, return_inverse=True)
    return vertices, inverse.reshape(-1, 3)


def sharp_edges(vertices, faces, dihedral=30.0):
    """Sharp (feature) edges of an indexed triangle mesh, by dihedral angle.

    An edge shared by two facets is a crease when the angle between their
    outward normals exceeds DIHEDRAL (degrees), i.e. the surface deviates
    from flat by more than that angle across the edge. Boundary edges (one
    adjacent facet) and non-manifold edges (more than two) are excluded.

    vertices: (V, 3) welded vertex coordinates; faces: (N, 3) 0-based
    indices with consistent winding (outward normals).

    Returns (edges, facets, angles): edges (E, 2) sorted vertex-index
    pairs, facets (E, 2) the two adjacent triangle indices, angles (E,)
    the normal-to-normal angles in radians.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.ascontiguousarray(faces)
    v1 = vertices[faces[:, 1]] - vertices[faces[:, 0]]
    v2 = vertices[faces[:, 2]] - vertices[faces[:, 0]]
    cross = np.cross(v1, v2)
    norm = np.linalg.norm(cross, axis=1, keepdims=True)
    degenerate = norm[:, 0] == 0
    unit = np.divide(cross, norm, out=np.zeros_like(cross), where=norm > 0)

    directed = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]],
                               faces[:, [2, 0]]), axis=0)
    face_id = np.tile(np.arange(faces.shape[0]), 3)
    keys = np.sort(directed, axis=1)
    uniq, inverse = np.unique(keys, axis=0, return_inverse=True)
    counts = np.bincount(inverse)
    order = np.argsort(inverse, kind="stable")
    adj = face_id[order]
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))

    two = counts == 2
    edges = uniq[two]
    facets = np.stack((adj[starts[two]], adj[starts[two] + 1]), axis=1)
    # edges next to a degenerate (zero-area) face have no meaningful
    # normal-to-normal angle: exclude them, not report them as 90 deg
    ok = ~(degenerate[facets[:, 0]] | degenerate[facets[:, 1]])
    dots = np.einsum("ij,ij->i", unit[facets[:, 0]], unit[facets[:, 1]])
    angles = np.arccos(np.clip(dots, -1.0, 1.0))
    keep = ok & (angles > np.radians(dihedral))
    return edges[keep], facets[keep], angles[keep]
