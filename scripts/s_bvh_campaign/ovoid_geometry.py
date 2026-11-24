"""Canonical, volume-centred S13 ovoid in units of equal-volume radius."""
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from meter_scale import historical_geometry as geometry


def surface(unit_normals):
    """Map normals of the unstretched body to points, normals and dA/dOmega."""
    points, normals, jacobian = geometry._egg_raw(np.asarray(unit_normals, dtype=float))
    volume, centroid = geometry._egg_properties()
    scale = np.cbrt((4 * np.pi / 3) / volume)
    return (points - centroid) * scale, normals, jacobian * scale**2


def mesh(inputs, method, level):
    """Inscribe the hull of one archived sphere family's mapped samples."""
    path = Path(inputs) / f"sphere-{method}-G{level}.npz"
    with np.load(path) as source:
        directions = source["vertices"]
    if not np.allclose(np.linalg.norm(directions, axis=1), 1, rtol=0, atol=1e-10):
        raise ValueError(f"Non-unit sphere directions in {path}")
    vertices, _, _ = surface(directions)
    hull = ConvexHull(vertices)
    if len(hull.vertices) != len(vertices):
        raise ValueError(f"Ovoid hull lost sample vertices in {path}")
    faces = geometry._oriented(vertices, hull.simplices)
    return vertices, faces
