"""SI geometry for the registered meter-scale targets.

historical_geometry.py is the geometry module from muss commit 31af6cbe,
tools/facet_v2_validation/geometry.py (upstream LGPL license).
"""
from types import SimpleNamespace

import numpy as np
try:
    from . import historical_geometry as original
except ImportError:  # Direct script invocation.
    import historical_geometry as original


def case(shape):
    transform = np.eye(4)
    transform[2, 3] = 1.
    radius = .020
    if shape == 'cylinder':
        radius /= np.cbrt(3.)
        angle = np.deg2rad(20.)
        # Columns give the rotated local axes. Local y is the cylinder axis.
        transform[:3, :3] = [[0., np.cos(angle), np.sin(angle)],
                             [1., 0., 0.],
                             [0., np.sin(angle), -np.cos(angle)]]
    elif shape == 'ovoid':
        angle = np.deg2rad(30.)
        transform[:3, :3] = [[np.cos(angle), 0., np.sin(angle)],
                             [0., 1., 0.],
                             [-np.sin(angle), 0., np.cos(angle)]]
    elif shape != 'sphere':
        raise ValueError(f'Unknown target: {shape}')
    return SimpleNamespace(shape='egg' if shape == 'ovoid' else shape, radius=radius,
                           target_transform=transform)


def surface_rule(shape, order):
    return original.surface_rule(case(shape), order)


def target_mesh(shape, level):
    model = case(shape)
    if level <= 5 or shape == 'cylinder':
        return original.target_mesh(model, level)
    if not isinstance(level, int) or not 6 <= level <= 8:
        raise ValueError('Refined icosphere levels must be between 6 and 8')
    unit, faces = original._unit_mesh(level)
    if shape == 'sphere':
        points = model.radius*unit
    else:
        scale, centroid = original._shape_scale(model)
        points = (original._egg_raw(unit)[0]-centroid)*scale
        faces = original._oriented(points, original.ConvexHull(points).simplices)
    return original._to_world(model, points), np.array(faces, copy=True)


def inside_target(shape, positions):
    return original.inside_target(case(shape), positions)
