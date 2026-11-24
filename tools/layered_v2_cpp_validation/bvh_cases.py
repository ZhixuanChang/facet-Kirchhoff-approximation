"""Small finite closed-cylinder acquisitions for visibility development."""
import numpy as np
from muss.sim.layered_facet_v2 import BoundaryScene, BoundaryTarget, Layer, Medium, Ports, Path, Event, Record, V2Policy


def cylinder(label, center, *, radius=.001, length=.004, sides=12):
    theta = 2*np.pi*np.arange(sides)/sides
    ring = np.column_stack((radius*np.cos(theta), np.zeros(sides), radius*np.sin(theta)))
    a, b = ring+[0., -length/2, 0.], ring+[0., length/2, 0.]
    triangles = []
    for i in range(sides):
        j = (i+1) % sides
        triangles.extend(((a[i], b[i], a[j]), (a[j], b[i], b[j]),
                          ([0., -length/2, 0.], a[i], a[j]),
                          ([0., length/2, 0.], b[j], b[i])))
    return BoundaryTarget(label, "water", np.asarray(triangles)+center, "rigid",
                          topology="closed_convex", features="literal_polyhedron")


def make_bvh_case(*, two=True, chunk=32, sides=12):
    bodies = (cylinder("near", (.0006, 0., .006), sides=sides),
              cylinder("far", (0., 0., .010), sides=sides)) if two else (cylinder("body", (0., 0., .010), sides=sides),)
    paths = tuple(Path(body.id, (Event("scatter", body.id),)) for body in bodies)
    scene = BoundaryScene(Medium((Layer("water", 1500., 1000.),), ()),
                          Ports([[-.0015, -.0004, 0.], [.0015, .0004, 0.]], .0003, .0005), bodies, paths)
    record = Record(4e6, 128, 500000.)
    policy = V2Policy(triangle_order=2, edge_order=2, aperture_order=(2, 2),
                      frequency_block=4, tx_block=2, workspace_mb=64., integration_chunk_size=chunk,
                      temporal_spreading_order=0)
    return scene, record, policy
