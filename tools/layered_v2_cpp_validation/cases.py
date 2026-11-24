"""Frozen physical cases shared by correctness and complete-call benchmarks."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from muss.sim.layered_facet_v2 import (
    Path as AcousticPath, BoundaryScene, BoundaryTarget, Event, Interface, Layer,
    Medium, Ports, Record, V2Policy,
)

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "tests/data/layered_facet_v2"


@dataclass(frozen=True)
class Case:
    case_id: str
    mode: str
    scene: BoundaryScene
    record: Record
    policy: V2Policy
    tx_indices: tuple[int, ...]
    query_frequencies: np.ndarray
    assets: tuple[Path, ...] = ()


def _rectangle(x0, x1, y0, y1, z):
    vertices = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]])
    return vertices[np.array([[0, 1, 2], [0, 2, 3]])]


def make_case(case_id: str, *, mode: str) -> Case:
    if mode not in ("direct", "streamed", "spreading"):
        raise ValueError("Unknown execution mode")
    material = "rigid" if case_id.endswith("rigid") else "soft"
    settings = dict(triangle_order=4, edge_order=8, aperture_order=(2, 2),
                    frequency_block=16, tx_block=2, workspace_mb=256.,
                    temporal_spreading_order=12 if mode == "spreading" else 0)
    assets = ()
    if case_id in ("small_layered_soft", "small_layered_rigid"):
        if mode == "streamed":
            raise ValueError("Python V2 does not stream layered paths")
        medium = Medium((Layer("a", 2000., 1000.), Layer("b", 2200., 1200.)),
                        (Interface("top", 0., "a", "b"), Interface("bottom", .03, "b", None, "soft")))
        ports = Ports([[-.002, -.0003, -.008], [.001, .0004, -.008]], .0003, .0004)
        target = BoundaryTarget("target", "b", _rectangle(.003, .005, -.0008, .0008, .012), material)
        t, r, s = Event("transmit", "top"), Event("reflect", "bottom"), Event("scatter", "target")
        paths = tuple(AcousticPath(name, events) for name, events in (
            ("DD", (t, s, t)), ("RD", (t, r, s, t)),
            ("DR", (t, s, r, t)), ("wall", (t, r, t))))
        record = Record(20e6, 2048, 1e6)
        settings["triangle_order"] = 5
    else:
        medium = Medium((Layer("fluid", 1500., 1.),), ())
        paths = (AcousticPath("direct", (Event("scatter", "target"),)),)
        record = Record(6e6, 512, 750000.)
        ports = Ports([[-.002, 0., -.012], [.001, .0003, -.012]], .0002, .0004)
        triangles = _rectangle(-.001, .001, -.0005, .0005, 0.)
        target_options = {}
        if case_id == "small_streamed":
            settings.update(frequency_block=3, workspace_mb=64.)
            if mode == "streamed":
                settings["integration_chunk_size"] = 64
        elif case_id in ("sphere_80", "sphere_500"):
            level = 2 if case_id == "sphere_80" else 5
            assets = (ARCHIVE / f"sphere_mesh_n{level}.npz", ARCHIVE / "acquisition.npz")
            with np.load(assets[0], allow_pickle=False) as data:
                triangles = data["vertices"][data["faces"]]
            with np.load(assets[1], allow_pickle=False) as data:
                ports = Ports(data["ports"], 1e-9, 1e-9)
            target_options = dict(topology="closed_convex", features="literal_polyhedron")
            settings.update(aperture_order=(1, 1), tx_block=4, workspace_mb=2048.)
            if mode == "streamed":
                settings["integration_chunk_size"] = 256
        elif case_id in ("screen_64", "screen_128"):
            if mode != "direct":
                raise ValueError("The large-screen core case is cached direct execution")
            ny = 4 if case_id == "screen_64" else 8
            x, y = np.meshgrid((np.arange(16) - 7.5) * .0006,
                               (np.arange(ny) - (ny-1)/2) * .0006, indexing="ij")
            ports = Ports(np.column_stack((x.ravel(), y.ravel(), np.full(x.size, -.012))), .0002, .0004)
            record = Record(6e6, 1024, 750000.)
            settings.update(tx_block=4, workspace_mb=512.)
        elif case_id in ("box_soft", "box_rigid"):
            from muss.sim.facetmesh import make_box
            triangles = make_box((0., 0., 0.), (.002, .003, .004)).triangles
            target_options = dict(topology="closed_convex", features="literal_polyhedron")
            if mode == "streamed":
                settings["integration_chunk_size"] = 64
        else:
            raise ValueError(f"Unknown case: {case_id}")
        target = BoundaryTarget("target", "fluid", triangles, material, **target_options)
    scene = BoundaryScene(medium, ports, (target,), paths)
    frequencies = np.frombuffer(np.array([.83, 1., 1.17], dtype=np.float64).tobytes(), dtype=np.float64) * record.fc
    frequencies = np.frombuffer(frequencies.tobytes(), dtype=np.float64)
    return Case(case_id, mode, scene, record, V2Policy(**settings),
                tuple(range(len(ports.centers))), frequencies, assets)


def core_cases():
    configurations = [(name, mode) for name in ("small_layered_soft", "small_layered_rigid")
                      for mode in ("direct", "spreading")]
    configurations += [(name, mode) for name in ("small_streamed", "sphere_80", "sphere_500")
                       for mode in ("direct", "streamed")]
    configurations += [(name, "direct") for name in ("screen_64", "screen_128")]
    return [make_case(name, mode=mode) for name, mode in configurations]


def pole_controls(material):
    """Reflection-pole controls with an independent matched limit of -1."""
    from muss.sim._layered_facet_v2_kernels import EdgeFrame
    frame = EdgeFrame(2*np.pi, np.array([0., 0., 1.]), np.array([[1., 0., 0.], [0., 1., 0.]]))
    normals = np.array([[0., 1., 0.], [np.sin(2*np.pi), -np.cos(2*np.pi), 0.]])
    source = np.array([np.cos(np.pi/2), np.sin(np.pi/2), 0.])
    for delta in (1e-5, 1e-9, 0., -1e-9, -1e-5):
        receive = np.array([np.cos(np.pi/2+delta), np.sin(np.pi/2+delta), 0.])
        yield dict(s=source, r=receive, feature=frame, chi_u=(normals@source > 0).astype(float),
                   chi_v=(normals@receive > 0).astype(float), rho=1., material=material)
