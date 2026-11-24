"""Independent aperture illumination and terminal self-occlusion masks."""
from dataclasses import replace
import numpy as np
import pytest
from layered_v2_cpp_cases import make_case
from test_layered_facet_v2_cpp_api import native


@pytest.mark.parametrize("material", ["soft", "rigid"])
@pytest.mark.parametrize("kind", ["surface", "edge"])
@pytest.mark.parametrize("precision", ["mixed", "fp32_execution"])
def test_soft_and_rigid_convex_terminal_masks(material, kind, precision):
    from muss.sim._layered_facet_v2_cpp_inputs import snapshot_inputs
    from muss.sim._layered_facet_v2_integral import surface_leg, edge_leg
    from muss.sim.layered_facet_v2 import BoundaryScene, compile_boundary
    case = make_case("sphere_80", mode="direct")
    target = replace(case.scene.targets[0], material=material)
    scene = BoundaryScene(case.scene.medium, case.scene.ports, (target,), case.scene.paths)
    packet = snapshot_inputs(scene, case.record, case.policy)
    module = native()
    handle = module.create_layered_v2_plan(packet.native_geometry(), packet.native_controls(precision=precision, device=0))
    ports = packet.geometry["aperture_points"].reshape(-1, 3)
    boundary = compile_boundary(target)
    if kind == "surface":
        points = np.ascontiguousarray(target.triangles.mean(axis=1)[::7])
        normals = np.ascontiguousarray(boundary.normals[::7])
        chunk = dict(points=points, normals=normals, weights=np.ones(len(points)), patch_ids=np.full(len(points), -1, np.int64))
        reference = surface_leg(scene, target, points, normals, ports, (len(ports), 1, len(points)), (), np.ones(1), case.policy)
    else:
        edge_ids = np.arange(0, len(boundary.edges.ends), 7, dtype=np.int64)
        points = np.ascontiguousarray(boundary.edges.vertices[boundary.edges.ends[edge_ids]].mean(axis=1))
        chunk = dict(points=points, weights=np.ones(len(points)), edge_ids=edge_ids)
        reference = edge_leg(scene, target, points, edge_ids, ports, (len(ports), 1, len(points)), (), case.policy)
    try:
        actual = module._v2_test_trace_chunk(handle, 0, kind, chunk, 0)
        assert np.array_equal(actual["lit"], reference.lit[:, 0])
        if kind == "edge":
            assert np.array_equal(actual["canonical_visible"], reference.canonical_visible[:, 0])
        assert np.any(actual["lit"]) and np.any(~actual["lit"])
    finally:
        handle.close()
