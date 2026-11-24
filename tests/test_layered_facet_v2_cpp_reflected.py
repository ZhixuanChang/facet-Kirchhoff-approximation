"""Layered path composition, independent targets and unoccluded backgrounds."""
from dataclasses import replace
from contextlib import closing
import numpy as np
import pytest
from layered_v2_cpp_cases import make_case, compare_group
from muss.sim.layered_facet_v2 import BoundaryScene, Medium, Interface, Event, Path, Ports
from muss.sim.layered_facet_v2 import prepare_layered_facet_v2
from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp


@pytest.mark.parametrize("material", ["soft", "rigid"])
@pytest.mark.parametrize("lossy", [False, True])
def test_layered_dd_rd_dr_wall_full_rf(material, lossy):
    case = make_case("small_layered_" + material, mode="direct")
    scene, policy = case.scene, case.policy
    if lossy:
        medium = replace(scene.medium, layers=tuple(replace(layer, attenuation=1.5+i) for i, layer in enumerate(scene.medium.layers)))
        scene = BoundaryScene(medium, scene.ports, scene.targets, scene.paths)
        policy = replace(policy, temporal_spreading_order=12)
    with prepare_layered_facet_v2(scene, case.record, policy) as reference:
        expected_response = reference.response_block(case.query_frequencies, [0, 1])
        expected = list(reference.iter_fmc([0, 1]))
    with prepare_layered_facet_v2_cuda_cpp(scene, case.record, policy) as plan:
        response = plan.response_block(case.query_frequencies, [0, 1])
        assert compare_group(response, expected_response, tolerance=1e-6).passed
        assert compare_group(response[:, 1], response[:, 2].transpose(0, 2, 1, 3), tolerance=1e-6).passed
        actual = list(plan.iter_fmc([0, 1], return_spectrum=True, return_components=True, return_mechanisms=True))
        for got, want in zip(actual, expected):
            assert np.count_nonzero(got.mechanism_rf[0, :3]) == 0
            assert np.count_nonzero(got.mechanism_rf[1:, 3]) == 0
            for name in ("rf", "spectrum", "component_rf", "mechanism_rf"):
                assert compare_group(getattr(got, name), getattr(want, name), tolerance=1e-6).passed
            assert got.metadata["temporal_backend"] == "direct frequency sum"
            assert got.metadata["background_unoccluded"] is True


@pytest.mark.parametrize("terminal,sign", [("soft", -1.), ("rigid", 1.)])
def test_background_only_matches_analytic_image_source(terminal, sign):
    from muss.sim._layered_facet_v2_cpp_inputs import snapshot_inputs
    case = make_case("small_streamed", mode="direct")
    medium = Medium(case.scene.medium.layers, (Interface("bottom", .03, "fluid", None, terminal),))
    scene = BoundaryScene(medium, case.scene.ports, (), (Path("wall", (Event("reflect", "bottom"),)),))
    packet = snapshot_inputs(scene, case.record, case.policy)
    points = packet.geometry["aperture_points"]
    image = points.copy();image[..., 2] = .06-image[..., 2]
    distance = np.linalg.norm(image[:, :, None, None]-points[None, None], axis=-1)
    green = sign/(4*np.pi*distance[..., None])*np.exp(2j*np.pi*distance[..., None]/1500.*case.query_frequencies)
    weights = packet.geometry["aperture_weights"]
    expected = np.einsum("a,d,bardf->brf", weights, weights, green)
    with prepare_layered_facet_v2_cuda_cpp(scene, case.record, case.policy) as plan:
        actual = plan.response_block(case.query_frequencies, [0, 1])
        assert compare_group(actual[0, 0], expected, tolerance=1e-6).passed
        assert np.count_nonzero(actual[1:]) == 0
        firings = list(plan.iter_fmc([0, 1], return_mechanisms=True))
        assert all(np.count_nonzero(f.mechanism_rf[1:]) == 0 for f in firings)


def test_background_is_independent_of_targets():
    case = make_case("small_layered_soft", mode="direct")
    scene = BoundaryScene(case.scene.medium, case.scene.ports, (), (case.scene.paths[-1],))
    with prepare_layered_facet_v2_cuda_cpp(scene, case.record, case.policy) as plan:
        background = plan.response_block(case.query_frequencies, [0, 1])
    with prepare_layered_facet_v2_cuda_cpp(case.scene, case.record, case.policy) as plan:
        full = plan.response_block(case.query_frequencies, [0, 1])
    assert np.array_equal(background[:, 0], full[:, -1])


@pytest.mark.parametrize("material", ["soft", "rigid"])
def test_multiple_targets_are_independent(material):
    case = make_case("small_streamed", mode="direct")
    first = replace(case.scene.targets[0], material=material)
    second = replace(first, id="other", triangles=first.triangles + [.004, 0., .001], features=None)
    paths = case.scene.paths + (Path("second", (Event("scatter", "other"),)),)
    scene = BoundaryScene(case.scene.medium, case.scene.ports, (first, second), paths)
    with prepare_layered_facet_v2_cuda_cpp(scene, case.record, case.policy) as plan:
        combined = plan.response_block(case.query_frequencies, [0, 1])
    for i, target in enumerate((first, second)):
        individual = BoundaryScene(scene.medium, scene.ports, (target,), (paths[i],))
        with prepare_layered_facet_v2(individual, case.record, case.policy) as reference:
            expected = reference.response_block(case.query_frequencies, [0, 1])
        assert compare_group(combined[:, i], expected[:, 0], tolerance=1e-6).passed


def test_only_terminal_segment_is_occluded():
    from muss.sim._layered_facet_v2_cpp_inputs import snapshot_inputs
    from muss.sim.layered_facet_v2_cuda_cpp import _load_v2_native
    case = make_case("small_streamed", mode="direct")
    medium = Medium(case.scene.medium.layers, (Interface("bottom", .01, "fluid", None, "rigid"),))
    ports = Ports([[.0001, 0., -.02]], 1e-9, 1e-9)
    event, scatter = Event("reflect", "bottom"), Event("scatter", "target")
    scene = BoundaryScene(medium, ports, case.scene.targets, (Path("reflected", (event, scatter, event)),))
    packet = snapshot_inputs(scene, case.record, case.policy)
    chunk = dict(points=np.array([[0., 0., 0.]]), normals=np.array([[0., 0., 1.]]),
                 weights=np.ones(1), patch_ids=np.full(1, -1, np.int64))
    module = _load_v2_native()
    with closing(module.create_layered_v2_plan(packet.native_geometry(), packet.native_controls(precision="mixed", device=0))) as handle:
        actual = module._v2_test_trace_chunk(handle, 0, "surface", chunk, 0)
        assert actual["visible"].all() and actual["lit"].all()
