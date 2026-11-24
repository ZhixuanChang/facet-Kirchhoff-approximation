"""CUDA visibility modes, independent scene controls and selected rigid S."""
from dataclasses import replace
import numpy as np
import pytest


def cylinder(label="body", center=(0., 0., .010), radius=.001, length=.004, sides=12):
    from muss.sim.layered_facet_v2 import BoundaryTarget
    angle = 2*np.pi*np.arange(sides)/sides
    ring = np.column_stack((radius*np.cos(angle), np.zeros(sides), radius*np.sin(angle)))
    low = ring + [0., -length/2, 0.]
    high = ring + [0., length/2, 0.]
    triangles = []
    for i in range(sides):
        j = (i+1) % sides
        triangles.extend(((low[i], high[i], low[j]), (low[j], high[i], high[j]),
                          ([0., -length/2, 0.], low[i], low[j]),
                          ([0., length/2, 0.], high[j], high[i])))
    return BoundaryTarget(label, "water", np.asarray(triangles)+center, "rigid",
                          topology="closed_convex", features="literal_polyhedron")


def cylinder_case(*, two=True, select_both=True, chunk=32):
    from muss.sim.layered_facet_v2 import BoundaryScene, Layer, Medium, Ports, Path, Event, Record, V2Policy
    targets = (cylinder("near", (.0006, 0., .006)), cylinder("far", (0., 0., .010))) if two else (cylinder(),)
    paths = tuple(Path(t.id, (Event("scatter", t.id),)) for t in targets[:None if select_both else 1])
    ports = Ports([[-.0015, -.0004, 0.], [.0015, .0004, 0.]], .0003, .0005)
    scene = BoundaryScene(Medium((Layer("water", 1500., 1000.),), ()), ports, targets, paths)
    record = Record(4e6, 128, 500000.)
    policy = V2Policy(triangle_order=2, edge_order=2, aperture_order=(2, 2),
                      frequency_block=4, tx_block=2, integration_chunk_size=chunk,
                      workspace_mb=64., temporal_spreading_order=0)
    return scene, record, policy


@pytest.mark.parametrize("controls", [
    dict(visibility_algorithm="wrong"), dict(occlusion_scope="wrong"),
    dict(mechanisms=("fringe",)), dict(mechanisms="surface"),
    dict(visibility_diagnostics=1),
])
def test_invalid_visibility_controls_rejected(controls):
    from muss.sim._layered_facet_v2_cpp_inputs import snapshot_inputs
    scene, record, policy = cylinder_case(two=False)
    with pytest.raises(ValueError):
        snapshot_inputs(scene, record, policy, **controls)


def test_scene_requires_explicit_surface_and_visibility():
    from muss.sim._layered_facet_v2_cpp_inputs import snapshot_inputs
    scene, record, policy = cylinder_case()
    with pytest.raises(ValueError, match="surface"):
        snapshot_inputs(scene, record, policy, occlusion_scope="scene")
    with pytest.raises(ValueError, match="visibility"):
        snapshot_inputs(scene, record, replace(policy, visibility=False),
                        occlusion_scope="scene", mechanisms=("surface",))


def test_scene_snapshot_keeps_unselected_occluder_and_identity():
    from muss.sim._layered_facet_v2_cpp_inputs import snapshot_inputs
    scene, record, policy = cylinder_case(select_both=False)
    packet = snapshot_inputs(scene, record, policy, occlusion_scope="scene",
                             mechanisms=("surface",), visibility_algorithm="bvh")
    assert packet.target_ids == ("near",)
    assert len(packet.geometry["occluder_triangles"]) == sum(len(t.triangles) for t in scene.targets)
    assert not packet.geometry["occluder_triangles"].flags.writeable
    changed = replace(scene, targets=(scene.targets[0], cylinder("far", (.0001, 0., .010))))
    other = snapshot_inputs(changed, record, policy, occlusion_scope="scene",
                            mechanisms=("surface",), visibility_algorithm="bvh")
    assert packet.visibility_identity != other.visibility_identity
    assert packet.native_controls(precision="mixed", device=0)["occlusion_scope"] == "scene"


def test_execution_identity_changes_with_medium_record_and_execution_policy():
    from muss.sim.layered_facet_v2 import Layer
    from muss.sim._layered_facet_v2_cpp_inputs import snapshot_inputs
    scene, record, policy = cylinder_case(two=False)
    controls = dict(occlusion_scope="scene", mechanisms=("surface",), visibility_algorithm="bvh")
    original = snapshot_inputs(scene, record, policy, **controls).visibility_identity
    changed = replace(scene, medium=replace(scene.medium, layers=(Layer("water", 1600., 1000.),)))
    identities = [snapshot_inputs(changed, record, policy, **controls).visibility_identity,
                  snapshot_inputs(scene, replace(record, fc=450000.), policy, **controls).visibility_identity,
                  snapshot_inputs(scene, record, replace(policy, tx_block=1), **controls).visibility_identity]
    assert all(identity != original for identity in identities)


@pytest.mark.parametrize("kind", ["touch", "overlap", "nested", "soft"])
def test_scene_rejects_unsupported_body_combinations(kind):
    from muss.sim._layered_facet_v2_cpp_inputs import snapshot_inputs
    scene, record, policy = cylinder_case(two=False)
    body = scene.targets[0]
    offset = dict(touch=.002, overlap=.001, nested=0.)
    other = replace(body, id="other", material="soft") if kind == "soft" else cylinder(
        "other", (offset[kind], 0., .010), radius=.0005 if kind == "nested" else .001)
    scene = replace(scene, targets=(body, other))
    with pytest.raises(ValueError):
        snapshot_inputs(scene, record, policy, occlusion_scope="scene", mechanisms=("surface",))


def test_scene_allows_separated_bodies_with_overlapping_aabbs():
    from muss.sim._layered_facet_v2_cpp_inputs import snapshot_inputs
    scene, record, policy = cylinder_case(two=False)
    scene = replace(scene, targets=scene.targets+(cylinder("other", (.0016, 0., .0116)),))
    packet = snapshot_inputs(scene, record, policy, occlusion_scope="scene", mechanisms=("surface",))
    assert len(packet.geometry["occluder_triangles"]) == 96


def test_scene_rejects_full_aperture_intersection_missed_by_corners():
    from muss.sim.layered_facet_v2 import Ports
    from muss.sim._layered_facet_v2_cpp_inputs import snapshot_inputs
    scene, record, policy = cylinder_case(two=False)
    scene = replace(scene, targets=(cylinder(center=(0., 0., 0.)),),
                    ports=Ports([[0., 0., 0.]], .006, .006))
    with pytest.raises(ValueError, match="aperture"):
        snapshot_inputs(scene, record, policy, occlusion_scope="scene", mechanisms=("surface",))


def test_scene_budget_preflight_covers_unselected_body_before_validation(monkeypatch):
    from muss.sim import _layered_facet_v2_cpp_visibility as visibility
    from muss.sim._layered_facet_v2_cpp_inputs import snapshot_inputs
    scene, record, policy = cylinder_case(select_both=False)
    scene = replace(scene, targets=(scene.targets[0], cylinder("far", (0., 0., .010), sides=64)))
    def expensive_validation(*args):
        raise AssertionError("Scene validation allocated before its workspace preflight")
    monkeypatch.setattr(visibility, "validate_scene_visibility", expensive_validation)
    with pytest.raises(MemoryError, match="scene validation"):
        snapshot_inputs(scene, record, replace(policy, workspace_mb=.125),
                        occlusion_scope="scene", mechanisms=("surface",))


@pytest.mark.parametrize("chunk", [0, 32])
def test_surface_only_matches_existing_selected_s_and_skips_edges(chunk):
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp as prepare
    scene, record, policy = cylinder_case(two=False, chunk=chunk)
    f = np.array([400000., 500000., 600000.])
    with prepare(scene, record, policy) as plan:
        full = plan.response_block(f, [0, 1])
    with prepare(scene, record, policy, mechanisms=("surface",)) as plan:
        selected = plan.response_block(f, [0, 1])
        assert plan.metadata["mechanism_labels"] == ("surface",)
        assert plan.stats()["native_stage_counts"]["float64"]["edges"] == 0
        assert selected.shape == (1, 1, 2, 2, 3)
        assert np.array_equal(selected[0], full[1])
        firings = list(plan.iter_fmc([0], return_mechanisms=True))
        assert firings[0].mechanism_rf.shape[:2] == (1, 1)
        assert np.array_equal(firings[0].rf, firings[0].mechanism_rf[0, 0])


def segment_handle(triangles, algorithm, precision="mixed"):
    from layered_v2_cpp_cases import make_case
    from muss.sim.layered_facet_v2 import BoundaryTarget
    from muss.sim._layered_facet_v2_cpp_inputs import snapshot_inputs
    from muss.sim.layered_facet_v2_cuda_cpp import _load_v2_native
    case = make_case("small_streamed", mode="direct")
    target = BoundaryTarget("target", "fluid", triangles)
    scene = replace(case.scene, targets=(target,))
    packet = snapshot_inputs(scene, case.record, case.policy,
                             visibility_algorithm=algorithm, visibility_diagnostics=True)
    native = _load_v2_native()
    return native, native.create_layered_v2_plan(packet.native_geometry(),
                                                packet.native_controls(precision=precision, device=0))


@pytest.mark.parametrize("precision", ["mixed", "fp32_execution"])
@pytest.mark.parametrize("scale,shift", [(1., 0.), (1e-6, 0.), (1e3, 1e4)])
def test_forced_segments_literal_boundary_controls(precision, scale, shift):
    triangle = np.array([[[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]]])
    starts = np.array([[0., 0., -1.], [2., 0., -1.], [0., 0., -1.],
                       [0., 1., -1.], [0., -1., -1.], [0., 0., 0.],
                       [-2., 0., 1e-4], [0., 0., -1e-4], [0., 0., -1e-4]])
    ends = np.array([[0., 0., 1.], [2., 0., 1.], [0., 0., 0.],
                     [0., 1., 1.], [0., -1., 1.], [0., 0., 1.],
                     [2., 0., 1e-4], [0., 0., 1e-4], [.1, 0., 1e-4]])
    expected = np.array([True, False, False, True, True, False, False, True, True])
    results = []
    for algorithm in ("brute_force", "bvh"):
        native, handle = segment_handle(triangle*scale+shift, algorithm, precision)
        try:
            result = native._v2_test_segments(handle, 0, np.ascontiguousarray(starts*scale+shift),
                                              np.ascontiguousarray(ends*scale+shift), 64)
            results.append(result)
            assert np.array_equal(result, expected)
            assert handle.stats()["visibility"]["triangle_tests"] > 0
        finally:
            handle.close()
    assert np.array_equal(*results)


def test_bvh_stack_exhaustion_uses_recorded_correct_fallback():
    triangle = np.array([[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]])
    triangles = np.array([triangle+[4.*i, 0., 0.] for i in range(17)])
    native, handle = segment_handle(triangles, "bvh")
    try:
        result = native._v2_test_segments(handle, 0, np.array([[0., 0., -1.], [2., 0., -1.]]),
                                          np.array([[0., 0., 1.], [2., 0., 1.]]), 1)
        assert result.tolist() == [True, False]
        assert handle.stats()["visibility"]["fallback_queries"] > 0
    finally:
        handle.close()


def scene_handle(scene, record, policy, algorithm, scope="target", precision="mixed"):
    from muss.sim._layered_facet_v2_cpp_inputs import snapshot_inputs
    from muss.sim.layered_facet_v2_cuda_cpp import _load_v2_native
    packet = snapshot_inputs(scene, record, policy, visibility_algorithm=algorithm,
                             occlusion_scope=scope, mechanisms=("surface",), visibility_diagnostics=True)
    native = _load_v2_native()
    return native, native.create_layered_v2_plan(packet.native_geometry(),
                                                packet.native_controls(precision=precision, device=0))


def test_finite_cylinder_independent_side_cap_and_terminal_controls():
    scene, record, policy = cylinder_case(two=False)
    center = np.array([0., 0., .010])
    starts = center + np.array([[-.003, 0., 0.], [.003, 0., .003],
                                [0., -.004, 0.], [0., 0., -.003], [-.003, 0., 0.]])
    ends = center + np.array([[.003, 0., 0.], [.004, 0., .003],
                              [0., .004, 0.], [0., 0., -.002], [-.001, 0., 0.]])
    # The smooth finite cylinder has r=1 mm, |y|<=2 mm. These rays
    # cross its diameter/caps or stay strictly outside; the last ends at x=-r.
    expected = [True, False, True, False, False]
    for algorithm in ("brute_force", "bvh"):
        native, handle = scene_handle(scene, record, policy, algorithm)
        try:
            assert native._v2_test_segments(handle, 0, starts, ends, 64).tolist() == expected
        finally:
            handle.close()


def trace_centroids(scene, record, policy, algorithm, scope="target"):
    from muss.sim._layered_facet_v2_geometry import compile_boundary
    selected = next(t for t in scene.targets if t.id == scene.paths[0].split()[1])
    points = np.ascontiguousarray(selected.triangles.mean(axis=1))
    normals = np.ascontiguousarray(compile_boundary(selected).normals)
    chunk = dict(points=points, normals=normals, weights=np.ones(len(points)),
                 patch_ids=np.full(len(points), -1, dtype=np.int64))
    native, handle = scene_handle(scene, record, policy, algorithm, scope)
    try:
        return native._v2_test_trace_chunk(handle, 0, "surface", chunk, 0), handle.stats()
    finally:
        handle.close()


def test_single_cylinder_auto_and_forced_illumination_masks_agree():
    scene, record, policy = cylinder_case(two=False)
    masks = [trace_centroids(scene, record, policy, mode)[0] for mode in ("auto", "brute_force", "bvh")]
    assert np.any(masks[0]["lit"]) and np.any(~masks[0]["lit"])
    for mask in masks[1:]:
        assert np.array_equal(mask["lit"], masks[0]["lit"])
    for key in ("valid", "front", "visible", "lit"):
        assert np.array_equal(masks[1][key], masks[2][key])


def test_unselected_near_body_occludes_far_body_in_scene_scope():
    scene, record, policy = cylinder_case()
    scene = replace(scene, paths=(scene.paths[1],))
    target, _ = trace_centroids(scene, record, policy, "brute_force")
    brute, _ = trace_centroids(scene, record, policy, "brute_force", "scene")
    bvh, stats = trace_centroids(scene, record, policy, "bvh", "scene")
    for key in ("valid", "front", "visible", "lit"):
        assert np.array_equal(brute[key], bvh[key])
    assert np.any(target["lit"] & ~bvh["lit"])
    assert np.any(bvh["lit"])
    assert stats["visibility"]["bvh_queries"] > 0
    assert stats["visibility"]["box_tests"] > 0


@pytest.mark.parametrize("tx_lit,rx_lit,expected", [
    (True, True, -6.625+4j), (False, True, -2.75+1.75j),
    (True, False, -3.875+2.25j), (False, False, 0j),
])
def test_rigid_s_keeps_the_opposite_term_when_one_leg_is_occluded(tx_lit, rx_lit, expected):
    from muss.sim.layered_facet_v2_cuda_cpp import _load_v2_native
    native = _load_v2_native()
    actual = native._v2_test_surface_pair(1+2j, 3-1j, -2+.5j, .25+4j, tx_lit, rx_lit, 2.)
    assert actual == expected


def test_public_stats_record_build_response_rf_and_cache_reuse():
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp as prepare
    scene, record, policy = cylinder_case(chunk=0)
    with prepare(scene, record, policy, mechanisms=("surface",), occlusion_scope="scene",
                 visibility_algorithm="bvh", visibility_diagnostics=True) as plan:
        plan.response_block([450000., 500000.], [0, 1])
        first = plan.stats()
        plan.response_block([450000., 500000.], [0, 1])
        second = plan.stats()
        list(plan.iter_fmc([0]))
        last = plan.stats()
        assert first["timings"]["prepare_seconds"] > 0
        assert last["timings"]["response_seconds"] > 0
        assert last["timings"]["rf_synthesis_seconds"] > 0
        assert last["workload"]["scene_target_count"] == 2
        assert second["visibility"]["cached_queries"] > first["visibility"]["cached_queries"]
        assert second["visibility"]["tree_build_seconds"] == first["visibility"]["tree_build_seconds"]
        assert first["execution_identity"] == last["execution_identity"]


def test_workspace_reserves_measured_cuda_local_memory_for_traversal():
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp as prepare
    scene, record, policy = cylinder_case()
    with prepare(scene, record, policy, visibility_algorithm="bvh", mechanisms=("surface",), occlusion_scope="scene") as plan:
        stats = plan.stats()
        local = stats["visibility"]["kernel_local_bytes_per_thread"]
        assert local >= 64*4
        # This fixture launches 2 ports * 4 aperture nodes * 32 surface nodes.
        assert stats["visibility"]["traversal_budget_reservation_bytes"] >= 256*local


@pytest.mark.parametrize("two,scope,chunk", [(False, "target", 32), (False, "scene", 0),
                                            (True, "scene", 32), (True, "scene", 0)])
def test_complete_public_acquisition_keeps_phase_signed_rf_and_coherent_tx(two, scope, chunk):
    from tools.layered_v2_cpp_validation.bvh_acceptance import run_acquisition, relative_metrics
    scene, record, policy = cylinder_case(two=two, chunk=chunk)
    weights = np.array([.7+.2j, -.1+.4j])
    brute = run_acquisition(scene, record, policy, "brute_force", scope, weights)
    bvh = run_acquisition(scene, record, policy, "bvh", scope, weights)
    for name in ("H_sc", "D_sc"):
        metric = relative_metrics(brute[name], bvh[name])
        assert metric["passed"]
        assert metric["relative_l2"] <= 1e-6
        assert max(metric["channel_relative_l2"]) <= 1e-6
    np.testing.assert_allclose(bvh["H_sc"], weights[0]*bvh["H_tx"][0]+weights[1]*bvh["H_tx"][1], rtol=1e-14, atol=0)
    spectrum = np.zeros((2, record.nfft//2+1), dtype=complex)
    spectrum[:, bvh["active"]] = np.conj(bvh["H_sc"])*record.pulse_spectrum()[bvh["active"]]
    assert np.array_equal(bvh["D_sc"], np.fft.irfft(spectrum, n=record.nfft))
    assert bvh["D_sc"].min() < 0 < bvh["D_sc"].max()
    assert bvh["H_sc"].shape == (2, len(bvh["active"]))


@pytest.mark.parametrize("magnitude", [1e-30, 1e-300])
def test_zero_reference_requires_zero_difference_and_reports_absolute_error(magnitude):
    from tools.layered_v2_cpp_validation.bvh_acceptance import relative_metrics
    zeros = np.zeros((2, 3), dtype=complex)
    assert relative_metrics(zeros, zeros)["passed"]
    changed = zeros.copy()
    changed[1, 1] = magnitude*1j
    metrics = relative_metrics(zeros, changed)
    assert not metrics["passed"]
    assert metrics["maximum_absolute_error"] == magnitude


def test_tiny_nonzero_reference_keeps_relative_error_instead_of_underflowing():
    from tools.layered_v2_cpp_validation.bvh_acceptance import relative_metrics
    reference = np.array([[1e-300j, 0j], [0j, 0j]])
    actual = reference.copy()
    actual[0, 0] = 2e-300j
    metrics = relative_metrics(reference, actual)
    assert not metrics["passed"]
    assert metrics["relative_l2"] == 1.
    assert metrics["channel_relative_l2"] == [1., 0.]


def test_scene_order_triangle_order_and_blocks_preserve_outputs():
    from tools.layered_v2_cpp_validation.bvh_acceptance import run_acquisition, relative_metrics
    scene, record, policy = cylinder_case()
    weights = np.array([1., .3j])
    first = run_acquisition(scene, record, policy, "bvh", "scene", weights)
    rng = np.random.default_rng(20261116)
    targets = tuple(replace(t, triangles=t.triangles[rng.permutation(len(t.triangles))],
                            features="literal_polyhedron") for t in reversed(scene.targets))
    other_scene = replace(scene, targets=targets)
    other_policy = replace(policy, integration_chunk_size=64, frequency_block=3, tx_block=1)
    other = run_acquisition(other_scene, record, other_policy, "bvh", "scene", weights)
    assert relative_metrics(first["H_sc"], other["H_sc"])["passed"]
    assert relative_metrics(first["D_sc"], other["D_sc"])["passed"]


def test_bvh_budget_refusal_and_creation_failures_release_all_resources():
    from muss.sim._layered_facet_v2_cpp_inputs import snapshot_inputs
    from muss.sim.layered_facet_v2_cuda_cpp import _load_v2_native
    scene, record, policy = cylinder_case()
    packet = snapshot_inputs(scene, record, policy, occlusion_scope="scene", mechanisms=("surface",),
                             visibility_algorithm="brute_force")
    native = _load_v2_native()
    before = native._v2_test_resource_counts()
    controls = packet.native_controls(precision="mixed", device=0)
    handle = native.create_layered_v2_plan(packet.native_geometry(), controls)
    used = handle.stats()["owned_host_bytes"]+handle.stats()["owned_device_bytes"]
    handle.close()
    controls.update(visibility_algorithm="bvh", workspace_bytes=used)
    with pytest.raises(MemoryError):
        native.create_layered_v2_plan(packet.native_geometry(), controls)
    assert native._v2_test_resource_counts() == before
    controls["workspace_bytes"] = 64*1024**2
    failures = 0
    try:
        for after in range(1, 36):
            native._v2_test_set_failure("upload", after)
            try:
                handle = native.create_layered_v2_plan(packet.native_geometry(), controls)
            except RuntimeError as error:
                assert "injected V2" in str(error)
                failures += 1
            else:
                handle.close()
            finally:
                native._v2_test_set_failure(None)
            assert native._v2_test_resource_counts() == before
    finally:
        native._v2_test_set_failure(None)
    assert failures >= 20


def test_partial_bvh_upload_failure_is_released_and_rebuild_succeeds():
    from muss.sim.layered_facet_v2_cuda_cpp import _load_v2_native, prepare_layered_facet_v2_cuda_cpp as prepare
    native = _load_v2_native()
    scene, record, policy = cylinder_case()
    before = native._v2_test_resource_counts()
    try:
        native._v2_test_set_failure("bvh_upload")
        with pytest.raises(RuntimeError, match="injected V2"):
            prepare(scene, record, policy, visibility_algorithm="bvh", occlusion_scope="scene", mechanisms=("surface",))
    finally:
        native._v2_test_set_failure(None)
    assert native._v2_test_resource_counts() == before
    with prepare(scene, record, policy, visibility_algorithm="bvh", occlusion_scope="scene", mechanisms=("surface",)) as plan:
        assert np.isfinite(plan.response_block([500000.], [0])).all()
    assert native._v2_test_resource_counts() == before


@pytest.mark.parametrize("name,mode", [("small_streamed", "direct"), ("small_streamed", "spreading"),
                                       ("small_layered_rigid", "direct"), ("small_layered_rigid", "spreading")])
@pytest.mark.parametrize("precision", ["mixed", "fp32_execution"])
def test_target_forced_modes_preserve_supported_layered_screen_edge_and_precision(name, mode, precision):
    from layered_v2_cpp_cases import make_case
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp as prepare
    case = make_case(name, mode=mode)
    results = []
    for algorithm in ("brute_force", "bvh"):
        with prepare(case.scene, case.record, case.policy, visibility_algorithm=algorithm, precision=precision) as plan:
            result = plan.response_block(case.query_frequencies[:3], [0, 1])
            rf = next(plan.iter_fmc([0])).rf
            results.append((result, rf))
    assert np.array_equal(results[0][0], results[1][0])
    assert np.array_equal(results[0][1], results[1][1])


@pytest.mark.parametrize("faces", [4, 5, 17])
def test_bvh_leaf_boundaries_and_random_queries_skip_unrelated_faces(faces):
    triangle = np.array([[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]])
    triangles = np.array([triangle+[4.*i, 0., 0.] for i in range(faces)])
    rng = np.random.default_rng(20261116)
    starts = np.column_stack((rng.uniform(-2., 4.*faces, 512), rng.uniform(-1.5, 1.5, 512), -np.ones(512)))
    ends = starts.copy()
    ends[:, 2] = 1.
    results, counts = [], []
    for algorithm in ("brute_force", "bvh"):
        native, handle = segment_handle(triangles, algorithm)
        try:
            results.append(native._v2_test_segments(handle, 0, starts, ends, 64))
            counts.append(handle.stats()["visibility"])
        finally:
            handle.close()
    assert np.array_equal(*results)
    assert np.any(results[0]) and np.any(~results[0])
    assert counts[1]["triangle_tests"] < counts[0]["triangle_tests"]
    assert counts[1]["fallback_queries"] == 0


def test_scene_multiple_near_and_far_hits_match_independent_geometry():
    scene, record, policy = cylinder_case()
    starts = np.array([[-.003, 0., .006], [-.003, 0., .010], [0., 0., 0.], [.003, 0., 0.]])
    ends = np.array([[.003, 0., .006], [.003, 0., .010], [0., 0., .014], [.003, 0., .014]])
    for algorithm in ("brute_force", "bvh"):
        native, handle = scene_handle(scene, record, policy, algorithm, "scene")
        try:
            assert native._v2_test_segments(handle, 0, starts, ends, 64).tolist() == [True, True, True, False]
        finally:
            handle.close()


def test_scene_public_fmc_matches_independent_response_rf_synthesis():
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp as prepare
    from tools.layered_v2_cpp_validation.bvh_acceptance import run_acquisition, relative_metrics
    scene, record, policy = cylinder_case()
    response = run_acquisition(scene, record, policy, "bvh", "scene", [1., 1.])
    with prepare(scene, record, policy, visibility_algorithm="bvh", occlusion_scope="scene", mechanisms=("surface",)) as plan:
        firings = list(plan.iter_fmc([0, 1], return_spectrum=True))
    for tx, firing in enumerate(firings):
        spectrum = np.zeros((2, record.nfft//2+1), dtype=complex)
        spectrum[:, response["active"]] = response["H_tx"][tx].conj()*record.pulse_spectrum()[response["active"]]
        expected = np.fft.irfft(spectrum, n=record.nfft)
        assert relative_metrics(expected, firing.rf)["passed"]
        np.testing.assert_allclose(firing.spectrum, spectrum, rtol=1e-6, atol=1e-12)
