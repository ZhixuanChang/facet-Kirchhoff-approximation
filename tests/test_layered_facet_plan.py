"""Behavioral controls for relative-area integration and streamed FMC."""
from dataclasses import replace
import numpy as np
import pytest
from numpy.testing import assert_allclose
from muss.sim.layered_facet import (
    Layer, Interface, Medium, Ports, Target, Event, Path, Scene,
    Record, Policy, prepare_layered_facet,
)
from muss.sim.facetmesh import make_box
from muss.sim._layered_facet_integral import triangle_rule, aperture_rule


def example(material="soft"):
    medium = Medium((Layer("a", 2000., 1000.), Layer("b", 3000., 2000.)),
                    (Interface("top", 0., "a", "b"),
                     Interface("bottom", .03, "b", None, "soft")))
    ports = Ports(np.array([[-.001, 0., -.01], [.001, 0., -.01]]), .0003, .0004)
    target = Target("flaw", "b", make_box((.015, 0., .008), (.0006, .0006, .0006)).triangles,
                    material=material)
    t, r, s = Event("transmit", "top"), Event("reflect", "bottom"), Event("scatter", "flaw")
    paths = (Path("DD", (t, s, t)), Path("RD", (t, r, s, t)), Path("DR", (t, s, r, t)))
    return Scene(medium, ports, (target,), paths)


def record():
    return Record(fs=40e6, nfft=4096, fc=2e6, bandwidth=60.)


def policy(**kwargs):
    return Policy(triangle_order=4, aperture_order=(2, 2), **kwargs)


def test_triangle_integration_has_finite_size_directionality_not_centroid_scatterers():
    # Two triangles make a known square; analytic Fourier transform is sinc*sinc.
    triangles = np.array([[[0., 0., 0.], [.004, 0., 0.], [.004, .003, 0.]],
                          [[0., 0., 0.], [.004, .003, 0.], [0., .003, 0.]]])
    points, normals, weights, ids = triangle_rule(triangles, order=12)
    wave = np.array([1700., 2100., 0.])
    actual = np.sum(weights*np.exp(1j*(points @ wave)))
    expected = .004*.003*np.exp(1j*(1700*.002+2100*.0015))*np.sinc(1700*.004/(2*np.pi))*np.sinc(2100*.003/(2*np.pi))
    assert_allclose(actual, expected, rtol=1e-9, atol=1e-15)
    assert_allclose(weights.sum(), .004*.003, atol=1e-18)


def test_finite_aperture_weights_average_one_uniform_port():
    ports = example().ports
    points, weights = aperture_rule(ports, (3, 4))
    assert points.shape == (2, 12, 3)
    assert_allclose(weights.sum(), 1., atol=1e-15)
    assert_allclose(np.einsum("a,eak->ek", weights, points), ports.centers, atol=1e-15)


def test_components_sum_coherently_and_rd_dr_are_reciprocal_not_self_symmetric():
    with prepare_layered_facet(example(), record(), policy()) as plan:
        firings = list(plan.iter_fmc([0, 1]))
    components = np.stack([f.component_rf for f in firings], axis=1)
    total = np.stack([f.rf for f in firings])
    assert components.shape == (3, 2, 2, 4096)
    assert np.all(np.sqrt(np.sum(components**2, axis=(1, 2, 3))) > 0)
    assert_allclose(total, components.sum(axis=0), rtol=1e-10, atol=1e-12)
    assert np.linalg.norm(components[1]-components[2].transpose(1, 0, 2))/np.linalg.norm(components[1]) < 1e-3
    assert firings[0].metadata["model"] == "layered_facet_area_v1"
    assert firings[0].metadata["units"] == "model_relative"


def test_soft_rigid_target_change_is_a_phase_flip_with_no_peak_renormalization():
    with prepare_layered_facet(example("soft"), record(), policy()) as plan:
        soft = next(plan.iter_fmc([0])).rf.copy()
    with prepare_layered_facet(example("rigid"), record(), policy()) as plan:
        rigid = next(plan.iter_fmc([0])).rf
    assert_allclose(soft, -rigid, rtol=1e-12, atol=1e-14)


def test_structure_only_reflection_keeps_same_waveform_and_matches_image_time():
    medium = Medium((Layer("water", 2000., 1000.),),
                    (Interface("wall", .03, "water", None, "soft"),))
    ports = Ports(np.array([[0., 0., 0.]]), .00001, .00001)
    scene = Scene(medium, ports, (), (Path("wall", (Event("reflect", "wall"),)),))
    with prepare_layered_facet(scene, record(), policy()) as plan:
        firing = next(plan.iter_fmc([0]))
    from scipy.signal import hilbert
    peak = firing.time[np.argmax(abs(hilbert(firing.rf[0])))]
    assert abs(peak-(.06/2000.+record().pulse_center)) < 1/record().fs
    assert np.linalg.norm(firing.rf) > 0


def test_short_record_and_insufficient_memory_are_explicit_failures():
    with pytest.raises(ValueError, match="record"):
        prepare_layered_facet(example(), replace(record(), nfft=64), policy())
    with pytest.raises(MemoryError):
        prepare_layered_facet(example(), record(), policy(workspace_mb=.0001))


def test_closed_plan_cannot_execute_and_optional_components_do_not_change_total():
    plan = prepare_layered_facet(example(), record(), policy())
    a = next(plan.iter_fmc([0], return_components=False))
    b = next(plan.iter_fmc([0], return_components=True))
    assert a.component_rf is None
    assert_allclose(a.rf, b.rf, rtol=1e-13, atol=1e-14)
    plan.close()
    with pytest.raises(RuntimeError, match="closed"):
        next(plan.iter_fmc([0]))


def test_block_sizes_do_not_change_the_physical_aperture_or_result():
    with prepare_layered_facet(example(), record(), policy(frequency_block=7, tx_block=1)) as p:
        a = np.stack([f.rf for f in p.iter_fmc([0, 1])])
    with prepare_layered_facet(example(), record(), policy(frequency_block=23, tx_block=2)) as p:
        b = np.stack([f.rf for f in p.iter_fmc([0, 1])])
    assert_allclose(a, b, rtol=1e-11, atol=1e-11)


def test_inconsistent_shared_edge_winding_is_rejected():
    scene = example()
    triangles = scene.targets[0].triangles.copy()
    triangles[0] = triangles[0, [0, 2, 1]]
    with pytest.raises(ValueError, match="winding"):
        target = Target("flaw", "b", triangles)
        changed = Scene(scene.medium, scene.ports, (target,), scene.paths)
        prepare_layered_facet(changed, record(), policy())


def test_frequency_refinement_can_change_without_changing_output_window():
    # A separate internal FFT padding factor is needed for independent gates.
    coarse_policy = policy(frequency_oversample=1)
    fine_policy = policy(frequency_oversample=2)
    with prepare_layered_facet(example(), record(), coarse_policy) as plan:
        coarse = next(plan.iter_fmc([0]))
        coarse_grid = plan.frequencies.copy()
    with prepare_layered_facet(example(), record(), fine_policy) as plan:
        fine = next(plan.iter_fmc([0]))
        fine_grid = plan.frequencies.copy()
    assert fine.rf.shape == coarse.rf.shape == (2, 4096)
    np.testing.assert_array_equal(fine.time, coarse.time)
    assert np.diff(fine_grid[:2])[0] == pytest.approx(np.diff(coarse_grid[:2])[0]/2)
    assert np.linalg.norm(fine.rf-coarse.rf)/np.linalg.norm(fine.rf) < .02


def test_same_continuous_excitation_has_sampling_rate_independent_amplitude():
    # Doubling fs with equal time support must not halve physical source amplitude.
    with prepare_layered_facet(example(), record(), policy()) as plan:
        a = next(plan.iter_fmc([0])).rf
    faster = replace(record(), fs=80e6, nfft=8192)
    with prepare_layered_facet(example(), faster, policy()) as plan:
        b = next(plan.iter_fmc([0])).rf[..., ::2]
    assert np.linalg.norm(a-b)/np.linalg.norm(a) < .002


def test_structural_echo_is_occluded_by_an_unrequested_target_not_scattered_twice():
    medium = Medium((Layer("water", 2000., 1000.),),
                    (Interface("wall", .03, "water", None, "soft"),))
    ports = Ports(np.array([[0., 0., 0.]]), .00001, .00001)
    blocker = Target("blocker", "water", make_box((0., 0., .01), (.002, .002, .002)).triangles)
    scene = Scene(medium, ports, (blocker,), (Path("wall", (Event("reflect", "wall"),)),))
    with prepare_layered_facet(scene, record(), policy()) as plan:
        assert np.linalg.norm(next(plan.iter_fmc([0])).rf) == 0


def test_each_disconnected_closed_mesh_component_requires_outward_normals():
    outward = make_box((.015, 0., .008), (.004, .004, .004)).triangles
    inward = make_box((.024, 0., .008), (.002, .002, .002)).triangles[:, [0, 2, 1]]
    scene = example()
    with pytest.raises(ValueError, match="winding"):
        target = Target("flaw", "b", np.concatenate((outward, inward)))
        changed = Scene(scene.medium, scene.ports, (target,), scene.paths)
        prepare_layered_facet(changed, record(), policy())


def test_memory_guard_accounts_for_all_retained_structural_routes_and_event_depth():
    medium = Medium((Layer("water", 1500., 1000.),),
                    (Interface("top", 0., None, "water", "rigid"),
                     Interface("bottom", .001, "water", None, "soft")))
    ports = Ports(np.array([[0., 0., .0005], [.0001, 0., .0005]]), .0001, .0001)
    routes = tuple(Path(f"r{n}", tuple(Event("reflect", "bottom" if i % 2 == 0 else "top")
                                      for i in range(n))) for n in range(1, 20, 2))
    scene = Scene(medium, ports, (), routes)
    with pytest.raises(MemoryError):
        prepare_layered_facet(scene, record(), Policy(aperture_order=(8, 8), workspace_mb=32.))


def test_memory_guard_precedes_large_triangle_quadrature_allocation():
    import tracemalloc
    tracemalloc.start()
    try:
        with pytest.raises(MemoryError):
            prepare_layered_facet(example(), record(), Policy(triangle_order=64, workspace_mb=1.))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 1024**2


def test_component_norms_and_visibility_diagnostics_survive_waveform_omission():
    with prepare_layered_facet(example(), record(), policy()) as plan:
        firing = next(plan.iter_fmc([0], return_components=False))
    assert firing.component_rf is None
    diagnostics = firing.metadata["path_diagnostics"]
    for path in ("DD", "RD", "DR"):
        assert diagnostics[path]["component_rf_l2"] > 0
        assert diagnostics[path]["valid_ray_count"] > 0
        assert diagnostics[path]["visible_contribution_pairs"] > 0
        assert diagnostics[path]["unsupported_ray_count"] == 0
