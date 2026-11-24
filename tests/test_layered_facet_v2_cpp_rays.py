"""Native FP64 planning probes and common deterministic geometry."""
from dataclasses import replace
from contextlib import closing
import numpy as np
import pytest
from layered_v2_cpp_cases import make_case
from test_layered_facet_v2_cpp_api import native


def test_homogeneous_probe_matches_tau_gradient_hessian():
    from muss.sim._layered_facet_v2_cpp_inputs import snapshot_inputs
    from muss.sim._layered_facet_v2_rays import trace_boundary_leg
    case = make_case("small_streamed", mode="direct")
    packet = snapshot_inputs(case.scene, case.record, case.policy)
    handle = native().create_layered_v2_plan(packet.native_geometry(), packet.native_controls(precision="mixed", device=0))
    sources = packet.geometry["aperture_points"].reshape(-1, 3)
    points = np.array([[0., 0., 0.], [.0002, -.0001, .0003]])
    try:
        actual = handle.probe(sources, points, 0)
        expected = trace_boundary_leg(case.scene.medium, sources, points, ())
        for key in ("tau", "amplitude", "attenuation", "directions_start", "directions_end", "vertices",
                    "amplitude_gradient", "loss_gradient", "time_gradient", "travel_hessian"):
            np.testing.assert_allclose(actual[key], getattr(expected, key), rtol=2e-13, atol=1e-20)
        assert np.array_equal(actual["valid"], expected.valid)
        assert np.array_equal(actual["status"], expected.status)
        delta = points[None] - sources[:, None]
        distance = np.linalg.norm(delta, axis=-1)
        direction = delta / distance[..., None]
        np.testing.assert_allclose(actual["amplitude"], 1 / (4 * np.pi * distance), rtol=2e-14)
        np.testing.assert_allclose(actual["amplitude_gradient"], -delta / (4 * np.pi * distance[..., None]**3), rtol=2e-13)
        hessian = (np.eye(3) - direction[..., :, None] * direction[..., None, :]) / (1500 * distance[..., None, None])
        np.testing.assert_allclose(actual["travel_hessian"], hessian, rtol=2e-13, atol=1e-20)
        assert handle.stats()["probe_executions"] == 1
    finally:
        handle.close()


@pytest.mark.parametrize("mode", ["direct", "streamed"])
def test_preparation_uses_native_fp64_probes(monkeypatch, mode):
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
    from muss.sim import _layered_facet_rays, _layered_facet_v2_rays, _layered_facet_v2_integral, _layered_facet_v2_streaming
    case = make_case("small_streamed", mode=mode)
    def forbidden(*args, **kwargs):
        raise AssertionError("Native preparation called Python propagation")
    monkeypatch.setattr(_layered_facet_rays, "trace_leg", forbidden)
    monkeypatch.setattr(_layered_facet_v2_rays, "trace_boundary_leg", forbidden)
    monkeypatch.setattr(_layered_facet_v2_integral, "trace_boundary_leg", forbidden)
    for name in ("edge_partition", "stationary_edge_diagnostics", "surface_leg", "edge_leg"):
        monkeypatch.setattr(_layered_facet_v2_integral, name, forbidden)
    monkeypatch.setattr(_layered_facet_v2_streaming, "patch_front", forbidden)
    with prepare_layered_facet_v2_cuda_cpp(case.scene, case.record, case.policy) as mixed:
        summary = mixed._prepared.summary()
        assert mixed.stats()["probe_executions"] > 0
    with prepare_layered_facet_v2_cuda_cpp(case.scene, case.record, case.policy, precision="fp32_execution") as fp32:
        assert fp32._prepared.summary() == summary
        assert fp32.stats()["precision_map"]["planning_probes"] == "float64"


def test_prepared_nodes_equal_python():
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
    from muss.sim.layered_facet_v2 import prepare_layered_facet_v2
    case = make_case("small_streamed", mode="direct")
    with prepare_layered_facet_v2(case.scene, case.record, case.policy) as reference:
        expected = reference.targets["target"]
        with prepare_layered_facet_v2_cuda_cpp(case.scene, case.record, case.policy) as plan:
            for kind, keys in (("surface", ("points", "normals", "weights")),
                               ("edge", ("edge_points", "edge_weights", "edge_ids"))):
                chunks = list(plan._prepared.iter_chunks(0, kind, 31))
                actual_keys = ("points", "normals", "weights") if kind == "surface" else ("points", "weights", "edge_ids")
                for actual_key, reference_key in zip(actual_keys, keys):
                    assert np.array_equal(np.concatenate([row[actual_key] for row in chunks]), expected[reference_key])
            assert plan._prepared.edge_panels[0] == expected["edge_panels"]
            for edge, diagnostics in reference.edge_diagnostics["direct"].items():
                for key, values in diagnostics.items():
                    np.testing.assert_allclose(plan._prepared.edge_diagnostics["direct"][edge][key], values, rtol=2e-12, atol=1e-18, equal_nan=True)


def test_unused_target_does_not_change_preparation():
    from muss.sim.layered_facet_v2 import BoundaryScene
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
    case = make_case("small_streamed", mode="direct")
    unused = replace(case.scene.targets[0], id="unused", triangles=case.scene.targets[0].triangles + [.1, 0., 0.], features=None)
    expanded = BoundaryScene(case.scene.medium, case.scene.ports, case.scene.targets + (unused,), case.scene.paths)
    with prepare_layered_facet_v2_cuda_cpp(case.scene, case.record, case.policy) as base:
        expected = base._prepared.summary()
    with prepare_layered_facet_v2_cuda_cpp(expanded, case.record, case.policy) as extra:
        assert extra._prepared.summary() == expected


def test_short_record_rejected_after_actual_support_probes():
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
    case = make_case("small_streamed", mode="direct")
    with pytest.raises(ValueError, match="record truncates"):
        prepare_layered_facet_v2_cuda_cpp(case.scene, replace(case.record, nfft=32), case.policy)


def test_streamed_support_uses_original_corner_and_box_bounds():
    from muss.sim.layered_facet_v2 import prepare_layered_facet_v2
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
    from muss.sim._layered_facet_v2_streaming import surface_chunks, edge_chunks
    case = make_case("small_streamed", mode="streamed")
    with prepare_layered_facet_v2(case.scene, case.record, case.policy) as reference:
        with prepare_layered_facet_v2_cuda_cpp(case.scene, case.record, case.policy) as plan:
            assert plan._prepared.edge_panels[0] == reference.targets["target"]["edge_panels"]
            assert plan._prepared.node_counts[0] == reference._node_counts["target"]
            np.testing.assert_allclose(plan._prepared.max_delay, reference.metadata["max_delay"], rtol=2e-15)
            assert plan._prepared.edge_diagnostics == {}
            for kind, expected in (("surface", list(surface_chunks(case.scene.targets[0], case.policy))),
                                   ("edge", list(edge_chunks(case.scene.targets[0], plan._prepared.edge_panels[0], case.policy)))):
                actual = list(plan._prepared.iter_chunks(0, kind, case.policy.integration_chunk_size))
                assert len(actual) == len(expected)
                for chunk, arrays in zip(actual, expected):
                    assert np.array_equal(chunk["points"], arrays[0])
                    assert np.array_equal(chunk["weights"], arrays[2 if kind == "surface" else 1])


def test_streamed_closed_body_rejects_inside_ports():
    from muss.sim.layered_facet_v2 import BoundaryScene, Ports
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
    case = make_case("sphere_80", mode="streamed")
    inside = case.scene.targets[0].triangles.mean(axis=(0, 1))[None]
    scene = BoundaryScene(case.scene.medium, Ports(inside, 1e-9, 1e-9), case.scene.targets, case.scene.paths)
    with pytest.raises(ValueError, match="outside closed convex"):
        prepare_layered_facet_v2_cuda_cpp(scene, case.record, case.policy)


def _probe_scene(scene, sources, points, events, policy=None):
    from muss.sim.layered_facet_v2 import Record, V2Policy
    from muss.sim._layered_facet_v2_cpp_inputs import snapshot_inputs
    from muss.sim._layered_facet_v2_rays import trace_boundary_leg
    policy = V2Policy(temporal_spreading_order=0) if policy is None else policy
    packet = snapshot_inputs(scene, Record(6e6, 2048, 750000.), policy)
    expected = trace_boundary_leg(scene.medium, sources, points, events, min_cos=policy.min_cos,
                                  critical_cos=policy.critical_cos, min_interface_distance=policy.min_interface_distance)
    with closing(native().create_layered_v2_plan(packet.native_geometry(), packet.native_controls(precision="mixed", device=0))) as handle:
        actual = handle.probe(np.ascontiguousarray(sources), np.ascontiguousarray(points), packet.routes.index(events))
    assert np.array_equal(actual["valid"], expected.valid)
    assert np.array_equal(actual["status"], expected.status)
    tolerances = dict(tau=1e-18, amplitude=1e-9, attenuation=1e-18, directions_start=1e-13,
                      directions_end=1e-13, vertices=1e-13, amplitude_gradient=1e-7,
                      loss_gradient=1e-15, time_gradient=1e-15, travel_hessian=1e-12)
    for name, atol in tolerances.items():
        np.testing.assert_allclose(actual[name], getattr(expected, name), rtol=3e-11, atol=atol, err_msg=name)
    return actual, expected


def _reflection_scene(rho=1200.):
    from muss.sim.layered_facet_v2 import BoundaryScene, BoundaryTarget, Medium, Layer, Interface, Ports, Path, Event
    medium = Medium((Layer("a", 1500., 1000., 1.3), Layer("b", 2000., rho, 2.2)),
                    (Interface("fluid", 0., "a", "b"),))
    ports = Ports([[0., 0., -.01]], 1e-9, 1e-9)
    triangles = np.array([[[.029, -.001, -.01], [.031, -.001, -.01], [.031, .001, -.01]],
                          [[.029, -.001, -.01], [.031, .001, -.01], [.029, .001, -.01]]])
    target = BoundaryTarget("target", "a", triangles, "soft")
    reflected, scatter = Event("reflect", "fluid"), Event("scatter", "target")
    return BoundaryScene(medium, ports, (target,), (Path("reflection", (reflected, scatter, reflected)),)), (reflected,)


def test_layered_transmission_gradient_hessian_and_axial_limit():
    from muss.sim.layered_facet_v2 import Medium, BoundaryScene
    case = make_case("small_layered_soft", mode="direct")
    medium = Medium(tuple(replace(layer, attenuation=1.2+i) for i, layer in enumerate(case.scene.medium.layers)), case.scene.medium.interfaces)
    scene = BoundaryScene(medium, case.scene.ports, case.scene.targets, case.scene.paths)
    sources = np.array([[0., 0., -.008], [.001, -.0003, -.008]])
    points = np.array([[0., 0., .012], [1e-18, 0., .012], [.003, .0002, .015]])
    actual, _ = _probe_scene(scene, sources, points, (scene.paths[0].events[0],))
    assert actual["time_gradient"][0, 0, 0] == 0
    assert actual["travel_hessian"][0, 0, 0, 0] > 0
    np.testing.assert_array_equal(actual["travel_hessian"][0, 0, 2], 0.)


def test_total_reflection_complex_derivative():
    scene, events = _reflection_scene()
    p = .0006
    distance = .02*p/np.sqrt(1500.**-2-p*p)
    actual, _ = _probe_scene(scene, scene.ports.centers, np.array([[distance, .0, -.01]]), events)
    assert abs(actual["amplitude"].imag).max() > 1
    assert abs(actual["amplitude_gradient"].imag).max() > 1


def test_zero_reflection_keeps_nonzero_derivative():
    scene, events = _reflection_scene(rho=600.)
    p = .000375
    distance = .02*p/np.sqrt(1500.**-2-p*p)
    actual, _ = _probe_scene(scene, scene.ports.centers, np.array([[distance, 0., -.01]]), events)
    assert abs(actual["amplitude"]).max() < 1e-8
    assert abs(actual["amplitude_gradient"]).max() > 1


def test_rotated_medium_origin_covariance():
    from muss.sim.layered_facet_v2 import BoundaryScene, Medium, Ports
    scene, events = _reflection_scene()
    points = np.array([[.02, .005, -.008], [.04, -.003, -.012]])
    base, _ = _probe_scene(scene, scene.ports.centers, points, events)
    axis = np.array([1., 2., 3.]);axis /= np.linalg.norm(axis)
    cross = np.array([[0., -axis[2], axis[1]], [axis[2], 0., -axis[0]], [-axis[1], axis[0], 0.]])
    rotation = np.eye(3) + np.sin(.7)*cross + (1-np.cos(.7))*(cross@cross)
    origin = np.array([.7, -.4, .9])
    transform = lambda x: x@rotation.T + origin
    medium = Medium(scene.medium.layers, scene.medium.interfaces, normal=rotation@scene.medium.normal, origin=origin)
    target = replace(scene.targets[0], triangles=transform(scene.targets[0].triangles), features=None)
    ports = Ports(transform(scene.ports.centers), 1e-9, 1e-9)
    rotated = BoundaryScene(medium, ports, (target,), scene.paths)
    actual, _ = _probe_scene(rotated, ports.centers, transform(points), events)
    for name in ("time_gradient", "loss_gradient", "amplitude_gradient"):
        np.testing.assert_allclose(actual[name], base[name]@rotation.T, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(actual["travel_hessian"], rotation@base["travel_hessian"]@rotation.T, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("mode", ["critical", "grazing", "near", "critical_near", "grazing_near"])
def test_critical_and_interface_guards_match(mode):
    scene, events = _reflection_scene()
    z = -.00005 if "near" in mode else -.01
    source = np.array([[0., 0., z]])
    if "critical" in mode:
        slowness = np.sqrt(1-np.array([.5, 1.5])*.05**2)/2000.
        expected = ["unsupported_critical", "unsupported_near_interface" if "near" in mode else "ok"]
    elif "grazing" in mode:
        slowness = np.sqrt(1-np.array([.005, .02])**2)/1500.
        expected = ["unsupported_grazing", "unsupported_near_interface" if "near" in mode else "ok"]
    else:
        slowness = np.array([.0002, .0003]);expected = ["unsupported_near_interface"]*2
    radius = (.01-z)*slowness/np.sqrt(1500.**-2-slowness**2)
    points = np.column_stack((radius, np.zeros(2), np.full(2, -.01)))
    actual, _ = _probe_scene(scene, source, points, events)
    assert actual["status"][0].tolist() == expected
    for name in ("amplitude_gradient", "loss_gradient", "time_gradient", "travel_hessian"):
        assert np.count_nonzero(actual[name][~actual["valid"]]) == 0


@pytest.mark.parametrize("material", ["soft", "rigid"])
def test_multievent_preparation_matches_python(material):
    from muss.sim.layered_facet_v2 import prepare_layered_facet_v2
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
    case = make_case("small_layered_" + material, mode="direct")
    with prepare_layered_facet_v2(case.scene, case.record, case.policy) as reference:
        with prepare_layered_facet_v2_cuda_cpp(case.scene, case.record, case.policy) as plan:
            expected = reference.targets["target"]
            assert plan._prepared.edge_panels[0] == expected["edge_panels"]
            assert plan._prepared.node_counts[0] == reference._node_counts["target"]
            np.testing.assert_allclose(plan._prepared.max_delay, reference.metadata["max_delay"], rtol=2e-13)
            for path, edges in reference.edge_diagnostics.items():
                for edge, diagnostics in edges.items():
                    for name, values in diagnostics.items():
                        np.testing.assert_allclose(plan._prepared.edge_diagnostics[path][edge][name], values,
                                                   rtol=2e-11, atol=1e-15, equal_nan=True)
            summary = plan._prepared.summary()
        with prepare_layered_facet_v2_cuda_cpp(case.scene, case.record, case.policy, precision="fp32_execution") as plan:
            assert plan._prepared.summary() == summary
