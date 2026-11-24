"""Bounded direct integration must retain the V2 physical response."""
from dataclasses import replace
from pathlib import Path as FilePath
import numpy as np
import pytest
from numpy.testing import assert_allclose

from muss.sim.layered_facet_v2 import (Layer, Interface, Medium, Ports, Event, Path,
    BoundaryTarget, BoundaryScene, Record, V2Policy, prepare_layered_facet_v2,
    estimate_layered_v2_workspace)


def item(material="soft"):
    vertices = np.array([[-.001, -.0005, 0], [.001, -.0005, 0],
                         [.001, .0005, 0], [-.001, .0005, 0]])
    target = BoundaryTarget("plate", "fluid", vertices[[[0, 1, 2], [0, 2, 3]]], material)
    return BoundaryScene(Medium((Layer("fluid", 1500., 1.),), ()),
        Ports([[-.002, 0, -.012], [.001, .0003, -.012]], .0002, .0004),
        (target,), (Path("direct", (Event("scatter", "plate"),)),))


def settings(**options):
    return V2Policy(triangle_order=4, edge_order=8, aperture_order=(2, 2),
                    temporal_spreading_order=0, frequency_block=3, tx_block=2,
                    workspace_mb=64., **options)


def rec():
    return Record(6e6, 512, 750000.)


@pytest.mark.parametrize("material", ["soft", "rigid"])
def test_streamed_chunks_preserve_finite_aperture_mechanisms(material):
    assert hasattr(V2Policy, "integration_chunk_size"), "V2 lacks bounded spatial integration"
    scene = item(material)
    f = np.array([398437.5, 750000., 1101562.5])
    with prepare_layered_facet_v2(scene, rec(), settings()) as cached:
        expected = cached.response_block(f, [0, 1])
    for size in (64, 257):
        with prepare_layered_facet_v2(scene, rec(), settings(integration_chunk_size=size)) as plan:
            actual = plan.response_block(f, [0, 1])
            assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)
            assert plan.metadata["integration_backend"] == "streamed direct"
            assert plan.estimated_bytes <= 64*1024**2


def test_refined_integration_preserves_area_and_physical_edges():
    from muss.sim._layered_facet_v2_streaming import surface_chunks
    scene = item()
    original_ids = scene.targets[0].features.ids
    policy = settings(integration_chunk_size=128, surface_max_edge=.0003)
    chunks = list(surface_chunks(scene.targets[0], policy))
    area = sum(weights.sum() for _, _, weights in chunks)
    assert_allclose(area, 4e-6, rtol=1e-13)
    assert all(len(points) <= 128 for points, _, _ in chunks)
    assert scene.targets[0].features.ids == original_ids
    first_moment = sum((points*weights[:, None]).sum(axis=0) for points, _, weights in chunks)
    assert_allclose(first_moment, 0., atol=1e-20)


def test_streaming_preflight_rejects_memory_before_quadrature(monkeypatch):
    import muss.sim._layered_facet_v2_streaming as stream
    policy = settings(integration_chunk_size=128)
    expected = estimate_layered_v2_workspace(item(), rec(), policy)
    with prepare_layered_facet_v2(item(), rec(), policy) as plan:
        assert plan.estimated_bytes == expected
    def forbidden(*args, **kwargs):
        raise AssertionError("quadrature allocated before budget guard")
    monkeypatch.setattr(stream, "surface_chunks", forbidden)
    with pytest.raises(MemoryError):
        prepare_layered_facet_v2(item(), rec(), replace(policy, workspace_mb=.001))


def test_streamed_record_and_unsupported_routes_fail_explicitly():
    policy = settings(integration_chunk_size=64)
    with pytest.raises(ValueError, match="record"):
        prepare_layered_facet_v2(item(), replace(rec(), nfft=32), policy)
    medium = Medium((Layer("fluid", 1500., 1.),),
                    (Interface("wall", .02, "fluid", None, "rigid"),))
    with pytest.raises(ValueError, match="homogeneous direct"):
        prepare_layered_facet_v2(replace(item(), medium=medium), rec(), policy)
    with pytest.raises(ValueError, match="temporal_spreading_order"):
        replace(policy, temporal_spreading_order=12)


def test_streamed_spectral_fmc_and_response_use_same_convention():
    policy = replace(settings(integration_chunk_size=128), spectral_threshold=.01,
                     frequency_block=64)
    with prepare_layered_facet_v2(item(), rec(), policy) as plan:
        firing = next(plan.iter_fmc([0]))
        expected = plan.response_block(plan.frequencies[:64], [0])
        spectrum = expected.sum(axis=(0, 1))[0].conj()*plan.pulse[:64]
        assert_allclose(firing.spectrum[:, plan.active[:64]], spectrum, rtol=1e-12, atol=1e-12)
        assert_allclose(firing.mechanism_rf.sum(axis=(0, 1)), firing.rf, rtol=1e-12, atol=1e-12)
        with pytest.raises(ValueError, match="TX"):
            plan.response_block([750000.], [0, 0])
    with pytest.raises(RuntimeError, match="closed"):
        plan.response_block([750000.], [0])


def test_streamed_record_bounds_continuous_aperture_not_only_gauss_nodes():
    scene = replace(item(), ports=Ports([[0., 0., -.012]], .1, .1))
    policy = replace(settings(integration_chunk_size=64), aperture_order=(1, 1))
    with pytest.raises(ValueError, match="record"):
        prepare_layered_facet_v2(scene, rec(), policy)
    # The aperture includes an axial point closer than every order-two Gauss node.
    policy = replace(policy, aperture_order=(2, 2))
    with pytest.raises(ValueError, match="record"):
        prepare_layered_facet_v2(scene, replace(rec(), t0=25e-6), policy)


def test_streamed_large_aperture_rejects_before_support_probe_allocations(monkeypatch):
    import muss.sim._layered_facet_v2_streaming as stream
    archive = FilePath(__file__).resolve().parents[1]/'tests/data/layered_facet_v2/sphere_mesh_n5.npz'
    with np.load(archive, allow_pickle=False) as raw:
        target = BoundaryTarget('ball', 'fluid', raw['vertices'][raw['faces']],
            topology='closed_convex', features='literal_polyhedron')
    scene = BoundaryScene(Medium((Layer('fluid', 1500., 1.),), ()),
        Ports([[0., 0., -.012]], .1, .1), (target,),
        (Path('direct', (Event('scatter', 'ball'),)),))
    policy = V2Policy(triangle_order=1, edge_order=2, integration_chunk_size=2,
        aperture_order=(64, 64), temporal_spreading_order=0, frequency_block=1,
        tx_block=1, workspace_mb=40.)
    def forbidden(*args, **kwargs):
        raise AssertionError('ray support probe allocated before memory guard')
    monkeypatch.setattr(stream, 'edge_partition', forbidden)
    with pytest.raises(MemoryError):
        prepare_layered_facet_v2(scene, rec(), policy)


def test_tangent_rigid_surface_mask_is_stable_under_integration_refinement():
    from scipy.spatial.transform import Rotation
    rotation = Rotation.from_rotvec([.31, .47, .23]).as_matrix()
    vertices = np.array([[-.001, -.0005, 0], [.001, -.0005, 0],
                         [.001, .0005, 0], [-.001, .0005, 0]])@rotation.T
    target = BoundaryTarget('plate', 'fluid', vertices[[[0, 1, 2], [0, 2, 3]]], 'rigid')
    a, b, c = vertices[:3]
    source = a+3*(b-a)+2*(c-a)
    normal = rotation[:, 2]
    scene = BoundaryScene(Medium((Layer('fluid', 1500., 1.),), ()),
        Ports(np.stack((source, -.012*normal)), 1e-9, 1e-9), (target,),
        (Path('direct', (Event('scatter', 'plate'),)),))
    for maximum in (0., .0005, .0003):
        policy = replace(settings(integration_chunk_size=128), triangle_order=8,
                         aperture_order=(1, 1), surface_max_edge=maximum)
        with prepare_layered_facet_v2(scene, rec(), policy) as plan:
            result = plan.response_block([750000.], [0])
            assert abs(result[1, 0, 0, 1, 0]) < 1e-10


def test_streaming_budgets_tx_rx_frequency_contraction_before_preparation():
    centers = np.column_stack((np.linspace(-.002, .002, 32),
                               np.zeros(32), np.full(32, -.012)))
    scene = replace(item(), ports=Ports(centers, 1e-9, 1e-9))
    policy = V2Policy(triangle_order=1, edge_order=2, integration_chunk_size=4,
        aperture_order=(1, 1), temporal_spreading_order=0, frequency_block=1024,
        tx_block=32, workspace_mb=100.)
    with pytest.raises(MemoryError):
        prepare_layered_facet_v2(scene, rec(), policy)


@pytest.mark.parametrize('material,expected', [
    ('soft', [[-2., -.375-.625j], [-4.875+.75j, -6.75]]),
    ('rigid', [[-.125+1.25j, .375+.625j], [4.875-.75j, 1.5+6.5j]]),
])
def test_batched_surface_contraction_preserves_complex_incident_masks(material, expected):
    from muss.sim._layered_facet_v2_integral import surface_response_batched
    a = (np.array([[1+1j, 2], [3, 4-1j]]), np.array([[2, 3j], [4, 5]]),
         np.array([[1+1j, 0], [0, 4-1j]]), np.array([[2, 0], [0, 5]]))
    b = (np.array([[2, 1], [1j, 3]]), np.array([[1j, 2], [3, 4j]]),
         np.array([[0, 1], [1j, 0]]), np.array([[0, 2], [3, 0]]))
    a = tuple(np.stack((x, 2*x), axis=-1) for x in a)
    b = tuple(np.stack((x, 3*x), axis=-1) for x in b)
    result = surface_response_batched(a, b, np.array([.25, .75]), 2., material)
    assert_allclose(result[..., 0], expected, rtol=0, atol=1e-14)
    assert_allclose(result[..., 1], 6*np.array(expected), rtol=0, atol=1e-13)
