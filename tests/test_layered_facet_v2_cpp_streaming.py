"""Node tiling preserves complete quadrature panels and physical edges."""
from dataclasses import replace
import numpy as np
import pytest
from layered_v2_cpp_cases import make_case, compare_group


@pytest.mark.parametrize("nodes,frequencies,transmit,cache", [(64, 3, 1, False), (257, 7, 2, True)])
def test_cached_and_streamed_same_discretization(nodes, frequencies, transmit, cache):
    from muss.sim.layered_facet_v2 import prepare_layered_facet_v2
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
    case = make_case("small_streamed", mode="direct")
    policy = replace(case.policy, integration_chunk_size=nodes, frequency_block=frequencies, tx_block=transmit, cache_edge_pairs=cache)
    with prepare_layered_facet_v2(case.scene, case.record, policy) as reference:
        expected = list(reference.iter_fmc([0, 1], True, True))
    with prepare_layered_facet_v2_cuda_cpp(case.scene, case.record, policy) as plan:
        actual = list(plan.iter_fmc([0, 1], True, True, return_spectrum=True))
        for out, ref in zip(actual, expected):
            for name in ("rf", "spectrum", "component_rf", "mechanism_rf"):
                assert compare_group(getattr(out, name), getattr(ref, name), tolerance=1e-6).passed
        assert plan.stats()["effective_blocks"]["nodes"] <= nodes
        assert plan.stats()["workspace_peak_bytes"] <= policy.workspace_mb * 1024**2
    with prepare_layered_facet_v2_cuda_cpp(case.scene, case.record, replace(policy, integration_chunk_size=0)) as cached:
        controls = list(cached.iter_fmc([0, 1], True, True, return_spectrum=True))
    for a, b in zip(actual, controls):
        for name in ("rf", "spectrum", "component_rf", "mechanism_rf"):
            assert compare_group(getattr(a, name), getattr(b, name), tolerance=1e-6).passed


@pytest.mark.parametrize("nodes,nf,tx", [(64, 3, [1]), (257, 7, [1, 0])])
def test_composite_surface_uses_requested_spatial_blocks(nodes, nf, tx):
    from muss.sim.layered_facet_v2 import prepare_layered_facet_v2
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
    case = make_case("small_streamed", mode="direct")
    policy = replace(case.policy, integration_chunk_size=nodes, frequency_block=nf, tx_block=len(tx), surface_max_edge=.0004)
    frequencies = np.linspace(600000., 900000., nf)
    with prepare_layered_facet_v2(case.scene, case.record, policy) as reference:
        expected = reference.response_block(frequencies, tx)
    with prepare_layered_facet_v2_cuda_cpp(case.scene, case.record, policy) as plan:
        actual = plan.response_block(frequencies, tx)
        assert plan.stats()["effective_blocks"]["nodes"] == nodes
        assert compare_group(actual, expected, tolerance=1e-6).passed


def test_chunk_tail_keeps_whole_panel():
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
    case = make_case("small_streamed", mode="direct")
    policy = replace(case.policy, integration_chunk_size=257, surface_max_edge=.0004)
    with prepare_layered_facet_v2_cuda_cpp(case.scene, case.record, policy) as plan:
        for kind, panel, count in zip(("surface", "edge"), (policy.triangle_order**2, policy.edge_order), plan._prepared.node_counts[0]):
            sizes = [len(c["weights"]) for c in plan._prepared.iter_chunks(0, kind, 257)]
            assert sum(sizes) == count
            assert all(0 < n <= 257 and n % panel == 0 for n in sizes)
            assert any(n < 257 // panel * panel for n in sizes)


def test_surface_refinement_preserves_physical_edges():
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
    case = make_case("small_streamed", mode="direct")
    meshes = []
    for subdivisions in (0, 2):
        with prepare_layered_facet_v2_cuda_cpp(case.scene, case.record, replace(case.policy, integration_chunk_size=64, triangle_subdivisions=subdivisions)) as plan:
            target = plan._packet.geometry["targets"][0]
            meshes.append((target["edge_ends"].copy(), target["edge_vertices"].copy(), plan._prepared.edge_panels))
    for a, b in zip(*meshes):
        assert np.array_equal(a, b)


def test_streaming_rejects_layered_background_and_spreading():
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
    case = make_case("small_layered_soft", mode="direct")
    with pytest.raises(ValueError, match="homogeneous direct"):
        prepare_layered_facet_v2_cuda_cpp(case.scene, case.record, replace(case.policy, integration_chunk_size=64))
    with pytest.raises(ValueError):
        replace(case.policy, integration_chunk_size=64, temporal_spreading_order=12)
