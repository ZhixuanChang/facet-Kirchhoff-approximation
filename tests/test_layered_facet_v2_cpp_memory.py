"""Combined host/device budgets are enforced before native allocations."""
from dataclasses import replace
import numpy as np
import pytest
from layered_v2_cpp_cases import make_case, compare_group


def test_workspace_includes_prepare_upload_overlap_and_fft():
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp, estimate_layered_v2_cuda_cpp_workspace
    case = make_case("small_streamed", mode="direct")
    with prepare_layered_facet_v2_cuda_cpp(case.scene, case.record, case.policy) as plan:
        firing = next(plan.iter_fmc([0, 1]))
        stats = plan.stats()
        assert stats["preparation_peak_bytes"] >= 2 * plan._packet.host_snapshot_bytes
        assert stats["fft_work_bytes"] > 0
        assert stats["planned_workspace_bytes"] >= stats["owned_host_bytes"] + stats["owned_device_bytes"] - stats["cache_bytes"]
        assert stats["workspace_peak_bytes"] <= case.policy.workspace_mb * 1024**2
        assert firing.rf.dtype == np.float32
    estimate = estimate_layered_v2_cuda_cpp_workspace(case.scene, case.record, case.policy)
    assert estimate >= stats["workspace_peak_bytes"]


def test_low_budget_shrinks_cache_without_changing_physics():
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
    case = make_case("small_streamed", mode="direct")
    policy = replace(case.policy, frequency_block=7, tx_block=2, triangle_subdivisions=2)
    frequencies = np.array([900000., 500000., 700000., 500000., 800000., 600000., 750000.])
    with prepare_layered_facet_v2_cuda_cpp(case.scene, case.record, policy) as roomy:
        expected = roomy.response_block(frequencies, [1, 0])
        summary = roomy._prepared.summary()
    with prepare_layered_facet_v2_cuda_cpp(case.scene, case.record, replace(policy, workspace_mb=1)) as bounded:
        actual = bounded.response_block(frequencies, [1, 0])
        stats = bounded.stats()
        assert bounded._prepared.node_counts == summary["node_counts"]
        assert bounded._prepared.edge_panels == summary["edge_panels"]
        assert compare_group(actual, expected, tolerance=1e-6).passed
        assert stats["effective_blocks"]["nodes"] > 0
        assert stats["effective_blocks"]["frequency"] < 7 or stats["effective_blocks"]["nodes"] < 512
        assert stats["workspace_peak_bytes"] <= 1024**2
        assert stats["cache_evictions"] > 0


def test_ray_and_edge_pair_caches_reuse_only_identical_inputs():
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
    case = make_case("small_streamed", mode="direct")
    outputs = []
    for cache in (False, True):
        with prepare_layered_facet_v2_cuda_cpp(case.scene, case.record, replace(case.policy, cache_edge_pairs=cache)) as plan:
            first = plan.response_block([750000., 600000.], [0, 1])
            before = plan.stats()
            repeat = plan.response_block([750000., 600000.], [0, 1])
            stats = plan.stats()
            assert np.array_equal(first, repeat)
            assert stats["cache_hits"] > before["cache_hits"]
            assert stats["gpu_executions"] - before["gpu_executions"] < before["gpu_executions"] - before["probe_executions"]
            assert stats["edge_pair_cache_hits"] > 0 if cache else stats["edge_pair_cache_hits"] == 0
            swapped = plan.response_block([600000., 750000.], [1, 0])
            assert np.array_equal(first[:, :, ::-1, :, ::-1], swapped)
            outputs.append(first)
    assert np.array_equal(*outputs)


def test_owned_node_cache_can_be_rebuilt_under_budget():
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
    case = make_case("small_streamed", mode="direct")
    policy = replace(case.policy, triangle_subdivisions=3)
    with prepare_layered_facet_v2_cuda_cpp(case.scene, case.record, policy) as roomy:
        expected = roomy.response_block([750000., 600000.], [1, 0])
        counts = roomy._prepared.node_counts
        digest = roomy._prepared.summary()["geometry_sha256"]
    with prepare_layered_facet_v2_cuda_cpp(case.scene, case.record, replace(policy, workspace_mb=1)) as bounded:
        actual = bounded.response_block([750000., 600000.], [1, 0])
        assert bounded._prepared.targets[0].get("lazy") is True
        assert bounded._prepared.node_counts == counts
        assert bounded._prepared.summary()["geometry_sha256"] == digest
        assert compare_group(actual, expected, tolerance=1e-6).passed
        assert bounded.stats()["workspace_peak_bytes"] <= 1024**2


def test_response_preflight_is_independent_of_spreading_fmc_memory():
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
    from muss.sim.layered_facet_v2 import prepare_layered_facet_v2
    case = make_case("small_layered_soft", mode="direct")
    with prepare_layered_facet_v2(case.scene, case.record, case.policy) as reference:
        expected = reference.response_block([750000., 1000000.], [1, 0])
    policy = replace(case.policy, workspace_mb=1, temporal_spreading_order=12)
    with prepare_layered_facet_v2_cuda_cpp(case.scene, case.record, policy) as plan:
        actual = plan.response_block([750000., 1000000.], [1, 0])
        assert compare_group(actual, expected, tolerance=1e-6).passed
        with pytest.raises(MemoryError):
            next(plan.iter_fmc([0], True, True, return_spectrum=True))
        assert np.array_equal(actual, plan.response_block([750000., 1000000.], [1, 0]))
