"""Legal high-order panels fit bounded preparation without an arbitrary cap."""
from dataclasses import replace
import numpy as np
import pytest
from layered_v2_cpp_cases import make_case
from test_layered_facet_v2_cpp_geometry import assert_groups
from muss.sim.layered_facet_v2 import Ports, prepare_layered_facet_v2
from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp, _load_v2_native


def high_order_case(order, mode):
    case = make_case("small_streamed", mode=mode)
    ports = Ports(case.scene.ports.centers[:1], .0002, .0004)
    policy = replace(case.policy, triangle_order=order, triangle_subdivisions=1,
                     aperture_order=(1, 1), tx_block=1, workspace_mb=256.)
    return replace(case, scene=replace(case.scene, ports=ports), policy=policy, tx_indices=(0,))


@pytest.fixture(scope="module", params=[(23, "direct"), (23, "spreading"),
                                       (64, "direct"), (64, "spreading")])
def high_order_reference(request):
    case = high_order_case(*request.param)
    with prepare_layered_facet_v2(case.scene, case.record, case.policy) as reference:
        response = reference.response_block(case.query_frequencies, [0])
        firing = next(reference.iter_fmc([0], True, True))
    return case, response, firing


@pytest.mark.parametrize("lazy", [False, True])
def test_high_order_full_acquisition_matches_python(high_order_reference, lazy):
    case, response, firing = high_order_reference
    budget = (1.5 if case.policy.triangle_order == 23 else 12.) if lazy else 256.
    policy = replace(case.policy, workspace_mb=budget)
    native = _load_v2_native()
    before = native._v2_test_resource_counts()
    with prepare_layered_facet_v2_cuda_cpp(case.scene, case.record, policy) as plan:
        assert bool(plan._prepared.targets[0].get("lazy")) == lazy
        assert_groups(plan.response_block(case.query_frequencies, [0]), response)
        actual = next(plan.iter_fmc([0], True, True, return_spectrum=True))
        assert np.array_equal(actual.time, firing.time)
        for output in ("rf", "spectrum", "component_rf", "mechanism_rf"):
            assert_groups(getattr(actual, output), getattr(firing, output))
        assert plan.stats()["workspace_peak_bytes"] <= budget * 1024**2
    assert native._v2_test_resource_counts() == before


def test_high_order_insufficient_workspace_releases_resources():
    case = high_order_case(64, "direct")
    native = _load_v2_native()
    before = native._v2_test_resource_counts()
    with pytest.raises(MemoryError):
        prepare_layered_facet_v2_cuda_cpp(case.scene, case.record,
                                        replace(case.policy, workspace_mb=1.))
    assert native._v2_test_resource_counts() == before
