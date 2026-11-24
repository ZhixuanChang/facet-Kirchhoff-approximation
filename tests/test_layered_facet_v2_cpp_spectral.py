"""Direct complex response parity without pulse or FFT effects."""
from dataclasses import replace
import numpy as np
import pytest
from layered_v2_cpp_cases import make_case, compare_group


@pytest.mark.parametrize("material", ["soft", "rigid"])
@pytest.mark.parametrize("case_id", ["small_streamed", "sphere_80"])
@pytest.mark.parametrize("streamed", [False, True])
def test_complex_mechanisms_match_python_direct(case_id, material, streamed):
    from muss.sim.layered_facet_v2 import BoundaryScene, prepare_layered_facet_v2
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
    case = make_case(case_id, mode="direct")
    target = replace(case.scene.targets[0], material=material)
    scene = BoundaryScene(case.scene.medium, case.scene.ports, (target,), case.scene.paths)
    policy = replace(case.policy, integration_chunk_size=64) if streamed else case.policy
    frequencies = np.array([750000., 398437.5, 750000.])
    with prepare_layered_facet_v2(scene, case.record, policy) as reference:
        expected = reference.response_block(frequencies, [1, 0])
    with prepare_layered_facet_v2_cuda_cpp(scene, case.record, policy) as plan:
        actual = plan.response_block(frequencies, [1, 0])
        assert actual.shape == expected.shape and actual.dtype == np.complex64
        assert actual.flags.c_contiguous
        assert np.count_nonzero(actual[0]) == 0
        assert compare_group(actual, expected, tolerance=1e-6).passed
        assert np.array_equal(actual[..., 0], actual[..., 2])
        again = plan.response_block(frequencies, [1, 0])
        assert np.array_equal(actual, again)
    assert np.isfinite(actual).all()


@pytest.mark.parametrize("frequencies,tx", [(750000., [0]), ([], [0]), ([1., 2., 3., 4.], [0]),
    ([np.inf], [0]), ([-1.], [0]), ([1e20], [0]), ([1.], []), ([1.], [True]),
    ([1.], [0, 0]), ([1.], [0.5]), ([1.], [2])])
def test_invalid_query_does_not_poison_plan(frequencies, tx):
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
    case = make_case("small_streamed", mode="direct")
    with prepare_layered_facet_v2_cuda_cpp(case.scene, case.record, case.policy) as plan:
        with pytest.raises((ValueError, TypeError)):
            plan.response_block(frequencies, tx)
        assert np.isfinite(plan.response_block([750000.], [0])).all()
