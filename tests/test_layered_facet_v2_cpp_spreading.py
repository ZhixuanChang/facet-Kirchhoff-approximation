"""Compare each temporal interpolation order with the same Python execution route."""
from dataclasses import replace
import numpy as np
import pytest
from layered_v2_cpp_cases import make_case, compare_group


@pytest.mark.parametrize("order", [8, 10, 12, 14, 16, 18, 20])
@pytest.mark.parametrize("material", ["soft", "rigid"])
def test_spreading_orders_match_same_order_python(order, material):
    from muss.sim.layered_facet_v2 import prepare_layered_facet_v2
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
    case = make_case("small_layered_"+material, mode="spreading")
    policy = replace(case.policy, temporal_spreading_order=order)
    with prepare_layered_facet_v2(case.scene, case.record, policy) as reference:
        expected = list(reference.iter_fmc([1, 0], True, True))
    with prepare_layered_facet_v2_cuda_cpp(case.scene, case.record, policy) as plan:
        actual = list(plan.iter_fmc([1, 0], True, True, return_spectrum=True))
        for a, b in zip(actual, expected):
            for name in ("rf", "spectrum", "component_rf", "mechanism_rf"):
                result = compare_group(getattr(a, name), getattr(b, name), tolerance=1e-6)
                assert result.passed, (name, result)
            assert a.metadata["temporal_backend"] == "lossless high-order periodic delay spreading"
            assert a.metadata["temporal_spreading_order"] == order
        assert plan.stats()["fft_executions"] >= 4
        assert plan.stats()["workspace_peak_bytes"] <= policy.workspace_mb*1024**2


def test_low_sampling_auxiliary_grid():
    from muss.sim.layered_facet_v2 import prepare_layered_facet_v2
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
    case = make_case("small_layered_soft", mode="spreading")
    record = replace(case.record, fs=4e6)
    with prepare_layered_facet_v2(case.scene, record, case.policy) as reference:
        expected = next(reference.iter_fmc([0], True, True))
    with prepare_layered_facet_v2_cuda_cpp(case.scene, record, case.policy) as plan:
        actual = next(plan.iter_fmc([0], True, True, return_spectrum=True))
        assert actual.metadata["auxiliary_sampling_factor"] == 8
        assert compare_group(actual.mechanism_rf, expected.mechanism_rf, tolerance=1e-6).passed
    with prepare_layered_facet_v2(case.scene, record, replace(case.policy, temporal_spreading_order=0)) as direct:
        control = next(direct.iter_fmc([0], True, True))
    # This is the original approximation control, distinct from same-route parity.
    np.testing.assert_allclose(expected.spectrum, control.spectrum, rtol=1e-8, atol=1e-8)


def test_spreading_repeatability_and_response_stays_direct():
    from muss.sim.layered_facet_v2 import prepare_layered_facet_v2
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
    case = make_case("small_layered_rigid", mode="spreading")
    with prepare_layered_facet_v2(case.scene, case.record, replace(case.policy, temporal_spreading_order=0)) as reference:
        expected = reference.response_block([1200000., 800000., 1200000.], [1, 0])
    with prepare_layered_facet_v2_cuda_cpp(case.scene, case.record, case.policy) as plan:
        first = list(plan.iter_fmc([1, 0], True, True, return_spectrum=True))
        response = plan.response_block([1200000., 800000., 1200000.], [1, 0])
        assert compare_group(response, expected, tolerance=1e-6).passed
        second = list(plan.iter_fmc([1, 0], True, True, return_spectrum=True))
        for a, b in zip(first, second):
            for name in ("rf", "spectrum", "component_rf", "mechanism_rf"):
                assert np.array_equal(getattr(a, name), getattr(b, name))


@pytest.mark.parametrize("slope_only", [False, True])
def test_derivative_train_frequency_factor(slope_only):
    from muss.sim._layered_facet_v2_spreading import _table, _deposit
    from muss.sim.layered_facet_v2_cuda_cpp import _load_v2_native
    positions = np.array([-.2, 0., 12.125, 255.875, 256.25])
    values = np.array([1.+.3j, -.1+.2j, .3-.5j, 2.-.8j, -.7+.4j])
    constants = np.zeros_like(values) if slope_only else values
    slopes = values if slope_only else np.zeros_like(values)
    active = np.array([0, 1, 3, 37, 127], dtype=np.int64)
    frequencies = active/2.
    train = np.zeros(256, complex)
    derivative = np.zeros_like(train)
    _deposit(positions, constants, slopes, _table(12), train, derivative)
    expected = (np.fft.ifft(train)[active] + np.fft.ifft(derivative)[active]*frequencies)*256
    result = _load_v2_native()._v2_test_spreading(positions, constants, slopes, 256, 12, active, frequencies)
    np.testing.assert_allclose(result["table"], _table(12), rtol=0, atol=3e-15)
    np.testing.assert_allclose(result["train"], train, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(result["derivative"], derivative, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(result["response"], expected, rtol=1e-12, atol=1e-12)


def test_spreading_complex_tir_background():
    from muss.sim.layered_facet_v2 import BoundaryScene, Medium, Layer, Interface, Ports, Path, Event, Record, prepare_layered_facet_v2
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
    case = make_case("small_layered_soft", mode="spreading")
    medium = Medium((Layer("fast", 4., 1.), Layer("slow", 2., 1.)), (Interface("top", 0., "fast", "slow"),))
    scene = BoundaryScene(medium, Ports([[-.5, 0., .3], [.5, 0., .3]], .001, .001), (), (Path("R", (Event("reflect", "top"),)),))
    record = Record(40., 2048, 2.)
    with prepare_layered_facet_v2(scene, record, case.policy) as reference:
        expected = next(reference.iter_fmc([0], True, True))
    with prepare_layered_facet_v2_cuda_cpp(scene, record, case.policy) as plan:
        actual = next(plan.iter_fmc([0], True, True, return_spectrum=True))
        assert compare_group(actual.spectrum, expected.spectrum, tolerance=1e-6).passed
        assert compare_group(actual.mechanism_rf, expected.mechanism_rf, tolerance=1e-6).passed
