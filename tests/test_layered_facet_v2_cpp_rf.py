"""Complete native acquisitions and independently selected output payloads."""
from dataclasses import replace
from itertools import product
import numpy as np
import pytest
from layered_v2_cpp_cases import make_case, compare_group


@pytest.fixture(scope="module")
def direct_reference():
    from muss.sim.layered_facet_v2 import prepare_layered_facet_v2
    case = make_case("small_streamed", mode="direct")
    with prepare_layered_facet_v2(case.scene, case.record, case.policy) as plan:
        firings = list(plan.iter_fmc([1, 0]))
    return case, firings


@pytest.mark.parametrize("spectrum,components,mechanisms", list(product([False, True], repeat=3)))
def test_rf_all_output_switches(direct_reference, spectrum, components, mechanisms):
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
    case, expected = direct_reference
    with prepare_layered_facet_v2_cuda_cpp(case.scene, case.record, case.policy) as plan:
        prepared_transfer = plan.stats()["device_to_host_bytes"]
        baseline = list(plan.iter_fmc([1, 0]))
        before = plan.stats()
        actual = list(plan.iter_fmc([1, 0], return_components=components,
                                   return_mechanisms=mechanisms, return_spectrum=spectrum))
        after = plan.stats()
        assert after["fft_executions"] > before["fft_executions"] > 0
        for got, want, rf_only in zip(actual, expected, baseline):
            assert got.tx == want.tx
            assert got.rf.dtype == np.float32 and got.time.dtype == np.float64
            assert np.array_equal(got.time, want.time)
            assert np.array_equal(got.rf, rf_only.rf)
            assert compare_group(got.rf, want.rf, tolerance=1e-6).passed
            assert rf_only.spectrum is rf_only.component_rf is rf_only.mechanism_rf is None
            assert rf_only.metadata["component_sum_relative_error"] is None
            for name, enabled, dtype in (("spectrum", spectrum, np.complex64),
                    ("component_rf", components, np.float32), ("mechanism_rf", mechanisms, np.float32)):
                value = getattr(got, name)
                if enabled:
                    assert value.dtype == dtype and value.flags.c_contiguous
                    assert compare_group(value, getattr(want, name), tolerance=1e-6).passed
                else:
                    assert value is None
            diagnostic = got.metadata["component_sum_relative_error"]
            assert (diagnostic is not None) == (components or mechanisms)
            if diagnostic is not None:
                assert diagnostic < 1e-6
            for path in case.scene.path_ids:
                for kind in ("surface", "edge"):
                    assert got.metadata["path_diagnostics"][path][kind] == want.metadata["path_diagnostics"][path][kind]
                norms = got.metadata["path_diagnostics"][path]["mechanism_rf_l2"]
                assert (norms is not None) == mechanisms
                if mechanisms:
                    np.testing.assert_allclose(norms, want.metadata["path_diagnostics"][path]["mechanism_rf_l2"], rtol=1e-6, atol=0)
        if spectrum and components and mechanisms:
            assert after["device_to_host_bytes"] - before["device_to_host_bytes"] > before["device_to_host_bytes"] - prepared_transfer
    assert all(np.isfinite(f.rf).all() for f in actual)


def test_oversampled_spectrum_tx_tail_and_nonzero_t0():
    from muss.sim.layered_facet_v2 import BoundaryScene, Ports, prepare_layered_facet_v2
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
    case = make_case("small_streamed", mode="direct")
    ports = Ports(np.concatenate((case.scene.ports.centers, [[.0002, -.0004, -.012]])), .0002, .0004)
    scene = BoundaryScene(case.scene.medium, ports, case.scene.targets, case.scene.paths)
    record = replace(case.record, t0=1e-6)
    policy = replace(case.policy, frequency_oversample=3, frequency_block=7)
    with prepare_layered_facet_v2(scene, record, policy) as plan:
        expected = list(plan.iter_fmc([2, 0, 1]))
    with prepare_layered_facet_v2_cuda_cpp(scene, record, policy) as plan:
        actual = list(plan.iter_fmc([2, 0, 1], return_spectrum=True, return_components=True, return_mechanisms=True))
        again = list(plan.iter_fmc([1], return_spectrum=True))
        assert np.array_equal(again[0].rf, actual[-1].rf)
        assert np.array_equal(again[0].spectrum, actual[-1].spectrum)
        for got, want in zip(actual, expected):
            assert got.spectrum.shape == (3, record.nfft*3//2+1)
            for name in ("rf", "spectrum", "component_rf", "mechanism_rf"):
                assert compare_group(getattr(got, name), getattr(want, name), tolerance=1e-6).passed
            inactive = np.ones(got.spectrum.shape[-1], bool)
            inactive[plan.active] = False
            assert np.count_nonzero(got.spectrum[:, inactive]) == 0
            assert np.array_equal(got.time, record.time)


def test_native_worker_full_coverage_and_resident_reuse():
    from tools.layered_v2_cpp_validation.worker import WorkerSession, run_case
    case = make_case("small_streamed", mode="direct")
    # This exercises the worker contract, not a performance measurement.
    with WorkerSession(clock=lambda: 0.) as session:
        first = run_case(case, "cuda_cpp", "mixed", "all", "complete", session)
        assert first["status"] == "complete", first["error"]
        assert first["stats"]["native"]["fft_executions"] > 0
        assert all(session.output_data[f"tx_{i}_spectrum"].dtype == np.complex64 for i in case.tx_indices)
        second = run_case(case, "cuda_cpp", "mixed", "rf", "resident", session)
        assert second["status"] == "complete", second["error"]
        assert first["identity"]["plan_serial"] == second["identity"]["plan_serial"]
        assert second["active_bins"] == first["active_bins"]
        assert set(session.output_data) == {f"tx_{i}_{name}" for i in case.tx_indices for name in ("rf", "time")}

