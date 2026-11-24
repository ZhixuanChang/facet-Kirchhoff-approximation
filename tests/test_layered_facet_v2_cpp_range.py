"""Output-specific IEEE range checks and a controlled inverse transform."""
import numpy as np
import pytest


def native():
    from muss.sim.layered_facet_v2_cuda_cpp import _load_v2_native
    return _load_v2_native()


def test_output_subnormal_rounding():
    quantum = float(np.nextafter(np.float32(0), np.float32(1)))
    values = np.array([0., -0., .5*quantum, 1.5*quantum, 2.5*quantum,
                       -1.5*quantum, np.finfo(np.float32).tiny, 1., np.finfo(np.float32).max])
    actual = native()._v2_test_cast(values)
    assert actual.dtype == np.float32
    assert np.array_equal(actual.view(np.uint32), values.astype(np.float32).view(np.uint32))
    complex_values = values + 1j*values[::-1]
    assert np.array_equal(native()._v2_test_cast(complex_values).view(np.uint32), complex_values.astype(np.complex64).view(np.uint32))


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, float(np.finfo(np.float32).max)*1.01])
def test_nonfinite_or_out_of_range_output_raises(value):
    with pytest.raises(FloatingPointError):
        native()._v2_test_cast(np.array([1., value]))
    with pytest.raises(FloatingPointError):
        native()._v2_test_cast(np.array([1.+0j, complex(1., value)]))


def test_fft_scale_crop_and_endpoint_imaginary_parts():
    rng = np.random.default_rng(8101)
    spectrum = rng.normal(size=(3, 2, 2, 3, 33)) + 1j*rng.normal(size=(3, 2, 2, 3, 33))
    result = native()._v2_test_finish(spectrum, 64, 47, 7, "mixed")
    full = np.fft.irfft(spectrum, n=64)[..., :47]
    expected = dict(rf=np.fft.irfft(spectrum.sum(axis=(0, 1)), n=64)[..., :47],
                    spectrum=spectrum.sum(axis=(0, 1)),
                    component_rf=full.sum(axis=0).transpose(1, 0, 2, 3),
                    mechanism_rf=full.transpose(2, 0, 1, 3, 4))
    for name, values in expected.items():
        np.testing.assert_allclose(result[name], values, rtol=1e-6, atol=1e-7)


def test_range_checks_only_requested_outputs():
    spectrum = np.zeros((3, 1, 1, 1, 17), np.complex128)
    spectrum[0, 0, 0, 0, 0] = float(np.finfo(np.float32).max)*2
    result = native()._v2_test_finish(spectrum, 32, 32, 0, "mixed")
    assert np.isfinite(result["rf"]).all()
    with pytest.raises(FloatingPointError):
        native()._v2_test_finish(spectrum, 32, 32, 1, "mixed")
    spectrum[0, 0, 0, 0, 0] *= 100
    spectrum[1] = -spectrum[0]
    result = native()._v2_test_finish(spectrum, 32, 32, 2, "mixed")
    assert np.count_nonzero(result["rf"]) == np.count_nonzero(result["component_rf"]) == 0
    with pytest.raises(FloatingPointError):
        native()._v2_test_finish(spectrum, 32, 32, 4, "mixed")


def test_nonfinite_fft_intermediate_outside_crop_is_rejected():
    spectrum = np.zeros((3, 1, 1, 1, 33), np.complex128)
    spectrum[0, 0, 0, 0].real = np.where(np.arange(33) % 2, -1., 1.)*(np.finfo(np.float64).max/48)
    with pytest.raises(FloatingPointError):
        native()._v2_test_finish(spectrum, 64, 1, 0, "mixed")

