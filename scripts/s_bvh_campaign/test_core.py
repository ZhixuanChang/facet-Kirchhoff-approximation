import numpy as np
import pytest

from s_bvh_campaign.core import metrics, signed_rf, reciprocal_farfield


def test_metrics_zero_reference_is_not_silently_dropped():
    reference = np.array([[1., 0.], [0., 0.]])
    actual = reference.copy()
    actual[1, 0] = 1e-10
    result = metrics(actual, reference)
    assert not result['passed']
    assert result['zero_reference_mismatch']
    assert result['channel_relative_l2'][1] is None


def test_metrics_phase_error_is_counted_and_all_channels_checked():
    reference = np.ones((3, 5), dtype=complex)
    actual = reference.copy()
    actual[2] *= np.exp(0.05j)
    result = metrics(actual, reference)
    assert not result['passed']
    assert result['max_channel_relative_l2'] > .02
    assert metrics(reference, reference)['passed']


def test_metrics_rejects_nonfinite_and_shape_mismatch():
    with pytest.raises(ValueError):
        metrics(np.array([[np.nan]]), np.ones((1, 1)))
    with pytest.raises(ValueError):
        metrics(np.ones((2, 1)), np.ones((1, 1)))


def test_rf_preserves_physical_phase_and_signed_polarity():
    n = 32
    bins = np.arange(n//2+1)
    contract = dict(active_bins=bins.tolist(), fft_size=n, time_s=list(range(n)),
                    pulse_spectrum_real=np.ones(len(bins)).tolist(),
                    pulse_spectrum_imag=np.zeros(len(bins)).tolist())
    h = -np.exp(2j*np.pi*bins*7/n)[None, :]
    result = signed_rf(h, contract)
    expected = np.zeros((1, n)); expected[0, 7] = -1
    np.testing.assert_allclose(result, expected, atol=1e-14)


def test_farfield_reverses_propagation_directions_without_conjugation():
    calls = []
    def directed(incidence, observers):
        calls.append((incidence.copy(), observers.copy()))
        return np.full((len(observers), 2), (1+3j) if len(calls)==1 else (5-1j))
    incidence = np.array([0., 0., 1.])
    observers = np.array([[1., 0., 0.], [0., 1., 0.]])
    result = reciprocal_farfield(directed, incidence, observers)
    np.testing.assert_array_equal(result, np.full((2, 2), 3+1j))
    for j in range(2):
        np.testing.assert_array_equal(calls[j+1][0], -observers[j])
        np.testing.assert_array_equal(calls[j+1][1], -incidence[None, :])
