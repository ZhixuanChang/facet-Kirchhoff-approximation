"""Actual CUDA operator primitives at matched and unmatched edge limits."""
import numpy as np
import pytest
from layered_v2_cpp_cases import pole_controls
from test_layered_facet_v2_cpp_api import native


@pytest.mark.parametrize("material", ["soft", "rigid"])
def test_matched_poles_remain_finite(material):
    from muss.sim._layered_facet_v2_kernels import fringe_edge
    module = native()
    for values in pole_controls(material):
        expected = fringe_edge(**values)
        actual = module._v2_test_edge_kernel(values["s"], values["r"], values["feature"],
            values["chi_u"], values["chi_v"], values["rho"], material, True)
        assert np.isfinite(actual)
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)
        assert abs(actual + 1.) < 9e-6


def test_along_edge_grazing_and_unmatched_poles_are_rejected():
    module = native()
    values = list(pole_controls("soft"))[2]
    args = [values["s"], values["r"], values["feature"], values["chi_u"], values["chi_v"], 1., "soft", False]
    with pytest.raises(ValueError, match="pole"):
        module._v2_test_edge_kernel(*args)
    args[0], args[-1] = np.array([0., 0., 1.]), True
    with pytest.raises(ValueError, match="grazing"):
        module._v2_test_edge_kernel(*args)


def test_hidden_canonical_keeps_matched_overlap():
    from muss.sim._layered_facet_v2_kernels import EdgeFrame, fringe_edge
    feature = EdgeFrame(1.5 * np.pi, np.array([0., 0., 1.]), np.array([[1., 0., 0.], [0., 1., 0.]]))
    def direction(theta, axial):
        return np.array([np.sqrt(1 - axial**2) * np.cos(theta), np.sqrt(1 - axial**2) * np.sin(theta), axial])
    s, r = direction(.6, .2), direction(2.3, -.4)
    normals = np.array([feature.basis[1], np.sin(feature.sector) * feature.basis[0] - np.cos(feature.sector) * feature.basis[1]])
    cu, cv = (normals @ s > 0).astype(float), (normals @ r > 0).astype(float)
    expected = fringe_edge(s, r, feature, cu, cv, 2., "soft", False)
    actual = native()._v2_test_edge_kernel(s, r, feature, cu, cv, 2., "soft", False)
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)


def test_aperture_cancellation_keeps_derivative_terms():
    g = np.array([1., -1.], dtype=np.complex128)
    dg = np.array([1., 1.], dtype=np.complex128)
    lit, weights = np.array([1., 0.]), np.array([.5, .5])
    actual = native()._v2_test_surface_aperture(g, dg, lit, weights, 1., "rigid")
    assert abs(actual - 1.) < 1e-12
