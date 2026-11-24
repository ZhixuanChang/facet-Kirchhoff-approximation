"""Independent controls for three-dimensional explicit layered rays."""
import numpy as np
from numpy.testing import assert_allclose
from scipy.optimize import minimize
from scipy.integrate import quad
from scipy.special import j0
import pytest

from muss.sim.layered_facet import Layer, Interface, Medium, Event
from muss.sim._layered_facet_rays import trace_leg, fluid_coefficients


def slab(equal=False):
    return Medium(
        (Layer("a", 2000., 1000.), Layer("b", 2000. if equal else 3000., 1000. if equal else 2000.)),
        (Interface("top", 0., "a", "b"), Interface("bottom", .03, "b", None, "soft")),
    )


def test_uniform_three_dimensional_green_including_equal_depth_endpoints():
    medium = Medium((Layer("a", 2000., 1000.),), ())
    a = np.array([[0., 0., -.02]])
    b = np.array([[.01, .014, -.02], [.01, .014, .04]])
    rays = trace_leg(medium, a, b, ())
    distance = np.linalg.norm(b-a, axis=1)
    assert_allclose(rays.tau[0], distance/2000., atol=1e-15)
    assert_allclose(rays.green(np.array([2.e6]))[0, :, 0],
                    1000*np.exp(2j*np.pi*2.e6*distance/2000.)/(4*np.pi*distance), rtol=1e-11)
    assert rays.valid.all()


def test_identical_material_interface_collapses_to_uniform_green():
    a = np.array([[-.01, -.003, -.02]])
    b = np.array([[.014, .009, .012]])
    rays = trace_leg(slab(True), a, b, (Event("transmit", "top"),))
    distance = np.linalg.norm(b-a)
    assert_allclose(rays.tau[0, 0], distance/2000., atol=1e-15)
    assert_allclose(rays.green([1.3e6])[0, 0, 0],
                    1000*np.exp(2j*np.pi*1.3e6*distance/2000.)/(4*np.pi*distance), rtol=1e-10)


def test_oblique_three_dimensional_arrival_matches_independent_fermat():
    a = np.array([-.01, -.006, -.022])
    b = np.array([.031, .017, .013])
    def time(xy):
        crossing = np.r_[xy, 0.]
        return np.linalg.norm(crossing-a)/2000.+np.linalg.norm(b-crossing)/3000.
    result = minimize(lambda xy: time(xy)*1e6, [.002, 0.],
                      method="Nelder-Mead", options={"xatol": 1e-13, "fatol": 1e-12})
    rays = trace_leg(slab(), a[None], b[None], (Event("transmit", "top"),))
    assert abs(rays.tau[0, 0]-result.fun*1e-6) < .01/125e6
    assert_allclose(rays.vertices[0, 0, 1, :2], result.x, atol=2e-8)
    assert abs(rays.vertices[0, 0, 1, 1]) > 1e-5


def test_normal_multireflection_delay_coefficient_and_reversed_reciprocity():
    a = np.array([[0., 0., -.02]])
    b = np.array([[0., 0., .01]])
    events = (Event("transmit", "top"), Event("reflect", "bottom"), Event("reflect", "top"))
    forward = trace_leg(slab(), a, b, events)
    backward = trace_leg(slab(), b, a, tuple(reversed(events)))
    assert_allclose(forward.tau[0, 0], .02/2000.+.07/3000., atol=1e-15)
    assert_allclose(forward.green([1e6, 2e6]), backward.green([1e6, 2e6]).transpose(1, 0, 2), rtol=1e-11)
    assert forward.amplitude[0, 0].real > 0  # soft bottom and steel-side fluid reflection are both negative


def test_three_media_two_transmissions_normal_time_and_density_normalization():
    medium = Medium(
        (Layer("a", 1500., 1000.), Layer("b", 2000., 1100.), Layer("c", 3000., 2000.)),
        (Interface("one", 0., "a", "b"), Interface("two", .004, "b", "c")),
    )
    a, b = np.array([[0., 0., -.02]]), np.array([[0., 0., .012]])
    events = (Event("transmit", "one"), Event("transmit", "two"))
    f = trace_leg(medium, a, b, events)
    r = trace_leg(medium, b, a, tuple(reversed(events)))
    assert_allclose(f.tau, .02/1500.+.004/2000.+.008/3000., atol=1e-15)
    assert_allclose(f.amplitude, r.amplitude.T, rtol=1e-12)


def test_scalar_coefficients_conserve_energy_and_keep_total_reflection_phase():
    a, b = Layer("a", 2000., 1000.), Layer("b", 3000., 2000.)
    reflection, transmission = fluid_coefficients(.0001, a, b)
    cosa, cosb = np.sqrt(1-(a.c*.0001)**2), np.sqrt(1-(b.c*.0001)**2)
    flux = abs(reflection)**2 + (a.rho*a.c*cosb/(b.rho*b.c*cosa))*abs(transmission)**2
    assert_allclose(flux, 1., atol=1e-13)
    reflection, _ = fluid_coefficients(.0004, a, b)
    assert_allclose(abs(reflection), 1., atol=1e-13)
    assert abs(reflection.imag) > .1


def test_ideal_structure_reflection_matches_exact_image_green():
    medium = slab(True)
    a, b = np.array([[0., 0., .01]]), np.array([[.01, .002, .012]])
    rays = trace_leg(medium, a, b, (Event("reflect", "bottom"),))
    image = b.copy()
    image[:, 2] = .06-b[:, 2]
    distance = np.linalg.norm(image-a)
    expected = -1000*np.exp(2j*np.pi*1.1e6*distance/2000.)/(4*np.pi*distance)
    assert_allclose(rays.green([1.1e6])[0, 0, 0], expected, rtol=1e-10)


def test_grazing_has_explicit_validity_instead_of_singular_values():
    medium = slab(True)
    rays = trace_leg(medium, np.array([[0., 0., -.00001]]),
                     np.array([[10., 0., .00001]]), (Event("transmit", "top"),), min_cos=.02)
    assert not rays.valid[0, 0]
    assert rays.status[0, 0] == "unsupported_grazing"
    assert np.isfinite(rays.amplitude).all()


def test_single_transmission_normal_field_matches_independent_sommerfeld_integral():
    # Independent Weyl integral; no production roots or amplitude used in the reference.
    frequency = 8e5
    omega = 2*np.pi*frequency
    k1, k2 = omega/2000., omega/3000.
    h1, h2 = .024, .016
    def integrand(q):
        z1, z2 = np.sqrt(k1*k1-q*q+0j), np.sqrt(k2*k2-q*q+0j)
        transmission_over_z1 = 2*2000/(2000*z1+1000*z2)
        return 1j*1000/(4*np.pi)*q*transmission_over_z1*np.exp(1j*(z1*h1+z2*h2))
    # Avoid branch endpoints; evanescent tail included separately.
    cuts = [0., k2*(1-1e-9), k2*(1+1e-9), k1*(1-1e-9),
            k1*(1+1e-9), 3*k1]
    reference = 0j
    for left, right in zip(cuts[:-1], cuts[1:]):
        reference += quad(lambda q: integrand(q).real, left, right, epsabs=1e-7, limit=400)[0]
        reference += 1j*quad(lambda q: integrand(q).imag, left, right, epsabs=1e-7, limit=400)[0]
    actual = trace_leg(slab(), np.array([[0., 0., -h1]]), np.array([[0., 0., h2]]),
                       (Event("transmit", "top"),)).green([frequency])[0, 0, 0]
    assert abs(actual-reference)/abs(reference) < .05


def test_public_trace_masks_interface_and_wrong_layer_pixels():
    from muss.sim.layered_facet import Ports, Path, trace_layered_paths
    ports = Ports(np.array([[0., 0., -.02]]), .001, .002)
    path = Path("DD", (Event("transmit", "top"), Event("scatter", "any"),
                       Event("transmit", "top")))
    result = trace_layered_paths(slab(), ports,
                                 np.array([[.01, 0., .01], [.01, 0., 0.], [.01, 0., -.01]]),
                                 (path,))["DD"]
    assert result.tx.valid.tolist() == [[True, False, False]]
    assert result.tx.status[0, 1] == "on_interface"
    assert result.tx.status[0, 2] == "wrong_layer"
    assert_allclose(result.tx.tau[0, 0], result.rx.tau[0, 0], atol=1e-15)


def test_rotating_and_translating_entire_scene_preserves_time_and_green():
    from scipy.spatial.transform import Rotation
    medium = slab()
    a, b = np.array([[-.012, -.004, -.02]]), np.array([[.02, .009, .01]])
    events = (Event("transmit", "top"), Event("reflect", "bottom"))
    first = trace_leg(medium, a, b, events)
    rotation = Rotation.from_rotvec([.2, -.3, .1]).as_matrix()
    offset = np.array([.02, -.01, .03])
    transformed = Medium(medium.layers, medium.interfaces,
                         normal=rotation @ np.array([0., 0., 1.]), origin=offset)
    second = trace_leg(transformed, a @ rotation.T+offset, b @ rotation.T+offset, events)
    assert_allclose(first.tau, second.tau, atol=1e-15)
    assert_allclose(first.green([2e6]), second.green([2e6]), rtol=1e-10)
    assert_allclose(first.vertices @ rotation.T+offset, second.vertices, atol=1e-12)


def test_attenuation_uses_actual_three_dimensional_length_and_amplitude_db():
    medium = Medium((Layer("a", 2000., 1000., .5),), ())
    ray = trace_leg(medium, np.array([[0., 0., 0.]]), np.array([[.03, .04, 0.]]), ())
    reference = 1000/(4*np.pi*.05)
    assert_allclose(abs(ray.green([2e6])[0, 0, 0])/reference, 10**(-5/20), rtol=1e-13)


def test_reflection_at_other_medium_critical_branch_is_explicitly_unsupported():
    medium = Medium((Layer("a", 1500., 1000.), Layer("b", 3000., 2000.)),
                    (Interface("top", 0., "a", "b"),))
    a = np.array([[0., 0., -.01]])
    b = np.array([[.02/np.sqrt(3), 0., -.01]])
    rays = trace_leg(medium, a, b, (Event("reflect", "top"),))
    assert not rays.valid[0, 0]
    assert rays.status[0, 0] == "unsupported_critical"


def test_near_interface_endpoint_has_distinct_unsupported_status():
    rays = trace_leg(slab(), np.array([[0., 0., -2e-12]]),
                     np.array([[0., 0., 2e-12]]), (Event("transmit", "top"),))
    assert not rays.valid[0, 0]
    assert rays.status[0, 0] == "unsupported_near_interface"


def test_public_trace_rejects_skipped_interface_even_if_every_pixel_is_masked():
    from muss.sim.layered_facet import Ports, Path, trace_layered_paths
    medium = Medium((Layer("a", 1500., 1000.), Layer("b", 2000., 1100.), Layer("c", 3000., 2000.)),
                    (Interface("ab", 0., "a", "b"), Interface("bc", .01, "b", "c")))
    ports = Ports(np.array([[0., 0., -.01]]), .001, .001)
    route = Path("bad", (Event("transmit", "bc"), Event("scatter", "q"), Event("transmit", "bc")))
    with pytest.raises(ValueError):
        trace_layered_paths(medium, ports, np.array([[.01, 0., .02]]), (route,))


def test_public_trace_rejects_duplicate_physical_paths_under_different_ids():
    from muss.sim.layered_facet import Ports, Path, trace_layered_paths
    ports = Ports(np.array([[0., 0., -.02]]), .001, .002)
    events = (Event("transmit", "top"), Event("scatter", "any"), Event("transmit", "top"))
    with pytest.raises(ValueError, match="duplicate"):
        trace_layered_paths(slab(), ports, np.array([[.01, 0., .01]]),
                            (Path("one", events), Path("two", events)))
