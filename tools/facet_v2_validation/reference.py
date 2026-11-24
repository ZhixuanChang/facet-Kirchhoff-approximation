"""Independent smooth-geometry rigid PO/KA and exact sphere modal references.

Physical phasors use exp(-i*omega*t). No production KA, ray, mask, or
quadrature implementation is imported here. Angular harmonic conjugation
belongs to the addition theorem; outgoing radial Green fields are not conjugated.
"""
import time

import numpy as np
from scipy.special import eval_legendre, sph_harm_y, spherical_jn, spherical_yn

from .contracts import RFResult, case_digest, digest, json_value
from .geometry import port_rule, surface_rule
from .rf import make_pulse, synthesize


def incident_rf(case, receivers, aperture_order=(4, 8), deadline=None):
    """Target-free finite-source pressure, evaluated at independent point probes."""
    pulse = make_pulse(case)
    ports, weights = port_rule(case, aperture_order)
    delta = np.asarray(receivers)[:, None, None, :]-ports[None, :, :, :]
    distance = np.linalg.norm(delta, axis=-1)
    if np.any(distance <= 0):
        raise ValueError('Field probes cannot lie on source quadrature points')
    frequencies = pulse['frequencies'][pulse['active_bins']]
    transfer = np.empty((len(receivers), len(frequencies)), dtype=np.complex128)
    source_weights = case.source_weights[:, None]*weights[None, :]
    for index, frequency in enumerate(frequencies):
        if deadline is not None:
            deadline.check()
        green = case.rho0*np.exp(2j*np.pi*frequency*distance/case.c0)/(4*np.pi*distance)
        transfer[:, index] = np.sum(green*source_weights[None, :, :], axis=(1, 2))
    return synthesize(transfer, pulse, pulse['time'])


def _fields(points, normals, ports, aperture_weights, frequency, rho, c0):
    delta = points[None, None, :, :]-ports[:, :, None, :]
    distance = np.linalg.norm(delta, axis=-1)
    if np.any(distance <= 0):
        raise ValueError('Surface and source aperture must not intersect')
    projection = np.einsum('eaqi,qi->eaq', delta, normals)/distance
    k = 2*np.pi*frequency/c0
    green = rho*np.exp(1j*k*distance)/(4*np.pi*distance)
    derivative = green*(1j*k-1/distance)*projection
    lit = projection < 0
    average = lambda values: np.einsum('a,eaq->eq', aperture_weights, values)
    return average(green), average(derivative), average(green*lit), average(derivative*lit)


def ka_matrix(surface, ports, aperture_weights, frequency, rho, c0, *,
              reciprocal=False, deadline=None, node_chunk=1024):
    """One-frequency RX by TX point-pair kernel averaged over finite ports."""
    points, normals, weights = surface
    count = len(ports)
    ordinary = np.zeros((count, count), dtype=np.complex128)
    for first in range(0, len(points), node_chunk):
        if deadline is not None:
            deadline.check()
        last = min(first+node_chunk, len(points))
        _, derivative, lit_green, _ = _fields(points[first:last], normals[first:last],
            ports, aperture_weights, frequency, rho, c0)
        ordinary += (2/rho)*(derivative*weights[None, first:last])@lit_green.T
    return (ordinary+ordinary.T)/2 if reciprocal else ordinary


def _modal_order(k, radius, extra_terms=0):
    ka = k*radius
    return int(np.ceil(ka+4*ka**(1/3)+12))+extra_terms


def _rigid_ratio(order, ka):
    j = spherical_jn(order, ka, derivative=True)
    return j/(j+1j*spherical_yn(order, ka, derivative=True))


def _hankel(order, kr):
    return spherical_jn(order, kr)+1j*spherical_yn(order, kr)


def rigid_sphere_point_response(radius, sources, receivers, frequency, c0=1500.,
                                rho=1000., extra_terms=0):
    """Independent Legendre addition sum, useful also as a point-port anchor."""
    sources, receivers = np.asarray(sources), np.asarray(receivers)
    rs, rr = np.linalg.norm(sources, axis=1), np.linalg.norm(receivers, axis=1)
    if frequency <= 0 or radius <= 0 or np.any(rs <= radius) or np.any(rr < radius*(1-1e-12)):
        raise ValueError('Positive frequency and exterior sphere sources/receivers required')
    k = 2*np.pi*frequency/c0
    cosine = np.clip((receivers@sources.T)/(rr[:, None]*rs[None, :]), -1, 1)
    result = np.zeros(cosine.shape, dtype=np.complex128)
    for order in range(_modal_order(k, radius, extra_terms)+1):
        result -= (1j*rho*k/(4*np.pi))*(2*order+1)*_rigid_ratio(order, k*radius)*(
            _hankel(order, k*rr)[:, None]*_hankel(order, k*rs)[None, :])*eval_legendre(order, cosine)
    if not np.isfinite(result).all():
        raise FloatingPointError('Sphere partial waves produced nonfinite terms')
    return result


def sphere_transfer(case, frequency, aperture_order, *, extra_terms=0, deadline=None,
                    angular_cache=None):
    """Aggregate coherent TX in a harmonic basis before evaluating 32 receivers."""
    ports, aperture_weights = port_rule(case, aperture_order)
    local = ports-case.target_transform[:3, 3]
    flat = local.reshape(-1, 3)
    radius = np.linalg.norm(flat, axis=1)
    if np.any(radius <= case.radius):
        raise ValueError('Finite source apertures intersect the sphere')
    theta = np.arccos(np.clip(flat[:, 2]/radius, -1, 1))
    phi = np.arctan2(flat[:, 1], flat[:, 0])
    k = 2*np.pi*frequency/case.c0
    maximum = _modal_order(k, case.radius, extra_terms)
    source_weights = (case.source_weights[:, None]*aperture_weights).ravel()
    identity = digest(dict(case=case, aperture_order=aperture_order))
    if angular_cache is not None:
        if angular_cache.setdefault('_identity', identity) != identity:
            raise ValueError('Sphere angular cache input identity mismatch')
        if angular_cache.get('_frequency') != frequency:
            angular_cache['_frequency'] = frequency
            angular_cache['_partial_sums'] = [np.zeros(case.array.elements, dtype=np.complex128)]
        partial = angular_cache['_partial_sums']
    else:
        partial = [np.zeros(case.array.elements, dtype=np.complex128)]
    for order in range(len(partial)-1, maximum+1):
        if deadline is not None:
            deadline.check()
        m = np.arange(-order, order+1)
        angular = None if angular_cache is None else angular_cache.get(order)
        if angular is None:
            angular = sph_harm_y(order, m[:, None], theta[None, :], phi[None, :])
            if angular_cache is not None:
                angular_cache[order] = angular
        radial = _hankel(order, k*radius)
        source = np.sum(np.conj(angular)*radial[None, :]*source_weights[None, :], axis=1)
        receive = np.einsum('mea,a->me', (angular*radial).reshape(len(m),
            case.array.elements, len(aperture_weights)), aperture_weights)
        partial.append(partial[-1]-1j*case.rho0*k*_rigid_ratio(order, k*case.radius)*(receive.T@source))
    response = partial[maximum+1].copy()
    if not np.isfinite(response).all():
        raise FloatingPointError('Sphere finite-aperture modal sum is nonfinite')
    return response, dict(modal_order=maximum, aperture_order=list(aperture_order),
                          source_normalization='rho_times_outgoing_free_space_green')


def solve_ka(case, discretization, *, reciprocal=False, deadline):
    started = time.perf_counter()
    pulse = make_pulse(case)
    surface = surface_rule(case, discretization.surface_order)
    ports, aperture_weights = port_rule(case, discretization.aperture_order)
    frequencies = pulse['frequencies'][pulse['active_bins']]
    transfer = np.empty((32, len(frequencies)), dtype=np.complex128)
    for index, frequency in enumerate(frequencies):
        deadline.check()
        matrix = ka_matrix(surface, ports, aperture_weights, frequency, case.rho0,
                           case.c0, reciprocal=reciprocal, deadline=deadline)
        transfer[:, index] = matrix@case.source_weights
    rf = synthesize(transfer, pulse, pulse['time'])
    backend = 'independent_reciprocal_ka' if reciprocal else 'independent_classical_ka'
    return RFResult(case_digest(case), digest(dict(case=case, discretization=discretization,
                    backend=backend)), backend, 'completed', time=pulse['time'], rf=rf,
        timing=dict(complete_seconds=time.perf_counter()-started),
        qualification=dict(numerical='not_checked', geometry='analytic_surface',
                           surface_order=discretization.surface_order,
                           aperture_order=list(discretization.aperture_order),
                           retained_frequencies=len(frequencies),
                           discretization=json_value(discretization)))


def solve_rigid_sphere(case, discretization, deadline):
    if case.shape != 'sphere':
        raise ValueError('Exact spherical partial waves require a sphere')
    started = time.perf_counter()
    pulse = make_pulse(case)
    frequencies = pulse['frequencies'][pulse['active_bins']]
    transfer = np.empty((32, len(frequencies)), dtype=np.complex128)
    maximum_order, maximum_tail = 0, 0.
    angular_cache = {}
    for index, frequency in enumerate(frequencies):
        previous, metadata = sphere_transfer(case, frequency, discretization.aperture_order,
                                              deadline=deadline, angular_cache=angular_cache)
        consecutive = 0
        for extra in (8, 16, 24, 32):
            current, metadata = sphere_transfer(case, frequency, discretization.aperture_order,
                extra_terms=extra, deadline=deadline, angular_cache=angular_cache)
            scale = max(np.linalg.norm(current), np.finfo(float).tiny)
            tail = float(np.linalg.norm(current-previous)/scale)
            consecutive = consecutive+1 if tail <= 1e-11 else 0
            previous = current
            if consecutive == 2:
                break
        else:
            raise RuntimeError('Independent rigid sphere modal truncation did not converge')
        maximum_order = max(maximum_order, metadata['modal_order'])
        maximum_tail = max(maximum_tail, tail)
        transfer[:, index] = current
    return RFResult(case_digest(case), digest(dict(case=case, discretization=discretization,
        backend='exact_rigid_sphere')), 'exact_rigid_sphere', 'completed',
        time=pulse['time'], rf=synthesize(transfer, pulse, pulse['time']),
        timing=dict(complete_seconds=time.perf_counter()-started),
        qualification=dict(modal='converged', modal_order=maximum_order,
            modal_tail_change=maximum_tail, aperture='not_checked',
            aperture_order=list(discretization.aperture_order), retained_frequencies=len(frequencies)))


def coherent_ka_transfer(case, discretization, frequencies, deadline=None):
    """The same independent integral, reduced coherently without storing full FMC."""
    points, normals, quadrature = surface_rule(case, discretization.surface_order)
    ports, aperture = port_rule(case, discretization.aperture_order)
    frequencies = np.asarray(frequencies)
    standard = np.zeros((case.array.elements, len(frequencies)), dtype=np.complex128)
    transposed = np.zeros_like(standard)
    block = discretization.frequency_block
    unit = case.array.elements*len(aperture)*(block*128+48)
    node_limit = max(1, int(discretization.workspace_mb*1024**2/unit))
    node_chunk = min(1024, 2**int(np.floor(np.log2(node_limit))))
    for first in range(0, len(points), node_chunk):
        last = min(first+node_chunk, len(points))
        delta = points[None, None, first:last, :]-ports[:, :, None, :]
        distance = np.linalg.norm(delta, axis=-1)
        projection = np.einsum('eaqi,qi->eaq', delta, normals[first:last])/distance
        lit = projection < 0
        for start in range(0, len(frequencies), block):
            if deadline is not None:
                deadline.check()
            stop = min(start+block, len(frequencies))
            k = 2*np.pi*frequencies[start:stop]/case.c0
            green = np.exp(1j*distance[..., None]*k)
            green *= (case.rho0/(4*np.pi*distance))[..., None]
            derivative = green*(1j*k-1/distance[..., None])*projection[..., None]
            average_d = np.einsum('a,eaqf->eqf', aperture, derivative)
            average_l = np.einsum('a,eaqf->eqf', aperture, green*lit[..., None])
            del green, derivative
            incident = np.einsum('e,eqf->qf', case.source_weights, average_l)
            incoming_d = np.einsum('e,eqf->qf', case.source_weights, average_d)
            standard[:, start:stop] += (2/case.rho0)*np.einsum('eqf,qf,q->ef',
                average_d, incident, quadrature[first:last])
            transposed[:, start:stop] += (2/case.rho0)*np.einsum('eqf,qf,q->ef',
                average_l, incoming_d, quadrature[first:last])
    return standard, (standard+transposed)/2


def solve_ka_pair(case, discretization, deadline):
    """Return separately labeled standard KA and symmetric KA from one integral."""
    started = time.perf_counter()
    pulse = make_pulse(case)
    frequencies = pulse['frequencies'][pulse['active_bins']]
    transfers = coherent_ka_transfer(case, discretization, frequencies, deadline)
    results = []
    for backend, transfer in zip(('independent_classical_ka', 'independent_reciprocal_ka'), transfers):
        results.append(RFResult(case_digest(case), digest(dict(case=case,
            discretization=discretization, backend=backend)), backend, 'completed',
            pulse['time'], synthesize(transfer, pulse, pulse['time']),
            timing=dict(complete_seconds=time.perf_counter()-started, shared_pair_acquisition=True),
            qualification=dict(numerical='not_checked', geometry='analytic_surface',
                discretization=json_value(discretization), retained_frequencies=len(frequencies))))
    return tuple(results)
