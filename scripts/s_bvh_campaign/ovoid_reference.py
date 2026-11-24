"""Two original-surface reciprocal S references for the canonical ovoid.

Run with PYTHONPATH=scripts. The cap rule uses the registered support map.
The cross uses fixed body-axis meridians, parametric tangent vectors and a
separate evaluation of the frequency dependence. Neither uses a facet mesh.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy
from scipy.special import jv, roots_legendre

from meter_scale import historical_geometry
from s_bvh_campaign import core, ovoid_geometry


def cap_rule(source, radius, order):
    """Source-directed azimuths and exact support-plane tangencies."""
    volume, centroid = historical_geometry._egg_properties()
    scale = radius * np.cbrt((4 * np.pi / 3) / volume)
    pre_source = (source / scale + centroid) / [1., .8, 1.2]
    axis = pre_source / np.linalg.norm(pre_source)
    side = np.cross(axis, [0., 1., 0.])
    side /= np.linalg.norm(side)
    azimuth = (np.arange(2 * order) + .5) * np.pi / order
    transverse = (np.cos(azimuth)[:, None] * side
                  + np.sin(azimuth)[:, None] * np.cross(axis, side))
    # In the unstretched normal chart the tangent solves n.s = h(n_z).
    cap_edge = np.full(len(azimuth), 1 / np.linalg.norm(pre_source))
    for _ in range(16):
        t = cap_edge * axis[2] + np.sqrt(1 - cap_edge**2) * transverse[:, 2]
        updated = (1 + .025 * (5 * t**3 - 3 * t)) / np.linalg.norm(pre_source)
        if np.max(abs(cap_edge - updated)) < 2e-15:
            break
        cap_edge = updated
    else:
        raise ArithmeticError("Support-function tangent did not converge")
    angle = np.arccos(cap_edge)
    g, w = roots_legendre(order)
    polar = angle[:, None] * (g + 1) / 2
    unit = (np.cos(polar)[:, :, None] * axis
            + np.sin(polar)[:, :, None] * transverse[:, None, :])
    xyz, normal, jacobian = ovoid_geometry.surface(unit.reshape(-1, 3))
    domega = np.sin(polar) * angle[:, None] * w * np.pi / (2 * order)
    return radius * xyz, normal, jacobian * radius**2 * domega.ravel()


def meridian(theta, phi, scale, centroid):
    """Cartesian position and oriented area vector per d(theta)d(phi).

    The meridian starts at the negative z pole. Its revolution gives the
    uniaxial support body, followed by the registered diagonal stretch.
    """
    s, t = np.sin(theta), -np.cos(theta)
    h = 1 + .025 * (5 * t**3 - 3 * t)
    hp = .025 * (15 * t**2 - 3)
    hpp = .75 * t
    meridian_radius = h - t * hp
    radial = meridian_radius * s
    axial = meridian_radius * t + hp
    # dr/dtheta and dz/dtheta along the meridian.
    curvature_radius = meridian_radius + (1 - t**2) * hpp
    dr, dz = -t * curvature_radius, s * curvature_radius
    cp, sp = np.cos(phi), np.sin(phi)
    position = np.stack([radial * cp, .8 * radial * sp, 1.2 * axial], axis=-1)
    vector = np.stack([.8 * 1.2 * radial * dz * cp,
                       1.2 * radial * dz * sp, -.8 * radial * dr], axis=-1)
    return (position - centroid) * scale, vector * scale**2


def meridian_rule(source, radius, order):
    """Find physical tangencies along fixed meridians from the body south pole."""
    volume, centroid = historical_geometry._egg_properties()
    scale = radius * np.cbrt(4 * np.pi / (3 * volume))
    g, w = roots_legendre(order)
    # Eight sectors, with Gauss-Legendre integration within each sector.
    a, aw = roots_legendre((order + 2) // 3)
    phi = ((np.arange(8)[:, None] + (a + 1) / 2) * np.pi / 4).ravel()
    phi_weights = np.tile(aw * np.pi / 8, 8)
    low, high = np.full_like(phi, 1e-6), np.full_like(phi, np.pi - 1e-6)

    def illuminated(theta):
        position, vector = meridian(theta, phi, scale, centroid)
        return np.sum((source - position) * vector, axis=-1) > 0

    if not (illuminated(low).all() and not illuminated(high).any()):
        raise ValueError("Meridian rule requires a front-facing negative-z pole")
    for _ in range(52):
        middle = (low + high) / 2
        lit = illuminated(middle)
        low, high = np.where(lit, middle, low), np.where(lit, high, middle)
    boundary = (low + high) / 2
    theta = boundary[:, None] * (g + 1) / 2
    position, vector = meridian(theta, phi[:, None], scale, centroid)
    jacobian = np.linalg.norm(vector, axis=-1)
    area = jacobian * phi_weights[:, None] * boundary[:, None] * w / 2
    return position.reshape(-1, 3), (vector / jacobian[:, :, None]).reshape(-1, 3), area.ravel()


def delay_fourier(paths, amplitude, derivative, frequencies, speed, fft_size, sampling):
    """Positive-exponent Fourier sums, using local Taylor moments of delay.

    With the canonical band and fourfold record oversampling, the maximum
    within-cell phase is 0.229 rad; through degree 9 its Taylor remainder
    is below 1.1e-13 for each individual complex exponential.
    """
    n_rx = paths.shape[0]
    n_grid = 4 * fft_size
    grid_hz = 4 * sampling
    bins = np.rint(frequencies * n_grid / grid_hz).astype(int)
    if not np.allclose(bins * grid_hz / n_grid, frequencies, rtol=0, atol=1e-8):
        raise ValueError("Acquisition frequencies must lie on the archived FFT grid")
    delays = paths * (grid_hz / speed)
    nearest = np.rint(delays).astype(np.int64)
    relative = delays - nearest
    indices = ((nearest % n_grid) + n_grid * np.arange(n_rx)[:, None, None]).ravel()
    factor = np.ones_like(relative)
    angular = 2j * np.pi * frequencies / grid_hz
    power = np.ones_like(angular)
    result = np.zeros((n_rx, len(frequencies)), complex)
    k = 2j * np.pi * frequencies / speed
    for degree in range(10):
        histograms = []
        for coefficient in (amplitude, derivative):
            hist = np.bincount(indices, (coefficient * factor).ravel(),
                               minlength=n_rx * n_grid).reshape(n_rx, n_grid)
            histograms.append(np.fft.rfft(hist)[:, bins].conj())
        result += power * (k * histograms[0] + histograms[1])
        power *= angular / (degree + 1)
        factor *= relative
    return result


def meridian_fourier(paths, amplitude, derivative, k, halfwidth, bessel_coefficients):
    """Jacobi-Anger expansion on each receiver's continuous path interval."""
    center = (paths.min(axis=(1, 2)) + paths.max(axis=(1, 2))) / 2
    x = (paths - center[:, None, None]) / halfwidth
    if np.max(abs(x)) > 1:
        raise ValueError("Bessel/Chebyshev expansion interval too short")
    terms = len(bessel_coefficients)
    moments = np.empty((2, len(center), terms))
    t0, t1 = np.ones_like(x), x
    for n in range(terms):
        for m, coefficient in enumerate((amplitude, derivative)):
            moments[m, :, n] = np.einsum('rqp,rqp->r', t0, coefficient)
        if n < terms - 1:
            t0, t1 = t1, 2 * x * t1 - t0
    transforms = np.einsum('arn,nf->arf', moments, bessel_coefficients)
    return np.exp(1j * center[:, None] * k) * (1j * k * transforms[0] + transforms[1])


def acquisition(contract, method, order, workers):
    radius = contract['geometry']['radius_m']
    center = np.array(contract['geometry']['center_m'])
    tx = np.array(contract['tx_nodes_m']) - center
    rx = np.array(contract['rx_nodes_m']) - center
    weights = np.array(contract['aperture_weights'])
    frequencies = np.array(contract['frequencies_hz'])
    speed, rho = contract['medium']['c0_m_s'], contract['medium']['rho0_kg_m3']
    if not np.array_equal(tx, rx):
        raise ValueError("Reciprocal contraction requires the same TX and RX apertures")
    k = 2 * np.pi * frequencies / speed
    halfwidth = 3 * radius + np.max(np.linalg.norm(rx - rx.mean(axis=1, keepdims=True), axis=-1))
    terms = np.arange(int(np.ceil(k.max() * halfwidth)) + 54)
    bessel = (2 * (1j)**terms[:, None]) * jv(terms[:, None], halfwidth * k)
    bessel[0] *= .5
    if np.max(abs(bessel[-1])) > 1e-16:
        raise ArithmeticError("Insufficient Bessel expansion order")

    def port_integral(port_index):
        response = np.zeros((len(rx), len(frequencies)), complex)
        for source, weight in zip(tx[port_index], weights, strict=True):
            rule = cap_rule if method == 'cap' else meridian_rule
            points, normals, area = rule(source, radius, order)
            if method == 'cap':
                distance_tx = np.linalg.norm(points - source, axis=1)
                delta = points[None, None, :, :] - rx[:, :, None, :]
                distance_rx = np.linalg.norm(delta, axis=-1)
                projection = np.einsum('rqpv,pv->rqp', delta, normals) / distance_rx
                amplitude = ((rho / (4 * np.pi)**2) * weight * weights[None, :, None]
                             * projection * area / (distance_tx * distance_rx))
                response += delay_fourier(distance_tx + distance_rx, amplitude,
                                          -amplitude / distance_rx, frequencies, speed,
                                          contract['fft_size'], contract['sampling_hz'])
            else:
                # Assemble the source Green amplitude and receive derivative
                # independently, using the outward direction towards each port.
                outgoing = rx[:, :, None, :] - points
                rr = np.sqrt(np.einsum('rqpv,rqpv->rqp', outgoing, outgoing))
                src = np.sqrt(np.sum((source - points)**2, axis=-1))
                source_green = area * weight / (4 * np.pi * src)
                recv_green = rho * weights[None, :, None] / (4 * np.pi * rr)
                inward = -np.einsum('rqpv,pv->rqp', outgoing, normals) / rr
                amplitude = source_green * recv_green * inward
                response += meridian_fourier(rr + src, amplitude, -amplitude / rr,
                                             k, halfwidth, bessel)
        return response

    with ThreadPoolExecutor(max_workers=workers) as executor:
        oriented = np.stack(list(executor.map(port_integral, range(len(tx)))))
    matrix = oriented + oriented.transpose(1, 0, 2)
    h = np.einsum('t,trf->rf', np.asarray(contract['source_weights']), matrix)
    return oriented, matrix, h, core.signed_rf(h, contract)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--contract', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--method', required=True, choices=['cap', 'meridian'])
    parser.add_argument('--order', required=True, type=int)
    parser.add_argument('--workers', default=3, type=int)
    args = parser.parse_args()
    contract = json.loads(args.contract.read_text())
    sources = [Path(__file__), Path(core.__file__), Path(historical_geometry.__file__),
               Path(ovoid_geometry.__file__)]
    identities = {p.relative_to(Path(__file__).resolve().parents[2]).as_posix():
                  core.sha256(p) for p in sources}
    contract_hash = core.sha256(args.contract)
    start = time.perf_counter()
    oriented, matrix, h, d = acquisition(contract, args.method, args.order, args.workers)
    elapsed = time.perf_counter() - start
    if not all(np.isfinite(v).all() for v in (oriented, matrix, h, d)):
        raise ArithmeticError("Nonfinite reference")
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / 'response.npz', K_half_tx=oriented, H_tx=matrix,
                        H_sc=h, D_sc=d, frequencies=contract['frequencies_hz'], time=contract['time_s'])
    core.json_write(args.output / 'result.json',
                    dict(status='completed', operator='S', shape='ovoid', method=args.method,
                         order=args.order, workers=args.workers, seconds=elapsed,
                         contract_sha256=contract_hash, contract=str(args.contract),
                         sources=identities, host=platform.node(), platform=platform.platform(),
                         python=sys.version, numpy=np.__version__, scipy=scipy.__version__))
    core.manifest(args.output)
    print(f'{args.method} order {args.order}: {elapsed:.2f} s', flush=True)


if __name__ == '__main__':
    main()
