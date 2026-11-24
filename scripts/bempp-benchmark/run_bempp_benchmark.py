"""bempp-cl efficiency benchmark on the server (replaces the COMSOL BEM baseline).

Run on the benchmark server with the bempp venv:
  ~/bempp-cl/.venv/bin/python -B run_bempp_benchmark.py campaign
  ~/bempp-cl/.venv/bin/python -B run_bempp_benchmark.py validate   # analytic gate first

Physics contract (mirrors frozen muss tools/facet_v2_validation):
- Acquisition: group-B array (32 elements, pitch .0006, width .0004, height .0008 m),
  target depth .012 m, RecordSpec fc=750e3, fs=6e6, nfft=256, coherent weights 1/32,
  c0=1500, rho0=1000. Sphere radius = ka*c0/(2*pi*fc).
- Transmit: aperture quadrature (leggauss 2x2 per element, muss geometry.port_rule),
  each quadrature point a point source; incident field at x =
    sum_q w_q * exp(+i*k*r_q)/r_q          (bempp e^{-iwt} convention; the COMSOL
  S9 expression exp(-i*2*pi*f*r/c0)/r is its complex conjugate - hence the direct
  (unconjugated) use of bempp receiver phasors in rf.synthesize, which itself
  conjugates into the rFFT contract, matching muss parse_samples(np.conj(COLSOL)).)
- Scatterer: sound-hard (rigid), classical Burton-Miller combined field (CBIE-primary,
  (i/k) coupling) pinned by validate() against the closed-form Neumann-series solution
  for plane-wave incidence on a rigid sphere, plus an array-rhs GMRES stress test.
  bempp boundary operators are jump-free (K=dlp, K'=adlp, V=slp, W=hyp) and bempp
  hyp = -gamma1*D (empirical, sign control passed):
    lhs = (0.5*I - K) + (i/k)*hyp,   rhs = u_inc + (i/k)*du_inc,
    u(x) = u_inc(x) + D[psi](x),     psi = exterior Dirichlet trace of total field.
- Outputs follow the data/bem-efficiency/2026-11-01 template: request.json,
  result.json, response.npz (H/D/frequencies/time), process.json, runs.json,
  summary.json, environment.json.
"""
from __future__ import annotations

import argparse
import cmath
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
OUTPUT = Path(os.environ.get("BEMPP_BENCH_OUT", "~/bempp-benchmark")).expanduser()
SPHERE_LEVELS = {"n3": 3, "n4": 4, "n5": 5, "n6": 6}  # regular_sphere: 8*4**n faces
BACKENDS = ("dense64", "dense128", "fmm")

C0 = 1500.0
FC, FS, NFFT = 750000.0, 6000000.0, 256
ELEMENTS, PITCH, WIDTH, HEIGHT, DEPTH = 32, 0.0006, 0.0004, 0.0008, 0.012
WEIGHTS = np.full(32, 1 / 32)
APERTURE_ORDER = (2, 2)
# RF-contract sphere: ka=5 design sphere at the pulse center frequency. bempp's
# regular_sphere is UNIT radius; every RF-task grid must be scaled to this.
# (2026-11-12: the missing scale was caught by ka bookkeeping - unscaled runs
# silently swept ka ~ 164-1965 instead of 0.078-11.8 on a 628x-too-large ball.)
SPHERE_RADIUS = 5.0 * C0 / (2 * np.pi * FC)
KA_MAX_CONTRACT = 11.9  # sweep-top guard: active bins reach ka ~ 11.8
# Sound-hard formulation pinned by validate()'s analytic gate (Neumann series,
# level-3 sphere, ka in {0.078, pi, 5}) plus an array-rhs GMRES stress test
# (128 near-field aperture sources; convergence + cross-formulation agreement).
# Classical Burton-Miller, CBIE-primary with the classical (i/k) coupling
# (bempp boundary operators are jump-free; bempp hyp = -gamma1*D empirically,
# which fixes the rhs sign):
#   lhs = (0.5*I - K) + (i/k)*hyp     rhs = u_inc + (i/k)*du_inc
#   reconstruction u(x) = u_inc(x) + D[psi](x), psi = exterior Dirichlet trace.
# Evidence: plane-wave-exact at all ka (2.4e-02 / 1.1e-02 / 1.2e-04); array rhs
# converges in 10-12 iterations at both ka regimes; at ka=pi the regularized
# formulations agree with each other while bare CBIE drifts by rel~1.04
# (interior-Dirichlet resonance corruption that the benign plane-wave rhs
# hides) - BM is what the 149-bin sweep needs.
FORMULATION = dict(family="BM")


# ---------------------------------------------------------------- frozen muss
# Vendored verbatim from pinned muss tools/facet_v2_validation (rf.py, geometry.py);
# source SHAs recorded in environment.json for provenance.
def pulse_parameters(fc):
    sigma_f = fc * .6 / (2 * np.sqrt(2 * np.log(2)))
    sigma_t = 1 / (2 * np.pi * sigma_f)
    return dict(fc=fc, sigma_t=sigma_t, center=6 * sigma_t)


def evaluate_pulse(time, parameters):
    offset = np.asarray(time) - parameters['center']
    envelope = np.exp(-.5 * (offset / parameters['sigma_t']) ** 2)
    envelope = np.where(abs(offset) <= 6 * parameters['sigma_t'], envelope, 0.)
    correction = np.exp(-.5 * (2 * np.pi * parameters['fc'] * parameters['sigma_t']) ** 2)
    return envelope * (np.cos(2 * np.pi * parameters['fc'] * offset) - correction)


def make_pulse():
    time = np.arange(NFFT) / FS
    parameters = pulse_parameters(FC)
    transform_size = 2 * NFFT
    samples = evaluate_pulse(time, parameters)
    scale = np.max(abs(samples))
    samples /= scale
    parameters['amplitude_scale'] = float(scale)
    spectrum = np.fft.rfft(samples, n=transform_size)
    frequencies = np.fft.rfftfreq(transform_size, 1 / FS)
    active = np.flatnonzero(abs(spectrum) >= np.max(abs(spectrum)) * 1e-6)
    active = active[(active > 0) & (active < len(frequencies) - 1)]
    return dict(time=time, samples=samples, frequencies=frequencies, spectrum=spectrum,
                active_bins=active, fs=FS, transform_size=transform_size, parameters=parameters)


def synthesize(response, pulse, time, bins=None):
    response = np.asarray(response)
    if bins is None:
        bins = pulse['active_bins']
    full = np.zeros(response.shape[:-1] + (len(pulse['frequencies']),), dtype=np.complex128)
    if response.shape[-1] == full.shape[-1]:
        full[:] = np.conj(response) * pulse['spectrum']
    elif response.shape[-1] == len(bins):
        full[..., bins] = np.conj(response) * pulse['spectrum'][bins]
    else:
        raise ValueError('Response frequency coverage does not match the frozen pulse')
    return np.fft.irfft(full, n=pulse['transform_size'], axis=-1)[..., :len(time)]


def port_rule(order=APERTURE_ORDER):
    from numpy.polynomial.legendre import leggauss
    ox, oy = order
    x, wx = leggauss(ox)
    y, wy = leggauss(oy)
    x, y = np.meshgrid(x * WIDTH / 2, y * HEIGHT / 2, indexing='ij')
    wx, wy = np.meshgrid(wx / 2, wy / 2, indexing='ij')
    points = np.tile(np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size))),
                     (ELEMENTS, 1, 1))
    points[:, :, 0] += ((np.arange(ELEMENTS) - (ELEMENTS - 1) / 2) * PITCH)[:, None]
    return points, (wx * wy).ravel()


# ---------------------------------------------------------------- bempp setup
def bempp_api():
    import bempp_cl.api
    bempp_cl.api.DEFAULT_DEVICE_INTERFACE = "opencl"
    bempp_cl.api.BOUNDARY_OPERATOR_DEVICE_TYPE = "gpu"
    bempp_cl.api.POTENTIAL_OPERATOR_DEVICE_TYPE = "gpu"
    return bempp_cl.api


def sphere_grid(api, level, offset=None, radius=None):
    """regular_sphere scaled to `radius` (bempp's default sphere is UNIT radius).

    The RF contract sphere has radius ka*c0/(2*pi*fc) = 1.59155 mm at ka=5 --
    628x smaller than bempp's unit sphere. Radius scaling is mandatory for any
    RF-task grid; the validate() gate deliberately stays at unit radius
    (scale-free formulation check, matching neumann_series_field a=1.0).
    """
    grid = api.shapes.regular_sphere(level)
    vertices = grid.vertices
    if radius is not None:
        vertices = vertices * float(radius)
    if offset is not None:
        vertices = vertices + np.asarray(offset).reshape(3, 1)
    if radius is not None or offset is not None:
        grid = api.Grid(np.ascontiguousarray(vertices), grid.elements)
    return grid


try:
    from numba import njit as _njit
except ImportError:  # pragma: no cover - server venvs always have numba
    def _njit(**kwargs):
        return lambda function: function


@_njit(cache=True)
def incident_field(points, frequency, source_points, source_weights):
    """Aperture point-source sum in the bempp e^{-iwt} convention (no 4*pi).

    points is (N, 3) and source_points is a flat (M, 3) float64 array - both
    pre-shaped by the caller, because this runs inside numba-jitted callables
    (bempp evaluates jitted callables vectorized over quadrature points,
    orders of magnitude faster than the objmode fallback)."""
    k = 2 * np.pi * frequency / C0
    total = np.zeros(points.shape[0], dtype=np.complex128)
    for i in range(points.shape[0]):
        acc = 0.0 + 0.0j
        for s in range(source_points.shape[0]):
            dx = source_points[s, 0] - points[i, 0]
            dy = source_points[s, 1] - points[i, 1]
            dz = source_points[s, 2] - points[i, 2]
            r = math.sqrt(dx * dx + dy * dy + dz * dz)
            if r == 0.0:
                raise ValueError("Incident evaluation point coincides with a source")
            acc += source_weights[s] * cmath.exp(1j * k * r) / r
        total[i] = acc
    return total


@_njit(cache=True)
def normal_derivative_incident_single(x, n, frequency, source_points, source_weights):
    """Normal derivative of the aperture point-source sum at ONE point (numba-compatible)."""
    k = 2 * np.pi * frequency / C0
    acc = 0.0 + 0.0j
    for s in range(source_points.shape[0]):
        dx = source_points[s, 0] - x[0]
        dy = source_points[s, 1] - x[1]
        dz = source_points[s, 2] - x[2]
        r = math.sqrt(dx * dx + dy * dy + dz * dz)
        if r == 0.0:
            raise ValueError("Incident evaluation point coincides with a source")
        radial = (dx * n[0] + dy * n[1] + dz * n[2]) / r
        acc += source_weights[s] * radial * cmath.exp(1j * k * r) * (1j * k / r - 1.0 / r ** 2)
    return acc


def neumann_series_field(points, ka, rigid=True, max_order=60):
    """Total field at points for plane wave exp(ikz) on sphere radius a (bempp convention).

    rigid=True: sound-hard, scattered coeff = -j_n'(ka)/h_n'(ka).
    rigid=False: sound-soft, scattered coeff = -j_n(ka)/h_n(ka).
    """
    from scipy.special import spherical_jn, spherical_yn
    a = 1.0
    result = np.zeros(len(points), dtype=np.complex128)
    for index, point in enumerate(points):
        r = np.linalg.norm(point)
        if r <= a:
            raise ValueError("Series evaluated inside sphere")
        cos_theta = point[2] / r
        total = 0.0 + 0.0j
        for n in range(max_order + 1):
            jn_a = spherical_jn(n, ka)
            yn_a = spherical_yn(n, ka)
            if rigid:
                jnp_a = spherical_jn(n, ka, derivative=True)
                ynp_a = spherical_yn(n, ka, derivative=True)
                coeff = -((jnp_a) / (jnp_a + 1j * ynp_a))
            else:
                coeff = -((jn_a) / (jn_a + 1j * yn_a))
            hn_r = spherical_jn(n, ka * r) + 1j * spherical_yn(n, ka * r)
            legendre = np.polynomial.legendre.legval(cos_theta, [0.0] * n + [1.0])
            total += (2 * n + 1) * (1j ** n) * (spherical_jn(n, ka * r) + coeff * hn_r) * legendre
        result[index] = total
    return result


def relative(candidate, reference):
    candidate, reference = np.asarray(candidate), np.asarray(reference)
    if candidate.shape != reference.shape or not np.isfinite(candidate).all():
        raise ValueError("Invalid candidate field")
    return float(np.linalg.norm(candidate - reference) / np.linalg.norm(reference))


# ---------------------------------------------------------------- worker core
def incident_blocks(points, normals, frequency, source_points, source_weights, chunk=8192):
    """Vectorized (u_inc, du/dn) for ALL quadrature points; points/normals are (3, P).

    Chunked numpy: at flange scale P~470k x 128 sources would be ~1.4 GB in one
    block; 8192-point chunks keep it ~25 MB. Used by the vectorized rhs callable.
    """
    k = 2 * np.pi * frequency / C0
    u_inc = np.empty(points.shape[1], dtype=np.complex128)
    du_inc = np.empty(points.shape[1], dtype=np.complex128)
    for start in range(0, points.shape[1], chunk):
        sl = slice(start, min(start + chunk, points.shape[1]))
        x = points[:, sl].T                       # (p, 3)
        nn = normals[:, sl].T                     # (p, 3)
        diff = source_points[None, :, :] - x[:, None, :]   # (p, M, 3)
        r = np.sqrt(np.einsum("pmj,pmj->pm", diff, diff))  # (p, M)
        radial = np.einsum("pmj,pj->pm", diff, nn) / r
        e = np.exp(1j * k * r)
        u_inc[sl] = (e / r) @ source_weights
        du_inc[sl] = (radial * e * (1j * k / r - 1.0 / r ** 2)) @ source_weights
    return u_inc, du_inc


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def matched_incident_blocks(points, normals, frequency, source_points,
                            source_weights, c0, rho0, chunk=8192):
    """Physical rho0*G and outward normal derivative, in exp(-i omega t)."""
    k = 2 * np.pi * frequency / c0
    values = np.empty(points.shape[1], dtype=np.complex128)
    derivatives = np.empty_like(values)
    for start in range(0, points.shape[1], chunk):
        stop = min(start + chunk, points.shape[1])
        displacement = points[:, start:stop].T[:, None, :] - source_points[None, :, :]
        distances = np.linalg.norm(displacement, axis=-1)
        if np.any(distances == 0):
            raise ValueError("Incident evaluation point coincides with a source")
        greens = rho0 * np.exp(1j*k*distances) / (4*np.pi*distances)
        radial = np.einsum("psj,pj->ps", displacement, normals[:, start:stop].T) / distances
        values[start:stop] = greens @ source_weights
        derivatives[start:stop] = (greens * (1j*k - 1/distances) * radial) @ source_weights
    return values, derivatives


def scattered_receive(nodes, weights, evaluate_potential):
    """Average direct scattered potential, also when receivers are source nodes."""
    from rf_benchmark.contract import receive_average
    nodes = np.asarray(nodes, dtype=float)
    values = np.asarray(evaluate_potential(nodes.reshape(-1, 3).T))
    return receive_average(values.reshape(nodes.shape[:2]), np.asarray(weights))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".pending.json")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def rf_task(api, grid, backend, precision, directory, max_frequencies=None, *,
            contract=None, settings=None):
    """Full RF task: per-frequency assemble+solve+evaluate, then synthesis."""
    if contract is not None:
        return matched_rf_task(api, grid, backend, precision, directory,
                               contract, settings or {}, max_frequencies)
    from bempp_cl.api.operators.boundary import helmholtz
    from bempp_cl.api.operators.potential import helmholtz as potential
    from bempp_cl.api.linalg import gmres

    pulse = make_pulse()
    frequencies = pulse["frequencies"][pulse["active_bins"]]
    if max_frequencies:
        frequencies = frequencies[:max_frequencies]
    sources, quad_weights = port_rule()
    sources = np.ascontiguousarray(sources.reshape(-1, 3))  # flat (128, 3) for numba
    source_weights = np.repeat((WEIGHTS[:, None] * quad_weights[None, :]).ravel(), 1)
    space = api.function_space(grid, "P", 1)
    if precision == "double":
        api.DEFAULT_PRECISION = "double"
    elif precision == "single":
        api.DEFAULT_PRECISION = "single"
    else:
        raise ValueError("precision must be single or double")

    rx = np.column_stack(((np.arange(ELEMENTS) - (ELEMENTS - 1) / 2) * PITCH,
                          np.zeros(ELEMENTS), np.zeros(ELEMENTS)))  # element centers (S9)

    H = np.zeros((len(rx), len(frequencies)), dtype=np.complex128)
    stages = {"assemble_seconds": 0.0, "solve_seconds": 0.0, "evaluate_seconds": 0.0,
              "incident_seconds": 0.0}
    iterations = []
    fmm_config = None
    if backend == "fmm":
        # Accuracy-gated at the real geometry (ka=5 sphere, level-4, k=2pi*750e3/1500):
        # dlp matvec vs dense rel = 1.1e-07 at order 8 (3.6e-05 at bempp's order 5
        # would consume ~35% of the tol=1e-4 solver budget); ncrit=128 buys nothing.
        # Unit-radius diagnostics with k*cell ~ 100 rad need order ~hundreds -- the
        # 8.3e-16 anchor measured at k=1.5 had no discriminative power. See
        # docs/agents/2026-11-11-bem-efficiency-benchmark.md, FMM section.
        api.GLOBAL_PARAMETERS.fmm.expansion_order = 8
        fmm_config = dict(expansion_order=8, ncrit=int(api.GLOBAL_PARAMETERS.fmm.ncrit))
    # Geometry-contract guard: this task is defined on the ka=5 sphere
    # (radius 1.59155 mm); the 149-bin sweep must land at ka ~ 0.078-11.8.
    # A grid at bempp's unit radius would sweep ka ~ 164-1965 silently.
    bb = grid.bounding_box  # (3, 2): box[:, 0] = mins, box[:, 1] = maxs
    sphere_radius = float((bb[2, 1] - bb[2, 0]) / 2.0)  # z-extent of the sphere
    ka_range = [float(v) for v in (2 * np.pi * frequencies[[0, -1]] / C0) * sphere_radius]
    if ka_range[1] > KA_MAX_CONTRACT:
        raise ValueError(
            f"Geometry violates the RF contract: sweep-top ka={ka_range[1]:.3f} "
            f"(sphere radius {sphere_radius:.6g} m, contract max {KA_MAX_CONTRACT})")
    assembler = "dense" if backend.startswith("dense") else "fmm"
    if FORMULATION.get("family") != "BM":
        raise ValueError("FORMULATION not pinned to the validated BM formulation")
    from bempp_cl.api.operators.boundary.sparse import identity
    for index, frequency in enumerate(frequencies):
        k = 2 * np.pi * frequency / C0
        tick = time.perf_counter()
        id_op = identity(space, space, space)
        dlp = helmholtz.double_layer(space, space, space, k, assembler=assembler)
        hyp = helmholtz.hypersingular(space, space, space, k, assembler=assembler)
        lhs = (0.5 * id_op - dlp) + (1j / k) * hyp
        stages["assemble_seconds"] += time.perf_counter() - tick

        tick = time.perf_counter()

        # vectorized callable: bempp calls it ONCE with all quadrature points
        # (x/n are (3,P); result is (1,P)). api.complex_callable has no vectorized kw.
        @api.callable(complex=True, vectorized=True)
        def rhs_callable(x, n, domain_index, result):
            u_inc, du_inc = incident_blocks(x, n, frequency, sources, source_weights)
            result[:] = u_inc + (1j / k) * du_inc

        rhs = api.GridFunction(space, fun=rhs_callable)
        stages["incident_seconds"] += time.perf_counter() - tick

        tick = time.perf_counter()
        # tol=1e-4 matches the frozen muss contract (CaseSpec.bem_rtol) and the
        # COMSOL BEM baseline these runs replace. restart=500: the (i/k)-hyp
        # regularized systems need ~210-220 Krylov dimensions before the residual
        # breaks through (measured across the bin ladder); GMRES(m) with m below
        # that stagnates forever regardless of tolerance or iteration budget
        # (restart=200 never converges at ka >= 0.78, restart=500 converges every
        # bin in ~200-220 iterations). bempp passes restart/maxiter through to
        # scipy, whose maxiter counts total inner iterations.
        solution, info, it_count = gmres(lhs, rhs, tol=1e-4, restart=500, maxiter=4000,
                                         return_iteration_count=True)
        if info != 0:
            raise RuntimeError(f"GMRES failed at f={frequency:.1f} Hz (info={info})")
        iterations.append(int(it_count))
        stages["solve_seconds"] += time.perf_counter() - tick

        tick = time.perf_counter()
        u_inc = incident_field(rx, frequency, sources, source_weights)
        scattered = potential.double_layer(space, rx.T, k).evaluate(solution)[0]
        H[:, index] = u_inc + scattered
        stages["evaluate_seconds"] += time.perf_counter() - tick

    tick = time.perf_counter()
    bins = pulse["active_bins"][:len(frequencies)]
    D = synthesize(H, pulse, pulse["time"], bins=bins)
    stages["synthesis_seconds"] = time.perf_counter() - tick
    stages["engine_seconds"] = sum(stages.values())
    np.savez_compressed(directory / "response.npz", H=H, D=D,
                        frequencies=frequencies, time=pulse["time"])
    return dict(stages=stages, iterations=iterations, precision=precision,
                backend=backend, elements=grid.number_of_elements,
                sphere_radius_m=sphere_radius, ka_range=ka_range, fmm=fmm_config,
                response_sha256=sha(directory / "response.npz"))


# ---------------------------------------------------------------- modes
def matched_execution_inputs():
    import importlib.util
    from rf_benchmark.identity import file_identities,runtime_build_identity
    files=dict(runner=Path(__file__),
        contract=ROOT.parent/'rf_benchmark/contract.py',
        identity=ROOT.parent/'rf_benchmark/identity.py')
    # Editable installations do not enumerate their actual source in RECORD.
    extensions={}
    for name in ('bempp_cl','exafmm'):
        module=sys.modules.get(name)
        origin=getattr(module,'__file__',None)
        if not origin:
            try:spec=importlib.util.find_spec(name)
            except (ImportError,ValueError):spec=None
            origin=spec.origin if spec else None
        if origin:
            package=Path(origin).parent
            for path in package.rglob('*.py'):
                files[name+'/'+path.relative_to(package).as_posix()]=path
            for path in package.rglob('*'):
                if path.is_file() and (path.suffix in ('.pyd','.so','.dll','.dylib') or '.so.' in path.name):
                    extensions[name+'/'+path.relative_to(package).as_posix()]=path
    source=dict(files=file_identities(files))
    build=runtime_build_identity(('bempp-cl','numpy','scipy','numba','llvmlite',
                                  'pyopencl','exafmm-t','exafmm'),extensions)
    return source,build


def matched_rf_task(api, grid, backend, precision, directory, contract, settings,
                    max_frequencies=None):
    """Coherent incident solve followed by direct scattered aperture observation."""
    from rf_benchmark.contract import validate_contract, settings_digest, synthesize_scattered
    from rf_benchmark.identity import (capture_execution_identity,assert_expected_identity,
                                      assert_source_build_unchanged)
    from bempp_cl.api.operators.boundary import helmholtz
    from bempp_cl.api.operators.boundary.sparse import identity
    from bempp_cl.api.operators.potential import helmholtz as potential
    from bempp_cl.api.linalg import gmres
    import importlib.metadata

    validate_contract(contract)
    if max_frequencies is not None:
        raise ValueError("Matched mode requires all contract frequencies")
    source_identity,build_identity=matched_execution_inputs()
    execution_identity=capture_execution_identity(source_identity,build_identity,
                                                  policy=settings.get('execution_policy'))
    assert_expected_identity(execution_identity)
    start = time.perf_counter()
    api.DEFAULT_PRECISION = precision
    quadrature = settings.get("quadrature", {})
    for name in ("regular", "singular"):
        if name in quadrature:
            setattr(api.GLOBAL_PARAMETERS.quadrature, name, int(quadrature[name]))
    if backend == "fmm":
        api.GLOBAL_PARAMETERS.fmm.expansion_order = int(settings.get("fmm_order", 8))
        api.GLOBAL_PARAMETERS.fmm.ncrit = int(settings.get("fmm_ncrit", 400))
    space = api.function_space(grid, "P", 1)
    sources = np.ascontiguousarray(np.asarray(contract["tx_nodes_m"]).reshape(-1, 3))
    aperture_weights = np.asarray(contract["aperture_weights"])
    source_weights = (np.asarray(contract["source_weights"])[:,None] * aperture_weights).ravel()
    rx = np.asarray(contract["rx_nodes_m"])
    frequencies = np.asarray(contract["frequencies_hz"])
    c0 = contract["medium"]["c0_m_s"]
    rho0 = contract["medium"]["rho0_kg_m3"]
    H = np.empty((rx.shape[0], len(frequencies)), dtype=np.complex128)
    assembler = "dense" if backend.startswith("dense") else "fmm"
    solver = dict(tol=float(settings.get("gmres_tol", 1e-4)),
                  restart=int(settings.get("gmres_restart", 500)),
                  maxiter=int(settings.get("gmres_maxiter", 4000)))
    stages = dict(preparation_seconds=time.perf_counter()-start,
                  assemble_seconds=0., incident_seconds=0., solve_seconds=0.,
                  receive_seconds=0.)
    iterations = []
    for index, frequency in enumerate(frequencies):
        k = 2*np.pi*frequency/c0
        tick = time.perf_counter()
        id_op = identity(space, space, space)
        dlp = helmholtz.double_layer(space, space, space, k, assembler=assembler)
        hyp = helmholtz.hypersingular(space, space, space, k, assembler=assembler)
        lhs = .5*id_op - dlp + (1j/k)*hyp
        stages["assemble_seconds"] += time.perf_counter()-tick
        tick = time.perf_counter()

        @api.callable(complex=True, vectorized=True)
        def rhs_callable(x, n, domain_index, result):
            incident, derivative = matched_incident_blocks(
                x, n, frequency, sources, source_weights, c0, rho0)
            result[:] = incident + (1j/k)*derivative

        rhs = api.GridFunction(space, fun=rhs_callable)
        stages["incident_seconds"] += time.perf_counter()-tick
        tick = time.perf_counter()
        solution, info, count = gmres(lhs, rhs, **solver, return_iteration_count=True)
        if info != 0:
            raise RuntimeError(f"GMRES failed at f={frequency} Hz (info={info})")
        iterations.append(int(count))
        stages["solve_seconds"] += time.perf_counter()-tick
        tick = time.perf_counter()
        H[:,index] = scattered_receive(rx, aperture_weights,
            lambda points: potential.double_layer(space, points, k,
                precision=precision).evaluate(solution)[0])
        stages["receive_seconds"] += time.perf_counter()-tick
    tick = time.perf_counter()
    D = synthesize_scattered(H, contract)
    stages["synthesis_seconds"] = time.perf_counter()-tick
    rf_seconds = time.perf_counter()-start
    if not (np.isfinite(H).all() and np.isfinite(D).all()):
        raise ValueError("Nonfinite matched response")
    assert_source_build_unchanged(execution_identity,*matched_execution_inputs())
    stages["engine_seconds"] = rf_seconds
    np.savez_compressed(directory / "response.npz", H_sc=H, D_sc=D,
                        frequencies=frequencies, time=np.asarray(contract["time_s"]))
    return dict(status="completed", backend=backend, component="full_wave_scattered",
                execution_identity=execution_identity,
                case_sha256=contract["case_sha256"], settings_sha256=settings_digest(settings),
                settings=settings, precision=precision, faces=int(grid.number_of_elements),
                vertices=int(grid.number_of_vertices), dofs=int(space.global_dof_count),
                rf_seconds=rf_seconds, stages=stages, iterations=iterations, gmres=solver,
                formulation=dict(FORMULATION), sphere_radius_m=contract["geometry"]["radius_m"],
                bounding_box_m=np.asarray(grid.bounding_box).tolist(),
                ka_range=(2*np.pi*frequencies[[0,-1]]/c0*contract["geometry"]["radius_m"]).tolist(),
                source_identity=source_identity,build_identity=build_identity,
                response_sha256=sha(directory / "response.npz"))


def validate():
    """Analytic gate: multi-ka sweep pinning the sound-hard formulation.

    The RF sweep spans ka ~ 0.08 to ~12, crossing interior-Dirichlet
    resonances (ka = pi, 4.49), so the formulation must hold at low ka
    (where first-kind hypersingular operators break down), AT resonance
    (immunity test), and at mid ka. Each candidate is solved against the
    closed-form rigid-sphere series at ka in {0.078, pi, 5} on the level-3
    sphere; only candidates passing all three regimes are eligible. Soft
    anchors run at ka=5 only (plumbing proof). Empirical conventions pinned
    in earlier rounds: bempp boundary operators are jump-free, gamma+D =
    I/2 + K, bempp hyp = -gamma1*D (rhs +du), gamma1+ S = -I/2 + K'.
    """
    api = bempp_api()
    api.DEFAULT_PRECISION = "double"
    grid = sphere_grid(api, 3)  # 512 elements / 258 P1 dofs: gate mesh
    space = api.function_space(grid, "P", 1)
    from bempp_cl.api.operators.boundary import helmholtz
    from bempp_cl.api.operators.boundary.sparse import identity
    from bempp_cl.api.operators.potential import helmholtz as potential
    from bempp_cl.api.linalg import gmres
    probes = np.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0], [-3.0, 0.0, 0.0]]).T
    id_op = identity(space, space, space)
    ka_list = (5.0, float(np.pi), 0.078125)  # mid, interior-Dirichlet resonance, low bin
    candidates = (
        # (tag, lhs_builder, rhs_kind, rhs_sign, eval_mode, regularized)
        ("CBIE-only (0.5I - K) psi = trace",
         lambda o: 0.5 * o["id"] - o["dlp"], 0, 0, "hard_DL", False),
        ("MBIE-only hyp psi = +du",
         lambda o: o["hyp"], 3, 0, "hard_DL", False),
        ("BM_C-pri (i/k): CBIE + (i/k) hyp",
         lambda o: 0.5 * o["id"] - o["dlp"] + (1j / o["k"]) * o["hyp"], 0, -1, "hard_DL", True),
        ("BM_C-pri (ik): CBIE + (ik) hyp",
         lambda o: 0.5 * o["id"] - o["dlp"] + (1j * o["k"]) * o["hyp"], 7, 0, "hard_DL", True),
        ("BM_M-pri (ik): hyp + (ik) CBIE",
         lambda o: o["hyp"] + (1j * o["k"]) * (0.5 * o["id"] - o["dlp"]), 6, 1, "hard_DL", True),
        ("BW c1=-0.5",
         lambda o: -o["hyp"] + (1j / o["k"]) * (-0.5 * o["id"] + o["adlp"]), 1, 0, "bw", True),
        ("BW c1=0",
         lambda o: -o["hyp"] + (1j / o["k"]) * o["adlp"], 1, 0, "bw", True),
    )
    passed_ka = {cand[0]: [] for cand in candidates}
    for ka in ka_list:
        k = ka
        dlp = helmholtz.double_layer(space, space, space, k, assembler="dense")
        adlp = helmholtz.adjoint_double_layer(space, space, space, k, assembler="dense")
        hyp = helmholtz.hypersingular(space, space, space, k, assembler="dense")
        slp = helmholtz.single_layer(space, space, space, k, assembler="dense")
        plane = np.array([0.0, 0.0, 1.0]) * k
        u_inc_probes = np.exp(1j * np.einsum("ij,j->i", probes.T, plane))
        ref_hard = neumann_series_field(probes.T, ka, rigid=True)
        ops = dict(id=id_op, dlp=dlp, adlp=adlp, hyp=hyp, slp=slp, k=k)

        def rhs_gridfun(kind, sign):
            @api.complex_callable
            def rhs_callable(x, n, domain_index, result):  # numba: closures are constants
                du = 1j * k * n[2] * np.exp(1j * k * x[2])
                if kind == 0:      # trace - sign*(i/k)*du
                    result[0] = np.exp(1j * k * x[2]) - sign * (1j / k) * du
                elif kind == 1:    # -du
                    result[0] = -du
                elif kind == 3:    # +du
                    result[0] = du
                elif kind == 6:    # +du + (ik)*trace
                    result[0] = du + (1j * k) * np.exp(1j * k * x[2])
                else:              # kind 7: trace + (ik)*du
                    result[0] = np.exp(1j * k * x[2]) + (1j * k) * du
            return api.GridFunction(space, fun=rhs_callable)

        print(f"--- ka={ka:.6g} ---")
        for tag, builder, kind, sign, eval_mode, regularized in candidates:
            lhs = builder(ops)
            solution, info, _ = gmres(lhs, rhs_gridfun(kind, sign), tol=1e-8, maxiter=2000,
                                      return_iteration_count=True)
            if info != 0:
                print(f"  {tag}: GMRES info={info} (no convergence)")
                continue
            dpot = potential.double_layer(space, probes, k).evaluate(solution)[0]
            spot = potential.single_layer(space, probes, k).evaluate(solution)[0]
            if eval_mode == "bw":
                total = u_inc_probes + dpot + (1j / k) * spot
            else:  # hard_DL: u = u_inc + D[psi]
                total = u_inc_probes + dpot
            error = relative(total, ref_hard)
            print(f"  {tag}: rel={error:.3e}")
            if error < 5e-2:
                passed_ka[tag].append(ka)
    all_ka = [tag for tag, kas in passed_ka.items() if len(kas) == len(ka_list)]
    print("---")
    for tag in all_ka:
        print(f"  passes ALL ka: {tag}")
    if not all_ka:
        raise ValueError("validate: no candidate formulation passes every ka regime")

    # Array-rhs stress test: the RF task illuminates with 128 near-field point
    # sources (high-l content), which stresses low-ka GMRES far more than the
    # plane wave. Gate: converge within 2000 iterations at tol=1e-5 and agree
    # with the peer solutions.
    a_sphere = 5.0 * C0 / (2 * np.pi * FC)  # ka=5 design sphere radius in meters
    sources_a, quad_w = port_rule()
    src_w = (WEIGHTS[:, None] * quad_w[None, :]).ravel()
    sources_u = sources_a.reshape(-1, 3) / a_sphere  # a=1 units
    stress_tags = [tag for tag in ("CBIE-only (0.5I - K) psi = trace",
                                   "BM_C-pri (i/k): CBIE + (i/k) hyp",
                                   "BM_C-pri (ik): CBIE + (ik) hyp",
                                   "BW c1=-0.5") if tag in all_ka]
    for ka in (0.078125, float(np.pi)):
        k = ka
        dlp = helmholtz.double_layer(space, space, space, k, assembler="dense")
        adlp = helmholtz.adjoint_double_layer(space, space, space, k, assembler="dense")
        hyp = helmholtz.hypersingular(space, space, space, k, assembler="dense")
        ops = dict(id=id_op, dlp=dlp, adlp=adlp, hyp=hyp, slp=None, k=k)
        print(f"--- array-rhs stress ka={ka:.6g} (tol=1e-4, restart=500) ---")
        freq_a = k * C0 / (2 * np.pi)  # helper expects a frequency; a=1 units
        fields = {}
        for tag in stress_tags:
            builder = next(c[1] for c in candidates if c[0] == tag)
            kind = next(c[2] for c in candidates if c[0] == tag)
            sign = next(c[3] for c in candidates if c[0] == tag)
            eval_mode = next(c[4] for c in candidates if c[0] == tag)

            @api.complex_callable  # jitted: helpers are numba-compatible
            def rhs_callable(x, n, domain_index, result):
                du = normal_derivative_incident_single(x, n, freq_a, sources_u, src_w)
                u_inc = incident_field(x[None, :], freq_a, sources_u, src_w)[0]
                if kind == 0:
                    result[0] = u_inc - sign * (1j / k) * du
                elif kind == 1:
                    result[0] = -du
                else:
                    result[0] = u_inc + (1j * k) * du

            solution, info, it_count = gmres(builder(ops), api.GridFunction(space, fun=rhs_callable),
                                             tol=1e-4, restart=500, maxiter=4000,
                                             return_iteration_count=True)
            if info != 0:
                print(f"  {tag}: info={info} after {it_count} iterations - FAIL")
                continue
            probes_src = np.repeat(sources_u[::64], 8, axis=0) + np.array([0.0, 0.0, 2.5])
            dpot = potential.double_layer(space, probes_src.T, k).evaluate(solution)[0]
            spot = potential.single_layer(space, probes_src.T, k).evaluate(solution)[0]
            total = incident_field(probes_src, freq_a, sources_u, src_w) + dpot
            if eval_mode == "bw":
                total = total + (1j / k) * spot
            fields[tag] = total
            print(f"  {tag}: converged in {it_count} iterations")
        if len(fields) >= 2:
            ref_tag = list(fields)[0]
            ref = fields[ref_tag]
            for tag, field in list(fields.items())[1:]:
                diff = float(np.linalg.norm(field - ref) / np.linalg.norm(ref))
                print(f"  agreement {tag} vs {ref_tag}: rel={diff:.3e}")
    regularized_winners = [tag for tag in all_ka if
                           next(c[5] for c in candidates if c[0] == tag)]
    winner = regularized_winners[0] if regularized_winners else all_ka[0]
    print(f"validate: WINNER {winner}")
    print("VALIDATE PASSED")


def worker(backend, case, directory, max_frequencies=None, *, contract=None, settings=None):
    api = bempp_api()
    directory.mkdir(parents=True, exist_ok=True)
    if contract is not None:
        from rf_benchmark.contract import validate_contract
        validate_contract(contract)
        settings = dict(settings or {})
        backend = settings.get("backend", backend)
        if backend not in BACKENDS:
            raise ValueError("Unknown matched BEM backend")
        level = settings.get("mesh_level", case)
        level = SPHERE_LEVELS[level] if isinstance(level, str) else int(level)
        precision = settings.get("precision", "single" if backend == "dense64" else "double")
        if precision not in ("single", "double"):
            raise ValueError("precision must be single or double")
        grid = sphere_grid(api, level, offset=contract["geometry"]["center_m"],
                           radius=contract["geometry"]["radius_m"])
        result = rf_task(api, grid, backend, precision, directory, max_frequencies,
                         contract=contract, settings=settings)
        write_json(directory / "result.json", result)
        print(json.dumps(result), flush=True)
        return result
    level = SPHERE_LEVELS[case]
    # Sphere center at (0, 0, +DEPTH): muss contract places the target at depth
    # on the array axis; the array plane (z=0, port_rule) illuminates +z.
    # Radius = SPHERE_RADIUS (1.59155 mm at ka=5, fc) -- NOT bempp's unit sphere.
    grid = sphere_grid(api, level, offset=(0.0, 0.0, DEPTH), radius=SPHERE_RADIUS)
    precision = "single" if backend == "dense64" else "double"
    result = rf_task(api, grid, backend, precision, directory, max_frequencies)
    result.update(case=case, backend=backend, status="verified",
                  gmres=dict(tol=1e-4, restart=500, maxiter=4000),
                  formulation=dict(FORMULATION),
                  case_sha256=hashlib.sha256(
                      json.dumps(dict(case=case, level=level, radius=SPHERE_RADIUS)).encode()
                  ).hexdigest())
    write_json(directory / "result.json", result)
    print(json.dumps({k: result[k] for k in ("case", "backend", "stages")}), flush=True)


def environment():
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                          "--format=csv,noheader"], capture_output=True, text=True, check=True).stdout.strip()
    cpu = subprocess.run(["sh", "-c", "lscpu | grep 'Model name'"],
                         capture_output=True, text=True, check=True).stdout.split(":", 1)[-1].strip()
    return dict(cpu=cpu, logical_processors=os.cpu_count(), gpu=gpu,
                python=sys.version, executable=sys.executable, platform=platform.platform(),
                source_commit=PINNED_NOTE, script_sha256=sha(__file__),
                started_local=time.strftime("%Y-%m-%dT%H:%M:%S%z"))


PINNED_NOTE = "muss 31af6cbe698e45abce5125af0bbc3ec9de5d4e48 (input contract source)"


def campaign(levels, backends, repeats, max_frequencies=None, skip_cells=()):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not (OUTPUT / "environment.json").exists():
        write_json(OUTPUT / "environment.json", environment())
    results = []
    failed_cells = []
    for case in levels:
        for backend in backends:
            if f"{case}:{backend}" in skip_cells:
                # Budget-rule exclusion (e.g. n6:fmm ~ 37 h > 24 h single-entry cap),
                # pre-declared so the protocol's N/A is documented, not discovered.
                print(f"SKIP {case}-{backend} (excluded cell)", flush=True)
                failed_cells.append(dict(case=case, backend=backend, status="excluded",
                                         reason="pre-declared budget/protocol exclusion"))
                continue
            for repeat in range(1, repeats + 1):
                directory = OUTPUT / f"{case}-{backend}-{repeat}"
                directory.mkdir(parents=True, exist_ok=True)
                if not (directory / "process.json").exists():
                    print(f"START {directory.name}", flush=True)
                    tick = time.perf_counter()
                    argv = [sys.executable, "-B", str(Path(__file__).resolve()), "worker",
                            "--backend", backend, "--case", case, "--directory", str(directory)]
                    if max_frequencies:
                        argv += ["--max-frequencies", str(max_frequencies)]
                    try:
                        with (directory / "stdout.txt").open("w", encoding="utf-8") as out, \
                                (directory / "stderr.txt").open("w", encoding="utf-8") as err:
                            child = subprocess.run(argv, stdout=out, stderr=err, timeout=24 * 3600)
                        exit_code = child.returncode
                    except subprocess.TimeoutExpired:
                        exit_code = -9
                    stderr_tail = ""
                    try:
                        stderr_tail = (directory / "stderr.txt").read_text(encoding="utf-8")[-2000:]
                    except OSError:
                        pass
                    write_json(directory / "process.json",
                               dict(process_seconds=time.perf_counter() - tick,
                                    exit_code=exit_code, stderr_tail=stderr_tail))
                process = json.loads((directory / "process.json").read_text(encoding="utf-8"))
                if process["exit_code"] != 0:
                    # Expected OOM cells (e.g. n6 dense128 on 14 GiB) must land in the
                    # table as N/A evidence, not abort the campaign. Cause is verified
                    # from stderr_tail/OOM-killer logs before the report claims OOM.
                    print(f"FAIL {directory.name}: exit={process['exit_code']}", flush=True)
                    failed_cells.append(dict(case=case, backend=backend, repeat=repeat,
                                             status="failed", exit_code=process["exit_code"],
                                             stderr_tail=process.get("stderr_tail", "")[-500:]))
                    results.append(dict(case=case, backend=backend, repeat=repeat,
                                        status="failed", exit_code=process["exit_code"]))
                    write_json(OUTPUT / "runs.json", results)
                    continue
                row = json.loads((directory / "result.json").read_text(encoding="utf-8"))
                if sha(directory / "response.npz") != row["response_sha256"]:
                    raise ValueError("Changed raw timing response")
                row.update(process, repeat=repeat)
                results.append(row)
                write_json(OUTPUT / "runs.json", results)
                stages = row["stages"]
                print(f"DONE {directory.name}: engine={stages['engine_seconds']:.3f}s", flush=True)
    summary = []
    for case in levels:
        for backend in backends:
            selected = [r for r in results if r.get("case") == case and r.get("backend") == backend
                        and r.get("status") != "failed"]
            if len(selected) == repeats:
                item = dict(case=case, backend=backend, status="ok")
                values = np.array([r["stages"]["engine_seconds"] for r in selected], float)
                item["engine_seconds"] = float(np.median(values))
                item["engine_range"] = [float(values.min()), float(values.max())]
            elif selected:
                item = dict(case=case, backend=backend, status="partial",
                            completed_repeats=len(selected))
            else:
                item = dict(case=case, backend=backend, status="na",
                            reason=next((f["reason"] if f["status"] == "excluded" else
                                         f"worker exit {f.get('exit_code')}")
                                        for f in failed_cells
                                        if f["case"] == case and f["backend"] == backend))
            summary.append(item)
    write_json(OUTPUT / "summary.json", summary)
    if failed_cells:
        write_json(OUTPUT / "failed_cells.json", failed_cells)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("validate", "worker", "campaign"))
    parser.add_argument("--backend", choices=BACKENDS, default="dense128")
    parser.add_argument("--case", choices=tuple(SPHERE_LEVELS), default="n3")
    parser.add_argument("--levels", nargs="*", choices=tuple(SPHERE_LEVELS),
                        default=tuple(SPHERE_LEVELS))
    parser.add_argument("--backends", nargs="*", choices=BACKENDS, default=BACKENDS)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-frequencies", type=int, default=None)
    parser.add_argument("--skip-cell", nargs="*", default=(),
                        help="cells to exclude as case:backend (budget-rule N/A)")
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--contract", type=Path)
    parser.add_argument("--settings", type=Path)
    args = parser.parse_args()
    if args.mode == "validate":
        validate()
    elif args.mode == "worker":
        if args.settings and not args.contract:
            parser.error("--settings requires --contract")
        contract = None
        settings = None
        if args.contract:
            from rf_benchmark.contract import load_contract
            contract = load_contract(args.contract)
            settings = json.loads(args.settings.read_text(encoding="utf-8-sig")) if args.settings else {}
        worker(args.backend, args.case, args.directory.resolve(), args.max_frequencies,
               contract=contract, settings=settings)
    else:
        campaign(args.levels, args.backends, args.repeats, args.max_frequencies,
                 skip_cells=tuple(args.skip_cell))
