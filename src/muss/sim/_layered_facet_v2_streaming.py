"""Spatially bounded direct V2 integration on the original physical boundary."""
from dataclasses import replace
import time

import numpy as np

from ._layered_facet_integral import aperture_rule
from ._layered_facet_v2_geometry import compile_boundary
from ._layered_facet_v2_integral import (edge_partition, surface_leg, edge_leg,
    surface_response_batched, edge_response)


def _validate_scene(scene):
    if scene.medium.interfaces or len(scene.medium.layers) != 1:
        raise ValueError('Streamed integration supports homogeneous direct target paths')
    for path in scene.paths:
        tx, target, rx = path.split()
        if target is None or tx or rx:
            raise ValueError('Streamed integration supports homogeneous direct target paths')


def _triangles(target, policy):
    """Use the cached rule's canonical orientation before integration refinement."""
    boundary = compile_boundary(target)
    triangles = np.array(target.triangles, copy=True)
    for j, triangle in enumerate(triangles):
        original = np.cross(triangle[1]-triangle[0], triangle[2]-triangle[0])
        wanted = boundary.patch_normals[0] if target.topology == 'screen' else original
        ordered = triangle[np.lexsort((triangle[:, 2], triangle[:, 1], triangle[:, 0]))]
        if np.dot(np.cross(ordered[1]-ordered[0], ordered[2]-ordered[0]), wanted) < 0:
            ordered = ordered[[0, 2, 1]]
        triangles[j] = ordered
    if len(triangles)*4**policy.triangle_subdivisions > policy.max_surface_panels:
        raise ValueError('Surface refinement exceeds max_surface_panels')
    for _ in range(policy.triangle_subdivisions):
        a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
        ab, bc, ca = (a+b)/2, (b+c)/2, (c+a)/2
        triangles = np.stack((np.stack((a, ab, ca), axis=1),
                              np.stack((ab, b, bc), axis=1),
                              np.stack((ca, bc, c), axis=1),
                              np.stack((ab, bc, ca), axis=1)), axis=1).reshape(-1, 3, 3)
    return triangles


def _panel_shape(triangle, maximum):
    if not maximum:
        return triangle, 1, 1
    # Put the shortest side on (a,c), so only the long Duffy axis needs many panels.
    lengths = [np.linalg.norm(triangle[(i+1) % 3]-triangle[i]) for i in range(3)]
    shortest = int(np.argmin(lengths))
    triangle = triangle[[(shortest+1) % 3, (shortest+2) % 3, shortest]]
    a, b, c = triangle
    width = np.linalg.norm(c-a)
    length = max(np.linalg.norm(b-a), np.linalg.norm(b-c))
    nv = max(1, int(np.ceil(2*width/maximum)))
    nu = max(1, int(np.ceil(length/(maximum-width/nv))))
    return triangle, nu, nv


def _surface_count(target, policy):
    count = 0
    for triangle in _triangles(target, policy):
        _, nu, nv = _panel_shape(triangle, policy.surface_max_edge)
        count += nu*nv
        if count > policy.max_surface_panels:
            raise ValueError('Surface refinement exceeds max_surface_panels')
    return count*policy.triangle_order**2*(2 if target.topology == 'screen' else 1)


def surface_chunks(target, policy, include_patch=False):
    """Composite positive Duffy rule; each yielded array respects the node bound."""
    nodes, weights = np.polynomial.legendre.leggauss(policy.triangle_order)
    nodes, weights = (nodes+1)/2, weights/2
    u0, v0 = np.meshgrid(nodes, nodes, indexing='ij')
    wu, wv = np.meshgrid(weights, weights, indexing='ij')
    u0, v0, w0 = u0.ravel(), v0.ravel(), (wu*wv).ravel()
    per_chunk = max(1, policy.integration_chunk_size//len(w0))
    panels = 0
    boundary = compile_boundary(target)
    for face, triangle in enumerate(_triangles(target, policy)):
        triangle, nu, nv = _panel_shape(triangle, policy.surface_max_edge)
        panels += nu*nv
        if panels > policy.max_surface_panels:
            raise ValueError('Surface refinement exceeds max_surface_panels')
        a, b, c = triangle
        cross = np.cross(b-a, c-a)
        twice_area = np.linalg.norm(cross)
        normal = cross/twice_area
        patch = (int(np.argmax(boundary.patch_normals@normal)) if target.topology == 'screen'
                 else int(boundary.patch_ids[face//4**policy.triangle_subdivisions]))
        for first in range(0, nu*nv, per_chunk):
            ids = np.arange(first, min(first+per_chunk, nu*nv))
            u = (ids[:, None]//nv+u0)/nu
            v = (ids[:, None] % nv+v0)/nv
            points = (a+u[..., None]*(b-a)+((1-u)*v)[..., None]*(c-a)).reshape(-1, 3)
            w = (twice_area*(1-u)*w0/(nu*nv)).ravel()
            normals = np.broadcast_to(normal, points.shape)
            yield (points, normals, w, patch) if include_patch else (points, normals, w)
            if target.topology == 'screen':
                opposite = int(np.argmax(boundary.patch_normals@(-normal)))
                yield (points, -normals, w, opposite) if include_patch else (points, -normals, w)


def edge_chunks(target, panels, policy):
    edges = compile_boundary(target).edges
    nodes, weights = np.polynomial.legendre.leggauss(policy.edge_order)
    per_chunk = max(1, policy.integration_chunk_size//len(nodes))
    for index, ((a, b), count) in enumerate(zip(edges.ends, panels)):
        start, end = edges.vertices[a], edges.vertices[b]
        length = np.linalg.norm(end-start)
        for first in range(0, count, per_chunk):
            ids = np.arange(first, min(first+per_chunk, count))
            fraction = ((ids[:, None]+(nodes+1)/2)/count).ravel()
            points = start+fraction[:, None]*(end-start)
            w = np.tile(weights, len(ids))*length/(2*count)
            yield points, w, np.full(len(w), index, dtype=np.int64)


def _memory(scene, record, policy, active_count):
    ne, na = len(scene.ports.centers), int(np.prod(policy.aperture_order))
    batch, chunk = min(ne, policy.tx_block), policy.integration_chunk_size
    paths, nt = len(scene.paths), record.nfft*policy.frequency_oversample
    geometry = sum(target.triangles.nbytes*(8+4**policy.triangle_subdivisions*4)
                   +len(compile_boundary(target).edges.ends)*1024
                   +ne*na*len(compile_boundary(target).patch_normals) for target in scene.targets)
    ray_scratch = ne*na*max(chunk, 9)*3072
    fields = ne*na*chunk*policy.frequency_block*256
    kernel = batch*ne*chunk*2048+na*batch*ne*chunk*16
    contraction = batch*ne*chunk*policy.frequency_block*32
    outputs = (3*paths*batch*ne*active_count*16
               +ne*nt*(4*paths+6)*16+nt*80)
    return int(geometry+ray_scratch+fields+kernel+contraction+outputs)


def patch_front(points, boundary, chunk):
    """One source/physical-patch halfspace sign, stable within roundoff at grazing.

    The 32-epsilon dot-product envelope includes offset cancellation. Values
    inside this envelope use the unilluminated tangent convention on both
    the surface and its adjacent physical edges.
    """
    result = np.empty((len(points), len(boundary.patch_normals)), bool)
    step = min(chunk, 64)
    ambiguous = 0
    for first in range(0, len(points), step):
        source = points[first:first+step]
        for start in range(0, len(boundary.patch_normals), step):
            normals = boundary.patch_normals[start:start+step]
            offsets = boundary.patch_offsets[start:start+step]
            value = source@normals.T-offsets
            tolerance = 32*np.finfo(float).eps*(abs(source)@abs(normals).T+abs(offsets))
            result[first:first+len(source), start:start+len(normals)] = value > tolerance
            ambiguous += int(np.count_nonzero(abs(value) <= tolerance))
    return result, ambiguous


def estimate_workspace(scene, record, policy):
    _validate_scene(scene)
    # Check the peak before refined geometry, aperture nodes, or ray probes.
    minimum = _memory(scene, record, policy, 1)
    if minimum > policy.workspace_mb*1024**2:
        return minimum
    internal = replace(record, nfft=record.nfft*policy.frequency_oversample)
    active = np.count_nonzero(abs(internal.pulse_spectrum()) >= policy.spectral_threshold)
    return _memory(scene, record, policy, active)


def initialize(plan, scene, record, policy):
    started = time.perf_counter()
    _validate_scene(scene)
    plan.scene, plan.record, plan.policy = scene, record, policy
    plan.closed = False
    plan.estimated_bytes = estimate_workspace(scene, record, policy)
    if plan.estimated_bytes > policy.workspace_mb*1024**2:
        raise MemoryError('Streamed V2 workspace budget insufficient before quadrature allocation')
    plan.ne, plan.na = len(scene.ports.centers), int(np.prod(policy.aperture_order))
    plan.transform_nfft = record.nfft*policy.frequency_oversample
    internal = replace(record, nfft=plan.transform_nfft)
    pulse = internal.pulse_spectrum()
    plan.active = np.flatnonzero(abs(pulse) >= policy.spectral_threshold)
    plan.pulse, plan.frequencies = pulse[plan.active], internal.frequencies[plan.active]
    plan.auxiliary_factor = 1
    plan.aperture_points, plan.aperture_weights = aperture_rule(scene.ports, policy.aperture_order)
    flat = plan.aperture_points.reshape(-1, 3)
    signs = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
    corners = (scene.ports.centers[:, None]
        +scene.ports.widths[:, None, None]*signs[None, :, :1]*scene.ports.u[:, None]/2
        +scene.ports.heights[:, None, None]*signs[None, :, 1:]*scene.ports.v[:, None]/2)
    plan.targets, plan.surface_legs, plan.edge_legs = {}, {}, {}
    plan.edge_diagnostics, plan._node_counts = {}, {}
    maximum, minimum = 0., np.inf
    ambiguous_count = 0
    selected = {path.split()[1] for path in scene.paths}
    speed = scene.medium.layers[0].c
    for target in scene.targets:
        if target.id not in selected:
            continue
        boundary = compile_boundary(target)
        vertices = boundary.edges.vertices
        front, ambiguous = patch_front(flat, boundary, policy.integration_chunk_size)
        ambiguous_count += ambiguous
        if target.topology == 'closed_convex':
            if np.any(~np.any(front, axis=1)):
                raise ValueError('Streamed point ports must lie outside closed convex targets')
        for first in range(0, len(vertices), policy.integration_chunk_size):
            block = vertices[first:first+policy.integration_chunk_size]
            distances = np.linalg.norm(corners.reshape(-1, 3)[:, None]-block[None], axis=-1)
            maximum = max(maximum, float(2*distances.max()/speed))
        delta = np.maximum(np.maximum(vertices.min(axis=0)-corners.max(axis=1),
                                     corners.min(axis=1)-vertices.max(axis=0)), 0)
        minimum = min(minimum, float(2*np.linalg.norm(delta, axis=-1).min()/speed))
        count = _surface_count(target, policy)
        panels = edge_partition(target, scene.medium, flat, [()], float(plan.frequencies.max()), policy)
        plan._node_counts[target.id] = (count, sum(panels)*policy.edge_order)
        plan.targets[target.id] = dict(target=target, boundary=boundary, edge_panels=panels,
                                      patch_front=front)
    if record.t0 > minimum+1e-12 or record.t0+record.nfft/record.fs <= maximum+2*record.pulse_center:
        raise ValueError('record truncates streamed V2 propagation or pulse support')
    plan.metadata = dict(model='layered_facet_ka_fringe_v2', units='kg/m^4',
        source_convention='scalar_green_unit_source',
        green_source='div(rho^-1 grad G)+omega^2/(rho*c^2)G=-delta',
        time_convention='exp(-i*omega*t); numpy spectra conjugate propagation',
        temporal_backend='direct frequency sum', temporal_spreading_order=0,
        integration_backend='streamed direct', integration_chunk_size=policy.integration_chunk_size,
        surface_max_edge=policy.surface_max_edge, node_counts=plan._node_counts,
        path_ids=scene.path_ids, mechanism_labels=('background', 'surface', 'fringe'),
        pulse_center=record.pulse_center, max_delay=maximum,
        estimated_workspace_bytes=plan.estimated_bytes, transform_nfft=plan.transform_nfft,
        record_samples=record.nfft, frequency_spacing_hz=record.fs/plan.transform_nfft,
        spectral_threshold=policy.spectral_threshold,
        edge_panels={key: item['edge_panels'] for key, item in plan.targets.items()},
        visibility_method='convex halfspaces or planar screen segments',
        illumination_roundoff_factor=32, ambiguous_aperture_patch_signs=ambiguous_count,
        approximation='local first-order KA plus matched scalar edge; no vertex or intertarget coupling',
        background_unoccluded=True, preparation_seconds=time.perf_counter()-started)


def response_block(plan, frequencies, tx_indices):
    if plan.closed:
        raise RuntimeError('Plan is closed')
    f, batch = np.asarray(frequencies, float), tuple(tx_indices)
    if (f.ndim != 1 or not len(f) or len(f) > plan.policy.frequency_block
            or not np.isfinite(f).all() or np.any(f < 0) or np.any(f > plan.frequencies.max())):
        raise ValueError('Frequencies exceed prepared bounded block or refined edge band')
    if (not batch or len(batch) > plan.policy.tx_block or len(set(batch)) != len(batch)
            or any(isinstance(i, bool) or not isinstance(i, (int, np.integer))
                   or not 0 <= i < plan.ne for i in batch)):
        raise ValueError('TX indices exceed prepared bounded block')
    required = _memory(plan.scene, plan.record, replace(plan.policy,
        frequency_block=len(f), tx_block=len(batch)), len(f))
    if max(required, plan.estimated_bytes) > plan.policy.workspace_mb*1024**2:
        raise MemoryError('Streamed V2 response exceeds workspace budget')
    response = np.zeros((3, len(plan.scene.paths), len(batch), plan.ne, len(f)), complex)
    flat = plan.aperture_points.reshape(-1, 3)
    for j, path in enumerate(plan.scene.paths):
        _, target_id, _ = path.split()
        item = plan.targets[target_id]
        target = item['target']
        rho = plan.scene.medium.layer(target.layer).rho
        for points, normals, weights, patch in surface_chunks(target, plan.policy, include_patch=True):
            leg = surface_leg(plan.scene, target, points, normals, flat,
                (plan.ne, plan.na, len(points)), (), plan.aperture_weights, plan.policy,
                convex_direct=True, front_override=item['patch_front'][:, patch, None])
            fields = leg.fields(f)
            response[1, j] += surface_response_batched(tuple(x[list(batch)] for x in fields),
                fields, weights, rho, target.material)
        for points, weights, ids in edge_chunks(target, item['edge_panels'], plan.policy):
            leg = edge_leg(plan.scene, target, points, ids, flat,
                (plan.ne, plan.na, len(points)), (), plan.policy, convex_direct=True,
                front_override=item['patch_front'][:, item['boundary'].edges.adjacent[ids]])
            response[2, j] += edge_response(leg, leg, batch, f, weights,
                item['boundary'].edges, ids, plan.aperture_weights, rho, target.material)
    return response


def iter_fmc(plan, tx_indices, return_components, return_mechanisms):
    from ._layered_facet_v2_plan import FiringV2
    indices = tuple(tx_indices)
    if (not indices or len(set(indices)) != len(indices)
            or any(isinstance(i, bool) or not isinstance(i, (int, np.integer))
                   or not 0 <= i < plan.ne for i in indices)):
        raise ValueError('TX indices must be unique valid integers')
    for first_tx in range(0, len(indices), plan.policy.tx_block):
        batch = indices[first_tx:first_tx+plan.policy.tx_block]
        spectra = np.zeros((3, len(plan.scene.paths), len(batch), plan.ne, len(plan.active)), complex)
        for first in range(0, len(plan.active), plan.policy.frequency_block):
            last = min(first+plan.policy.frequency_block, len(plan.active))
            values = response_block(plan, plan.frequencies[first:last], batch)
            spectra[..., first:last] = values.conj()*plan.pulse[None, None, None, None, first:last]
        for i, tx in enumerate(batch):
            full = np.zeros((3, len(plan.scene.paths), plan.ne, plan.transform_nfft//2+1), complex)
            full[..., plan.active] = spectra[:, :, i]
            mechanisms = np.fft.irfft(full, n=plan.transform_nfft, axis=-1)[..., :plan.record.nfft].copy()
            components = mechanisms.sum(axis=0)
            total = full.sum(axis=(0, 1))
            rf = np.fft.irfft(total, n=plan.transform_nfft, axis=-1)[..., :plan.record.nfft].copy()
            metadata = dict(plan.metadata, component_sum_relative_error=float(
                np.linalg.norm(rf-components.sum(axis=0))/max(np.linalg.norm(rf), np.finfo(float).tiny)))
            yield FiringV2(int(tx), plan.record.time, rf, total,
                components if return_components else None,
                mechanisms if return_mechanisms else None, metadata)
