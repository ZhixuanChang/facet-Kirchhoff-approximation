"""Geometry preparation driven by native FP64 planning probes."""
from dataclasses import dataclass, replace
from contextlib import contextmanager
import hashlib
import numpy as np
from ._layered_facet_v2_cpp_inputs import _owned, _array_bytes
from ._layered_facet_v2_geometry import compile_boundary
from ._layered_facet_v2_integral import surface_rule, edge_nodes


@contextmanager
def _temporary(handle, size):
    handle._reserve_host(int(size))
    try:
        yield
    finally:
        handle._release_host(int(size))


class _ReservedProbe(dict):
    def __init__(self, values, handle, size):
        super().__init__(values)
        self.handle, self.size = handle, size

    def __del__(self):
        self.handle._release_host(self.size)


def _valid_probe(handle, sources, points, route):
    size = handle._probe_return_bytes(len(sources), len(points), int(route))
    handle._reserve_host(size)
    try:
        values = handle.probe(np.ascontiguousarray(sources, dtype=np.float64),
                              np.ascontiguousarray(points, dtype=np.float64), int(route))
    except BaseException:
        handle._release_host(size)
        raise
    rays = _ReservedProbe(values, handle, size)
    if not np.all(rays["valid"]):
        raise ValueError("Unsupported propagation in native preparation: " + str(np.unique(rays["status"])))
    return rays


def _edge_partition(packet, handle, target, routes):
    policy = packet.policy
    edges = compile_boundary(target).edges
    sources = packet.geometry["aperture_points"].reshape(-1, 3)
    panels = []
    phase = 2 * np.pi * packet.frequencies.max()
    for index, (a, b) in enumerate(edges.ends):
        start, end = edges.vertices[a], edges.vertices[b]
        length = np.linalg.norm(end - start)
        tangent = edges.tangent[index]
        points = start + np.array([.001, .5, .999])[:, None] * (end - start)
        slope = curvature = 0.
        for route in routes:
            rays = _valid_probe(handle, sources, points, route)
            slope = max(slope, float(np.max(abs(rays["time_gradient"] @ tangent))))
            curvature = max(curvature, float(np.max(abs(np.einsum("i,...ij,j->...", tangent, rays["travel_hessian"], tangent)))))
            del rays
        count = max(2**policy.edge_subdivisions, int(np.ceil(2 * phase * length * slope / policy.edge_phase_step)),
                    int(np.ceil(np.sqrt(2 * phase * length**2 * curvature / policy.edge_curvature_step))), 1)
        if count > policy.max_edge_panels:
            raise ValueError("Edge refinement exceeds max_edge_panels; increase explicit policy")
        panels.append(count)
    return tuple(panels)


def _diagnostics(packet, handle, target, tx, rx):
    edges = compile_boundary(target).edges
    result = {}
    for index, (a, b) in enumerate(edges.ends):
        start, end = edges.vertices[a], edges.vertices[b]
        length = np.linalg.norm(end - start)
        tangent = edges.tangent[index]
        distances = np.linspace(0, length, 9)
        points = start + distances[:, None] * tangent
        a = _valid_probe(handle, packet.scene.ports.centers, points, tx)
        b = a if tx == rx else _valid_probe(handle, packet.scene.ports.centers, points, rx)
        slopes = [rays["time_gradient"] @ tangent for rays in (a, b)]
        curves = [np.einsum("i,...ij,j->...", tangent, rays["travel_hessian"], tangent) for rays in (a, b)]
        slope = slopes[0][:, None, :] + slopes[1][None, :, :]
        curve = curves[0][:, None, :] + curves[1][None, :, :]
        has = (slope[:, :, 0] <= 0) & (slope[:, :, -1] >= 0)
        low = np.clip(np.sum(slope < 0, axis=-1) - 1, 0, 7)
        high = low + 1
        def take(array, indices):
            return np.take_along_axis(array, indices[..., None], axis=-1)[..., 0]
        left, right = take(slope, low), take(slope, high)
        fraction = np.divide(-left, right - left, out=np.zeros_like(left), where=right != left)
        root = distances[low] + fraction * (length / 8)
        curvature = take(curve, low) * (1 - fraction) + take(curve, high) * fraction
        width = np.sqrt(np.divide(1., packet.record.fc * curvature, out=np.full_like(curvature, np.nan), where=curvature > 0))
        result[edges.ids[index]] = dict(has_stationary_point=_owned(has, bool),
            stationary_distance_m=_owned(np.where(has, root, np.nan)),
            nearest_endpoint_m=_owned(np.where(has, np.minimum(root, length - root), np.nan)),
            fresnel_halfwidth_m=_owned(np.where(has, width, np.nan)))
        del a, b
    return result


def _digest_arrays(value, digest):
    if isinstance(value, np.ndarray):
        digest.update(value.dtype.str.encode("ascii"))
        digest.update(str(value.shape).encode("ascii"))
        if value.size:
            digest.update(memoryview(value).cast("B"))
    elif isinstance(value, dict):
        for key in sorted(value):
            digest.update(str(key).encode("utf-8"))
            _digest_arrays(value[key], digest)
    elif isinstance(value, tuple):
        for item in value:
            _digest_arrays(item, digest)
    elif isinstance(value, (str, int, float, bool, np.generic)):
        digest.update(repr(value).encode("utf-8"))


@dataclass
class PreparedGeometry:
    packet: object
    targets: tuple
    edge_panels: tuple
    node_counts: tuple
    edge_diagnostics: dict
    min_delay: float
    max_delay: float
    auxiliary_factor: int
    metadata: dict

    def drop_node_cache(self, handle):
        selected = {t.id: t for t in self.packet.scene.targets}
        released = 0
        targets = []
        for index, item in enumerate(self.targets):
            if "surface" in item:
                released += _array_bytes(item)
                item = dict(target=selected[self.packet.target_ids[index]], lazy=True)
            targets.append(item)
        if released:
            self.targets = tuple(targets)
            handle._release_prepared(released)
        return bool(released)

    def iter_chunks(self, target_index, kind, max_nodes):
        if kind not in ("surface", "edge"):
            raise ValueError("Node kind must be surface or edge")
        item = self.targets[target_index]
        panel = self.packet.policy.triangle_order**2 if kind == "surface" else self.packet.policy.edge_order
        step = int(max_nodes) // panel * panel
        if step < panel:
            raise MemoryError("A node block must contain one complete quadrature panel")
        if self.packet.policy.integration_chunk_size:
            from ._layered_facet_v2_streaming import edge_chunks
            from ._layered_facet_v2_cpp_nodes import streamed_surface_chunks
            policy = replace(self.packet.policy, integration_chunk_size=min(int(max_nodes), self.packet.policy.integration_chunk_size))
            if kind == "surface":
                for points, normals, weights, patch in streamed_surface_chunks(item["target"], policy):
                    yield dict(points=_owned(points), normals=_owned(normals), weights=_owned(weights),
                               patch_ids=_owned(np.full(len(weights), patch), np.int64))
            else:
                for points, weights, edge_ids in edge_chunks(item["target"], self.edge_panels[target_index], policy):
                    yield dict(points=_owned(points), weights=_owned(weights), edge_ids=_owned(edge_ids, np.int64))
            return
        if item.get("lazy"):
            from ._layered_facet_v2_cpp_nodes import cached_surface_chunks, pack_chunks
            from ._layered_facet_v2_streaming import edge_chunks
            if kind == "surface":
                yield from cached_surface_chunks(item["target"], self.packet.policy, step)
            else:
                policy = replace(self.packet.policy, integration_chunk_size=int(max_nodes), temporal_spreading_order=0)
                chunks = (dict(points=p, weights=w, edge_ids=i) for p, w, i in edge_chunks(item["target"], self.edge_panels[target_index], policy))
                yield from pack_chunks(chunks, step)
            return
        values = item[kind]
        for start in range(0, len(values["weights"]), step):
            yield {key: array[start:start + step] for key, array in values.items()}

    def summary(self):
        digest = hashlib.sha256()
        _digest_arrays(self.packet.geometry, digest)
        _digest_arrays(self.edge_diagnostics, digest)
        for target in range(len(self.targets)):
            for kind in self.packet.node_kinds:
                capacity = max(self.packet.policy.triangle_order**2, self.packet.policy.edge_order)
                for chunk in self.iter_chunks(target, kind, capacity):
                    _digest_arrays(chunk, digest)
        return dict(schema=1, node_counts=self.node_counts, edge_panels=self.edge_panels,
                    geometry_sha256=digest.hexdigest(), min_delay=self.min_delay, max_delay=self.max_delay,
                    auxiliary_factor=self.auxiliary_factor,
                    host_prepared_bytes=_array_bytes(self.targets) + _array_bytes(self.edge_diagnostics))


def prepare_geometry(packet, handle):
    if packet.policy.integration_chunk_size:
        return _prepare_streamed(packet, handle)
    selected = {target.id: target for target in packet.scene.targets if target.id in packet.target_ids}
    targets, panels, counts, routes_by_target = [], [], [], []
    for index, label in enumerate(packet.target_ids):
        target = selected[label]
        routes = sorted({int(row[side]) for row in packet.geometry["paths"] if row[1] == index for side in (0, 2)})
        edge_panels = () if packet.surface_only else _edge_partition(packet, handle, target, routes)
        ns = len(target.triangles) * 4**packet.policy.triangle_subdivisions * packet.policy.triangle_order**2
        ns *= 2 if target.topology == "screen" else 1
        ne = sum(edge_panels) * packet.policy.edge_order
        generation_peak = ns*224 + ne*160 + packet.geometry_scratch_bytes
        if handle._can_reserve(max(generation_peak, 4*(ns*64+ne*40))):
            with _temporary(handle, generation_peak):
                points, normals, weights = surface_rule(target, packet.policy)
                ep, ew, ei = (np.empty((0, 3)), np.empty(0), np.empty(0, dtype=np.int64)) if packet.surface_only else edge_nodes(target, edge_panels, packet.policy.edge_order)
                surface = dict(points=_owned(points), normals=_owned(normals), weights=_owned(weights),
                               patch_ids=_owned(np.full(len(weights), -1), np.int64))
                edge = dict(points=_owned(ep), weights=_owned(ew), edge_ids=_owned(ei, np.int64))
                del points, normals, weights, ep, ew, ei
            handle._retain_prepared(_array_bytes(surface) + _array_bytes(edge))
            targets.append(dict(surface=surface, edge=edge))
        else:
            targets.append(dict(target=target, lazy=True))
        panels.append(edge_panels)
        counts.append((ns, ne))
        routes_by_target.append(routes)
    auxiliary = 2**int(np.ceil(np.log2(max(2., float(packet.frequencies.max()) / (.08 * packet.record.fs)))))
    prepared = PreparedGeometry(packet, tuple(targets), tuple(panels), tuple(counts), {}, 0., 0., auxiliary, {})
    flat = packet.geometry["aperture_points"].reshape(-1, 3)
    ranges = {}
    for target, routes in enumerate(routes_by_target):
        for kind in packet.node_kinds:
            for route in routes:
                lo, hi = np.inf, 0.
                panel_nodes = max(packet.policy.triangle_order**2, packet.policy.edge_order)
                capacity = min(max(512, panel_nodes), handle._probe_node_limit(len(flat), route))
                with _temporary(handle, capacity*512 + packet.geometry_scratch_bytes):
                    for chunk in prepared.iter_chunks(target, kind, capacity):
                        rays = _valid_probe(handle, flat, chunk["points"], route)
                        lo = min(lo, float(rays["tau"].min()))
                        hi = max(hi, float(rays["tau"].max()))
                        del rays
                ranges[target, kind, route] = (lo, hi)
    minimum, maximum = np.inf, 0.
    for path, (tx, target, rx) in zip(packet.scene.paths, packet.geometry["paths"]):
        if target < 0:
            for first in range(0, len(flat), 32):
                sources = flat[first:first + 32]
                capacity = handle._probe_node_limit(len(sources), int(tx))
                for offset in range(0, len(flat), capacity):
                    rays = _valid_probe(handle, sources, flat[offset:offset+capacity], tx)
                    minimum = min(minimum, float(rays["tau"].min()))
                    maximum = max(maximum, float(rays["tau"].max()))
                    del rays
        else:
            for kind in packet.node_kinds:
                a, b = ranges[target, kind, tx], ranges[target, kind, rx]
                minimum = min(minimum, a[0] + b[0])
                maximum = max(maximum, a[1] + b[1])
    record = packet.record
    if record.t0 > minimum + 1e-12 or record.t0 + record.nfft / record.fs <= maximum + 2 * record.pulse_center:
        raise ValueError("record truncates V2 propagation or pulse support")
    prepared.min_delay, prepared.max_delay = minimum, maximum
    for path, (tx, target, rx) in zip(packet.scene.paths, packet.geometry["paths"]):
        if target >= 0 and not packet.surface_only:
            physical = selected[packet.target_ids[target]]
            edge_count = len(packet.geometry["targets"][target]["edge_ends"])
            ne = len(packet.scene.ports.centers)
            with _temporary(handle, ne*ne*(edge_count*25+2048) + packet.geometry_scratch_bytes):
                diagnostics = _diagnostics(packet, handle, physical, tx, rx)
            handle._retain_prepared(_array_bytes(diagnostics))
            prepared.edge_diagnostics[path.id] = diagnostics
    prepared.metadata = _metadata(packet, prepared)
    return prepared


def _metadata(packet, prepared):
    record = packet.record
    return dict(model="layered_facet_ka_fringe_v2", backend="cuda_cpp", units="kg/m^4",
        source_convention="scalar_green_unit_source", green_source="div(rho^-1 grad G)+omega^2/(rho*c^2)G=-delta",
        time_convention="exp(-i*omega*t); numpy spectra conjugate propagation",
        path_ids=packet.scene.path_ids, mechanism_labels=packet.mechanism_labels,
        executed_mechanisms=packet.mechanism_labels, visibility_algorithm=packet.visibility_algorithm,
        mechanism_status={label: "executed" if label in packet.mechanism_labels else
                          "unsupported_in_scene" if packet.occlusion_scope == "scene" else "not_requested"
                          for label in ("background", "surface", "fringe")},
        occlusion_scope=packet.occlusion_scope, visibility_identity=packet.visibility_identity,
        scene_contact_tolerance_m=packet.scene_contact_tolerance,
        surface_operator="reciprocal_S_additive_leg_masks",
        pulse_center=record.pulse_center, max_delay=prepared.max_delay, transform_nfft=packet.transform_nfft,
        record_samples=record.nfft, frequency_spacing_hz=record.fs / packet.transform_nfft,
        spectral_threshold=packet.policy.spectral_threshold, auxiliary_sampling_factor=prepared.auxiliary_factor,
        temporal_spreading_order=packet.policy.temporal_spreading_order,
        edge_panels=dict(zip(packet.target_ids, prepared.edge_panels)), background_unoccluded=True,
        approximation="local first-order KA plus matched scalar edge; finite ends and layered substitution approximate; no vertex or intertarget coupling",
        edge_diagnostic_definition="center ports; nine layered-delay probes with linearly interpolated root/Hessian; Fresnel phase increment pi; NaN means no stationary point")


def _prepare_streamed(packet, handle):
    from ._layered_facet_v2_cpp_nodes import surface_count
    ports = packet.scene.ports
    signs = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
    corners = _owned(ports.centers[:, None]
        + ports.widths[:, None, None] * signs[None, :, :1] * ports.u[:, None] / 2
        + ports.heights[:, None, None] * signs[None, :, 1:] * ports.v[:, None] / 2)
    selected = {target.id: target for target in packet.scene.targets if target.id in packet.target_ids}
    targets, counts, panels = [], [], []
    minimum, maximum, ambiguous = np.inf, 0., 0
    for index, label in enumerate(packet.target_ids):
        target = selected[label]
        bounds = handle._support_bounds(index, corners)
        if not bounds["outside"]:
            raise ValueError("Streamed point ports must lie outside closed convex targets")
        minimum = min(minimum, bounds["min_delay"])
        maximum = max(maximum, bounds["max_delay"])
        ambiguous += bounds["ambiguous_patch_signs"]
        route = int(next(row[0] for row in packet.geometry["paths"] if row[1] == index))
        edge_panels = () if packet.surface_only else _edge_partition(packet, handle, target, [route])
        targets.append(dict(target=target))
        with _temporary(handle, packet.geometry_scratch_bytes):
            surface_nodes = surface_count(target, packet.policy)
        counts.append((surface_nodes, sum(edge_panels) * packet.policy.edge_order))
        panels.append(edge_panels)
    record = packet.record
    if record.t0 > minimum + 1e-12 or record.t0 + record.nfft / record.fs <= maximum + 2 * record.pulse_center:
        raise ValueError("record truncates streamed V2 propagation or pulse support")
    prepared = PreparedGeometry(packet, tuple(targets), tuple(panels), tuple(counts), {}, minimum, maximum, 1, {})
    prepared.metadata = _metadata(packet, prepared)
    prepared.metadata.update(integration_backend="streamed direct", integration_chunk_size=packet.policy.integration_chunk_size,
                             surface_max_edge=packet.policy.surface_max_edge, node_counts=dict(zip(packet.target_ids, counts)),
                             visibility_method="convex halfspaces or planar screen segments", illumination_roundoff_factor=32,
                             ambiguous_aperture_patch_signs=ambiguous)
    prepared.metadata.pop("edge_diagnostic_definition")
    return prepared
