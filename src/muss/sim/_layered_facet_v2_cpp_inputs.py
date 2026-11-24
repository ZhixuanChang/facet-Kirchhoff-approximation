"""Owned geometry and acquisition packets; no numerical propagation is done here."""
from dataclasses import asdict, dataclass, replace
import operator
import numpy as np
from .layered_facet_v2 import BoundaryScene, Record, V2Policy, compile_boundary
from ._layered_facet_integral import aperture_rule


def _owned(value, dtype=np.float64):
    array = np.ascontiguousarray(value, dtype=dtype)
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _containers(value):
    if isinstance(value, dict):
        return {key: _containers(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_containers(item) for item in value)
    return value


def _array_bytes(value):
    if isinstance(value, np.ndarray):
        return value.nbytes
    if isinstance(value, dict):
        return sum(_array_bytes(item) for item in value.values())
    if isinstance(value, tuple):
        return sum(_array_bytes(item) for item in value)
    return 0


def execution_controls(precision, device):
    if precision not in ("mixed", "fp32_execution"):
        raise ValueError("Precision must be mixed or fp32_execution")
    if isinstance(device, (bool, np.bool_)):
        raise TypeError("Device must be an integer, not a boolean")
    try:
        device = operator.index(device)
    except TypeError as error:
        raise TypeError("Device must be an integer") from error
    if device < 0 or device > np.iinfo(np.int32).max:
        raise ValueError("Device index is out of range")
    return precision, device


@dataclass(frozen=True)
class InputPacket:
    scene: BoundaryScene
    record: Record
    policy: V2Policy
    geometry: dict
    target_ids: tuple
    routes: tuple
    active: np.ndarray
    frequencies: np.ndarray
    pulse: np.ndarray
    time: np.ndarray
    full_frequencies: np.ndarray
    host_snapshot_bytes: int
    snapshot_peak_bytes: int
    geometry_scratch_bytes: int
    host_bookkeeping_bytes: int
    visibility_algorithm: str = "auto"
    occlusion_scope: str = "target"
    surface_only: bool = False
    visibility_diagnostics: bool = False
    visibility_identity: str = ""
    scene_contact_tolerance: float = 0.
    scene_validation_workspace_bytes: int = 0

    @property
    def mechanism_labels(self):
        return ("surface",) if self.surface_only else ("background", "surface", "fringe")

    @property
    def node_kinds(self):
        return ("surface",) if self.surface_only else ("surface", "edge")

    @property
    def transform_nfft(self):
        return self.record.nfft * self.policy.frequency_oversample

    def native_geometry(self):
        return _containers(self.geometry)

    def native_controls(self, *, precision, device):
        precision, device = execution_controls(precision, device)
        limit = np.iinfo(np.intp).max
        budget = float(self.policy.workspace_mb)
        workspace_bytes = limit if budget >= limit / 1024**2 else int(budget * 1024**2)
        return dict(precision=precision, device=device, policy=asdict(self.policy),
                    visibility_algorithm=self.visibility_algorithm, occlusion_scope=self.occlusion_scope,
                    surface_only=self.surface_only, visibility_diagnostics=self.visibility_diagnostics,
                    fs=self.record.fs, fc=self.record.fc, t0=self.record.t0,
                    samples=self.record.nfft, transform_nfft=self.transform_nfft,
                    pulse_center=self.record.pulse_center,
                    workspace_bytes=workspace_bytes,
                    host_snapshot_bytes=self.host_snapshot_bytes,
                    snapshot_peak_bytes=self.snapshot_peak_bytes, geometry_scratch_bytes=self.geometry_scratch_bytes,
                    host_bookkeeping_bytes=self.host_bookkeeping_bytes,
                    active_indices=self.active, frequencies=self.frequencies, pulse=self.pulse)


def snapshot_inputs(scene, record, policy=None, *, visibility_algorithm="auto", occlusion_scope="target",
                    mechanisms=None, visibility_diagnostics=False):
    from ._layered_facet_v2_cpp_visibility import (
        visibility_controls, validate_scene_visibility, visibility_identity, scene_validation_scratch_bytes,
    )
    algorithm, scope, surface_only, diagnostics = visibility_controls(
        visibility_algorithm, occlusion_scope, mechanisms, visibility_diagnostics)
    if not isinstance(scene, BoundaryScene) or not isinstance(record, Record):
        raise ValueError("Expected BoundaryScene and Record descriptors")
    policy = V2Policy() if policy is None else policy
    if not isinstance(policy, V2Policy):
        raise ValueError("Expected V2Policy")
    transform = record.nfft * policy.frequency_oversample
    if transform > np.iinfo(np.int32).max:
        raise OverflowError("FFT length exceeds the native cuFFT integer range")
    if transform * 80 > float(policy.workspace_mb)*1024**2:
        raise MemoryError("Workspace is insufficient for acquisition preparation")
    validation_peak = scene_validation_scratch_bytes(scene) if scope == "scene" else 0
    if validation_peak > float(policy.workspace_mb)*1024**2:
        raise MemoryError("Workspace is insufficient for scene validation scratch")
    contact_tolerance = validate_scene_visibility(scene, policy) if scope == "scene" else 0.
    if policy.integration_chunk_size:
        if scene.medium.interfaces or any(path.split()[0] or path.split()[2] or path.split()[1] is None for path in scene.paths):
            raise ValueError("Streamed integration supports homogeneous direct target paths")
    layer_ids = {layer.id: index for index, layer in enumerate(scene.medium.layers)}
    interface_ids = {boundary.id: index for index, boundary in enumerate(scene.medium.interfaces)}
    source_layer = scene.medium.layer_at(scene.ports.centers[0])
    selected = {path.split()[1] for path in scene.paths}
    targets = tuple(target for target in scene.targets if target.id in selected)
    target_ids = tuple(target.id for target in targets)
    routes, route_packets = [], []
    def route_index(events):
        events = tuple(events)
        if events not in routes:
            routes.append(events)
            current = source_layer
            layers = [layer_ids[current]]
            encoded = []
            for event in events:
                boundary = scene.medium.boundary(event.ref)
                encoded.append((0 if event.kind == "transmit" else 1, interface_ids[event.ref]))
                if event.kind == "transmit":
                    current = boundary.below if current == boundary.above else boundary.above
                layers.append(layer_ids[current])
            route_packets.append(dict(events=_owned(np.asarray(encoded).reshape(-1, 2), np.int32),
                                      layers=_owned(layers, np.int32)))
        return routes.index(events)
    paths = []
    for path in scene.paths:
        tx, target, rx = path.split()
        paths.append((route_index(tx), -1 if target is None else target_ids.index(target),
                      -1 if target is None else route_index(tuple(reversed(rx)))))
    target_packets = []
    snapshot_peak = max(transform * 80, validation_peak)
    def preflight_snapshot(extra):
        nonlocal snapshot_peak
        snapshot_peak = max(snapshot_peak, _array_bytes(tuple(target_packets)) + int(extra))
        if snapshot_peak > float(policy.workspace_mb)*1024**2:
            raise MemoryError("Workspace is insufficient for input snapshot preparation")
    for target in targets:
        preflight_snapshot(len(target.triangles)*2048)
        boundary = compile_boundary(target)
        edges = boundary.edges
        target_packets.append(dict(layer=layer_ids[target.layer], material=int(target.material == "rigid"),
            topology=int(target.topology == "closed_convex"), triangles=_owned(target.triangles),
            trace_triangles=_owned(boundary.triangles), normals=_owned(boundary.normals),
            patch_normals=_owned(boundary.patch_normals), patch_offsets=_owned(boundary.patch_offsets),
            patch_ids=_owned(boundary.patch_ids, np.int32), source_facet_ids=_owned(boundary.source_facet_ids, np.int32),
            edge_vertices=_owned(edges.vertices), edge_ends=_owned(edges.ends, np.int32),
            edge_adjacent=_owned(edges.adjacent, np.int32), edge_sector=_owned(edges.sector),
            edge_tangent=_owned(edges.tangent), edge_basis=_owned(edges.basis)))
    boundary = edges = None
    preflight_snapshot(len(scene.ports.centers)*int(np.prod(policy.aperture_order))*128)
    aperture_points, aperture_weights = aperture_rule(scene.ports, policy.aperture_order)
    geometry = dict(schema=1, layers=_owned([[layer.c, layer.rho, layer.attenuation] for layer in scene.medium.layers]),
                    interface_offsets=_owned([boundary.offset for boundary in scene.medium.interfaces]),
                    interface_links=_owned(np.asarray([(layer_ids.get(b.above, -1), layer_ids.get(b.below, -1),
                       {"fluid": 0, "soft": 1, "rigid": 2}[b.kind]) for b in scene.medium.interfaces]).reshape(-1, 3), np.int32),
                    normal=_owned(scene.medium.normal), origin=_owned(scene.medium.origin),
                    port_centers=_owned(scene.ports.centers), aperture_points=_owned(aperture_points),
                    aperture_weights=_owned(aperture_weights), routes=tuple(route_packets),
                    paths=_owned(paths, np.int32), targets=tuple(target_packets))
    if scope == "scene":
        occluder_bytes = sum(t.triangles.nbytes for t in scene.targets)
        preflight_snapshot(_array_bytes(geometry) + 2*occluder_bytes)
        geometry["occluder_triangles"] = _owned(np.concatenate([t.triangles for t in scene.targets]))
    del aperture_points, aperture_weights
    snapshot_peak = max(snapshot_peak, _array_bytes(geometry) + transform*80)
    if snapshot_peak > float(policy.workspace_mb)*1024**2:
        raise MemoryError("Workspace is insufficient for acquisition preparation overlap")
    internal = replace(record, nfft=transform)
    full_frequencies = _owned(internal.frequencies)
    full_pulse = internal.pulse_spectrum()
    active = _owned(np.flatnonzero(abs(full_pulse) >= policy.spectral_threshold), np.int64)
    if not active.size:
        raise ValueError("No active frequencies in the prepared record")
    frequencies, pulse, time = _owned(full_frequencies[active]), _owned(full_pulse[active], np.complex128), _owned(record.time)
    retained = _array_bytes(geometry) + sum(a.nbytes for a in (active, frequencies, pulse, time, full_frequencies))
    # Conservative ownership reservations for array headers, dictionaries, and
    # prepared diagnostic containers; interpreter/runtime state is shared.
    diagnostic_edges = sum(len(target_packets[t]["edge_ends"]) for _, t, _ in paths if t >= 0)
    bookkeeping = 4096 + len(targets)*16384 + len(routes)*4096 + len(paths)*1024 + diagnostic_edges*2048
    retained += bookkeeping
    snapshot_peak = max(snapshot_peak, retained)
    if retained > float(policy.workspace_mb)*1024**2:
        raise MemoryError("Workspace is insufficient for owned input geometry")
    identity = visibility_identity(geometry, algorithm, scope, surface_only, diagnostics, policy,
                                   (tuple(t.id for t in scene.targets), scene.path_ids, asdict(record)))
    return InputPacket(scene, record, policy, geometry, target_ids, tuple(routes), active,
                       frequencies, pulse, time, full_frequencies, retained, snapshot_peak,
                       max((len(t.triangles)*2048 + policy.triangle_order**2*256 + policy.triangle_subdivisions*384 for t in targets), default=0),
                       bookkeeping, algorithm, scope, surface_only, diagnostics, identity, contact_tolerance, validation_peak)
