"""Explicit CUDA C++ Facet V2 entry point with owned single-precision outputs."""
from dataclasses import dataclass
import hashlib
import threading
from time import perf_counter
import numpy as np
from ._layered_facet_v2_cpp_inputs import execution_controls, snapshot_inputs


def _load_v2_native():
    from ._sim_cpp_loader import load_native
    native = load_native()
    if (getattr(native, "layered_v2_schema_version", None) != 1
            or getattr(native, "layered_v2_visibility_version", None) != 1
            or not callable(getattr(native, "create_layered_v2_plan", None))):
        raise RuntimeError("Native extension lacks Facet V2 support; rebuild with tools/build_cuda_cpp.py and CUDA 11.5")
    return native


def _configure_workspace(handle, prepared, transmit, frequencies, outputs):
    try:
        handle.configure_workspace(transmit, frequencies, outputs)
    except _load_v2_native()._V2BudgetError:
        if not prepared.drop_node_cache(handle):
            raise
        handle.configure_workspace(transmit, frequencies, outputs)
    blocks = dict(handle.stats())["effective_blocks"]
    policy = prepared.packet.policy
    capacity = policy.integration_chunk_size or max(512, policy.triangle_order**2, policy.edge_order)
    largest = max((max(c) for c in prepared.node_counts), default=max(policy.triangle_order**2, policy.edge_order))
    if blocks["tx"] < transmit or blocks["frequency"] < frequencies or blocks["nodes"] < min(capacity, largest):
        if prepared.drop_node_cache(handle):
            handle.configure_workspace(transmit, frequencies, outputs)


@dataclass(frozen=True)
class CudaFiringV2:
    tx: int
    time: np.ndarray
    rf: np.ndarray
    spectrum: np.ndarray | None
    component_rf: np.ndarray | None
    mechanism_rf: np.ndarray | None
    metadata: dict


class V2CudaPlan:
    def __init__(self, packet, prepared, handle, precision="mixed", device=0):
        self._packet, self._prepared, self._handle = packet, prepared, handle
        self._precision, self._device = precision, device
        self._execution_identity = hashlib.sha256(f"{packet.visibility_identity}.{precision}.{device}".encode("ascii")).hexdigest()
        self._host_times = dict(prepare_seconds=0., response_seconds=0., fmc_seconds=0.)
        self._workload = dict(scene_target_count=len(packet.scene.targets), scattering_target_count=len(packet.target_ids),
            occluder_target_ids=tuple(t.id for t in packet.scene.targets) if packet.occlusion_scope == "scene" else packet.target_ids,
            occluder_triangle_counts={t.id: len(t.triangles) for t in packet.scene.targets
                                     if packet.occlusion_scope == "scene" or t.id in packet.target_ids},
            scattering_target_ids=packet.target_ids,
            occluder_facets=len(packet.geometry["occluder_triangles"]) if packet.occlusion_scope == "scene" else
                            sum(len(t["triangles"]) for t in packet.geometry["targets"]),
            integration_nodes=sum(a+b for a, b in prepared.node_counts),
            surface_nodes=sum(a for a, _ in prepared.node_counts))
        self.closed = False
        self._execution_lock = threading.Lock()

    def _require_open(self):
        if self.closed:
            raise RuntimeError("Facet V2 CUDA plan is closed")

    @property
    def active(self):
        self._require_open()
        return self._packet.active

    @property
    def metadata(self):
        self._require_open()
        stats = self.stats()
        spreading = self._packet.policy.temporal_spreading_order and all(layer.attenuation == 0 for layer in self._packet.scene.medium.layers)
        return dict(self._prepared.metadata, backend="cuda_cpp", precision=self._precision,
                    execution_identity=self._execution_identity,
                    visibility=stats["visibility"], workload=stats["workload"],
                    device=self._device, estimated_workspace_bytes=stats["workspace_peak_bytes"],
                    precision_map=stats["precision_map"],
                    temporal_backend="lossless high-order periodic delay spreading" if spreading else "direct frequency sum")

    def _accumulate(self):
        from ._layered_facet_v2_cpp_prepare import _digest_arrays
        size = self.stats()["effective_blocks"]["nodes"]
        for target in range(len(self._prepared.targets)):
            for kind in self._packet.node_kinds:
                for chunk in self._prepared.iter_chunks(target, kind, size):
                    digest = hashlib.sha256()
                    _digest_arrays(chunk, digest)
                    chunk["_cache_key"] = f"{self._execution_identity}.{target}.{kind}.{digest.hexdigest()}"
                    self._handle.accumulate_chunk(target, kind, chunk)

    def response_block(self, frequencies, tx_indices):
        started = perf_counter()
        result = self._response_block(frequencies, tx_indices)
        self._host_times["response_seconds"] += perf_counter()-started
        return result

    def _response_block(self, frequencies, tx_indices):
        if not self._execution_lock.acquire(blocking=False):
            raise RuntimeError("Facet V2 CUDA plan is not reentrant")
        started = False
        try:
            self._require_open()
            f = np.asarray(frequencies, dtype=np.float64)
            batch = tuple(tx_indices)
            policy = self._packet.policy
            if (f.ndim != 1 or not len(f) or len(f) > policy.frequency_block
                    or not np.isfinite(f).all() or np.any(f < 0) or np.any(f > self._packet.frequencies.max())):
                raise ValueError("Frequencies exceed prepared block or refined edge band")
            if (not batch or len(batch) > policy.tx_block or len(set(batch)) != len(batch)
                    or any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
                           or not 0 <= i < len(self._packet.scene.ports.centers) for i in batch)):
                raise ValueError("TX indices exceed prepared bounded block")
            _configure_workspace(self._handle, self._prepared, len(batch), len(f), -1)
            blocks = self.stats()["effective_blocks"]
            split = blocks["tx"] < len(batch) or blocks["frequency"] < len(f)
            result = np.empty((len(self._packet.mechanism_labels), len(self._packet.scene.paths), len(batch), len(self._packet.scene.ports.centers), len(f)),
                              dtype=np.complex64) if split else None
            for first in range(0, len(batch), blocks["tx"]):
                tx = np.asarray(batch[first:first + blocks["tx"]], dtype=np.int64)
                for offset in range(0, len(f), blocks["frequency"]):
                    frequencies = np.ascontiguousarray(f[offset:offset + blocks["frequency"]])
                    self._handle.begin_spectral(frequencies, tx)
                    started = True
                    self._accumulate()
                    tile = self._handle.end_spectral()
                    if self._packet.surface_only:
                        tile = tile[1:2].copy()
                    if not split:
                        return tile
                    result[:, :, first:first + len(tx), :, offset:offset + len(frequencies)] = tile
                    del tile
            return result
        finally:
            try:
                if started:
                    self._handle.abort_execution()
            finally:
                self._execution_lock.release()

    def iter_fmc(self, tx_indices, return_components=False, return_mechanisms=False, *, return_spectrum=False):
        firings = self._iter_fmc(tx_indices, return_components, return_mechanisms, return_spectrum=return_spectrum)
        while True:
            started = perf_counter()
            try:
                firing = next(firings)
            except StopIteration:
                return
            self._host_times["fmc_seconds"] += perf_counter()-started
            yield firing

    def _iter_fmc(self, tx_indices, return_components=False, return_mechanisms=False, *, return_spectrum=False):
        indices = tuple(tx_indices)
        if any(not isinstance(flag, (bool, np.bool_)) for flag in (return_spectrum, return_components, return_mechanisms)):
            raise TypeError("FMC output switches must be boolean")
        outputs = int(return_spectrum) + 2*int(return_components) + 4*int(return_mechanisms)
        first = 0
        while first == 0 or first < len(indices):
            if not self._execution_lock.acquire(blocking=False):
                raise RuntimeError("Facet V2 CUDA plan is not reentrant")
            started = False
            try:
                self._require_open()
                packet = self._packet
                if (not indices or len(set(indices)) != len(indices)
                        or any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
                               or not 0 <= i < len(packet.scene.ports.centers) for i in indices)):
                    raise ValueError("TX indices must be unique valid integers")
                _configure_workspace(self._handle, self._prepared, min(len(indices)-first, packet.policy.tx_block),
                                     min(len(packet.active), packet.policy.frequency_block), outputs)
                blocks = self.stats()["effective_blocks"]
                batch = indices[first:first + blocks["tx"]]
                tx = np.asarray(batch, dtype=np.int64)
                self._handle.begin_fmc(tx, outputs)
                started = True
                spreading = packet.policy.temporal_spreading_order and all(layer.attenuation == 0 for layer in packet.scene.medium.layers)
                if spreading:
                    self._accumulate()
                    self._handle.finish_spreading()
                else:
                    for offset in range(0, len(packet.active), blocks["frequency"]):
                        frequencies = packet.frequencies[offset:offset + blocks["frequency"]]
                        self._handle.begin_spectral(frequencies, tx)
                        self._accumulate()
                        self._handle.store_fmc_block(offset)
                result = self._handle.end_fmc()
                metadata = self.metadata
                firings = [self._firing(result, i, int(transmit), metadata) for i, transmit in enumerate(batch)]
                first += len(batch)
            finally:
                try:
                    if started:
                        self._handle.abort_fmc()
                finally:
                    self._execution_lock.release()
            yield from firings

    def _firing(self, result, index, tx, base_metadata):
        counts = result["leg_counts"]
        names = ("valid_ray_count", "unsupported_ray_count", "occluded_ray_count",
                 "backfacing_trace_count", "illuminated_trace_count")
        paths = {}
        for j, path in enumerate(self._packet.scene.paths):
            source, target, receive = self._packet.geometry["paths"][j]
            row = {}
            if target >= 0 and counts:
                for kind in self._packet.node_kinds:
                    a, b = (counts[f"counts.{target}.{route}.{kind}"] for route in (source, receive))
                    row[kind] = dict(zip(names, (int(value) for value in a[tx] + b.sum(axis=0))))
            norms = result["mechanism_norms"]
            values = None if norms is None else norms[index, :, j]
            row["mechanism_rf_l2"] = None if values is None else (values[1:2] if self._packet.surface_only else values).tolist()
            paths[path.id] = row
        error = result["relative_error"]
        metadata = dict(base_metadata, path_diagnostics=paths,
                        component_sum_relative_error=None if error is None else float(error[index]))
        def selected(name):
            if result[name] is None:
                return None
            value = result[name][index]
            return value[1:2].copy() if name == "mechanism_rf" and self._packet.surface_only else value
        return CudaFiringV2(tx, self._packet.time.copy(), result["rf"][index], selected("spectrum"),
                            selected("component_rf"), selected("mechanism_rf"), metadata)

    def stats(self):
        result = dict(self._handle.stats())
        visibility = result["visibility"]
        result.update(execution_identity=self._execution_identity, workload=dict(self._workload),
                      timings=dict(self._host_times, rf_synthesis_seconds=visibility["rf_synthesis_seconds"]))
        return result

    def close(self):
        if not self.closed:
            if not self._execution_lock.acquire(blocking=False):
                raise RuntimeError("Facet V2 CUDA plan is not reentrant")
            try:
                self._handle.close()
                self._packet = self._prepared = None
                self.closed = True
            finally:
                self._execution_lock.release()

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def prepare_layered_facet_v2_cuda_cpp(scene, record, policy=None, *, precision="mixed", device=0,
                                    visibility_algorithm="auto", occlusion_scope="target",
                                    mechanisms=None, visibility_diagnostics=False):
    started = perf_counter()
    precision, device = execution_controls(precision, device)
    packet = snapshot_inputs(scene, record, policy, visibility_algorithm=visibility_algorithm,
                             occlusion_scope=occlusion_scope, mechanisms=mechanisms,
                             visibility_diagnostics=visibility_diagnostics)
    native = _load_v2_native()
    handle = native.create_layered_v2_plan(packet.native_geometry(), packet.native_controls(precision=precision, device=device))
    try:
        from ._layered_facet_v2_cpp_prepare import prepare_geometry, _temporary
        prepared = prepare_geometry(packet, handle)
        panel = max(packet.policy.triangle_order**2, packet.policy.edge_order)
        with _temporary(handle, packet.geometry_scratch_bytes + panel*512):
            summary = prepared.summary()
        handle.install_preparation(summary)
        _configure_workspace(handle, prepared, min(packet.policy.tx_block, len(packet.scene.ports.centers)),
                             min(packet.policy.frequency_block, len(packet.active)), -1)
        plan = V2CudaPlan(packet, prepared, handle, precision, device)
        plan._host_times["prepare_seconds"] = perf_counter()-started
        return plan
    except BaseException:
        handle.close()
        raise


def estimate_layered_v2_cuda_cpp_workspace(scene, record, policy=None, *, precision="mixed", device=0,
                                         visibility_algorithm="auto", occlusion_scope="target",
                                         mechanisms=None, visibility_diagnostics=False):
    with prepare_layered_facet_v2_cuda_cpp(scene, record, policy, precision=precision, device=device,
            visibility_algorithm=visibility_algorithm, occlusion_scope=occlusion_scope,
            mechanisms=mechanisms, visibility_diagnostics=visibility_diagnostics) as plan:
        packet = plan._packet
        _configure_workspace(plan._handle, plan._prepared, min(packet.policy.tx_block, len(packet.scene.ports.centers)),
                             min(packet.policy.frequency_block, len(packet.active)), 0)
        return int(plan.stats()["planned_workspace_bytes"])
