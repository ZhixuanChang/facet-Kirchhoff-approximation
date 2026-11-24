"""Bounded CPU preparation and coherent FMC for a relative facet model."""
from dataclasses import dataclass, replace
import time
import numpy as np
from ._layered_facet_scene import positive
from ._layered_facet_rays import trace_leg
from ._layered_facet_integral import triangle_rule, aperture_rule, illumination, build_bvh, structure_visibility


@dataclass(frozen=True)
class Record:
    fs: float
    nfft: int
    fc: float
    bandwidth: float = 60.
    t0: float = 0.

    def __post_init__(self):
        for field in ("fs", "fc", "bandwidth"):
            object.__setattr__(self, field, positive(getattr(self, field), field))
        if not isinstance(self.nfft, int) or isinstance(self.nfft, bool) or self.nfft < 32 or self.nfft % 2:
            raise ValueError("record nfft must be an even integer >=32")
        if self.fs < 4*self.fc or self.bandwidth > 150 or not np.isfinite(self.t0):
            raise ValueError("Invalid record frequency, bandwidth or t0")

    @property
    def sigma_frequency(self):
        return self.fc*self.bandwidth/100/(2*np.sqrt(2*np.log(2)))

    @property
    def pulse_center(self):
        return 6/(2*np.pi*self.sigma_frequency)

    @property
    def frequencies(self):
        return np.fft.rfftfreq(self.nfft, 1/self.fs)

    @property
    def time(self):
        return self.t0+np.arange(self.nfft)/self.fs

    def pulse_spectrum(self):
        f = self.frequencies
        pulse = (np.exp(-.5*((f-self.fc)/self.sigma_frequency)**2)+
                 np.exp(-.5*((f+self.fc)/self.sigma_frequency)**2)).astype(complex)
        # Discrete rFFT of one fixed continuous unit-amplitude Gaussian cosine.
        pulse *= self.fs/(2*self.sigma_frequency*np.sqrt(2*np.pi))
        pulse *= np.exp(-2j*np.pi*f*(self.pulse_center-self.t0))
        pulse[0] = pulse[-1] = 0
        return pulse


@dataclass(frozen=True)
class Policy:
    triangle_order: int = 4
    triangle_subdivisions: int = 0
    aperture_order: tuple = (2, 4)
    frequency_oversample: int = 1
    frequency_block: int = 16
    tx_block: int = 4
    workspace_mb: float = 256.
    min_cos: float = .02
    critical_cos: float = .05
    min_interface_distance: float = .0001
    spectral_threshold: float = 1e-6
    visibility: bool = True

    def __post_init__(self):
        if not isinstance(self.triangle_order, int) or not 1 <= self.triangle_order <= 64:
            raise ValueError("Invalid triangle order")
        if not isinstance(self.triangle_subdivisions, int) or not 0 <= self.triangle_subdivisions <= 6:
            raise ValueError("Invalid triangle subdivisions")
        object.__setattr__(self, "aperture_order", tuple(self.aperture_order))
        if len(self.aperture_order) != 2 or any(not isinstance(x, int) or not 1 <= x <= 64 for x in self.aperture_order):
            raise ValueError("Invalid aperture orders")
        for field in ("frequency_oversample", "frequency_block", "tx_block"):
            if not isinstance(getattr(self, field), int) or getattr(self, field) < 1:
                raise ValueError(f"{field} must be a positive integer")
        positive(self.workspace_mb, "workspace_mb")
        if (not 0 < self.critical_cos < 1 or not np.isfinite(self.min_interface_distance)
                or self.min_interface_distance < 0):
            raise ValueError("Invalid critical or interface-distance policy")
        if not 0 < self.min_cos < 1 or not 0 < self.spectral_threshold < 1:
            raise ValueError("Invalid ray/spectrum support policy")


@dataclass(frozen=True)
class Firing:
    tx: int
    time: np.ndarray
    rf: np.ndarray
    spectrum: np.ndarray
    component_rf: np.ndarray | None
    metadata: dict


@dataclass
class LegCache:
    tau: np.ndarray
    amplitude: np.ndarray
    attenuation: np.ndarray
    aperture_weights: np.ndarray
    diagnostics: dict
    visible_counts: np.ndarray

    def field(self, frequencies):
        phase = (2j*np.pi*self.tau[..., None]-self.attenuation[..., None])*frequencies
        integrand = self.amplitude[..., None]*np.exp(phase)
        return np.einsum("a,eaqf->eqf", self.aperture_weights, integrand, optimize=True)



def _requested_legs(scene):
    requested = set()
    for path in scene.paths:
        tx, target, rx = path.split()
        if target is not None:
            requested.add((target, tuple(tx)))
            requested.add((target, tuple(reversed(rx))))
    return requested


def estimate_layered_workspace(scene, record, policy=None):
    """Bound working arrays before quadrature/FFT; runtime overhead is separate."""
    policy = Policy() if policy is None else policy
    ne, na = len(scene.ports.centers), int(np.prod(policy.aperture_order))
    transform = record.nfft*policy.frequency_oversample
    nfull = transform//2+1
    grid_bytes = nfull*64
    if grid_bytes > policy.workspace_mb*1024**2:
        return int(grid_bytes)
    sigma = record.sigma_frequency
    scale = record.fs/(2*sigma*np.sqrt(2*np.pi))
    tail = sigma*np.sqrt(max(0., 2*np.log(max(1., 2*scale/policy.spectral_threshold))))
    span = min(record.fs/2, record.fc+tail)-max(0., record.fc-tail)
    nf = min(nfull, int(np.ceil(span*transform/record.fs))+4)
    batch = min(policy.tx_block, ne)
    requested = _requested_legs(scene)
    sizes = {t.id: len(t.triangles)*4**policy.triangle_subdivisions*policy.triangle_order**2
             for t in scene.targets if any(t.id == key[0] for key in requested)}
    pairs = sum(ne*na*sizes[target] for target, _ in requested)
    target_scratch = max((ne*na*sizes[target]*((len(events)+1)*192+512)
                          for target, events in requested), default=0)
    max_pairs = max((ne*na*sizes[target] for target, _ in requested), default=0)
    structural = [len(p.events) for p in scene.paths if p.split()[1] is None]
    structure_pairs = batch*na*ne*na
    retained_structure = len(structural)*structure_pairs*40
    structure_scratch = max((structure_pairs*((events+1)*192+512)
                             for events in structural), default=0)
    structure_frequency = structure_pairs*policy.frequency_block*32 if structural else 0
    geometry = sum(sizes.values())*80+sum(len(t.triangles) for t in scene.targets)*256
    return int(grid_bytes+geometry+pairs*48+max(target_scratch, structure_scratch)+
               retained_structure+max_pairs*policy.frequency_block*32+
               structure_frequency+len(scene.paths)*batch*ne*nf*16+
               (len(scene.paths)+3)*ne*transform*16)


@dataclass
class StructureCache:
    tau: np.ndarray
    amplitude: np.ndarray
    attenuation: np.ndarray
    diagnostics: dict

    def green(self, frequencies):
        return self.amplitude[..., None]*np.exp(
            (2j*np.pi*self.tau[..., None]-self.attenuation[..., None])*frequencies)


class LayeredFacetPlan:
    def __init__(self, scene, record, policy):
        started = time.perf_counter()
        self.scene, self.record, self.policy = scene, record, policy
        self.closed = False
        self.estimated_bytes = estimate_layered_workspace(scene, record, policy)
        if self.estimated_bytes > policy.workspace_mb*1024**2:
            raise MemoryError(f"Plan needs approximately {self.estimated_bytes/1024**2:.1f} MiB; increase workspace or reduce numerical blocks")
        self.aperture_points, self.aperture_weights = aperture_rule(scene.ports, policy.aperture_order)
        self.ne, self.na = self.aperture_points.shape[:2]
        self.flat_ports = self.aperture_points.reshape(-1, 3)
        self.transform_nfft = record.nfft*policy.frequency_oversample
        internal_record = replace(record, nfft=self.transform_nfft)
        pulse = internal_record.pulse_spectrum()
        self.active = np.flatnonzero(abs(pulse) >= policy.spectral_threshold)
        self.pulse = pulse[self.active]
        self.frequencies = internal_record.frequencies[self.active]
        self.targets = {}
        self.legs = {}
        requested = _requested_legs(scene)
        selected_targets = {key[0] for key in requested}
        all_triangles = np.concatenate([t.triangles for t in scene.targets]) if scene.targets else np.empty((0, 3, 3))
        tree = build_bvh(all_triangles)
        self._occluders, self._tree = all_triangles, tree
        offset = 0
        for target in scene.targets:
            if target.id not in selected_targets:
                offset += len(target.triangles)
                continue
            points, normals, weights, facets = triangle_rule(
                target.triangles, policy.triangle_order, policy.triangle_subdivisions)
            self.targets[target.id] = (points, normals, weights, facets+offset, target)
            offset += len(target.triangles)
        max_delay, min_delay = 0., np.inf
        for target_id, events in sorted(requested, key=lambda key: (key[0], repr(key[1]))):
            points, normals, weights, facets, target = self.targets[target_id]
            rays = trace_leg(scene.medium, self.flat_ports, points, events, min_cos=policy.min_cos,
                             critical_cos=policy.critical_cos, min_interface_distance=policy.min_interface_distance)
            if not rays.valid.all():
                raise ValueError("unsupported propagation ray: "+str(np.unique(rays.status)))
            light = illumination(rays, normals, all_triangles, tree, facets, policy.visibility)
            shape = (self.ne, self.na, len(points))
            front = (-np.sum(rays.directions_end*normals[None], axis=-1) > 0) & rays.valid
            visible = light > 0
            masks = dict(valid_ray_count=rays.valid, unsupported_ray_count=~rays.valid,
                         backfacing_ray_count=rays.valid & ~front, occluded_ray_count=front & ~visible)
            counts = {name: mask.reshape(shape).sum(axis=(1, 2)).astype(np.int64)
                      for name, mask in masks.items()}
            self.legs[target_id, events] = LegCache(
                rays.tau.reshape(shape), (rays.amplitude*light).reshape(shape),
                rays.attenuation.reshape(shape), self.aperture_weights, counts,
                visible.reshape(shape).sum(axis=1))
            del rays, light, front, visible, masks
        for path in scene.paths:
            tx, target_id, rx = path.split()
            if target_id is not None:
                a = self.legs[target_id, tx].tau
                b = self.legs[target_id, tuple(reversed(rx))].tau
                max_delay = max(max_delay, float(a.max()+b.max()))
                min_delay = min(min_delay, float(a.min()+b.min()))
            else:
                for first in range(0, len(self.flat_ports), 32):
                    rays = trace_leg(scene.medium, self.flat_ports[first:first+32],
                                     self.flat_ports, tx, min_cos=policy.min_cos,
                             critical_cos=policy.critical_cos, min_interface_distance=policy.min_interface_distance)
                    if not rays.valid.all():
                        raise ValueError("unsupported structure ray: "+str(np.unique(rays.status)))
                    max_delay = max(max_delay, float(rays.tau.max()))
                    min_delay = min(min_delay, float(rays.tau.min()))
        # Six-sigma Gaussian support on each side of the pulse center.
        if record.t0 > min_delay+1e-12 or record.t0+record.nfft/record.fs <= max_delay+2*record.pulse_center:
            raise ValueError("record truncates requested propagation or pulse support")
        self.metadata = dict(model="layered_facet_area_v1", units="model_relative",
            area_conversion_si=1., area_conversion_units="m^2/kg",
            green_source="div(rho^-1 grad G)+omega^2/(rho*c^2)G=-delta",
            time_convention="exp(-i*omega*t); numpy spectra conjugate propagation",
            path_ids=scene.path_ids, pulse_center=record.pulse_center,
            estimated_workspace_bytes=self.estimated_bytes,
            max_delay=max_delay, min_cos=policy.min_cos,
            critical_cos=policy.critical_cos, min_interface_distance=policy.min_interface_distance,
            diagnostic_counting="per firing: TX leg plus all RX leg rays for targets; complete aperture pairs for structures",
            transform_nfft=self.transform_nfft, record_samples=record.nfft,
            frequency_spacing_hz=record.fs/self.transform_nfft,
            spectral_threshold=policy.spectral_threshold,
            preparation_seconds=time.perf_counter()-started)

    def __enter__(self):
        if self.closed:
            raise RuntimeError("Plan is closed")
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self.closed = True
        self.legs.clear()

    def iter_fmc(self, tx_indices, return_components=True):
        if self.closed:
            raise RuntimeError("Plan is closed")
        indices = tuple(tx_indices)
        if not indices or any(not isinstance(i, (int, np.integer)) or isinstance(i, bool) or not 0 <= i < self.ne for i in indices):
            raise ValueError("TX indices must be a nonempty valid integer sequence")
        if len(set(indices)) != len(indices):
            raise ValueError("Repeated TX indices are not permitted")
        for start in range(0, len(indices), self.policy.tx_block):
            batch = indices[start:start+self.policy.tx_block]
            spectra = np.zeros((len(self.scene.paths), len(batch), self.ne, len(self.active)), complex)
            structures = {}
            for j, path in enumerate(self.scene.paths):
                events, target, _ = path.split()
                if target is None:
                    sources = self.aperture_points[list(batch)].reshape(-1, 3)
                    rays = trace_leg(self.scene.medium, sources, self.flat_ports,
                                     events, min_cos=self.policy.min_cos,
                                     critical_cos=self.policy.critical_cos,
                                     min_interface_distance=self.policy.min_interface_distance)
                    visible = structure_visibility(rays, self._occluders, self._tree) if self.policy.visibility else rays.valid
                    shape = (len(batch), self.na, self.ne, self.na)
                    counts = dict(valid_ray_count=rays.valid.reshape(shape).sum(axis=(1, 2, 3)),
                        unsupported_ray_count=(~rays.valid).reshape(shape).sum(axis=(1, 2, 3)),
                        backfacing_ray_count=np.zeros(len(batch), dtype=np.int64),
                        occluded_ray_count=(rays.valid & ~visible).reshape(shape).sum(axis=(1, 2, 3)),
                        visible_contribution_pairs=visible.reshape(shape).sum(axis=(1, 2, 3)))
                    structures[j] = StructureCache(rays.tau, np.where(visible, rays.amplitude, 0j),
                                                    rays.attenuation, counts)
                    del rays, visible
            for first in range(0, len(self.active), self.policy.frequency_block):
                last = min(first+self.policy.frequency_block, len(self.active))
                frequencies = self.frequencies[first:last]
                fields = {key: leg.field(frequencies) for key, leg in self.legs.items()}
                for j, path in enumerate(self.scene.paths):
                    tx, target_id, rx = path.split()
                    if target_id is not None:
                        _, _, weights, _, target = self.targets[target_id]
                        a = fields[target_id, tx][list(batch)]
                        b = fields[target_id, tuple(reversed(rx))]
                        sign = -1 if target.material == "soft" else 1
                        response = sign*np.einsum("bqf,rqf,q->brf", a, b, weights, optimize=True)
                    else:
                        values = structures[j].green(frequencies).reshape(
                            len(batch), self.na, self.ne, self.na, len(frequencies))
                        response = np.einsum("a,d,bardf->brf", self.aperture_weights,
                                             self.aperture_weights, values, optimize=True)
                    spectra[j, :, :, first:last] = np.conj(response)*self.pulse[None, None, first:last]
            for i, tx_index in enumerate(batch):
                full = np.zeros((len(self.scene.paths), self.ne, self.transform_nfft//2+1), complex)
                full[:, :, self.active] = spectra[:, i]
                component_rf = np.fft.irfft(full, n=self.transform_nfft, axis=-1)[..., :self.record.nfft].copy()
                total_spectrum = full.sum(axis=0)
                rf = np.fft.irfft(total_spectrum, n=self.transform_nfft, axis=-1)[..., :self.record.nfft].copy()
                residual = np.linalg.norm(rf-component_rf.sum(axis=0))/max(np.linalg.norm(rf), np.finfo(float).tiny)
                diagnostics = {}
                for j, path in enumerate(self.scene.paths):
                    tx, target, rx = path.split()
                    if target is None:
                        row = {name: int(value[i]) for name, value in structures[j].diagnostics.items()}
                    else:
                        a, b = self.legs[target, tx], self.legs[target, tuple(reversed(rx))]
                        row = {name: int(a.diagnostics[name][tx_index]+b.diagnostics[name].sum())
                               for name in a.diagnostics}
                        row["visible_contribution_pairs"] = int(np.dot(
                            a.visible_counts[tx_index], b.visible_counts.sum(axis=0)))
                    row["component_rf_l2"] = float(np.linalg.norm(component_rf[j]))
                    diagnostics[path.id] = row
                metadata = dict(self.metadata, component_sum_relative_error=float(residual),
                                path_diagnostics=diagnostics)
                yield Firing(int(tx_index), self.record.time, rf, total_spectrum,
                             component_rf if return_components else None, metadata)


def prepare_layered_facet(scene, record, policy=None):
    """Prepare the CPU-only relative-area model without enabling legacy physics."""
    return LayeredFacetPlan(scene, record, Policy() if policy is None else policy)
