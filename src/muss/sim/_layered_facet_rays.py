"""Reciprocal finite-event three-dimensional stationary-phase rays.

With q = omega*p, the Weyl-path Hessian has transverse eigenvalue B/omega
and radial eigenvalue A/omega. Hence its prefactor is
rho_source/(4*pi*s_source*sqrt(A*B)), where s=sqrt(c^-2-p^2).
This reduces to rho/(4*pi*R) for a uniform medium, including image paths.
"""
from dataclasses import dataclass
import numpy as np
from ._layered_facet_scene import validate_leg, compile_path


def fluid_coefficients(p, incident, other):
    """Outgoing pressure coefficients, including complex total-reflection phase."""
    p = np.asarray(p, dtype=float)
    ci = np.sqrt(1-(incident.c*p)**2+0j)
    co = np.sqrt(1-(other.c*p)**2+0j)
    zi, zo = incident.rho*incident.c, other.rho*other.c
    denominator = zo*ci+zi*co
    return (zo*ci-zi*co)/denominator, 2*zo*ci/denominator


@dataclass(frozen=True)
class RayBundle:
    tau: np.ndarray
    amplitude: np.ndarray
    attenuation: np.ndarray
    directions_start: np.ndarray
    directions_end: np.ndarray
    vertices: np.ndarray
    valid: np.ndarray
    status: np.ndarray

    def green(self, frequencies):
        frequencies = np.asarray(frequencies, dtype=float)
        if frequencies.ndim != 1 or not np.all(np.isfinite(frequencies)) or np.any(frequencies < 0):
            raise ValueError("Frequencies must be finite and nonnegative")
        phase = (2j*np.pi*self.tau[..., None]-self.attenuation[..., None])*frequencies
        return self.amplitude[..., None]*np.exp(phase)


def _points(points):
    result = np.asarray(points, dtype=float)
    if result.ndim != 2 or result.shape[1] != 3 or not len(result) or not np.all(np.isfinite(result)):
        raise ValueError("Ray endpoints must have finite shape (N,3)")
    return result


def _one_layer(medium, points):
    z = medium.depth(points)
    indices = np.searchsorted([b.offset for b in medium.interfaces], z)
    if np.any(indices != indices[0]):
        raise ValueError("Each endpoint group must occupy one layer")
    if any(np.any(abs(z-b.offset) <= 1e-12) for b in medium.interfaces):
        raise ValueError("Ray endpoints touch a layer interface")
    return medium.layer_at(points[0])


def trace_leg(medium, sources, receivers, events, min_cos=.01,
              critical_cos=.05, min_interface_distance=.0001):
    """Trace one physical propagation leg for all source/receiver pairs.

    Illegal topology raises ValueError. Unsupported grazing is explicitly
    masked; no exception from root finding is converted into a physical zero.
    """
    sources, receivers = _points(sources), _points(receivers)
    if not 0 < min_cos < 1:
        raise ValueError("min_cos must lie strictly between zero and one")
    if not 0 < critical_cos < 1 or not np.isfinite(min_interface_distance) or min_interface_distance < 0:
        raise ValueError("Invalid critical or interface-distance policy")
    events = tuple(events)
    source_id = _one_layer(medium, sources)
    receiver_id = _one_layer(medium, receivers)
    # Topology depends only on depths. Check their extrema, not M*N pairs.
    zs, zr = medium.depth(sources), medium.depth(receivers)
    for i in {int(np.argmin(zs)), int(np.argmax(zs))}:
        for j in {int(np.argmin(zr)), int(np.argmax(zr))}:
            validate_leg(medium, sources[i], receivers[j], events)
    shape = (len(sources), len(receivers))
    near_interface = np.zeros(shape, bool)
    for boundary in medium.interfaces:
        near_interface |= ((abs(zs[:, None]-boundary.offset) < min_interface_distance) |
                           (abs(zr[None, :]-boundary.offset) < min_interface_distance))
    displacement = receivers[None, :, :]-sources[:, None, :]
    distance = np.linalg.norm(displacement, axis=-1)
    if not events:
        if source_id != receiver_id or np.any(distance <= 1e-15):
            raise ValueError("Invalid or singular direct ray")
        layer = medium.layer(source_id)
        directions = displacement/distance[..., None]
        return RayBundle(distance/layer.c,
                         np.where(near_interface, 0j, layer.rho/(4*np.pi*distance)).astype(complex),
                         layer.attenuation*distance*100/1e6*np.log(10)/20,
                         directions, directions,
                         np.stack((np.broadcast_to(sources[:, None], shape+(3,)),
                                   np.broadcast_to(receivers[None], shape+(3,))), axis=2),
                         ~near_interface, np.where(near_interface, "unsupported_near_interface", "ok"))

    segment_ids = [source_id]
    current = source_id
    for event in events:
        boundary = medium.boundary(event.ref)
        if event.kind == "transmit":
            current = boundary.below if current == boundary.above else boundary.above
        segment_ids.append(current)
    layers = [medium.layer(label) for label in segment_ids]
    c = np.array([layer.c for layer in layers])[:, None, None]
    depth_nodes = [zs[:, None]]+[np.full(shape, medium.boundary(e.ref).offset) for e in events]+[zr[None, :]]
    differences = np.stack([np.broadcast_to(b-a, shape) for a, b in zip(depth_nodes[:-1], depth_nodes[1:])])
    heights = abs(differences)
    signs = np.sign(differences)
    normal = medium.normal
    horizontal = displacement-np.sum(displacement*normal, axis=-1)[..., None]*normal
    radius = np.linalg.norm(horizontal, axis=-1)
    direction_h = np.divide(horizontal, radius[..., None], out=np.zeros_like(horizontal),
                            where=radius[..., None] > 0)
    lo = np.zeros(shape)
    hi = np.full(shape, (1.-4*np.finfo(float).eps)/float(c.max()))
    for _ in range(64):
        mid = (lo+hi)/2
        vertical_s = np.sqrt(np.maximum(c**-2-mid[None]**2, np.finfo(float).tiny))
        projected = np.sum(heights*mid[None]/vertical_s, axis=0)
        lo = np.where(projected < radius, mid, lo)
        hi = np.where(projected >= radius, mid, hi)
    p = np.where(radius == 0, 0., (lo+hi)/2)
    s = np.sqrt(np.maximum(c**-2-p[None]**2, np.finfo(float).tiny))
    cosines = c*s
    grazing = np.any(cosines < min_cos, axis=0)
    critical = np.zeros(shape, bool)
    valid = ~grazing & ~near_interface
    tau = np.sum(heights/(c*c*s), axis=0)
    b_hessian = np.sum(heights/s, axis=0)
    a_hessian = b_hessian+p*p*np.sum(heights/s**3, axis=0)
    amplitude = layers[0].rho/(4*np.pi*s[0]*np.sqrt(a_hessian*b_hessian))
    coefficient = np.ones(shape, dtype=complex)
    current = source_id
    for event in events:
        boundary = medium.boundary(event.ref)
        if boundary.kind == "fluid":
            other_id = boundary.below if current == boundary.above else boundary.above
            other = medium.layer(other_id)
            critical |= abs(1-(other.c*p)**2) < critical_cos**2
            reflection, transmission = fluid_coefficients(p, medium.layer(current), other)
            coefficient *= reflection if event.kind == "reflect" else transmission
            if event.kind == "transmit":
                current = other_id
        else:
            coefficient *= -1 if boundary.kind == "soft" else 1
    valid &= ~critical
    amplitude = np.where(valid, amplitude*coefficient, 0j)
    lengths = heights/cosines
    loss = np.sum(np.array([l.attenuation for l in layers])[:, None, None]*lengths, axis=0)
    attenuation = loss*100/1e6*np.log(10)/20
    vectors = c[..., None]*p[None, ..., None]*direction_h[None] + (
        signs*cosines)[..., None]*normal
    vertices = np.empty(shape+(len(events)+2, 3))
    vertices[:, :, 0] = sources[:, None, :]
    for k in range(len(layers)):
        vertices[:, :, k+1] = vertices[:, :, k]+(
            heights[k]*p/s[k])[..., None]*direction_h + differences[k][..., None]*normal
    residual = np.linalg.norm(vertices[:, :, -1]-receivers[None, :, :], axis=-1)
    if np.any(valid & (residual > 1e-9*np.maximum(1., distance))):
        raise RuntimeError("Horizontal slowness solver did not converge")
    vertices[:, :, -1] = receivers[None]
    status = np.where(grazing, "unsupported_grazing",
                      np.where(critical, "unsupported_critical",
                               np.where(near_interface, "unsupported_near_interface", "ok")))
    return RayBundle(tau, amplitude, attenuation, vectors[0], vectors[-1], vertices, valid, status)


@dataclass(frozen=True)
class PathTrace:
    tx: RayBundle
    rx: RayBundle


def trace_layered_paths(medium, ports, points, paths, min_cos=.01,
                        critical_cos=.05, min_interface_distance=.0001):
    """Travel-time tables for target paths, with invalid pixels explicitly masked.

    RX rays are stored receiver-to-point for reciprocal lookup; Path.events
    remain in the physical TX-to-RX order supplied by the caller.
    """
    points = _points(points)
    if not paths:
        raise ValueError("Explicit target paths are required")
    signatures = [tuple((e.kind, e.ref) for e in p.events) for p in paths]
    if len(set(signatures)) != len(signatures):
        raise ValueError("duplicate physical paths")
    compiled = {id(p): compile_path(medium, ports, p) for p in paths}
    result = {}
    source_layer = _one_layer(medium, ports.centers)

    def masked_trace(events, selected, reasons):
        count = len(points)
        m = len(ports.centers)
        shape = (m, count)
        tau = np.zeros(shape)
        amplitude = np.zeros(shape, complex)
        attenuation = np.zeros(shape)
        ds = np.zeros(shape+(3,))
        de = np.zeros(shape+(3,))
        vertices = np.zeros(shape+(len(events)+2, 3))
        valid = np.zeros(shape, bool)
        status = np.broadcast_to(reasons, shape).copy().astype("U32")
        if selected.any():
            rays = trace_leg(medium, ports.centers, points[selected], events, min_cos=min_cos,
                             critical_cos=critical_cos, min_interface_distance=min_interface_distance)
            tau[:, selected], amplitude[:, selected] = rays.tau, rays.amplitude
            attenuation[:, selected] = rays.attenuation
            ds[:, selected], de[:, selected] = rays.directions_start, rays.directions_end
            vertices[:, selected] = rays.vertices
            valid[:, selected], status[:, selected] = rays.valid, rays.status
        return RayBundle(tau, amplitude, attenuation, ds, de, vertices, valid, status)

    for path in paths:
        if path.id in result:
            raise ValueError("Duplicate path id")
        tx, target, rx = path.split()
        if target is None:
            raise ValueError("Imaging trace requires a target path")
        target_layer, _ = compiled[id(path)]
        reasons = np.full(len(points), "ok", dtype="U32")
        selected = np.ones(len(points), bool)
        for k, point in enumerate(points):
            try:
                if medium.layer_at(point) != target_layer:
                    reasons[k], selected[k] = "wrong_layer", False
            except ValueError:
                reasons[k], selected[k] = "on_interface" if any(
                    abs(float(medium.depth(point))-b.offset) <= 1e-12 for b in medium.interfaces
                ) else "outside_medium", False
        result[path.id] = PathTrace(masked_trace(tx, selected, reasons),
                                   masked_trace(tuple(reversed(rx)), selected, reasons))
    return result
