"""Owned SI scene descriptions for explicit scalar layered paths."""
from dataclasses import dataclass
import numpy as np


def owned(value, shape=None):
    array = np.ascontiguousarray(value, dtype=np.float64)
    if shape is not None and array.shape != shape:
        raise ValueError(f"Expected shape {shape}, got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError("Geometry must be finite")
    return np.frombuffer(array.tobytes(), dtype=np.float64).reshape(array.shape)


def positive(value, name):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


@dataclass(frozen=True)
class Layer:
    id: str
    c: float
    rho: float
    attenuation: float = 0.

    def __post_init__(self):
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("Layer id must be nonempty")
        object.__setattr__(self, "c", positive(self.c, "c"))
        object.__setattr__(self, "rho", positive(self.rho, "rho"))
        value = float(self.attenuation)
        if not np.isfinite(value) or value < 0:
            raise ValueError("Attenuation must be finite and nonnegative")
        object.__setattr__(self, "attenuation", value)


@dataclass(frozen=True)
class Interface:
    id: str
    offset: float
    above: str | None
    below: str | None
    kind: str = "fluid"

    def __post_init__(self):
        if not self.id or not np.isfinite(self.offset):
            raise ValueError("Interface requires an id and finite offset")
        if self.kind not in ("fluid", "soft", "rigid"):
            raise ValueError("Interface kind must be fluid, soft or rigid")
        if self.kind == "fluid" and (self.above is None or self.below is None):
            raise ValueError("Fluid interface needs two media")
        if self.kind != "fluid" and ((self.above is None) == (self.below is None)):
            raise ValueError("Terminal interface needs exactly one active medium")
        if self.above == self.below:
            raise ValueError("Interface must separate distinct regions")


@dataclass(frozen=True)
class Medium:
    layers: tuple
    interfaces: tuple
    normal: object = (0., 0., 1.)
    origin: object = (0., 0., 0.)

    def __post_init__(self):
        object.__setattr__(self, "layers", tuple(self.layers))
        object.__setattr__(self, "interfaces", tuple(self.interfaces))
        normal = owned(self.normal, (3,))
        if not np.isclose(np.linalg.norm(normal), 1., atol=1e-12):
            raise ValueError("Medium normal must be unit length")
        object.__setattr__(self, "normal", normal)
        object.__setattr__(self, "origin", owned(self.origin, (3,)))
        ids = [x.id for x in self.layers]
        interfaces = self.interfaces
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("Layer ids must be unique and nonempty")
        if len({x.id for x in interfaces}) != len(interfaces):
            raise ValueError("Interface ids must be unique")
        if not interfaces and len(ids) != 1:
            raise ValueError("Disconnected layers")
        for i, boundary in enumerate(interfaces):
            for label in (boundary.above, boundary.below):
                if label is not None and label not in ids:
                    raise ValueError("Unknown interface medium")
            if i and (boundary.offset <= interfaces[i-1].offset or
                      interfaces[i-1].below != boundary.above or boundary.above is None):
                raise ValueError("Interfaces must connect adjacent layers in depth order")
        regions = [interfaces[0].above] + [b.below for b in interfaces] if interfaces else ids
        active = [r for r in regions if r is not None]
        if sorted(active) != sorted(ids):
            raise ValueError("Each layer must occupy exactly one connected interval")

    def depth(self, points):
        return (np.asarray(points)-self.origin) @ self.normal

    def layer(self, label):
        for layer in self.layers:
            if layer.id == label:
                return layer
        raise ValueError(f"Unknown layer: {label}")

    def boundary(self, label):
        for boundary in self.interfaces:
            if boundary.id == label:
                return boundary
        raise ValueError(f"Unknown interface: {label}")

    def layer_at(self, point):
        z = float(self.depth(point))
        if not np.isfinite(z):
            raise ValueError("Point must be finite")
        if not self.interfaces:
            return self.layers[0].id
        if any(abs(z-b.offset) <= 1e-12 for b in self.interfaces):
            raise ValueError("Point touches a layer interface")
        index = sum(z > b.offset for b in self.interfaces)
        label = self.interfaces[0].above if index == 0 else self.interfaces[index-1].below
        if label is None:
            raise ValueError("Point lies outside active layers")
        return label


@dataclass(frozen=True)
class Ports:
    centers: object
    widths: object
    heights: object
    u: object = (1., 0., 0.)
    v: object = (0., 1., 0.)

    def __post_init__(self):
        centers = owned(self.centers)
        if centers.ndim != 2 or centers.shape[1] != 3 or len(centers) == 0:
            raise ValueError("Port centers must have shape (E,3)")
        count = len(centers)
        object.__setattr__(self, "centers", centers)
        for name in ("widths", "heights"):
            sizes = np.broadcast_to(np.asarray(getattr(self, name), float), (count,))
            if not np.all(np.isfinite(sizes)) or np.any(sizes <= 0):
                raise ValueError("Port dimensions must be positive")
            object.__setattr__(self, name, owned(sizes))
        for name in ("u", "v"):
            axes = np.broadcast_to(np.asarray(getattr(self, name), float), (count, 3))
            if not np.allclose(np.linalg.norm(axes, axis=1), 1., atol=1e-12):
                raise ValueError("Port axes must be unit vectors")
            object.__setattr__(self, name, owned(axes))
        if not np.allclose(np.sum(self.u*self.v, axis=1), 0., atol=1e-12):
            raise ValueError("Port axes must be orthogonal")


@dataclass(frozen=True)
class Target:
    id: str
    layer: str
    triangles: object
    material: str = "soft"

    def __post_init__(self):
        triangles = owned(self.triangles)
        if triangles.ndim != 3 or triangles.shape[1:] != (3, 3) or len(triangles) == 0:
            raise ValueError("Target triangles must have shape (F,3,3)")
        cross = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
        if np.any(np.linalg.norm(cross, axis=1) <= 1e-20):
            raise ValueError("Degenerate target triangle")
        if not self.id or not self.layer or self.material not in ("soft", "rigid"):
            raise ValueError("Target requires id, layer and soft/rigid material")
        object.__setattr__(self, "triangles", triangles)


@dataclass(frozen=True)
class Event:
    kind: str
    ref: str

    def __post_init__(self):
        if self.kind not in ("transmit", "reflect", "scatter") or not self.ref:
            raise ValueError("Invalid path event")


@dataclass(frozen=True)
class Path:
    id: str
    events: tuple

    def __post_init__(self):
        object.__setattr__(self, "events", tuple(self.events))
        if not self.id or not self.events:
            raise ValueError("Path requires id and explicit events")
        count = sum(e.kind == "scatter" for e in self.events)
        if count > 1 or (count == 0 and not any(e.kind == "reflect" for e in self.events)):
            raise ValueError("Path requires one target or at least one structural reflection")

    def split(self):
        for i, event in enumerate(self.events):
            if event.kind == "scatter":
                return self.events[:i], event.ref, self.events[i+1:]
        return self.events, None, ()


def validate_leg(medium, start, end, events):
    """Validate physical vertical order before solving a ray."""
    current = medium.layer_at(start)
    z = float(medium.depth(start))
    expected = None
    segments = []
    for event in events:
        if event.kind == "scatter":
            raise ValueError("A propagation leg cannot scatter")
        boundary = medium.boundary(event.ref)
        sign = np.sign(boundary.offset-z)
        if sign == 0 or (expected is not None and sign != expected):
            raise ValueError("Impossible consecutive interface events")
        incident = boundary.above if sign > 0 else boundary.below
        if current != incident:
            raise ValueError("Path skips a layer interface")
        segments.append((current, abs(boundary.offset-z), int(sign)))
        if event.kind == "transmit":
            if boundary.kind != "fluid":
                raise ValueError("Cannot transmit through terminal interface")
            current = boundary.below if sign > 0 else boundary.above
            expected = sign
        else:
            expected = -sign
        z = boundary.offset
    dz = float(medium.depth(end))-z
    if current != medium.layer_at(end):
        raise ValueError("Path ends in the wrong layer")
    if expected is not None and (dz == 0 or np.sign(dz) != expected):
        raise ValueError("Path ends opposite to its outgoing direction")
    segments.append((current, abs(dz), int(np.sign(dz))))
    return tuple(segments)


@dataclass(frozen=True)
class Scene:
    medium: Medium
    ports: Ports
    targets: tuple
    paths: tuple

    def __post_init__(self):
        object.__setattr__(self, "targets", tuple(self.targets))
        object.__setattr__(self, "paths", tuple(self.paths))
        if not self.paths or len({p.id for p in self.paths}) != len(self.paths):
            raise ValueError("Explicit path ids must be nonempty and unique")
        signatures = [tuple((e.kind, e.ref) for e in p.events) for p in self.paths]
        if len(set(signatures)) != len(signatures):
            raise ValueError("A duplicate physical path would double count RF")
        if len({t.id for t in self.targets}) != len(self.targets):
            raise ValueError("Target ids must be unique")
        source_layers = {self.medium.layer_at(p) for p in self.ports.centers}
        if len(source_layers) != 1:
            raise ValueError("All ports must occupy one source layer")
        for i, center in enumerate(self.ports.centers):
            for a in (-.5, .5):
                for b in (-.5, .5):
                    point = center+a*self.ports.widths[i]*self.ports.u[i]+b*self.ports.heights[i]*self.ports.v[i]
                    if self.medium.layer_at(point) not in source_layers:
                        raise ValueError("Port aperture crosses a layer interface")
        for target in self.targets:
            self.medium.layer(target.layer)
            if any(self.medium.layer_at(v) != target.layer for v in target.triangles.reshape(-1, 3)):
                raise ValueError("Target crosses its declared layer")
        for path in self.paths:
            tx, target_id, rx = path.split()
            target = next((t for t in self.targets if t.id == target_id), None)
            if target_id is not None and target is None:
                raise ValueError("Unknown path target")
            for center in self.ports.centers:
                if target is None:
                    validate_leg(self.medium, center, center, tx)
                else:
                    point = target.triangles.mean(axis=(0, 1))
                    validate_leg(self.medium, center, point, tx)
                    validate_leg(self.medium, point, center, rx)

    @property
    def path_ids(self):
        return tuple(p.id for p in self.paths)


def compile_path(medium, ports, path):
    """Validate a full physical route independently of target query coverage."""
    source_layers = {medium.layer_at(point) for point in ports.centers}
    if len(source_layers) != 1:
        raise ValueError("All source ports must occupy one layer")
    source_layer = current = next(iter(source_layers))
    expected = None
    last_offset = None
    target_layer = None
    sequence = []
    for event in path.events:
        before = current
        if event.kind == "scatter":
            target_layer = current
            expected = None
            last_offset = None
        else:
            boundary = medium.boundary(event.ref)
            if current == boundary.above:
                sign = 1
            elif current == boundary.below:
                sign = -1
            else:
                raise ValueError("Path skips a layer interface")
            if expected is not None and sign != expected:
                raise ValueError("Impossible consecutive interface events")
            if event.kind == "transmit":
                if boundary.kind != "fluid":
                    raise ValueError("Cannot transmit through terminal interface")
                current = boundary.below if sign > 0 else boundary.above
                expected = sign
            else:
                expected = -sign
            last_offset = boundary.offset
        sequence.append(dict(kind=event.kind, ref=event.ref,
                             incident_layer=before, outgoing_layer=current))
    if current != source_layer:
        raise ValueError("Path does not return to the receiver layer")
    if last_offset is not None:
        delta = medium.depth(ports.centers)-last_offset
        if np.any(np.sign(delta) != expected):
            raise ValueError("Path cannot reach the receiver after its last event")
    return target_layer, sequence
