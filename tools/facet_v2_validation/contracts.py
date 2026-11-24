"""Immutable SI inputs and hash-bound evidence for the validation campaign."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
import hashlib
import json
import os
from pathlib import Path
import uuid

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FROZEN_REVISION = '61604a5fccd287552c2d2e19b3db8babbe9e74b3'


def owned(values):
    array = np.ascontiguousarray(values, dtype=np.float64)
    return np.frombuffer(array.tobytes(), dtype=np.float64).reshape(array.shape)


def json_value(value):
    if is_dataclass(value):
        return json_value(asdict(value))
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError('Nonfinite metadata cannot enter an evidence receipt')
    return value


def digest(value):
    payload = json.dumps(json_value(value), sort_keys=True, separators=(',', ':'),
                         ensure_ascii=True, allow_nan=False).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def file_digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024*1024), b''):
            result.update(block)
    return result.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name('.'+uuid.uuid4().hex+'.tmp')
    try:
        with temporary.open('x', encoding='utf-8', newline='\n') as stream:
            json.dump(json_value(value), stream, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


@dataclass(frozen=True)
class ArraySpec:
    elements: int = 32
    pitch: float = .0006
    width: float = .0004
    height: float = .0008

    def __post_init__(self):
        if not isinstance(self.elements, int) or self.elements < 1:
            raise ValueError('Element count must be a positive integer')
        if not all(np.isfinite(v) and v > 0 for v in (self.pitch, self.width, self.height)):
            raise ValueError('Port dimensions must be finite positive SI values')
        if self.width > self.pitch:
            raise ValueError('Finite elements must not overlap')


@dataclass(frozen=True)
class RecordSpec:
    fc: float = 750000.
    fs: float = 6000000.
    nfft: int = 256
    t0: float = 0.

    def __post_init__(self):
        if not all(np.isfinite(v) for v in (self.fc, self.fs, self.t0)):
            raise ValueError('Record values must be finite')
        if self.fc <= 0 or self.fs < 4*self.fc or self.nfft < 32 or self.nfft % 2:
            raise ValueError('Invalid RF sampling contract')


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    group: str
    shape: str
    ka: float
    array: ArraySpec
    target_transform: np.ndarray
    source_weights: np.ndarray
    record: RecordSpec
    c0: float = 1500.
    rho0: float = 1000.

    def __post_init__(self):
        transform, weights = owned(self.target_transform), owned(self.source_weights)
        if self.shape not in ('sphere', 'cylinder', 'egg', 'polyhedron'):
            raise ValueError('Unknown target shape')
        if self.group not in ('A', 'B') or not self.case_id:
            raise ValueError('Invalid case identity')
        if not all(np.isfinite(v) and v > 0 for v in (self.ka, self.c0, self.rho0)):
            raise ValueError('Positive physical values required')
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise ValueError('Target transform must be finite 4 by 4')
        if not np.allclose(transform[3], [0, 0, 0, 1]):
            raise ValueError('Invalid affine transform row')
        rotation = transform[:3, :3]
        if not np.allclose(rotation.T@rotation, np.eye(3), atol=1e-12) or np.linalg.det(rotation) < 0:
            raise ValueError('Target transform must contain a proper rotation')
        if weights.shape != (self.array.elements,) or not np.isfinite(weights).all():
            raise ValueError('Each transmit element requires a finite weight')
        object.__setattr__(self, 'target_transform', transform)
        object.__setattr__(self, 'source_weights', weights)

    @property
    def radius(self):
        return self.ka*self.c0/(2*np.pi*self.record.fc)


@dataclass(frozen=True)
class Discretization:
    mesh_level: int = 1
    surface_order: int = 16
    aperture_order: tuple = (2, 4)
    triangle_order: int = 4
    edge_order: int = 8
    frequency_block: int = 8
    tx_block: int = 2
    workspace_mb: float = 512.
    grid_spacing: float = .0002
    cfl: float = .2
    pml_points: int = 10
    pml_alpha: float = 2.
    density_ratio: float = 30.
    spectral_threshold: float = 1e-6
    bem_divisions: int = 4
    bem_rtol: float = 1e-4
    bem_farfield: bool = True
    bem_aca_tolerance: float = 1e-4
    bem_quadrature_extra: int = 0

    def __post_init__(self):
        if self.mesh_level < 0 or self.surface_order < 2 or min(self.aperture_order) < 1:
            raise ValueError('Invalid geometric or quadrature resolution')
        if not 0 < self.spectral_threshold < 1 or not 0 < self.cfl <= .3:
            raise ValueError('Invalid spectrum threshold or CFL')
        if min(self.grid_spacing, self.workspace_mb, self.density_ratio, self.pml_points, self.pml_alpha) <= 0:
            raise ValueError('Invalid resource or finite-impedance settings')
        if not isinstance(self.bem_divisions, int) or self.bem_divisions < 2:
            raise ValueError('Invalid BEM wavelength division count')
        if not (0 < self.bem_rtol < .1 and 0 < self.bem_aca_tolerance < .1):
            raise ValueError('Invalid BEM solver tolerance')
        if not isinstance(self.bem_quadrature_extra, int) or self.bem_quadrature_extra < 0:
            raise ValueError('Invalid additional BEM quadrature order')


def _transform(depth, irregular=False):
    transform = np.eye(4)
    transform[:3, 3] = [.001 if irregular else 0., 0., depth]
    if irregular:
        az, ay = np.deg2rad([15, 20])
        rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
        ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
        transform[:3, :3] = rz@ry
    return transform


def make_cases():
    cases = []
    for group, shape, scales in [('A', 'sphere', (2, 5, 10)), ('A', 'cylinder', (2, 5, 10)),
                                 ('B', 'egg', (2, 5)), ('B', 'polyhedron', (2, 5))]:
        array = ArraySpec(32, .0022, .002, .010) if group == 'A' else ArraySpec()
        for ka in scales:
            cases.append(CaseSpec(f'{group}-{shape}-ka{ka}', group, shape, float(ka), array,
                                  _transform(.080 if group == 'A' else .012, group == 'B'),
                                  np.full(32, 1/32), RecordSpec(nfft=1024 if group == 'A' else 256)))
    return tuple(cases)


def qualification_case():
    return CaseSpec('Q-sphere-ka5', 'B', 'sphere', 5., ArraySpec(), _transform(.012),
                    np.full(32, 1/32), RecordSpec())


def case_digest(case):
    return digest(case)


def case_from_dict(value):
    value = dict(value)
    value['array'] = ArraySpec(**value['array'])
    value['record'] = RecordSpec(**value['record'])
    return CaseSpec(**value)


def freeze_manifest(cases, destination, *, identity=None):
    payload = dict(schema_version=1, production_revision=FROZEN_REVISION,
                   cases=[json_value(case) for case in cases], identity=identity or {})
    payload['manifest_sha256'] = digest(payload)
    return atomic_json(destination, payload)


def load_manifest(path):
    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    expected = payload.pop('manifest_sha256')
    if digest(payload) != expected:
        raise ValueError('Manifest digest mismatch')
    for case in payload['cases']:
        case_from_dict(case)
    payload['manifest_sha256'] = expected
    return payload


@dataclass
class RFResult:
    case_sha256: str
    run_sha256: str
    backend: str
    status: str
    time: np.ndarray | None = None
    rf: np.ndarray | None = None
    mechanism_rf: np.ndarray | None = None
    timing: dict = field(default_factory=dict)
    memory: dict = field(default_factory=dict)
    qualification: dict = field(default_factory=dict)
    artifacts: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.status == 'completed':
            if self.rf is None or self.time is None:
                raise ValueError('Completed result requires actual RF and time')
            if self.rf.shape != (32, len(self.time)) or not np.isfinite(self.rf).all():
                raise ValueError('Invalid complete RF shape or values')


def write_result(result, destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    metadata = {key: value for key, value in result.__dict__.items()
                if key not in ('time', 'rf', 'mechanism_rf')}
    arrays = {name: getattr(result, name) for name in ('time', 'rf', 'mechanism_rf')
              if getattr(result, name) is not None}
    if arrays:
        path = destination/'arrays.npz'
        temporary = destination/('.'+uuid.uuid4().hex+'.npz')
        with temporary.open('wb') as stream:
            np.savez_compressed(stream, **arrays)
        os.replace(temporary, path)
        metadata['array_file'] = path.name
        metadata['array_sha256'] = file_digest(path)
    metadata['receipt_sha256'] = digest(metadata)
    return atomic_json(destination/'result.json', metadata)


def read_result(path, expected_case_sha256):
    path = Path(path)
    metadata = json.loads(path.read_text(encoding='utf-8'))
    expected_receipt = metadata.pop('receipt_sha256')
    if digest(metadata) != expected_receipt:
        raise ValueError('Result receipt hash mismatch')
    if metadata['case_sha256'] != expected_case_sha256:
        raise ValueError('Result case identity mismatch')
    if 'array_file' in metadata:
        array_path = (path.parent/metadata.pop('array_file')).resolve()
        expected_array = metadata.pop('array_sha256')
        if array_path.parent != path.parent.resolve() or file_digest(array_path) != expected_array:
            raise ValueError('Raw array hash mismatch')
        with np.load(array_path, allow_pickle=False) as data:
            metadata.update({name: data[name].copy() for name in data.files})
    return RFResult(**metadata)
