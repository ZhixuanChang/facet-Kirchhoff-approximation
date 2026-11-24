"""Use the frozen public v2 APIs, preserving complete TX work and timing."""
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time

import numpy as np

from .contracts import ROOT, RFResult, case_digest, digest, file_digest
from .geometry import target_mesh
from .rf import make_pulse, synthesize


def validate_build(path=None, *, root=ROOT):
    root = Path(root).resolve()
    path = Path(path or root/'src/muss/sim/_sim_cuda_cpp_build.json')
    manifest = json.loads(path.read_text(encoding='utf-8'))
    expected_toolkit = Path('C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v11.5').resolve()
    if Path(manifest['toolkit']).resolve() != expected_toolkit:
        raise RuntimeError('The frozen experiment requires CUDA 11.5')
    if (manifest.get('msvc_toolset') != '14.29' or manifest.get('configuration') != 'Release'
            or str(manifest.get('architecture')) != '86'):
        raise RuntimeError('Native build must be MSVC 14.29 Release SM86')
    if Path(manifest['python_executable']).resolve() != Path(sys.executable).resolve():
        raise RuntimeError('Native build interpreter identity mismatch')
    for relative, expected in manifest['native_source_sha256'].items():
        source = (root/relative).resolve()
        if not source.is_relative_to(root) or file_digest(source) != expected:
            raise RuntimeError('Native source identity differs from the compiled extension')
    return dict(build_manifest_sha256=file_digest(path), manifest=manifest,
                extensions={item.name: file_digest(item)
                    for item in (root/'src/muss/sim').glob('_sim_cuda_cpp_native*.pyd')})


@dataclass
class PreparedNative:
    plan: object
    case_sha256: str
    discretization_sha256: str
    backend: str
    preparation_seconds: float
    build_identity: dict

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.plan.close()


def prepare_native(case, discretization, backend='cuda_cpp'):
    if backend not in ('cuda_cpp', 'python'):
        raise ValueError('Unknown v2 backend; automatic CPU fallback is forbidden')
    started = time.perf_counter()
    identity = validate_build() if backend == 'cuda_cpp' else dict(backend='python_same_model')
    from muss.sim.layered_facet_v2 import (
        BoundaryScene, BoundaryTarget, Event, Layer, Medium, Path as AcousticPath,
        Ports, Record, V2Policy, prepare_layered_facet_v2,
    )
    vertices, faces = target_mesh(case, discretization.mesh_level)
    centers = np.zeros((case.array.elements, 3))
    centers[:, 0] = (np.arange(case.array.elements)-(case.array.elements-1)/2)*case.array.pitch
    scene = BoundaryScene(Medium((Layer('fluid', case.c0, case.rho0),), ()),
        Ports(centers, case.array.width, case.array.height),
        (BoundaryTarget('target', 'fluid', vertices[faces], 'rigid',
                        topology='closed_convex', features='literal_polyhedron'),),
        (AcousticPath('direct', (Event('scatter', 'target'),)),))
    # Prepare a guarded band wider than the actual common-source spectrum.
    record = Record(case.record.fs, 2*case.record.nfft, case.record.fc,
                    bandwidth=60., t0=case.record.t0)
    policy = V2Policy(triangle_order=discretization.triangle_order,
        edge_order=discretization.edge_order, aperture_order=tuple(discretization.aperture_order),
        frequency_block=discretization.frequency_block, tx_block=discretization.tx_block,
        workspace_mb=discretization.workspace_mb, temporal_spreading_order=0,
        spectral_threshold=min(discretization.spectral_threshold*.01, 1e-8))
    if backend == 'cuda_cpp':
        from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
        plan = prepare_layered_facet_v2_cuda_cpp(scene, record, policy, precision='mixed')
    else:
        plan = prepare_layered_facet_v2(scene, record, policy)
    return PreparedNative(plan, case_digest(case), digest(discretization), backend,
                          time.perf_counter()-started, identity)


def solve_native(case, discretization, deadline, *, backend='cuda_cpp', prepared=None):
    started = time.perf_counter()
    pulse = make_pulse(case)
    case_sha = case_digest(case)
    settings_sha = digest(discretization)
    owns_plan = prepared is None
    if owns_plan:
        deadline.check()
        prepared = prepare_native(case, discretization, backend)
    if ((prepared.case_sha256, prepared.discretization_sha256, prepared.backend)
            != (case_sha, settings_sha, backend)):
        if owns_plan:
            prepared.plan.close()
        raise ValueError('Resident plan input or backend identity mismatch')
    frequencies = pulse['frequencies'][pulse['active_bins']]
    mechanisms = np.zeros((3, case.array.elements, len(frequencies)), dtype=np.complex128)
    response_started = time.perf_counter()
    transmitters = (tuple(np.flatnonzero(case.source_weights)) if case.case_id.startswith('Q-')
                    else tuple(range(case.array.elements)))
    try:
        for first in range(0, len(frequencies), discretization.frequency_block):
            block = frequencies[first:first+discretization.frequency_block]
            for start in range(0, len(transmitters), discretization.tx_block):
                deadline.check()
                batch = transmitters[start:start+discretization.tx_block]
                response = prepared.plan.response_block(block, batch)
                expected_shape = (3, 1, len(batch), case.array.elements, len(block))
                if response.shape != expected_shape or not np.isfinite(response).all():
                    raise RuntimeError('Public v2 output contract or finite-value failure')
                coherent = np.einsum('ptjrf,j->prf', response.astype(np.complex128),
                                     case.source_weights[list(batch)])
                mechanisms[:, :, first:first+len(block)] += coherent
        response_seconds = time.perf_counter()-response_started
        mechanism_rf = synthesize(mechanisms, pulse, pulse['time'])
        rf = mechanism_rf.sum(axis=0)
        stats_method = getattr(prepared.plan, 'stats', None)
        stats = stats_method() if stats_method else dict(
            estimated_workspace_bytes=getattr(prepared.plan, 'estimated_bytes', None))
        identity = prepared.build_identity
    finally:
        if owns_plan:
            prepared.plan.close()
    return RFResult(case_sha, digest(dict(case=case, discretization=discretization,
        backend=backend, identity=identity)), backend, 'completed', time=pulse['time'], rf=rf,
        mechanism_rf=mechanism_rf,
        timing=dict(complete_seconds=time.perf_counter()-started,
            preparation_seconds=prepared.preparation_seconds if owns_plan else 0.,
            response_seconds=response_seconds,
            lifecycle='complete' if owns_plan else 'resident_plan'),
        memory=dict(native_stats=stats),
        qualification=dict(precision='mixed' if backend == 'cuda_cpp' else 'python_fp64',
            numerical='not_checked', tx_count=len(transmitters),
            retained_frequencies=len(frequencies), build_identity=identity))
