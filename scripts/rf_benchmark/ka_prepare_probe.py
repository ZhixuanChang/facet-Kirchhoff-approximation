"""Bounded, prepare-only L5 diagnostic; run under the shared external GPU lock."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback
import resource
import signal
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workspace-mb', type=float, default=4096.)
    args = parser.parse_args()
    root = Path(os.environ.get('MUSS_ROOT', '~/muss')).expanduser()
    for p in (root/'src', root/'tools', root):
        sys.path.insert(0, str(p))
    available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:')))*1024
    if args.workspace_mb*1024**2 > available-4*1024**3:
        raise RuntimeError('Requested diagnostic workspace leaves less than 4 GiB host reserve')
    from facet_v2_validation.contracts import qualification_case
    from facet_v2_validation.geometry import target_mesh
    from muss.sim.layered_facet_v2 import (BoundaryScene, BoundaryTarget, Event, Layer,
        Medium, Path as AcousticPath, Ports, Record, V2Policy)
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
    case = qualification_case()
    vertices, faces = target_mesh(case, 5)
    centers = np.zeros((32, 3))
    centers[:, 0] = (np.arange(32)-15.5)*case.array.pitch
    scene = BoundaryScene(Medium((Layer('fluid', case.c0, case.rho0),), ()),
        Ports(centers, case.array.width, case.array.height),
        (BoundaryTarget('target', 'fluid', vertices[faces], 'rigid',
                        topology='closed_convex', features='literal_polyhedron'),),
        (AcousticPath('direct', (Event('scatter', 'target'),)),))
    policy = V2Policy(triangle_order=2, edge_order=2, aperture_order=(4, 8),
        frequency_block=1, tx_block=1, workspace_mb=args.workspace_mb,
        integration_chunk_size=512, temporal_spreading_order=0, spectral_threshold=1e-8)
    record = Record(case.record.fs, 512, case.record.fc, bandwidth=60., t0=case.record.t0)
    result = dict(level=5, faces=len(faces), aperture_order=[4,8], triangle_order=2,
        edge_order=2, workspace_mb=args.workspace_mb, available_host_bytes=available,
        host_reserve_bytes=4*1024**3, purpose='minimal preparation only; no H/RF qualification')
    plan = None
    started = time.perf_counter()
    def expired(signum, frame):
        raise TimeoutError('Preparation diagnostic exceeded 180 second budget')
    signal.signal(signal.SIGALRM, expired)
    signal.alarm(180)
    try:
        plan = prepare_layered_facet_v2_cuda_cpp(scene, record, policy, precision='mixed')
        result.update(status='completed', native_stats=plan.stats())
    except Exception as exc:
        result.update(status='failed', exception_type=type(exc).__name__, message=str(exc),
                      traceback=traceback.format_exc())
    finally:
        signal.alarm(0)
        result['preparation_seconds'] = time.perf_counter()-started
        result['peak_host_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if plan is not None:
            plan.close()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
