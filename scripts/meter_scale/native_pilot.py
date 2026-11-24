"""Benchmark the installed muss CUDA S operator on the actual SI targets."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

from geometry import target_mesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from s_bvh_campaign.core import json_write, manifest, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--muss", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--level", type=int, default=1)
    parser.add_argument("--order", type=int, default=2)
    parser.add_argument("--ports", type=int, nargs="+", default=[0, 63, 127])
    parser.add_argument("--aperture", type=int, nargs=2, default=[2, 3])
    parser.add_argument("--frequencies", type=float, nargs="+", default=[1.4e6, 2e6, 2.6e6])
    parser.add_argument("--campaign-band", action="store_true",
                        help="evaluate every retained frequency on the 4096 point local clock")
    parser.add_argument("--shapes", nargs="+", default=["sphere", "cylinder", "ovoid"])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(args.muss))
    from muss.sim.layered_facet_v2 import (
        BoundaryScene, BoundaryTarget, Event, Layer, Medium, Path as SoundPath, Ports, Record, V2Policy)
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
    from tools.layered_v2_cpp_validation.bvh_acceptance import environment_identity

    os.environ.update(GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="safe.directory",
                      GIT_CONFIG_VALUE_0=args.muss.resolve().as_posix())
    identity = environment_identity()
    json_write(args.output / "solver.json", identity)
    centers = np.zeros((len(args.ports), 3))
    centers[:, 0] = (np.asarray(args.ports) - 63.5) * .0003
    frequencies = np.array(args.frequencies)
    if args.campaign_band:
        from channels import spectrum
        frequencies=spectrum(4096,1e-8)[1]
    for shape in args.shapes:
        started = time.perf_counter()
        vertices, faces = target_mesh(shape, args.level)
        rows = dict(shape=shape, level=args.level, order=args.order, ports=args.ports,
                    aperture=args.aperture, frequencies_hz=frequencies.tolist(), facets=len(faces),
                    script_sha256=sha256(__file__), precision="mixed", mechanism="surface")
        try:
            body = BoundaryTarget(shape, "water", vertices[faces], "rigid",
                                  topology="closed_convex", features="literal_polyhedron")
            scene = BoundaryScene(
                Medium((Layer("water", 1500., 1000.),), ()),
                Ports(centers, .00025, .010, u=(1, 0, 0), v=(0, 1, 0)),
                (body,), (SoundPath("direct", (Event("scatter", shape),)),))
            record = Record(20e6, 4096, 2e6, bandwidth=60., t0=.00124)
            policy = V2Policy(triangle_order=args.order, edge_order=2, aperture_order=tuple(args.aperture),
                              frequency_block=16, tx_block=min(8, len(centers)),
                              workspace_mb=512., temporal_spreading_order=0,
                              spectral_threshold=1e-8, integration_chunk_size=max(128, args.order**2))
            with prepare_layered_facet_v2_cuda_cpp(
                scene, record, policy, precision="mixed", visibility_algorithm="auto",
                occlusion_scope="target", mechanisms=("surface",)) as plan:
                prepared = time.perf_counter()
                matrix=np.empty((len(centers),len(centers),len(frequencies)),dtype=np.complex64)
                for i in range(0,len(centers),policy.tx_block):
                    tx=tuple(range(i,min(i+policy.tx_block,len(centers))))
                    for fi in range(0,len(frequencies),policy.frequency_block):
                        block=frequencies[fi:fi+policy.frequency_block]
                        matrix[i:i+len(tx),:,fi:fi+len(block)]=plan.response_block(block,tx)[0,0]
                rows.update(prepare_seconds=prepared-started, response_seconds=time.perf_counter()-prepared,
                            metadata=plan.metadata, stats=plan.stats(), status="completed")
                if not np.isfinite(matrix).all():
                    raise ArithmeticError("nonfinite production response")
                np.save(args.output / (shape + "-H.npy"), matrix)
        except Exception:
            rows.update(status="failed", traceback=traceback.format_exc())
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes
            class ProcessMemory(ctypes.Structure):
                _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                    (field, ctypes.c_size_t) for field in
                    ("peak", "working", "pqp", "pq", "npqp", "npq", "page", "peakpage")]
            memory = ProcessMemory()
            memory.size = ctypes.sizeof(memory)
            if ctypes.windll.psapi.GetProcessMemoryInfo(
                    ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(memory), memory.size):
                rows["process_lifetime_peak_working_set_bytes"] = memory.peak
        json_write(args.output / (shape + ".json"), rows)
        print(shape, rows["status"], rows.get("response_seconds"), rows.get("traceback", ""), flush=True)
    manifest(args.output)


if __name__ == "__main__":
    main()
