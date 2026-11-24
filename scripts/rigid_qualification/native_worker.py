"""Frozen native full directed-matrix qualification, with resumable blocks."""
import argparse
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import time

import numpy as np

from bridge_common import SOURCE, DATA, case_pulse, emit
from muss.sim.layered_facet_v2 import (
    BoundaryScene, BoundaryTarget, Event, Layer, Medium, Path as AcousticPath,
    Ports, Record, V2Policy, compile_boundary,
)
from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
from tools.facet_v2_ka_mesh import rotation
from tools.facet_v2_validation.contracts import case_digest, digest, file_digest, json_value
from tools.facet_v2_validation.geometry import port_rule, target_mesh
from tools.facet_v2_validation.native import validate_build


def memory():
    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (key, ctypes.c_size_t) for key in ("peak", "working", "pp", "p", "pn", "n", "page", "pagepeak")]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    process = ctypes.windll.kernel32.GetCurrentProcess()
    if not ctypes.windll.psapi.GetProcessMemoryInfo(wintypes.HANDLE(process), ctypes.byref(counters), counters.cb):
        raise OSError("Cannot measure process memory")
    return {"peak_host_working_set_bytes": int(counters.peak),
            "current_host_working_set_bytes": int(counters.working)}


def save_json(path, row):
    row.update(memory())
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(json_value(row), indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)
    if "BRIDGE_JOB" in os.environ:
        job_receipt = Path(os.environ["BRIDGE_JOB"])/"native-receipt.json"
        job_receipt.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")


def save_partial(path, values, done, identity):
    temporary = path.with_suffix(".tmp.npz")
    np.savez(temporary, values=values, done=done, identity=np.array(identity))
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case_key", choices=("p2", "p5", "cyl"))
    parser.add_argument("surface_order", type=int)
    parser.add_argument("edge_order", type=int)
    parser.add_argument("--frequency-block", type=int, default=32)
    parser.add_argument("--tx-block", type=int, default=8)
    args = parser.parse_args()
    started = time.perf_counter()
    key, q, edge = args.case_key, args.surface_order, args.edge_order
    case, pulse, frequencies = case_pulse(key)
    assert len(frequencies) == 149 and case.array.elements == 32
    assert np.allclose(case.source_weights, np.full(32, 1/32), atol=0, rtol=0)
    stem = f"{key}-native-s{q}-e{edge}"
    output = DATA / (stem + ".npz")
    receipt = DATA / (stem + "-receipt.json")
    partial = DATA / (stem + "-partial.npz")
    identity = validate_build(root=SOURCE)
    row = dict(status="initializing", case_key=key, surface_order=q, edge_order=edge,
               case_sha256=case_digest(case), build_identity=identity,
               worker_sha256=file_digest(Path(__file__)), block_seconds=[],
               tx_block=args.tx_block, frequency_block=args.frequency_block,
               python_executable=os.path.realpath(os.sys.executable))
    centers = np.zeros((32, 3))
    centers[:, 0] = (np.arange(32)-15.5)*case.array.pitch
    u, v = np.eye(3)[:2]
    if key == "cyl":
        mesh = SOURCE / "examples/data/facet-v2-20261031-ka-convergence-a/finite-cylinder-hull-G4/arrays.npz"
        with np.load(mesh, allow_pickle=False) as archive:
            vertices = archive["vertices"] * case.radius
            faces = archive["faces"]
            assert np.array_equal(archive["frequencies"], frequencies)
        row["mesh_archive_sha256"] = file_digest(mesh)
        rot = rotation()
        centers = (centers-[0, 0, .012]) @ rot
        u, v = u @ rot, v @ rot
        expected, _ = port_rule(case, (2, 2))
        axis = np.array([-1., 1.])/np.sqrt(3)
        dx, dy = np.meshgrid(axis*case.array.width/2, axis*case.array.height/2, indexing="ij")
        actual = centers[:, None, :]+dx.ravel()[None, :, None]*u+dy.ravel()[None, :, None]*v
        row["array_world_roundtrip_m"] = float(np.max(abs(actual @ rot.T+[0, 0, .012]-expected)))
        assert row["array_world_roundtrip_m"] < 1e-16
        row["frame"] = "target_body_same_ports_and_facets"
    else:
        vertices, faces = target_mesh(case, 1)
        row["frame"] = "world"
    triangles = vertices[faces]
    row["input_sha256"] = digest(dict(vertices=vertices, faces=faces, centers=centers, u=u, v=v,
                                     frequencies=frequencies, case=case, surface_order=q, edge_order=edge))
    row["triangles"] = len(faces)
    used = np.unique(triangles.reshape(-1, 3), axis=0)
    tolerance = 128*np.finfo(float).eps*max(np.linalg.norm(np.ptp(used, axis=0)), np.max(abs(used)), 1e-8)
    normals = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    violation = np.array([np.max((used-t[0]) @ n) for t, n in zip(triangles, normals)])
    row.update(maximum_support_violation_m=float(violation.max()), convexity_tolerance_m=float(tolerance),
               vertices_outside_plane_count=int(np.sum(violation > tolerance)))
    save_json(receipt, row)
    tick = time.perf_counter()
    body = BoundaryTarget("target", "fluid", triangles, "rigid", topology="closed_convex", features="literal_polyhedron")
    boundary = compile_boundary(body)
    row.update(geometry_seconds=time.perf_counter()-tick, physical_or_literal_edges=len(boundary.edges.ends))
    scene = BoundaryScene(Medium((Layer("fluid", case.c0, case.rho0),), ()),
                          Ports(centers, case.array.width, case.array.height, u=u, v=v), (body,),
                          (AcousticPath("direct", (Event("scatter", "target"),)),))
    record = Record(case.record.fs, 2*case.record.nfft, case.record.fc, bandwidth=60., t0=0.)
    policy = V2Policy(triangle_order=q, edge_order=edge, aperture_order=(2, 2),
                      frequency_block=args.frequency_block, tx_block=args.tx_block,
                      workspace_mb=512., temporal_spreading_order=0, spectral_threshold=1e-8,
                      integration_chunk_size=max(64, q*q))
    nf = (149+args.frequency_block-1)//args.frequency_block
    nt = (32+args.tx_block-1)//args.tx_block
    values = np.zeros((3, 32, 32, 149), dtype=np.complex128)
    done = np.zeros((nf, nt), dtype=bool)
    resume_identity = digest(dict(input=row["input_sha256"], build=identity, policy=policy))
    if partial.exists():
        with np.load(partial, allow_pickle=False) as old:
            assert str(old["identity"]) == resume_identity
            values[:], done[:] = old["values"], old["done"]
    row["resumed_blocks"] = int(done.sum())
    tick = time.perf_counter()
    plan = prepare_layered_facet_v2_cuda_cpp(scene, record, policy, precision="mixed")
    row["prepare_seconds"] = time.perf_counter()-tick
    try:
        row["status"] = "running"
        save_json(receipt, row)
        for fi, first in enumerate(range(0, 149, args.frequency_block)):
            freq = frequencies[first:first+args.frequency_block]
            for ti, start in enumerate(range(0, 32, args.tx_block)):
                if done[fi, ti]:
                    continue
                tx = tuple(range(start, min(start+args.tx_block, 32)))
                tick = time.perf_counter()
                result = np.asarray(plan.response_block(freq, tx))
                elapsed = time.perf_counter()-tick
                assert result.shape == (3, 1, len(tx), 32, len(freq)) and np.isfinite(result).all()
                assert np.count_nonzero(result[0]) == 0, "Single scatter background must be zero"
                values[:, start:start+len(tx), :, first:first+len(freq)] = result[:, 0]
                done[fi, ti] = True
                save_partial(partial, values, done, resume_identity)
                row["block_seconds"].append(dict(tx_first=start, frequency_first=first, seconds=elapsed))
                row["completed_blocks"] = int(done.sum())
                row["native_stats"] = json_value(plan.stats())
                row["elapsed_seconds"] = time.perf_counter()-started
                save_json(receipt, row)
                print(f"{stem} block {done.sum()}/{done.size}: {elapsed:.3f}s", flush=True)
        assert done.all()
        if key == "cyl":
            emit(output, key, S=values[1])
        else:
            emit(output, key, S=values[1], E=values[2])
        row.update(status="completed", output_sha256=file_digest(output),
                   elapsed_seconds=time.perf_counter()-started,
                   response_seconds=sum(block["seconds"] for block in row["block_seconds"]),
                   background_nonzero_count=int(np.count_nonzero(values[0])))
        row["surface_reciprocity_relative"] = float(np.linalg.norm(values[1]-values[1].transpose(1, 0, 2))/np.linalg.norm(values[1]))
        save_json(receipt, row)
        print(json.dumps(json_value(row)), flush=True)
    finally:
        plan.close()


if __name__ == "__main__":
    main()
