"""muss facet-KA sphere RF ladder: the KA-side counterpart of the bempp benchmark.

Task contract (frozen, tools/facet_v2_validation): qualification_case()
Q-sphere-ka5 -- group-B array (32 elem, pitch .0006), depth .012 m, ka=5 at
fc=750 kHz (radius 1.59155 mm), nfft=256, weights 1/32, 149 active bins.
Mesh ladder: icosahedron subdivision 20*4**L faces, L=0..5 (muss's own mesh
family; NOT aligned with bempp's regular_sphere ladder -- Q7: align geometry/
frequencies/array/physics/hardware, not mesh files).

Engine time convention (mirrors the bempp side's staged accounting):
  preparation_seconds  plan build (the "assembly" analog)
  response_seconds     response_block sweep over all frequencies x transmitters
                       (= solve + field evaluation), then RF synthesis.
3 repeats per cell, median + [min, max] (supplemental S10 convention).

Backends: cuda_cpp (mixed precision, the production path). python_fp64 is the
CPU reference -- correctness anchoring only, never an efficiency-table row.

Provenance: build identity comes from the server's _sim_cuda_cpp_build.json
(NATIVE tools/facet_v2_validation/native.py validate_build hardcodes a Windows
CUDA 11.5 toolkit path and cannot run here). Every receipt carries muss's own
case/discretization digests plus the build manifest sha256.

Usage (server, muss venv):
  MUSS_ROOT=~/muss MUSS_BENCH_OUT=~/muss-benchmark/<date> \
      python run_muss_sphere_rf.py campaign --levels 0 1 2 3 4 5 --repeats 3
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
OUTPUT = Path(os.environ.get("MUSS_BENCH_OUT", "~/muss-benchmark")).expanduser()
MESH_LEVELS = {f"L{level}": level for level in range(6)}  # 20*4**level faces


def muss_imports():
    muss_root = Path(os.environ.get("MUSS_ROOT", "~/muss")).expanduser()
    for entry in (str(muss_root / "src"), str(muss_root / "tools"), str(muss_root)):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    return muss_root


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".pending.json")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def environment():
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                          "--format=csv,noheader"], capture_output=True, text=True,
                         check=True).stdout.strip()
    cpu = subprocess.run(["sh", "-c", "lscpu | grep 'Model name'"],
                         capture_output=True, text=True, check=True).stdout.split(":", 1)[-1].strip()
    muss_root = muss_imports()
    build_path = muss_root / "src/muss/sim/_sim_cuda_cpp_build.json"
    build = json.loads(build_path.read_text(encoding="utf-8")) if build_path.exists() else None
    probe = subprocess.run(["sh", "-c", "git describe --always --dirty 2>/dev/null"],
                           capture_output=True, text=True, cwd=muss_root).stdout.strip()
    return dict(cpu=cpu, logical_processors=os.cpu_count(), gpu=gpu,
                python=sys.version, executable=sys.executable, platform=platform.platform(),
                muss_root=str(muss_root), muss_git=probe,
                build_manifest=build, build_manifest_sha256=sha(build_path) if build else None,
                runner_sha256=sha(__file__),
                started_local=time.strftime("%Y-%m-%dT%H:%M:%S%z"))


def _peak_gpu_sampler(stop, holder):
    """Poll nvidia-smi used-memory into holder[0] (thread target)."""
    peak = 0
    while not stop.is_set():
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                                  "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10).stdout.strip()
            peak = max(peak, int(out.splitlines()[0]))
        except (subprocess.SubprocessError, ValueError, IndexError):
            pass
        stop.wait(2.0)
    holder[0] = peak


def _peak_host_rss_kib():
    """Kernel-maintained peak RSS (VmHWM) from /proc; None off-Linux."""
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    except OSError:
        pass
    return None


def surface_component(mechanisms, labels):
    labels = tuple(labels)
    if len(labels) != len(mechanisms) or labels.count('surface') != 1:
        raise ValueError('Production labels must identify one surface')
    return mechanisms[labels.index('surface')]


def coherent_response(response, source_weights):
    response = np.asarray(response, dtype=np.complex128)
    if response.ndim != 5 or response.shape[1] != 1 or not np.isfinite(response).all():
        raise ValueError('Invalid production response')
    return np.einsum('ptjrf,j->prf', response, source_weights)


def validate_native_ports(contract, points, weights):
    for key in ('tx_nodes_m', 'rx_nodes_m'):
        expected = np.asarray(contract[key], float)
        if expected.shape != np.shape(points) or not np.allclose(expected, points, rtol=0, atol=1e-15):
            raise ValueError('Production aperture nodes differ: '+key)
    if not np.allclose(contract['aperture_weights'], weights, rtol=0, atol=1e-15):
        raise ValueError('Production aperture weights differ')


def matched_execution_inputs(muss_root):
    from rf_benchmark.identity import file_identities, runtime_build_identity
    build_path=muss_root/'src/muss/sim/_sim_cuda_cpp_build.json'
    manifest=json.loads(build_path.read_text(encoding='utf-8'))
    files={'runner':Path(__file__),'contract':ROOT.parent/'rf_benchmark/contract.py',
           'identity':ROOT.parent/'rf_benchmark/identity.py'}
    for path in (muss_root/'src/muss/sim').glob('*layered_facet*.py'):
        files['muss/'+path.name]=path
    files['muss/target_mesh']=muss_root/'tools/facet_v2_validation/geometry.py'
    for relative in manifest.get('native_source_sha256',{}):
        files['muss/'+relative]=muss_root/relative
    source=dict(files=file_identities(files))
    extensions={p.name:p for p in (muss_root/'src/muss/sim').glob('_sim_cuda_cpp_native*') if p.is_file()}
    build=runtime_build_identity(('numpy','scipy'),extensions)
    build.update(native_build_manifest=manifest,native_build_manifest_sha256=sha(build_path))
    return source,build


def matched_worker(level, directory, contract, settings):
    """Return S while timing the complete existing public three-mechanism API."""
    sys.path.insert(0, str(ROOT.parent))
    from rf_benchmark.contract import validate_contract, settings_digest, synthesize_scattered
    from rf_benchmark.identity import (capture_execution_identity, assert_expected_identity,
                                      assert_source_build_unchanged)
    validate_contract(contract)
    if contract['geometry'].get('kind') != 'sphere' or contract['geometry'].get('boundary') != 'rigid':
        raise ValueError('Matched KA supports only a rigid sphere')
    settings = dict(settings or {})
    level = int(settings.get('mesh_level', level))
    settings.setdefault('mesh_level', level)
    if settings.get('backend', 'cuda_cpp') != 'cuda_cpp':
        raise ValueError('Matched KA requires cuda_cpp; no fallback')
    precision = settings.get('precision', 'mixed')
    muss_root = muss_imports()
    from types import SimpleNamespace
    from facet_v2_validation.geometry import target_mesh
    from muss.sim.layered_facet_v2 import (BoundaryScene, BoundaryTarget, Event, Layer,
        Medium, Path as AcousticPath, Ports, Record, V2Policy)
    from muss.sim._layered_facet_integral import aperture_rule
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    geometry, medium, array = (contract[k] for k in ('geometry', 'medium', 'array'))
    transform = np.eye(4)
    transform[:3, 3] = geometry['center_m']
    mesh_started = time.perf_counter()
    vertices, faces = target_mesh(SimpleNamespace(shape='sphere', radius=geometry['radius_m'],
                                                target_transform=transform), level)
    mesh_seconds = time.perf_counter()-mesh_started
    ports = Ports(np.asarray(array['centers_m']), array['width_m'], array['height_m'])
    aperture_order = tuple(array['aperture_order'])
    validate_native_ports(contract, *aperture_rule(ports, aperture_order))
    if 'aperture_order' in settings and tuple(settings['aperture_order']) != aperture_order:
        raise ValueError('Settings cannot override frozen aperture')
    scene = BoundaryScene(Medium((Layer('fluid', medium['c0_m_s'], medium['rho0_kg_m3']),), ()),
        ports, (BoundaryTarget('target', 'fluid', vertices[faces], 'rigid',
            topology='closed_convex', features='literal_polyhedron'),),
        (AcousticPath('direct', (Event('scatter', 'target'),)),))
    fc = contract['center_frequency_hz']
    record = Record(contract['sampling_hz'], contract['fft_size'], fc, bandwidth=60.,
                    t0=float(contract['time_s'][0]))
    controls = dict(triangle_order=4, edge_order=8, frequency_block=8, tx_block=2,
                    workspace_mb=512., temporal_spreading_order=0, spectral_threshold=1e-8)
    for key in tuple(controls)+('integration_chunk_size',):
        if key in settings:
            controls[key] = settings[key]
    policy = V2Policy(aperture_order=aperture_order, **controls)
    frequencies = np.asarray(contract['frequencies_hz'])
    source_weights = np.asarray(contract['source_weights'])
    mechanisms = np.zeros((3, array['elements'], len(frequencies)), complex)
    source_identity,build_identity=matched_execution_inputs(muss_root)
    execution_identity=capture_execution_identity(source_identity,build_identity,
                                                   policy=settings.get('execution_policy'))
    assert_expected_identity(execution_identity)
    started = time.perf_counter()
    plan = prepare_layered_facet_v2_cuda_cpp(scene, record, policy, precision=precision)
    prepared = time.perf_counter()
    try:
        labels = tuple(plan._prepared.metadata['mechanism_labels'])
        surface_component(mechanisms, labels)
        transmitters = tuple(range(array['elements']))
        for first in range(0, len(frequencies), policy.frequency_block):
            block = frequencies[first:first+policy.frequency_block]
            for begin in range(0, len(transmitters), policy.tx_block):
                batch = transmitters[begin:begin+policy.tx_block]
                response = plan.response_block(block, batch)
                if response.shape != (3, 1, len(batch), array['elements'], len(block)):
                    raise ValueError('Changed production response shape')
                mechanisms[:, :, first:first+len(block)] += coherent_response(response, source_weights[list(batch)])
        responded = time.perf_counter()
        H_sc = np.array(surface_component(mechanisms, labels), copy=True)
        D_sc = np.array(synthesize_scattered(H_sc, contract), copy=True)
        if not np.isfinite(D_sc).all():
            raise ValueError('Nonfinite synthesized RF')
        ready = time.perf_counter()
        stats_started = time.perf_counter()
        stats = plan.stats()
        stats_seconds = time.perf_counter()-stats_started
    finally:
        close_started = time.perf_counter()
        plan.close()
        close_seconds = time.perf_counter()-close_started
    stages = dict(preparation_seconds=prepared-started, response_seconds=responded-prepared,
                  synthesis_seconds=ready-responded, mesh_seconds=mesh_seconds,
                  stats_seconds=stats_seconds, close_seconds=close_seconds)
    assert_source_build_unchanged(execution_identity,*matched_execution_inputs(muss_root))
    np.savez_compressed(directory/'response.npz', H_sc=H_sc, D_sc=D_sc,
                        mechanism_H=mechanisms, frequencies=frequencies, time=np.asarray(contract['time_s']))
    build_path = muss_root/'src/muss/sim/_sim_cuda_cpp_build.json'
    build = json.loads(build_path.read_text(encoding='utf-8'))
    source_paths = ['src/muss/sim/layered_facet_v2_cuda_cpp.py',
                    'src/muss/sim/_layered_facet_v2_cpp_inputs.py',
                    'src/muss/sim/_layered_facet_v2_cpp_prepare.py']
    result = dict(status='completed', case_sha256=contract['case_sha256'],
        execution_identity=execution_identity,
        settings_sha256=settings_digest(settings), settings=settings, backend='cuda_cpp',
        component='S', mechanism_label='surface', executed_components=list(labels),
        cost_scope='complete public API preparation and background/surface/fringe response; S RF synthesis',
        mesh_level=level, faces=len(faces), vertices=len(vertices), precision=precision,
        executed_settings=dict(controls, aperture_order=list(aperture_order),
                               mesh_level=level, backend='cuda_cpp', precision=precision),
        sphere_radius_m=geometry['radius_m'], rf_seconds=ready-started, stages=stages,
        native_stats=stats, peak_host_rss_kib=_peak_host_rss_kib(),
        source_sha256={p: sha(muss_root/p) for p in source_paths},
        runner_sha256=sha(__file__), build_manifest=build,
        build_manifest_sha256=sha(build_path), response_sha256=sha(directory/'response.npz'))
    write_json(directory/'result.json', result)
    print(json.dumps(dict(status=result['status'], faces=len(faces), rf_seconds=result['rf_seconds'])), flush=True)
    return result


def worker(level, directory, *, contract=None, settings=None):
    if contract is not None:
        try:
            return matched_worker(level, directory, contract, settings)
        except Exception as exc:
            import traceback
            sys.path.insert(0, str(ROOT.parent))
            from rf_benchmark.contract import settings_digest
            write_json(Path(directory)/'result.json', dict(status='failed',
                backend='cuda_cpp', component='S', case_sha256=contract.get('case_sha256'),
                settings=settings or {}, settings_sha256=settings_digest(settings or {}),
                exception_type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc()))
            raise
    """One timing run: fresh process per run (no resident-plan carryover)."""
    muss_root = muss_imports()
    directory.mkdir(parents=True, exist_ok=True)
    from facet_v2_validation.contracts import qualification_case
    from facet_v2_validation.rf import make_pulse
    from facet_v2_validation.geometry import target_mesh

    case = qualification_case()
    level = int(level)
    started = time.perf_counter()
    import threading
    stop = threading.Event()
    gpu_peak = [0]
    gpu_thread = threading.Thread(target=_peak_gpu_sampler, args=(stop, gpu_peak), daemon=True)
    gpu_thread.start()
    vertices, faces = target_mesh(case, level)
    pulse = make_pulse(case)
    frequencies = pulse["frequencies"][pulse["active_bins"]]
    # Geometry-contract guard (bempp side learned this the hard way): the ladder
    # sphere is the ka=5 contract sphere; record radius + swept ka in the receipt.
    center = case.target_transform[:3, 3]
    measured_radius = float(np.max(np.linalg.norm(vertices - center, axis=1)))
    contract_radius = case.radius
    ka_range = [float(2 * np.pi * frequencies[0] / case.c0 * contract_radius),
                float(2 * np.pi * frequencies[-1] / case.c0 * contract_radius)]
    if abs(measured_radius - contract_radius) > 1e-12 * contract_radius:
        raise ValueError(f"Mesh radius {measured_radius} violates contract {contract_radius}")

    # Inline prepare (facet_v2_validation.native.prepare_native calls
    # validate_build(), which hardcodes a Windows CUDA 11.5 toolkit path and
    # cannot run on this server; identity comes from _sim_cuda_cpp_build.json).
    from facet_v2_validation.contracts import Discretization, case_digest, digest
    discretization = Discretization()
    from muss.sim.layered_facet_v2 import (
        BoundaryScene, BoundaryTarget, Event, Layer, Medium, Path as AcousticPath,
        Ports, Record, V2Policy,
    )
    centers = np.zeros((case.array.elements, 3))
    centers[:, 0] = (np.arange(case.array.elements) - (case.array.elements - 1) / 2) * case.array.pitch
    scene = BoundaryScene(
        Medium((Layer("fluid", case.c0, case.rho0),), ()),
        Ports(centers, case.array.width, case.array.height),
        (BoundaryTarget("target", "fluid", vertices[faces], "rigid",
                        topology="closed_convex", features="literal_polyhedron"),),
        (AcousticPath("direct", (Event("scatter", "target"),)),))
    record = Record(case.record.fs, 2 * case.record.nfft, case.record.fc,
                    bandwidth=60., t0=case.record.t0)
    policy = V2Policy(triangle_order=discretization.triangle_order,
                      edge_order=discretization.edge_order,
                      aperture_order=tuple(discretization.aperture_order),
                      frequency_block=discretization.frequency_block,
                      tx_block=discretization.tx_block,
                      workspace_mb=discretization.workspace_mb,
                      temporal_spreading_order=0,
                      spectral_threshold=min(discretization.spectral_threshold * .01, 1e-8))
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
    prep_started = time.perf_counter()
    plan = prepare_layered_facet_v2_cuda_cpp(scene, record, policy, precision="mixed")
    preparation_seconds = time.perf_counter() - prep_started
    try:
        response_started = time.perf_counter()
        transmitters = tuple(range(case.array.elements))
        mechanisms = np.zeros((3, case.array.elements, len(frequencies)), dtype=np.complex128)
        for first in range(0, len(frequencies), discretization.frequency_block):
            block = frequencies[first:first + discretization.frequency_block]
            for start in range(0, len(transmitters), discretization.tx_block):
                batch = transmitters[start:start + discretization.tx_block]
                response = plan.response_block(block, batch)
                expected = (3, 1, len(batch), case.array.elements, len(block))
                if response.shape != expected or not np.isfinite(response).all():
                    raise RuntimeError("Public v2 output contract or finite-value failure")
                coherent = np.einsum("ptjrf,j->prf", response.astype(np.complex128),
                                     case.source_weights[list(batch)])
                mechanisms[:, :, first:first + len(block)] += coherent
        response_seconds = time.perf_counter() - response_started
        from facet_v2_validation.rf import synthesize
        mechanism_rf = synthesize(mechanisms, pulse, pulse["time"])
        rf = mechanism_rf.sum(axis=0)
        stats_method = getattr(plan, "stats", None)
        stats = stats_method() if stats_method else {}
    finally:
        plan.close()

    stages = {"preparation_seconds": preparation_seconds,
              "response_seconds": response_seconds,
              "synthesis_seconds": time.perf_counter() - response_started - response_seconds,
              "engine_seconds": preparation_seconds + response_seconds}
    np.savez_compressed(directory / "response.npz", rf=rf, mechanism_rf=mechanism_rf,
                        frequencies=frequencies, time=pulse["time"])
    build_path = muss_root / "src/muss/sim/_sim_cuda_cpp_build.json"
    build = json.loads(build_path.read_text(encoding="utf-8")) if build_path.exists() else None
    stop.set()
    gpu_thread.join(timeout=15)
    result = dict(stages=stages, mesh_level=level, faces=len(faces), vertices=len(vertices),
                  sphere_radius_m=contract_radius, ka_range=ka_range,
                  case_sha256=case_digest(case),
                  discretization_sha256=digest(discretization),
                  backend="cuda_cpp", precision="mixed",
                  build_manifest_sha256=sha(build_path) if build else None,
                  source_revision=build.get("source_revision") if build else None,
                  source_dirty=build.get("source_dirty") if build else None,
                  native_stats=stats,
                  peak_host_rss_kib=_peak_host_rss_kib(),
                  peak_gpu_mib=gpu_peak[0],
                  response_sha256=sha(directory / "response.npz"),
                  wall_seconds=time.perf_counter() - started)
    write_json(directory / "result.json", result)
    print(json.dumps({k: result[k] for k in ("mesh_level", "faces", "stages")}), flush=True)


def campaign(levels, repeats):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not (OUTPUT / "environment.json").exists():
        write_json(OUTPUT / "environment.json", environment())
    results = []
    failed_cells = []
    for case in levels:
        for repeat in range(1, repeats + 1):
            directory = OUTPUT / f"L{case}-cuda_cpp-{repeat}"
            directory.mkdir(parents=True, exist_ok=True)
            if not (directory / "process.json").exists():
                print(f"START {directory.name}", flush=True)
                tick = time.perf_counter()
                argv = [sys.executable, "-B", str(Path(__file__).resolve()), "worker",
                        "--level", case, "--directory", str(directory)]
                try:
                    with (directory / "stdout.txt").open("w", encoding="utf-8") as out, \
                            (directory / "stderr.txt").open("w", encoding="utf-8") as err:
                        child = subprocess.run(argv, stdout=out, stderr=err,
                                               timeout=24 * 3600)
                    exit_code = child.returncode
                except subprocess.TimeoutExpired:
                    exit_code = -9
                stderr_tail = ""
                try:
                    stderr_tail = (directory / "stderr.txt").read_text(encoding="utf-8")[-2000:]
                except OSError:
                    pass
                write_json(directory / "process.json",
                           dict(process_seconds=time.perf_counter() - tick,
                                exit_code=exit_code, stderr_tail=stderr_tail))
            process = json.loads((directory / "process.json").read_text(encoding="utf-8"))
            if process["exit_code"] != 0:
                print(f"FAIL {directory.name}: exit={process['exit_code']}", flush=True)
                failed_cells.append(dict(case=f"L{case}", backend="cuda_cpp", repeat=repeat,
                                         status="failed", exit_code=process["exit_code"],
                                         stderr_tail=process.get("stderr_tail", "")[-500:]))
                results.append(dict(case=f"L{case}", backend="cuda_cpp", repeat=repeat,
                                    status="failed", exit_code=process["exit_code"]))
                write_json(OUTPUT / "runs.json", results)
                continue
            row = json.loads((directory / "result.json").read_text(encoding="utf-8"))
            if sha(directory / "response.npz") != row["response_sha256"]:
                raise ValueError("Changed raw timing response")
            row.update(process, repeat=repeat, case=f"L{case}")
            results.append(row)
            write_json(OUTPUT / "runs.json", results)
            print(f"DONE {directory.name}: engine={row['stages']['engine_seconds']:.3f}s",
                  flush=True)
    summary = []
    for case in levels:
        selected = [r for r in results if r.get("case") == f"L{case}"
                    and r.get("status") != "failed"]
        if len(selected) == repeats:
            item = dict(case=f"L{case}", backend="cuda_cpp", status="ok")
            values = np.array([r["stages"]["engine_seconds"] for r in selected], float)
            item["engine_seconds"] = float(np.median(values))
            item["engine_range"] = [float(values.min()), float(values.max())]
        elif selected:
            item = dict(case=f"L{case}", backend="cuda_cpp", status="partial",
                        completed_repeats=len(selected))
        else:
            item = dict(case=f"L{case}", backend="cuda_cpp", status="na",
                        reason=next((f.get("stderr_tail", "worker failure")[-120:]
                                     for f in failed_cells if f["case"] == f"L{case}"),
                                    "worker failure"))
        summary.append(item)
    write_json(OUTPUT / "summary.json", summary)
    if failed_cells:
        write_json(OUTPUT / "failed_cells.json", failed_cells)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("worker", "campaign"))
    parser.add_argument("--level", default="1")
    parser.add_argument("--levels", nargs="*", default=[str(v) for v in range(6)])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--contract", type=Path)
    parser.add_argument("--settings", type=Path)
    args = parser.parse_args()
    if args.mode == "worker":
        if args.contract:
            sys.path.insert(0, str(ROOT.parent))
            from rf_benchmark.contract import load_contract
            request = load_contract(args.contract)
            settings = json.loads(args.settings.read_text(encoding='utf-8')) if args.settings else {}
            worker(args.level, args.directory.resolve(), contract=request, settings=settings)
        else:
            if args.settings:
                parser.error('--settings requires --contract')
            worker(args.level, args.directory.resolve())
    else:
        campaign(args.levels, args.repeats)
