"""One isolated benchmark session, with preparation and output readiness timed."""
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace
import numpy as np
from .cases import ROOT, make_case
from .manifest import THREAD_ENV, case_descriptor


def validate_environment(root=ROOT):
    import muss
    root = Path(root).resolve()
    if not Path(muss.__file__).resolve().is_relative_to(root / "src"):
        raise RuntimeError("Worker import root does not match this worktree")
    relative = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    if Path(sys.executable).resolve() != (root / ".venv" / relative).resolve():
        raise RuntimeError("Worker interpreter is not the project's uv-managed .venv")
    return dict(process_id=os.getpid(), executable=sys.executable, python=sys.version,
                muss_path=str(Path(muss.__file__).resolve()), platform=platform.platform(),
                threads={name: os.environ.get(name) for name in THREAD_ENV},
                spreading_receiver_pool_max_workers=4)


def hardware_identity():
    identity = dict(cpu=platform.processor(), logical_cpus=os.cpu_count(),
                    cuda_toolkit=os.environ.get("CUDA_HOME"), gpu_query=None)
    executable = shutil.which("nvidia-smi")
    if executable:
        result = subprocess.run([executable, "--query-gpu=name,uuid,driver_version,memory.total",
                                 "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        identity["gpu_query"] = dict(exit_code=result.returncode, stdout=result.stdout.strip(), stderr=result.stderr.strip())
    return identity


def process_memory_snapshot():
    if os.name != "nt":
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return dict(process_peak_rss_bytes=int(peak * (1 if sys.platform == "darwin" else 1024)),
                    process_rss_bytes=None, process_memory_scope="process_lifetime_peak")
    import ctypes
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("page_faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in ("peak_rss", "rss", "peak_paged", "paged", "peak_nonpaged",
                                                "nonpaged", "pagefile", "peak_pagefile", "private")]
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return dict(process_peak_rss_bytes=int(counters.peak_rss), process_rss_bytes=int(counters.rss),
                process_private_bytes=int(counters.private), process_memory_scope="process_lifetime_peak")


def validate_coverage(record):
    return (record["tx_ids"] == record["expected_tx_ids"]
            and record["active_bins"] == record["expected_active_bins"]
            and record["shapes_valid"])


def select_output(firing, outputs):
    if outputs == "all":
        return firing
    return SimpleNamespace(tx=firing.tx, time=firing.time, rf=firing.rf, spectrum=None,
                           component_rf=None, mechanism_rf=None)


class WorkerSession:
    def __init__(self, *, prepare=None, clock=time.perf_counter, emit=None):
        self.prepare = prepare
        self.clock = clock
        self.emit = emit or (lambda event: None)
        self.plan = None
        self.binding = None
        self.plan_serial = 0
        self.calls = 0
        self.output_data = {}
        self.close_seconds = 0.

    def release_plan(self):
        if self.plan is not None:
            started = self.clock()
            plan, self.plan = self.plan, None
            try:
                plan.close()
            finally:
                self.close_seconds += self.clock() - started

    def close(self):
        self.release_plan()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _shape_check(firing, case, outputs, backend):
    ne, n = len(case.scene.ports.centers), case.record.nfft
    m = n * case.policy.frequency_oversample
    real = np.dtype("float64" if backend == "python" else "float32")
    complex_type = np.dtype("complex128" if backend == "python" else "complex64")
    checks = [(firing.rf, (ne, n), real), (firing.time, (n,), np.dtype("float64"))]
    if outputs == "all":
        paths = len(case.scene.paths)
        checks += [(firing.spectrum, (ne, m//2+1), complex_type),
                   (firing.component_rf, (paths, ne, n), real),
                   (firing.mechanism_rf, (3, paths, ne, n), real)]
    return all(isinstance(value, np.ndarray) and value.shape == shape and value.dtype == dtype
               for value, shape, dtype in checks)


def run_case(case, backend, precision, outputs, lifecycle, session, *, qualification=False):
    if ((backend == "python" and precision != "python_fp64")
            or (backend == "cuda_cpp" and precision not in ("mixed", "fp32_execution"))
            or backend not in ("python", "cuda_cpp")):
        raise ValueError("Unknown backend or precision")
    if outputs not in ("rf", "all") or lifecycle not in ("cold", "complete", "resident"):
        raise ValueError("Unknown output selection or lifecycle")
    if lifecycle == "cold" and session.calls:
        raise ValueError("Cold must be the first call in a fresh process")
    descriptor = case_descriptor(case)
    binding = (descriptor["input_sha256"], backend, precision)
    if lifecycle == "resident" and (session.plan is None or session.binding != binding):
        raise ValueError("Resident execution requires a matching prepared plan")
    close_before = session.close_seconds
    if lifecycle != "resident":
        session.release_plan()
    session.output_data = {}
    record = dict(status="failed", case_id=case.case_id, mode=case.mode, backend=backend,
                  precision=precision, outputs=outputs, lifecycle=lifecycle, call_seconds=0.,
                  close_seconds=0., file_io_seconds=0., process_wall_seconds=None,
                  tx_ids=[], expected_tx_ids=list(case.tx_indices), completed_tx=0,
                  expected_tx=len(case.tx_indices), active_bins=[],
                  expected_active_bins=descriptor["active_bins"], shapes_valid=True,
                  output_path=None, stats={}, identity=dict(process_id=os.getpid()), error=None)
    sequence = session.calls
    session.calls += 1
    session.emit(dict(event="call_start", sequence=sequence, lifecycle=lifecycle))
    started = session.clock()
    firings = []
    ready = False
    try:
        if lifecycle != "resident":
            if session.prepare is None:
                if backend == "python":
                    from muss.sim.layered_facet_v2 import prepare_layered_facet_v2
                    prepare = prepare_layered_facet_v2
                else:
                    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
                    prepare = prepare_layered_facet_v2_cuda_cpp
            else:
                prepare = session.prepare
            settings = {} if backend == "python" else dict(precision=precision)
            session.plan = prepare(case.scene, case.record, case.policy, **settings)
            session.binding = binding
            session.plan_serial += 1
        selections = {} if backend == "python" else dict(return_spectrum=outputs == "all")
        for firing in session.plan.iter_fmc(case.tx_indices,
                                            return_components=outputs == "all",
                                            return_mechanisms=outputs == "all", **selections):
            firings.append(select_output(firing, outputs))
            record["tx_ids"].append(int(firing.tx))
            record["completed_tx"] = len(firings)
            session.emit(dict(event="progress", sequence=sequence, completed_tx=len(firings)))
        record["call_seconds"] = session.clock() - started
        record["status"] = "outputs_ready"
        session.emit(dict(event="call_finish", sequence=sequence, record=dict(record)))
        ready = True
        record["active_bins"] = np.asarray(session.plan.active, dtype=np.int64).tolist()
        record["shapes_valid"] = all(_shape_check(f, case, outputs, backend) for f in firings)
        record["identity"]["plan_serial"] = session.plan_serial
        record["status"] = "complete" if validate_coverage(record) else "incomplete"
        for firing in firings:
            selected = ("time", "rf") if outputs == "rf" else ("time", "rf", "spectrum", "component_rf", "mechanism_rf")
            for name in selected:
                session.output_data[f"tx_{firing.tx}_{name}"] = getattr(firing, name)
        sizes = {array.__array_interface__["data"][0]: array.nbytes for array in session.output_data.values()}
        record["stats"] = dict(python_metadata=session.plan.metadata,
                               returned_logical_bytes=sum(array.nbytes for array in session.output_data.values()),
                               retained_unique_array_bytes=sum(sizes.values()), **process_memory_snapshot())
        if backend == "cuda_cpp":
            record["stats"]["cuda_metadata"] = record["stats"].pop("python_metadata")
            record["stats"]["native"] = session.plan.stats()
        if qualification:
            if outputs != "all":
                raise ValueError("Qualification requires every optional output")
            record["firing_diagnostics"] = {str(f.tx): f.metadata.get("path_diagnostics") for f in firings}
            record["component_residuals"] = {str(f.tx): f.metadata["component_sum_relative_error"] for f in firings}
            # These independent queries are outside FMC latency but inside the supervised process budget.
            query_started = session.clock()
            responses = []
            for first in range(0, len(case.tx_indices), case.policy.tx_block):
                batch = case.tx_indices[first:first+case.policy.tx_block]
                responses.append(session.plan.response_block(case.query_frequencies, batch))
            session.output_data["response"] = np.concatenate(responses, axis=2)
            record["query_tx_ids"] = list(case.tx_indices)
            record["query_frequencies"] = case.query_frequencies.tolist()
            record["query_seconds"] = session.clock() - query_started
    except Exception:
        if not ready:
            record["call_seconds"] = session.clock() - started
        record["status"] = "failed"
        record["error"] = traceback.format_exc()
        if backend == "cuda_cpp" and session.plan is not None:
            record["stats"]["native"] = session.plan.stats()
        if not ready:
            session.emit(dict(event="call_finish", sequence=sequence, record=dict(record)))
    if lifecycle == "cold" or record["status"] == "failed":
        session.release_plan()
    record["close_seconds"] = session.close_seconds - close_before
    return record


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def main():
    # The parent assigns the process to its Job Object before releasing this gate.
    request = json.loads(sys.stdin.readline())
    def emit(value):
        print(json.dumps(json_safe(value), allow_nan=False), flush=True)
    try:
        identity = validate_environment(Path(request["root"]))
        identity["hardware"] = hardware_identity()
        case = make_case(request["case_id"], mode=request["mode"])
        descriptor = case_descriptor(case)
        if (descriptor["input_sha256"] != request["input_sha256"] or
                descriptor["active_bins"] != request["expected_active_bins"] or
                descriptor["expected_tx"] != request["expected_tx_ids"]):
            raise RuntimeError("Worker inputs differ from frozen manifest")
        output_dir = Path(request["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)
        with WorkerSession(emit=emit) as session:
            for sequence, lifecycle in enumerate(request["lifecycles"]):
                record = run_case(case, request["backend"], request["precision"], request["outputs"], lifecycle, session,
                                  qualification=request.get("qualification", False))
                record["identity"].update(identity)
                io_start = time.perf_counter()
                if session.output_data:
                    path = output_dir / f"call-{sequence:02d}-{lifecycle}.npz"
                    with path.open("xb") as output:
                        np.savez(output, **session.output_data)
                    record["output_path"] = str(path.resolve())
                record["file_io_seconds"] = time.perf_counter() - io_start
                with (output_dir / f"call-{sequence:02d}-{lifecycle}.json").open("x", encoding="utf-8") as output:
                    json.dump(json_safe(record), output, indent=2, allow_nan=False)
                emit(dict(event="record_saved", sequence=sequence, record=record))
                if record["status"] != "complete":
                    break
        emit(dict(event="session_finish", close_seconds=session.close_seconds))
    except Exception:
        emit(dict(event="fatal", error=traceback.format_exc()))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
