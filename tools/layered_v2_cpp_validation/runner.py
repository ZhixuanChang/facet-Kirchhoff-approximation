"""Bound complete-call benchmarks and charge all process time to a durable budget."""
import argparse
from contextlib import contextmanager
import ctypes
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time
import traceback
import uuid
from .cases import ROOT, make_case
from .manifest import THREAD_ENV, _digest, _json_bytes, case_descriptor
from .worker import json_safe, validate_coverage


def load_manifest(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    digest = payload.pop("manifest_sha256")
    if _digest(_json_bytes(payload)) != digest:
        raise ValueError("Manifest digest mismatch")
    payload["manifest_sha256"] = digest
    for identity in (payload["oracle"]["source_sha256"], payload["harness_sha256"], payload.get("execution_sha256", {})):
        for relative, expected in identity.items():
            source = (ROOT / relative).resolve()
            if not source.is_relative_to(ROOT) or _digest(source.read_bytes()) != expected:
                raise ValueError(f"Frozen source identity mismatch: {relative}")
    for entry in payload["cases"]:
        current = case_descriptor(make_case(entry["case_id"], mode=entry["mode"]))
        if current != entry:
            raise ValueError(f"Frozen case mismatch: {entry['case_id']}/{entry['mode']}")
    return payload


def _atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name("." + uuid.uuid4().hex[:16] + ".tmp")
    with temporary.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(json_safe(value), output, indent=2, allow_nan=False)
        output.flush()
        os.fsync(output.fileno())
    for attempt in range(21):
        try:
            os.replace(temporary, path)
            break
        except PermissionError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 20:
                raise
            # Windows readers can briefly deny replacement without changing the file ACL.
            time.sleep(.025)


@contextmanager
def _budget_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(path.suffix + ".lock").open("a+b") as lock:
        lock.seek(0, os.SEEK_END)
        if not lock.tell():
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            lock.seek(0)
            if os.name == "nt":
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def process_alive(pid):
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x100000, False, pid)
    if not handle:
        return ctypes.get_last_error() == 5
    try:
        return kernel.WaitForSingleObject(handle, 0) == 258
    finally:
        kernel.CloseHandle(handle)


class _OwnedProcess:
    """Only this newly spawned process tree belongs to the supervisor."""
    def __init__(self, command, env, stderr):
        self.process = None
        self.job = None
        self.killed = False
        if os.name == "nt":
            from ctypes import wintypes
            class BasicLimit(ctypes.Structure):
                _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                            ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                            ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                            ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]
            class IoCounters(ctypes.Structure):
                _fields_ = [(name, ctypes.c_uint64) for name in ("ReadOperationCount", "WriteOperationCount",
                            "OtherOperationCount", "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]
            class ExtendedLimit(ctypes.Structure):
                _fields_ = [("BasicLimitInformation", BasicLimit), ("IoInfo", IoCounters),
                            ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                            ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]
            self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            self.kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
            self.kernel.CreateJobObjectW.restype = wintypes.HANDLE
            self.kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
            self.kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
            self.kernel.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
            self.kernel.CloseHandle.argtypes = [wintypes.HANDLE]
            self.job = self.kernel.CreateJobObjectW(None, None)
            if not self.job:
                raise ctypes.WinError(ctypes.get_last_error())
            limit = ExtendedLimit()
            limit.BasicLimitInformation.LimitFlags = 0x2000
            if not self.kernel.SetInformationJobObject(self.job, 9, ctypes.byref(limit), ctypes.sizeof(limit)):
                error = ctypes.WinError(ctypes.get_last_error())
                self.kernel.CloseHandle(self.job)
                raise error
        try:
            self.process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.PIPE,
                                            stdout=subprocess.PIPE, stderr=stderr, text=True, encoding="utf-8",
                                            creationflags=0x08000000 if os.name == "nt" else 0,
                                            start_new_session=os.name != "nt")
            if self.job and not self.kernel.AssignProcessToJobObject(self.job, int(self.process._handle)):
                raise ctypes.WinError(ctypes.get_last_error())
        except BaseException:
            if self.process:
                self.process.kill()
                self.process.wait()
            if self.job:
                self.kernel.CloseHandle(self.job)
            raise

    def kill(self):
        if self.killed:
            return
        self.killed = True
        if self.job:
            if not self.kernel.TerminateJobObject(self.job, 124):
                raise ctypes.WinError(ctypes.get_last_error())
        else:
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def close(self):
        try:
            self.kill()
            self.process.wait(timeout=10)
        finally:
            if self.job:
                self.kernel.CloseHandle(self.job)
                self.job = None
            for stream in (self.process.stdin, self.process.stdout):
                if stream and not stream.closed:
                    stream.close()


def _read_events(stream, events):
    try:
        for line in stream:
            try:
                events.put(json.loads(line))
            except ValueError:
                events.put(dict(event="protocol_error", line=line[:4096]))
    finally:
        events.put(None)


def _deliver_request(stream, request, events):
    try:
        with stream:
            stream.write(json.dumps(request) + "\n")
            stream.flush()
    except (OSError, ValueError):
        events.put(dict(event="fatal", error="Worker request delivery failed: " + traceback.format_exc()))


def supervise_run(request: dict, ledger_path: Path, timeout_s: float = 600) -> dict:
    if not 0 < timeout_s <= 600:
        raise ValueError("A single-call deadline must be positive and at most 600 seconds")
    ledger_path = Path(ledger_path)
    with _budget_lock(ledger_path):
        return _supervise_locked(request, ledger_path, timeout_s)


def _supervise_locked(request, ledger_path, timeout_s):
    stage = request["stage"]
    limit = min(3600., float(request.get("_stage_limit_s", 3600.)))
    if limit <= 0:
        raise ValueError("Stage budget must be positive")
    if ledger_path.exists():
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        if ledger["stage"] != stage or ledger["limit_seconds"] != limit:
            raise ValueError("Existing stage identity or budget cannot be changed")
    else:
        ledger = dict(schema=1, stage=stage, limit_seconds=limit, elapsed_seconds=0., active=None, attempts=[])
    if ledger["active"] is not None:
        active = ledger["active"]
        charge = max(active.get("elapsed_seconds", 0.), min(active["reserved_seconds"],
                     max(0., time.time() - active["started_epoch"])))
        ledger["elapsed_seconds"] += charge
        ledger["attempts"].append(dict(status="interrupted", process_wall_seconds=charge,
                                       attempt_id=active["attempt_id"], accounting="conservative recovery after supervisor interruption"))
        ledger["active"] = None
        _atomic_json(ledger_path, ledger)
    remaining = max(0., limit - ledger["elapsed_seconds"])
    stop_identity = _digest(_json_bytes({key: request.get(key) for key in
        ("case_id", "mode", "backend", "precision", "outputs", "input_sha256")}))
    result = dict(status="failed", stage=stage, process_id=None, process_wall_seconds=0.,
                  completed_tx=0, expected_tx=len(request["expected_tx_ids"]), records=[], diagnostics=[], error=None)
    if any(row.get("stop_identity") == stop_identity and row["status"] == "timeout" for row in ledger["attempts"]):
        if not request.get("retry_authorization"):
            result["status"] = "blocked_by_prior_timeout"
            return result
    if remaining == 0:
        result["status"] = "budget_exhausted"
        return result
    attempt_id = uuid.uuid4().hex
    output_dir = Path(request["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    ledger["active"] = dict(attempt_id=attempt_id, started_epoch=time.time(),
                             elapsed_seconds=0., reserved_seconds=remaining)
    _atomic_json(ledger_path, ledger)
    owned = None
    interrupted = False
    try:
        env = dict(os.environ, **THREAD_ENV, PYTHONPATH=os.pathsep.join((str(ROOT / "src"), str(ROOT))), PYTHONUNBUFFERED="1")
        command = request.get("_command", [sys.executable, "-u", "-m", "tools.layered_v2_cpp_validation.worker"])
        with (output_dir / f"stderr-{attempt_id}.log").open("x", encoding="utf-8") as stderr:
            owned = _OwnedProcess(command, env, stderr)
            process = owned.process
            result["process_id"] = process.pid
            events = queue.Queue()
            reader = threading.Thread(target=_read_events, args=(process.stdout, events), daemon=True)
            reader.start()
            sender = threading.Thread(target=_deliver_request, args=(process.stdin, request, events), daemon=True)
            sender.start()
            phase_started, checkpoint = started, started
            active_sequence = None
            saved = set()
            eof = False
            while not (eof and process.poll() is not None and events.empty()):
                now = time.perf_counter()
                if now - started >= remaining:
                    result["status"] = "budget_exhausted"
                    break
                if now - phase_started >= timeout_s:
                    result["status"] = "timeout"
                    break
                if now - checkpoint >= 1.:
                    ledger["active"]["elapsed_seconds"] = now - started
                    _atomic_json(ledger_path, ledger)
                    checkpoint = now
                try:
                    event = events.get(timeout=.01)
                except queue.Empty:
                    if process.poll() is not None:
                        owned.kill()
                    continue
                if event is None:
                    eof = True
                    continue
                kind = event.get("event")
                if kind == "call_start":
                    if active_sequence is not None or event["sequence"] != len(result["records"]):
                        raise RuntimeError("Out-of-order call-start event")
                    active_sequence = event["sequence"]
                    phase_started = time.perf_counter()
                    result["completed_tx"] = 0
                elif kind == "progress":
                    if event["sequence"] != active_sequence:
                        raise RuntimeError("Progress outside the active call")
                    result["completed_tx"] = event["completed_tx"]
                elif kind == "call_finish":
                    if event["sequence"] != active_sequence:
                        raise RuntimeError("Out-of-order call-finish event")
                    record = event["record"]
                    record["expected_tx_ids"] = request["expected_tx_ids"]
                    record["expected_active_bins"] = request["expected_active_bins"]
                    if record["status"] == "complete" and not validate_coverage(record):
                        record["status"] = "incomplete"
                    result["records"].append(record)
                    result["completed_tx"] = len(record["tx_ids"])
                    active_sequence = None
                    phase_started = time.perf_counter()
                elif kind == "record_saved":
                    sequence = event["sequence"]
                    if sequence >= len(result["records"]) or sequence in saved:
                        raise RuntimeError("Out-of-order saved-record event")
                    record = event["record"]
                    record["expected_tx_ids"] = request["expected_tx_ids"]
                    record["expected_active_bins"] = request["expected_active_bins"]
                    if record["status"] == "complete" and not validate_coverage(record):
                        record["status"] = "incomplete"
                    result["records"][sequence] = record
                    saved.add(sequence)
                elif kind == "fatal":
                    result["error"] = event["error"]
                elif kind == "diagnostic":
                    result["diagnostics"].append(event)
                elif kind == "session_finish":
                    result["close_seconds"] = event["close_seconds"]
                else:
                    raise RuntimeError(f"Unexpected worker event: {kind}")
            else:
                if (process.returncode == 0 and active_sequence is None
                        and len(result["records"]) == len(request["lifecycles"])
                        and len(saved) == len(result["records"])):
                    statuses = {row["status"] for row in result["records"]}
                    result["status"] = "complete" if statuses == {"complete"} else ("failed" if "failed" in statuses else "incomplete")
            result["exit_code"] = process.poll()
    except KeyboardInterrupt:
        result["status"] = "interrupted"
        interrupted = True
    except Exception:
        result["error"] = traceback.format_exc()
    finally:
        if owned is not None:
            try:
                owned.close()
            except Exception:
                result["status"] = "failed"
                result["error"] = (result["error"] or "") + traceback.format_exc()
        result["process_wall_seconds"] = time.perf_counter() - started
        for record in result["records"]:
            record["process_wall_seconds"] = result["process_wall_seconds"]
            record["process_wall_scope"] = "shared_worker_session"
        result_path = output_dir / f"supervisor-{attempt_id}.json"
        result["record_path"] = str(result_path.resolve())
        ledger["elapsed_seconds"] += result["process_wall_seconds"]
        ledger["attempts"].append(dict(attempt_id=attempt_id, case_id=request["case_id"], mode=request["mode"],
                                       status=result["status"], process_wall_seconds=result["process_wall_seconds"],
                                       backend=request["backend"], precision=request["precision"], outputs=request["outputs"],
                                       stop_identity=stop_identity, retry_authorization=request.get("retry_authorization"),
                                       record_path=result["record_path"]))
        ledger["active"] = None
        _atomic_json(ledger_path, ledger)
        try:
            _atomic_json(result_path, result)
        except OSError:
            result["status"] = "failed"
            result["error"] = (result["error"] or "") + "Evidence write failure: " + traceback.format_exc()
            result["record_path"] = None
            ledger["attempts"][-1].update(status="failed", error=result["error"], record_path=None)
            _atomic_json(ledger_path, ledger)
    if interrupted:
        raise KeyboardInterrupt
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--backend", choices=("python", "cuda_cpp"), required=True)
    parser.add_argument("--precision", choices=("python_fp64", "mixed", "fp32_execution"), required=True)
    parser.add_argument("--outputs", choices=("rf", "all"), default="rf")
    parser.add_argument("--lifecycles", default="cold,complete,resident")
    parser.add_argument("--stage", choices=[f"stage{i}" for i in range(1, 6)], required=True)
    args = parser.parse_args()
    lifecycles = args.lifecycles.split(",")
    if not lifecycles or any(value not in ("cold", "complete", "resident") for value in lifecycles):
        parser.error("Unknown lifecycle")
    if lifecycles != [value for value in ("cold", "complete", "resident") if value in lifecycles]:
        parser.error("Lifecycles must be unique and ordered cold,complete,resident")
    if "resident" in lifecycles and "complete" not in lifecycles:
        parser.error("Resident measurements require an explicitly recorded complete preparation call")
    if (args.backend == "python") != (args.precision == "python_fp64"):
        parser.error("Backend and precision do not match")
    manifest = load_manifest(args.manifest)
    run = args.manifest.resolve().parent
    ledger = run.parent / f"{args.stage}-budget.json"
    summaries = []
    def execute(entry, calls, role):
        output = run / args.backend / args.precision / args.outputs / (entry["case_id"] + "-" + entry["mode"]) / (role + "-" + uuid.uuid4().hex[:8])
        request = dict(root=str(ROOT), stage=args.stage, case_id=entry["case_id"], mode=entry["mode"],
                       backend=args.backend, precision=args.precision, outputs=args.outputs, lifecycles=calls,
                       input_sha256=entry["input_sha256"], expected_tx_ids=entry["expected_tx"],
                       expected_active_bins=entry["active_bins"], output_dir=str(output), role=role)
        result = supervise_run(request, ledger)
        row = dict(case_id=entry["case_id"], mode=entry["mode"], role=role, status=result["status"],
                   process_wall_seconds=result["process_wall_seconds"], record_path=result.get("record_path"))
        summaries.append(row)
        print(json.dumps(row), flush=True)
        return result
    cold = {}
    for entry in manifest["cases"]:
        key = (entry["case_id"], entry["mode"])
        cold[key] = execute(entry, ["cold"], "core")
    warm = [value for value in lifecycles if value != "cold"]
    if warm:
        for entry in manifest["cases"]:
            previous = cold[entry["case_id"], entry["mode"]]
            budget = json.loads(ledger.read_text(encoding="utf-8"))
            remaining = max(0., budget["limit_seconds"] - budget["elapsed_seconds"])
            estimate = (1 + 3*len(warm)) * (previous["records"][0]["call_seconds"] + 2.) if previous["status"] == "complete" else float("inf")
            if estimate <= remaining:
                execute(entry, ["cold"] + warm*3, "repeats")
            else:
                summaries.append(dict(case_id=entry["case_id"], mode=entry["mode"], role="repeats", status="insufficient_budget_or_reference"))
    _atomic_json(run / f"summary-{args.backend}-{args.precision}-{args.outputs}-{uuid.uuid4().hex[:8]}.json", summaries)


if __name__ == "__main__":
    main()
