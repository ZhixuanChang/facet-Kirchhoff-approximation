"""Persistent budget leases and ownership-limited process cancellation."""
from contextlib import contextmanager
from dataclasses import dataclass
import ctypes
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

from .contracts import ROOT, atomic_json


def process_alive(pid):
    if pid <= 0:
        return False
    if os.name != 'nt':
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
    from ctypes import wintypes
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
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


@contextmanager
def _lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError('Campaign ledger is locked by another caller') from error
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


@dataclass(frozen=True)
class Deadline:
    end: float
    clock: object = time.time
    job_id: str | None = None

    def remaining(self):
        return max(0., self.end-self.clock())

    def check(self):
        if self.remaining() <= 0:
            raise TimeoutError('The recorded job deadline has expired')


class Ledger:
    def __init__(self, path, *, total_seconds=14400, case_seconds=1800,
                 job_seconds=600, clock=time.time, owner_alive=process_alive):
        self.path = Path(path)
        self.clock = clock
        self.owner_alive = owner_alive
        self.lock_path = self.path.with_suffix('.lock')
        with _lock(self.lock_path):
            if not self.path.exists():
                atomic_json(self.path, dict(schema_version=1, started_wall=clock(),
                    total_seconds=float(total_seconds), case_seconds=float(case_seconds),
                    job_seconds=float(job_seconds), used_seconds=0., cases={}, attempts={}))
            self._recover()

    def _read(self):
        return json.loads(self.path.read_text(encoding='utf-8'))

    def _recover(self):
        state = self._read()
        changed = False
        for attempt in state['attempts'].values():
            if attempt['status'] == 'running' and not self.owner_alive(attempt['owner_pid']):
                elapsed = min(attempt['reserved_seconds'], max(0., self.clock()-attempt['started_wall']))
                attempt.update(status='crashed', elapsed_seconds=elapsed, recovered_wall=self.clock())
                state['used_seconds'] += elapsed
                state['cases'][attempt['case_id']]['used_seconds'] += elapsed
                changed = True
        if changed:
            atomic_json(self.path, state)

    def snapshot(self):
        with _lock(self.lock_path):
            self._recover()
            return self._read()

    def reserve(self, case_id, job_id, identity, *, resource=None, requested_seconds=None):
        with _lock(self.lock_path):
            self._recover()
            state = self._read()
            if job_id in state['attempts']:
                if state['attempts'][job_id]['identity'] != identity:
                    raise ValueError('Previously recorded job identity mismatch')
                raise RuntimeError('Refusing duplicate job submission')
            running = [item for item in state['attempts'].values() if item['status'] == 'running']
            if resource and any(item.get('resource') == resource for item in running):
                raise RuntimeError('Requested execution resource is already reserved')
            case = state['cases'].setdefault(case_id, dict(used_seconds=0.))
            global_remaining = min(state['total_seconds']-state['used_seconds'],
                                   state['started_wall']+state['total_seconds']-self.clock())
            global_remaining -= sum(item['reserved_seconds'] for item in running)
            case_remaining = state['case_seconds']-case['used_seconds']-sum(
                item['reserved_seconds'] for item in running if item['case_id'] == case_id)
            allowed = min(global_remaining, case_remaining, state['job_seconds'])
            if requested_seconds is not None:
                allowed = min(allowed, requested_seconds)
            if allowed <= 0:
                raise TimeoutError('Campaign or physical-case budget has been exhausted')
            state['attempts'][job_id] = dict(case_id=case_id, identity=identity,
                status='running', owner_pid=os.getpid(), resource=resource,
                started_wall=self.clock(), reserved_seconds=allowed)
            atomic_json(self.path, state)
            return Deadline(self.clock()+allowed, self.clock, job_id)

    def commit(self, receipt):
        with _lock(self.lock_path):
            state = self._read()
            attempt = state['attempts'][receipt['job_id']]
            if attempt['status'] != 'running':
                raise RuntimeError('Attempt already has a final budget charge')
            elapsed = max(float(receipt.get('elapsed_seconds', 0)),
                          self.clock()-attempt['started_wall'], 0.)
            attempt.update(status=receipt['status'], elapsed_seconds=elapsed,
                           finished_wall=self.clock(), receipt=receipt)
            state['used_seconds'] += elapsed
            state['cases'][attempt['case_id']]['used_seconds'] += elapsed
            atomic_json(self.path, state)


def reserve_case(case_id, ledger):
    return ledger.reserve(case_id, uuid.uuid4().hex, case_id)


def commit_attempt(receipt, ledger):
    ledger.commit(receipt)


class _OwnedTree:
    """The bootstrap waits on stdin until assigned to its Windows Job Object."""
    def __init__(self, command, stderr, environment):
        self.job = None
        self.process = None
        if os.name == 'nt':
            from ctypes import wintypes
            class BasicLimit(ctypes.Structure):
                _fields_ = [('PerProcessUserTimeLimit', ctypes.c_int64), ('PerJobUserTimeLimit', ctypes.c_int64),
                    ('LimitFlags', wintypes.DWORD), ('MinimumWorkingSetSize', ctypes.c_size_t),
                    ('MaximumWorkingSetSize', ctypes.c_size_t), ('ActiveProcessLimit', wintypes.DWORD),
                    ('Affinity', ctypes.c_size_t), ('PriorityClass', wintypes.DWORD), ('SchedulingClass', wintypes.DWORD)]
            class IoCounters(ctypes.Structure):
                _fields_ = [(name, ctypes.c_uint64) for name in ('ReadOperationCount', 'WriteOperationCount',
                    'OtherOperationCount', 'ReadTransferCount', 'WriteTransferCount', 'OtherTransferCount')]
            class ExtendedLimit(ctypes.Structure):
                _fields_ = [('BasicLimitInformation', BasicLimit), ('IoInfo', IoCounters),
                    ('ProcessMemoryLimit', ctypes.c_size_t), ('JobMemoryLimit', ctypes.c_size_t),
                    ('PeakProcessMemoryUsed', ctypes.c_size_t), ('PeakJobMemoryUsed', ctypes.c_size_t)]
            self.kernel = ctypes.WinDLL('kernel32', use_last_error=True)
            self.kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
            self.kernel.CreateJobObjectW.restype = wintypes.HANDLE
            self.kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
            self.kernel.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int,
                ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p]
            self.kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
            self.kernel.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
            self.kernel.CloseHandle.argtypes = [wintypes.HANDLE]
            self.job = self.kernel.CreateJobObjectW(None, None)
            if not self.job:
                raise ctypes.WinError(ctypes.get_last_error())
            limit = ExtendedLimit()
            self.extended_limit_type = ExtendedLimit
            limit.BasicLimitInformation.LimitFlags = 0x2000
            if not self.kernel.SetInformationJobObject(self.job, 9, ctypes.byref(limit), ctypes.sizeof(limit)):
                error = ctypes.WinError(ctypes.get_last_error())
                self.kernel.CloseHandle(self.job)
                raise error
        try:
            self.process = subprocess.Popen(command, cwd=ROOT, env=environment, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=stderr, text=True, encoding='utf-8',
                creationflags=0x08000000 if os.name == 'nt' else 0, start_new_session=os.name != 'nt')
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
        if self.job:
            if not self.kernel.TerminateJobObject(self.job, 124):
                raise ctypes.WinError(ctypes.get_last_error())
        elif self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGKILL)

    def peak_memory(self):
        if self.job:
            info = self.extended_limit_type()
            if self.kernel.QueryInformationJobObject(self.job, 9, ctypes.byref(info), ctypes.sizeof(info), None):
                return dict(peak_job_committed_bytes=int(info.PeakJobMemoryUsed),
                            peak_process_committed_bytes=int(info.PeakProcessMemoryUsed))
        return dict(peak_job_committed_bytes=None, peak_process_committed_bytes=None)

    def close(self):
        if self.process.poll() is None:
            self.kill()
            self.process.wait(timeout=5)
        if self.job:
            self.kernel.CloseHandle(self.job)
            self.job = None


def run_owned(command, deadline, output_dir, *, cwd=None, environment=None):
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ if environment is None else environment)
    environment['PYTHONPATH'] = str(ROOT)+os.pathsep+str(ROOT/'src')
    request = dict(command=[str(item) for item in command], cwd=str(cwd or ROOT),
                   stdout=str(output_dir/'stdout.log'), stderr=str(output_dir/'stderr.log'))
    started = time.perf_counter()
    deadline.check()
    with (output_dir/'bootstrap.log').open('w', encoding='utf-8') as log:
        owned = _OwnedTree([sys.executable, '-m', 'tools.facet_v2_validation.worker'], log, environment)
        try:
            try:
                stdout, _ = owned.process.communicate(json.dumps(request), timeout=deadline.remaining())
                receipt = json.loads(stdout)
                receipt['status'] = 'completed' if receipt['exit_code'] == 0 else 'failed'
            except subprocess.TimeoutExpired:
                owned.kill()
                owned.process.communicate(timeout=5)
                receipt = dict(status='timeout', exit_code=124)
            receipt.update(elapsed_seconds=time.perf_counter()-started, job_id=deadline.job_id,
                           command=request['command'], output_dir=str(output_dir))
            receipt.update(owned.peak_memory())
            atomic_json(output_dir/'process.json', receipt)
            return receipt
        finally:
            owned.close()
