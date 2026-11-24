"""Content-addressed execution provenance, captured outside numerical timers."""
from __future__ import annotations
import csv
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

KINDS = ('host', 'policy', 'source', 'build')
THREAD_ENV = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
              'NUMBA_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS',
              'OMP_DYNAMIC', 'MKL_DYNAMIC')
CACHE_ENV = ('NUMBA_CACHE_DIR', 'CUDA_CACHE_DISABLE', 'CUDA_CACHE_PATH',
             'PYOPENCL_NO_CACHE', 'PYOPENCL_COMPILER_OUTPUT', 'XDG_CACHE_HOME',
             'CUDA_VISIBLE_DEVICES', 'OPENCL_VENDOR_PATH', 'PYOPENCL_CTX')


def identity_digest(value):
    try:
        payload=json.dumps(value,sort_keys=True,separators=(',',':'),
                           ensure_ascii=True,allow_nan=False).encode('utf-8')
    except (TypeError,ValueError) as exc:
        raise ValueError('Execution identity must contain finite JSON values') from exc
    return hashlib.sha256(payload).hexdigest()


def _capture_host():
    cpu=platform.processor()
    cpuinfo=Path('/proc/cpuinfo')
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding='utf-8').splitlines():
            if line.startswith('model name'):
                cpu=line.split(':',1)[1].strip();break
    host=dict(node=platform.node(),system=platform.system(),release=platform.release(),
              version=platform.version(),machine=platform.machine(),cpu=cpu,
              logical_processors=os.cpu_count(),gpu=[])
    try:
        result=subprocess.run(['nvidia-smi','--query-gpu=uuid,name,driver_version',
            '--format=csv,noheader'],capture_output=True,text=True,check=True,timeout=15)
        host['gpu']=sorted((dict(zip(('uuid','name','driver'),(v.strip() for v in row)))
            for row in csv.reader(io.StringIO(result.stdout)) if len(row)==3),key=lambda r:r['uuid'])
        host['gpu_probe']='nvidia-smi'
    except (OSError,subprocess.SubprocessError):
        host['gpu_probe']='unavailable'
    return host


def capture_execution_identity(source:dict,build:dict,policy:dict|None=None):
    defaults=dict(fresh_process=True,plan_reuse=False,
        cache_policy=os.environ.get('RF_BENCH_CACHE_POLICY','uncontrolled_persistent_caches'),
        thread_env={k:os.environ.get(k) for k in THREAD_ENV},
        cache_env={k:os.environ.get(k) for k in CACHE_ENV})
    if policy is not None:
        if not isinstance(policy,dict):raise ValueError('Execution policy must be a dictionary')
        defaults.update(policy)
    # Freeze caller-owned nested structures before creating any digest.
    result=json.loads(json.dumps(dict(host=_capture_host(),policy=defaults,source=source,build=build),
                                 allow_nan=False))
    for kind in KINDS:
        if not isinstance(result[kind],dict) or not result[kind]:
            raise ValueError('Missing execution identity content: '+kind)
        result[kind+'_sha256']=identity_digest(result[kind])
    return result


def validate_execution_identity(value):
    if not isinstance(value,dict):raise ValueError('Missing execution identity')
    for kind in KINDS:
        content=value.get(kind)
        if not isinstance(content,dict) or not content:
            raise ValueError('Missing execution identity content: '+kind)
        if value.get(kind+'_sha256')!=identity_digest(content):
            raise ValueError('Execution identity hash mismatch: '+kind)
    return value


def assert_expected_identity(actual):
    validate_execution_identity(actual)
    path=os.environ.get('RF_BENCH_EXPECTED_IDENTITY')
    if not path:return
    try:
        expected=validate_execution_identity(json.loads(Path(path).read_text(encoding='utf-8')))
    except (OSError,json.JSONDecodeError) as exc:
        raise ValueError('Cannot read expected execution identity') from exc
    for kind in KINDS:
        if actual[kind+'_sha256']!=expected[kind+'_sha256']:
            raise ValueError('Expected execution identity changed: '+kind)


def assert_source_build_unchanged(initial,source,build):
    validate_execution_identity(initial)
    for kind,content in (('source',source),('build',build)):
        if identity_digest(content)!=initial[kind+'_sha256']:
            raise ValueError('Execution identity changed during RF computation: '+kind)


def file_identities(paths):
    result={}
    for label,path in sorted(paths.items()):
        with Path(path).open('rb') as stream:
            result[label]=hashlib.file_digest(stream,'sha256').hexdigest()
    return result


def runtime_build_identity(packages=(),extension_files=None):
    """Identify interpreter, dependency metadata and actual native binaries."""
    interpreter_paths={'executable':Path(sys.executable)}
    base=getattr(sys,'_base_executable',None)
    if base:interpreter_paths['base_executable']=Path(base)
    result=dict(python=sys.version,executable=str(Path(sys.executable).resolve()),
                interpreter_files=file_identities(interpreter_paths),dependencies={},
                native_extensions=file_identities(extension_files or {}))
    for name in sorted(packages):
        try:distribution=importlib.metadata.distribution(name)
        except importlib.metadata.PackageNotFoundError:
            result['dependencies'][name]={'version':None,'status':'not_installed'};continue
        binaries={};metadata={};sources={}
        for item in distribution.files or ():
            path=distribution.locate_file(item)
            label=str(item).replace('\\','/')
            if path.is_file() and (label.endswith(('.pyd','.dll','.dylib','.so')) or '.so.' in label):
                binaries[label]=path
            elif path.is_file() and label.endswith(('/RECORD','/METADATA')):
                metadata[label]=path
            elif path.is_file() and label.endswith(('.py','.pyi','.pth','/direct_url.json')):
                sources[label]=path
        result['dependencies'][name]=dict(version=distribution.version,
            metadata=file_identities(metadata),source_files=file_identities(sources),
            native_extensions=file_identities(binaries))
    return result
