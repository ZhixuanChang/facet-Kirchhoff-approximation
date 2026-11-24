"""Supervise immutable numerical attempts and preserve typed failure evidence."""
from __future__ import annotations
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time
import uuid
import numpy as np


def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    pending=path.with_name(path.name+'.'+uuid.uuid4().hex+'.pending')
    with pending.open('x',encoding='utf-8',newline='\n') as f:
        json.dump(value,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    pending.replace(path)


def classify_failure(returncode,stderr,*,host_oom=False,timed_out=False):
    if timed_out:return 'timeout'
    if host_oom:return 'host_oom'
    if '_V2BudgetError' in stderr:return 'workspace_rejected'
    if 'INVALID_COMMAND_QUEUE' in stderr:return 'opencl_error'
    if any(x in stderr for x in ('CUDA_ERROR_OUT_OF_MEMORY','cudaErrorMemoryAllocation','CUDA out of memory')):
        return 'device_oom'
    if returncode in (-9,137):return 'killed_unclassified'
    return 'worker_error'


def _outputs(directory):
    directory=Path(directory)
    result=json.loads((directory/'result.json').read_text(encoding='utf-8'))
    response=directory/'response.npz'
    if result.get('status') not in ('completed','ok') or result.get('response_sha256')!=file_sha(response):
        raise ValueError('Worker result status/hash incomplete')
    with np.load(response,allow_pickle=False) as z:
        if z['H_sc'].shape!=(32,149) or z['D_sc'].shape!=(32,256):
            raise ValueError('Worker output shape incomplete')
        if not np.isfinite(z['H_sc']).all() or not np.isfinite(z['D_sc']).all():
            raise ValueError('Nonfinite worker output')
    return result


def receipt_valid(directory,argv=None):
    try:
        directory=Path(directory)
        r=json.loads((directory/'receipt.json').read_text(encoding='utf-8'))
        if r['status']!='completed' or r['returncode']!=0:return False
        if argv is not None and r['argv']!=list(map(str,argv)):return False
        if file_sha(directory/'result.json')!=r['result_sha256']:return False
        return _outputs(directory)['response_sha256']==r['response_sha256']
    except (OSError,ValueError,KeyError,TypeError):return False


def _linux_process_tree(root):
    records={}
    for p in Path('/proc').glob('[0-9]*/status'):
        try:
            fields={line.split(':',1)[0]:line.split(':',1)[1].strip() for line in p.read_text().splitlines() if ':' in line}
            records[int(p.parent.name)]=(int(fields['PPid']),int(fields.get('VmRSS','0 kB').split()[0]))
        except (OSError,ValueError,KeyError):pass
    owned={root};old=set()
    while old!=owned:
        old=set(owned)
        owned.update(pid for pid,(parent,_) in records.items() if parent in owned)
    return sum(records.get(pid,(0,0))[1] for pid in owned),owned


def _gpu_used():
    try:
        p=subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],
                         capture_output=True,text=True,timeout=5)
        return [int(line.strip()) for line in p.stdout.splitlines()] if p.returncode==0 else None
    except (OSError,ValueError,subprocess.TimeoutExpired):return None


def _stop(process):
    if os.name=='posix': os.killpg(process.pid,signal.SIGTERM)
    else: process.terminate()
    try:process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        if os.name=='posix':os.killpg(process.pid,signal.SIGKILL)
        else:process.kill()
        process.wait(timeout=5)


def run_worker(argv,directory,limit_seconds=86400,*,sample_gpu=True,cwd=None,env=None):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    argv=list(map(str,argv))
    if receipt_valid(directory,argv):
        return json.loads((directory/'receipt.json').read_text(encoding='utf-8'))
    if (directory/'receipt.json').exists():
        raise ValueError('An incomplete/failed attempt is immutable; use a new attempt directory')
    start_utc=datetime.now(timezone.utc).isoformat();start=time.monotonic()
    samples=[];rss_max=None;gpu_max=None;seen=set();timed_out=False
    with (directory/'stdout.log').open('x',encoding='utf-8') as stdout, \
         (directory/'stderr.log').open('x',encoding='utf-8') as stderr:
        p=subprocess.Popen(argv,stdout=stdout,stderr=stderr,cwd=cwd,env=env,
                           start_new_session=(os.name=='posix'))
        atomic_json(directory/'started.json',dict(pid=p.pid,argv=argv,started_utc=start_utc))
        next_sample=start
        while p.poll() is None:
            elapsed=time.monotonic()-start
            if elapsed>limit_seconds:
                timed_out=True;_stop(p);break
            if time.monotonic()>=next_sample:
                rss,pids=_linux_process_tree(p.pid) if os.name=='posix' else (None,{p.pid})
                seen.update(pids)
                gpu=_gpu_used() if sample_gpu else None
                samples.append(dict(elapsed_seconds=elapsed,tree_rss_kib=rss,device_used_mib=gpu))
                if rss is not None:rss_max=max(rss_max or 0,rss)
                if gpu:gpu_max=max(gpu_max or 0,max(gpu))
                next_sample=time.monotonic()+2.
            time.sleep(.05)
        code=p.wait()
    elapsed=time.monotonic()-start
    error=(directory/'stderr.log').read_text(encoding='utf-8',errors='replace')
    evidence=[]
    if os.name=='posix' and code in (-9,137):
        try:
            journal=subprocess.run(['journalctl','-k','--since',start_utc,'--no-pager'],
                                   capture_output=True,text=True,timeout=5)
            for line in journal.stdout.splitlines():
                match=re.search(r'Killed process (\d+)',line)
                if match and int(match.group(1)) in seen:evidence.append(line)
        except (OSError,subprocess.TimeoutExpired):pass
    r=dict(argv=argv,pid=p.pid,started_utc=start_utc,finished_utc=datetime.now(timezone.utc).isoformat(),
           returncode=code,process_seconds=elapsed,limit_seconds=limit_seconds,
           sampled_tree_peak_rss_kib=rss_max,sampled_device_peak_mib=gpu_max,
           gpu_scope='device-wide sampled; includes other processes' if sample_gpu else 'not sampled',
           sample_period_seconds=2.,samples=samples,host_oom_evidence=evidence)
    if code==0 and not timed_out:
        try:
            result=_outputs(directory)
            r.update(status='completed',result_sha256=file_sha(directory/'result.json'),
                     response_sha256=result['response_sha256'])
        except (OSError,ValueError,KeyError) as exc:
            r.update(status='incomplete_output',reason=str(exc))
    else:
        r.update(status=classify_failure(code,error,host_oom=bool(evidence),timed_out=timed_out))
    atomic_json(directory/'receipt.json',r)
    return r
