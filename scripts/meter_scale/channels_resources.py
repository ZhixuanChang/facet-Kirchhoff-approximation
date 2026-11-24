"""Replay the three final acquisitions in separate processes and measure peak RSS."""
import argparse
import ctypes as ct
from ctypes import wintypes
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

from channels import json_write, manifest, sha256


def peak_working_set():
    class Counters(ct.Structure):
        _fields_=[("size",wintypes.DWORD),("faults",wintypes.DWORD)]+[
            (name,ct.c_size_t) for name in ("peak","working","pq_peak","pq","npq_peak","npq","page","page_peak")]
    k=ct.windll.kernel32
    k.GetCurrentProcess.restype=wintypes.HANDLE
    p=ct.windll.psapi.GetProcessMemoryInfo
    p.argtypes=[wintypes.HANDLE,ct.c_void_p,wintypes.DWORD]
    stats=Counters()
    stats.size=ct.sizeof(stats)
    if not p(k.GetCurrentProcess(),ct.byref(stats),stats.size):
        raise ct.WinError()
    return stats.peak


def worker(output, shape):
    import channels
    rule,level,q={"sphere":("facet",7,4),"ovoid":("facet",8,3),"cylinder":("prism",5,288)}[shape]
    folder=output/("replicate-"+shape)
    sys.argv=["channels.py","--rule",rule,"--shapes",shape,"--level",str(level),"--order",str(q),
              "--aperture","2","4","--basis","17","--dense","--output",str(folder)]
    if shape=="cylinder":
        sys.argv.extend(["--dll","tmp/meter-scale-broadband-fp64/broadband.dll"])
    start=time.perf_counter()
    channels.main()
    elapsed=time.perf_counter()-start
    json_write(output/(shape+"-resource.json"),dict(seconds_with_hash_verify=elapsed,
        lifetime_peak_working_set_bytes=peak_working_set(),host=platform.node(),
        metrics_source="Windows GetProcessMemoryInfo, PeakWorkingSetSize",argv=sys.argv))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--shape")
    p.add_argument("--only",nargs="+",choices=["sphere","cylinder","ovoid"],
                   default=["sphere","cylinder","ovoid"])
    args=p.parse_args()
    if args.shape:
        worker(args.output,args.shape)
    else:
        args.output.mkdir(parents=True,exist_ok=False)
        for s in args.only:
            subprocess.run([sys.executable,__file__,str(args.output),"--shape",s],check=True)
        manifest(args.output)
