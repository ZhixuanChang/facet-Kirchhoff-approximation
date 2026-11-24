"""Isolated original-sphere reference, with immutable inputs and provenance."""
import argparse
import json
import os
from pathlib import Path
import platform
import time
import numpy as np
import scipy
from rf_benchmark.reference import cap_s_cross, smooth_s_transfer
from rf_benchmark.reference_cap import cap_harmonic_transfer
from s_bvh_campaign.core import json_write, manifest, sha256, signed_rf


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--contract',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--method',choices=['harmonic','cap','direct'],required=True)
    p.add_argument('--order',type=int,required=True)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    c=json.loads(args.contract.read_text())
    source=Path(__file__).resolve().parents[1]
    identity={name:sha256(source/name) for name in ['s_bvh_campaign/reference_job.py',
        's_bvh_campaign/core.py','rf_benchmark/reference.py','rf_benchmark/reference_cap.py']}
    started=time.perf_counter()
    solver={'harmonic':cap_harmonic_transfer,'cap':cap_s_cross,'direct':smooth_s_transfer}[args.method]
    h=solver(c,args.order)
    d=signed_rf(h,c)
    assert np.isfinite(h).all() and np.isfinite(d).all()
    np.savez_compressed(args.output/'response.npz',H_sc=h,D_sc=d,frequencies=c['frequencies_hz'],time=c['time_s'])
    json_write(args.output/'result.json',dict(status='completed',operator='S',method=args.method,
        order=args.order,seconds=time.perf_counter()-started,contract_sha256=sha256(args.contract),
        sources=identity,host=platform.node(),platform=platform.platform(),numpy=np.__version__,
        scipy=scipy.__version__,pid=os.getpid()))
    print(json.dumps(dict(output=str(args.output),payload_files=manifest(args.output))),flush=True)


if __name__=='__main__': main()
