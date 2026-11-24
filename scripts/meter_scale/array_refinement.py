"""Check the quoted focal-arc widths with finer aperture and frequency sampling."""
import argparse
import json
from pathlib import Path

import numpy as np
from array_control import digest, half_width, response


def evaluate(angles, steer, freq, order):
    sigma = 1.2e6 / (2*np.sqrt(2*np.log(2)))
    pulse = np.exp(-.5*((freq-2e6)/sigma)**2)+np.exp(-.5*((freq+2e6)/sigma)**2)
    pulse[0] = 0.
    field = response(angles, steer, freq, order)
    spec = pulse*field**2
    env = np.abs(np.fft.ifft(spec,n=8192,axis=1)).max(axis=1)
    return spec, half_width(angles,env)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('array_run',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    rows=[]
    for steer in [0,30,45]:
        with np.load(a.array_run/f'angular-{steer}.npz') as orig:
            angles=orig['angles_deg']
            previous=orig['one_way_response']**2*orig['pulse']
            width0=half_width(angles,np.abs(np.fft.ifft(previous,n=8192,axis=1)).max(axis=1))
        f=np.arange(0.,5.e6+1,12500.)
        spec,width1=evaluate(angles,steer,f,(6,8))
        fine,width2=evaluate(angles,steer,f,(8,10))
        rows.append(dict(steer_deg=steer,widths_deg=[width0,width1,width2],
            coarse_fine_relative_spectrum=float(np.linalg.norm(spec[:,::2]-previous)/np.linalg.norm(previous)),
            fine_finer_relative_spectrum=float(np.linalg.norm(fine-spec)/np.linalg.norm(fine))))
    file=a.output/'report.json'
    file.write_text(json.dumps(dict(results=rows,original=digest(a.array_run/'manifest.json'),
        source_sha256=digest(Path(__file__))),indent=2),encoding='utf-8')
    (a.output/'manifest.json').write_text(json.dumps({file.name:dict(bytes=file.stat().st_size,
        sha256=digest(file))},indent=2),encoding='utf-8')
    print(rows)
