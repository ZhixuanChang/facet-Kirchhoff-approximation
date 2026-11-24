"""Broadband visible-hemisphere array-factor control on the registered aperture."""
import argparse
import hashlib
import json
import socket
from pathlib import Path

import numpy as np


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    theta=np.linspace(-90.,90.,9001)
    sine=np.sin(np.deg2rad(theta))
    f=np.linspace(0.,5.e6,2001)
    sigma=1.2e6/(2*np.sqrt(2*np.log(2)))
    pulse=np.exp(-.5*((f-2.e6)/sigma)**2)+np.exp(-.5*((f+2.e6)/sigma)**2)
    pulse[0]=0
    pulse[-1]*=.5
    rows=[]
    for steer in (0.,30.,45.):
        total=np.zeros(len(theta))
        for start in range(0,len(f),50):
            freq=f[start:start+50,None]
            u=.00030/1500*freq*(sine-np.sin(np.deg2rad(steer)))
            v=u-np.rint(u)
            af2=(np.sinc(128*v)/np.sinc(v))**2
            elem=np.sinc(.00025/1500*freq*sine)
            total+=np.sum((pulse[start:start+50,None]*af2)*elem**2,axis=0)
        peak=total[abs(theta-steer)<2.5].max()
        far=np.flatnonzero(abs(theta-steer)>3.)
        index=far[np.argmax(total[far])]
        rows.append(dict(steer_deg=steer,largest_outside_3deg=float(20*np.log10(total[index]/peak)),
                         offaxis_angle_deg=float(theta[index])))
        np.savez_compressed(out/f'sector-{int(steer)}.npz',theta_deg=theta,peak_echo=total/peak)
    (out/'result.json').write_text(json.dumps(dict(rows=rows,host=socket.gethostname(),
        method='uniform true delay array factor times rectangular element directivity; identical Tx and Rx. Nonnegative echo spectra sum at aligned pulse maximum.',angular_domain_deg=[-90,90],frequencies_hz=[0,5e6,2500],
        method_scope='far-field response in homogeneous water',
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))
    (out/'manifest.json').write_text(json.dumps({p.name:dict(bytes=p.stat().st_size,
        sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(out.iterdir())},indent=2))
    print(rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    run(parser.parse_args().out)
