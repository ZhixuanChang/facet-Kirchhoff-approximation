"""Independent direct S on the original closed surface, selected physical ports."""
import argparse
import json
import socket
import time
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

from geometry import surface_rule
from array_control import area_nodes, digest


def direct(positions, normals, areas, frequencies, ports, order):
    offset, aperture_weights = area_nodes(*order)
    k = 2*np.pi*frequencies/1500
    h = np.zeros((len(ports),len(ports),len(k)),complex)
    for first in range(0,len(areas),1024):
        xyz = positions[first:first+1024]
        n = normals[first:first+1024]
        w = areas[first:first+1024]
        lit_fields, derivatives = [], []
        for i in ports:
            source_xy = offset + [(i-63.5)*.00030,0.]
            dx = xyz[:,None,:2]-source_xy
            d = np.sqrt(np.einsum('nqi,nqi->nq',dx,dx)+xyz[:,None,2]**2)
            cosine = (np.einsum('nqi,ni->nq',dx,n[:,:2])+xyz[:,None,2]*n[:,None,2])/d
            g = 1000/(4*np.pi*d[:,:,None])*np.exp(1j*k*d[:,:,None])
            lit_fields.append(np.einsum('nqf,nq,q->nf',g,cosine<0,aperture_weights))
            derivatives.append(np.einsum('nqf,nq,q->nf',g*(1j*k-1/d[:,:,None]),cosine,aperture_weights))
        bilinear = np.einsum('inf,jnf,n->ijf',lit_fields,derivatives,w)/1000
        h += bilinear + bilinear.transpose(1,0,2)
    return h


def main(folder, shape):
    folder.mkdir(exist_ok=False)
    frequencies = np.unique(np.r_[[1.4e6,2e6,2.6e6],np.round(np.array([1.4e6,2e6,2.6e6])*4096/20e6)*20e6/4096])
    ports = [0,63,127]
    settings = [(128,2,4),(224,2,4),(320,2,4),(448,2,4),(448,3,6)]
    rows=[]
    previous=None
    for q,qx,qy in settings:
        start=time.perf_counter()
        xyz,n,area=surface_rule(shape,q)
        h=direct(xyz,n,area,frequencies,ports,(qx,qy))
        name=f'spot-q{q}-a{qx}x{qy}.npz'
        np.savez(folder/name,H=h,ports=ports,frequencies_hz=frequencies)
        row=dict(q=q,aperture=[qx,qy],nodes=len(area),seconds=time.perf_counter()-start,file=name)
        if previous is not None:
            row['relative_norm']=float(np.linalg.norm(h-previous)/np.linalg.norm(h))
            row['max_channel_relative_norm']=float(np.max(np.linalg.norm(h-previous,axis=2)/np.linalg.norm(h,axis=2)))
        rows.append(row)
        print(shape,row,flush=True)
        previous=h
    (folder/'report.json').write_text(json.dumps(dict(shape=shape,host=socket.gethostname(),
          scope='selected channels and frequencies',rows=rows,program_sha256=digest(Path(__file__))),indent=2))
    (folder/'manifest.json').write_text(json.dumps({p.name:dict(bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(folder.iterdir())},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('shape',choices=['cylinder','sphere','ovoid'])
    args=parser.parse_args()
    main(args.folder,args.shape)
