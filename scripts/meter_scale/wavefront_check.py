"""Locate the returning broadside envelope on recorded, exterior field samples."""
import argparse
import json
from pathlib import Path

import numpy as np

from array_control import digest


def check(run):
    axes = np.load(run/'axes.npz')
    points = axes['overview_xyz']
    data = np.load(run/'overview.npy',mmap_mode='r')
    t = axes['time_gate_edges_s']
    # Use only measured points between the array and the 35 mm overview exclusion.
    indices = np.flatnonzero((np.abs(points[:,0])<1e-10)&(points[:,2]>=.4)&(points[:,2]<.965))
    front = axes['front_m']
    rows = []
    for time in (.753e-3,.803e-3,.853e-3):
        gate = np.searchsorted(t,time)-1
        for event in range(2):
            pressure = data[indices,event,1,gate]
            loc = points[indices[pressure.argmax()]]
            rows.append(dict(gate_s=t[gate:gate+2].tolist(),event=('element-63','beam-180')[event],
                max_sample_z_m=loc[2],raw_scattered_envelope=pressure.max().item()))
    return dict(shallowest_xyz_m=front.tolist(),series=rows,manifest_sha256=digest(run/'manifest.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    out={name:check(a.root/('fields-scene-'+name+'-01')) for name in ('sphere','cylinder','ovoid')}
    a.output.mkdir(parents=True,exist_ok=False)
    file=a.output/'report.json'
    file.write_text(json.dumps(dict(shapes=out,source_sha256=digest(Path(__file__))),indent=2),encoding='utf-8')
    (a.output/'manifest.json').write_text(json.dumps({file.name:dict(bytes=file.stat().st_size,
        sha256=digest(file))},indent=2),encoding='utf-8')
    for name,case in out.items():
        print(name,[(r['event'],r['max_sample_z_m']) for r in case['series']])
