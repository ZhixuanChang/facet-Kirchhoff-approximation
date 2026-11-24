"""Direct, double-precision, fixed-prism aperture control on selected real ports."""
import argparse
from pathlib import Path

import numpy as np
from channels import prism_rule, json_write, manifest
from spot_reference import direct


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    xyz,n,area=prism_rule(5,288)
    f=np.round(np.array([1.,1.4,2.,2.6,3.2,4.,5.])*1e6*4096/20e6)*20e6/4096
    idx=np.array([0,10,63,75,127])
    old=None
    checks={}
    for aperture in ((2,4),(3,6),(3,8)):
        h=direct(xyz,n,area,f,idx,aperture)
        name="ax%day%d"%aperture
        np.savez(a.output/(name+".npz"),H=h,frequencies_hz=f,ports=idx)
        if old is not None:
            checks[name]=dict(overall=float(np.linalg.norm(old-h)/np.linalg.norm(h)),
               max_channel=float((np.linalg.norm(old-h,axis=2)/np.linalg.norm(h,axis=2)).max()))
        old=h
        print(name,checks.get(name),flush=True)
    json_write(a.output/"report.json",checks)
    manifest(a.output)
