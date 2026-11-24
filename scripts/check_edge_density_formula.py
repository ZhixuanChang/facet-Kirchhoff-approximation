"""Check the SM's complex-cotangent formula against the archived real kernel.

This checks transcription, angular/normalization conventions, and a removable
pole. It is not a new physical or discretization qualification.
"""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
source = ROOT/"src/muss/sim/_layered_facet_v2_kernels.py"
spec = importlib.util.spec_from_file_location("edge_formula_target",source)
kernel = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = kernel
spec.loader.exec_module(kernel)


def formula(s,r,beta,cu,cv,material,visible):
    # Independent complex cotangent. NumPy longdouble aliases float64 on Windows.
    ld = np.longdouble
    pi = np.arccos(ld(-1))
    ss,rr = np.asarray(s,dtype=ld),np.asarray(r,dtype=ld)
    theta = [np.arctan2(v[1],v[0])%(2*pi) for v in (ss,rr)]
    axial = [np.arcsinh(v[2]/np.hypot(v[0],v[1])) for v in (ss,rr)]
    eta = abs(sum(axial))
    ts,tr = theta
    delta = [pi+ts+tr-2*ld(beta),pi+ts-tr,pi-ts+tr,pi-ts-tr]
    a = (cv[0]-cu[0]-cv[1]+cu[1])/2
    b0,b1 = -(1 if material=="rigid" else -1)*(cu+cv)/2
    choose = abs(delta[1])<=abs(delta[2])
    overlap = [b1,a if choose else 0,0 if choose else -a,b0]
    signs = [1,1,1,1] if material=="rigid" else [-1,1,1,-1]
    total = ld(0)
    for dlt,B,gamma in zip(delta,overlap,signs):
        c,d = -visible*gamma,-B
        if abs(dlt)+eta<1e-10 and c+d==0:
            # Analytic removable-pole limit of (nu*cot(nu*z/2)-cot(z/2)).
            value = 0
        else:
            z = np.clongdouble(dlt+1j*eta)
            nu = pi/ld(beta)
            value = (c*nu/np.tan(nu*z/2)).real if c else ld(0)
            if d:
                value += (d/np.tan(z/2)).real
        total += value
    return float(total/1000)


def main():
    rng = np.random.default_rng(20261102)
    rows = []
    for material in ("rigid","soft"):
        for beta in np.pi*np.array([1.2,1.5,1.8,2.]):
            frame = kernel.EdgeFrame(float(beta),[0,0,1],[[1,0,0],[0,1,0]])
            normals = np.array([[0,1,0],[np.sin(beta),-np.cos(beta),0]])
            for j in range(12):
                angles = rng.uniform(.12,beta-.12,2)
                axial = rng.uniform(-.7,.7,2)
                directions = np.array([[np.sqrt(1-c*c)*np.cos(t),np.sqrt(1-c*c)*np.sin(t),c]
                    for t,c in zip(angles,axial)])
                s,r = directions
                cu,cv = (normals@s>0).astype(float),(normals@r>0).astype(float)
                visible = j%2
                expected = formula(s,r,beta,cu,cv,material,visible)
                actual = float(kernel.fringe_edge(s,r,frame,cu,cv,1000,material,bool(visible)))
                error = abs(actual-expected)*1000
                if error>1e-10:
                    raise AssertionError((material,beta,error,actual,expected))
                rows.append(dict(material=material,beta=float(beta),visible=visible,
                                 actual=actual,reference=expected,normalized_absolute_error=error))
        beta = 1.5*np.pi
        frame = kernel.EdgeFrame(beta,[0,0,1],[[1,0,0],[0,1,0]])
        for offset in (-1e-3,0,1e-3):
            ts,tr = np.pi/6,7*np.pi/6+offset
            s,r = [np.array([np.cos(t),np.sin(t),0.]) for t in (ts,tr)]
            cu,cv = np.array([1.,0.]),np.array([0.,1.])
            actual = float(kernel.fringe_edge(s,r,frame,cu,cv,1000,material))
            expected = formula(s,r,beta,cu,cv,material,1)
            error = abs(actual-expected)*1000
            if error>1e-10:
                raise AssertionError(("pole",material,offset,error))
            rows.append(dict(material=material,pole_offset=offset,actual=actual,reference=expected,
                             normalized_absolute_error=error))
    import hashlib
    result = dict(scope="SM formula transcription, not physics qualification",cases=len(rows),
                  maximum_normalized_absolute_error=max(r["normalized_absolute_error"] for r in rows),
                  kernel_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  reference_float_bits=int(np.finfo(np.longdouble).bits),
                  reference_float_epsilon=float(np.finfo(np.longdouble).eps),rows=rows)
    output = ROOT/"docs/revisions/2026-11-02-edge-density-checks.json"
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="rows"}))


if __name__=="__main__":
    main()
