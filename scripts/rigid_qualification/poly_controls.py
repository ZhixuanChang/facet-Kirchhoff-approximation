"""Scalar high-precision and independent infinite Neumann wedge controls."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from flint import acb, arb, ctx
from scipy.special import roots_legendre

from bridge_common import DATA, SOURCE, sha
from poly_worker import edge_fields


MODAL = SOURCE/"docs/report/layered-facet-v2-analytic-tfm-20261026/source/inspection/wedge.py"


def sample(points,src,receivers,cross=False):
    start = np.array([0.,0.,-1.])
    stop = -start
    faces = {"a":np.array([[1.,0.,0.]]),"b":np.array([[0.,-1.,0.]])}
    normals = {"a":np.array([0.,1.,0.]),"b":np.array([-1.,0.,0.])}
    adj = ["b","a"] if cross else ["a","b"]
    ports = np.vstack([src,receivers]).reshape(1,-1,3)
    if cross:
        start,stop=stop,start
    return edge_fields(points,ports,start,stop,adj,faces,normals,cross,True)


def pos(angle,radius,z=0.):
    return [radius*np.cos(angle),radius*np.sin(angle),z]


def local():
    rows = []
    with ctx.workprec(256):
        pi = arb.pi()
        beta = 3*pi/2
        nu = pi/beta
        directions = [
            ("ordinary-both-lit",arb("2.1"),arb("2.4"),arb("0.3"),None),
            ("ordinary-single-lit",arb("0.55"),arb("1.2"),arb("0.17"),None),
            ("canonical-hidden",arb("0.55"),arb("5.2"),arb("0.17"),None),
        ]
        for side in [-1,1]:
            directions.append((f"face-illumination-{side}",arb("0.55"),pi+side*arb("1e-7"),arb(".14"),None))
        for label,ts,center,index in [
            ("direct",arb(".55"),pi+arb(".55"),1),
            ("reflection-face0",arb(".55"),pi-arb(".55"),3),
            ("reflection-face1",arb("2.7"),2*beta-pi-arb("2.7"),0)]:
            for side in [-1,0,1]:
                eps=arb("1e-8")
                directions.append((f"{label}-{side}",ts,center+side*eps,0*eps,index if side==0 else None))
            directions.append((f"{label}-oblique",ts,center+arb("1e-8"),arb("1e-8"),None))
        for name,ts,tr,eta,exact in directions:
            lt = np.array([float(ts.sin())>0,float((beta-ts).sin())>0],float)
            lr = np.array([float(tr.sin())>0,float((beta-tr).sin())>0],float)
            visible = bool(lt.any() and lr.any() and 0<float(ts)<float(beta) and 0<float(tr)<float(beta))
            c = -int(visible)
            mean = (lt+lr)/2
            a = ((lr[0]-lt[0])-(lr[1]-lt[1]))/2
            angles = [pi+ts+tr-2*beta,pi+ts-tr,pi-ts+tr,pi-ts-tr]
            choose = abs(float(angles[1]))<=abs(float(angles[2]))
            ds = [mean[1],-a if choose else 0.,0. if choose else a,mean[0]]
            result=arb(0)
            canonical=arb(0)
            overlap=arb(0)
            for index,(angle,d) in enumerate(zip(angles,ds)):
                if index==exact:
                    assert c+d==0
                    continue
                arg = acb(angle,eta)/2
                ca = (c*nu*(nu*arg).cot()).real if c else arb(0)
                ov = (-d*arg.cot()).real if d else arb(0)
                result += ca-ov
                canonical += ca
                overlap += ov
            source=pos(float(ts),1.,np.sinh(float(eta)))
            receiver=pos(float(tr),1.3)
            values=[]
            for cross in (False,True):
                _,matched,_,_,_,_ = sample(np.zeros((1,3)),source,[receiver],cross)
                values.append(float(matched[0,0,1]))
            rows.append(dict(label=name,theta_s_rad=str(ts),theta_r_rad=str(tr),eta=str(eta),
                             lit_source=lt.tolist(),lit_receiver=lr.tolist(),canonical_visible=visible,
                             matched_256=str(result),canonical_256=None if exact is not None else str(canonical),
                             overlap_256=None if exact is not None else str(overlap),
                             limit="removable simple common pole; paired local contribution zero" if exact is not None else "ordinary",
                             float64_primary=values[0],float64_cross=values[1],
                             max_absolute_error=max(abs(value-float(result)) for value in values)))
    return rows


def physical():
    spec=importlib.util.spec_from_file_location("independent_wedge_3d",MODAL)
    modal=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=modal
    spec.loader.exec_module(modal)
    k,rs,rr,ts,rho=2.2,.7,1.6,.55,1.
    beta=1.5*np.pi
    obs=np.array([.25,1.4,np.pi-ts-.16,np.pi-ts+.16,np.pi+ts-.16,np.pi+ts+.16,4.5])
    problem=modal.Wedge3DCase(k,rs,ts,rr,beta,0.,rho,True)
    ref=modal.wedge_green_3d(problem,obs,tolerance=2e-6)
    go=np.zeros(len(obs),complex)
    for s in (ts,-ts):
        for m in range(-2,3):
            delta=obs-(s+2*m*beta)
            d=np.sqrt(rs**2+rr**2-2*rs*rr*np.cos(delta))
            go += np.where(abs(delta)<np.pi,rho*np.exp(1j*k*d)/(4*np.pi*d),0.)
    g,w=roots_legendre(24)
    results=[]
    # Positive-axis integration doubled because source and receivers lie at z=0.
    for limit in (128,256,512):
        diff=np.zeros(len(obs),complex)
        for panel in range(0,limit,8):
            z=(panel+np.arange(8)[:,None]+(g+1)/2).ravel()
            wt=np.tile(w/2,8)
            points=np.column_stack((np.zeros(len(z)),np.zeros(len(z)),z))
            r,_,canonical,_,bad,_ = sample(points,pos(ts,rs),[pos(t,rr) for t in obs])
            assert not bad[:,0,1:].any()
            green=np.exp(1j*k*r)/(4*np.pi*r)
            diff+=2*rho*np.sum(wt[:,None]*canonical[:,0,1:]*green[:,:1]*green[:,1:],axis=0)
        total=go+diff
        results.append(dict(half_length=limit,total=complex_list(total),diffraction=complex_list(diff),
                            relative_total=float(np.linalg.norm(total-ref.field)/np.linalg.norm(ref.field)),
                            relative_diffraction=float(np.linalg.norm(diff-(ref.field-go))/np.linalg.norm(ref.field-go)),
                            worst_abs=float(abs(total-ref.field).max())))
    return dict(k=k,r_source=rs,r_observer=rr,theta_source=ts,theta_observers=obs.tolist(),beta=beta,rho=rho,
                boundary="Neumann",time_convention="exp(-i omega t)",radiator="rho*exp(+ikR)/(4*pi*R)",
                source_path=str(MODAL.relative_to(SOURCE)),source_sha256=sha(MODAL),
                integral="twice integral on positive axis of rho*G_s*G_r*canonical; unit positive image reflection",
                independently_converged_modal_total=complex_list(ref.field),modal_refinements=ref.evidence["refinements"],
                modal_controls=ref.evidence["controls"],image_field=complex_list(go),edge_truncations=results,
                physical_scope="infinite right-angled hard wedge; no finite-edge endpoints, overlap term, aperture or polyhedron",
                paper="https://doi.org/10.1121/1.4906265")


def complex_list(a):
    return np.stack((np.real(a),np.imag(a)),axis=-1).tolist()


if __name__=="__main__":
    rows=local()
    print([(r["label"],r["max_absolute_error"]) for r in rows],flush=True)
    anch=physical()
    out=dict(angular_control=rows,precision_bits=256,infinite_wedge=anch)
    path=DATA/"poly-local-controls.json"
    path.write_text(json.dumps(out,indent=2,allow_nan=False),encoding="utf8")
    maximum=max(r["max_absolute_error"] for r in rows)
    print("local",maximum,"wedge",anch["edge_truncations"][-1],flush=True)
    assert maximum<2e-12
    assert anch["edge_truncations"][-1]["relative_diffraction"]<5e-6
