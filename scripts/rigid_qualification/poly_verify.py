"""Verify the persisted full-aperture polyhedron reference lane."""
import json
import sys

import numpy as np

from bridge_common import DATA, PILOT, case_pulse
from poly_worker import geometry, port_rule, surface


def relative(a,b):
    return float(np.linalg.norm(a-b)/np.linalg.norm(b))


def recompute(key):
    source,_,freq = case_pulse(key)
    filenames = [f"{key}-ref-q{n}" for n in (24,32,40)]+[f"{key}-cross-q24",f"{key}-cross-q32"]
    data = []
    for name in filenames:
        with np.load(DATA/(name+".npz")) as f:
            data.append({k:f[k] for k in f.files})
    result = {}
    for d in data:
        np.testing.assert_array_equal(d["frequencies"],freq)
        for k,v in d.items():
            if k.startswith("K_"):
                assert v.shape==(32,32,149)
                assert np.isfinite(v).all()
                np.testing.assert_array_equal(d[k.replace("K_","H_")],np.einsum("t,trf->rf",source.source_weights,v))
    result["relative_changes"] = {}
    for lo,hi in [(0,1),(1,2),(3,2),(4,2)]:
        row = {}
        for field in ("forward","S","E","T"):
            for axis in ("K","H","D"):
                key_name=axis+"_"+field
                row[key_name]=relative(data[lo][key_name],data[hi][key_name])
        result["relative_changes"][filenames[lo]+"_vs_"+filenames[hi]]=row
    d=data[2]
    cross=data[4]
    F, S, E, T = (d["K_"+p] for p in ("forward","S","E","T"))
    np.testing.assert_array_equal(T,S+E)
    result["algebra"]={}
    for axis in ("K","H","D"):
        f,s,e,t=(d[axis+"_"+p] for p in ("forward","S","E","T"))
        lhs,rhs=t-f,(s-f)+e
        norm2 = lambda a: float(np.vdot(a,a).real)
        interaction=float(2*np.vdot(s,e).real)
        result["algebra"][axis]=dict(
            sum_closure=relative(t,s+e),difference_closure=relative(lhs,rhs),
            S_norm2=norm2(s),E_norm2=norm2(e),T_norm2=norm2(t),two_real_inner_SE=interaction,
            power_closure_abs=abs(norm2(t)-(norm2(s)+norm2(e)+interaction)),
            S_minus_F_norm2=norm2(s-f),two_real_inner_SminusF_E=float(2*np.vdot(s-f,e).real),
            T_minus_F_norm2=norm2(t-f))
    result["direct_density_vs_transpose"] = relative(cross["K_S"],(F+F.swapaxes(0,1))/2)
    cx=cross["K_forward"]
    result["cross_direct_vs_own_transpose"] = relative(cross["K_S"],(cx+cx.swapaxes(0,1))/2)
    result["edge_reciprocity"]=relative(E,E.swapaxes(0,1))
    diag=np.arange(32)
    result["same_aperture_diagonal_direct_vs_forward"]=relative(cross["K_S"][diag,diag],cx[diag,diag])
    diff=S-F
    ix=np.unravel_index(np.argmax(abs(diff)),diff.shape)
    result["bistatic"] = dict(S_minus_forward_relative=relative(S,F),indices=list(map(int,ix)),
                               abs_max=float(abs(diff[ix])),frequency=float(freq[ix[-1]]),
                               example_tx0_rx31=relative(S[0,31],F[0,31]),
                               max_difference_complex=[float(diff[ix].real),float(diff[ix].imag)])
    ports,_=port_rule(source,(2,2))
    point=ports[15].mean(axis=0).reshape(1,1,3)
    _,faces,normals=geometry(source,True)
    fp,sp=surface(source,point,np.array([1.]),2*np.pi*freq/source.c0,24,faces,normals,True)
    result["single_point_port"]=dict(xyz=point.ravel().tolist(),direct_vs_forward=relative(sp,fp))
    point_file=DATA/f"{key}-point-port.npz"
    if point_file.exists():
        with np.load(point_file) as archived:
            np.testing.assert_array_equal(archived["K_forward"],fp)
    else:
        np.savez_compressed(point_file,K_forward=fp,K_S=sp,xyz=point.ravel(),frequencies=freq)
    with np.load(DATA/(filenames[2]+"-edges.npz")) as f:
        edges=f["K_edge"]
        c,o=f["K_canonical"],f["K_overlap"]
        mask=f["singular_port_pair"]
        ordinary=~mask
        result["edges"]=dict(singular_integral_port_pairs=int(mask.sum()),
                              edge_count=len(edges),beta_rad=f["beta"].tolist(),
                              abs_max_ordinary=float(abs((c-o)[ordinary]-edges[ordinary]).max()),
                              ordinary_separated_relative=relative((c-o)[ordinary],edges[ordinary]),
                              sum_closure=relative(edges.sum(axis=0),E),
                              per_edge_norm=[float(np.linalg.norm(e)) for e in edges],
                              per_edge_H_norm=[float(np.linalg.norm(e.mean(axis=0))) for e in edges])
        assert edges.shape==(12,32,32,149)
    with np.load(DATA/(filenames[4]+"-edges.npz")) as f:
        result["cross_per_edge_relative"]=[
            (relative(a,b) if np.any(b) else None) for a,b in zip(f["K_edge"],edges)]
        result["cross_per_edge_absolute"]=[float(np.linalg.norm(a-b)) for a,b in zip(f["K_edge"],edges)]
    pilot_run=PILOT/"run"
    p40=list(pilot_run.glob(f"*-reference-hi-{key[1:]}"))[0]
    result["pilot_sampling"]={}
    sampled_freq=[0,21,42,63,84,105,126,148]
    with np.load(p40/"sample.npz") as f:
        for label,curr,prev in [("one_sided",F,f["forward_40"]),("reverse",F.swapaxes(0,1),f["reverse_40"]),
                                  ("matched_edge",E,f["edges_40"])]:
            sample=curr[[0,15,31]][:,:,sampled_freq]
            result["pilot_sampling"][label]=relative(sample,prev)
    plo=list(pilot_run.glob(f"*-reference-{key[1:]}"))[0]
    with np.load(plo/"sample.npz") as f:
        for a,b in ((8,16),(16,24)):
            for p in ["forward","edges"]:
                result["pilot_sampling"][f"subset_{p}_{a}_vs_{b}"]=relative(f[f"{p}_{a}"],f[f"{p}_{b}"])
    result["methods"]=dict(
        shared="frozen physical dimensions, pose, medium, 32x4 equal-weight aperture nodes, positive FFT bins, Green convention exp(+ikR)/(4*pi*R), common coherent/RF output routine",
        primary="world-space six bilinear face patches, tensor Gauss-Legendre; line Gauss-Legendre in vertex order; angular dot products, expm1 real kernel and regular Taylor polynomial at common poles; paired reference S from directed nonconjugated transpose",
        cross24="plane-intersection vertices and normals from corners; four fan triangles per face using Duffy coordinates, scipy Gauss; reverse edge endpoints/adjacent faces on two panels, arccos angles with signed side, axial asinh sum and complex tan with zeta expansion. Green derivative and discrete aperture contraction are shared with primary; both reciprocal terms integrated directly",
        cross32="plane intersections shared with cross24; independent chord Jacobians, composite open Fejer-I surface nodes (2 panels x 16 in each dimension), real sine/cosine normal derivative, separately combined bilateral integrand; 2 reversed edge panels x 32 Fejer-I nodes, normals-only frame, sine illumination and independent direct/image case selection. Line contraction uses a complete tx+rx path phasor with consecutive-bin recurrence per aperture sample pair, no leg product from the other evaluators",
        units="after extracting 1/(4*pi*R) from each density-weighted Green, the hard surface carries 2*rho for directed K and rho for each term in S, and the line integral rho times dimensionless matched angular factor. The underlying line coefficient has inverse-density normalization",
        edge_details="edge sidecars have K_edge[edge,tx,rx,freq], two binary endpoint labels each; q40 also saves K_canonical and K_overlap, whose difference is compared only on ordinary port pairs, with NaN and singular_port_pair for undefined separated integrals",
        local_control="The untruncated independent 3D point-source Neumann wedge modal solution checks canonical plus image pressure on the local ideal geometry. Finite matched edges add overlap removal and truncation; qualifying E or T means numerical evaluation of the specified finite-geometry approximation.")
    return result


if __name__=="__main__":
    key=sys.argv[1]
    result=recompute(key)
    (DATA/f"{key}-reference-checks.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
    print(json.dumps({k:result[k] for k in ["relative_changes","direct_density_vs_transpose","single_point_port","pilot_sampling"]}),flush=True)
    assert max(v for row in result["relative_changes"].values() for k,v in row.items() if k[0] in "HD")<.001
    assert max(result["pilot_sampling"][k] for k in ("one_sided","reverse","matched_edge"))<1e-10
    assert result["edges"]["ordinary_separated_relative"]<1e-10
    assert result["algebra"]["K"]["difference_closure"]<1e-12
