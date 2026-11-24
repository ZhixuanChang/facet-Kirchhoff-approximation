"""Rebuild signal-level convergence and qualification from saved directed fields."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import numpy as np
from bridge_common import DATA, HERE, SOURCE, case_pulse, sha
from tools.facet_v2_validation.rf import synthesize

REP = SOURCE/"docs/report"


def write_csv(path, rows):
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with path.open("w",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)


def measures(a,b):
    if a.shape != b.shape or a.ndim != 2 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Nonfinite or misaligned signals")
    dif=a-b
    energy=np.sum(abs(b)**2,axis=1)
    den=np.sqrt(energy)
    norm=np.linalg.norm(dif,axis=1)
    keep=den>0
    rel=np.divide(100*norm,den,out=np.full(den.shape,np.nan),where=keep)
    worst=int(np.nanargmax(rel)) if np.any(keep) else None
    overall=100*np.linalg.norm(dif)/np.linalg.norm(b) if np.any(keep) else None
    return dict(overall=float(overall) if overall is not None else None,
                worst=float(rel[worst]) if worst is not None else None,
                rx=int(worst+1) if worst is not None else None,zeros=int((~keep).sum()),
                relative=rel,energy=energy,rms=norm/np.sqrt(b.shape[1]))


def pct(a,b):
    return float(100*np.linalg.norm(a-b)/np.linalg.norm(b))


def load_signal(path,key,verify):
    case,pulse,freq=case_pulse(key)
    with np.load(path,allow_pickle=False) as z:
        for name,value in (("tx",np.arange(32)),("rx",np.arange(32)),("frequencies",freq),
                           ("time",pulse["time"]),("bins",pulse["active_bins"]),("pulse",pulse["samples"]),
                           ("source_weights",case.source_weights),("fft_size",512),("case",key)):
            np.testing.assert_array_equal(z[name],value)
        result={}
        for kn in sorted(k for k in z.files if k.startswith("K_")):
            part=kn[2:]
            h,d=z["H_"+part],z["D_"+part]
            if verify:
                raw=z[kn]
                if raw.shape!=(32,32,149) or not np.iscomplexobj(raw) or not np.isfinite(raw).all():
                    raise ValueError("Invalid raw matrix in "+str(path))
                np.testing.assert_allclose(h,np.mean(raw.astype(np.complex128),axis=0),rtol=1e-12,atol=5e-13)
                np.testing.assert_allclose(d,synthesize(h,pulse,pulse["time"]),rtol=5e-14,atol=2e-13)
            result[part]=(h,d)
        if verify and "E" in result:
            for i in range(2):
                np.testing.assert_allclose(result["T"][i],result["S"][i]+result["E"][i],
                                           atol=1e-10,rtol=1e-11)
        return result


def ordered(key, family):
    pattern=re.compile(re.escape(key+"-"+family+"-q")+r"(\d+)\.npz$")
    return sorted((int(m[1]),p) for p in DATA.glob(key+"-"+family+"-q*.npz")
                  if (m:=pattern.fullmatch(p.name)))


def main(output,verify=True,keys=("p2","p5","cyl")):
    output.mkdir(parents=True,exist_ok=True)
    decisions=[]; convergence=[]; by_order=[]; channel_rows=[]; phys=[]; hist=[]; additional={}
    for key in keys:
        cyl=key=="cyl"
        ref_seq=ordered(key,"ref"); x_seq=ordered(key,"cross")
        required_alt=40 if cyl else 32
        if (not {24,32,40} <= {q for q,_ in ref_seq}
                or required_alt not in {q for q,_ in x_seq}):
            raise ValueError("Required primary/independent full-band reference pending for "+key)
        native_re=re.compile(re.escape(key)+r"-native-s(\d+)-e(\d+)\.npz$")
        native={(int(m[1]),int(m[2])):p for p in DATA.glob(key+"-native-*.npz")
                if (m:=native_re.fullmatch(p.name))}
        ps_seq=sorted((qs,p) for (qs,qe),p in native.items() if qe==8)
        if not ps_seq:
            raise ValueError("Missing native face ladder")
        # Select the actual constant surface order used for the edge ladder.
        qfinal=ps_seq[-1][0] if cyl else max(qs for qs,qe in native if qe!=8)
        pe_seq=sorted((qe,p) for (qs,qe),p in native.items() if qs==qfinal)
        if not cyl and qfinal!=ps_seq[-1][0]:
            raise ValueError("Edge sweep and selected final surface order do not match")
        srcs=set(p for _,p in ref_seq+x_seq+ps_seq+pe_seq)
        proxy_seq=ordered(key,"proxy") if cyl else []
        density_path=DATA/"cyl-density-q40.npz"
        if cyl:
            if not proxy_seq or not density_path.is_file():
                raise ValueError("Cylinder proxy or independent two-leg density pending")
            srcs.add(density_path)
        srcs.update(p for _,p in proxy_seq)
        cache={p:load_signal(p,key,verify) for p in srcs}
        def ladder(name,seq,parts):
            stable={}
            for component in parts:
                last=None; changes=[]
                for order,p in seq:
                    pair=cache[p][component]
                    values=tuple(pct(a,b) for a,b in zip(pair,last)) if last is not None else (None,None)
                    convergence.append(dict(case=key,series=name,component=component,order=order,
                                            H_change_pct=values[0],D_change_pct=values[1],file=p.name))
                    changes.append(values);last=pair
                stable[component]=(len(changes)>=3 and all(x is not None and x<.1
                                         for row in changes[-2:] for x in row))
            return stable
        cross_path=dict(x_seq)[required_alt]
        ref=cache[ref_seq[-1][1]]; cross=cache[cross_path]
        signal_parts=["S"] if cyl else ["S","T"]
        ref_parts=["S","side","cap"] if cyl else ["S","E","T"]
        primary=ladder("independent_reference",ref_seq,ref_parts)
        face=ladder("native_face_e8",ps_seq,signal_parts)
        edge=ladder(f"native_edge_s{qfinal}",pe_seq,["E","T"]) if not cyl else {}
        if cyl and proxy_seq:
            proxy_stability=ladder("fixed_proxy_reference",proxy_seq,["S","side","cap"])
        if len(x_seq)>1:
            ladder("alternate_reference",x_seq,ref_parts)
        selected=cache[pe_seq[-1][1]]
        cross_stats={}; gates={}
        for part in ref_parts:
            if part not in cross:
                raise ValueError("Missing cross-reference component "+part)
            diffs=[measures(a,b) for a,b in zip(cross[part],ref[part])]
            cross_stats[part]=[{k:m[k] for k in ("overall","worst","rx","zeros")} for m in diffs]
            gates[part]=all(m["overall"] is not None and m["overall"]<.1 for m in diffs)
        density_checks={}
        if cyl:
            for part in ref_parts:
                differences=[pct(a,b) for a,b in zip(cache[density_path][part],ref[part])]
                density_checks[part]=differences
                gates[part] &= max(differences)<.1
        for q,path in ps_seq:
            for part in signal_parts:
                row=dict(case=key,order=q,edge_order=8,component=part)
                for ind,name in enumerate(("H","D")):
                    m=measures(cache[path][part][ind],ref[part][ind])
                    row.update({name+"_pct":m["overall"],name+"_worst_pct":m["worst"]})
                by_order.append(row)
        for part in signal_parts:
            req=["S","side","cap"] if cyl else (["S"] if part=="S" else ["S","E","T"])
            row=dict(case=key,component=part,reference=ref_seq[-1][1].name,cross=cross_path.name,
                     candidate=pe_seq[-1][1].name,reference_stable=all(primary[k] for k in req),
                     cross_qualified=all(gates[k] for k in req),face_stable=face[part],
                     edge_stable=all(edge.values()) if part=="T" else None)
            ordinary=True; resolved=True
            for i,name in enumerate(("H","D")):
                a,b,c=selected[part][i],ref[part][i],cross[part][i]
                metrics=measures(a,b); alt=measures(a,c); spread=measures(c,b)
                prev=measures(cache[ref_seq[-2][1]][part][i],b)
                row.update({name+"_pct":metrics["overall"],name+"_worst_pct":metrics["worst"],
                            name+"_worst_rx":metrics["rx"],"cross_"+name+"_pct":alt["overall"],
                            "cross_"+name+"_worst_pct":alt["worst"],"zero_"+name:metrics["zeros"]})
                pass_a=metrics["zeros"]==0 and metrics["overall"] is not None and metrics["overall"]<=1 and metrics["worst"]<=2
                pass_b=alt["zeros"]==0 and alt["overall"] is not None and alt["overall"]<=1 and alt["worst"]<=2
                ordinary &= pass_a
                resolved &= (metrics["zeros"]==0 and alt["zeros"]==0 and pass_a==pass_b
                             and (metrics["overall"]<=1)==(alt["overall"]<=1)
                             and np.array_equal(metrics["relative"]<=2,alt["relative"]<=2)
                             and abs(1-metrics["overall"])>max(prev["overall"],spread["overall"])
                             and np.all(abs(2-metrics["relative"])>np.maximum(prev["relative"],spread["relative"])))
                for rx,(error,energy,resid,other) in enumerate(zip(metrics["relative"],metrics["energy"],
                                                              metrics["rms"],alt["relative"]),1):
                    channel_rows.append(dict(case=key,component=part,signal=name,rx=rx,
                                             error_pct=float(error) if np.isfinite(error) else None,
                                             reference_energy=float(energy),absolute_rms=float(resid),
                                             alternate_pct=float(other) if np.isfinite(other) else None))
            row.update(accuracy_with_primary=bool(ordinary),resolution_sufficient=bool(resolved))
            numerical=row["reference_stable"] and row["cross_qualified"] and row["face_stable"] and row["edge_stable"] is not False
            row["status"]=("unqualified_reference_or_quadrature" if not numerical else
                           "zero_reference_channel" if row["zero_H"] or row["zero_D"] else
                           "reference_resolution_insufficient" if not resolved else "pass" if ordinary else "accuracy_exceeded")
            decisions.append(row)
        detail=dict(reference_stability=primary,cross_differences_pct=cross_stats,face_stability=face,
                    edge_stability=edge,final_face=qfinal,final_edge=pe_seq[-1][0])
        if not cyl:
            detail["edge_against_primary"]={}
            for i,name in enumerate(("H","D")):
                m=measures(selected["E"][i],ref["E"][i])
                detail["edge_against_primary"][name]={k:m[k] for k in ("overall","worst","rx","zeros")}
        if cyl:
            with np.load(SOURCE/"examples/data/facet-v2-20261031-ka-convergence-a/finite-reference-cylinder/arrays.npz") as old:
                for i,(x,old_key) in enumerate((("H","H"),("D","rf"))):
                    hist.append(dict(case=key,comparison="forward_vs_original_single_reference",signal=x,
                                      error_pct=pct(ref["forward"][i],old[old_key])))
            if proxy_seq:
                detail["direct_density_vs_primary_pct"]=density_checks
                proxy=cache[proxy_seq[-1][1]]["S"]
                detail["proxy_stability"]=proxy_stability
                for i,name in enumerate(("H","D")):
                    a,b,c=selected["S"][i],proxy[i],ref["S"][i]
                    int_err=a-b; geo_err=b-c
                    den=np.linalg.norm(c)
                    detail["decomposition_"+name]=dict(native_vs_proxy_pct=pct(a,b),proxy_vs_smooth_pct=pct(b,c),
                        integral_over_smooth_pct=100*np.linalg.norm(int_err)/den,
                        cross_energy_over_ref_squared=float(2*np.real(np.vdot(int_err,geo_err))/den**2),
                        closure_over_ref=float(np.linalg.norm((a-c)-(int_err+geo_err))/den))
        else:
            prefix=f"B_polyhedron_ka{key[1:]}_G1"
            with np.load(REP/"2026-10-31-05-facet-v2-physical-edge-mask-assets/rf.npz") as old:
                bem=old[prefix+"_BEM"]
                for part,pair in (("K",ref["forward"]),("S",selected["S"]),("T",selected["T"])):
                    m=measures(pair[1],bem); worst=m["rx"]-1
                    phys.append(dict(case=key,component=part,overall_rf_pct=m["overall"],worst_rf_pct=m["worst"],
                                     worst_rx=worst+1,reference_energy=m["energy"][worst],
                                     reference_energy_share_pct=100*m["energy"][worst]/sum(m["energy"]),
                                     worst_absolute_rms=m["rms"][worst],role="qualified_G1_COMSOL"))
                historical_q=10 if key=="p2" else 16
                for part,old_key,new in (("K","_KA",ref["forward"][1]),("S","_surface",cache[native[historical_q,8]]["S"][1]),
                                          ("E","_true",cache[native[historical_q,8]]["E"][1]),("T","_original",cache[native[historical_q,8]]["T"][1])):
                    hist.append(dict(case=key,comparison=part+"_vs_archived_converged_RF",signal="D",error_pct=pct(new,old[prefix+old_key])))
            for i,name in enumerate(("H","D")):
                k,s,e,t=ref["forward"][i],selected["S"][i],selected["E"][i],selected["T"][i]
                detail["model_terms_"+name]=dict(surface_vs_single_pct=pct(s,k),total_vs_single_pct=pct(t,k),
                      edge_over_single_pct=float(100*np.linalg.norm(e)/np.linalg.norm(k)),
                      interference_over_single_energy=float(2*np.vdot(s-k,e).real/np.linalg.norm(k)**2),
                      closure_over_single=float(np.linalg.norm(t-k-(s-k)-e)/np.linalg.norm(k)))
        additional[key]=detail
    for filename,rows in (("qualification",decisions),("channels",channel_rows),("convergence",convergence),
                          ("candidate_levels",by_order),("comsol",phys),("historical",hist)):
        write_csv(output/(filename+".csv"),rows)
    (output/"summary.json").write_text(json.dumps(dict(decisions=decisions,details=additional),indent=2,
                                                allow_nan=False),encoding="utf8")
    return decisions


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--signals-only",action="store_true",help="Quick inspection; skip raw-to-signal replay")
    p.add_argument("--case",choices=["p2","p5","cyl"],action="append")
    args=p.parse_args()
    rows=main(args.output,not args.signals_only,args.case or ("p2","p5","cyl"))
    print(json.dumps([(r["case"],r["component"],r["status"]) for r in rows]))
