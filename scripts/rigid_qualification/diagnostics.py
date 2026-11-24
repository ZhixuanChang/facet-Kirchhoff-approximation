"""Independent discrete synthesis, archival identities, and directed-port diagnostics."""
from pathlib import Path
import csv
import json
import numpy as np
from bridge_common import DATA,SOURCE,case_pulse,sha
from grade import pct,write_csv
from tools.facet_v2_validation.contracts import case_digest


def direct_rf(h,pulse):
    n=pulse["transform_size"]
    m=pulse["active_bins"]
    samples=np.arange(len(pulse["time"]))
    transform=np.exp((-2j*np.pi/n)*np.outer(m,samples))
    p=transform@pulse["samples"]
    return 2/n*np.real((h.conj()*p)@transform.conj())


def diagnostics(folder):
    decisions=json.loads((folder/"summary.json").read_text(encoding="utf8"))["decisions"]
    directed=[]; closure=[]; legacy=[]
    main=SOURCE/"docs/report/2026-10-31-01-facet-v2-rigid-validation-results-assets"
    old=SOURCE/"docs/report/2026-10-31-05-facet-v2-physical-edge-mask-assets/rf.npz"
    index={r["task_id"]:r for r in json.loads((main/"raw-rf-index.json").read_text(encoding="utf8"))}
    files={str(p.relative_to(SOURCE)).replace("\\","/"):sha(p) for p in
           (main/"raw-rf-index.json",main/"raw-rf.npz",main/"qualification-controls.csv",old)}
    (folder/"physical-inputs.json").write_text(json.dumps(files,indent=2),encoding="utf8")
    for key in dict.fromkeys(r["case"] for r in decisions):
        case,pulse,freq=case_pulse(key)
        row=next(r for r in decisions if r["case"]==key and r["component"]=="S")
        with (np.load(DATA/row["candidate"],allow_pickle=False) as cand,
              np.load(DATA/row["reference"],allow_pickle=False) as ref,
              np.load(DATA/row["cross"],allow_pickle=False) as cross):
            f=ref["K_forward"]; s=ref["K_S"]
            diag=np.arange(32)
            for label,source in (("candidate",cand),("reference",ref),("cross",cross)):
                for component in ("S",) if key=="cyl" else ("S","E","T"):
                    raw=source["K_"+component]
                    h=source["H_"+component]
                    rf=source["D_"+component]
                    direct=direct_rf(raw.astype(complex).mean(axis=0),pulse)
                    value=pct(direct,rf)
                    if value > 1e-8: raise ValueError("Explicit DFT and archive RF differ")
                    closure.append(dict(case=key,source=label,component=component,
                                        direct_dft_vs_stored_D_pct=value,
                                        reciprocity_all_pairs_pct=pct(raw.swapaxes(0,1),raw)))
            for label,refdata in (("primary",ref),("alternate",cross)):
                f=refdata["K_forward"];s=refdata["K_S"]
                antisym=np.linalg.norm(f-f.swapaxes(0,1),axis=2)
                it,ir=np.unravel_index(np.argmax(antisym),antisym.shape)
                directed.append(dict(case=key,operator=label,surface_vs_symmetrized_forward_fmc_pct=
                                     pct(s,(f+f.swapaxes(0,1))/2),surface_vs_forward_fmc_pct=pct(s,f),
                                     diagonal_surface_vs_forward_pct=pct(s[diag,diag],f[diag,diag]),
                                     largest_forward_reverse_absolute_l2=float(antisym[it,ir]),
                                     pair_tx_1based=int(it+1),pair_rx_1based=int(ir+1),
                                     surface_vs_forward_at_pair_pct=pct(s[it,ir],f[it,ir]),
                                     coherent_surface_vs_forward_H_pct=pct(refdata["H_S"],refdata["H_forward"]),
                                     coherent_surface_vs_forward_D_pct=pct(refdata["D_S"],refdata["D_forward"])))
            if key=="cyl":
                mesh=SOURCE/"examples/data/facet-v2-20261031-ka-convergence-a/finite-cylinder-hull-G4/arrays.npz"
                original=mesh.parent.parent/"finite-reference-cylinder/arrays.npz"
                with np.load(mesh) as lattice,np.load(original) as smooth:
                    for z in (lattice,smooth):
                        np.testing.assert_array_equal(z["time"],pulse["time"])
                        np.testing.assert_array_equal(z["frequencies"],freq)
                        np.testing.assert_array_equal(z["pulse"],pulse["samples"])
                    for signal,field in (("H","H"),("D","rf")):
                        legacy.append(dict(case=key,job="archived-single-sided-canonical",
                                           signal=signal,global_error_pct=pct(lattice[field],smooth[field]),
                                           worst_error_pct=np.max(100*np.linalg.norm(lattice[field]-smooth[field],axis=1)/
                                                                  np.linalg.norm(smooth[field],axis=1))))
                continue
            job=index[case.case_id+":comsol_mesh5"]
            if job["case_sha256"]!=case_digest(case) or job["settings"]["bem_divisions"]!=5:
                raise ValueError("Historical COMSOL case identity mismatch")
            with np.load(main/"raw-rf.npz") as bem, np.load(old) as table:
                np.testing.assert_array_equal(bem[job["arrays"]["time"]],pulse["time"])
                np.testing.assert_array_equal(bem[job["arrays"]["rf"]],table[f"B_polyhedron_ka{key[1:]}_G1_BEM"])
            legacy.append(dict(case=key,job=job["task_id"],case_sha256=job["case_sha256"],
                               raw_key=job["arrays"]["rf"],time_key=job["arrays"]["time"]))
    for name,rows in (("directed",directed),("reconstruction",closure),("full-wave-identity",legacy)):
        write_csv(folder/(name+".csv"),rows)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    diagnostics(p.parse_args().folder)
