"""Regrade archived irregular-target RF and draw one fixed-channel comparison."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PREFIX = "2026-10-31-"
MAIN = PREFIX + "01-facet-v2-rigid-validation-results-assets"
SUPPLEMENT = PREFIX + "03-facet-v2-ka-supplement-assets"
EDGE = PREFIX + "05-facet-v2-physical-edge-mask-assets"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def comparison(records, case, geometry, candidate, reference, a, b, role):
    check(a.shape == b.shape == (32, 256) and np.isfinite(a).all() and np.isfinite(b).all(),
          "Missing, malformed or nonfinite RF")
    energy = np.linalg.norm(b, axis=1)
    check(np.all(energy > 0), "Zero reference channel")
    residual = a-b
    per = 100*np.linalg.norm(residual, axis=1)/energy
    value = 100*np.linalg.norm(residual)/np.linalg.norm(b)
    records.append(dict(case=case, ka_geometry=geometry, candidate=candidate, reference=reference,
                        global_rf_pct=value, max_channel_rf_pct=per.max(),
                        worst_rx_1based=int(per.argmax()+1), reference_role=role))
    return value


def collect(report_dir):
    base, supp, edge = [report_dir/name for name in (MAIN, SUPPLEMENT, EDGE)]
    manifest = {c["case_id"]: c for c in read_json(base/"manifest.json")["cases"]}
    original = {r["task_id"]: r for r in read_json(base/"raw-rf-index.json")}
    later = {r["task"]: r for r in read_json(supp/"rf-index.json") if "recipe" in r}
    summary = read_json(supp/"summary.json")
    previous = {(r["case_id"],r["level"]): r for r in summary["auxiliary"]}
    results, traces = [], []
    with np.load(base/"raw-rf.npz") as baseline, np.load(supp/"rf.npz") as extra, np.load(edge/"rf.npz") as filtered:
        for item in summary["primary"]:
            case, level = item["case_id"], item["level"]
            key = case.replace("-", "_")
            geo = f"G{level}"
            stem = f"{key}_{geo}"
            ref_job = later[item["selected_reference_task"]]
            check(ref_job["recipe"]["case"] == manifest[case] and
                  ref_job["parts"] == ["classical_ka","reciprocal_ka"] and item["reference_converged"],
                  "Invalid matched classical KA selection")
            ref = ref_job["array_prefix"]
            t = extra[ref+"_time"]
            ka = extra[ref+"_parts"][0]
            np.testing.assert_array_equal(ka, filtered[stem+"_KA"])
            kw_info = original[case+":kwave_rho300"]
            check(kw_info["settings"]["density_ratio"] == 300 and kw_info["settings"]["grid_spacing"] == .0002,
                  "Wrong selected k-Wave run")
            kw = baseline[kw_info["arrays"]["rf"]]
            np.testing.assert_array_equal(t, baseline[kw_info["arrays"]["time"]])
            if level == 1:
                bem_info = original[case+":comsol_mesh5"]
                check(bem_info["settings"]["bem_divisions"] == 5 and
                      bem_info["case_sha256"] == kw_info["case_sha256"], "Wrong G1 BEM")
                bem = baseline[bem_info["arrays"]["rf"]]
                np.testing.assert_array_equal(t, baseline[bem_info["arrays"]["time"]])
            else:
                chosen = [r for r in later.values() if r["recipe"]["kind"] == "comsol"
                          and r["recipe"]["case"] == manifest[case] and r["task"].startswith(case+"-G2-")]
                check(len(chosen) == 1, "Missing or ambiguous G2 BEM")
                bem = extra[chosen[0]["array_prefix"]+"_rf"]
                np.testing.assert_array_equal(t, extra[chosen[0]["array_prefix"]+"_time"])
            np.testing.assert_array_equal(bem, filtered[stem+"_BEM"])
            prior = previous[(case, level)]
            bem_role = prior["pde_qualification"]
            measured = comparison(results,case,geo,"classical_KA_proxy","COMSOL_BEM",ka,bem,bem_role)
            np.testing.assert_allclose(measured,100*prior["classicalKA_vs_BEM"],atol=1e-12)
            comparison(results,case,geo,"classical_KA_proxy","kWave_rho300",ka,kw,"diagnostic_only")
            measured = comparison(results,case,geo,"native_converged_total","COMSOL_BEM",
                                  filtered[stem+"_original"],bem,bem_role)
            np.testing.assert_allclose(measured,100*prior["native_total_vs_BEM"],atol=1e-12)
            comparison(results,case,geo,"physical_edge_mask","COMSOL_BEM",
                       filtered[stem+"_masked"],bem,bem_role)
            if level == 1:
                comparison(results,case,geo,"kWave_rho300","COMSOL_BEM",kw,bem,
                           "diagnostic_cross_model_G1_qualified_BEM")
                native = original[case+":native:stream64"]
                np.testing.assert_array_equal(t,baseline[native["arrays"]["time"]])
                low = baseline[native["arrays"]["rf"]]
                comparison(results,case,geo,"native_original_q4","COMSOL_BEM",low,bem,bem_role)
                comparison(results,case,geo,"native_original_q4","kWave_rho300",low,kw,"diagnostic_only")
                traces.append((case,t,ka[15],bem[15],kw[15]))
                if manifest[case]["shape"] == "egg":
                    selected_order = next(z["smooth_order"] for z in summary["geometry"]
                                          if z["case_id"] == case and z["level"] == 1)
                    smooth_job = later[f"{case}-G0-smooth-q{selected_order}-a2x2-s0"]
                    check(smooth_job["recipe"]["case"] == manifest[case], "Different smooth target")
                    smooth = extra[smooth_job["array_prefix"]+"_rf"]
                    np.testing.assert_array_equal(t,extra[smooth_job["array_prefix"]+"_time"])
                    np.testing.assert_array_equal(smooth,filtered[key+"_smooth_KA"])
                    comparison(results,case,"smooth","classical_KA_smooth","kWave_rho300",
                               smooth,kw,"diagnostic_only")
    check(len(results) == 38 and len(traces) == 4, "Incomplete summary")
    return results, traces


def draw(traces, output):
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.8), sharex=True, sharey=True)
    traces = sorted(traces, key=lambda x: x[0])
    styles = [("#006899", "--", "KA on G1 facets"), ("#252525", "-", "COMSOL (rigid G1)"),
              ("#ac4800", ":", "k-Wave (finite impedance)")]
    limit = 1.10*max(max(abs(wave).max() for wave in t[2:])/abs(t[3]).max() for t in traces)
    for ax, (case,time,ka,bem,kw) in zip(axes.flat,traces,strict=True):
        _,shape,scale = case.split("-")
        label = {"egg":"Smooth egg, G1 proxy", "polyhedron":"Oblique polyhedron"}[shape]
        ax.set_title(f"{label}  |  ka = {scale[2:]}", loc="left", fontsize=10.5)
        for wave,(color,ls,name) in zip((ka,bem,kw),styles,strict=True):
            ax.plot(time*1e6, wave/max(abs(bem)), color=color, ls=ls, lw=1.5, label=name)
        ax.set_xlim(time[0]*1e6,time[-1]*1e6)
        ax.set_ylim(-limit,limit)
        ax.grid(alpha=.18)
        ax.spines[["top","right"]].set_visible(False)
    for ax in axes[:,0]:
        ax.set_ylabel("RF / COMSOL peak")
    for ax in axes[-1,:]:
        ax.set_xlabel("Time (microseconds)")
    fig.suptitle("Irregular targets: signed echoes at receive element 16 of 32",
                 ha="left",x=.085,y=.98,fontsize=13)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc="upper center",
               bbox_to_anchor=(.51,.935),ncol=3,frameon=False,fontsize=9)
    fig.subplots_adjust(top=.80,bottom=.10,left=.09,right=.98,wspace=.10,hspace=.37)
    fig.savefig(output/"irregular-rf.png",dpi=180,facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=Path("docs/report"))
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    results, traces = collect(args.report_dir)
    with (args.output/"irregular-rf-metrics.csv").open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(results[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    draw(traces,args.output)
    print(f"{len(results)} comparisons, four fixed-channel traces, all input RF 32 x 256")


if __name__ == "__main__":
    main()
