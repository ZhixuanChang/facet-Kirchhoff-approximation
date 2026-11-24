"""Collect all requested channel checks and reconcile each selected run to disk."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from s_bvh_campaign.core import json_write, manifest, sha256


CANDIDATES={"sphere":"mesh-final-sphere","cylinder":"fp64-a24","ovoid":"mesh-final-ovoid"}


def remaining_checks(root):
    from channels_compare import compare
    for shape,candidate in CANDIDATES.items():
        checks=[("basis-qc","split25-416","25-r1"),
                ("split25-416","split25-480","25-r2"),
                ("split25-480","physical-"+shape,"25-direct")]
        if shape!="cylinder":
            checks.extend([(candidate,"physical-"+shape,"accept"),(candidate,"fixed-ap-"+shape,"ap-fixed")])
        for left,right,label in checks:
            a=root/("channels-"+left)/shape
            b=root/("channels-"+right)/shape
            out=root/("channels-"+label+"-"+shape)
            if not out.exists() and all((src/"manifest.json").is_file() for src in (a,b)):
                compare(a,b,out)


def verify(folder):
    entries=json.loads((folder/"manifest.json").read_text())
    names={p.relative_to(folder).as_posix() for p in folder.rglob("*")
           if p.is_file() and p.name!="manifest.json"}
    if names!=set(entries):
        raise ValueError(f"Manifest membership mismatch in {folder}")
    for name,record in entries.items():
        path=folder/name
        if path.stat().st_size!=record["bytes"] or sha256(path)!=record["sha256"]:
            raise ValueError(f"Integrity mismatch: {path}")
    return dict(files=len(names),bytes=sum(v["bytes"] for v in entries.values()),
                manifest_sha256=sha256(folder/"manifest.json"))


def main(root, output):
    rows={}
    inventory={}
    for shape,candidate in CANDIDATES.items():
        qc="quad-cyl-fp64" if shape=="cylinder" else f"quad-final-{shape}"
        controls={"reference_step_1":f"25-r1-{shape}","reference_step_2":f"25-r2-{shape}",
                  "reference_port_interpolation":f"25-direct-{shape}",
                  "candidate_vs_direct_reference":"accept-cyl-fp64" if shape=="cylinder" else f"accept-{shape}",
                  "fixed_geometry_surface":qc,
                  "fixed_geometry_aperture":"ap-cyl-fp64" if shape=="cylinder" else f"ap-fixed-{shape}",
                  "original_surface_aperture":f"ap-ref-{shape}"}
        checks={}
        for label,name in controls.items():
            run=root/("channels-"+name)
            inventory[run.name]=verify(run)
            comp=json.loads((run/"comparison.json").read_text())
            checks[label]=dict(run=run.name,metrics={k:[v["overall_l2"],v["max_channel_l2"]]
                                                  for k,v in comp["metrics"].items()})
            gate="pass_1pct_2pct" if label=="candidate_vs_direct_reference" else "pass_both_0p1pct"
            checks[label]["passed"]=all(v[gate] for v in comp["metrics"].values())
        acquisition=root/("channels-"+candidate)/shape
        physical=root/("channels-physical-"+shape)/shape
        for run in (acquisition,physical):
            inventory[run.relative_to(root).as_posix()]=verify(run)
        meta=json.loads((acquisition/"metadata.json").read_text())
        resources=root/("channels-resources-fp64" if shape=="cylinder" else "channels-resources-01")
        inventory[resources.name]=verify(resources)
        resource=json.loads((resources/(shape+"-resource.json")).read_text())
        rows[shape]=dict(candidate=acquisition.relative_to(root).as_posix(),
             independent_128_by_128_reference=physical.relative_to(root).as_posix(),
             checks=checks,all_checks_passed=all(v["passed"] for v in checks.values()),
             surface_rule=meta["surface_rule"],level=meta["level"],order=meta["order"],
             aperture=meta["aperture_order"],nodes=meta["nodes_total"],
             potentially_illuminated_nodes=meta["nodes_possibly_illuminated"],
             candidate_seconds=meta["seconds_through_arrays"],adapter_device_bytes=meta["adapter_allocated_device_bytes"],
             separate_replay_seconds_with_hash_verify=resource["seconds_with_hash_verify"],
             separate_replay_process_peak_working_set_bytes=resource["lifetime_peak_working_set_bytes"],
             separate_replay_evidence=resources.name,output_spectrum_dtype="complex64",output_rf_dtype="float32",
             gridding_arithmetic="FP64" if shape=="cylinder" else "mixed FP64 geometry, FP32 lag storage/accumulation")
    inventory["channels-native-qualification"]=verify(root/"channels-native-qualification")
    output.mkdir(parents=True,exist_ok=False)
    json_write(output/"report.json",dict(targets=rows,inventory=inventory,
                    metric_pairs=["overall_relative_l2","maximum_individual_channel_relative_l2"],
                    selected_full_matrix_native_crosscheck=json.loads((root/"channels-native-qualification"/"report.json").read_text()),
                    program_sha256=sha256(__file__)))
    manifest(output)
    print(json.dumps({shape:row["all_checks_passed"] for shape,row in rows.items()}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path);p.add_argument("output",type=Path,nargs="?")
    p.add_argument("--available-comparisons",action="store_true")
    a=p.parse_args()
    if a.available_comparisons:
        remaining_checks(a.root)
    else:
        if a.output is None: p.error("output folder is required for the report")
        main(a.root,a.output)
