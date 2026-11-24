"""Report paired complete acquisitions without promoting unqualified fast results."""
from collections import defaultdict
import argparse
import json
import math
from pathlib import Path
import statistics
from .qualify import _read_manifest
from .runner import _atomic_json


def write_report(run_records, qualification, speed_gate, output):
    grouped = defaultdict(list)
    combinations = set()
    for record in run_records:
        key = tuple(record[name] for name in ("case_id", "mode", "outputs", "lifecycle"))
        combinations.add(key)
        grouped[key+(record["precision"],)].append(record)
    def samples(key, precision):
        all_rows = grouped[key+(precision,)]
        complete = [r for r in all_rows if r["status"] == "complete" and isinstance(r["call_seconds"], (int, float))
                    and math.isfinite(r["call_seconds"]) and r["call_seconds"] > 0]
        values = [r["call_seconds"] for r in complete]
        valid = bool(all_rows) and len(complete) == len(all_rows) and all(value > 0 for value in values)
        return values, statistics.median(values) if values else None, valid, all_rows
    comparisons = []
    for key in sorted(combinations):
        reference, reference_median, reference_ok, reference_rows = samples(key, "python_fp64")
        mixed, mixed_median, mixed_ok, _ = samples(key, "mixed")
        for precision in ("mixed", "fp32_execution"):
            values, median, native_ok, native_rows = samples(key, precision)
            exact = reference_ok and native_ok
            case_rows = [r for r in qualification.rows if (r["case_id"], r["mode"], r["precision"]) == (*key[:2], precision)]
            gate_rows = case_rows if precision == "mixed" else [r for r in case_rows if r.get("tolerance", 1e-5) == 1e-5]
            qualified = bool(gate_rows) and all(row["passed"] for row in gate_rows)
            ratio = reference_median/median if exact else None
            row = dict(zip(("case_id", "mode", "outputs", "lifecycle"), key))
            row.update(precision=precision, status="complete" if exact else "incomplete",
                       python_samples=reference, native_samples=values,
                       python_median_seconds=reference_median, native_median_seconds=median,
                       exact_speedup=ratio, numerically_qualified=qualified,
                       qualified_fast_solution=bool(qualification.completed and qualified and ratio is not None and ratio > 1),
                       mixed_over_fp32=mixed_median/median if precision == "fp32_execution" and mixed_ok and native_ok else None,
                       sample_details=[dict(seconds=r["call_seconds"], status=r["status"],
                                            source=r.get("source"), stats=r.get("stats", {})) for r in native_rows])
            comparisons.append(row)
    pending = not speed_gate or speed_gate.get("confirmed") is not True
    gate_rows = []
    if not pending:
        if speed_gate.get("minimum_speedup", 0) <= 0 or not speed_gate.get("cases"):
            raise ValueError("Confirmed speed gate needs a positive threshold and explicit cases")
        for case_id, mode in speed_gate["cases"]:
            found = [r for r in comparisons if (r["case_id"], r["mode"], r["precision"], r["outputs"], r["lifecycle"])
                     == (case_id, mode, "mixed", "rf", "complete")]
            passed = (len(found) == 1 and found[0]["numerically_qualified"] and found[0]["exact_speedup"] is not None
                      and min(len(found[0]["native_samples"]), len(found[0]["python_samples"])) >= 3
                      and found[0]["exact_speedup"] >= speed_gate["minimum_speedup"])
            gate_rows.append(dict(case_id=case_id, mode=mode, passed=passed))
    passed = bool(gate_rows) and all(row["passed"] for row in gate_rows)
    payload = dict(manifest_sha256=qualification.manifest_sha256, functional_qualification_complete=qualification.completed,
                   mixed_qualified=qualification.mixed_qualified, missing_matrix_rows=qualification.missing_matrix_rows,
                   performance_gate_pending=pending, performance_gate_passed=passed, speed_gate=speed_gate,
                   completed=bool(qualification.completed and not pending and passed), gate_rows=gate_rows,
                   comparisons=comparisons)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json(output.with_suffix(".json"), payload)
    text = ["# Facet V2 CUDA C++ accuracy and performance", "",
            "Complete-call latency includes preparation, native execution and requested host outputs. Import and file I/O are excluded. Cold process calls and resident-plan execution are reported separately. All sample times, resource counters and source records are in the JSON sidecar.", "",
            f"Functional qualification complete: **{qualification.completed}**. Mixed precision qualified: **{qualification.mixed_qualified}**.", "",
            "Performance gate: **pending user confirmation**." if pending else f"Confirmed performance gate passed: **{passed}**.", "",
            "FP32 timing is an arithmetic comparison; a faster unqualified result is not a qualified solution. FP32 qualification below uses the relaxed $10^{-5}$ gate, including exact structural and mask requirements. Mixed uses $10^{-6}$.", "",
            "| Case / mode | Outputs | Lifecycle | Precision | Python median (s) | Native median (s) | Speedup | Mixed / FP32 | Qualified | Samples Py/native |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    def number(value):
        return "incomplete" if value is None else f"{value:.6g}"
    for r in comparisons:
        text.append(f"| {r['case_id']} / {r['mode']} | {r['outputs']} | {r['lifecycle']} | {r['precision']} | "
                    f"{number(r['python_median_seconds'])} | {number(r['native_median_seconds'])} | "
                    f"{number(r['exact_speedup'])} | {number(r['mixed_over_fp32']) if r['precision']=='fp32_execution' else '-'} | "
                    f"{r['numerically_qualified']} | {len(r['python_samples'])}/{len(r['native_samples'])} |")
    text += ["", "Historical frozen research tests were not recertified. Numerical agreement here is with the current Python V2 model and does not expand its physical qualification.", ""]
    output.write_text("\n".join(text), encoding="utf-8")


def load_performance_records(run):
    run = Path(run)
    records = []
    for path in sorted(run.glob("summary-*.json")):
        parts = path.stem.split("-")
        if len(parts) != 5:
            raise ValueError("Unrecognized performance summary filename")
        for row in json.loads(path.read_text()):
            if not row.get("record_path"):
                continue
            result = json.loads(Path(row["record_path"]).read_text())
            for record in result["records"]:
                record = dict(case_id=row["case_id"], mode=row["mode"], precision=parts[2], outputs=parts[3], **{
                    key: value for key, value in record.items() if key not in ("case_id", "mode", "precision", "outputs")},
                    source=row["record_path"])
                if result["status"] != "complete":
                    record["status"] = result["status"]
                records.append(record)
    return records


def load_accuracy_records(run):
    records = []
    index = json.loads((Path(run)/"accuracy/acquisitions.json").read_text())
    for row in index["acquisitions"]:
        if row.get("record_path"):
            result = json.loads(Path(row["record_path"]).read_text())
            records.extend(dict(r, source=row["record_path"], status=r["status"] if result["status"] == "complete" else result["status"])
                           for r in result["records"])
    return records


def main():
    from .qualification import qualify_manifest, binary_identity
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--performance", type=Path, required=True)
    parser.add_argument("--qualification", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--speed-gate", type=Path)
    args = parser.parse_args()
    manifests = [_read_manifest(path/"manifest.json") for path in (args.baseline, args.performance, args.qualification)]
    for field in ("cases", "oracle", "python", "thread_configuration", "python_spreading_receiver_pool_max_workers"):
        if any(m[field] != manifests[0][field] for m in manifests[1:]):
            raise ValueError(f"Benchmark inputs or reference environment differ: {field}")
    identity = json.loads((args.performance/"native-identity.json").read_text())
    index = json.loads((args.qualification/"accuracy/acquisitions.json").read_text())
    if identity["before"] != identity.get("after") or identity["before"] != binary_identity() or identity["before"] != index["native_binary_sha256"]:
        raise ValueError("Performance and qualification build identities differ")
    qualification = qualify_manifest(args.qualification/"manifest.json", precision="mixed", report_dir=args.qualification)
    records = load_performance_records(args.baseline)+load_performance_records(args.performance)+load_accuracy_records(args.qualification)
    gate = None if args.speed_gate is None else json.loads(args.speed_gate.read_text())
    write_report(records, qualification, gate, args.output)


if __name__ == "__main__":
    main()
