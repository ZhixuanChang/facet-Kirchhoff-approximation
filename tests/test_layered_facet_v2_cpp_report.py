"""Performance conclusions retain lifecycle, precision and missing-evidence gates."""
import json
from types import SimpleNamespace


def records():
    return [dict(case_id="sphere_80", mode="direct", outputs="rf", lifecycle=life, precision=precision,
                 status="complete", call_seconds=seconds, stats={})
            for precision, factor in (("python_fp64", 1.), ("mixed", .25), ("fp32_execution", .125))
            for life, base in (("cold", 20.), ("complete", 10.), ("resident", 8.))
            for seconds in (base*factor, base*factor, base*factor)]


def qualification():
    return SimpleNamespace(completed=True, mixed_qualified=True, missing_matrix_rows=[], manifest_sha256="digest",
                           rows=[dict(case_id="sphere_80", mode="direct", precision=p, passed=passed,
                                      status="passed" if passed else "unqualified", tolerance=1e-5)
                                 for p, passed in (("mixed", True), ("fp32_execution", False))])


def report(tmp_path, values, q=None, gate=None):
    from tools.layered_v2_cpp_validation.report import write_report
    path = tmp_path/"report.md"
    write_report(values, qualification() if q is None else q, gate, path)
    return json.loads(path.with_suffix(".json").read_text())


def test_report_separates_cold_complete_and_resident(tmp_path):
    result = report(tmp_path, records())
    rows = result["comparisons"]
    mixed = {r["lifecycle"]: r for r in rows if r["precision"] == "mixed"}
    assert mixed["cold"]["python_median_seconds"] == 20.
    assert mixed["complete"]["native_median_seconds"] == 2.5
    assert mixed["resident"]["native_median_seconds"] == 2.
    assert all(r["exact_speedup"] == 4. for r in mixed.values())
    fp32 = next(r for r in rows if r["precision"] == "fp32_execution" and r["lifecycle"] == "complete")
    assert fp32["mixed_over_fp32"] == 2.


def test_timeout_is_not_exact_speedup(tmp_path):
    values = records()
    next(r for r in values if r["precision"] == "mixed" and r["lifecycle"] == "complete")["status"] = "timeout"
    result = report(tmp_path, values)
    row = next(r for r in result["comparisons"] if r["precision"] == "mixed" and r["lifecycle"] == "complete")
    assert row["exact_speedup"] is None and row["status"] == "incomplete"
    assert row["native_samples"] == [2.5, 2.5]


def test_unqualified_fp32_cannot_be_fast_solution(tmp_path):
    result = report(tmp_path, records())
    assert all(not r["qualified_fast_solution"] for r in result["comparisons"] if r["precision"] == "fp32_execution")


def test_missing_speed_gate_cannot_complete(tmp_path):
    result = report(tmp_path, records())
    assert result["performance_gate_pending"] and not result["completed"]


def test_confirmed_gate_requires_all_cases_and_three_repetitions(tmp_path):
    gate = dict(confirmed=True, minimum_speedup=2., cases=[["sphere_80", "direct"]])
    assert report(tmp_path, records(), gate=gate)["completed"]
    gate["cases"].append(["sphere_500", "streamed"])
    assert not report(tmp_path, records(), gate=gate)["completed"]


def test_incomplete_functional_qualification_cannot_be_fast_solution(tmp_path):
    q = qualification()
    q.completed = False
    result = report(tmp_path, records(), q=q)
    assert not any(r["qualified_fast_solution"] for r in result["comparisons"])


def test_partial_supervisor_record_retains_configuration(tmp_path):
    from tools.layered_v2_cpp_validation.report import load_performance_records
    supervisor = tmp_path/"supervisor.json"
    supervisor.write_text(json.dumps(dict(status="timeout", records=[dict(lifecycle="complete", status="running", call_seconds=None)])))
    summary = [dict(case_id="sphere_500", mode="streamed", record_path=str(supervisor))]
    (tmp_path/"summary-cuda_cpp-mixed-rf-12345678.json").write_text(json.dumps(summary))
    row = load_performance_records(tmp_path)[0]
    assert row["case_id"] == "sphere_500" and row["mode"] == "streamed"
    assert row["precision"] == "mixed" and row["outputs"] == "rf"
    assert row["status"] == "timeout" and row["call_seconds"] is None
