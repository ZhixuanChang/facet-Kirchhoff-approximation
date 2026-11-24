"""Native arithmetic dispatch is distinct from numerical qualification."""
from dataclasses import replace
import numpy as np
import pytest
from layered_v2_cpp_cases import make_case


@pytest.mark.parametrize("name,mode", [("small_layered_soft", "direct"), ("small_layered_rigid", "direct"),
                                      ("small_layered_soft", "spreading"), ("small_layered_rigid", "spreading"),
                                      ("small_streamed", "direct"), ("small_streamed", "streamed")])
def test_fp32_dispatch_covers_all_native_stages(name, mode):
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
    case = make_case(name, mode=mode)
    with prepare_layered_facet_v2_cuda_cpp(case.scene, case.record, case.policy) as mixed:
        digest = mixed._prepared.summary()
    with prepare_layered_facet_v2_cuda_cpp(case.scene, case.record, case.policy, precision="fp32_execution") as plan:
        assert plan._prepared.summary() == digest
        response = plan.response_block([800000., 1200000., 800000.], [1, 0])
        assert response.dtype == np.complex64 and np.array_equal(response[..., 0], response[..., 2])
        actual = list(plan.iter_fmc([1, 0], True, True, return_spectrum=True))
        stats = plan.stats()
        expected = {"rays", "visibility", "surface", "edges", "accumulation", "fft"}
        if name.startswith("small_layered"):
            expected.add("background")
        if mode == "spreading":
            expected |= {"interpolation_table", "deposition"}
        for stage in expected:
            assert stats["precision_map"][stage] == "float32"
            assert stats["native_stage_counts"]["float32"][stage] > 0
        assert not any(stats["native_stage_counts"]["float64"].values())
        assert stats["precision_map"]["fft_type"] == "cuFFT C2R / C2C"
        assert stats["probe_executions"] > 0 and stats["precision_map"]["planning_probes"] == "float64"
        for firing in actual:
            assert firing.time.dtype == np.float64
            for output in ("rf", "component_rf", "mechanism_rf"):
                assert getattr(firing, output).dtype == np.float32
                assert np.all(np.isfinite(getattr(firing, output)))
        repeated = list(plan.iter_fmc([1, 0], True, True, return_spectrum=True))
        for a, b in zip(actual, repeated):
            for output in ("rf", "spectrum", "component_rf", "mechanism_rf"):
                assert np.array_equal(getattr(a, output), getattr(b, output))


def test_fp32_does_not_retry_with_double():
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
    case = make_case("small_streamed", mode="direct")
    layers = tuple(replace(layer, rho=1e40) for layer in case.scene.medium.layers)
    scene = replace(case.scene, medium=replace(case.scene.medium, layers=layers))
    with prepare_layered_facet_v2_cuda_cpp(scene, case.record, case.policy, precision="fp32_execution") as plan:
        with pytest.raises(FloatingPointError):
            plan.response_block([800000.], [0])
        counts = plan.stats()["native_stage_counts"]
        assert counts["float32"]["rays"] > 0
        assert not any(counts["float64"].values())


def test_precision_report_preserves_unqualified_cases():
    from tools.layered_v2_cpp_validation.qualify import audit_output
    reference = np.array([[1., -.5, .25], [0., 0., 0.]])
    failed = reference.astype(np.float32)
    failed[0, 1] += .01
    failed[1, 0] = 1e-10
    rows = audit_output(failed, reference, case_id="deliberate-failure", precision="fp32_execution", output="rf",
                        structural_zero=np.array([[False], [True]]))
    assert len(rows) == 4
    assert {row["tolerance"] for row in rows} == {1e-6, 1e-5}
    assert all(row["case_id"] == "deliberate-failure" and not row["passed"] for row in rows)
    assert any(row["kind"] == "structural_zero" for row in rows)
    assert all(row["group"] in ([0], [1]) for row in rows)


@pytest.mark.parametrize("mode", ["direct", "streamed"])
def test_accuracy_worker_captures_all_queries_and_diagnostics(mode):
    from tools.layered_v2_cpp_validation.worker import WorkerSession, run_case
    case = make_case("small_streamed", mode=mode)
    with WorkerSession(clock=lambda: 0.) as session:
        record = run_case(case, "python", "python_fp64", "all", "cold", session, qualification=True)
        assert record["status"] == "complete", record.get("error")
        assert record["call_seconds"] == 0.
        assert record["query_tx_ids"] == [0, 1]
        assert session.output_data["response"].shape == (3, 1, 2, 2, 3)
        if mode == "direct":
            assert record["firing_diagnostics"]["0"]["direct"]["surface"]["valid_ray_count"] > 0
        else:
            assert record["firing_diagnostics"]["0"] is None


def test_precision_audit_exit_status_and_missing_evidence(tmp_path):
    import json
    from tools.layered_v2_cpp_validation.manifest import freeze_manifest
    from tools.layered_v2_cpp_validation.worker import WorkerSession, run_case, json_safe
    from tools.layered_v2_cpp_validation.qualify import run_precision_audit
    case = make_case("small_streamed", mode="direct")
    manifest = tmp_path/"manifest.json"
    digest = freeze_manifest([case], manifest)
    index = dict(manifest_sha256=digest, acquisitions=[])
    for precision in ("python_fp64", "mixed", "fp32_execution"):
        with WorkerSession(clock=lambda: 0.) as session:
            record = run_case(case, "python" if precision == "python_fp64" else "cuda_cpp", precision,
                              "all", "cold", session, qualification=True)
            assert record["status"] == "complete", record.get("error")
            if precision == "fp32_execution":
                session.output_data["tx_0_rf"][0, 100] += 1.
            arrays = tmp_path/(precision+".npz")
            np.savez(arrays, **session.output_data)
            record["output_path"] = str(arrays)
            supervisor = tmp_path/(precision+".json")
            supervisor.write_text(json.dumps(json_safe(dict(records=[record]))), encoding="utf-8")
            index["acquisitions"].append(dict(case_id=case.case_id, mode=case.mode, precision=precision,
                                               record_path=str(supervisor)))
    path = tmp_path/"acquisitions.json"
    path.write_text(json.dumps(index), encoding="utf-8")
    rows = run_precision_audit(manifest, tmp_path)
    assert all(row["passed"] for row in rows if row["precision"] == "mixed")
    assert json.loads((tmp_path/"precision-summary.json").read_text())["exit_code"] == 2
    index["acquisitions"].pop()
    path.write_text(json.dumps(index), encoding="utf-8")
    run_precision_audit(manifest, tmp_path)
    assert json.loads((tmp_path/"precision-summary.json").read_text())["exit_code"] == 1


def test_compiled_float_kernels_have_no_double_arithmetic():
    from pathlib import Path
    import os
    from tools.audit_v2_cuda_arithmetic import audit_binary, KERNELS
    from muss.sim.layered_facet_v2_cuda_cpp import _load_v2_native
    toolkit = Path(os.environ.get("CUDA_HOME", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.5"))
    rows = audit_binary(_load_v2_native().__file__, toolkit/"bin"/("cuobjdump.exe" if os.name == "nt" else "cuobjdump"))
    assert {row["kernel"] for row in rows} == set(KERNELS)
    assert not [row for row in rows if row["double_arithmetic"]]


def test_reference_reuse_requires_matching_oracle_and_full_evidence(tmp_path):
    import copy
    import json
    from tools.layered_v2_cpp_validation.manifest import freeze_manifest
    from tools.layered_v2_cpp_validation.worker import WorkerSession, run_case, json_safe
    from tools.layered_v2_cpp_validation.qualify import reusable_python_references
    case = make_case("small_streamed", mode="direct")
    manifest_path = tmp_path/"manifest.json"
    freeze_manifest([case], manifest_path)
    manifest = json.loads(manifest_path.read_text())
    accuracy = tmp_path/"accuracy"
    accuracy.mkdir()
    with WorkerSession(clock=lambda: 0.) as session:
        record = run_case(case, "python", "python_fp64", "all", "cold", session, qualification=True)
        assert record["status"] == "complete"
        arrays = accuracy/"reference.npz"
        np.savez(arrays, **session.output_data)
    record["output_path"] = str(arrays)
    record_path = accuracy/"supervisor.json"
    record_path.write_text(json.dumps(json_safe(dict(records=[record]))), encoding="utf-8")
    row = dict(case_id=case.case_id, mode=case.mode, precision="python_fp64", status="complete", record_path=str(record_path))
    index = accuracy/"acquisitions.json"
    index.write_text(json.dumps(dict(manifest_sha256=manifest["manifest_sha256"], acquisitions=[row])), encoding="utf-8")
    reused = reusable_python_references(index, manifest)
    evidence = reused[(case.case_id, case.mode)]["reused_reference"]
    assert evidence["manifest_sha256"] == manifest["manifest_sha256"]
    assert len(evidence["output_sha256"]) == len(evidence["record_sha256"]) == 64
    changed = copy.deepcopy(manifest)
    changed["oracle"]["baseline_revision"] = "different"
    with pytest.raises(ValueError, match="oracle"):
        reusable_python_references(index, changed)
    changed = copy.deepcopy(manifest)
    changed["cases"][0]["input_sha256"] = "different"
    with pytest.raises(ValueError, match="inputs"):
        reusable_python_references(index, changed)
    record["status"] = "failed"
    record_path.write_text(json.dumps(json_safe(dict(records=[record]))), encoding="utf-8")
    assert not reusable_python_references(index, manifest)
