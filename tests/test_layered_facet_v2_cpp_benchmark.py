"""Supervisor ownership, accounting, coverage and warm-call lifecycle contracts."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pytest


def request(command, output_dir):
    return dict(stage="stage1", case_id="test", mode="direct", backend="python",
                precision="python_fp64", outputs="rf", lifecycles=["cold"],
                expected_tx_ids=[0, 1], expected_active_bins=[1, 2, 3],
                output_dir=str(output_dir), _command=[sys.executable, "-u", "-c", command])


def test_timeout_stops_owned_process_tree(tmp_path):
    from tools.layered_v2_cpp_validation.runner import supervise_run, process_alive
    command = """
import json, subprocess, sys, time
sys.stdin.readline()
child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
print(json.dumps({'event':'diagnostic', 'child_pid':child.pid}), flush=True)
print(json.dumps({'event':'call_start', 'sequence':0}), flush=True)
time.sleep(30)
"""
    result = supervise_run(request(command, tmp_path), tmp_path / "budget.json", timeout_s=.5)
    assert result["status"] == "timeout"
    assert result["completed_tx"] < result["expected_tx"]
    assert not process_alive(result["diagnostics"][0]["child_pid"])
    assert json.loads((tmp_path / "budget.json").read_text())["elapsed_seconds"] > 0


def test_request_delivery_cannot_block_the_deadline(tmp_path):
    from tools.layered_v2_cpp_validation.runner import supervise_run
    config = request("import time; time.sleep(2)", tmp_path)
    config["oversized_test_payload"] = "x" * 1000000
    result = supervise_run(config, tmp_path / "budget.json", timeout_s=.15)
    assert result["status"] == "timeout"
    assert result["process_wall_seconds"] < 1.


def test_timed_out_configuration_stays_stopped_after_restart(tmp_path):
    from tools.layered_v2_cpp_validation.runner import supervise_run
    config = request("import sys,time;sys.stdin.readline();time.sleep(.5)", tmp_path)
    ledger_path = tmp_path / "budget.json"
    assert supervise_run(config, ledger_path, timeout_s=.1)["status"] == "timeout"
    elapsed = json.loads(ledger_path.read_text())["elapsed_seconds"]
    next_run = supervise_run(config, ledger_path, timeout_s=.1)
    assert next_run["status"] == "blocked_by_prior_timeout" and next_run["process_id"] is None
    assert json.loads(ledger_path.read_text())["elapsed_seconds"] == elapsed


def test_failed_attempt_consumes_stage_budget(tmp_path):
    from tools.layered_v2_cpp_validation.runner import supervise_run
    command = "import sys; sys.stdin.readline(); sys.exit(7)"
    result = supervise_run(request(command, tmp_path), tmp_path / "budget.json", timeout_s=2)
    ledger = json.loads((tmp_path / "budget.json").read_text())
    assert result["status"] == "failed"
    assert ledger["elapsed_seconds"] >= result["process_wall_seconds"] > 0
    assert ledger["attempts"][0]["status"] == "failed"
    assert ledger["active"] is None


def test_restart_preserves_budget(tmp_path):
    from tools.layered_v2_cpp_validation.runner import supervise_run
    command = "import sys; sys.stdin.readline(); sys.exit(7)"
    ledger_path = tmp_path / "budget.json"
    supervise_run(request(command, tmp_path), ledger_path, timeout_s=2)
    first = json.loads(ledger_path.read_text())["elapsed_seconds"]
    supervise_run(request(command, tmp_path), ledger_path, timeout_s=2)
    after = json.loads(ledger_path.read_text())
    assert after["elapsed_seconds"] > first and len(after["attempts"]) == 2


def test_each_call_gets_its_own_deadline(tmp_path):
    from tools.layered_v2_cpp_validation.runner import supervise_run
    command = """
import json, sys, time
sys.stdin.readline()
for i in range(2):
    print(json.dumps({'event':'call_start','sequence':i}),flush=True)
    time.sleep(.25)
    row = {'status':'complete','tx_ids':[0,1],'active_bins':[1,2,3],
           'expected_tx_ids':[0,1],'expected_active_bins':[1,2,3], 'shapes_valid':True}
    print(json.dumps({'event':'call_finish','sequence':i,'record':row}),flush=True)
    print(json.dumps({'event':'record_saved','sequence':i,'record':row}),flush=True)
"""
    config = request(command, tmp_path)
    config["lifecycles"] = ["cold", "complete"]
    result = supervise_run(config, tmp_path / "budget.json", timeout_s=.45)
    assert result["status"] == "complete" and len(result["records"]) == 2
    assert result["process_wall_seconds"] > .45


def test_exhausted_budget_does_not_start_another_process(tmp_path):
    from tools.layered_v2_cpp_validation.runner import supervise_run
    config = request("import sys; sys.stdin.readline(); sys.exit(7)", tmp_path)
    config["_stage_limit_s"] = .001
    first = supervise_run(config, tmp_path / "budget.json", timeout_s=2)
    second = supervise_run(config, tmp_path / "budget.json", timeout_s=2)
    assert first["status"] == "budget_exhausted"
    assert second["status"] == "budget_exhausted"
    assert second["process_id"] is None


def test_worker_computation_failure_is_not_mislabeled_incomplete(tmp_path):
    from tools.layered_v2_cpp_validation.runner import supervise_run
    command = """
import json, sys
sys.stdin.readline()
row={'status':'failed','tx_ids':[],'active_bins':[], 'shapes_valid':False,'error':'deliberate'}
for event in [dict(event='call_start',sequence=0),dict(event='call_finish',sequence=0,record=row),
              dict(event='record_saved',sequence=0,record=row)]:
    print(json.dumps(event),flush=True)
"""
    result = supervise_run(request(command, tmp_path), tmp_path / "budget.json", timeout_s=2)
    assert result["status"] == "failed"


def test_rf_only_worker_does_not_retain_unrequested_spectra():
    from tools.layered_v2_cpp_validation.worker import select_output
    firing = SimpleNamespace(tx=0, time=np.zeros(32), rf=np.zeros((1, 32)),
                             spectrum=np.ones((1, 17), complex), component_rf=None, mechanism_rf=None)
    selected = select_output(firing, "rf")
    assert selected.rf is firing.rf and selected.time is firing.time
    assert selected.spectrum is None


def test_worker_refuses_wrong_import_root(tmp_path, monkeypatch):
    from tools.layered_v2_cpp_validation.worker import validate_environment
    import muss
    monkeypatch.setattr(muss, "__file__", str(tmp_path / "wrong/muss/__init__.py"))
    with pytest.raises(RuntimeError, match="import"):
        validate_environment(Path(__file__).resolve().parents[1])


@pytest.mark.parametrize("change", [{"tx_ids": [0]}, {"active_bins": [1, 3]}, {"tx_ids": [1, 0]}])
def test_partial_frequency_or_tx_is_not_complete(change):
    from tools.layered_v2_cpp_validation.worker import validate_coverage
    record = dict(tx_ids=[0, 1], expected_tx_ids=[0, 1], active_bins=[1, 2, 3],
                  expected_active_bins=[1, 2, 3], shapes_valid=True)
    assert validate_coverage(record)
    record.update(change)
    assert not validate_coverage(record)


def test_warm_samples_reuse_process_and_recreate_plan(tmp_path):
    from tools.layered_v2_cpp_validation.cases import make_case
    from tools.layered_v2_cpp_validation.worker import WorkerSession, run_case
    case = make_case("small_streamed", mode="direct")
    plans = []
    clock = SimpleNamespace(value=0.)
    events = []

    class Plan:
        def __init__(self):
            self.active = np.flatnonzero(abs(case.record.pulse_spectrum()) >= case.policy.spectral_threshold)
            self.metadata = {}
            self.closed = False
            plans.append(self)
            clock.value += 3

        def iter_fmc(self, tx, **kwargs):
            clock.value += 2
            for index in tx:
                yield SimpleNamespace(tx=index, time=case.record.time, rf=np.zeros((2, 512)),
                                      spectrum=None, component_rf=None, mechanism_rf=None)

        def close(self):
            self.closed = True
            clock.value += 7

    with WorkerSession(prepare=lambda *a, **k: Plan(), clock=lambda: clock.value,
                       emit=lambda e: events.append((e["event"], clock.value))) as session:
        rows = [run_case(case, "python", "python_fp64", "rf", lifecycle, session)
                for lifecycle in ("cold", "complete", "resident", "complete", "resident")]
        assert [row["identity"]["plan_serial"] for row in rows] == [1, 2, 2, 3, 3]
        assert [row["call_seconds"] for row in rows] == [5., 5., 2., 5., 2.]
        assert len({row["identity"]["process_id"] for row in rows}) == 1
        assert all(row["status"] == "complete" for row in rows)
        assert [when for event, when in events if event == "call_finish"] == [5., 17., 19., 31., 33.]
        assert rows[0]["stats"]["returned_logical_bytes"] == 2 * (2 * 512 * 8 + 512 * 8)
        assert rows[0]["stats"]["process_peak_rss_bytes"] > 0
    assert all(plan.closed for plan in plans)


def test_manifest_tampering_is_rejected_before_worker_start(tmp_path):
    from tools.layered_v2_cpp_validation.cases import make_case
    from tools.layered_v2_cpp_validation.manifest import freeze_manifest
    from tools.layered_v2_cpp_validation.runner import load_manifest
    path = tmp_path / "manifest.json"
    freeze_manifest([make_case("small_streamed", mode="direct")], path)
    payload = json.loads(path.read_text())
    payload["cases"][0]["active_bins"] = [1]
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="digest"):
        load_manifest(path)


@pytest.mark.parametrize("sequence", ["resident", "resident,complete", "cold,cold"])
def test_invalid_lifecycle_schedule_is_rejected_before_loading_or_spending(tmp_path, monkeypatch, sequence):
    from tools.layered_v2_cpp_validation.runner import main
    monkeypatch.setattr(sys, "argv", ["runner", "--manifest", str(tmp_path / "absent.json"),
                        "--backend", "python", "--precision", "python_fp64", "--stage", "stage1",
                        "--lifecycles", sequence])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2


def test_atomic_evidence_write_does_not_extend_an_already_long_filename(tmp_path):
    from tools.layered_v2_cpp_validation.runner import _atomic_json
    parent = tmp_path / ("d" * max(1, 230 - len(str(tmp_path))))
    parent.mkdir()
    destination = parent / "record.json"
    _atomic_json(destination, {"complete": True})
    assert json.loads(destination.read_text()) == {"complete": True}


def test_evidence_write_failure_cannot_leave_budget_unaccounted(tmp_path, monkeypatch):
    from tools.layered_v2_cpp_validation import runner
    original = runner._atomic_json
    def fail_evidence(path, value):
        if Path(path).name.startswith("supervisor-"):
            raise OSError("Injected evidence write failure")
        original(path, value)
    monkeypatch.setattr(runner, "_atomic_json", fail_evidence)
    ledger_path = tmp_path / "budget.json"
    result = runner.supervise_run(request("import sys;sys.stdin.readline();sys.exit(7)", tmp_path), ledger_path, timeout_s=2)
    ledger = json.loads(ledger_path.read_text())
    assert result["status"] == "failed" and result["record_path"] is None
    assert ledger["active"] is None and ledger["elapsed_seconds"] > 0
    assert "evidence" in ledger["attempts"][-1]["error"].lower()


def test_atomic_evidence_write_retries_transient_windows_reader(tmp_path, monkeypatch):
    from tools.layered_v2_cpp_validation import runner
    original = runner.os.replace
    attempts = []
    def transient(source, destination):
        attempts.append(1)
        if len(attempts) < 3:
            error = PermissionError("Transient Windows reader")
            error.winerror = 5
            raise error
        original(source, destination)
    monkeypatch.setattr(runner.os, "replace", transient)
    runner._atomic_json(tmp_path/"evidence.json", {"complete": True})
    assert len(attempts) == 3
    assert json.loads((tmp_path/"evidence.json").read_text()) == {"complete": True}
