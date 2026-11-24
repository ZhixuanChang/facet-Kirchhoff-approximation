#!/usr/bin/env bash
# Run on the benchmark server, detached from the local SSH session.
# Existing approved protocol: bempp first, then muss on the same GPU.
set -euo pipefail

source "${MUSS_FACET_ROOT:-$HOME/muss-facet-v2}/scripts/remote-env.sh"
bempp_root="$MUSS_FACET_ROOT/bempp-cl"
bempp_out="$MUSS_FACET_ROOT/bempp-benchmark/2026-11-12-rf-ladder"
muss_out="$MUSS_FACET_ROOT/muss-benchmark/2026-11-13-rf-ladder"
bempp_log="$MUSS_FACET_ROOT/bempp-benchmark/campaign-2026-11-12.log"
muss_log="$MUSS_FACET_ROOT/muss-benchmark/2026-11-13.log"

log() { printf '%s %s\n' "$(date -Is)" "$*"; }
bempp_alive() { pgrep -f '(^|[ /])run_bempp_benchmark[.]py (campaign|worker)( |$)' >/dev/null; }
muss_alive() { pgrep -f '(^|[ /])run_muss_sphere_rf[.]py (campaign|worker)( |$)' >/dev/null; }
gpu_busy() {
    local gpu_pids
    gpu_pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits) || return 0
    [[ -n "$gpu_pids" ]]
}
status() {
    local count=0
    if [[ -d "$bempp_out" ]]; then
        count=$(find "$bempp_out" -mindepth 2 -maxdepth 2 -name process.json | wc -l)
    fi
    log "bempp_receipts=$count/33 bempp_active=$(bempp_alive && echo yes || echo no) muss_active=$(muss_alive && echo yes || echo no)"
}
wait_idle() {
    while bempp_alive || muss_alive || gpu_busy; do
        status
        sleep 1800
    done
}

if [[ "${1:-}" == --status ]]; then
    status
    exit 0
fi

mkdir -p "$MUSS_FACET_ROOT/benchmark-watch"
exec 9>"$MUSS_FACET_ROOT/benchmark-watch/sphere-ladders.lock"
if ! flock -n 9; then
    log 'Another continuation process owns the lock; exiting.'
    exit 0
fi
trap 'log "ERROR at line $LINENO; inspect this log before restarting."' ERR
log 'Watching existing bempp campaign; 30-minute polling; no timing-script edits.'
wait_idle

# An interrupted campaign resumes only missing process receipts. Completed or
# failed workers are retained by its existing campaign implementation.
if [[ ! -f "$bempp_out/summary.json" ]]; then
    log 'Resuming bempp campaign from existing receipts.'
    cd "$bempp_root/verify"
    BEMPP_BENCH_OUT="$bempp_out" "$bempp_root/.venv/bin/python" -B \
        run_bempp_benchmark.py campaign --levels n3 n4 n5 n6 \
        --backends dense64 dense128 fmm --repeats 3 --skip-cell n6:fmm >>"$bempp_log" 2>&1
fi

# Gate the next GPU task on complete receipts and intact successful responses,
# rather than inferring completion from an absent PID or an old log tail.
"$bempp_root/.venv/bin/python" -B - "$bempp_out" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
pairs = {(f"n{n}", backend) for n in range(3, 7)
         for backend in ("dense64", "dense128", "fmm")}
summary = json.loads((root / "summary.json").read_text())
assert len(summary) == 12 and {(r["case"], r["backend"]) for r in summary} == pairs
assert all(r["status"] in ("ok", "partial", "na") for r in summary)
assert len(json.loads((root / "runs.json").read_text())) == 33
for case, backend in pairs - {("n6", "fmm")}:
    for repeat in range(1, 4):
        directory = root / f"{case}-{backend}-{repeat}"
        process = json.loads((directory / "process.json").read_text())
        if process["exit_code"] == 0:
            result = json.loads((directory / "result.json").read_text())
            with (directory / "response.npz").open("rb") as stream:
                assert hashlib.file_digest(stream, "sha256").hexdigest() == result["response_sha256"]
print("BEMPP complete: 33 process receipts, 12 summary cells, successful response hashes verified.", flush=True)
PY

wait_idle
mkdir -p "$MUSS_FACET_ROOT/muss-benchmark"
# A resumed muss campaign must use the same runner as its original environment.
"$MUSS_ROOT/.venv/bin/python" -B - "$muss_out" "$MUSS_FACET_ROOT/muss-bench/run_muss_sphere_rf.py" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

environment = Path(sys.argv[1]) / "environment.json"
if environment.exists():
    expected = json.loads(environment.read_text())["runner_sha256"]
    assert hashlib.sha256(Path(sys.argv[2]).read_bytes()).hexdigest() == expected, "muss runner provenance changed"
PY
log "Starting/resuming muss campaign in $muss_out; output log $muss_log"
MUSS_BENCH_OUT="$muss_out" \
    "$MUSS_ROOT/.venv/bin/python" -B "$MUSS_FACET_ROOT/muss-bench/run_muss_sphere_rf.py" \
    campaign --levels 0 1 2 3 4 5 --repeats 3 >>"$muss_log" 2>&1
log 'Muss campaign exited normally; summary ready for review. Memory probes and report remain subsequent steps.'
