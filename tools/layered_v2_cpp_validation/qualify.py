"""Retain per-channel accuracy evidence without replacing unqualified FP32 runs."""
from dataclasses import asdict
from functools import lru_cache
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from .metrics import compare_group
from .cases import ROOT, make_case
from .manifest import _digest, _json_bytes
from .runner import load_manifest, supervise_run, _atomic_json
from .worker import json_safe, validate_coverage


def audit_output(actual, reference, *, case_id, precision, output, structural_zero=None, absolute_scales=None):
    """Report both FP32 gates against raw FP64, including every zero channel."""
    x, y = np.asarray(actual), np.asarray(reference)
    if x.shape != y.shape or x.ndim == 0 or not x.size:
        raise ValueError("Expected equal nonempty vector arrays")
    if precision not in ("mixed", "fp32_execution"):
        raise ValueError("Unknown native precision")
    zero = np.zeros(y.shape, dtype=bool) if structural_zero is None else np.broadcast_to(structural_zero, y.shape)
    scales = None if absolute_scales is None else [np.broadcast_to(value, y.shape[:-1]) for value in absolute_scales]
    tolerances = (1e-6,) if precision == "mixed" else (1e-6, 1e-5)
    rows = []
    for index in np.ndindex(y.shape[:-1]):
        kind = "structural_zero" if np.all(zero[index]) else ("absolute_control" if scales is not None else "ordinary")
        for tolerance in tolerances:
            result = compare_group(x[index], y[index], tolerance=tolerance, structural_zero=zero[index],
                                   absolute_scales=None if scales is None else tuple(value[index] for value in scales))
            rows.append(dict(case_id=case_id, precision=precision, output=output, group=list(index), kind=kind,
                             status="passed" if result.passed else "unqualified", **asdict(result)))
    return rows


def collect_precision_audit(manifest_path: Path, report_dir: Path, *, reuse_python: Path | None = None):
    """Collect each frozen full acquisition once, charging the existing stage 5 budget."""
    manifest = load_manifest(manifest_path)
    reused = {} if reuse_python is None else reusable_python_references(reuse_python, manifest)
    report_dir = Path(report_dir).resolve()
    report_dir.mkdir(parents=True, exist_ok=True)
    index_path = report_dir / "acquisitions.json"
    if index_path.exists():
        raise FileExistsError("An accuracy collection already exists; inspect its evidence before any new run")
    build_path = ROOT / "src/muss/sim/_sim_cuda_cpp_build.json"
    build = json.loads(build_path.read_text(encoding="utf-8"))
    for name, digest in build["native_source_sha256"].items():
        if _digest((ROOT/name).read_bytes()) != digest:
            raise RuntimeError(f"Native validation build is stale: {name}")
    if not build["test_hooks"] or not str(build["toolkit"]).endswith("v11.5"):
        raise RuntimeError("Qualification requires the CUDA 11.5 validation build")
    binaries = sorted((ROOT/"src/muss/sim").glob("_sim_cuda_cpp_native*.pyd"))
    index = dict(manifest_sha256=manifest["manifest_sha256"], native_build=build,
                 native_binary_sha256={p.name: _digest(p.read_bytes()) for p in binaries}, acquisitions=[])
    _atomic_json(index_path, index)
    ledger = Path(manifest_path).resolve().parent.parent / "stage5-budget.json"
    for precision in ("python_fp64", "mixed", "fp32_execution"):
        backend = "python" if precision == "python_fp64" else "cuda_cpp"
        for number, entry in enumerate(manifest["cases"]):
            previous = reused.get((entry["case_id"], entry["mode"])) if backend == "python" else None
            if previous is not None:
                index["acquisitions"].append(previous)
                _atomic_json(index_path, index)
                print(json.dumps(previous), flush=True)
                continue
            output = report_dir / "acquisitions" / f"{number:02d}-{precision}"
            request = dict(root=str(ROOT), stage="stage5", case_id=entry["case_id"], mode=entry["mode"],
                           backend=backend, precision=precision, outputs="all", lifecycles=["cold"],
                           input_sha256=entry["input_sha256"], expected_tx_ids=entry["expected_tx"],
                           expected_active_bins=entry["active_bins"], output_dir=str(output),
                           role="qualification", qualification=True)
            result = supervise_run(request, ledger)
            row = dict(case_id=entry["case_id"], mode=entry["mode"], precision=precision,
                       status=result["status"], record_path=result.get("record_path"))
            index["acquisitions"].append(row)
            _atomic_json(index_path, index)
            print(json.dumps(row), flush=True)
    return index


def _read_manifest(path):
    """Reading immutable evidence does not require the old reporting source to be current."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    digest = payload.pop("manifest_sha256")
    if _digest(_json_bytes(payload)) != digest:
        raise ValueError("Manifest digest mismatch")
    payload["manifest_sha256"] = digest
    return payload


def _file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def reusable_python_references(index_path: Path, manifest: dict):
    """Reuse completed Python evidence only, with explicit identity and file provenance."""
    index_path = Path(index_path).resolve()
    previous = _read_manifest(index_path.parent.parent/"manifest.json")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if previous["manifest_sha256"] != index["manifest_sha256"]:
        raise ValueError("Reference index belongs to a different manifest")
    for field in ("oracle", "python", "thread_configuration", "python_spreading_receiver_pool_max_workers"):
        if previous[field] != manifest[field]:
            raise ValueError(f"Reference oracle environment changed: {field}")
    old_cases = {(entry["case_id"], entry["mode"]): entry for entry in previous["cases"]}
    result = {}
    for entry in manifest["cases"]:
        key = entry["case_id"], entry["mode"]
        if key not in old_cases:
            continue
        if old_cases[key] != entry:
            raise ValueError(f"Reference inputs changed: {key}")
        found = [row for row in index["acquisitions"] if (row["case_id"], row["mode"], row["precision"]) == (*key, "python_fp64")]
        if len(found) != 1 or found[0].get("status") != "complete":
            continue
        record = _record(index, entry, "python_fp64")
        if (record is None or record["status"] != "complete" or not validate_coverage(record)
                or record.get("query_tx_ids") != entry["expected_tx"]):
            continue
        keys = {"response"} | {f"tx_{tx}_{output}" for tx in entry["expected_tx"]
                               for output in ("time", "rf", "spectrum", "component_rf", "mechanism_rf")}
        with np.load(record["output_path"], allow_pickle=False) as arrays:
            if set(arrays.files) != keys or any(not np.all(np.isfinite(arrays[key])) for key in keys):
                raise ValueError("Reusable reference has missing or nonfinite arrays")
        result[key] = dict(found[0], reused_reference=dict(index_path=str(index_path),
                           manifest_sha256=previous["manifest_sha256"],
                           record_sha256=_file_digest(found[0]["record_path"]),
                           output_sha256=_file_digest(record["output_path"])))
    return result


def _record(index, entry, precision):
    found = [row for row in index["acquisitions"] if (row["case_id"], row["mode"], row["precision"])
             == (entry["case_id"], entry["mode"], precision)]
    if len(found) != 1 or not found[0].get("record_path"):
        return None
    result = json.loads(Path(found[0]["record_path"]).read_text(encoding="utf-8"))
    return result["records"][0] if len(result.get("records", [])) == 1 else None


def _failure(entry, precision, detail, *, numeric=False):
    return dict(case_id=entry["case_id"], mode=entry["mode"], precision=precision, output="execution",
                group=[], kind="exception", passed=False, status="unqualified" if numeric else "incomplete", error=detail)


def _numeric_fp32_failure(record):
    counts = record.get("stats", {}).get("native", {}).get("native_stage_counts", {})
    error = record.get("error") or ""
    return (any(counts.get("float32", {}).values()) and not any(counts.get("float64", {}).values())
            and any(label in error for label in ("FloatingPointError", "Unsupported V2 propagation",
                                                 "Unsupported along-edge grazing", "Direction outside the local canonical",
                                                 "Unmatched canonical pole")))


@lru_cache(maxsize=32)
def _allowed_slots(case_id, mode):
    scene = make_case(case_id, mode=mode).scene
    allowed = np.zeros((3, len(scene.paths)), dtype=bool)
    for j, path in enumerate(scene.paths):
        allowed[0 if path.split()[1] is None else slice(1, 3), j] = True
    return allowed


def _structural_zero(entry, output, shape):
    if output in ("response", "mechanism_rf"):
        allowed = _allowed_slots(entry["case_id"], entry["mode"])
        return np.broadcast_to((~allowed).reshape(allowed.shape+(1,)*(len(shape)-2)), shape)
    if output == "spectrum":
        zero = np.ones(shape[-1], dtype=bool)
        zero[entry["active_bins"]] = False
        return np.broadcast_to(zero, shape)
    return None


def run_precision_audit(manifest_path: Path, report_dir: Path) -> list[dict]:
    """Audit collected arrays per channel; missing or failed rows remain visible."""
    manifest = _read_manifest(manifest_path)
    report_dir = Path(report_dir)
    index = json.loads((report_dir/"acquisitions.json").read_text(encoding="utf-8"))
    if index["manifest_sha256"] != manifest["manifest_sha256"]:
        raise ValueError("Accuracy evidence belongs to a different manifest")
    rows = []
    for entry in manifest["cases"]:
        reference = _record(index, entry, "python_fp64")
        for precision in ("mixed", "fp32_execution"):
            actual = _record(index, entry, precision)
            if reference is None or reference["status"] != "complete" or not validate_coverage(reference):
                rows.append(_failure(entry, precision, "Missing or incomplete full Python reference")); continue
            if actual is None or actual["status"] != "complete":
                numeric = actual is not None and precision == "fp32_execution" and _numeric_fp32_failure(actual)
                rows.append(_failure(entry, precision, None if actual is None else actual.get("error"), numeric=numeric)); continue
            if (not validate_coverage(actual) or actual.get("query_tx_ids") != entry["expected_tx"]
                    or actual.get("query_frequencies") != reference.get("query_frequencies")):
                rows.append(_failure(entry, precision, "Incomplete acquisition or response coverage")); continue
            wrong = "float64" if precision == "fp32_execution" else "float32"
            counts = actual.get("stats", {}).get("native", {}).get("native_stage_counts", {})
            right = "float32" if precision == "fp32_execution" else "float64"
            if any(counts.get(wrong, {}).values()) or any(counts.get(right, {}).get(stage, 0) <= 0 for stage in ("rays", "fft", "accumulation")):
                rows.append(_failure(entry, precision, "Unexpected native arithmetic execution")); continue
            with np.load(reference["output_path"], allow_pickle=False) as expected, np.load(actual["output_path"], allow_pickle=False) as observed:
                keys = ["response"] + [f"tx_{tx}_{output}" for tx in entry["expected_tx"]
                                        for output in ("time", "rf", "spectrum", "component_rf", "mechanism_rf")]
                if set(keys) != set(expected.files) or set(keys) != set(observed.files):
                    rows.append(_failure(entry, precision, "Missing or unexpected output arrays")); continue
                for key in keys:
                    x, y = observed[key], expected[key]
                    if key.endswith("_time"):
                        rows.append(dict(case_id=entry["case_id"], mode=entry["mode"], precision=precision, output=key,
                                         group=[], kind="exact", status="passed" if np.array_equal(x, y) else "unqualified",
                                         passed=bool(np.array_equal(x, y)))); continue
                    output = "response" if key == "response" else key.split("_", 2)[2]
                    current = audit_output(x, y, case_id=entry["case_id"], precision=precision, output=output,
                                           structural_zero=_structural_zero(entry, output, y.shape))
                    for row in current:
                        row["mode"] = entry["mode"]
                        if key != "response":
                            row["group"].insert(0, int(key.split("_", 2)[1]))
                    rows.extend(current)
            for tx in entry["expected_tx"]:
                a = actual["firing_diagnostics"][str(tx)]; b = reference["firing_diagnostics"][str(tx)]
                if b is None and entry["mode"] == "streamed":
                    # The Python streaming API omits aggregate path diagnostics.
                    # Exact masks are qualified separately with the native chunk hook.
                    continue
                for path in b:
                    for kind in ("surface", "edge"):
                        passed = a[path].get(kind) == b[path].get(kind)
                        rows.append(dict(case_id=entry["case_id"], mode=entry["mode"], precision=precision,
                                         output="mask_counts", group=[tx, path, kind], kind="exact", passed=passed,
                                         status="passed" if passed else "unqualified"))
    destination = report_dir/"precision-rows.jsonl.gz"
    with gzip.open(destination, "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(json_safe(row), allow_nan=False)+"\n")
    summaries = []
    for entry in manifest["cases"]:
        for precision in ("mixed", "fp32_execution"):
            selected = [r for r in rows if (r["case_id"], r["mode"], r["precision"]) == (entry["case_id"], entry["mode"], precision)]
            summaries.append(dict(case_id=entry["case_id"], mode=entry["mode"], precision=precision, rows=len(selected),
                                  incomplete=sum(r["status"] == "incomplete" for r in selected),
                                  failures=sum(not r["passed"] for r in selected),
                                  gates={str(t): all(r["passed"] for r in selected if r.get("tolerance", t) == t)
                                         for t in ((1e-6,) if precision == "mixed" else (1e-6, 1e-5))},
                                  worst=sorted(selected, key=lambda r: r.get("normalized_max", 0.), reverse=True)[:3]))
    _atomic_json(report_dir/"precision-summary.json", dict(manifest_sha256=manifest["manifest_sha256"], cases=summaries,
                 rows_file=destination.name, rows_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
                 exit_code=1 if any(r["status"] == "incomplete" for r in rows) else (2 if any(not r["passed"] for r in rows) else 0)))
    return rows


def qualify_manifest(manifest_path: Path, *, precision: str, report_dir: Path):
    from .qualification import qualify_manifest as qualify_full_matrix
    return qualify_full_matrix(manifest_path, precision=precision, report_dir=report_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--reuse-python", type=Path)
    args = parser.parse_args()
    if args.collect:
        collect_precision_audit(args.manifest, args.report_dir, reuse_python=args.reuse_python)
    run_precision_audit(args.manifest, args.report_dir)
    return json.loads((args.report_dir/"precision-summary.json").read_text())["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
