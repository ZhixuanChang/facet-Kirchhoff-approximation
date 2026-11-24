"""Combine full precision evidence with mandatory, unskipped GPU regression suites."""
from dataclasses import dataclass
import argparse
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid
import xml.etree.ElementTree as ET
from .cases import ROOT
from .qualify import _file_digest
from .runner import load_manifest, _atomic_json

MATRIX_FILES = {
    "T01": ("api", "range"), "T02": ("geometry", "spectral"), "T03": ("rays", "reflected"),
    "T04": ("visibility", "reflected"), "T05": ("kernels", "precision"), "T06": ("spectral",),
    "T07": ("rf", "range"), "T08": ("spreading", "streaming", "reflected"), "T09": ("rf",),
    "T10": ("memory", "streaming", "nodes"), "T11": ("resources", "rf"),
    "T12": ("resources", "memory"), "T13": ("native_boundary", "precision"), "T14": (),
}


@dataclass
class QualificationResult:
    manifest_sha256: str
    missing_matrix_rows: list
    completed: bool
    mixed_qualified: bool
    fp32_unqualified_rows: int
    rows: list


def classify_qualification(digest, rows, matrix):
    missing = [key for key in MATRIX_FILES if key not in matrix]
    tests = not missing and all(row.get("passed") and not row.get("skipped") and row.get("gpu_required")
                                for row in matrix.values())
    mixed = [row for row in rows if row["precision"] == "mixed"]
    fp32 = [row for row in rows if row["precision"] == "fp32_execution"]
    mixed_ok = bool(mixed) and all(row["passed"] for row in mixed)
    complete = bool(tests and mixed_ok and fp32 and all(row["status"] != "incomplete" for row in rows))
    return QualificationResult(digest, missing, complete, mixed_ok,
                               sum(not row["passed"] for row in fp32), rows)


def suite_files(name):
    if name == "new":
        paths = sorted((ROOT/"tests").glob("test_layered_facet_v2_cpp_*.py"))
    elif name == "old":
        paths = sorted((ROOT/"tests").glob("test_simus_cpp_*.py"))+sorted((ROOT/"tests").glob("test_simus3facet_cpp_*.py"))
    elif name == "python":
        paths = [ROOT/"tests"/f"test_layered_facet_v2_{kind}.py"
                 for kind in ("geometry", "rays", "kernels", "plan", "streaming", "reflected")]
    else:
        raise ValueError("Unknown qualification suite")
    if not paths or any(not path.is_file() for path in paths):
        raise ValueError("Missing mandatory regression files")
    return paths


def binary_identity():
    paths = sorted((ROOT/"src/muss/sim").glob("_sim_cuda_cpp_native*.pyd"))
    if not paths:
        paths = sorted((ROOT/"src/muss/sim").glob("_sim_cuda_cpp_native*.so"))
    if len(paths) != 1:
        raise RuntimeError("Expected one built native extension")
    return {path.name: _file_digest(path) for path in paths}


def frozen_suite_files(manifest, name):
    paths = [ROOT/p for p in manifest["validation_suites"][name]]
    if not paths or any(not p.resolve().is_relative_to(ROOT/"tests") or not p.is_file() for p in paths):
        raise ValueError("Invalid frozen test suite")
    return paths


def run_suite(manifest_path, report_dir, name):
    manifest = load_manifest(manifest_path)
    report_dir = Path(report_dir).resolve()
    report_dir.mkdir(parents=True, exist_ok=True)
    evidence_path = report_dir/f"suite-{name}.json"
    if evidence_path.exists():
        raise FileExistsError("Suite evidence already exists; use a new qualification run")
    files = frozen_suite_files(manifest, name)
    build = json.loads((ROOT/"src/muss/sim/_sim_cuda_cpp_build.json").read_text())
    if not build["test_hooks"] or not str(build["toolkit"]).endswith("v11.5"):
        raise RuntimeError("Qualification requires CUDA 11.5 and test hooks")
    if any(_file_digest(ROOT/p) != digest for p, digest in build["native_source_sha256"].items()):
        raise RuntimeError("Native build source identity is stale")
    xml = report_dir/f"suite-{name}.xml"
    log = report_dir/f"suite-{name}.log"
    command = [str(ROOT/".venv"/("Scripts/python.exe" if os.name == "nt" else "bin/python")), "-m", "pytest",
               *map(str, files), "-q", "--tb=short", "--junitxml", str(xml),
               "--basetemp", str(ROOT/".superpowers"/("pytest-v2-"+uuid.uuid4().hex[:8]))]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(ROOT/"src"), str(ROOT))),
               MUSS_CPP_REQUIRE_GPU="1", MUSS_CPP_RUN_LARGE="1", CUDA_HOME=build["toolkit"], CUDA_PATH=build["toolkit"])
    identity = binary_identity()
    sources = {path.relative_to(ROOT).as_posix(): _file_digest(path) for path in (ROOT/"tests").glob("*.py")}
    with log.open("x", encoding="utf-8") as output:
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT)
    if binary_identity() != identity or any(_file_digest(ROOT/p) != digest for p, digest in sources.items()):
        raise RuntimeError("Build or tests changed while qualification ran")
    evidence = dict(manifest_sha256=manifest["manifest_sha256"], suite=name, command=command,
                    files=[p.relative_to(ROOT).as_posix() for p in files], source_sha256=sources,
                    exit_code=result.returncode, gpu_required=True, large_enabled=True, native_binary_sha256=identity,
                    native_build=build, junit_path=str(xml), junit_sha256=_file_digest(xml) if xml.exists() else None)
    _atomic_json(evidence_path, evidence)
    return result.returncode


def matrix_evidence(report_dir, manifest, binary):
    suites = {}
    for name in ("new", "python", "old"):
        path = Path(report_dir)/f"suite-{name}.json"
        if not path.exists():
            continue
        evidence = json.loads(path.read_text())
        if any(_file_digest(ROOT/p) != digest for p, digest in evidence["source_sha256"].items()):
            raise ValueError("Test sources changed after suite execution")
        if evidence["manifest_sha256"] != manifest["manifest_sha256"] or evidence["native_binary_sha256"] != binary:
            raise ValueError("Suite and accuracy identities differ")
        files = frozen_suite_files(manifest, name)
        if evidence["files"] != [p.relative_to(ROOT).as_posix() for p in files]:
            raise ValueError("Suite did not include every required test file")
        xml = Path(evidence["junit_path"])
        if not xml.exists() or _file_digest(xml) != evidence["junit_sha256"]:
            raise ValueError("Suite XML is missing or changed")
        cases = list(ET.parse(xml).getroot().iter("testcase"))
        skipped = sum(c.find("skipped") is not None for c in cases)
        failures = sum(c.find("failure") is not None or c.find("error") is not None for c in cases)
        modules = {part for c in cases for part in c.get("classname", "").split(".")}
        complete = bool(cases) and all(p.stem in modules for p in files)
        suites[name] = dict(passed=complete and evidence["exit_code"] == 0 and not skipped and not failures,
                            skipped=skipped, tests=len(cases), gpu_required=evidence["gpu_required"],
                            large_enabled=evidence["large_enabled"], modules=modules)
    matrix = {}
    for key, kinds in MATRIX_FILES.items():
        selected = [suites[name] for name in (("new", "python", "old") if key == "T14" else ("new",)) if name in suites]
        if len(selected) != (3 if key == "T14" else 1):
            continue
        covered = all("test_layered_facet_v2_cpp_"+kind in suites["new"]["modules"] for kind in kinds)
        matrix[key] = dict(passed=covered and all(s["passed"] and s["large_enabled"] for s in selected),
                           skipped=sum(s["skipped"] for s in selected), gpu_required=all(s["gpu_required"] for s in selected))
    return matrix


def qualify_manifest(manifest_path, *, precision, report_dir):
    if precision not in ("mixed", "fp32_execution"):
        raise ValueError("Unknown qualification precision")
    manifest = load_manifest(manifest_path)
    report_dir = Path(report_dir)
    summary = json.loads((report_dir/"accuracy/precision-summary.json").read_text())
    index = json.loads((report_dir/"accuracy/acquisitions.json").read_text())
    if index["native_binary_sha256"] != binary_identity():
        raise ValueError("The current native build differs from accuracy evidence")
    if any(item["manifest_sha256"] != manifest["manifest_sha256"] for item in (summary, index)):
        raise ValueError("Accuracy identity differs from qualification manifest")
    path = report_dir/"accuracy"/summary["rows_file"]
    if _file_digest(path) != summary["rows_sha256"]:
        raise ValueError("Precision rows changed")
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if len(rows) != sum(row["rows"] for row in summary["cases"]):
        raise ValueError("Precision rows are incomplete")
    expected = {(e["case_id"], e["mode"], p) for e in manifest["cases"] for p in ("mixed", "fp32_execution")}
    if {(r["case_id"], r["mode"], r["precision"]) for r in rows} != expected:
        raise ValueError("Missing full acquisition rows")
    matrix = matrix_evidence(report_dir, manifest, index["native_binary_sha256"])
    result = classify_qualification(manifest["manifest_sha256"], rows, matrix)
    output = {key: value for key, value in vars(result).items() if key != "rows"}
    output.update(matrix=matrix, rows_file=str(path), row_count=len(rows), rows_sha256=summary["rows_sha256"],
                  requested_precision=precision, historical_frozen_recertified=False)
    _atomic_json(report_dir/"qualification.json", output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--suite", choices=("new", "old", "python"))
    args = parser.parse_args()
    if args.suite:
        return run_suite(args.manifest, args.report_dir, args.suite)
    result = qualify_manifest(args.manifest, precision="mixed", report_dir=args.report_dir)
    return 0 if result.completed else 1


if __name__ == "__main__":
    raise SystemExit(main())
