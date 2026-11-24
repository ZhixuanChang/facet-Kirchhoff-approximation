"""Verify the archived sphere campaigns and recompute RF-inclusive timing tables.

Usage: .venv/Scripts/python.exe scripts/bempp-benchmark/verify_sphere_rf_archive.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARCHIVE = ROOT / "data/bem-efficiency/2026-11-13-sphere-ladders"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def interval(values):
    return {"median": statistics.median(values), "min": min(values), "max": max(values)}


def verify(archive):
    manifest = read(archive / "remote-manifest.json")
    result = {"manifest_sha256": sha(archive / "remote-manifest.json"), "campaigns": {}}
    frequencies = None
    times = None
    for name, expected_runs in (("bempp", 33), ("muss", 18)):
        directory = archive / name
        inventory = manifest["campaigns"][name]
        actual_files = {str(p.relative_to(directory)).replace("\\", "/")
                        for p in directory.rglob("*") if p.is_file()}
        if actual_files != set(inventory["files"]):
            raise ValueError(f"{name}: archive file inventory differs")
        for relative, identity in inventory["files"].items():
            path = directory / relative
            if path.stat().st_size != identity["bytes"] or sha(path) != identity["sha256"]:
                raise ValueError(f"{name}: changed archived file {relative}")
        receipts = list(directory.glob("*/process.json"))
        rows = read(directory / "runs.json")
        if len(receipts) != expected_runs or len(rows) != expected_runs:
            raise ValueError(f"{name}: incomplete run coverage")
        cells = {}
        successful = 0
        for row in rows:
            key = (row["case"], row["backend"])
            cell = cells.setdefault(key, {"successes": [], "failures": []})
            run = directory / f"{row['case']}-{row['backend']}-{row['repeat']}"
            process = read(run / "process.json")
            if process["exit_code"] != row["exit_code"]:
                raise ValueError(f"{run.name}: exit status differs")
            if row["exit_code"] != 0:
                cell["failures"].append(row["repeat"])
                continue
            receipt = read(run / "result.json")
            if sha(run / "response.npz") != receipt["response_sha256"]:
                raise ValueError(f"{run.name}: response identity differs")
            with np.load(run / "response.npz", allow_pickle=False) as response:
                if not all(np.isfinite(response[k]).all() for k in response.files):
                    raise ValueError(f"{run.name}: nonfinite output")
                if response["frequencies"].shape != (149,) or response["time"].shape != (256,):
                    raise ValueError(f"{run.name}: incomplete RF record")
                if frequencies is None:
                    frequencies = response["frequencies"].copy()
                    times = response["time"].copy()
                if not np.array_equal(frequencies, response["frequencies"]) or not np.array_equal(times, response["time"]):
                    raise ValueError(f"{run.name}: frequency/time contract differs")
                field = response["D"] if name == "bempp" else response["rf"]
                if field.shape != (32, 256):
                    raise ValueError(f"{run.name}: receive channels differ")
            stages = row["stages"]
            component_sum = sum(v for k, v in stages.items() if k != "engine_seconds")
            rf_seconds = stages["engine_seconds"]
            if name == "muss":
                rf_seconds += stages["synthesis_seconds"]
            if not np.isclose(component_sum, rf_seconds, rtol=1e-12, atol=1e-9):
                raise ValueError(f"{run.name}: stage total differs")
            if name == "bempp" and len(row["iterations"]) != 149:
                raise ValueError(f"{run.name}: incomplete GMRES sweep")
            cell["facets"] = row.get("elements", row.get("faces"))
            cell["successes"].append(row | {"rf_inclusive_seconds": rf_seconds})
            successful += 1
        summaries = []
        source_summary = read(directory / "summary.json")
        for summary in source_summary:
            cell = cells.get((summary["case"], summary["backend"]), {"successes": [], "failures": []})
            successes = cell["successes"]
            item = {"case": summary["case"], "backend": summary["backend"],
                    "status": summary["status"], "successful_repeats": len(successes)}
            if successes:
                original = interval([r["stages"]["engine_seconds"] for r in successes])
                if len(successes) != 3 or not np.isclose(original["median"], summary["engine_seconds"], rtol=1e-12):
                    raise ValueError(f"{name}/{summary['case']}: original median differs")
                item.update(facets=cell["facets"],
                            rf_seconds=interval([r["rf_inclusive_seconds"] for r in successes]),
                            process_seconds=interval([r["process_seconds"] for r in successes]))
                if name == "muss":
                    item.update(max_host_rss_mib=max(r["peak_host_rss_kib"] for r in successes) / 1024,
                                max_sampled_gpu_mib=max(r["peak_gpu_mib"] for r in successes))
            else:
                item["reason"] = summary.get("reason", "worker failure")
            summaries.append(item)
        result["campaigns"][name] = {"file_count": len(actual_files),
                                     "total_bytes": sum(v["bytes"] for v in inventory["files"].values()),
                                     "runs": expected_runs, "successful_runs": successful,
                                     "failed_runs": expected_runs - successful, "summary": summaries}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = verify(args.archive)
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)
