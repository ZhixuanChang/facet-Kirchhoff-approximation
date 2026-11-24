"""Create immutable input manifests without executing a simulation."""
import argparse
from dataclasses import fields, is_dataclass, replace
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import uuid
import numpy as np
from .cases import ROOT, Case, core_cases

BASELINE = "ef353fb3281136ec122c3c14b3d4d7d01910f2a4"  # upstream reference revision of the original research repository
THREAD_ENV = {name: "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                     "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS")}


def _inspected_revision():
    """The tree to list: the upstream baseline when its history is present, else this repository's HEAD."""
    present = subprocess.run(["git", "cat-file", "-e", BASELINE + "^{tree}"], cwd=ROOT, capture_output=True)
    if present.returncode == 0:
        return BASELINE
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def _oracle_identity():
    revision = _inspected_revision()
    entries = subprocess.check_output(["git", "ls-tree", "-r", "-z", revision, "--", "src/muss/sim"], cwd=ROOT)
    blobs = {}
    for entry in entries.split(b"\0"):
        if not entry:
            continue
        header, raw_path = entry.split(b"\t", 1)
        path = raw_path.decode("utf-8")
        name = Path(path).name
        if name.endswith(".py") and ("layered_facet" in name or name in ("facetmesh.py", "_facet_bvh.py", "facetgeom.py")):
            blobs[path] = header.split()[2].decode("ascii")
    if not blobs:
        raise RuntimeError("Reference Git tree contains no source files")
    return dict(baseline_revision=BASELINE, inspected_revision=revision, git_blobs=blobs,
                source_sha256={path: _digest((ROOT / path).read_bytes()) for path in blobs})


def _controls():
    terms = np.array([[1., .5], [-1. + 2.**-48, -.5 + 2.**-49]])
    uncancelled = np.sum(abs(terms), axis=0)
    return dict(cancellation=dict(independent_terms=terms.tolist(), reference=np.sum(terms, axis=0).tolist(),
                                  absolute_scales=[float(np.max(uncancelled)), float(np.linalg.norm(uncancelled))],
                                  scale_provenance="sum of absolute independent analytic terms, before execution"),
                reflection_poles=dict(materials=["soft", "rigid"], sector=2*np.pi,
                                      source_angle=np.pi/2, receive_angle=np.pi/2,
                                      deltas=[1e-5, 1e-9, 0., -1e-9, -1e-5], expected_limit=-1.),
                representation=dict(normal_scalar=2.**-126, normal_count=1,
                                    half_quantum_scalar=2.**-150, half_quantum_count=999999))


def _digest(value):
    return hashlib.sha256(value).hexdigest()


def _json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _description(value):
    if is_dataclass(value):
        return {f.name: _description(getattr(value, f.name)) for f in fields(value) if not f.name.startswith("_")}
    if isinstance(value, np.ndarray):
        return dict(dtype=str(value.dtype), shape=list(value.shape), sha256=_digest(value.tobytes(order="C")))
    if isinstance(value, (tuple, list)):
        return [_description(item) for item in value]
    if isinstance(value, dict):
        return {key: _description(item) for key, item in value.items()}
    if isinstance(value, np.generic):
        return value.item()
    return value


def case_descriptor(case: Case):
    inputs = _description(dict(scene=case.scene, record=case.record, policy=case.policy,
                               tx_indices=case.tx_indices, query_frequencies=case.query_frequencies))
    internal = replace(case.record, nfft=case.record.nfft * case.policy.frequency_oversample)
    active = np.flatnonzero(abs(internal.pulse_spectrum()) >= case.policy.spectral_threshold)
    return dict(case_id=case.case_id, mode=case.mode, input_sha256=_digest(_json_bytes(inputs)), inputs=inputs,
                expected_tx=list(case.tx_indices), record_samples=case.record.nfft,
                transform_nfft=internal.nfft, active_bins=active.tolist(),
                active_frequencies_hz=internal.frequencies[active].tolist(),
                assets={str(path.relative_to(ROOT)).replace("\\", "/"): _digest(path.read_bytes()) for path in case.assets})


def freeze_manifest(cases: list[Case], destination: Path) -> str:
    from .qualification import suite_files
    names = [(case.case_id, case.mode) for case in cases]
    if not cases or len(set(names)) != len(names):
        raise ValueError("Expected nonempty, unique case and mode pairs")
    import muss
    payload = dict(schema=1, cases=[case_descriptor(case) for case in cases],
                   oracle=_oracle_identity(),
                   python=dict(executable=sys.executable, version=sys.version, muss_path=str(Path(muss.__file__).resolve()),
                               dependencies={name: importlib.metadata.version(name) for name in ("numpy", "scipy", "numba")}),
                   thread_configuration=THREAD_ENV, python_spreading_receiver_pool_max_workers=4,
                   harness_sha256={path.relative_to(ROOT).as_posix(): _digest(path.read_bytes())
                                   for path in sorted(Path(__file__).parent.glob("*.py"))},
                   execution_sha256={path.relative_to(ROOT).as_posix(): _digest(path.read_bytes())
                                     for path in sorted((ROOT/"src/muss/sim").glob("*v2*cpp*.py"))},
                   validation_suites={name: [p.relative_to(ROOT).as_posix() for p in suite_files(name)]
                                      for name in ("new", "python", "old")},
                   outputs=dict(rf=["rf"], all=["rf", "spectrum", "component_rf", "mechanism_rf"]),
                   lifecycles=["cold", "complete", "resident"], controls=_controls(),
                   coverage={f"T{i:02d}": "pending" for i in range(1, 15)},
                   comparison=dict(mixed_tolerance=1e-6, fp32_target=1e-6, fp32_relaxed=1e-5,
                                   reference="raw_float64_complex128", grouping="each_last_axis_vector",
                                   subnormal_scalar_quantum=2.**-149, minimum_normal=2.**-126),
                   speed_gate=None)
    digest = _digest(_json_bytes(payload))
    payload["manifest_sha256"] = digest
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(payload, output, indent=2, sort_keys=True, allow_nan=False)
        output.write("\n")
    return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new-run", type=Path, required=True)
    args = parser.parse_args()
    campaign = args.new_run.resolve()
    if not campaign.is_relative_to(ROOT / "docs/report"):
        parser.error("Campaign directory must be under docs/report")
    run = campaign / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:12])
    run.mkdir(parents=True, exist_ok=False)
    freeze_manifest(core_cases(), run / "manifest.json")
    print(run)


if __name__ == "__main__":
    main()
