"""Reproducible bounded CUDA BVH acceptance and phase-preserving acquisitions."""
from __future__ import annotations
import argparse
import os
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from time import perf_counter
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def relative_metrics(reference, actual, tolerance=1e-6):
    reference, actual = np.asarray(reference, dtype=np.complex128), np.asarray(actual, dtype=np.complex128)
    if reference.shape != actual.shape or reference.ndim < 2 or not (np.isfinite(reference).all() and np.isfinite(actual).all()):
        raise ValueError("Metric inputs must be finite matching channel arrays")
    difference = actual-reference
    def scaled_norm(value):
        magnitude = np.abs(value)
        scale = float(np.max(magnitude, initial=0.))
        if scale == 0:
            return 0.
        with np.errstate(over="raise", invalid="raise"):
            result = scale*float(np.linalg.norm(magnitude/scale))
        if not np.isfinite(result):
            raise FloatingPointError("Metric norm exceeds float64 range")
        return result
    error, norm = scaled_norm(difference), scaled_norm(reference)
    reference_zero, difference_zero = not np.any(reference), not np.any(difference)
    ratios, zero_mismatches = [], []
    for a, d in zip(reference, difference):
        r, e = scaled_norm(a), scaled_norm(d)
        zero_reference, zero_difference = not np.any(a), not np.any(d)
        value = e/r if not zero_reference else (0. if zero_difference else None)
        ratios.append(value if value is None or np.isfinite(value) else None)
        zero_mismatches.append(zero_reference and not zero_difference)
    ratio = error/norm if not reference_zero else (0. if difference_zero else None)
    if ratio is not None and not np.isfinite(ratio):
        ratio = None
    return dict(passed=ratio is not None and ratio <= tolerance and not any(zero_mismatches)
                and all(r is not None and r <= tolerance for r in ratios),
                relative_l2=ratio, channel_relative_l2=ratios,
                maximum_absolute_error=float(np.max(abs(difference), initial=0.)),
                difference_norm=error, reference_norm=norm, zero_reference_mismatch=bool(reference_zero and not difference_zero),
                tolerance=tolerance)


def run_acquisition(scene, record, policy, algorithm, scope, source_weights, *, precision="mixed", diagnostics=True,
                    reuse=True, memory_observer=None):
    """Return all active channels/bins using public S and the existing RF convention."""
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
    weights = np.asarray(source_weights, dtype=np.complex128)
    ne = len(scene.ports.centers)
    if weights.shape != (ne,) or not np.isfinite(weights).all():
        raise ValueError("Source weights must be one finite complex value per transmitter")
    started = perf_counter()
    plan = prepare_layered_facet_v2_cuda_cpp(scene, record, policy, precision=precision,
        visibility_algorithm=algorithm, occlusion_scope=scope, mechanisms=("surface",), visibility_diagnostics=diagnostics)
    prepared = perf_counter()
    try:
        if memory_observer is not None:
            memory_observer("prepared")
        active = plan.active.copy()
        internal = record if policy.frequency_oversample == 1 else __import__("dataclasses").replace(
            record, nfft=record.nfft*policy.frequency_oversample)
        frequencies = internal.frequencies[active]

        def sweep():
            response = np.empty((ne, ne, len(active)), dtype=np.complex128)
            label = tuple(plan.metadata["mechanism_labels"]).index("surface")
            for first in range(0, ne, policy.tx_block):
                tx = tuple(range(first, min(first+policy.tx_block, ne)))
                for offset in range(0, len(active), policy.frequency_block):
                    f = frequencies[offset:offset+policy.frequency_block]
                    block = plan.response_block(f, tx)
                    response[first:first+len(tx), :, offset:offset+len(f)] = block[label].astype(np.complex128).sum(axis=0)
            coherent = weights[0]*response[0]
            for tx in range(1, ne):
                coherent = coherent+weights[tx]*response[tx]
            return response, coherent

        h_tx, h_sc = sweep()
        responded = perf_counter()
        if memory_observer is not None:
            memory_observer("responded")
        pulse = internal.pulse_spectrum()
        spectrum = np.zeros((ne, internal.nfft//2+1), dtype=np.complex128)
        spectrum[:, active] = np.conj(h_sc)*pulse[active]
        d_sc = np.fft.irfft(spectrum, n=internal.nfft, axis=-1)[:, :record.nfft].copy()
        finished = perf_counter()
        if not np.isfinite(d_sc).all():
            raise FloatingPointError("Nonfinite signed RF")
        stats, metadata = plan.stats(), plan.metadata
        reuse_seconds, reuse_equal = None, None
        if reuse:
            again = perf_counter()
            _, repeated = sweep()
            reuse_seconds = perf_counter()-again
            reuse_equal = bool(np.array_equal(repeated, h_sc))
        result = dict(H_sc=h_sc, D_sc=d_sc, H_tx=h_tx, active=active, frequencies=frequencies,
                      time=record.time.copy(), stats=stats, reused_stats=plan.stats(), metadata=metadata,
                      timings=dict(preparation_seconds=prepared-started, response_seconds=responded-prepared,
                                   rf_synthesis_seconds=finished-responded, complete_seconds=finished-started,
                                   reused_response_seconds=reuse_seconds), reuse_bitwise_equal=reuse_equal)
    finally:
        closing = perf_counter()
        plan.close()
        closed = perf_counter()-closing
    result["timings"]["close_seconds"] = closed
    return result


def input_identity(scene, record, policy, weights):
    digest = hashlib.sha256()
    for target in scene.targets:
        digest.update(target.id.encode("utf8"));digest.update(target.triangles.tobytes())
    for array in (scene.ports.centers, scene.ports.widths, scene.ports.heights, scene.ports.u, scene.ports.v,
                  np.asarray(weights, dtype=np.complex128)):
        digest.update(array.tobytes())
    settings = dict(record={k: v for k, v in asdict(record).items()}, policy=asdict(policy),
                    paths=[dict(id=p.id, events=[asdict(e) for e in p.events]) for p in scene.paths],
                    medium=[asdict(layer) for layer in scene.medium.layers],
                    medium_normal=scene.medium.normal.tolist(), medium_origin=scene.medium.origin.tolist())
    digest.update(json.dumps(settings, sort_keys=True).encode("utf8"))
    return digest.hexdigest(), settings


def environment_identity():
    from muss.sim.layered_facet_v2_cuda_cpp import _load_v2_native
    native = _load_v2_native()
    manifest = ROOT/"src/muss/sim/_sim_cuda_cpp_build.json"
    build = json.loads(manifest.read_text(encoding="utf8"))
    if Path(native.__file__).resolve().parent != ROOT/"src/muss/sim":
        raise RuntimeError("Loaded CUDA binary belongs to another worktree; reinstall this checkout with uv pip install -e .")
    if dict(native.build_info())["source_revision"] != build["source_revision"]:
        raise RuntimeError("Loaded CUDA binary revision differs from its build manifest")
    if "extension_sha256" in build and sha256(native.__file__) != build["extension_sha256"]:
        raise RuntimeError("Loaded CUDA binary hash differs from its build manifest")
    for relative, expected in build["native_source_sha256"].items():
        if sha256(ROOT/relative) != expected:
            raise RuntimeError("Acceptance sources differ from native build: "+relative)
    sources = set((ROOT/"src/muss").rglob("*.py")) | set((ROOT/"tools/layered_v2_cpp_validation").glob("*.py"))
    sources.update((ROOT/"tests").glob("test_layered_facet_v2_cpp_*.py"))
    sources.update((ROOT/"tools/build_cuda_cpp.py", ROOT/"tests/test_cuda_cpp_build_prefix.py"))
    return dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                runtime_source_sha256={p.relative_to(ROOT).as_posix(): sha256(p) for p in sorted(sources)},
                source_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                source_dirty=bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()),
                build=build, build_manifest_sha256=sha256(manifest), binary_path=native.__file__,
                binary_sha256=sha256(native.__file__), runner_sha256=sha256(__file__),
                device=dict(native.probe()),
                nvidia_smi=subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used",
                                                    "--format=csv"], text=True).strip())


def json_write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf8")


def memory_sample(phase):
    from tools.layered_v2_cpp_validation.worker import process_memory_snapshot
    host = process_memory_snapshot()
    used = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                   text=True, timeout=10).strip().splitlines()
    return dict(phase=phase, monotonic_seconds=perf_counter(), host_memory=host,
                host_rss_bytes=host["process_rss_bytes"] if host["process_rss_bytes"] is not None else host["process_peak_rss_bytes"],
                all_device_used_mib=[int(value) for value in used])


def required_tests(output):
    command = [sys.executable, "-m", "pytest", "tests/test_layered_facet_v2_cpp_bvh.py",
               "tests/test_cuda_cpp_build_prefix.py", "tests/test_layered_facet_v2_cpp_visibility.py",
               "tests/test_layered_facet_v2_cpp_memory.py", "tests/test_layered_facet_v2_cpp_resources.py",
               "-q", "-p", "no:cacheprovider", "--basetemp", str(output/"pytest-tmp"),
               "--junitxml", str(output/"tests.xml")]
    environment = dict(os.environ, MUSS_CPP_REQUIRE_GPU="1")
    with (output/"tests.log").open("w", encoding="utf8") as log:
        result = subprocess.run(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
    cases = []
    if (output/"tests.xml").exists():
        for case in ET.parse(output/"tests.xml").iter("testcase"):
            status = "passed"
            for label in ("skipped", "failure", "error"):
                if case.find(label) is not None:
                    status = {"failure": "failed"}.get(label, label)
            cases.append(dict(id=case.get("classname", "")+"::"+case.get("name", ""), status=status))
    return dict(command=command, returncode=result.returncode, cases=cases,
                passed=bool(cases) and result.returncode == 0 and all(c["status"] == "passed" for c in cases))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    from tools.layered_v2_cpp_validation.bvh_cases import make_bvh_case
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = args.output or ROOT/"examples/results/cuda_v2_bvh"/stamp
    output.mkdir(parents=True, exist_ok=False)
    identity = environment_identity()
    shutil.copy2(ROOT/"src/muss/sim/_sim_cuda_cpp_build.json", output/"build.json")
    shutil.copy2(identity["binary_path"], output/Path(identity["binary_path"]).name)
    weights = np.array([.7+.2j, -.1+.4j])
    receipt = dict(schema=1, status="pending", environment=identity, cases=[], comparisons=[],
                   command=[sys.executable, "-m", "tools.layered_v2_cpp_validation.bvh_acceptance", *sys.argv[1:]],
                   timing_boundary="prepare through owned H_sc and signed D_sc; imports, stats, close and saving excluded; reuse is response only",
                   precision="mixed", diagnostics_enabled=True, source_weights=[[v.real, v.imag] for v in weights])
    try:
        receipt["required_tests"] = required_tests(output)
        if not receipt["required_tests"]["passed"]:
            raise RuntimeError("Mandatory CUDA acceptance tests failed or skipped; see tests.log")
        for two in (False, True):
            scene, record, policy = make_bvh_case(two=two)
            digest, settings = input_identity(scene, record, policy, weights)
            np.savez_compressed(output/("two" if two else "single"),
                triangles=np.stack([t.triangles for t in scene.targets]), ports=scene.ports.centers,
                widths=scene.ports.widths, heights=scene.ports.heights, u=scene.ports.u, v=scene.ports.v, source_weights=weights)
            for scope in ("target", "scene"):
                results = {}
                for algorithm in ("auto", "brute_force", "bvh"):
                    name = f"{'two' if two else 'single'}-{scope}-{algorithm}"
                    result = run_acquisition(scene, record, policy, algorithm, scope, weights)
                    arrays = {key: result.pop(key) for key in ("H_sc", "D_sc", "H_tx", "active", "frequencies", "time")}
                    np.savez_compressed(output/(name+".npz"), **arrays)
                    results[algorithm] = arrays
                    samples = [memory_sample("before_memory_run")]
                    observed = run_acquisition(scene, record, policy, algorithm, scope, weights, reuse=False,
                                               memory_observer=lambda phase: samples.append(memory_sample(phase)))
                    samples.append(memory_sample("closed"))
                    result["memory"] = dict(samples=samples, managed_stats=observed["stats"],
                        method="separate identical acquisition; Windows process RSS (POSIX lifetime peak fallback) and global nvidia-smi phase samples; not the timed run",
                        sampled_host_rss_max_bytes=max(s["host_rss_bytes"] for s in samples),
                        sampled_device_used_max_mib=max(v for s in samples for v in s["all_device_used_mib"]))
                    receipt["cases"].append(dict(id=name, status="passed", input_sha256=digest, settings=settings,
                                                results_sha256=sha256(output/(name+".npz")), **result))
                receipt["comparisons"].append(dict(id=f"{'two' if two else 'single'}-{scope}",
                    H_sc=relative_metrics(results["brute_force"]["H_sc"], results["bvh"]["H_sc"]),
                    D_sc=relative_metrics(results["brute_force"]["D_sc"], results["bvh"]["D_sc"])))
        final_identity = environment_identity()
        for key in ("source_revision", "runtime_source_sha256", "build_manifest_sha256", "binary_sha256"):
            if identity[key] != final_identity[key]:
                raise RuntimeError("Source/build identity changed during acceptance: "+key)
        receipt["identity_stable"] = True
        receipt["status"] = "passed" if (all(row[key]["passed"] for row in receipt["comparisons"] for key in ("H_sc", "D_sc"))
            and all(row["reuse_bitwise_equal"] for row in receipt["cases"])) else "pending"
    except BaseException as error:
        import traceback
        receipt.update(status="pending", execution_status="failed", error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
        raise
    finally:
        json_write(output/"acceptance.json", receipt)
        json_write(output/"manifest.json", {p.name: sha256(p) for p in sorted(output.iterdir()) if p.is_file() and p.name != "manifest.json"})
    print(json.dumps(dict(status=receipt["status"], archive=str(output), cases=len(receipt["cases"]))))
    return 0 if receipt["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
