"""Freeze and verify the ovoid far-field observations, qualification and mesh gates."""
import argparse
import json
from pathlib import Path
import platform
import shutil
import sys

import numpy as np
import scipy

from s_bvh_campaign.core import json_write, manifest, metrics, sha256, signed_rf
from s_bvh_campaign.ovoid_far_mesh import CONFIGS


METHODS = ("icosphere", "fibonacci")
PRIMARY = [24, 36, 48]
CROSS = [24, 36, 48, 64, 80, 96]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def copy_sources(inputs, legacy, archive):
    script = Path(__file__).parent
    sources = [script / name for name in ("core.py", "ovoid_geometry.py", "ovoid_far_mesh.py",
                                          "ovoid_far_reference.py", "ovoid_far_report.py")]
    sources.append(script.parent/"meter_scale/historical_geometry.py")
    files = [(path, archive/"replay/scripts"/path.parent.name/path.name) for path in sources]
    files.append((legacy/"tools/facet_v2_ka_mesh.py", archive/"replay/legacy/tools/facet_v2_ka_mesh.py"))
    canonical = read_json(inputs/"manifest.json")
    names = ["sphere-contract.json"] + [f"sphere-{method}-G{level}.npz"
                                        for method in METHODS for level in range(2, 6)]
    for name in names:
        if sha256(inputs/name) != canonical[name]["sha256"]:
            raise ValueError(f"Archived canonical input identity mismatch: {name}")
        files.append((inputs/name, archive/"replay/inputs"/name))
    for source, destination in files:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as src, destination.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        if sha256(source) != sha256(destination):
            raise ValueError(f"Source freeze mismatch: {source}")


def response(directory, contract, identities):
    report = read_json(directory/"run.json")
    for name, digest in report["sources"].items():
        if digest not in identities.get(name, set()):
            raise ValueError(f"Acquisition source missing: {directory.name} {name}")
    file = directory/"response.npz"
    if sha256(file) != report["response_sha256"]:
        raise ValueError(f"Response hash mismatch at {directory}")
    with np.load(file) as raw:
        if not (np.array_equal(raw["frequencies_hz"], contract["frequencies_hz"])
                and np.array_equal(raw["time_s"], contract["time_s"])):
            raise ValueError("Canonical sampling mismatch")
        h, d = raw["H"], raw["D"]
    if h.shape != (4, 32, 149) or d.shape != (4, 32, 256):
        raise ValueError("Missing canonical frequencies, directions or samples")
    if not np.array_equal(np.stack([signed_rf(x, contract) for x in h]), d):
        raise ValueError(f"Signed RF replay mismatch at {directory}")
    return (h, d), report


def compare(actual, reference, reference_test=False):
    overall, channel = (.001, .001) if reference_test else (.01, .02)
    h, d = actual
    rh, rd = reference
    return [dict(H=metrics(a, b, overall, channel), D=metrics(x, y, overall, channel))
            for a, b, x, y in zip(h, rh, d, rd)]


def bounds(comparisons):
    all_metrics = [entry[key] for entry in comparisons for key in ("H", "D")]
    return (max(m["relative_l2"] for m in all_metrics),
            max(m["max_channel_relative_l2"] for m in all_metrics),
            all(m["passed"] for m in all_metrics))


def calculate(archive):
    frozen = archive/"replay"
    identities = {}
    for directory in [frozen, archive/"acquisition-source-q24-48"]:
        for path in directory.rglob("*"):
            if path.is_file():
                identities.setdefault(path.name, set()).add(sha256(path))
    contract = read_json(frozen/"inputs/sphere-contract.json")
    if not np.array_equal(contract["active_bins"], np.arange(1, 150)):
        raise ValueError("Incorrect active bins")
    # Import the frozen benchmark without adding bytecode to its archive.
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(frozen/"legacy"))
    from tools.facet_v2_ka_mesh import views, rotation
    incidence, observers = views()
    ladders = {}
    comparisons = {}
    qualifying_names = []
    for rule, orders in (("hemisphere", PRIMARY), ("meridians", CROSS)):
        ladder = {q: response(archive/f"reference-{rule}-q{q}", contract, identities)[0] for q in orders}
        ladders[rule] = ladder
        for low, high in zip(orders[:-1], orders[1:]):
            label = f"{rule}-q{low}-q{high}"
            comparisons[label] = compare(ladder[low], ladder[high], True)
            if low in orders[-3:]:
                qualifying_names.append(label)
    primary = ladders["hemisphere"][PRIMARY[-1]]
    cross = ladders["meridians"][CROSS[-1]]
    for q in CROSS:
        cross_label = f"meridians-q{q}-vs-hemisphere-q{PRIMARY[-1]}"
        comparisons[cross_label] = compare(ladders["meridians"][q], primary, True)
    qualifying_names.append(cross_label)
    qualification = [comparisons[key] for key in qualifying_names]
    if not all(bounds(step)[2] for step in qualification):
        raise ValueError("The final reference ladder or cross-check did not qualify")
    results, rows = [], []
    for method in METHODS:
        for level in range(2, 6):
            name = f"ovoid-{method}-G{level}"
            directory = archive/name
            observation, run = response(directory, contract, identities)
            if sha256(directory/"mesh.npz") != run["mesh_sha256"]:
                raise ValueError("Acquisition mesh identity mismatch")
            with np.load(directory/"mesh.npz") as stored:
                v, faces = stored["vertices"], stored["faces"]
                triangles = v[faces]
                pair = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
                edges, counts = np.unique(np.sort(pair, axis=1), axis=0, return_counts=True)
                if np.any(counts != 2) or len(v)-len(edges)+len(faces) != 2:
                    raise ValueError("Open or nonmanifold ovoid mesh")
                twice = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
                volumes = np.einsum("ij,ij->i", triangles[:, 0], twice)
                if np.any(volumes <= 0) or run["facets"] != len(faces):
                    raise ValueError("Ovoid mesh winding or count mismatch")
            measured, cross_errors = compare(observation, primary), compare(observation, cross)
            global_error, channel_error, passed = bounds(measured)
            if bounds(cross_errors)[2] != passed:
                raise ValueError("Mesh classification changes with reference")
            results.append(dict(id=name, method=method, level=level, facets=run["facets"],
                                audit=dict(vertices=len(v), edges=len(edges), volume=float(volumes.sum()/6)),
                                comparisons=measured, comparisons_independent=cross_errors))
            rows.append(dict(shape="ovoid", method=method, level=level, facets=run["facets"],
                             gate_ratio=max(global_error/.01, channel_error/.02),
                             max_global_error_percent=100*global_error,
                             max_channel_error_percent=100*channel_error, passed=passed))
    raw = dict(status="completed", operator="S", shape="ovoid", configs=CONFIGS,
               incidence=incidence.tolist(), observers=observers.tolist(), rotation=rotation().tolist(),
               active_bins=contract["active_bins"], rf_samples=len(contract["time_s"]),
               center_frequency_hz=750000, speed_m_s=contract["medium"]["c0_m_s"],
               phase_delay_s=20e-6, length_unit="equal-volume sphere radius",
               qualification_names=qualifying_names, qualification=qualification,
               all_reference_comparisons=comparisons, results=results)
    root = Path(__file__).resolve().parents[2]
    try:
        location = archive.absolute().relative_to(root).as_posix()
    except ValueError:
        location = archive.as_posix()
    report = dict(archive=location, primary_rule="incident-aligned pre-stretch normal hemisphere",
                  independent_rule="shadow-split physical meridians with Cartesian tangent areas and disk-slice centering",
                  primary_orders=PRIMARY, independent_orders=CROSS,
                  reference_max_channel_relative_l2=max(bounds(step)[1] for step in qualification),
                  reference_refinements={name:dict(max_global_relative_l2=bounds(step)[0],
                                                   max_channel_relative_l2=bounds(step)[1],
                                                   passed=bounds(step)[2]) for name, step in comparisons.items()},
                  rows=rows)
    return raw, report


def verify_manifest(archive):
    record = read_json(archive/"manifest.json")
    payloads = {p.relative_to(archive).as_posix():p for p in archive.rglob("*")
                if p.is_file() and p != archive/"manifest.json"}
    if set(record) != set(payloads):
        raise ValueError("Payload inventory mismatch")
    for name, file in payloads.items():
        if file.stat().st_size != record[name]["bytes"] or sha256(file) != record[name]["sha256"]:
            raise ValueError(f"Payload checksum mismatch: {name}")
    return len(payloads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("index", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--legacy-root", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify:
        if not args.inputs or not args.legacy_root:
            parser.error("Freezing requires --inputs and --legacy-root")
        copy_sources(args.inputs, args.legacy_root, args.archive)
    raw, report = calculate(args.archive)
    # Normalize tuples to the representation used by JSON for exact replay.
    raw = json.loads(json.dumps(raw))
    if not args.verify:
        json_write(args.archive/"result.json", raw)
        json_write(args.archive/"environment.json",
                   dict(host=platform.node(), python=platform.python_version(), numpy=np.__version__,
                        scipy=scipy.__version__, platform=platform.platform()))
        manifest(args.archive)
    if raw != read_json(args.archive/"result.json"):
        raise ValueError("Recalculated full qualification differs from frozen result.json")
    report.update(payloads=verify_manifest(args.archive), manifest_sha256=sha256(args.archive/"manifest.json"),
                  result_sha256=sha256(args.archive/"result.json"))
    if not args.verify:
        json_write(args.index, report)
    if report != read_json(args.index):
        raise ValueError("Recalculated compact provenance differs")
    print("Verified", report["payloads"], "payloads", report["manifest_sha256"])
    for row in report["rows"]:
        print(row["method"], row["level"], row["facets"], row["gate_ratio"], row["passed"])


if __name__ == "__main__":
    main()
