"""Recompute native ladder differences from archived H and D arrays."""
import argparse
import json
from pathlib import Path

import numpy as np

from bridge_common import DATA, PILOT


def compare(a, b, parts):
    result = {}
    with np.load(a, allow_pickle=False) as first, np.load(b, allow_pickle=False) as second:
        for axis in ("tx", "rx", "frequencies", "time", "source_weights"):
            np.testing.assert_array_equal(first[axis], second[axis])
        for part in parts:
            result[part] = {}
            for quantity in ("H", "D"):
                x, y = first[quantity+"_"+part], second[quantity+"_"+part]
                value = float(np.linalg.norm(x-y)/np.linalg.norm(y))
                result[part][quantity] = value
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=("p2", "p5", "cyl"))
    parser.add_argument("--edge-surface", type=int)
    args = parser.parse_args()
    parts = ["S"] if args.case == "cyl" else ["S", "E", "T"]
    surface = sorted((int(path.stem.split("-s")[1].split("-e")[0]), path)
                     for path in DATA.glob(args.case+"-native-s*-e8.npz"))
    edge = []
    if args.edge_surface is not None:
        edge = sorted((int(path.stem.split("-e")[1]), path)
                      for path in DATA.glob(f"{args.case}-native-s{args.edge_surface}-e*.npz")
                      if not path.stem.endswith("-partial"))
    all_rows = {}
    for label, sequence in (("surface", surface), ("edge", edge)):
        rows = []
        consecutive = 0
        for (qa, a), (qb, b) in zip(sequence, sequence[1:]):
            differences = compare(a, b, parts)
            passed = all(value < .001 for part in differences.values() for value in part.values())
            consecutive = consecutive+1 if passed else 0
            rows.append(dict(first_order=qa, second_order=qb, relative=differences,
                             below_0p1_percent=passed, consecutive=consecutive))
        all_rows[label] = dict(orders=[order for order, _ in sequence], differences=rows,
                               qualified=consecutive >= 2)
    pilot_job, anchor_order = {
        "p2": ("04-native-2", 10), "p5": ("06-native-5", 16),
        "cyl": ("11-native-cylinder-q12-body", 12),
    }[args.case]
    anchor = DATA/f"{args.case}-native-s{anchor_order}-e8.npz"
    if anchor.exists():
        with np.load(PILOT/"run"/pilot_job/"sample.npz", allow_pickle=False) as old, np.load(anchor, allow_pickle=False) as new:
            indices = [int(np.flatnonzero(new["frequencies"] == frequency)[0]) for frequency in old["frequencies"]]
            ix = np.ix_(old["tx"], np.arange(32), indices)
            controls = {}
            for part, mechanism in (("S", 1), ("E", 2)):
                if "K_"+part not in new:
                    continue
                actual, expected = new["K_"+part][ix], old["H"][mechanism]
                controls[part] = dict(relative=float(np.linalg.norm(actual-expected)/np.linalg.norm(expected)),
                                      maximum_absolute=float(np.max(abs(actual-expected))))
            all_rows["pilot_anchor"] = dict(job=pilot_job, surface_order=anchor_order, differences=controls)
    q24 = DATA/"cyl-native-s24-e8.npz"
    if args.case == "cyl" and q24.exists():
        with np.load(PILOT/"run/16-native-cylinder-block-q24-body/sample.npz", allow_pickle=False) as old, np.load(q24, allow_pickle=False) as new:
            indices = [int(np.flatnonzero(new["frequencies"] == frequency)[0]) for frequency in old["frequencies"]]
            actual = new["K_S"][np.ix_(old["tx"], np.arange(32), indices)]
            expected = old["H"][1]
            all_rows["pilot_q24_block"] = dict(relative=float(np.linalg.norm(actual-expected)/np.linalg.norm(expected)),
                                                maximum_absolute=float(np.max(abs(actual-expected))))
    memory_rows = []
    for path in sorted(DATA.glob(args.case+"-native-s*-e*-receipt.json")):
        receipt = json.loads(path.read_text(encoding="utf-8"))
        stats = receipt.get("native_stats", {})
        if receipt["status"] != "completed" or not stats:
            continue
        checked = (stats["owned_device_bytes"] <= stats["budget_bytes"]
                   and stats["workspace_peak_bytes"] <= stats["budget_bytes"]
                   and stats["budget_bytes"] == 512*1024**2)
        assert checked, "Native memory budget exceeded"
        assert stats["gpu_executions"] > 0, "No native GPU executions recorded"
        memory_rows.append(dict(receipt=path.name, budget_bytes=stats["budget_bytes"],
                                owned_device_bytes=stats["owned_device_bytes"],
                                workspace_peak_bytes=stats["workspace_peak_bytes"],
                                peak_host_working_set_bytes=receipt["peak_host_working_set_bytes"],
                                gpu_executions=stats["gpu_executions"],
                                passed=checked))
    all_rows["memory_checks"] = memory_rows
    if args.case in ("p2", "p5"):
        face_final = DATA/f"{args.case}-native-s24-e8.npz"
        graded = DATA/f"{args.case}-native-s24-e16.npz"
        if face_final.exists() and graded.exists():
            exact = {}
            with np.load(face_final, allow_pickle=False) as first, np.load(graded, allow_pickle=False) as second:
                for part in parts:
                    exact[part] = {quantity: bool(np.array_equal(first[quantity+"_"+part], second[quantity+"_"+part]))
                                   for quantity in ("H", "D")}
            all_rows["candidate"] = dict(graded=graded.name, face_ladder_endpoint=face_final.name,
                                          edge16_vs_edge8_relative=compare(face_final, graded, parts),
                                          edge16_vs_edge8_bitwise_equal=exact)
    elif q24.exists():
        all_rows["candidate"] = dict(graded=q24.name, scope="surface_only")
    output = DATA/(args.case+"-native-convergence.json")
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    temporary.replace(output)
    print(json.dumps(all_rows, indent=2))


if __name__ == "__main__":
    main()
