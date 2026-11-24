"""Regrade cylinder reference invariants and archive anchors from raw arrays."""
import json

import numpy as np

from bridge_common import DATA, PILOT, SOURCE, sha


def error(a, b):
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Invalid comparison")
    if np.linalg.norm(b) == 0:
        raise ValueError("Undefined global denominator")
    return float(np.linalg.norm(a-b)/np.linalg.norm(b))


def archive(path):
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key] for key in z}


def full(mode, q):
    return archive(DATA / f"cyl-{mode}-q{q}.npz")


def compare(rough, refined):
    return {p: {signal: error(rough[signal+"_"+p], refined[signal+"_"+p])
                for signal in ("H", "D", "K")}
            for p in ("S", "side", "cap", "forward", "forward_side", "forward_cap")}


def identity(arr):
    f, s = arr["K_forward"], arr["K_S"]
    delta = s-f
    tx, rx, fi = np.unravel_index(np.argmax(abs(delta)), delta.shape)
    return dict(shape=list(s.shape), diagonal_rel=error(np.diagonal(s), np.diagonal(f)),
                reciprocal_transpose_rel=error(s, s.swapaxes(0, 1)),
                two_source_legs_rel=error((f+f.swapaxes(0, 1))/2, s),
                directed_vs_reciprocal_rel=error(s, f),
                max_difference=dict(tx0=int(tx), rx0=int(rx), bin1=int(fi)+1,
                                    abs=float(abs(delta[tx, rx, fi]))),
                component_closure_rel=error(arr["K_side"]+arr["K_cap"], s),
                directed_component_closure_rel=error(arr["K_forward_side"]+arr["K_forward_cap"], f))


def main():
    historical = SOURCE/"docs/report/2026-11-01-01-facet-v2-cylinder-side-reference-assets/execution"
    mesh = SOURCE/"examples/data/facet-v2-20261031-ka-convergence-a/finite-cylinder-hull-G4/arrays.npz"
    base = full("ref", 40)
    axes = {}
    for path in sorted(DATA.glob("*.npz")):
        if path.name.endswith("-partial.npz"):
            continue
        with np.load(path, allow_pickle=False) as z:
            if "K_S" not in z or "H_S" not in z:
                continue
            for key in ("frequencies", "time", "tx", "rx", "source_weights"):
                np.testing.assert_array_equal(z[key], base[key])
            assert z["K_S"].shape == (32, 32, 149)
            axes[path.name] = list(z["K_S"].shape)
    result = dict(units="relative L2 fraction; zero-based TX/RX; one-based frequency bin",
                  axes=axes, ladders={}, cross={}, pilot={}, anchors={}, identity={})
    for mode, orders in (("ref", [24,32,40]), ("cross", [24,32,40]), ("proxy", [12,16,20,24,28,32,36,40])):
        orders = [q for q in orders if (DATA/f"cyl-{mode}-q{q}.npz").is_file()]
        for low, high in zip(orders[:-1], orders[1:]):
            check = compare(full(mode, low), full(mode, high))
            result["ladders"][f"{mode}-{low}-to-{high}"] = check
            print(mode, low, high, {p: (round(c["H"], 9), round(c["D"], 9))
                                     for p, c in check.items() if p in ("S","cap","side")}, flush=True)
    proxy_q = max(q for q in (12,16,20,24,28,32,36,40) if (DATA/f"cyl-proxy-q{q}.npz").is_file())
    result["selected_proxy_order"] = proxy_q
    result["phase_evaluators"] = {"ref": "separate source and receiver Green recurrences",
        "cross-q24-q32": "separate source and receiver Green recurrences",
        "cross-q40": "direct total path exponential for every aperture pair, node and frequency",
        "density": "two incident/normal-derivative contractions within each joint-illumination node block",
        "proxy": "independent shortest-edge Duffy quadrature with separated Green recurrences"}
    for mode in ("ref", "proxy", "cross", "density", "point"):
        q = proxy_q if mode == "proxy" else 40
        if (DATA / f"cyl-{mode}-q{q}.npz").is_file():
            array = full(mode, q)
            result["identity"][mode] = identity(array)
            if mode in ("cross", "density", "proxy"):
                result["cross"][mode] = compare(array, base)
            if mode in ("cross", "ref"):
                source = historical / ("alt-40.npz" if mode == "cross" else "primary.npz")
                old = archive(source)
                checks = {"input_sha256": sha(source)}
                for label in ("side", "cap", "total"):
                    current = "forward" if label == "total" else "forward_"+label
                    for sig, past in (("H", "H"), ("D", "rf")):
                        checks[sig+"_"+label] = error(array[sig+"_"+current], old[past+"_"+label])
                result["anchors"][mode] = checks
    old = archive(mesh)
    for q in sorted({24,proxy_q}):
        proxy = full("proxy", q)
        result["anchors"][f"fixed-proxy-q{q}-vs-archived-q24"] = dict(
            input_sha256=sha(mesh), H=error(proxy["H_forward"], old["H_q24"]),
            D=error(proxy["D_forward"], old["rf_q24"]))
    for n, q in (("08-cylinder-reference", 24), ("13-cylinder-hi-reference", 40)):
        path = PILOT / "run" / n / "sample.npz"
        small = archive(path)
        tx = small["ports"]
        bins = np.searchsorted(base["frequencies"], small["frequencies"])
        np.testing.assert_array_equal(small["frequencies"], base["frequencies"][bins])
        checks = {"input_sha256": sha(path)}
        for mode, name in (("ref", "angular"), ("cross", "rational")):
            if (DATA / f"cyl-{mode}-q{q}.npz").is_file():
                arr = full(mode, q)["K_forward"]
                checks[name] = error(arr[np.ix_(tx, tx, bins)], small[f"{name}_{q}"])
        result["pilot"][n] = checks
    for n, q in (("11-native-cylinder-q12-body",12), ("12-native-cylinder-q24-body",24),
                 ("16-native-cylinder-block-q24-body",24)):
        path = PILOT/"run"/n/"sample.npz"
        large = DATA/f"cyl-native-s{q}-e8.npz"
        if large.is_file():
            old, now = archive(path), archive(large)
            bins = np.searchsorted(now["frequencies"], old["frequencies"])
            np.testing.assert_array_equal(old["frequencies"], now["frequencies"][bins])
            result["pilot"][n] = {"input_sha256": sha(path),
                                  "S": error(now["K_S"][np.ix_(old["tx"], now["rx"], bins)],old["H"][1])}
    output = DATA/"cyl-reference-audit.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print("historic", result["anchors"], "pilot", result["pilot"], flush=True)


if __name__ == "__main__":
    main()
