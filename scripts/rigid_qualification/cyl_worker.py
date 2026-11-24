"""Directed, illuminated-cylinder references with two independent quadrature rules."""
import argparse
import time

import numpy as np

from bridge_common import DATA, case_pulse, emit
from tools.facet_v2_cylinder_side import alternate
from tools.facet_v2_ka_convergence import direct_resolved
from tools.facet_v2_ka_mesh import rotation
from tools.facet_v2_ka_mesh_clipped import clipped_nodes, resolved_response
from tools.facet_v2_validation.geometry import port_rule


def cylindrical_rows(mode, order, start, stop):
    case, _, frequencies = case_pulse("cyl")
    world, aw = port_rule(case, (2, 2))
    local = (world - [0., 0., .012]) @ rotation()
    part = {name: np.zeros((stop-start, 32, len(frequencies)), complex)
            for name in ("side", "cap")}
    for t in range(start, stop):
        tic = time.perf_counter()
        if mode == "ref":
            all_nodes = clipped_nodes("cylinder", case.radius, local[t], aw, order)
            side = all_nodes[1][:, 1] == 0
            pieces = {label: tuple(a[mask] for a in all_nodes)
                      for label, mask in (("side", side), ("cap", ~side)) if mask.any()}
            evaluator = resolved_response
        else:
            pieces = alternate(case.radius, local[t], aw, order)
            evaluator = direct_resolved
        for label, nodes in pieces.items():
            part[label][t-start] = evaluator(nodes, local, aw, frequencies)
        print(f"{mode} q={order} tx={t} seconds={time.perf_counter()-tic:.3f}", flush=True)
    return part


def finish(mode, order, side, cap):
    def reciprocal(directed):
        return (directed + directed.swapaxes(0, 1))/2
    total = side + cap
    emit(f"cyl-{mode}-q{order}.npz", "cyl", S=reciprocal(total), forward=total,
         side=reciprocal(side), cap=reciprocal(cap), forward_side=side, forward_cap=cap)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("ref", "cross"))
    parser.add_argument("order", type=int)
    parser.add_argument("start", type=int, nargs="?", default=0)
    parser.add_argument("stop", type=int, nargs="?", default=32)
    parser.add_argument("--assemble", action="store_true")
    args = parser.parse_args()
    directory = DATA / "cyl-blocks"
    if args.assemble:
        groups = [dict(np.load(path, allow_pickle=False))
                  for path in sorted(directory.glob(f"{args.mode}-q{args.order}-*.npz"))]
        np.testing.assert_array_equal(np.concatenate([g["tx"] for g in groups]), np.arange(32))
        result = {n: np.concatenate([g[n] for g in groups]) for n in ("side", "cap")}
    else:
        if not 0 <= args.start < args.stop <= 32:
            raise ValueError("Invalid TX block")
        result = cylindrical_rows(args.mode, args.order, args.start, args.stop)
        if (args.start, args.stop) != (0, 32):
            directory.mkdir(exist_ok=True)
            p = directory / f"{args.mode}-q{args.order}-{args.start:02d}-{args.stop:02d}.npz"
            with p.open("xb") as f:
                np.savez_compressed(f, tx=np.arange(args.start, args.stop), **result)
            return
    finish(args.mode, args.order, **result)


if __name__ == "__main__":
    main()
