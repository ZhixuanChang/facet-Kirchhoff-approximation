"""Independent rational side and chord-sliced disk rules for finite rigid KA."""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy
from numpy.polynomial.legendre import leggauss

from tools.facet_v2_ka_mesh import rotation
from tools.facet_v2_ka_mesh_clipped import clipped_nodes, resolved_response
from tools.facet_v2_ka_convergence import direct_resolved
from tools.facet_v2_validation.contracts import qualification_case, file_digest
from tools.facet_v2_validation.geometry import port_rule
from tools.facet_v2_validation.rf import make_pulse, synthesize


ROOT = Path(__file__).resolve().parents[1]
TAG = "2026-11-01-01-facet-v2-cylinder-side-reference"
OUT = ROOT / "docs/report" / (TAG + "-assets")
OLD = ROOT / "docs/report/2026-10-31-07-facet-v2-ka-convergence-assets"
PREV = OLD / "execution"
PLAN = ROOT / "docs/agents/plans" / (TAG + ".md")
ORDERS = (12, 18, 24, 32, 40, 48)
PARTS = ("side", "cap", "total")
RX = [0, 15, 31]
BINS = [0, 74, 148]
CASES = (["close-grid-G0"] + [f"close-hull-G{i}" for i in range(4)]
         + ["cells-hull-G3", "finite-cylinder-grid-G3", "finite-cylinder-grid-G4",
            "finite-cylinder-hull-G4"])
LIMITS = (180, 840, 960)


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def contract():
    case = qualification_case()
    pulse = make_pulse(case)
    ports, aw = port_rule(case, (2, 2))
    ports = (ports - [0., 0., .012]) @ rotation()
    freq = pulse["frequencies"][pulse["active_bins"]]
    return case.radius, ports, aw, (case.source_weights[:, None]*aw).ravel(), freq, pulse


def pieces(a, source, q):
    """Each returned piece has unweighted physical area and outward normals."""
    x, w = q
    radial = np.hypot(source[0], source[2])
    if radial <= a and abs(source[1]) <= 2*a:
        raise ValueError("Source is inside or on the cylinder")
    if radial > a:
        tmax = np.sqrt((radial-a)/(radial+a))
        t = tmax*x
        cos_d = (1-t*t)/(1+t*t)
        sin_d = 2*t/(1+t*t)
        # Source-aligned radial frame and its transverse tangent.
        nx = (source[0]*cos_d-source[2]*sin_d)/radial
        nz = (source[2]*cos_d+source[0]*sin_d)/radial
        y = a*np.r_[x-1, x+1]
        normal = np.repeat(np.c_[nx, np.zeros_like(nx), nz], len(y), axis=0)
        points = a*normal
        points[:, 1] = np.tile(y, len(t))
        area = (2*a*w*tmax/(1+t*t))[:, None] * (a*np.tile(w, 2))
        yield "side", points, normal, area.ravel()
    if abs(source[1]) > 2*a:
        sign = np.sign(source[1])
        u = np.pi*x/2
        # x=a*sin(u), z=a*cos(u)*v; each strip spans a full disk chord.
        xx = np.broadcast_to(a*np.sin(u)[:, None], (len(x), len(x)))
        zz = a*np.cos(u)[:, None]*x
        points = np.c_[xx.ravel(), np.full(xx.size, sign*2*a), zz.ravel()]
        normal = np.zeros_like(points)
        normal[:, 1] = sign
        area = (np.pi/2*a*a*w*np.cos(u)**2)[:, None]*w
        yield "cap", points, normal, area.ravel()


def alternate(a, sources, weights, order):
    nodes = {"side": [], "cap": []}
    rule = leggauss(order)
    for source, weight in zip(sources, weights, strict=True):
        for name, p, n, da in pieces(a, source, rule):
            nodes[name].append((p, n, weight*da, np.broadcast_to(source, p.shape)))
    return {name: tuple(np.concatenate(col) for col in zip(*rows, strict=True))
            for name, rows in nodes.items() if rows}


def measure(a, b):
    if a.shape != b.shape or a.ndim != 2 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Nonfinite response or mismatched matrix dimensions")
    den = np.linalg.norm(b, axis=1)
    if np.any(den == 0):
        raise ValueError("Undefined relative error: zero reference channel")
    per = np.linalg.norm(a-b, axis=1)/den
    return {"global": float(np.linalg.norm(a-b)/np.linalg.norm(b)),
            "worst": float(np.max(per)), "channels": per.tolist()}


def compare(a, b):
    return {part: {key: measure(a[key+"_"+part], b[key+"_"+part]) for key in ("H", "rf")}
            for part in PARTS}


def pass_control(comparison):
    return max(m[k] for part in comparison.values() for m in part.values()
               for k in ("global", "worst")) < .001


def worker(folder, name):
    a, ports, aw, tx, freq, pulse = contract()
    sources = ports.reshape(-1, 3)
    direct = name.startswith("probe")
    q = 40 if name == "primary" else int(name.split("-")[1])
    if name == "primary":
        all_nodes = clipped_nodes("cylinder", a, sources, tx, q)
        side = all_nodes[1][:, 1] == 0
        split = {"side": tuple(v[side] for v in all_nodes),
                 "cap": tuple(v[~side] for v in all_nodes)}
    else:
        split = alternate(a, sources, tx, q)
    arrays = dict(frequencies=freq[BINS] if direct else freq, time=pulse["time"])
    for part, nodes in split.items():
        arrays["H_"+part] = (direct_resolved(nodes, ports[RX], aw, freq[BINS]) if direct
                             else resolved_response(nodes, ports, aw, freq))
        arrays["nodes_"+part] = len(nodes[0])
    arrays["H_total"] = arrays["H_side"]+arrays["H_cap"]
    if not direct:
        for part in PARTS:
            arrays["rf_"+part] = synthesize(arrays["H_"+part], pulse, pulse["time"])
    np.savez_compressed(folder/(name+".npz"), **arrays)


def inputs():
    files = [Path(__file__).resolve(), PLAN, OLD/"inventory.json", OLD/"cases.csv",
             ROOT/"tools/facet_v2_ka_convergence.py", ROOT/"tools/facet_v2_ka_mesh.py",
             ROOT/"tools/facet_v2_ka_mesh_clipped.py"]
    files += [ROOT/f"tools/facet_v2_validation/{name}.py"
              for name in ("contracts", "geometry", "rf")]
    for case in [*CASES, "finite-reference-cylinder"]:
        files += [PREV/case/name for name in ("arrays.npz", "receipt.json")]
    return {f.relative_to(ROOT).as_posix(): file_digest(f) for f in files}


def run(folder):
    folder.mkdir(exist_ok=False, parents=True)
    start = time.perf_counter()
    attempts = []
    ledger = dict(started_epoch=time.time(), limits_seconds=LIMITS, attempts=attempts,
                  inputs=inputs(), orders=ORDERS, python=sys.version, numpy=np.__version__,
                  scipy=scipy.__version__, platform=platform.platform(), status="running")
    def checkpt():
        ledger["elapsed_seconds"] = time.perf_counter()-start
        ledger["worker_seconds"] = sum(x["seconds"] for x in attempts)
        save(folder/"ledger.json", ledger)
    def launch(name):
        used = sum(x["seconds"] for x in attempts)
        allowance = min(LIMITS[0], LIMITS[1]-used, LIMITS[2]-(time.perf_counter()-start))
        tick = time.perf_counter()
        row = dict(name=name, allowance=allowance)
        try:
            if allowance < 1:
                row["status"] = "not_run"
            else:
                env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                           MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
                cmd = [sys.executable, "-B", "-m", "tools.facet_v2_cylinder_side", "worker",
                       str(folder), name]
                with (folder/(name+".log")).open("w") as log:
                    proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log,
                                          stderr=subprocess.STDOUT, timeout=allowance)
                row.update(status="completed" if proc.returncode == 0 else "failed",
                           returncode=proc.returncode)
        except subprocess.TimeoutExpired:
            row["status"] = "timeout"
        finally:
            row["seconds"] = time.perf_counter()-tick
            if row.get("status") == "completed":
                row["sha256"] = file_digest(folder/(name+".npz"))
            attempts.append(row)
            checkpt()
            print(name, row["status"], round(row["seconds"], 3), flush=True)
        if row["status"] != "completed":
            raise RuntimeError("Incomplete attempt: "+name)

    checkpt()
    try:
        launch("primary")
        with np.load(folder/"primary.npz") as f, np.load(PREV/"finite-reference-cylinder/arrays.npz") as old:
            anchor = {k: measure(f[k+"_total"], old[k]) for k in ("H", "rf")}
            if max(m["global"] for m in anchor.values()) >= 1e-10:
                raise RuntimeError("Primary component sum did not reproduce archived reference")
        streak = 0
        prev = None
        for q in ORDERS:
            name = f"alt-{q}"
            launch(name)
            with np.load(folder/(name+".npz")) as now, np.load(folder/"primary.npz") as prim:
                if prev is not None:
                    with np.load(folder/(prev+".npz")) as before:
                        streak = streak+1 if pass_control(compare(now, before)) else 0
                success = streak >= 2 and pass_control(compare(now, prim))
            prev = name
            if success:
                launch(f"probe-{q}")
                ledger.update(status="acquired", selected_order=q)
                break
        else:
            ledger["status"] = "unqualified"
    except Exception:
        ledger["status"] = "incomplete"
        raise
    finally:
        checkpt()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["run", "worker"])
    parser.add_argument("folder", nargs="?", type=Path, default=OUT/"execution")
    parser.add_argument("name", nargs="?")
    args = parser.parse_args()
    (run(args.folder) if args.action == "run" else worker(args.folder, args.name))
