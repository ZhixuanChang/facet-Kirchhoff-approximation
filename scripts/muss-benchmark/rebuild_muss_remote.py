"""Rebuild the pinned muss environment on the benchmark server, idempotently.

Reproduces the verified 2026-11-11 deployment chain (see
docs/agents/2026-11-11-bem-efficiency-benchmark.md, "muss 环境"):

  pack     local object-level pack of the pinned commit (commits + root tree
           + `ls-tree -r -t` subtrees + all blobs; NOT `git archive`, which
           applies .gitattributes line-ending conversion and breaks byte
           fidelity — blob SHAs must match the pinned tree)
  graft    scp pack -> remote git init + index-pack + reset --hard + verify
           (rev-parse == pinned commit, status clean, probe blob SHA matches)
  patch    apply the archived nvcc-ternary-subscript-compat patch
  venv     uv venv (CPython 3.12) + runtime deps
  cudakit  micromamba + conda-forge cuda-nvcc 12.9 (pypi nvcc wheels are
           ptxas-only shells — never use pip for the toolkit)
  build    tools/build_cuda_cpp.py --arch 120 (strict-IEEE flags live in
           native/CMakeLists.txt) + write _sim_cuda_cpp_build.json manifest
  probe    import the native module and run its device probe

Run from the manuscript repo on the local Windows machine (uses ssh):
  .venv/Scripts/python.exe -B scripts/muss-benchmark/rebuild_muss_remote.py all
Modes can be run individually for repair.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HOST = os.environ["MUSS_BENCH_HOST"]
REMOTE_PROJECT = os.environ.get("MUSS_BENCH_PROJECT", "~/facet-kirchhoff-approximation")
REMOTE_ROOT = f"{REMOTE_PROJECT}/muss"
REMOTE_PACK = f"{REMOTE_PROJECT}/muss-pin.pack"
REMOTE_CUDA = f"{REMOTE_PROJECT}/cuda-kit"
REMOTE_CUDA_LIBS = f"{REMOTE_CUDA}/lib:{REMOTE_CUDA}/targets/x86_64-linux/lib"
PINNED = "31af6cbe698e45abce5125af0bbc3ec9de5d4e48"
PARENT = "ed299e53d6b63389249bd04af3bf4f699d4f2d66"
LOCAL_MUSS = Path(os.environ.get("MUSS_BENCH_SOURCE", ROOT))
PATCH = ROOT / "scripts/muss-benchmark/patches/nvcc-ternary-subscript-compat.patch"
PATCHED_FILE = "native/sim/layered_v2_plan.hpp"
PROBE_BLOB = "79d0773603d2dc36256e2a9e2b4c7e594b049b7f"  # pinned bytes of PATCHED_FILE's original


def ssh(*command: str, check: bool = True) -> str:
    result = subprocess.run(["ssh", "-o", "BatchMode=yes", HOST, " ".join(command)],
                            capture_output=True, text=True, check=check)
    return result.stdout


def scp(source: str, target: str) -> None:
    subprocess.run(["scp", "-o", "BatchMode=yes", source, f"{HOST}:{target}"], check=True)


def pack() -> Path:
    """Object-level pack of exactly the pinned snapshot (commits+root tree+subtrees+blobs)."""
    root_tree = subprocess.check_output(
        ["git", "-C", str(LOCAL_MUSS), "rev-parse", PINNED + "^{tree}"], text=True).strip()
    listing = subprocess.check_output(
        ["git", "-C", str(LOCAL_MUSS), "ls-tree", "-r", "-t", PINNED], text=True)
    objects = [PINNED, PARENT, root_tree] + [line.split()[2] for line in listing.splitlines()]
    path = Path(tempfile.gettempdir()) / "muss-pin.pack"
    with path.open("wb") as stream:
        subprocess.run(["git", "-C", str(LOCAL_MUSS), "pack-objects", "--stdout"],
                       input="\n".join(objects).encode(), stdout=stream, check=True)
    print(f"pack: {path} ({path.stat().st_size/2**20:.0f} MiB, {len(objects)} objects, root={root_tree})")
    if root_tree != "df862a9d7c7b0f60dd5c401aaefd617cf9702bff":
        raise ValueError("Pinned commit root tree changed - update this script's expectations")
    return path


def graft(pack_path: Path) -> None:
    ssh(f"mkdir -p {REMOTE_ROOT}")
    scp(str(pack_path), REMOTE_PACK)
    ssh(f"set -e; cd {REMOTE_ROOT};",
        "[ -d .git ] || git init -q;",
        f"git index-pack --stdin < {REMOTE_PACK} >/dev/null;",
        f"git reset --hard {PINNED} >/dev/null;",
        f'test "$(git rev-parse HEAD)" = {PINNED};',
        'test "$(git status --porcelain | wc -l)" -eq 0;',
        f'test "$(git hash-object {PATCHED_FILE})" = {PROBE_BLOB};',
        "echo graft: OK", check=True)
    print("graft: pinned tree verified byte-exact, status clean")


def patch() -> None:
    scp(str(PATCH), f"{REMOTE_ROOT}/{PATCHED_FILE}.patch")
    ssh(f"cd {REMOTE_ROOT} && git apply --check {PATCHED_FILE}.patch "
        f"&& git apply {PATCHED_FILE}.patch "
        f"&& test -n \"$(git status --porcelain {PATCHED_FILE})\" && echo patch: applied")
    print(f"patch: {PATCH.name} applied (source_dirty expected in build manifest)")


def venv() -> None:
    ssh(f"set -e; cd {REMOTE_ROOT};",
        "[ -x .venv/bin/python ] || ~/.local/bin/uv venv --python 3.12 .venv;",
        "~/.local/bin/uv pip install --python .venv/bin/python -q "
        "h5py matplotlib numba numpy scipy tqdm pybind11 cmake ninja setuptools setuptools-scm wheel;",
        "echo venv: OK")
    print("venv: ready")


def cudakit() -> None:
    micromamba = f"{REMOTE_PROJECT}/mm/micromamba"
    ssh(f"set -e -o pipefail; if [ ! -x {REMOTE_CUDA}/bin/nvcc ]; then",
        f"mkdir -p {REMOTE_PROJECT}/mm;",
        f"[ -x {micromamba} ] || "
        "(curl -fsSL --retry 2 "
        "https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64 "
        f"-o {micromamba} && chmod +x {micromamba});",
        f"MAMBA_ROOT_PREFIX={REMOTE_PROJECT}/mamba-root {micromamba} "
        f"create -y -p {REMOTE_CUDA} -c conda-forge "
        "'cuda-nvcc=12.9.*' 'cuda-cudart-dev=12.9.*' cuda-cccl cuda-profiler-api libcufft-dev;",
        f"fi; {REMOTE_CUDA}/bin/nvcc --version | tail -1")
    print("cuda-kit: ready")


def build() -> None:
    ssh(f"set -e -o pipefail; cd {REMOTE_ROOT}; export LD_LIBRARY_PATH={REMOTE_CUDA_LIBS};",
        f".venv/bin/python tools/build_cuda_cpp.py --toolkit {REMOTE_CUDA} --arch 120 | tail -1;",
        "grep -o '\"architecture\": \"[0-9]*\"' src/muss/sim/_sim_cuda_cpp_build.json")
    print("build: sm_120 extension built, manifest written")


def probe() -> None:
    out = ssh(f"cd {REMOTE_ROOT} && export LD_LIBRARY_PATH={REMOTE_CUDA_LIBS} && "
              f"PYTHONPATH={REMOTE_ROOT}/src .venv/bin/python -c \""
              "import muss.sim._sim_cuda_cpp_native as n; print(n.probe())\"")
    print("probe:", out.strip())
    if "'kernel_verified': True" not in out:
        raise ValueError("Probe did not verify kernel execution")


MODES = {"pack": lambda: pack(), "graft": lambda: graft(pack()),
         "patch": patch, "venv": venv, "cudakit": cudakit, "build": build, "probe": probe}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("all", *MODES))
    args = parser.parse_args()
    if args.mode == "all":
        graft(pack())
        patch()
        venv()
        cudakit()
        build()
        probe()
    else:
        MODES[args.mode]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
