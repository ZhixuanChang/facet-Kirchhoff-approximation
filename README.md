# Facet-based Kirchhoff approximation with BVH-accelerated visibility queries

Open-source code for the manuscript on a facet-meshing strategy and
bounding-volume-hierarchy (BVH) selection for Kirchhoff-approximation echo
simulation. The simulator evaluates a reciprocal surface operator on triangle
meshes of rigid targets, resolves the illumination and visibility masks with a
CPU-built, GPU-traversed BVH, and synthesizes finite-aperture RF records. The
repository also contains the scripts that produced the manuscript's figures
and tables.

The Python package keeps the import name `muss`. The code is derived from the
MUSS research repository, a fork of
[PyMUST](https://github.com/creatis-ULTIM/PyMUST); see
[License and attribution](#license-and-attribution).

## What is included

| Directory | Content | Manuscript |
| --- | --- | --- |
| `src/muss/` | Reciprocal surface operator, facet quadrature, mesh and geometry helpers, reconstruction utilities | Sections 2.1-2.4 |
| `native/` | CUDA C++ backend: surface and edge kernels, BVH construction and traversal | Sections 2.3, 2.4 |
| `tools/` | Native build script, BVH acceptance tool, mesh generators, independent references | Sections 2.2, 2.4 |
| `examples/` | BVH visibility example on one and two cylinders | Section 2.3 |
| `scripts/s_bvh_campaign/` | Mesh-family accuracy, scene qualification, BVH timing | Sections 2.2, 3.3, 3.4 |
| `scripts/meter_scale/` | 128-element, 2 MHz meter-range acquisition, fields and imaging | Sections 2.5, 3.1, 3.2 |
| `scripts/rf_benchmark/`, `scripts/bempp-benchmark/`, `scripts/muss-benchmark/` | BEM and KA sphere benchmarks and matched references | Sections 1, 4 |
| `scripts/rigid_qualification/`, `scripts/fullwave_comparison/`, `scripts/plot_rigid_qualification.py` | Rigid-operator qualification against COMSOL, full-wave comparison replay, and the related figures | Section 4 |
| `tests/` | Regression tests of the package and native backend | |
| `docs/` | API and numerical rules of the BVH scene interface | Section 2.3 |

Research reports, frozen benchmark archives and binary results are not part
of this repository.

## Installation

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), and for the
native backend the CUDA toolkit with a C++ compiler. The validated combination
is CUDA 11.5, MSVC 14.29 and an SM86 GPU.

```console
uv sync
```

This creates `.venv`, installs the package in editable mode and installs
pytest. With pip instead: `python -m pip install -e .` in a Python 3.12
environment.

## Building the native CUDA extension

```console
uv sync --extra cuda-cpp-build
.venv\Scripts\python.exe tools\build_cuda_cpp.py --toolkit "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v11.5" --msvc-toolset 14.29 --arch 86 --config Release --test-hooks
```

Adjust `--toolkit` and `--msvc-toolset` to the local installation. Omit
`--test-hooks` for a production build. The build writes the extension and a
build manifest into `src/muss/sim/`. The interface and its numerical rules are
documented in
[docs/cuda-v2-bvh-scene-visibility.md](docs/cuda-v2-bvh-scene-visibility.md).

## Quick start

Run from the repository root after building the native extension:

```python
import numpy as np
from tools.layered_v2_cpp_validation.bvh_acceptance import run_acquisition
from tools.layered_v2_cpp_validation.bvh_cases import make_bvh_case

scene, record, policy = make_bvh_case(two=True)
result = run_acquisition(scene, record, policy, "bvh", "scene", np.array([.7 + .2j, -.1 + .4j]))
print(result["stats"]["visibility"]["resolved_algorithm"], result["timings"])
```

The complete example switches exhaustive and BVH queries on single and
occluding cylinders:

```console
.venv\Scripts\python.exe examples\ex_layered_facet_v2_bvh.py
```

## Manuscript scripts and what they need

Run the scripts from the repository root with `scripts` on `PYTHONPATH`, and
pass the repository root as `--muss-root` and `--legacy-root`.

| Script group | Needs |
| --- | --- |
| `scripts/s_bvh_campaign/` | The package, the native extension and a GPU; mesh generators in `tools/` |
| `scripts/meter_scale/` | The same, plus nvcc and Visual Studio for `native_broadband.cu` (set `NVCC` or `CUDA_PATH`, and optionally `VCVARS64`); FFmpeg for the videos |
| `scripts/bempp-benchmark/` | Linux, bempp-cl 0.4.2 with OpenCL, a GPU |
| `scripts/muss-benchmark/`, `scripts/rf_benchmark/` | A GPU; some controls run on Linux only. `rebuild_muss_remote.py` needs `MUSS_BENCH_HOST` and `MUSS_BENCH_SOURCE`, the path of a local clone that contains commit `31af6cbe` |
| `scripts/rigid_qualification/`, `scripts/fullwave_comparison/`, `scripts/plot_rigid_qualification.py` | COMSOL 6.3 with Java (set `COMSOL_INSTALL` outside the default location), MATLAB with k-Wave, h5py; the k-Wave binary, root and manual through `KWAVE_CUDA_BINARY`, `KWAVE_ROOT` and `KWAVE_USER_MANUAL`; archived campaign assets through `BRIDGE_SOURCE`, `BRIDGE_PILOT_ASSETS` and `BRIDGE_DATA` |

Install the optional dependencies of a group with `uv sync --extra <group>`:
`cuda-cpp-build` for the native build and `studies` for the BEM and k-Wave
tools.

Most summary and plotting scripts read archived binary results that are not
included. Results that can be regenerated from code alone are the mesh and
contract inputs (`prepare.py`, `prepare_scene.py`), the independent references
(`farfield.py`, `reference_job.py`, `scene_reference.py`), the native
acquisitions (`native.py`, `scene_native.py`) and the meter-scale acquisition
and reconstruction in `scripts/meter_scale/`.

## Tests

```console
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m tools.layered_v2_cpp_validation.bvh_acceptance
```

The tests in `tests/test_layered_facet_v2_cpp_*.py` need the native extension
and a GPU; run the full test suite after building it.

## Provenance

Every file is listed in
[provenance/manifest.tsv](provenance/manifest.tsv) with its source
repository, commit and path; see [PROVENANCE.md](PROVENANCE.md).

## License and attribution

LGPL-2.1-only; see [LICENSE](LICENSE). The package is derived from MUSS, a
fork of [PyMUST](https://github.com/creatis-ULTIM/PyMUST) by Damien Garcia and
Gabriel Bernardino.

## Citation

The manuscript describing this code is in preparation.
