# Reciprocal S mesh and BVH campaign

This README describes the archived campaign. Links into the manuscript repository's `docs/` tree and paths under `data/` refer to material that is not part of this repository.
Use fresh output directories: acquisition writers refuse to overwrite runs.
All binary outputs belong under ignored `data/evidence/`; commit scripts,
compact provenance and manuscript text. Preserve failed and interrupted runs.

## Environment

Local native calculations use this repository's `.venv/Scripts/python.exe` with
its editable install and the native extension built by `tools/build_cuda_cpp.py`
(see the top-level README). Set `PYTHONPATH` to this repository's `scripts`
directory and `PYTHONDONTWRITEBYTECODE=1`, and pass the repository root as
`--muss-root` and `--legacy-root`. Run one CUDA job at a time. The formal
sequence uses `OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=1`. In a restricted
diagnostic shell, direct `NUMBA_CACHE_DIR` to writable workspace scratch before
importing the package.

The CPU references can also run on another host with the same Python
environment. Copy `scripts/` and `tools/` together with the frozen inputs, and
record host and package identities and verify returned file counts and hashes
before accepting remote outputs.

## Reproduction order

1. Run the delivered `tools.layered_v2_cpp_validation.bvh_acceptance` in the
   muss environment, writing a new paper evidence directory. Compare the
   binary, build manifest, native sources and runtime sources to the handoff.
2. `prepare` freezes the canonical 32-port contracts and twenty meshes from
   `tools.facet_v2_ka_mesh` and `tools.facet_v2_ka_convergence` in the legacy
   checkout. `prepare_scene` freezes the two-port cylinder scene contracts.
   Scene hull G5 uses `refined_mesh('cylinder', 'hull', 5)` with the same
   default seed 11, original cylinder radius one and length four; scale only
   when constructing a physical target. The extra mesh's audit and generator
   hash are in `scene-extra-inputs-01/mesh.json`.
3. Run `reference_job` with `harmonic` and `cap`, at orders 16, 24 and 32.
   Run `farfield` for plane, sphere and cylinder. These processes import no
   production scattering or visibility solver. Reused original-cylinder
   arrays are validated by `summarize`, including the full S contraction and
   exact signed-RF synthesis convention.
4. Run `native` for each canonical mesh and the selected quadrature ladder.
   Use `auto`/`target` for this isolated-convex numerical study. The complete
   matrix is computed before coherent TX reduction. The script's recorded
   elapsed times are accuracy diagnostics, not the BVH performance sample.
5. Run `scene_reference`, with and without `--cross`, at orders 12, 20 and
   32 for both scene contracts. Its reference is limited to the aligned,
   equal-span, disjoint cylinders and interior axial aperture positions in
   `prepare_scene`; it rejects incompatible input geometry.
6. Run `scene_native` with hull G3/G4/G5, orders 8, 12 and 16, and the
   appropriate `target` or `scene` scope. `prepare_formal` requires original
   S accuracy, two successive refinement gates, and a direct q8-to-q16
   check before selecting q8 for timing.
7. `formal_pipeline` waits for the frozen accuracy request list to finish,
   then runs exhaustive same-grid masks, diagnostic counters, separate
   memory samples, and 45 independently launched timing processes. It
   checks forced-mode H/RF equality, the single-convex auto control, and
   bitwise reuse. Do not start another GPU workload during this sequence.
8. `summarize` recomputes reference, mesh and scene decisions from raw
   arrays. `performance_summary` reads only the completed formal archive.
   `figures` regenerates plots and compact source tables. Build and render
   the manuscript according to `docs/APL-MANUSCRIPT-GUIDE.md`.

`facet_integral` supplied independent NumPy evaluations for the two strip
inputs rejected by the original geometry validator. The isolated repair
campaign now supplies native CUDA outputs at q16/24/32/40 and checks them
against those independent results; old failures retain their original runtime
identity. `context_figures` plots the actual mesh layouts and full scene RF.

The original `summarize` output remains the immutable campaign summary. Use
`rerun_summary --root data/evidence/s-bvh-geometry-fix-2026-11-16-01 --old-root data/evidence/s-bvh-2026-11-16 --report <fresh-report.json> --current <fresh-current.json>` to verify the repaired acquisitions and
generate the combined accuracy view. Writers require fresh output paths.
The current figure uses `data/provenance/s-bvh-accuracy-current.json`; replay
it with `python -c "from pathlib import Path; from s_bvh_campaign.figures import finite_figure; finite_figure(Path('data/provenance/s-bvh-accuracy-current.json'))"`
with `PYTHONPATH=scripts`. `figures --root ...` uses the current qualified
sphere and cylinder results together with the ovoid study below.
`--accuracy data/provenance/s-bvh-accuracy.json` selects the original
sphere and cylinder records. To reproduce the historical two-panel layout,
use its frozen plotting source. See the [rerun report](../../docs/revisions/2026-11-16-geometry-fix-rerun-results.md).

Run each module with `--help` for its concrete arguments. A batch request
contains `module`, an argument array and a log path; `batch` launches one
fresh child process at a time and stops at the first failed process.
New request files may omit already completed runs after verifying their
manifests. Input rejections are explicit outcomes, not missing zero errors;
see the [geometry-loader reproduction](../../docs/revisions/2026-11-16-cuda-geometry-loader-rejection.md).

## Acceptance and timing semantics

Reference and fixed-geometry quadrature require two successive changes
below 0.1%, with independent reference controls. Numerical H and signed D
must each satisfy 1% overall and 2% per channel. A lower tested quadrature
may be selected only when its original-S accuracy passes and its direct
difference from the qualified higher-order result is below 0.1%.
Brute-force/BVH outputs use the tighter relative threshold 1e-6 and exact
masks. Zero reference channels are checked explicitly.

The measured complete call begins at native plan preparation and ends with
owned H and signed RF. Native response calculation, Python coherent source
reduction and NumPy inverse FFT are included. Imports, input loading and
descriptor construction, saving and closing are excluded. Each timing
process also repeats the full response/RF calculation on the same plan.
Report three raw values, median and observed range; these are not confidence
intervals. Report paired speedups, actual dispatch and non-speedups.

Counters are collected with diagnostics enabled in separate acquisitions.
Managed owned host/device bytes, combined workspace peak, sampled process
RSS and sampled device-wide usage have different scopes. Preserve those
labels; device-wide usage includes other allocations and is not plan-owned
memory. No BEM-versus-KA acceleration is measured by this campaign.

## Archived execution

The additional ovoid data use the same canonical observation directions
and 32-port acquisition. The two mapped mesh families, original-surface
reference checks, native quadrature ladders, source records and replay
commands are described in the [three-shape results](../../docs/revisions/2026-11-22-ovoid-mesh-results.md).
The current mesh plots also read `ovoid-canonical-2026-11-22/far-01/result.json`
under the local evidence directory and `data/provenance/ovoid-finite.json`.

The completed local campaign is indexed by
`data/provenance/s-bvh-archive.json`. Its ignored `reproducibility-01` directory
preserves campaign/reference scripts, the accepted native/runtime sources and
binary, the seven reused cylinder arrays, requests/logs, and rendered outputs.
`copy-identities.json` distinguishes acquisition-matched files from other copied
dependencies. Restore the reused arrays to the historical paths expected by
`summarize` when reproducing in another checkout; keep legacy reference imports
separate from the accepted production environment. The archived remote request
and log ZIP has its own member-level count/hash audit. These records describe
local storage; no cloud synchronization or public deposition is implied.
