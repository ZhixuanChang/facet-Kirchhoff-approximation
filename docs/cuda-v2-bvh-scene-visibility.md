# CUDA V2 BVH and scene visibility

This interface extends the existing reciprocal rigid surface operator S
with geometric occlusion. It does not introduce repeated target scattering
or qualify the physical approximation against a full-wave solver.

## Build and install

Use this checkout's `.venv`, CUDA 11.5, MSVC 14.29, Release and SM86 on the
validated Windows GPU. Reinstall an editable environment if it points to
another checkout.

```powershell
uv pip install --python .venv/Scripts/python.exe --no-deps --no-build-isolation --offline -e .
.venv/Scripts/python.exe tools/build_cuda_cpp.py --toolkit "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v11.5" --msvc-toolset 14.29 --arch 86 --config Release --test-hooks
```

Validation builds enable private query/failure controls. Production builds
may omit `--test-hooks`; normal controls remain public. The build manifest
records native source hashes, compiler identity and the exact extension
hash. Localized MSVC dependency-prefix bytes are substituted after CMake
generates ASCII Ninja rules, preserving header tracking without invalid
UTF-8 generator input.

## Public interface

Both `prepare_layered_facet_v2_cuda_cpp` and the matching workspace
estimator gain these keyword-only controls:

| Keyword | Default | Supported values |
| --- | --- | --- |
| `visibility_algorithm` | `"auto"` | `"auto"`, `"brute_force"`, `"bvh"` |
| `occlusion_scope` | `"target"` | `"target"`, `"scene"` |
| `mechanisms` | `None` | Existing complete execution, or `("surface",)` |
| `visibility_diagnostics` | `False` | Enable box/triangle test counts |

```python
from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp

with prepare_layered_facet_v2_cuda_cpp(
    scene, record, policy, visibility_algorithm="bvh", occlusion_scope="scene",
    mechanisms=("surface",), visibility_diagnostics=True,
) as plan:
    labels = tuple(plan.metadata["mechanism_labels"])
    response = plan.response_block(frequencies, tx_indices)
    surface = response[labels.index("surface")]
    statistics = plan.stats()
```

Existing frequency/TX block limits apply. Surface-only response has shape
`(1, paths, tx, rx, frequencies)` and matching labels. Per-mechanism FMC RF
has shape `(1, paths, rx, samples)` per firing. Public arrays retain owned
C-order complex64/float32 storage and a float64 time axis. Defaults retain
the existing three-mechanism layout. Surface selection skips edge
refinement/probes, edge response and structural background response;
it is execution selection, rather than post-computation slicing.

`auto,target` preserves the streamed convex shortcut and existing cached/
screen behavior. `auto,scene` uses BVH even for one body. Forced modes
bypass the convex shortcut. Target scope still respects the existing
`policy.visibility=False`, reporting a disabled actual algorithm.

## Scene domain and physical convention

Scene requires explicit surface selection, visibility enabled, a homogeneous
medium without interfaces, direct single-scatter paths and separated rigid
`closed_convex` bodies. Every scene target obstructs legs, including targets
without selected scattering paths. Individual IDs, normals, triangulations,
end caps and feature provenance remain attached to their bodies.

Screens, soft bodies, reflected/layered routes, unsupported mechanisms,
nested/contacting/intersecting bodies and aperture/body contact are rejected
with reasons. Full finite aperture rectangles are clipped against convex
halfspaces; checking centers/corners/quadrature samples alone is insufficient.
Overlapping AABBs do not imply intersecting bodies. The ambiguous contact
band is

$$
\delta_c=256\epsilon_{64}\max(\text{coordinate magnitude},\text{body extent},10^{-8}).
$$

Each aperture/surface node uses separate TX and RX masks:

$$
q_S=\frac{\chi_tu_t\,\partial_nv_r+\chi_rv_r\,\partial_nu_t}{\rho_0}.
$$

Raw fields and normal derivatives keep their definitions. Blocking TX alone
leaves the second term, blocking RX alone leaves the first, and blocking
both gives zero. Masks precede coherent aperture reduction and are not
multiplied together. This is one target-scattering event with per-leg
geometry occlusion, without repeated scattering or scene fringe semantics.

## Intersection and tree rules

Forced modes share a leaf predicate with barycentric tolerance
$b=\max(10^{-10},8\epsilon_T)$ and endpoint exclusion
$\eta=\max(10^{-9},8\epsilon_T)$, accepting $\eta<t<1-\eta$.
Inherited squared-length and determinant cutoffs are $10^{-30}$. FP32
retains its terminal-plane roundoff exclusion.

CPU construction bounds vertices cast to execution precision. For each
coordinate the leaf-consistency primitive margin is

$$
\delta_{p,j}=4b(|b_j-a_j|+|c_j-a_j|)
 +32\epsilon_T\max(|a_j|,|b_j|,|c_j|).
$$

The leaf guard also uses $\delta_{r,j}=64\epsilon_T(|s_j|+|d_j|)$,
where $d=e-s$. Stored BVH bounds use twice the primitive margin and round
outward in double; query boxes use twice the ray margin. The shared leaf
predicate checks its reconstructed point within its expanded bounds,
rejecting inconsistent grazing candidates while permitting reconstruction
roundoff. Slabs execute in the selected precision with outward conversion
of stored constants and directed subtraction/division. Zero directions
are handled explicitly; FP32 queries have no FP64 arithmetic.

The deterministic CPU median tree has four-triangle maximum leaf capacity.
CUDA BVH any-hit traversal uses a 64-entry stack. Exhaustion repeats the query
through brute force and increments a fallback counter. CUDA/allocation/
propagation errors raise instead of returning a partial result. Fixed-mesh
brute force controls traversal; independent smooth-cylinder controls check
the separate analytic geometry, away from mesh/smooth boundary differences.

## Lifecycle, observation and reproduction

Plans own immutable snapshots and reuse the tree across frequency/TX/RX
blocks and responses. Geometry, pose, occluder set, scope, algorithm,
mechanisms, propagation/acquisition settings or precision changes require a
new plan and identity. There is no global tree cache. Cache hits distinguish
reused masks from new queries. Close is idempotent; failures release partial
resources; the existing non-reentrancy and output ownership rules apply.

Tree metadata/build scratch, nodes/indices, upload overlap and counters
enter the combined workspace budget. Traversal reserves CUDA's measured
compiled local bytes per thread, at least the explicit stack for BVH, times a
conservative launched-thread bound. This reservation is separate from
explicit device allocations and does not claim to measure total GPU usage.
Scene polygon-validation scratch is preflighted before geometry work,
including unselected bodies, and its conservative peak enters snapshot
and preparation accounting.
Brute-force and BVH kernels are separate compile-time variants, so default
and forced brute-force calls do not reserve an unused BVH stack.

`stats()` provides `visibility` (requested/resolved modes, scope, actual
query/convex/cache counts, blocked/fallback counts, optional box/triangle
counts, tree nodes/depth/bytes, traversal reservation, build/upload and
visibility/RF times), `workload` (all/selected IDs, faces and nodes),
`execution_identity`, and complete-call `timings`.

Visibility timing synchronizes the owning stream before launch and after
counter download, including observation cost. It is nested within complete
calls. Preparation visibility can be zero where preparation probes only
rays/support. Counts accumulate executed/reused work, not unique physical
rays. Native RF timing includes transforms, conversion and downloads;
FMC host timing excludes caller pauses between iterator results.

```powershell
.venv/Scripts/python.exe examples/ex_layered_facet_v2_bvh.py
.venv/Scripts/python.exe -m tools.layered_v2_cpp_validation.bvh_acceptance
```

The example switches all algorithms/scopes on single and offset cylinders.
The acceptance tool runs mandatory GPU tests and twelve bounded complete
acquisitions, archiving full inputs/outputs, test XML/logs, actual extension,
build manifest, source/device identity and SHA256 file manifest. It checks
source/build stability after execution. Outputs live in ignored
`examples/results/`; use a fresh output directory for each run.

The helper forms $H_{sc}=\sum_{p,t}w_tH_{p,t}$ for complex coherent TX
weights, retaining phase without fitted gains. RF inverse-transforms
$\overline{H_{sc}}P$ on the full real-FFT grid, then crops the requested
record. Global/per-channel relative L2 differences must be at most $10^{-6}$;
zero reference requires zero difference, and absolute errors are recorded.

Complete timing ends with owned H_sc and signed D_sc, excluding imports,
saving, stats and close. Reuse response cost is separate. Memory samples
come from a separate identical acquisition: Windows process RSS (POSIX
lifetime-peak fallback) and global device-used memory at named phases.
Sampled maxima do not establish an unsampled within-call peak. Managed
workspace accounting is separate. These are development observations,
without a speedup threshold or a formal paper-scale timing claim.
