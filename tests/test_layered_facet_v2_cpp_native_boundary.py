"""The native path cannot call Python or Numba numerical reference routines."""
import importlib
import numpy as np
import pytest
from layered_v2_cpp_cases import make_case


@pytest.mark.parametrize("precision", ["mixed", "fp32_execution"])
@pytest.mark.parametrize("name,mode", [("small_layered_soft", "direct"),
                                      ("small_layered_rigid", "spreading"),
                                      ("small_streamed", "streamed")])
def test_python_numeric_fallback_is_unreachable(monkeypatch, precision, name, mode):
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
    case = make_case(name, mode=mode)
    names = {"trace_leg", "trace_boundary_leg", "segments_blocked_cpu", "segment_visibility", "patch_front",
             "surface_leg", "edge_leg", "surface_response", "surface_response_batched", "edge_response",
             "edge_coefficients", "fringe_edge", "ka_surface", "total_edge", "_table", "_deposit", "_response",
             "_surface_channel", "_edge_channel", "iter_spread_fmc"}
    def forbidden(*args, **kwargs):
        raise AssertionError("Python or Numba numerical fallback reached")
    patched = set()
    for suffix in ("_layered_facet_rays", "_layered_facet_v2_rays", "_facet_bvh",
                   "_layered_facet_v2_integral", "_layered_facet_v2_kernels", "_layered_facet_v2_spreading",
                   "_layered_facet_v2_plan", "_layered_facet_v2_streaming"):
        module = importlib.import_module("muss.sim."+suffix)
        for function in names.intersection(vars(module)):
            monkeypatch.setattr(module, function, forbidden)
            patched.add(function)
    assert {"trace_leg", "trace_boundary_leg", "surface_response", "edge_coefficients", "_deposit"} <= patched
    for function in ("fft", "ifft", "rfft", "irfft", "fftn", "ifftn", "rfftn", "irfftn"):
        monkeypatch.setattr(np.fft, function, forbidden)
    with prepare_layered_facet_v2_cuda_cpp(case.scene, case.record, case.policy, precision=precision) as plan:
        response = plan.response_block([800000., 1200000.], [1, 0])
        firings = list(plan.iter_fmc([1, 0], True, True, return_spectrum=True))
        assert np.all(np.isfinite(response)) and len(firings) == 2
        stats = plan.stats()
        counts = stats["native_stage_counts"]["float64" if precision == "mixed" else "float32"]
        stages = {"rays", "visibility", "surface", "edges", "accumulation", "fft"}
        if mode == "spreading":
            stages |= {"interpolation_table", "deposition"}
        assert all(counts[stage] > 0 for stage in stages)
        assert stats["probe_executions"] > 0
