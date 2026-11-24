"""Public/native plan ownership boundaries, separate from numerical parity."""
import importlib
from types import SimpleNamespace
import numpy as np
import pytest
from layered_v2_cpp_cases import make_case


def packet():
    from muss.sim._layered_facet_v2_cpp_inputs import snapshot_inputs
    case = make_case("small_streamed", mode="direct")
    return snapshot_inputs(case.scene, case.record, case.policy)


def native():
    from muss.sim.layered_facet_v2_cuda_cpp import _load_v2_native
    module = _load_v2_native()
    assert module.probe()["kernel_verified"]
    assert module.build_info()["test_hooks"]
    return module


def test_import_without_native_device_is_lazy(monkeypatch):
    from muss.sim import _sim_cpp_loader
    def forbidden():
        raise AssertionError("Import must not initialize CUDA")
    monkeypatch.setattr(_sim_cpp_loader, "load_native", forbidden)
    module = importlib.import_module("muss.sim.layered_facet_v2_cuda_cpp")
    importlib.reload(module)
    assert callable(module.prepare_layered_facet_v2_cuda_cpp)


def test_old_binary_has_clear_capability_error(monkeypatch):
    from muss.sim import _sim_cpp_loader
    monkeypatch.setattr(_sim_cpp_loader, "load_native", lambda: SimpleNamespace())
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
    case = make_case("small_streamed", mode="direct")
    with pytest.raises(RuntimeError, match="V2.*rebuild"):
        prepare_layered_facet_v2_cuda_cpp(case.scene, case.record, case.policy)


@pytest.mark.parametrize("layout", ["C", "F", "strided", "readonly"])
def test_snapshot_accepts_strides_and_owns_data(layout):
    from muss.sim.layered_facet_v2 import BoundaryScene, Ports
    from muss.sim._layered_facet_v2_cpp_inputs import snapshot_inputs
    case = make_case("small_streamed", mode="direct")
    centers = np.array(case.scene.ports.centers, order="F" if layout == "F" else "C")
    if layout == "strided":
        padded = np.zeros((2, 6))
        padded[:, ::2] = centers
        centers = padded[:, ::2]
    if layout == "readonly":
        centers.flags.writeable = False
    scene = BoundaryScene(case.scene.medium, Ports(centers, .0002, .0004), case.scene.targets, case.scene.paths)
    owned = snapshot_inputs(scene, case.record, case.policy)
    geometry = owned.native_geometry()
    expected = centers.copy()
    if centers.flags.writeable:
        centers[:] = 20.
    assert np.array_equal(geometry["port_centers"], expected)
    for name in ("layers", "port_centers", "aperture_points", "aperture_weights"):
        assert geometry[name].flags.c_contiguous and not geometry[name].flags.writeable
    assert geometry["schema"] == 1 and geometry["layers"].dtype == np.float64


def test_background_only_packet_has_no_targets():
    from muss.sim.layered_facet_v2 import BoundaryScene
    from muss.sim._layered_facet_v2_cpp_inputs import snapshot_inputs
    case = make_case("small_layered_soft", mode="direct")
    scene = BoundaryScene(case.scene.medium, case.scene.ports, (), (case.scene.paths[-1],))
    geometry = snapshot_inputs(scene, case.record, case.policy).native_geometry()
    assert geometry["targets"] == ()
    assert geometry["paths"].shape == (1, 3) and geometry["paths"][0, 1] == -1


@pytest.mark.parametrize("device,precision", [(True, "mixed"), (0.5, "mixed"), (-1, "mixed"), (0, "auto")])
def test_invalid_execution_controls_fail_before_loading_device(monkeypatch, device, precision):
    from muss.sim import _sim_cpp_loader
    monkeypatch.setattr(_sim_cpp_loader, "load_native", lambda: pytest.fail("Invalid controls reached device loader"))
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
    case = make_case("small_streamed", mode="direct")
    with pytest.raises((TypeError, ValueError)):
        prepare_layered_facet_v2_cuda_cpp(case.scene, case.record, case.policy, device=device, precision=precision)


def test_native_packet_rejects_overflow_before_allocation():
    data, module = packet(), native()
    before = dict(module.debug_resource_counts())
    controls = data.native_controls(precision="mixed", device=0)
    controls["transform_nfft"] = 2**62
    with pytest.raises((OverflowError, ValueError, MemoryError)):
        module.create_layered_v2_plan(data.native_geometry(), controls)
    assert dict(module.debug_resource_counts()) == before


@pytest.mark.parametrize("change", ["dtype", "index", "nonfinite", "schema"])
def test_native_packet_rejects_malformed_arrays(change):
    data, module = packet(), native()
    geometry = dict(data.native_geometry())
    if change == "dtype":
        geometry["layers"] = geometry["layers"].astype(np.float32)
    elif change == "index":
        geometry["paths"] = geometry["paths"].copy()
        geometry["paths"][0, 0] = 9999
    elif change == "nonfinite":
        geometry["layers"] = geometry["layers"].copy()
        geometry["layers"][0, 0] = np.nan
    else:
        geometry["schema"] = 2
    before = dict(module.debug_resource_counts())
    with pytest.raises((ValueError, TypeError)):
        module.create_layered_v2_plan(geometry, data.native_controls(precision="mixed", device=0))
    assert dict(module.debug_resource_counts()) == before


def test_close_releases_owned_resources():
    data, module = packet(), native()
    before = dict(module.debug_resource_counts())
    owner = module.create_layered_v2_plan(data.native_geometry(), data.native_controls(precision="mixed", device=0))
    assert owner.stats()["owned_host_bytes"] > 0
    assert owner.stats()["owned_device_bytes"] > 0
    owner.close()
    owner.close()
    assert owner.stats()["owned_host_bytes"] == owner.stats()["owned_device_bytes"] == 0
    assert dict(module.debug_resource_counts()) == before


def test_two_plan_context_ownership_is_independent():
    data, module = packet(), native()
    def within_foreign():
        a = module.create_layered_v2_plan(data.native_geometry(), data.native_controls(precision="mixed", device=0))
        b = module.create_layered_v2_plan(data.native_geometry(), data.native_controls(precision="mixed", device=0))
        a.close()
        assert b.stats()["owned_device_bytes"] > 0
        b.close()
    before = dict(module.debug_resource_counts())
    assert module.test_in_foreign_context(within_foreign)
    assert dict(module.debug_resource_counts()) == before


@pytest.mark.parametrize("attribute", ["layer", "material", "topology"])
def test_native_target_integer_must_not_wrap(attribute):
    data, module = packet(), native()
    geometry = data.native_geometry()
    geometry["targets"][0][attribute] = 2**32
    before = dict(module.debug_resource_counts())
    with pytest.raises((ValueError, OverflowError)):
        module.create_layered_v2_plan(geometry, data.native_controls(precision="mixed", device=0))
    assert dict(module.debug_resource_counts()) == before


def test_creation_failure_releases_partial_uploads():
    data, module = packet(), native()
    before = dict(module.debug_resource_counts())
    controls = data.native_controls(precision="mixed", device=0)
    owner = module.create_layered_v2_plan(data.native_geometry(), controls)
    controls["workspace_bytes"] = owner.stats()["owned_host_bytes"] + 250
    owner.close()
    with pytest.raises(MemoryError):
        module.create_layered_v2_plan(data.native_geometry(), controls)
    assert dict(module.debug_resource_counts()) == before


def test_native_accepts_layered_background_only():
    from muss.sim.layered_facet_v2 import BoundaryScene
    from muss.sim._layered_facet_v2_cpp_inputs import snapshot_inputs
    case = make_case("small_layered_soft", mode="direct")
    scene = BoundaryScene(case.scene.medium, case.scene.ports, (), (case.scene.paths[-1],))
    data, module = snapshot_inputs(scene, case.record, case.policy), native()
    owner = module.create_layered_v2_plan(data.native_geometry(), data.native_controls(precision="mixed", device=0))
    owner.close()


def test_very_large_finite_budget_is_clamped_before_conversion():
    from dataclasses import replace
    from muss.sim._layered_facet_v2_cpp_inputs import snapshot_inputs
    case = make_case("small_streamed", mode="direct")
    data = snapshot_inputs(case.scene, case.record, replace(case.policy, workspace_mb=1e308))
    assert data.native_controls(precision="mixed", device=0)["workspace_bytes"] == np.iinfo(np.intp).max
