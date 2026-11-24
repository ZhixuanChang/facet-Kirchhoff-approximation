"""Independent acceptance rules for native V2, before any CUDA implementation."""
import json
from dataclasses import replace
import numpy as np
import pytest


def metric(*args, **kwargs):
    from tools.layered_v2_cpp_validation.metrics import compare_group
    return compare_group(*args, **kwargs)


@pytest.mark.parametrize("factor", [1.001, np.exp(0.001j)])
def test_metric_rejects_wrong_gain_and_phase(factor):
    reference = np.array([1 + 2j, -3 + 4j, 0.25j])
    result = metric(reference * factor, reference, tolerance=1e-6)
    assert not result.passed
    assert result.normalized_max > 1e-4 and result.relative_l2 > 1e-4


def test_metric_checks_each_channel():
    reference = np.array([[1000., 2000.], [1e-6, 2e-6]])
    actual = reference.copy()
    actual[1] *= 2
    result = metric(actual, reference, tolerance=1e-6)
    assert not result.passed
    assert result.relative_l2 == pytest.approx(1.)
    assert result.worst_index[0] == 1


def test_quantization_floor_counts_only_subnormal_components():
    reference = np.r_[2.**-126, np.full(999999, 2.**-150)]
    result = metric(reference.astype(np.float32), reference, tolerance=1e-6)
    assert result.passed and result.representation_limited
    assert result.relative_l2 == pytest.approx(5.960461486718182e-5)
    damaged = reference.astype(np.float32)
    damaged[0] *= 1.01
    assert not metric(damaged, reference, tolerance=1e-6).passed


def test_complex_quantization_and_negative_subnormal_values():
    reference = np.array([complex(2.**-150, -2.**-150)])
    result = metric(reference.astype(np.complex64), reference, tolerance=1e-6)
    assert result.passed and result.representation_limited
    assert result.relative_l2 == pytest.approx(1.)
    assert not metric(np.array([1e-40j]), reference, tolerance=1e-6).passed


@pytest.mark.parametrize("actual", [2.**-149, 1., np.inf])
def test_subnormal_classification_is_fixed_by_reference(actual):
    assert metric([actual], [2.**-149], tolerance=1e-6).representation_limited


def test_structural_zero_is_exact():
    reference = np.array([0., 1.])
    actual = np.array([2.**-149, 1.], dtype=np.float32)
    result = metric(actual, reference, tolerance=1e-6, structural_zero=[True, False])
    assert not result.passed
    assert metric(reference, reference, tolerance=1e-6,
                  structural_zero=[True, False]).passed


def test_declared_cancellation_scale_does_not_change_reported_relative_error():
    reference = np.array([1e-16 + 0j, 0j])
    actual = np.array([2e-16 + 0j, 0j])
    assert not metric(actual, reference, tolerance=1e-6).passed
    result = metric(actual, reference, tolerance=1e-6,
                    absolute_scales=(1., np.sqrt(2.)))
    assert result.passed and result.relative_l2 == pytest.approx(1.)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_output_never_passes(bad):
    assert not metric(np.array([bad]), np.array([1.]), tolerance=1e-6).passed


def test_metric_rejects_invalid_reference_shape_or_scales():
    with pytest.raises(ValueError):
        metric([1.], [1., 2.], tolerance=1e-6)
    with pytest.raises(ValueError):
        metric([1.], [np.nan], tolerance=1e-6)
    with pytest.raises(ValueError):
        metric([1.], [1.], tolerance=1e-6, absolute_scales=(-1., 1.))
    with pytest.raises(ValueError):
        metric([1.], [1.], tolerance=1e-6, structural_zero=[True])


@pytest.mark.parametrize("scale", [1e-200, 1., 1e200])
def test_norm_calculation_does_not_square_out_of_range(scale):
    reference = np.array([scale, -scale])
    result = metric(reference * (1 + 2e-7), reference, tolerance=1e-6)
    assert result.passed
    assert result.relative_l2 == pytest.approx(2e-7, rel=1e-8)


@pytest.mark.parametrize("case_id,ports,faces,active", [
    ("small_layered_soft", 2, 2, 252),
    ("small_layered_rigid", 2, 2, 252),
    ("small_streamed", 2, 2, 155),
    ("sphere_80", 16, 80, 155),
    ("sphere_500", 16, 500, 155),
    ("screen_64", 64, 2, 310),
    ("screen_128", 128, 2, 310),
])
def test_frozen_cases_cover_complete_acquisition(case_id, ports, faces, active):
    from tools.layered_v2_cpp_validation.cases import make_case
    case = make_case(case_id, mode="direct")
    assert len(case.scene.ports.centers) == ports
    assert len(case.scene.targets[0].triangles) == faces
    assert case.tx_indices == tuple(range(ports))
    pulse = replace(case.record, nfft=case.record.nfft * case.policy.frequency_oversample).pulse_spectrum()
    assert np.count_nonzero(abs(pulse) >= case.policy.spectral_threshold) == active
    assert not case.query_frequencies.flags.writeable


def test_pole_controls_and_closed_body_have_independent_expectations():
    from tools.layered_v2_cpp_validation.cases import make_case, pole_controls
    from muss.sim.layered_facet_v2 import compile_boundary
    from muss.sim._layered_facet_v2_kernels import fringe_edge
    for material in ("soft", "rigid"):
        case = make_case("box_" + material, mode="direct")
        boundary = compile_boundary(case.scene.targets[0])
        assert len(boundary.edges.ends) == 12
        for control in pole_controls(material):
            assert fringe_edge(**control) == pytest.approx(-1., abs=9e-6)


def test_case_modes_do_not_silently_weaken_the_model():
    from tools.layered_v2_cpp_validation.cases import make_case
    with pytest.raises(ValueError):
        make_case("small_layered_soft", mode="streamed")
    with pytest.raises(ValueError):
        make_case("unknown", mode="direct")
    a = make_case("small_streamed", mode="direct")
    b = make_case("small_streamed", mode="streamed")
    assert a.policy.temporal_spreading_order == b.policy.temporal_spreading_order == 0
    assert b.policy.integration_chunk_size == 64
    assert a.scene.path_ids == b.scene.path_ids
    assert np.array_equal(a.scene.targets[0].triangles, b.scene.targets[0].triangles)


def test_manifest_is_complete_immutable_and_detects_changed_inputs(tmp_path):
    from tools.layered_v2_cpp_validation.cases import make_case
    from tools.layered_v2_cpp_validation.manifest import freeze_manifest, case_descriptor
    case = make_case("small_layered_soft", mode="direct")
    output = tmp_path / "manifest.json"
    digest = freeze_manifest([case], output)
    record = json.loads(output.read_text(encoding="utf-8"))
    assert record["manifest_sha256"] == digest
    assert record["cases"][0]["expected_tx"] == [0, 1]
    assert len(record["cases"][0]["active_bins"]) == 252
    assert record["cases"][0]["record_samples"] == 2048
    assert set(record["coverage"]) == {f"T{i:02d}" for i in range(1, 15)}
    assert set(record["coverage"].values()) == {"pending"}
    assert record["oracle"]["baseline_revision"] == "ef353fb3281136ec122c3c14b3d4d7d01910f2a4"
    assert record["oracle"]["source_sha256"]
    assert record["oracle"]["git_blobs"]
    for name in ("_facet_bvh.py", "facetgeom.py"):
        assert "src/muss/sim/" + name in record["oracle"]["git_blobs"]
        assert "src/muss/sim/" + name in record["oracle"]["source_sha256"]
    assert record["python"]["dependencies"]["numpy"] == np.__version__
    assert set(record["outputs"]) == {"rf", "all"}
    assert record["thread_configuration"]["NUMBA_NUM_THREADS"] == "1"
    control = record["controls"]["cancellation"]
    terms = np.array(control["independent_terms"])
    assert np.array_equal(np.sum(terms, axis=0), control["reference"])
    assert control["absolute_scales"][0] >= np.max(np.sum(abs(terms), axis=0))
    assert control["absolute_scales"][1] >= np.linalg.norm(np.sum(abs(terms), axis=0))
    with pytest.raises(FileExistsError):
        freeze_manifest([case], output)
    changed = replace(case, record=replace(case.record, fs=24e6))
    assert case_descriptor(changed)["input_sha256"] != case_descriptor(case)["input_sha256"]
