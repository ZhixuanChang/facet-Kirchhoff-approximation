"""Collection policy for optional V2 research tests; sealed sources stay intact."""

CERTIFICATION_MODULES = {
    "test_layered_facet_v2_accuracy_candidate.py",
    "test_layered_facet_v2_accuracy_candidate_bounds.py",
    "test_layered_facet_v2_accuracy_candidate_orchestration.py",
    "test_layered_facet_v2_accuracy_candidate_streaming.py",
    "test_layered_facet_v2_accuracy_family.py",
    "test_layered_facet_v2_accuracy_focused.py",
    "test_layered_facet_v2_accuracy_pilot_ledger.py",
    "test_layered_facet_v2_accuracy_pilot_validation.py",
    "test_layered_facet_v2_accuracy_pilots.py",
    "test_layered_facet_v2_accuracy_single_tx.py",
    "test_layered_facet_v2_certificate_validation.py",
    "test_layered_facet_v2_certification.py",
    "test_layered_facet_v2_certified_implementation.py",
    "test_layered_facet_v2_certified_quadrature.py",
    "test_layered_facet_v2_continuous_batches.py",
    "test_layered_facet_v2_continuous_cylinder.py",
    "test_layered_facet_v2_cylinder_geometry.py",
    "test_layered_facet_v2_field_batches.py",
    "test_layered_facet_v2_field_certification.py",
    "test_layered_facet_v2_phase_contour.py",
}
FLINT_VERSION = "0.9.0"


def require_flint():
    """Skip an absent package, but never hide a broken installed package."""
    import importlib
    import importlib.util
    import pytest

    try:
        spec = importlib.util.find_spec("flint")
    except ModuleNotFoundError as exc:
        if exc.name != "flint":
            raise
        spec = None
    if spec is None:
        pytest.skip("Install the certification extra: uv sync --locked --extra certification",
                    allow_module_level=True)
    # Import outside importorskip so missing internal modules and DLL failures
    # remain collection errors. The subsequent call only checks the version.
    importlib.import_module("flint")
    return pytest.importorskip("flint", minversion=FLINT_VERSION,
                              exc_type=ModuleNotFoundError)

# Platform and historical-environment requirements are separate. Most interval
# arithmetic and protocol tests remain portable with the optional dependency.
import os

WINDOWS = os.name == "nt"
WINDOWS_MODULES = {
    "test_layered_facet_v2_accuracy_candidate_resources.py",
    "test_layered_facet_v2_accuracy_candidate_orchestration.py",
}
WINDOWS_TESTS = {
    ("accuracy_pilots", "test_windows_peak_counter_includes_current_usage"),
    ("accuracy_pilots", "test_guard_stops_only_its_owned_producer_on_timeout"),
}
FROZEN_MODULES = {"accuracy_candidate", "accuracy_candidate_bounds"}
FROZEN_FIXTURES = {
    "accuracy_candidate_orchestration": {"case"},
    "accuracy_pilots": {"case"},
    "certification": {"frozen_case"},
    "continuous_cylinder": {"continuous_row"},
}
FROZEN_TESTS = {
    "hard_box": {"test_followup_honors_parent_stop_before_solver"},
    "accuracy_family": {
        "test_n64_half_step_reconstructs_baseline",
        "test_coplanar_diagonal_not_physical_edge",
        "test_rotated_case_rejects_unproved_mirror",
        "test_case_identity_includes_n_rotation_and_stored_mesh",
        "test_n_specific_remainders_and_end_bounds",
        "test_continuous_reference_object_mismatch_rejects",
        "test_continuous_frequency_mismatch_rejects",
        "test_foreign_finite_ball_and_checkpoint_reject",
        "test_reference_uses_its_own_mirror_for_quarter_step",
        "test_ideal_geometry_admission_records_stress_pairs",
        "test_transitive_endpoint_and_evidence_helpers_are_bound",
        "test_loaded_source_origin_rejects_foreign_checkout",
    },
    "accuracy_candidate_streaming": {
        "test_streaming_and_verify_release_previous_proofs",
        "test_new_complete_output_receipt_required",
        "test_saved_partial_pilot_cannot_become_full_output",
        "test_final_sweep_rechecks_all_consumed_reference_evidence",
        "test_fold_records_real_continuous_and_norm_evidence",
    },
    "accuracy_focused": {"test_focused_scope_preserves_full_plan"},
    "accuracy_single_tx": {"test_reference_copy_binding_must_match_original_checkpoint"},
    "certified_implementation": {
        "test_actual_output_in_certificate", "test_source_or_output_hash_change_rejects",
        "test_inherited_quadrature_is_verified_before_promotion",
        "test_environment_identity_cannot_be_forged",
    },
    "certificate_validation": {
        "test_budget_objects_must_chain", "test_aggregate_and_decomposed_are_exclusive",
        "test_unresolved_prevents_total_pass", "test_coverage_requires_all_7936_entries",
        "test_missing_end_bound_blocks_infinite_certificate", "test_undischarged_geometry_blocks_total",
        "test_aggregate_with_geometry_addend_rejects", "test_aggregate_stored_endpoint_rejects",
        "test_changed_channel_evidence_rejects", "test_valid_envelope_does_not_claim_accuracy",
    },
    "certified_quadrature": {"test_pending_geometry_makes_quadrature_conditional"},
    "field_certification": {
        "test_partial_field_cannot_report_an_implementation_bound",
        "test_input_drift_during_last_channel_is_rejected",
        "test_pilot_summary_rejects_altered_evidence",
        "test_summary_rejects_consumed_input_drift",
    },
    "field_batches": {"test_missing_batch_never_qualifies",
                      "test_real_component_row_rejects_nonfinite_or_missing_component"},
    "continuous_batches": {
        "test_missing_continuous_receipts_never_certify",
        "test_manifest_validation_does_not_adopt_later_certificate_bytes",
        "test_prerequisite_member_change_after_context_is_rejected",
    },
    "continuous_cylinder": {
        "test_zero_budget_retains_unqualified_checkpoint",
        "test_consumed_file_change_is_rejected",
        "test_final_identity_check_over_budget_cannot_promote",
    },
}


def test_requirements(filename, name, fixtures):
    stem = filename.removeprefix("test_layered_facet_v2_").removesuffix(".py")
    windows = filename in WINDOWS_MODULES or (stem, name) in WINDOWS_TESTS
    frozen = (stem in FROZEN_MODULES or name in FROZEN_TESTS.get(stem, ())
              or bool(set(fixtures) & FROZEN_FIXTURES.get(stem, set())))
    return windows, frozen


def validate_frozen_environment(root):
    """Validate the original identities; do not convert mismatches into skips."""
    import importlib
    import sys
    import subprocess
    from fractions import Fraction
    import pytest

    try:
        if not WINDOWS:
            raise ValueError("The historical certification environment requires Windows")
        require_flint()
        bundle = root / "docs/report/layered-facet-v2-accuracy-optimization-20261028"
        sys.path.insert(0, str(bundle))
        family = importlib.import_module("case_family")
        # Every explicit session must recheck identities, including pytest.main
        # reentry in a process whose previous session populated both caches.
        family.cached_case.cache_clear()
        family.baseline.cache_clear()
        family.make_case(128, Fraction(1, 2))
        audit = bundle / "stage3-review/final-archive/check_archive.py"
        checked = subprocess.run([sys.executable, "-B", str(audit), "--index"],
            cwd=root, capture_output=True, text=True, timeout=60,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if checked.returncode:
            raise ValueError("Sealed archive/source audit failed: " + checked.stderr[-2000:])
    except (ImportError, ValueError, OSError, subprocess.SubprocessError, pytest.skip.Exception) as exc:
        raise pytest.UsageError("Frozen certification preflight failed: " + str(exc)) from exc
