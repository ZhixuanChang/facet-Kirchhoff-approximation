"""Qualification distinguishes complete evidence from numerical success."""
import pytest


def evidence():
    matrix = {f"T{i:02d}": dict(passed=True, skipped=0, gpu_required=True) for i in range(1, 15)}
    rows = [dict(case_id="case", mode="direct", precision=p, status="passed", passed=True)
            for p in ("mixed", "fp32_execution")]
    return matrix, rows


def test_qualification_refuses_missing_matrix_rows():
    from tools.layered_v2_cpp_validation.qualification import classify_qualification
    matrix, rows = evidence()
    del matrix["T12"]
    result = classify_qualification("digest", rows, matrix)
    assert not result.completed and result.missing_matrix_rows == ["T12"]


def test_mixed_failure_blocks_completion():
    from tools.layered_v2_cpp_validation.qualification import classify_qualification
    matrix, rows = evidence()
    rows[0].update(passed=False, status="unqualified")
    result = classify_qualification("digest", rows, matrix)
    assert not result.completed and not result.mixed_qualified


@pytest.mark.parametrize("change", [dict(skipped=1), dict(gpu_required=False), dict(passed=False)])
def test_skipped_gpu_is_not_qualification(change):
    from tools.layered_v2_cpp_validation.qualification import classify_qualification
    matrix, rows = evidence()
    matrix["T13"].update(change)
    assert not classify_qualification("digest", rows, matrix).completed


def test_fp32_numeric_failure_is_complete_but_unqualified():
    from tools.layered_v2_cpp_validation.qualification import classify_qualification
    matrix, rows = evidence()
    rows[1].update(passed=False, status="unqualified")
    result = classify_qualification("digest", rows, matrix)
    assert result.completed and result.mixed_qualified and result.fp32_unqualified_rows == 1
    rows[1]["status"] = "incomplete"
    assert not classify_qualification("digest", rows, matrix).completed


def test_empty_precision_evidence_is_incomplete():
    from tools.layered_v2_cpp_validation.qualification import classify_qualification
    matrix, rows = evidence()
    assert not classify_qualification("digest", [], matrix).completed
    assert not classify_qualification("digest", rows[:1], matrix).completed
