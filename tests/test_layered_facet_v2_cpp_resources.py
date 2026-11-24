"""Failure recovery, owned contexts and paused iterator lifetime."""
from dataclasses import replace
import gc
import threading
import numpy as np
import pytest
from layered_v2_cpp_cases import make_case


def native():
    from muss.sim.layered_facet_v2_cuda_cpp import _load_v2_native
    return _load_v2_native()


def prepare(case, **kwargs):
    from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp
    return prepare_layered_facet_v2_cuda_cpp(case.scene, case.record, case.policy, **kwargs)


@pytest.mark.parametrize("stage", ["context", "upload", "probe", "execute", "fft", "return"])
@pytest.mark.parametrize("mode", ["direct", "spreading"])
def test_failures_release_context_stream_fft_and_buffers(stage, mode):
    module = native()
    before = module._v2_test_resource_counts()
    case = make_case("small_layered_soft", mode=mode)
    plan = None
    try:
        if stage in ("execute", "fft", "return"):
            plan = prepare(case)
        module._v2_test_set_failure(stage)
        with pytest.raises(RuntimeError, match="injected V2") as caught:
            if plan is None:
                prepare(case)
            else:
                list(plan.iter_fmc([0, 1], True, True, return_spectrum=True))
        assert caught.value is not None
        module._v2_test_set_failure(None)
        if plan is not None:
            assert len(list(plan.iter_fmc([0, 1]))) == 2
            plan.close()
        assert module._v2_test_resource_counts() == before
    finally:
        module._v2_test_set_failure(None)
        if plan is not None:
            plan.close()


def test_native_allocation_oom_never_enters_budget_retry(monkeypatch):
    from muss.sim._layered_facet_v2_cpp_prepare import PreparedGeometry
    module = native()
    before = module._v2_test_resource_counts()
    case = make_case("small_layered_soft", mode="spreading")
    with prepare(case) as plan:
        def forbidden(*args):
            raise AssertionError("Actual OOM must not use the declared-budget retry")
        monkeypatch.setattr(PreparedGeometry, "drop_node_cache", forbidden)
        module._v2_test_set_allocation_failure(1)
        with pytest.raises(MemoryError, match="injected V2"):
            next(plan.iter_fmc([0, 1], True, True, return_spectrum=True))
        assert len(list(plan.iter_fmc([0, 1]))) == 2
    assert module._v2_test_resource_counts() == before


def test_abandoned_iterator_and_close_preserve_owned_outputs():
    module = native()
    before = module._v2_test_resource_counts()
    case = make_case("small_layered_rigid", mode="spreading")
    case = replace(case, policy=replace(case.policy, tx_block=1))
    plan = prepare(case)
    iterator = plan.iter_fmc([0, 1], True, True, return_spectrum=True)
    first = next(iterator)
    saved = first.rf.copy()
    plan.close()
    with pytest.raises(RuntimeError, match="closed"):
        next(iterator)
    assert np.array_equal(first.rf, saved)
    assert module._v2_test_resource_counts() == before
    plan = prepare(case)
    iterator = plan.iter_fmc([0, 1])
    next(iterator)
    del iterator
    gc.collect()
    assert plan.response_block([800000.], [1]).shape == (3, 4, 1, 2, 1)
    plan.close()
    assert module._v2_test_resource_counts() == before


@pytest.mark.parametrize("precision", ["mixed", "fp32_execution"])
def test_response_between_firings_and_three_bitwise_repeats(precision):
    case = make_case("small_layered_rigid", mode="spreading")
    case = replace(case, policy=replace(case.policy, tx_block=1))
    with prepare(case, precision=precision) as plan:
        iterator = plan.iter_fmc([1, 0], True, True, return_spectrum=True)
        first = next(iterator)
        saved = [getattr(first, name).copy() for name in ("rf", "spectrum", "component_rf", "mechanism_rf")]
        plan.response_block([800000., 1200000.], [0])
        assert next(iterator).tx == 0
        for repeat in range(3):
            current = next(plan.iter_fmc([1], True, True, return_spectrum=True))
            for value, name in zip(saved, ("rf", "spectrum", "component_rf", "mechanism_rf")):
                assert np.array_equal(value, getattr(first, name))
                assert np.array_equal(value, getattr(current, name)), repeat


def test_nonreentrant_call_fails_without_deadlock(monkeypatch):
    case = make_case("small_layered_soft", mode="direct")
    with prepare(case) as plan:
        entered, release = threading.Event(), threading.Event()
        original = plan._accumulate
        def wait_then_accumulate():
            entered.set()
            assert release.wait(10.)
            original()
        monkeypatch.setattr(plan, "_accumulate", wait_then_accumulate)
        errors = []
        def execute():
            try:
                plan.response_block([800000.], [0])
            except BaseException as exc:
                errors.append(exc)
        thread = threading.Thread(target=execute)
        thread.start()
        try:
            assert entered.wait(10.)
            with pytest.raises(RuntimeError, match="not reentrant"):
                plan.response_block([800000.], [1])
            with pytest.raises(RuntimeError, match="not reentrant"):
                plan.close()
        finally:
            release.set()
            thread.join(10.)
        assert not thread.is_alive() and not errors


def test_two_plans_preserve_foreign_context_during_execution():
    module = native()
    before = module._v2_test_resource_counts()
    case = make_case("small_layered_soft", mode="spreading")
    def execute():
        with prepare(case) as a, prepare(case, precision="fp32_execution") as b:
            first = next(b.iter_fmc([0])).rf.copy()
            next(a.iter_fmc([1]))
            a.close()
            assert np.array_equal(first, next(b.iter_fmc([0])).rf)
    assert module.test_in_foreign_context(execute)
    assert module._v2_test_resource_counts() == before
