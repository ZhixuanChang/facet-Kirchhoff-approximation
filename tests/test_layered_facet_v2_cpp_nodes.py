"""Bounded geometry generation matches the frozen cached and streamed rules."""
from dataclasses import replace
import numpy as np
import pytest
from layered_v2_cpp_cases import make_case


@pytest.mark.parametrize("case_id", ["small_streamed", "sphere_80"])
@pytest.mark.parametrize("subdivisions", [0, 2])
def test_bounded_cached_rule_matches_original_nodes(case_id, subdivisions):
    from muss.sim._layered_facet_v2_cpp_nodes import cached_surface_chunks
    from muss.sim._layered_facet_v2_integral import surface_rule
    case = make_case(case_id, mode="direct")
    policy = replace(case.policy, triangle_subdivisions=subdivisions, max_surface_panels=1)
    target = case.scene.targets[0]
    expected = surface_rule(target, policy)
    chunks = list(cached_surface_chunks(target, policy, 257))
    for index, key in enumerate(("points", "normals", "weights")):
        actual = np.concatenate([c[key] for c in chunks])
        assert np.array_equal(actual, expected[index])
    assert all(len(c["weights"]) <= 257 for c in chunks)


def test_streamed_subdivision_does_not_materialize_full_triangle_array(monkeypatch):
    from muss.sim._layered_facet_v2_cpp_nodes import streamed_surface_chunks
    from muss.sim import _layered_facet_v2_streaming as reference
    case = make_case("small_streamed", mode="direct")
    policy = replace(case.policy, triangle_subdivisions=2, integration_chunk_size=64, surface_max_edge=.0004)
    expected = list(reference.surface_chunks(case.scene.targets[0], policy, include_patch=True))
    def forbidden(*args, **kwargs):
        raise AssertionError("Full refined geometry must not be materialized")
    monkeypatch.setattr(reference, "_triangles", forbidden)
    actual = list(streamed_surface_chunks(case.scene.targets[0], policy))
    assert len(actual) == len(expected)
    for out, ref in zip(actual, expected):
        for a, b in zip(out, ref):
            assert np.array_equal(a, b)
