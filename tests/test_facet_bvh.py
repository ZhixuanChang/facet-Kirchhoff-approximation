"""Acceleration must preserve exhaustive segment visibility at boundaries."""

import numpy as np
import pytest

from muss.sim.facetgeom import ray_triangle_hit
from muss.sim.facetmesh import make_box


def exhaustive_segments(tris, origins, ends, exclusions):
    result = np.zeros(len(origins), bool)
    for i, (orig, end) in enumerate(zip(origins, ends)):
        direction = end-orig
        if np.dot(direction, direction) < 1e-30:
            continue
        for f, tri in enumerate(tris):
            if f in exclusions[i]:
                continue
            t = ray_triangle_hit(orig, direction, tri)
            if 1e-9 < t < 1.-1e-9:
                result[i] = True
                break
    return result


def boundary_case(offset=0., scale=1.):
    tris = np.array([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
                     [[0., 0., .5], [1., 0., .5], [0., 1., .5]],
                     [[0., 0., 0.], [0., 0., 0.], [0., 0., 0.]]])
    origins = np.array([[.25, .25, -1.], [0., 0., -1.],
                        [1., 0., -1.], [-5e-11, .25, -1.],
                        [.25, .25, -1.], [.25, .25, -1e-9],
                        [.25, .25, -2e-9], [.25, .25, 0.],
                        [.25, .25, -1e-20], [.25, .25, 0.]])
    ends = origins.copy()
    ends[:, 2] = [1., 1., 1., 1., 0., 1., 1., 0., 1e-20, 1.]
    exclusions = np.full((len(origins), 2), -1, np.int64)
    exclusions[4:9, 0] = 1
    exclusions[9] = [0, 1]
    return tris*scale+offset, origins*scale+offset, ends*scale+offset, exclusions


def test_seeded_segments_match_exhaustive():
    from muss.sim._facet_bvh import build_bvh, segments_blocked_cpu
    rng = np.random.default_rng(20261003)
    tris = make_box((0., 0., 0.), (1., .8, .6)).triangles
    origins = rng.uniform(-2., 2., (2000, 3))
    ends = rng.uniform(-2., 2., (2000, 3))
    exclusions = rng.integers(-1, len(tris), (2000, 2), dtype=np.int64)
    actual = segments_blocked_cpu(tris, build_bvh(tris, leaf_size=2), origins, ends, exclusions)
    assert np.array_equal(actual, exhaustive_segments(tris, origins, ends, exclusions))


@pytest.mark.parametrize('offset,scale', [(0., 1.), (1e9, 1.), (0., 1e-8), (0., 1e-12)])
def test_boundary_segment_matches_exhaustive(offset, scale):
    from muss.sim._facet_bvh import build_bvh, segments_blocked_cpu
    tris, origins, ends, exclusions = boundary_case(offset, scale)
    actual = segments_blocked_cpu(tris, build_bvh(tris, leaf_size=1), origins, ends, exclusions)
    assert np.array_equal(actual, exhaustive_segments(tris, origins, ends, exclusions))


def test_two_exclusions_and_original_ids():
    from muss.sim._facet_bvh import build_bvh, segments_blocked_cpu
    tris, origins, ends, exclusions = boundary_case()
    tree = build_bvh(tris, leaf_size=1)
    assert sorted(tree[2].tolist()) == [0, 1, 2]
    actual = segments_blocked_cpu(tris, tree, origins, ends, exclusions)
    assert actual[0]
    assert not actual[-1]
    before = tree[0].copy()
    tris[:] = 0.
    assert np.array_equal(tree[0], before)


def test_empty_mesh_has_no_blocker():
    from muss.sim._facet_bvh import build_bvh, segments_blocked_cpu
    tris = np.empty((0, 3, 3))
    assert not segments_blocked_cpu(tris, build_bvh(tris), np.zeros((1, 3)),
                                    np.ones((1, 3)), np.full((1, 2), -1, np.int64))[0]
