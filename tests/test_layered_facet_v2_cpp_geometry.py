"""Complete small-body acquisitions and geometry/input representation coverage."""
from dataclasses import replace
import numpy as np
import pytest
from layered_v2_cpp_cases import make_case, compare_group
from muss.sim.layered_facet_v2 import BoundaryScene, Ports, Medium, compile_boundary, prepare_layered_facet_v2
from muss.sim.layered_facet_v2_cuda_cpp import prepare_layered_facet_v2_cuda_cpp


def assert_groups(actual, expected):
    assert actual.shape == expected.shape
    for index in np.ndindex(expected.shape[:-1]):
        result = compare_group(actual[index], expected[index], tolerance=1e-6)
        assert result.passed, (index, result)


def verify_case(case):
    with prepare_layered_facet_v2(case.scene, case.record, case.policy) as reference:
        response = reference.response_block(case.query_frequencies, [1, 0])
        expected = list(reference.iter_fmc([1, 0], True, True))
    with prepare_layered_facet_v2_cuda_cpp(case.scene, case.record, case.policy) as plan:
        assert_groups(plan.response_block(case.query_frequencies, [1, 0]), response)
        actual = list(plan.iter_fmc([1, 0], True, True, return_spectrum=True))
    for a, b in zip(actual, expected):
        assert a.tx == b.tx and np.array_equal(a.time, b.time)
        for output in ("rf", "spectrum", "component_rf", "mechanism_rf"):
            assert_groups(getattr(a, output), getattr(b, output))
    return actual, expected


@pytest.mark.parametrize("material", ["soft", "rigid"])
@pytest.mark.parametrize("mode", ["direct", "streamed", "spreading"])
def test_convex_box_full_acquisition(material, mode):
    case = make_case("box_"+material, mode=mode)
    assert len(compile_boundary(case.scene.targets[0]).edges.ends) == 12
    verify_case(case)


@pytest.mark.parametrize("transform", ["reverse", "diagonal", "refine"])
@pytest.mark.parametrize("material", ["soft", "rigid"])
def test_screen_triangulations_preserve_contour_and_match_python(transform, material):
    from test_layered_facet_v2_geometry import refine
    case = make_case("small_streamed", mode="direct")
    original = replace(case.scene.targets[0], material=material)
    triangles = original.triangles
    if transform == "reverse":
        triangles = triangles[:, [0, 2, 1]]
    elif transform == "refine":
        triangles = refine(triangles)
    else:
        a, b, c, d = triangles[0, 0], triangles[0, 1], triangles[0, 2], triangles[1, 2]
        triangles = np.array([[a, b, d], [b, c, d]])
    target = replace(original, triangles=triangles, features=None)
    assert set(compile_boundary(target).edges.ids) == set(compile_boundary(original).edges.ids)
    verify_case(replace(case, scene=replace(case.scene, targets=(target,))))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("layout", ["C", "F", "negative"])
def test_public_acquisition_accepts_float_input_layouts(dtype, layout):
    case = make_case("small_streamed", mode="direct")
    centers = np.array(case.scene.ports.centers, dtype=dtype, order="F" if layout == "F" else "C")
    if layout == "negative":
        centers = centers[::-1]
    ports = Ports(centers, .0002, .0004)
    scene = BoundaryScene(case.scene.medium, ports, case.scene.targets, case.scene.paths)
    verify_case(replace(case, scene=scene))


def test_complete_finite_aperture_rotation_and_translation():
    case = make_case("small_layered_rigid", mode="direct")
    original, reference = verify_case(case)
    axis = np.array([1., 2., 3.]);axis /= np.linalg.norm(axis)
    cross = np.array([[0., -axis[2], axis[1]], [axis[2], 0., -axis[0]], [-axis[1], axis[0], 0.]])
    rotation = np.eye(3)+np.sin(.7)*cross+(1-np.cos(.7))*(cross@cross)
    origin = np.array([.007, -.004, .009])
    transform = lambda x: x@rotation.T+origin
    p, m = case.scene.ports, case.scene.medium
    ports = Ports(transform(p.centers), p.widths, p.heights, u=p.u@rotation.T, v=p.v@rotation.T)
    medium = Medium(m.layers, m.interfaces, normal=rotation@m.normal, origin=origin)
    target = replace(case.scene.targets[0], triangles=transform(case.scene.targets[0].triangles), features=None)
    moved, rotated_reference = verify_case(replace(case, scene=BoundaryScene(medium, ports, (target,), case.scene.paths)))
    for a, b, x, y in zip(moved, original, rotated_reference, reference):
        for channel in range(a.rf.shape[0]):
            scale = abs(x.rf[channel])+abs(y.rf[channel])
            # Preserve the reference's finite-discretization covariance error.
            actual = a.rf[channel].astype(np.float64)-b.rf[channel].astype(np.float64)
            expected = x.rf[channel]-y.rf[channel]
            assert compare_group(actual, expected, tolerance=1e-6,
                                 absolute_scales=(float(np.max(scale)), float(np.linalg.norm(scale)))).passed
