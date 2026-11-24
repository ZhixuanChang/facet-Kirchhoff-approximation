import numpy as np

from muss.sim.facetgeom import mirror_specular_point, ray_triangle_hit, specular_points, visible_mask
from muss.sim.facetmesh import make_box

TRI = np.array([[0.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]])  # z=0 plane
NORMAL = np.array([0.0, 0.0, 1.0])
TILTED = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.5], [0.0, 1.0, 0.5]])  # plane z = 0.5*(x + y)


def test_ray_triangle_hit_frontal():
    t = ray_triangle_hit(np.array([0.0, 0.0, 2.0]), np.array([0.0, 0.0, -1.0]), TRI)
    assert np.isclose(t, 2.0)


def test_ray_triangle_miss_outside():
    t = ray_triangle_hit(np.array([5.0, 5.0, 2.0]), np.array([0.0, 0.0, -1.0]), TRI)
    assert t == -1.0


def test_mirror_specular_monostatic():
    found, x, y, z = mirror_specular_point(
        np.array([0.0, 0.0, 2.0]), np.array([0.0, 0.0, 2.0]), TRI, NORMAL)
    assert found and np.isclose(x, 0.0) and np.isclose(y, 0.0) and np.isclose(z, 0.0)


def test_mirror_specular_offset_pair():
    # mirror of src=(1,0,2) across z=0 is (1,0,-2); the line rcv=(-1,0,2)->sm crosses z=0 at the origin
    found, x, y, z = mirror_specular_point(
        np.array([1.0, 0.0, 2.0]), np.array([-1.0, 0.0, 2.0]), TRI, NORMAL)
    assert found and np.isclose(x, 0.0) and np.isclose(y, 0.0) and np.isclose(z, 0.0)


def test_ray_triangle_hit_oblique_segment_units():
    # dir_vec = end - orig: hit lands at t = 1.0 in segment units
    end = np.array([-0.25, 0.25, 0.0])
    orig = np.array([0.0, 0.0, 2.0])
    t = ray_triangle_hit(orig, end - orig, TRI)
    assert np.isclose(t, 1.0)


def test_mirror_specular_outside_triangle():
    # mirror of src=(50,0,2) across z=0 is (50,0,-2); the line rcv=(-40,0,2)->sm
    # crosses z=0 at (5,0,0), outside the triangle (x in [-0.5, 0.5] at y=0)
    found, *_ = mirror_specular_point(
        np.array([50.0, 0.0, 2.0]), np.array([-40.0, 0.0, 2.0]), TRI, NORMAL)
    assert not found


def test_ray_triangle_hit_tilted_oblique_discriminates_cross_product():
    # Tilted triangle (e1z = e2z = 0.5, e1x != e2x) with a fully oblique ray
    # (dir_y != 0): the only combination in which a p vector built with e1x
    # instead of e2x corrupts det/u/t instead of canceling out. Plane
    # z = 0.5*(x + y): 1 - t = 0.5*(0.25*t + 0.25*t) gives t = 0.8 exactly;
    # hit (0.2, 0.2, 0.2) has barycentric u = v = 0.2 (inside). With the buggy
    # p_z (= dir_x*e2y - dir_y*e1x) the kernel computes det = 1.125, u = 0,
    # v = 2/9 and returns t = 8/9, so the exact-t assertion rejects the bug.
    orig = np.array([0.0, 0.0, 1.0])
    direction = np.array([0.25, 0.25, -1.0])
    t = ray_triangle_hit(orig, direction, TILTED)
    assert abs(t - 0.8) < 1e-9
    hit = orig + t * direction
    assert np.allclose(hit, [0.2, 0.2, 0.2], atol=1e-12)


def test_ray_triangle_hit_tilted_miss_outside():
    # Ray in the x-z plane toward the tilted triangle: crosses the plane
    # z = 0.5*(x + y) at t = 11/12, point (-1/30, 0.2, 1/12), whose
    # barycentric u = -1/30 < 0 lies outside the triangle -> miss.
    orig = np.array([-0.4, 0.2, 1.0])
    direction = np.array([0.4, 0.0, -1.0])
    t = ray_triangle_hit(orig, direction, TILTED)
    assert t == -1.0


def test_specular_points_and_visibility_box():
    mesh = make_box(center=(0.0, 0.0, 0.0), size=(2.0, 2.0, 2.0))
    src = np.array([0.0, 0.0, 5.0])
    rcvs = np.array([[0.0, 0.0, 5.0], [0.0, 0.0, -5.0]])
    pts = specular_points(mesh, src, rcvs)
    assert pts.shape == (2, 12, 3)
    vis = visible_mask(mesh, src, rcvs, pts)
    assert vis[0].sum() >= 2   # at least the two top-face triangles
    assert not vis[1].any()    # nothing specular-visible from below through the box
