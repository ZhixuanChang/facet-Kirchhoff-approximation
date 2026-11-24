"""Contracts that catch invalid layered scenes before allocation."""
import numpy as np
import pytest

from muss.sim.layered_facet import (
    Layer, Interface, Medium, Ports, Target, Event, Path, Scene,
)
from muss.sim.facetmesh import make_box


def sample_scene(paths=None):
    medium = Medium(
        (Layer("wedge", 2330., 1050.), Layer("steel", 3230., 7900.)),
        (Interface("top", 0., "wedge", "steel"),
         Interface("bottom", .0191, "steel", None, "soft")),
    )
    ports = Ports(np.array([[-.01, 0., -.025], [.01, .002, -.025]]), .0009, .01)
    target = Target("flaw", "steel", make_box((.03, 0., .009), (.002, .001, .001)).triangles)
    default = (
        Path("DD", (Event("transmit", "top"), Event("scatter", "flaw"), Event("transmit", "top"))),
        Path("RD", (Event("transmit", "top"), Event("reflect", "bottom"),
                    Event("scatter", "flaw"), Event("transmit", "top"))),
    )
    return Scene(medium, ports, (target,), default if paths is None else paths)


def test_scene_owns_geometry_and_routes_do_not_change_after_input_mutation():
    scene = sample_scene()
    supplied = np.array([[-.01, 0., -.025]])
    ports = Ports(supplied, .001, .002)
    supplied[:] = 999
    assert ports.centers[0, 2] == -.025
    with pytest.raises(ValueError):
        ports.centers[0, 2] = 1.
    assert scene.path_ids == ("DD", "RD")


def test_no_implicit_routes_and_no_double_counted_physical_route():
    with pytest.raises(ValueError, match="path"):
        sample_scene(())
    route = sample_scene().paths[0]
    with pytest.raises(ValueError, match="duplicate"):
        sample_scene((route, Path("same", route.events)))


@pytest.mark.parametrize("events", [
    (Event("scatter", "flaw"), Event("transmit", "top")),
    (Event("transmit", "top"), Event("transmit", "bottom"), Event("scatter", "flaw")),
    (Event("transmit", "unknown"), Event("scatter", "flaw")),
    (Event("transmit", "top"), Event("scatter", "flaw"), Event("scatter", "flaw")),
    (Event("transmit", "top"), Event("scatter", "flaw")),
])
def test_wrong_layer_terminal_transmission_and_unknown_events_are_rejected(events):
    with pytest.raises(ValueError):
        sample_scene((Path("bad", events),))


def test_mesh_cannot_touch_or_cross_its_declared_layer():
    scene = sample_scene()
    mesh = make_box((.03, 0., .019), (.002, .001, .001)).triangles
    bad = Target("flaw", "steel", mesh)
    with pytest.raises(ValueError, match="layer"):
        Scene(scene.medium, scene.ports, (bad,), scene.paths)


def test_all_layer_boundaries_are_adjacent_in_order():
    with pytest.raises(ValueError):
        Medium(
            (Layer("a", 1500., 1000.), Layer("b", 2000., 1100.), Layer("c", 3000., 2000.)),
            (Interface("one", 0., "a", "c"), Interface("two", .01, "b", "c")),
        )


def test_three_media_and_two_transmitted_interfaces_are_actual_routes():
    medium = Medium(
        (Layer("a", 1500., 1000.), Layer("b", 2000., 1100.), Layer("c", 3000., 2000.)),
        (Interface("one", 0., "a", "b"), Interface("two", .004, "b", "c"),
         Interface("wall", .03, "c", None, "rigid")),
    )
    ports = Ports(np.array([[0., 0., -.02]]), .001, .002)
    target = Target("ball", "c", make_box((.01, .002, .012), (.001, .001, .001)).triangles)
    path = Path("through", (Event("transmit", "one"), Event("transmit", "two"),
                            Event("scatter", "ball"), Event("transmit", "two"),
                            Event("transmit", "one")))
    scene = Scene(medium, ports, (target,), (path,))
    assert scene.medium.layer_at(np.array([0., 0., .01])) == "c"
    assert len(scene.paths[0].events) == 5


def test_skipping_a_boundary_or_reflecting_twice_without_travel_is_rejected():
    scene = sample_scene()
    events = (Event("transmit", "top"), Event("reflect", "top"),
              Event("scatter", "flaw"), Event("transmit", "top"))
    with pytest.raises(ValueError):
        sample_scene((Path("bad", events),))


def test_nonfinite_material_degenerate_triangles_and_invalid_axes_are_rejected():
    with pytest.raises(ValueError):
        Layer("bad", np.nan, 1000.)
    with pytest.raises(ValueError):
        Target("bad", "steel", np.zeros((1, 3, 3)))
    with pytest.raises(ValueError):
        Ports(np.array([[0., 0., -.02]]), .001, .001, u=(1., 0., 0.), v=(1., 0., 0.))
