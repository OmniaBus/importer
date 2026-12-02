import numpy as np

from shapely.geometry import box

from omniabus_importer.street_lights import SUSPENDED, Lamp, drop_near_mapped, is_lit, lamps_along, suspended_along
from omniabus_importer.styles import LINZ


def test_lit_rules():
    assert is_lit({"highway": "residential"})
    assert not is_lit({"highway": "residential", "lit": "no"})
    assert not is_lit({"highway": "service"})
    assert is_lit({"highway": "service", "lit": "yes"})


def test_lamps_on_the_right_edge_facing_the_road():
    line = np.array([[0.0, 0.0], [0.0, -100.0]])  # heading north (-z): right is +x
    lamps = lamps_along(line, 2.9, "residential", oneway=False)
    assert len(lamps) == 3  # every 35 m starting at 17.5 m
    assert all(abs(l.x - (2.9 + 0.8)) < 1e-6 for l in lamps)
    # Arm points towards the road (-x): direction (-sin h, -cos h) = (-1, 0)
    h = lamps[0].heading
    assert np.allclose([-np.sin(h), -np.cos(h)], [-1.0, 0.0], atol=1e-6)


def test_wide_roads_alternate_sides():
    line = np.array([[0.0, 0.0], [0.0, -120.0]])
    xs = [l.x for l in lamps_along(line, 6.5, "primary", oneway=False)]
    assert xs[0] > 0 and xs[1] < 0


def test_mapped_lamps_win():
    gen = [Lamp(0, 0, 0), Lamp(50, 0, 0)]
    assert len(drop_near_mapped(gen, [Lamp(5, 0, 0)])) == 1


def test_suspended_lamps_between_house_walls():
    line = np.array([[0.0, 0.0], [0.0, -100.0]])  # street heading north, 5.8 m wide
    houses = box(6.0, -60.0, 15.0, 0.0).union(box(-15.0, -60.0, -6.0, 0.0))  # both sides, first 60 m
    lamps, rejected = suspended_along(line, 2.9, houses, LINZ.lighting)
    assert len(lamps) == 2 and all(l.kind == SUSPENDED for l in lamps)  # at 14 m and 42 m
    assert all(abs(l.x) < 1e-6 for l in lamps)  # over the road centre
    a, b = lamps[0].anchors
    assert {round(a[0], 3), round(b[0], 3)} == {6.0, -6.0}  # fixed to the walls
    assert rejected == [70.0, 98.0]  # no houses there -> masts instead
