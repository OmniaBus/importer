import numpy as np
from shapely.geometry import Polygon, box

from omniabus_importer.vegetation import (BROADLEAF, CONIFER, GROUND_COLOURS, GROUND_PALETTE, GROUND_PRIORITY, Tree,
                                          clear_of, fill_wood, ground_class, rasterize_ground, tree_row)

WOOD = Polygon([(0, 0), (100, 0), (100, 100), (0, 100)])


def test_wood_is_filled_deterministically_and_avoids_blocked_areas():
    road = box(40, 0, 50, 100)
    a = fill_wood(42, WOOD, {"leaf_type": "needleleaved"}, road)
    b = fill_wood(42, WOOD, {"leaf_type": "needleleaved"}, road)
    assert [(t.x, t.z) for t in a] == [(t.x, t.z) for t in b]
    assert 120 < len(a) < 220  # ~ 1 tree per 49 m2 on 9000 m2
    assert all(not (40 <= t.x <= 50) for t in a)
    assert all(t.kind == CONIFER for t in a)


def test_tree_row_spacing():
    trees = tree_row(1, np.array([[0.0, 0.0], [80.0, 0.0]]), {})
    assert len(trees) == 10 and all(t.kind == BROADLEAF for t in trees)


def test_mapped_trees_are_moved_off_the_road_or_dropped():
    road = box(0, 0, 100, 10)  # carriageway incl. clearance
    trees = [Tree(20.0, 9.0, 12.0, BROADLEAF),  # 1 m inside: moved out
             Tree(40.0, 5.0, 12.0, BROADLEAF),  # in the middle of the road: dropped
             Tree(60.0, 15.0, 12.0, BROADLEAF)]  # clear: unchanged
    kept = clear_of(trees, road, max_shift=4.0, margin=0.5)
    assert [(t.x, t.z) for t in kept] == [(20.0, 10.5), (60.0, 15.0)]


def test_ground_classes_by_priority():
    gx, gz = np.meshgrid(np.arange(0, 20, 2.0), np.arange(0, 20, 2.0))
    idx = rasterize_ground([("forest", box(0, 0, 10, 20)), ("residential", box(0, 0, 20, 20))], gx, gz)
    assert idx.dtype == np.uint8 and idx.shape == gx.shape
    assert GROUND_PALETTE[idx[0, 0]] == "forest"  # forest drawn over residential
    assert GROUND_PALETTE[idx[0, 9]] == "residential"
    assert GROUND_PALETTE[idx[0, 5]] == "forest"  # the boundary counts
    assert (rasterize_ground([], gx, gz) == 0).all() and GROUND_PALETTE[0] == "default"


def test_ground_palette_covers_every_class_once_in_draw_order():
    assert GROUND_PALETTE[1:] == tuple(GROUND_PRIORITY)
    assert sorted(GROUND_PALETTE[1:]) == sorted(GROUND_COLOURS)
    assert len(GROUND_PALETTE) <= 256
    assert ground_class({"landuse": "meadow"}) == "meadow" and ground_class({"natural": "water"}) == "water"
    assert ground_class({"building": "yes"}) is None
