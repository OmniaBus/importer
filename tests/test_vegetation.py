import numpy as np
from shapely.geometry import Polygon, box

from omniabus_importer.vegetation import (BROADLEAF, CONIFER, GROUND_COLOURS, GROUND_DEFAULT, fill_wood,
                                          rasterize_ground, tree_row)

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


def test_ground_colours_by_priority():
    gx, gz = np.meshgrid(np.arange(0, 20, 2.0), np.arange(0, 20, 2.0))
    rgb = rasterize_ground([("forest", box(0, 0, 10, 20)), ("residential", box(0, 0, 20, 20))], gx, gz)
    assert np.allclose(rgb[0, 0], GROUND_COLOURS["forest"])  # forest drawn over residential
    assert np.allclose(rgb[0, 9], GROUND_COLOURS["residential"])
    rgb2 = rasterize_ground([], gx, gz)
    assert np.allclose(rgb2[0, 0], GROUND_DEFAULT)
