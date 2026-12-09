import numpy as np
import pytest
import shapely
import shapely.ops
from shapely.geometry import LineString, MultiLineString, Point, box

from omniabus_importer.nearest import NearestEdge


def _blocked(seed: int):
    """Roads (buffered lines) and buildings (boxes) of a small random town, unioned."""
    rng = np.random.default_rng(seed)
    roads = [LineString(rng.random((4, 2)) * 400).buffer(3.0 + rng.random() * 4) for _ in range(25)]
    houses = [box(x, z, x + 8 + rng.random() * 20, z + 8 + rng.random() * 20) for x, z in rng.random((120, 2)) * 400]
    return shapely.union_all(roads + houses)


@pytest.mark.parametrize("seed", range(4))
def test_nearest_edge_is_the_point_geos_gives(seed):
    blocked = _blocked(seed)
    edge = blocked.boundary
    idx = NearestEdge(edge)
    rng = np.random.default_rng(100 + seed)
    for x, z in rng.random((400, 2)) * 420 - 10:
        p = Point(x, z)
        want = shapely.ops.nearest_points(edge, p)[0]
        assert idx.nearest(p).equals_exact(want, 0.0), (x, z)


def test_ties_take_the_first_segment():
    """Equidistant segments (a point at the centre of squares and on a symmetry axis between two
    lines): GEOS keeps the first one it walks; so does the index."""
    sq = shapely.union_all([box(0, 0, 10, 10), box(20, 0, 30, 10)]).boundary
    lines = MultiLineString([[(0, 0), (10, 0)], [(10, 4), (0, 4)], [(0, 2), (0, 2.5)]])
    for geom, pts in ((sq, [(5, 5), (15, 5), (25, 5), (15, 0)]), (lines, [(5, 2), (3, 2), (-1, 2.25)])):
        idx = NearestEdge(geom)
        for x, z in pts:
            assert idx.nearest(Point(x, z)).equals_exact(shapely.ops.nearest_points(geom, Point(x, z))[0], 0.0)


def test_single_line_and_no_lines():
    line = LineString([(0, 0), (10, 0), (10, 10)])
    assert NearestEdge(line).nearest(Point(12, 5)).equals_exact(Point(10, 5), 0.0)
    assert len(NearestEdge(LineString())) == 0
    with pytest.raises(ValueError):
        NearestEdge(LineString()).nearest(Point(0, 0))


@pytest.mark.parametrize("seed", range(3))
def test_nearest_xy_is_the_far_end_of_the_shortest_line(seed):
    rng = np.random.default_rng(seed)
    roads = shapely.union_all([LineString(rng.random((5, 2)) * 300) for _ in range(30)])
    pts = shapely.points(rng.random((500, 2)) * 320 - 10)
    want = shapely.get_coordinates(shapely.shortest_line(pts, roads)).reshape(-1, 2, 2)[:, 1]
    assert np.array_equal(NearestEdge(roads).nearest_xy(pts), want)
    assert NearestEdge(roads).nearest_xy(pts[:0]).shape == (0, 2)


def test_works_without_other_modules_importing_shapely_ops():
    import subprocess
    import sys
    code = ("import shapely; from shapely.geometry import LineString, Point; "
            "from omniabus_importer.nearest import NearestEdge; "
            "print(NearestEdge(LineString([(0, 0), (10, 0)])).nearest(Point(3, 4)))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "POINT (3 0)"
