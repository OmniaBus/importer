import numpy as np

from omniabus_importer.osm_routes import Route
from omniabus_importer.road_profile import road_profile
from omniabus_importer.tile_build import (groundcover_axis, lane_offset, route_lane_offsets, Terrain, _centreline,
                                          _ribbon, _wall)


def _flat_terrain():
    return Terrain(np.zeros((50, 50), np.float32), 2.0, -50.0, -50.0)


def test_ribbon_faces_point_up():
    # A road heading north (-z) and one heading east (+x).
    for pts in (np.array([[0.0, 0.0], [0.0, -20.0]]), np.array([[0.0, 0.0], [20.0, 0.0]])):
        v, f = _ribbon(pts, 6.0, _flat_terrain(), 0.1)
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        normals = np.cross(b - a, c - a)
        assert np.all(normals[:, 1] > 0), "road triangles must face up"


def test_ribbon_width_and_lift():
    v, _ = _ribbon(np.array([[0.0, 0.0], [0.0, -10.0]]), 6.0, _flat_terrain(), 0.1)
    assert np.allclose(v[:, 1], 0.1)
    assert np.isclose(abs(v[0, 0] - v[1, 0]), 6.0)


def test_terrain_bilinear():
    h = np.zeros((3, 3), np.float32)
    h[1, 1] = 4.0
    t = Terrain(h, 2.0, 0.0, 0.0)
    assert t.sample(2.0, 2.0) == 4.0
    assert t.sample(1.0, 2.0) == 2.0


def test_bridge_spans_straight_over_a_dip():
    h = np.zeros((50, 50), np.float32)
    h[:, 20:30] = -8.0  # a 20 m wide cutting across the road
    t = Terrain(h, 2.0, -50.0, -50.0)
    pts = np.array([[-30.0, 0.0], [30.0, 0.0]])
    draped, _ = _ribbon(pts, 6.0, t, 0.1)
    bridge, _ = _ribbon(pts, 6.0, t, 0.1, bridge_ends=(pts[0], pts[-1]))
    assert draped[:, 1].min() < -7.0  # an ordinary road drops into the cutting
    assert np.allclose(bridge[:, 1], 0.1)  # the bridge stays level between its ends


def test_kerb_walls_face_the_carriageway():
    c = _centreline(np.array([[0.0, 0.0], [0.0, -20.0]]), 3.0, _flat_terrain(), 0.1)  # heading north
    for offset, facing_left, expected_x in ((-3.0, True, -1), (3.0, False, 1)):
        v, f = _wall(c, offset, 0.0, 0.12, facing_left)
        n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        # Left of a northbound road is -x: the right kerb faces left (-x), the left kerb faces right (+x).
        assert np.all(np.sign(n[:, 0]) == expected_x)


def test_bus_drives_in_the_rightmost_lane():
    assert lane_offset(road_profile({"highway": "residential"})) == 1.45  # two-way, 2 x 2.9 m
    two_lane_oneway = road_profile({"highway": "primary", "oneway": "yes", "lanes": "2"})
    assert lane_offset(two_lane_oneway) == 1.625  # right lane of 2 x 3.25 m, not the middle
    assert lane_offset(road_profile({"highway": "service"})) == 0.0  # narrow two-way road
    assert lane_offset(road_profile({"highway": "primary_link", "oneway": "yes"})) == 0.0
    four = road_profile({"highway": "primary", "lanes": "4"})
    assert lane_offset(four) == 13.0 / 2 - 3.25 / 2  # outer lane


def _lanes_route(*ways, points=None, struct=(2,)):
    """Offsets along a route of ways 1, 2, ... (one segment each, due north unless `points`);
    ways `struct` are tunnels or bridges."""
    points = points or [(14.3, 48.25 + 0.0003 * i) for i in range(len(ways) + 1)]
    route = Route(1, "108", "", {}, points=points, point_ways=[1, *range(1, len(ways) + 1)])
    return route_lane_offsets(route, {i + 1: road_profile(w) for i, w in enumerate(ways)}, set(struct))


def test_a_bus_is_in_the_lane_of_a_narrower_road_where_it_begins():
    """Lunzerstrasse, line 108: three lanes, then a tunnel with two. At its mouth the bus still had
    the offset of the wide road and ran into the end wall."""
    wide, narrow = {"highway": "tertiary", "lanes": "3"}, {"highway": "tertiary", "lanes": "2"}
    w, n = lane_offset(road_profile(wide)), lane_offset(road_profile(narrow))
    assert w > n
    assert _lanes_route(wide, wide, narrow, narrow, struct=(3, 4)) == [w, w, n, n, n]
    assert _lanes_route(narrow, wide, struct=(1,)) == [n, n, w]  # leaving it: still in its lane at the mouth


def test_an_exit_or_a_lane_that_ends_keeps_the_lane_up_to_the_node():
    motorway, link = ({"highway": h, "oneway": "yes", "lanes": n} for h, n in (("motorway", "3"), ("motorway_link", "1")))
    w = lane_offset(road_profile(motorway))
    assert _lanes_route(motorway, link, struct=()) == [w, w, 0.0]
    assert _lanes_route(motorway, link, struct=(1, 2)) == [w, w, 0.0]  # an exit on a bridge


def test_a_turn_or_a_one_way_road_keeps_the_lane_the_bus_comes_from():
    wide, narrow = {"highway": "tertiary", "lanes": "4"}, {"highway": "tertiary", "lanes": "2"}
    w, n = lane_offset(road_profile(wide)), lane_offset(road_profile(narrow))
    turn = [(14.3, 48.25), (14.3, 48.2503), (14.3005, 48.2503)]
    assert _lanes_route(wide, narrow, points=turn) == [w, w, n]
    assert _lanes_route(wide, {**narrow, "oneway": "yes"})[1] == w


def test_groundcover_axis_reaches_the_tile_edge():
    assert groundcover_axis(-8.0, 8.0).tolist() == [-8.0, -4.0, 0.0, 4.0, 8.0]  # multiple of 4 m
    assert groundcover_axis(-8.0, 10.0).tolist() == [-8.0, -4.0, 0.0, 4.0, 8.0, 10.0]  # last sample clamped
    assert groundcover_axis(0.0, 0.0).tolist() == [0.0]
    assert len(groundcover_axis(-812.0, 814.0)) == int(np.ceil(1626 / 4)) + 1
