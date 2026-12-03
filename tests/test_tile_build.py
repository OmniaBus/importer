import numpy as np

from omniabus_importer.road_profile import road_profile
from omniabus_importer.tile_build import groundcover_axis, lane_offset, Terrain, _centreline, _ribbon, _wall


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


def test_groundcover_axis_reaches_the_tile_edge():
    assert groundcover_axis(-8.0, 8.0).tolist() == [-8.0, -4.0, 0.0, 4.0, 8.0]  # multiple of 4 m
    assert groundcover_axis(-8.0, 10.0).tolist() == [-8.0, -4.0, 0.0, 4.0, 8.0, 10.0]  # last sample clamped
    assert groundcover_axis(0.0, 0.0).tolist() == [0.0]
    assert len(groundcover_axis(-812.0, 814.0)) == int(np.ceil(1626 / 4)) + 1
