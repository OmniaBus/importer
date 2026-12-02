import numpy as np

from omniabus_importer.road_network import GROUND_BELOW_ROAD, NetWay, RoadNetwork, carve, carve_under_bridges, junction_cap
from omniabus_importer.tile_build import Terrain


def _ditch_terrain():
    h = np.zeros((60, 60), np.float32)
    h[:, 25:35] = -8.0  # a cutting running north-south, x = 0..20 m
    return Terrain(h, 2.0, -50.0, -50.0)


def test_joined_ways_meet_at_the_same_height():
    t = Terrain(np.random.default_rng(1).normal(0, 2, (60, 60)).astype(np.float32), 2.0, -50.0, -50.0)
    a = NetWay(1, [10, 11], np.array([[-30.0, 0.0], [0.0, 0.0]]), 3.0, False)
    b = NetWay(2, [11, 12], np.array([[0.0, 0.0], [0.0, -30.0]]), 5.0, False)
    net = RoadNetwork([a, b], t, 0.1)
    _, ya = net.profile(a)
    _, yb = net.profile(b)
    assert abs(ya[-1] - yb[0]) < 1e-9


def test_bridge_split_into_two_ways_spans_the_ditch():
    t = _ditch_terrain()
    ways = [
        NetWay(1, [1, 2], np.array([[-40.0, 0.0], [-10.0, 0.0]]), 3.0, False),
        NetWay(2, [2, 3], np.array([[-10.0, 0.0], [10.0, 0.0]]), 3.0, True),
        NetWay(3, [3, 4], np.array([[10.0, 0.0], [30.0, 0.0]]), 3.0, True),
        NetWay(4, [4, 5], np.array([[30.0, 0.0], [45.0, 0.0]]), 3.0, False),
    ]
    net = RoadNetwork(ways, t, 0.1)
    for w in ways[1:3]:
        _, y = net.profile(w)
        assert y.min() > -1.0, "bridge decks must not drop into the ditch"


def test_profile_is_smoothed_over_a_sharp_step():
    h = np.zeros((60, 60), np.float32)
    h[:, 30:] = 3.0  # 3 m step across the road at x = 10
    t = Terrain(h, 2.0, -50.0, -50.0)
    w = NetWay(1, [1, 2], np.array([[-40.0, 0.0], [50.0, 0.0]]), 3.0, False)
    net = RoadNetwork([w], t, 0.1)
    pts, y = net.profile(w)
    grade = np.abs(np.diff(y)) / np.linalg.norm(np.diff(pts, axis=0), axis=1)
    assert grade.max() < 0.15, f"max grade {grade.max():.2f}"


def test_carve_flattens_terrain_under_the_road():
    h = np.zeros((40, 40), np.float32)
    h[:, :20] = 2.0  # slope across the road: left side 2 m higher
    t = Terrain(h, 2.0, -40.0, -40.0)
    pts = np.column_stack([np.zeros(30), np.arange(-30.0, 30.0, 2.0)])  # road along z at x = 0
    ys = np.full(30, 1.1)
    carve(t, [(pts, ys, 3.0)], lift=0.1)
    under = t.sample(np.array([-2.0, 0.0, 2.0]), np.array([0.0, 0.0, 0.0]))
    assert np.all(np.abs(under - (1.1 - 0.1 - GROUND_BELOW_ROAD)) < 0.05), under


def test_ground_never_pokes_through_a_bridge_deck_but_the_gap_stays():
    h = np.zeros((40, 40), np.float32)
    h[:, :10] = 3.0   # an abutment slope higher than the deck
    h[:, 15:25] = -6.0  # the gap under the bridge
    t = Terrain(h, 2.0, -40.0, -40.0)
    pts = np.column_stack([np.arange(-30.0, 10.0, 2.0), np.zeros(20)])
    ys = np.full(20, 1.0)
    carve_under_bridges(t, [(pts, ys, 3.0)], clearance=0.5)
    under = t.sample(pts[:, 0], pts[:, 1])
    assert under.max() <= 0.5 + 1e-6
    assert t.sample(-6.0, 0.0) <= -5.9  # the gap is not filled


def test_junction_cap_follows_the_slope_and_faces_up():
    # Two roads meeting at a node on a 6 % slope rising to the east (+x).
    arms = [(np.array([1.0, 0.0]), 0.06), (np.array([-1.0, 0.0]), -0.06), (np.array([0.0, 1.0]), 0.0)]
    v, f = junction_cap(np.array([0.0, 0.0]), 10.0, arms, radius=4.0)
    east = v[1:][np.argmax(v[1:, 0])]
    assert abs(east[1] - (10.0 + 0.24)) < 1e-6
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    assert np.all(n[:, 1] > 0)


def test_junction_cap_never_rises_above_the_roads_even_with_bad_slopes():
    # An implausible arm slope (e.g. from a broken profile) must not tilt the cap into a ramp.
    arms = [(np.array([1.0, 0.0]), 0.9), (np.array([0.0, 1.0]), -0.02), (np.array([-1.0, 0.0]), 0.01)]
    v, _ = junction_cap(np.array([0.0, 0.0]), 0.0, arms, radius=6.0)
    assert v[:, 1].max() <= 0.15 * 6.0 + 1e-9
    # Directions without a road stay at the node height.
    south = v[1:][np.argmin(v[1:, 2])]
    assert abs(south[1]) < 1e-9
