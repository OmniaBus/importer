from types import SimpleNamespace

import numpy as np
import pytest

from omniabus_importer.osm_routes import Route
from omniabus_importer.road_profile import road_profile
from omniabus_importer.route_lanes import CORNER, TAPER, RoadEnds, in_lane, lane_offset, offsets_at
from omniabus_importer.tile_build import _route_points

M = np.degrees(1 / 6_371_000)  # latitude per metre
ONE_WAY = {"highway": "secondary", "oneway": "yes"}


def test_bus_drives_in_the_rightmost_lane():
    assert lane_offset(road_profile({"highway": "residential"})) == 1.45  # two-way, 2 x 2.9 m
    two_lane_oneway = road_profile({"highway": "primary", "oneway": "yes", "lanes": "2"})
    assert lane_offset(two_lane_oneway) == 1.625  # right lane of 2 x 3.25 m, not the middle
    assert lane_offset(road_profile({"highway": "service"})) == 0.0  # narrow two-way road
    assert lane_offset(road_profile({"highway": "primary_link", "oneway": "yes"})) == 0.0
    four = road_profile({"highway": "primary", "lanes": "4"})
    assert lane_offset(four) == 13.0 / 2 - 3.25 / 2  # outer lane


def _off(tags):
    return round(lane_offset(road_profile(tags)), 2)


def _route(ways, lengths=None, points=None):
    """A route over ways 1, 2, ... (one segment each, `lengths` metres due north unless `points`),
    whose point k is OSM node 10 + k."""
    lengths = lengths or [100.0] * len(ways)
    points = points or [(14.3, 48.25 + float(d) * M) for d in np.cumsum([0.0, *lengths])]
    return Route(1, "27", "", {}, points=points, point_ways=[1, *range(1, len(ways) + 1)],
                 point_nodes=list(range(10, 11 + len(ways))))


def _lanes(ways, lengths=None, points=None, struct=(), others=()):
    """(metres along the route, offset) of every point. `others`: (node, metres east, metres north, tags)
    of further roads that begin at a node of the route."""
    r = _route(ways, lengths, points)
    profs = {i + 1: road_profile(w) for i, w in enumerate(ways)}
    ends = RoadEnds()
    for n, e, north, tags in others:
        ends.add(100 + len(ends), [n, 999], np.array([[0.0, 0.0], [e, -north]]), road_profile(tags))
    out, offsets = in_lane(r, profs, set(struct), ends)
    assert len(out.points) == len(out.point_ways) == len(out.point_nodes) == len(offsets)
    p = np.array(out.points) - out.points[0]
    s = np.concatenate([[0.0], np.cumsum(np.hypot(p[:, 0] * np.cos(np.radians(48.25)), p[:, 1])[1:] - np.hypot(
        p[:, 0] * np.cos(np.radians(48.25)), p[:, 1])[:-1])]) / M if points is None else np.zeros(len(p))
    return [(round(float(a), 1), round(float(o), 2)) for a, o in zip(s, offsets)]


def test_a_bus_leaves_a_lane_that_ends_before_it_ends():
    """Kärntner Straße, 35 routes: three lanes, then two, a wall of earth beside them. The bus kept the
    lane that ends up to the node and ran into it."""
    wide, narrow = {**ONE_WAY, "lanes": "3"}, {**ONE_WAY, "lanes": "2"}
    w, n = _off(wide), _off(narrow)
    t = (w - n) * TAPER
    assert _lanes([wide, narrow]) == [(0.0, w), (round(100 - t, 1), w), (100.0, n), (200.0, n)]


def test_the_change_of_lane_takes_its_length_over_short_segments_too():
    wide, narrow = {**ONE_WAY, "lanes": "3"}, {**ONE_WAY, "lanes": "2"}
    w, n = _off(wide), _off(narrow)
    got = _lanes([wide, wide, wide, narrow], [100, 5, 5, 50])
    assert got[-1] == (160.0, n) and got[-2] == (110.0, n)
    assert got[-3] == (105.0, round(n + 5 / TAPER, 2)) and got[-4] == (100.0, round(n + 10 / TAPER, 2))
    assert got[-5] == (round(110 - (w - n) * TAPER, 1), w) and got[0] == (0.0, w)


def test_lanes_that_end_one_after_the_other():
    four, three, two = ({**ONE_WAY, "lanes": str(k)} for k in (4, 3, 2))
    got = _lanes([four, three, two], [100, 5, 100])
    assert got[-1][1] == got[-2][1] == _off(two)
    assert got[-3] == (100.0, round(_off(two) + 5 / TAPER, 2))  # not the lane that ends 5 m further on
    assert got[-4] == pytest.approx((105 - (_off(four) - _off(two)) * TAPER, _off(four)), abs=.1)  # one change, no steeper
    assert all(a[1] >= b[1] for a, b in zip(got, got[1:]))


def test_a_lane_that_ends_well_behind_another_does_not_bring_back_the_first():
    """Lines 33 and 38: the point put in before the second node was 2 m outside the bus's own lane."""
    six, four, two = ({"highway": "tertiary", "lanes": str(k)} for k in (6, 4, 2))
    a, b, c = _off(six), _off(four), _off(two)
    assert _lanes([six, four, two], [100, 40, 100]) == [
        (0.0, a), (round(100 - (a - b) * TAPER, 1), a), (100.0, b), (round(140 - (b - c) * TAPER, 1), b), (140.0, c), (240.0, c)]


def test_a_lane_that_ends_behind_a_turn():
    six, four, two = ({"highway": "tertiary", "lanes": str(k)} for k in (6, 4, 2))
    a, b, c = _off(six), _off(four), _off(two)
    east = lambda m: 14.3 + m * M / np.cos(np.radians(48.251))  # noqa: E731
    far, near = ([(14.3, 48.25), (14.3, 48.251), (east(m), 48.251), (east(m + 90), 48.251)] for m in (80, 20))
    assert [o for _, o in _lanes([six, four, two], points=far)] == [a, a, b, b, c, c]
    got = [o for _, o in _lanes([six, four, two], points=near)]  # the change takes more than the way from the corner
    assert got == [a, a, pytest.approx(c + (20 - CORNER) / TAPER, abs=.02), c, c]


def test_a_road_that_gets_wider_keeps_the_lane_up_to_the_node():
    wide, narrow = {**ONE_WAY, "lanes": "3"}, {**ONE_WAY, "lanes": "2"}
    assert _lanes([narrow, wide]) == [(0.0, _off(narrow)), (100.0, _off(narrow)), (200.0, _off(wide))]


def test_an_exit_keeps_the_lane_up_to_the_node():
    """The road goes on beside the slip road: no lane ends."""
    motorway, link = ({"highway": h, "oneway": "yes", "lanes": n} for h, n in (("motorway", "3"), ("motorway_link", "1")))
    w = _off(motorway)
    kept = [(0.0, w), (100.0, w), (200.0, 0.0)]
    assert _lanes([motorway, link], others=[(11, -5, 50, motorway)]) == kept


def test_an_exit_is_one_too_where_the_road_is_not_split():
    """Only where the slip road leaves, not how the road beside it is mapped, tells an exit."""
    motorway, link = ({"highway": h, "oneway": "yes", "lanes": n} for h, n in (("motorway", "3"), ("motorway_link", "1")))
    ends = RoadEnds()
    ends.add(1, [10, 11, 999], np.array([[0.0, 100.0], [0.0, 0.0], [-5.0, -50.0]]), road_profile(motorway))
    _, offsets = in_lane(_route([motorway, link]), {1: road_profile(motorway), 2: road_profile(link)}, set(), ends)
    assert offsets == [_off(motorway), _off(motorway), 0.0]


def test_a_bus_that_passes_an_exit_leaves_its_lane_before_it():
    """The outer lane leads to the slip road on the right, not to where the bus goes."""
    wide, narrow = ({"highway": "motorway", "oneway": "yes", "lanes": n} for n in "32")
    link = {"highway": "motorway_link", "oneway": "yes"}
    assert _lanes([wide, narrow], others=[(11, 10, 50, link)]) == _lanes([wide, narrow])


def test_an_exit_on_a_bridge_has_its_lane_at_the_node():
    """Talübergang Auhof, 17 routes: the parapet of the slip road's deck follows its line from the node on."""
    motorway, link = ({"highway": h, "oneway": "yes", "lanes": n} for h, n in (("motorway", "3"), ("motorway_link", "1")))
    got = _lanes([motorway, link], others=[(11, -5, 50, motorway)], struct=(1, 2))
    w = _off(motorway)
    assert got == [(0.0, w), (round(100 - w * TAPER, 1), w), (100.0, 0.0), (200.0, 0.0)]


def test_a_side_road_or_a_driveway_is_no_exit():
    wide, narrow = {**ONE_WAY, "lanes": "3"}, {**ONE_WAY, "lanes": "2"}
    changed = _lanes([wide, narrow])
    for other in ((11, 50, 0, {"highway": "residential"}), (11, 10, 50, {"highway": "service"}), (11, 0, -50, wide)):
        assert _lanes([wide, narrow], others=[other]) == changed


def test_a_road_that_leads_to_the_node_is_no_exit():
    wide, narrow = {**ONE_WAY, "lanes": "3"}, {**ONE_WAY, "lanes": "2"}
    assert _lanes([wide, narrow], others=[(11, -5, 50, {**ONE_WAY, "oneway": "-1"})]) == _lanes([wide, narrow])


def test_a_narrower_tunnel_has_its_lane_at_the_mouth_whatever_goes_on_beside_it():
    """Lunzerstrasse, line 108: three lanes, then a tunnel with two; the bus ran into its end wall."""
    wide, narrow = {"highway": "tertiary", "lanes": "3"}, {"highway": "tertiary", "lanes": "2"}
    beside = [(11, -10, 50, wide)]
    assert _lanes([wide, narrow], struct=(2,), others=beside)[-2] == (100.0, _off(narrow))
    assert _lanes([wide, narrow], struct=(1, 2), others=beside)[-2] == (100.0, _off(narrow))  # a fork inside
    assert _lanes([wide, narrow], struct=(1,), others=beside)[-2] == (100.0, _off(wide))  # an exit behind it


@pytest.mark.parametrize("bend", [-90, -60, 60, 90])
def test_a_turn_keeps_the_lane_up_to_the_node_and_is_in_the_new_one_soon(bend):
    """Wiener Straße / Hamerlingstraße, 11 routes: from five lanes round the corner into two. The bus came
    over to its lane only at the next point, 22 m on, and hit the traffic light beside the road."""
    wide, narrow = {"highway": "tertiary", "lanes": "4"}, {"highway": "tertiary", "lanes": "2"}
    a = np.radians(bend)
    pts = [(14.3, 48.25), (14.3, 48.251), (14.3 + .001 * np.sin(a) / np.cos(np.radians(48.25)), 48.251 + .001 * np.cos(a))]
    assert [o for _, o in _lanes([wide, narrow], points=pts)] == [_off(wide), _off(wide), _off(narrow), _off(narrow)]
    wider = _lanes([narrow, wide], points=pts)
    assert [o for _, o in wider] == [_off(narrow), _off(narrow), _off(wide)]


def test_the_point_behind_a_turn():
    wide, narrow = {"highway": "tertiary", "lanes": "4"}, {"highway": "tertiary", "lanes": "2"}
    east = lambda m: 14.3 + m * M / np.cos(np.radians(48.251))  # noqa: E731
    profs = {1: road_profile(wide), 2: road_profile(narrow)}
    out, _ = in_lane(_route([wide, narrow], points=[(14.3, 48.25), (14.3, 48.251), (east(80), 48.251)]), profs, set(), RoadEnds())
    assert out.points[2] == pytest.approx((east(CORNER), 48.251)) and out.point_ways[2] == 2 and out.point_nodes[2] == 0
    short, _ = in_lane(_route([wide, narrow], points=[(14.3, 48.25), (14.3, 48.251), (east(8.5), 48.251)]), profs, set(), RoadEnds())
    assert len(short.points) == 3  # the next point is as near


def test_the_change_of_lane_does_not_reach_back_around_a_corner():
    wide, narrow = {"highway": "tertiary", "lanes": "4"}, {"highway": "tertiary", "lanes": "2"}
    pts = [(14.3, 48.25), (14.3, 48.251), (14.3 + 5 * M / np.cos(np.radians(48.25)), 48.251), (14.302, 48.251)]
    assert [o for _, o in _lanes([wide, wide, narrow], points=pts)] == [_off(wide), _off(wide), _off(narrow), _off(narrow)]


def test_a_one_way_road_after_a_two_way_road_keeps_the_lane():
    """Their lines lie differently in the carriageway."""
    wide, narrow = {"highway": "tertiary", "lanes": "4"}, {"highway": "tertiary", "lanes": "2", "oneway": "yes"}
    assert _lanes([wide, narrow])[1] == (100.0, _off(wide))


def test_a_new_chain_starts_after_the_points_put_in():
    wide, narrow = {**ONE_WAY, "lanes": "3"}, {**ONE_WAY, "lanes": "2"}
    r = _route([wide, narrow, wide, narrow])
    r.breaks = [3]  # points 0-2 | 3-4
    out, offsets = in_lane(r, {i + 1: road_profile(w) for i, w in enumerate([wide, narrow, wide, narrow])}, set(), RoadEnds())
    assert [len(c) for c in out.chains()] == [4, 2] and r.breaks == [3] and len(r.points) == 5
    assert out.points[out.breaks[0]] == r.points[3]


def test_a_change_of_lane_goes_on_across_a_tile_edge():
    """The edge point had the offset of the point before it: the whole change was left to the rest of the segment."""
    r = Route(1, "27", "", {}, points=[(14.0, 48.0), (14.0, 48.004), (14.0, 48.005)], point_ways=[1, 1, 1])
    edge = (14.0, 48.003)
    offsets = [4.0, 2.0, 2.0]
    assert offsets_at([r.points[0], edge], [0, 0], r, offsets) == pytest.approx([4.0, 2.5])  # both tiles alike
    assert offsets_at([edge, r.points[1], r.points[2]], [0, 1, 2], r, offsets) == pytest.approx([2.5, 2.0, 2.0])


def test_a_point_put_in_on_a_bridge_has_the_height_between_the_samples():
    line = (np.array([[0.0, 0.0], [2.0, 0.0], [4.0, 0.0]]), np.array([10.0, 10.2, 10.4]), 0.5)
    tile = SimpleNamespace(on_road=lambda p, lift: p.copy(), from_w=np.eye(4))
    piece = SimpleNamespace(lonlat=[(0.0, 0.0), (0.8, 0.0), (4.0, 0.0)], edge_start=False, edge_end=False)
    surf = SimpleNamespace(sample=lambda x, z: np.zeros(len(x)))
    p = _route_points(tile, piece, [0, 1, 2], [7, 7, 7], {7: [line]}, {7}, set(), lambda lo, la: (lo, la), surf, 0.0)
    assert p[:, 1] == pytest.approx([10.0, 10.08, 10.4])
