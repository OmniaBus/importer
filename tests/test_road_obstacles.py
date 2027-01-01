"""tools/road_obstacles.py on small arrangements and solids."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import shapely
from shapely.geometry import box

from omniabus_importer import ground_mesh as gm

_spec = importlib.util.spec_from_file_location("road_obstacles", Path(__file__).parent.parent / "tools" / "road_obstacles.py")
ro = importlib.util.module_from_spec(_spec)
sys.modules["road_obstacles"] = ro
_spec.loader.exec_module(ro)

WALL_TOP = 1100  # mm


def _part(slit: float, top: int, reach: float = 0.0) -> gm.GroundPart:
    """A road x 0..8, z 0..20 at height 0 with a sidewalk at `top` (mm) beside it (x 8..10); a
    needle of ground, `slit` m wide at the kerb, runs from the kerb to x = `reach`."""
    pts = [(0, 0), (8, 0), (8, 10 - slit), (reach, 10), (8, 10), (8, 20), (0, 20), (10, 0), (10, 20)]
    xz = np.round(np.array(pts) * 1000).astype(np.int64)
    cls = gm.CLASSES.index

    def face(name, ring, h):
        r = np.array(ring)
        if gm._ring_area(xz[r]) < 0:
            r, h = r[::-1], h[::-1]
        return gm.Face(cls(name), [r], [np.array(h, np.int64)])

    if not slit:
        return gm.GroundPart(xz, [face("road", [0, 1, 5, 6], [0] * 4), face("sidewalk", [1, 7, 8, 5], [top] * 4)])
    return gm.GroundPart(xz, [
        face("road", [0, 1, 2, 3, 4, 5, 6], [0] * 7),
        face("sidewalk", [1, 7, 8, 5, 4, 2], [top] * 6),
        face("ground", [2, 3, 4], [top, 0, top])])


def flat(x, z):
    return np.zeros(np.shape(x))


def test_a_slit_to_a_wall_is_found_with_its_height_and_collision():
    found = ro.ground_findings(_part(0.002, WALL_TOP, reach=4.0), flat)
    assert [f["kind"] for f in found] == ["slit"]
    f = found[0]
    assert f["height"] == pytest.approx(1.1) and f["collision"] and f["class"] == "ground"
    assert f["size"] == pytest.approx(4.0 - ro.EDGE, abs=0.1) and 3.9 < f["x"] < 8 and f["z"] == pytest.approx(10, abs=0.01)


def test_a_flush_slit_has_no_collision_and_a_whole_road_no_finding():
    f, = ro.ground_findings(_part(0.002, 0, reach=4.0), flat)
    assert f["height"] == 0 and not f["collision"]
    assert ro.ground_findings(_part(0, WALL_TOP), flat) == []


def test_ground_under_an_elevated_road_triangle_at_its_level_is_bare():
    part = _part(0, WALL_TOP)
    tri = np.array([[[8.5, 1.0, 1.0], [9.5, 1.0, 2.0], [9.5, 1.0, 4.0]]])
    f, = ro.ground_findings(part, flat, ro._soup(tri))
    assert f["kind"] == "bare" and f["class"] == "sidewalk" and f["height"] == pytest.approx(0.1)
    assert ro.ground_findings(part, flat, ro._soup(tri + [0, 6.0, 0])) == []  # a bridge above it


def test_a_hole_under_an_elevated_road_is_not_bare():
    part = _part(0, WALL_TOP)  # at a tunnel portal: the game does not mesh a hole
    next(f for f in part.faces if f.cls == gm.CLASSES.index("sidewalk")).cls = gm.CLASSES.index("hole")
    tri = np.array([[[8.5, 1.0, 1.0], [9.5, 1.0, 2.0], [9.5, 1.0, 4.0]]])
    assert ro.ground_findings(part, flat, ro._soup(tri)) == []


def test_bare_patches_are_judged_one_by_one_also_beside_a_bridge_over_the_same_face():
    part = _part(0, WALL_TOP)
    patch = np.array([[[8.5, 1.0, 1.0], [9.5, 1.0, 2.0], [9.5, 1.0, 4.0]]])
    deck = np.array([[[8.0, 7.0, 6.0], [10.0, 7.0, 6.0], [10.0, 7.0, 19.0]]])  # 6 m up, larger
    f, = ro.ground_findings(part, flat, ro._soup(np.concatenate([patch, deck])))
    assert f["size"] == pytest.approx(1.0) and f["z"] < 4
    second = patch + [0, 0.05, 15.0]
    found = ro.ground_findings(part, flat, ro._soup(np.concatenate([patch, second])))
    assert sorted((f["height"], f["size"]) for f in found) == [(pytest.approx(0.05), 1.0), (pytest.approx(0.1), 1.0)]


def test_solids_count_between_the_step_and_the_bus_height_inside_the_carriageway():
    road = ro._soup(np.array([[[0, 0, 0], [8, 0, 0], [8, 0, 20.0]], [[0, 0, 0], [8, 0, 20.0], [0, 0, 20.0]]], float))
    core = shapely.buffer(box(0, 0, 8, 20), -ro.EDGE)
    wall = np.array([[[4, 0, 5], [6, 0, 5], [6, 2.0, 5.0]], [[9, 0, 5], [11, 0, 5], [11, 2.0, 5.0]],
                     [[4, 5, 9], [6, 5, 9], [6, 6.0, 9.0]], [[4, -9, 9], [6, -9, 9], [6, -8.0, 9.0]]], float)
    found = ro.solid_findings("building", *ro._sampled(wall), road, core, 0.15)
    assert [f["class"] for f in found] == ["0"]  # not beside, above or below the road
    assert found[0]["height"] == pytest.approx(2.0)
    assert len(ro.merged([{**found[0]}, {**found[0], "x": found[0]["x"] + 1, "height": 3.0}, {**found[0], "x": 50.0}])) == 2


def test_supports_and_parapets_become_points():
    deck = {"points": np.array([[0, 5, 0, 3, 4, 1], [10, 5, 0, 3, 4, 1]], float), "parapet_left": 1, "parapet_right": 0,
            "parapet_height_left": 0.0, "parapet_height_right": 0.0,
            "supports": [(1, 0, 5.0, 4.0, 0.0, -1.0, 0.0, 6.0, 1.0)]}
    pts = ro.structure_points({"decks": [deck]})
    s, _ = pts["support"]
    # heading 0: the long axis runs along z (structures._footprint)
    assert np.ptp(s[:, 2]) == pytest.approx(6.0) and np.ptp(s[:, 0]) == pytest.approx(1.0)
    assert s[:, 1].min() == -1 and s[:, 1].max() == 4
    p, _ = pts["parapet"]
    assert np.allclose(np.abs(p[:, 2]), 3.0) and sorted(set(p[:, 1])) == [5.5, 6.0]


def test_summary_tells_height_collision_and_route_apart():
    f = {"kind": "slit", "height": 0.5, "collision": True, "route": True, "lane": True}
    s = ro.summary([f, {**f, "route": False}, {**f, "height": 0.0, "collision": False}], 0.15)
    assert s == {"slit": {"all": 3, "higher": 2, "higher_solid": 2, "higher_solid_route": 1, "higher_solid_lane": 2,
                          "max": 0.5}}


def test_a_lane_is_the_strip_right_of_the_line_at_the_height_of_the_route():
    # Eastwards (+x), the lane 5 m to the right: z = +5 (south). The line climbs from 0 to 10 m.
    lanes = ro.Lanes([{"points": [[0, 0, 0], [0, 0, 0], [100, 10, 0]], "lane_offsets": [5.0, 5.0, 5.0]},
                      {"points": [[0, 0, 50]], "lane_offsets": [0.0]}])
    xz = np.array([[50, 5], [50, 6.4], [50, 6.6], [50, 0], [50, -5], [50, 5]], float)
    y = np.array([5, 5, 5, 5, 5, 11], float)  # the last: a road on a bridge above
    assert lanes.on(xz, y).tolist() == [True, True, False, False, False, False]
    assert not ro.Lanes([]).on(xz, y).any()


def test_a_solid_is_in_a_lane_or_only_on_the_carriageway():
    road = ro._soup(np.array([[[0, 0, 0], [20, 0, 0], [20, 0, 20.0]], [[0, 0, 0], [20, 0, 20.0], [0, 0, 20.0]]], float))
    core = shapely.buffer(box(0, 0, 20, 20), -ro.EDGE)
    lanes = ro.Lanes([{"points": [[0, 0, 5], [20, 0, 5]], "lane_offsets": [5.0, 5.0]}])
    wall = np.array([[[9, 0, 10], [11, 0, 10], [11, 2.0, 10]], [[9, 0, 4], [11, 0, 4], [11, 2.0, 4]]], float)
    found = ro.solid_findings("building", *ro._sampled(wall), road, core, 0.15, lanes)
    assert {f["class"]: f["lane"] for f in found} == {"0": True, "1": False}
    hit = next(f for f in found if f["lane"])
    both = ro.merged([hit, {**hit, "height": 3.0, "lane": False}])
    assert [(f["height"], f["lane"]) for f in both] == [(hit["height"], True)]  # a higher part is beside the lane


def test_only_routes_on_tracks_are_trams(monkeypatch, tmp_path):
    import json
    line = [[float(x), 0.0, 0.0] for x in range(0, 50, 5)]
    beside = [[x, y, 8.0] for x, y, _ in line]
    tiles = {"a": {"routes": [{"osm_relation": 1, "ref": "33", "points": line, "lane_offsets": [0.0, 1.5]},  # over tram tracks
                              {"osm_relation": 2, "ref": "50", "points": line, "lane_offsets": [0.0]},
                              {"osm_relation": 3, "ref": "603", "points": beside, "lane_offsets": [0.0]}]},  # one-lane roads
             "b": {"routes": [{"osm_relation": 1, "ref": "33", "points": line, "lane_offsets": [0.0]}]}, "c": {}}
    for k in tiles:
        (tmp_path / k).mkdir()
        (tmp_path / k / "tile.json.zst").touch()
    (tmp_path / "a" / "rail.bin.zst").touch()
    monkeypatch.setattr(ro, "part", lambda region, key, name: json.dumps(tiles[key]).encode())
    monkeypatch.setattr(ro.rail, "unpack", lambda raw: {"tracks": [{"points": np.array(line)}]})
    assert ro.bus_routes(tmp_path, ["a", "b", "c", "not on disk"]) == ({1, 3}, {"50"})


def test_ground_over_a_lane_counts_wherever_its_highest_place_is():
    part = _part(0, WALL_TOP)  # the sidewalk x 8..10 at 1.1 m
    tri = np.array([[[8, 0.9, 0.5], [10, 0.9, 0.5], [10, 0.9, 3]], [[8, 0.9, 0.5], [10, 0.9, 3], [8, 0.9, 3]],
                    [[8, 0.8, 3], [10, 0.8, 3], [10, 0.8, 4.5]], [[8, 0.8, 3], [10, 0.8, 4.5], [8, 0.8, 4.5]]])
    lane = lambda y: ro.Lanes([{"points": [[0, y, 1], [20, y, 1]], "lane_offsets": [0.0, 0.0]}])
    f, = ro.ground_findings(part, flat, ro._soup(tri), lane(0.9))
    assert f["lane"] and f["height"] == pytest.approx(0.2)  # 0.3 m is beside the lane
    f, = ro.ground_findings(part, flat, ro._soup(tri), lane(9.0))
    assert not f["lane"] and f["height"] == pytest.approx(0.3)


def test_a_flush_part_in_the_lane_does_not_hide_a_high_part_beside_it():
    part = _part(0, WALL_TOP)
    tri = np.array([[[8, 1.1, 0.5], [10, 1.1, 0.5], [10, 1.1, 3]], [[8, 1.1, 0.5], [10, 1.1, 3], [8, 1.1, 3]],
                    [[8, 0.8, 3], [10, 0.8, 3], [10, 0.8, 4.5]], [[8, 0.8, 3], [10, 0.8, 4.5], [8, 0.8, 4.5]]])
    f, = ro.ground_findings(part, flat, ro._soup(tri), ro.Lanes([{"points": [[0, 1, 0.5], [20, 1, 0.5]], "lane_offsets": [0, 0]}]))
    assert f["height"] == pytest.approx(0.3) and not f["lane"]
    assert ro.summary([{**f, "route": True}], 0.15)["bare"]["higher_solid"] == 1


def test_the_place_of_a_patch_in_a_lane_lies_in_the_lane():
    part = _part(0, WALL_TOP)
    tri = np.array([[[8, 0.8, 0], [10, 0.8, 0], [10, 0.8, 5]], [[8, 0.8, 0], [10, 0.8, 5], [8, 0.8, 5]]])
    f, = ro.ground_findings(part, flat, ro._soup(tri), ro.Lanes([{"points": [[0, 1, -1], [20, 1, -1]], "lane_offsets": [0, 0]}]))
    assert f["lane"] and 0 <= f["z"] <= 0.5


def test_lanes_on_a_slope_and_over_themselves():
    # 6 % uphill, then a loop back over the start, 8 m higher.
    lanes = ro.Lanes([{"points": [[0, 0, 0], [60, 3.6, 0], [60, 5, 40], [30, 8, 40], [30, 8, -40]], "lane_offsets": [0.0] * 5}])
    slit = np.array([shapely.LineString([(0, 0), (60, 0)])], dtype=object)
    assert lanes.over(slit, np.array([0.0]), np.array([3.6]))[0]
    at = np.array([[30.0, 0.0]] * 3)
    assert lanes.on(at, np.array([1.8, 8.0, 5.0])).tolist() == [True, True, False]


def test_a_slit_is_in_a_lane_that_crosses_it():
    lane = lambda z: ro.Lanes([{"points": [[2, 0, z], [6, 0, z]], "lane_offsets": [0.0, 0.0]}])
    assert [f["lane"] for z in (10, 3) for f in ro.ground_findings(_part(0.02, WALL_TOP), flat, None, lane(z))] == [True, False]


def test_where_the_lane_moves_over_both_ways_of_doing_it_count():
    lanes = ro.Lanes([{"points": [[0, 0, 0], [100, 0, 0], [200, 0, 0]], "lane_offsets": [0.0, 6.0, 6.0]}])
    xz = np.array([[50, 0], [50, 3], [99, 0], [99, 6], [150, 6], [150, 0], [20, 6]], float)
    assert lanes.on(xz, np.zeros(7)).tolist() == [True, True, True, True, True, False, False]
