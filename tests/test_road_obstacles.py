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
    assert f["size"] == pytest.approx(1.0) and f["z"] <= 4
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


def _terrain_part(size: int = 20) -> gm.GroundPart:
    """One face of open ground, 0..size, that follows the heightfield."""
    xz = np.array([(0, 0), (size, 0), (size, size), (0, size)], np.int64) * 1000
    return gm.GroundPart(xz, [gm.Face(gm.CLASSES.index("ground"), [np.arange(4)], [np.full(4, gm.HEIGHTFIELD)])])


GRID = np.arange(0, 21.0, 2), np.arange(0, 21.0, 2)


def _strip(y0: float, y1: float, x1: float = 20.0) -> np.ndarray:
    """A road x 0..x1, z 4..8 from height `y0` to `y1`."""
    return np.array([[[0, y0, 4], [x1, y1, 4], [x1, y1, 8]], [[0, y0, 4], [x1, y1, 8], [0, y0, 8]]], float)


def test_a_step_at_one_end_of_a_part_in_the_lane_is_found():
    # The road sinks 0.6 m into the flat ground: the middle of its long triangles is 0.3 m deep.
    lane = ro.Lanes([{"points": [[0, 0, 6], [20, -0.6, 6]], "lane_offsets": [0, 0]}])
    f, = ro.ground_findings(_terrain_part(), flat, ro._soup(_strip(0.2, -0.6)), lane, 0.15, GRID)
    assert f["lane"] and f["height"] == pytest.approx(0.6) and f["x"] == pytest.approx(20)


def test_ground_far_above_a_road_is_a_step_only_where_the_road_comes_out_of_it():
    f, = ro.ground_findings(_terrain_part(), flat, ro._soup(_strip(0.0, -2.0)), None, 0.15, GRID)
    assert f["height"] == pytest.approx(2.0)
    assert ro.ground_findings(_terrain_part(), flat, ro._soup(_strip(-1.0, -2.0)), None, 0.15, GRID) == []


def test_a_road_flush_with_sloping_ground_has_no_step():
    slope = lambda x, z: 0.1 * np.asarray(x, float)
    part = _terrain_part()
    # A corner with an explicit height in the slope, as beside a kerb: it holds for that corner only.
    part.faces[0].heights[0][0] = 0
    f, = ro.ground_findings(part, slope, ro._soup(_strip(0.0, 2.0)), None, 0.15, GRID)
    assert f["height"] == pytest.approx(0, abs=0.002) and f["size"] == pytest.approx(80)


def test_ground_meshed_in_blocks_is_the_whole_mesh(monkeypatch):
    monkeypatch.setattr(ro, "BLOCK", 3)
    wavy = lambda x, z: 0.3 * np.sin(np.asarray(x, float)) + 0.2 * np.cos(np.asarray(z, float))
    part = _part(0, 300)  # road and sidewalk (x 0..10), then ground pinned to the sidewalk's edge
    part.xz = np.concatenate([part.xz, [[20000, 0], [20000, 20000]]])
    # ... in two faces that meet on a grid line and block edge (z = 6), a part of it with explicit heights.
    part.xz = np.concatenate([part.xz, [[10000, 6000], [20000, 6000], [13000, 6000], [17000, 6000]]])
    walk = part.faces[1]
    i = int(np.nonzero((walk.rings[0] == 7) | (walk.rings[0] == 8))[0][0])
    walk.rings[0], walk.heights[0] = np.insert(walk.rings[0], i + 1, 11), np.insert(walk.heights[0], i + 1, 300)
    free = gm.HEIGHTFIELD
    part.faces += [gm.Face(gm.CLASSES.index("ground"), [np.array(r)], [np.array(h)])
                   for r, h in (([7, 9, 12, 14, 13, 11], [300, free, free, 2000, 2000, 300]),
                                ([11, 13, 14, 12, 10, 8], [300, 2000, 2000, free, free, 300]))]
    road = ro._soup(_strip(0.0, 0.0))
    tri, cls = ro.ground_under(part, np.array([part.polygon(f) for f in part.faces], dtype=object), wavy, GRID, road)
    whole = gm.mesh(part, wavy, *GRID)
    name = gm.CLASSES.index("ground")
    # Along the grid lines: how the mesher halves a cell is its own business.
    at = np.random.default_rng(0).uniform([10, 4], [20, 8], (300, 2))
    at[::2, 1], at[1::2, 0] = 2 * np.round(at[::2, 1] / 2), 2 * np.round(at[1::2, 0] / 2)
    a = ro._soup(tri[cls == name]).heights(at, nearest=False)
    b = gm.Soup(whole.verts, whole.tris[whole.cls == name]).heights(at, nearest=False)
    assert np.isfinite(b).all() and np.abs(a - b).max() < 0.002


def test_the_lane_is_compared_with_the_road_all_along_a_long_piece():
    lanes = ro.Lanes([{"points": [[16, 1.6, 6], [20, 2.0, 6]], "lane_offsets": [0, 0]}])
    tri = ro._soup(_strip(0.0, 2.0)).polys
    assert lanes.cut(tri[:1], np.array([0.0]), np.array([2.0]))[0] is not None
    assert lanes.cut(tri[:1], np.array([0.0]), np.array([0.5]))[0] is None


def test_a_slit_on_a_slope_is_in_the_lane_at_any_of_its_heights():
    part = _part(0.02, WALL_TOP)
    road = next(f for f in part.faces if f.cls == gm.CLASSES.index("road"))
    # The slit's end in the road is 4 m lower than its end at the kerb.
    road.heights[0][[int(np.nonzero(road.rings[0] == i)[0][0]) for i in (2, 4)]] = 4000
    for y, on in ((0.0, True), (4.0, True), (6.0, False)):
        lanes = ro.Lanes([{"points": [[2, y, 10], [6, y, 10]], "lane_offsets": [0.0, 0.0]}])
        f, = [f for f in ro.ground_findings(part, flat, None, lanes) if f["kind"] == "slit"]
        assert f["lane"] == on, y


def test_the_step_decides_between_a_place_in_the_lane_and_a_higher_one_beside_it():
    part = _part(0, WALL_TOP)
    tri = np.array([[[8, 0.9, 0.5], [10, 0.9, 0.5], [10, 0.9, 3]], [[8, 0.9, 0.5], [10, 0.9, 3], [8, 0.9, 3]],
                    [[8, 0.8, 3], [10, 0.8, 3], [10, 0.8, 4.5]], [[8, 0.8, 3], [10, 0.8, 4.5], [8, 0.8, 4.5]]])
    lane = ro.Lanes([{"points": [[0, 0.9, 1], [20, 0.9, 1]], "lane_offsets": [0.0, 0.0]}])
    for step, on in ((0.15, True), (0.25, False)):
        f, = ro.ground_findings(part, flat, ro._soup(tri), lane, step)
        assert f["lane"] == on and f["height"] == pytest.approx(0.2 if on else 0.3)


def test_a_lane_high_over_the_low_end_of_a_long_piece_counts():
    part = _part(0, WALL_TOP)  # the sidewalk at 1.1 m is two triangles, 20 m long
    tri = np.array([[[8, 1.1, 0], [10, 1.1, 0], [10, -1.9, 20]], [[8, 1.1, 0], [10, -1.9, 20], [8, -1.9, 20]]], float)
    lane = ro.Lanes([{"points": [[0, -0.4, 10], [20, -0.4, 10]], "lane_offsets": [0.0, 0.0]}])
    f, = ro.ground_findings(part, flat, ro._soup(tri), lane)
    assert f["lane"] and f["height"] == pytest.approx(1.1 + 0.4 + 0.15 * ro.LANE_HALF, abs=0.01)


def test_a_tile_is_scanned_with_the_step_and_grid_asked_for(monkeypatch, tmp_path):
    import json
    meta = {"terrain": {"width": 3, "depth": 2, "offset": 0, "step": 1, "spacing": 2.0, "min_x": -2.0, "min_z": -1.0}}
    (tmp_path / "14/8842/5675").mkdir(parents=True)
    (tmp_path / "14/8842/5675/terrain.bin.zst").write_bytes(b"")
    monkeypatch.setattr(ro, "part", lambda region, key, name: json.dumps(meta).encode() if name == "tile.json" else b"")
    monkeypatch.setattr(ro.heightfield, "unpack", lambda blob, w, d: np.zeros((d, w), np.int16))
    monkeypatch.setattr(ro.trimesh, "load", lambda *a, **k: None)
    monkeypatch.setattr(ro, "_triangles", lambda scene, prefix: np.zeros((0, 3, 3)))
    monkeypatch.setattr(ro.gm.GroundPart, "decode", staticmethod(lambda blob: None))
    asked = []
    monkeypatch.setattr(ro, "ground_findings", lambda g, terrain, elevated, lanes, step, grid: asked.append((step, grid)) or [])
    assert ro.scan_tile((str(tmp_path), "14/8842/5675", ["ground.bin"], 0.4, set())) == []
    (step, grid), = asked
    assert step == 0.4 and grid[0].tolist() == [-2, 0, 2] and grid[1].tolist() == [-1, 1]


def test_a_road_that_goes_deep_under_the_ground_is_bare_as_far_as_a_bus_is_high():
    f, = ro.ground_findings(_terrain_part(), flat, ro._soup(_strip(0.0, -8.0)), None, 0.15, GRID)
    # 40 cm per metre: at 3.2 m the road has gone 8 m; the patch ends with that cell of the ground.
    assert 2.5 < f["height"] < ro.BUS_HEIGHT and 8 * 4 <= f["size"] <= 10 * 4
    # The same in the lane, which runs along it.
    lane = ro.Lanes([{"points": [[0, 0, 6], [20, -8, 6]], "lane_offsets": [0, 0]}])
    f, = ro.ground_findings(_terrain_part(), flat, ro._soup(_strip(0.0, -8.0)), lane, 0.15, GRID)
    assert f["lane"] and 2.5 < f["height"] < ro.BUS_HEIGHT


def test_a_wall_of_ground_with_no_corner_at_bus_height_is_still_a_step():
    part = _part(0, WALL_TOP)
    # A steep piece of road within one triangle of the sidewalk: corners 0.2 and 10 m below it, none between.
    road = ro._soup(np.array([[[8.5, 0.9, 0.2], [9.5, 0.9, 0.2], [9.0, -8.9, 1.2]]]))
    lane = ro.Lanes([{"points": [[9, 0.9, 0.2], [9, -8.9, 1.2]], "lane_offsets": [0, 0]}])
    for lanes in (None, lane):
        for step, height in ((0.15, 0.2), (0.3, 10.0)):
            f, = ro.ground_findings(part, flat, road, lanes, step)
            assert f["height"] == pytest.approx(height) and f["lane"] == (lanes is not None)


def test_a_decided_face_is_cut_where_the_grid_lines_cross_its_outline():
    # A bent sidewalk strip: which corners its triangles join depends on the points on its outline.
    part = gm.GroundPart(np.array([(0, 0), (19000, 0), (19000, 19000), (16000, 19000), (16000, 3000), (0, 3000)], np.int64), [])
    part.faces.append(gm.Face(gm.CLASSES.index("sidewalk"), [np.arange(6)], [np.array([0, 3000, 1000, 2500, 0, 2000])]))
    road = ro._soup(np.array([[[0, 1, 0], [20, 1, 0], [20, 1, 20]], [[0, 1, 0], [20, 1, 20], [0, 1, 20]]], float))
    tri, _ = ro.ground_under(part, np.array([part.polygon(f) for f in part.faces], dtype=object), flat, GRID, road)
    whole = gm.mesh(part, flat, *GRID)
    at = np.random.default_rng(0).uniform([0, 0], [19, 3], (200, 2))
    a = ro._soup(tri).heights(at, nearest=False)
    b = gm.Soup(whole.verts, whole.tris[whole.cls == gm.CLASSES.index("sidewalk")]).heights(at, nearest=False)
    assert np.isfinite(b).all() and np.abs(a - b).max() < 0.002
