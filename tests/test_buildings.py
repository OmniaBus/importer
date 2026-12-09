import numpy as np
import shapely
from shapely.geometry import Polygon

from shapely.geometry import LineString

from omniabus_importer.buildings import (Passage, building_mesh, building_spec, colours, facade_uv, is_passage,
                                        is_shop_poi, neighbour_passage_faces, passage_clearance, passage_for_way,
                                        passage_wall_faces, passage_zones, shopfront_faces, split_footprint)
from omniabus_importer.nearest import NearestEdge

SQUARE = Polygon([(0, 0), (10, 0), (10, 8), (0, 8)])


def test_heights_from_levels_height_and_defaults():
    assert building_spec(1, {"building": "apartments", "building:levels": "5", "roof:shape": "flat"}, SQUARE).height == 15.0
    assert building_spec(2, {"building": "yes", "height": "12", "roof:shape": "flat"}, SQUARE).height == 12.0
    assert building_spec(3, {"building": "house"}, SQUARE).height == 6.0
    assert building_spec(4, {"building": "garage"}, SQUARE).height == 3.0
    assert building_spec(5, {"building": "yes"}, Polygon([(0, 0), (1, 0), (1, 1)])) is None


def test_houses_get_gabled_roofs_flat_roofs_stay_flat():
    assert building_spec(1, {"building": "house"}, SQUARE).gabled
    assert not building_spec(2, {"building": "apartments"}, SQUARE).gabled
    assert not building_spec(3, {"building": "house", "roof:shape": "flat"}, SQUARE).gabled
    l_shape = Polygon([(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)])
    assert not building_spec(4, {"building": "house"}, l_shape).gabled  # not rectangular


def test_meshes_face_outwards_and_sit_on_the_ground():
    spec = building_spec(7, {"building": "house"}, SQUARE)
    walls, roof = building_mesh(spec, base=100.0)
    assert np.isclose(walls.vertices[:, 1].min(), 99.5)
    assert np.isclose(walls.vertices[:, 1].max(), 106.0)
    assert walls.volume > 0, "outward-facing closed mesh has positive volume"
    top = walls.face_normals[np.isclose(walls.triangles_center[:, 1], 106.0)]
    assert np.all(top[:, 1] > 0.99)
    assert roof is not None and roof.vertices[:, 1].max() > 106.0
    centre = np.array([5.0, 106.0, 4.0])
    assert np.all(np.einsum("ij,ij->i", roof.face_normals, roof.triangles_center - centre) > 0)


def test_colours_are_deterministic():
    assert colours(123, True) == colours(123, True)


def test_levels_and_facade_uv():
    assert building_spec(1, {"building": "apartments", "building:levels": "5"}, SQUARE).levels == 5
    assert building_spec(2, {"building": "house"}, SQUARE).levels == 2
    assert building_spec(3, {"building": "yes", "height": "12", "roof:shape": "flat"}, SQUARE).levels == 4
    uv = facade_uv(3, 262.5, 5, 277.5)
    assert np.allclose(uv[0], [5762.5, 277.5])
    levels, rest = divmod(uv[0, 0], 1000.0)
    assert levels == 5 and np.isclose(rest - 500.0, 262.5)
    # Blind walls (passage sides): eave below the ground, so the shader draws no window row or cornice.
    uv = facade_uv(3, 262.5, 5, 277.5, blind=np.array([False, True, False]))
    assert np.allclose(uv[:, 1], [277.5, 261.5, 277.5])
    assert np.allclose(uv[:, 0], 5762.5)


def test_shop_fronts_only_on_the_road_side():
    walls, _ = building_mesh(building_spec(9, {"building": "retail", "roof:shape": "flat"}, SQUARE), base=0.0)
    road = LineString([(-20.0, -5.0), (30.0, -5.0)])  # runs along the z = 0 side, 5 m away
    mask = shopfront_faces(walls, road)
    fronts = walls.face_normals[mask]
    assert len(fronts) > 0
    assert np.all(fronts[:, 2] < -0.9)  # only the wall facing -z (towards the road)
    assert is_shop_poi({"shop": "bakery"}) and is_shop_poi({"amenity": "cafe"})
    assert not is_shop_poi({"amenity": "bench"})


# --- building passages -------------------------------------------------------------------------

BLOCK = Polygon([(0, 0), (20, 0), (20, 12), (0, 12)])  # 5 levels: 15 m


def _block(passages=()):
    spec = building_spec(9, {"building": "apartments", "building:levels": "5", "roof:shape": "flat"}, BLOCK)
    return building_mesh(spec, base=100.0, passages=passages)[0]


def _passage(clearance=3.5, half=1.5, floor=100.0, line=((-3, 6), (23, 6))):
    return Passage(1, LineString(line), half, clearance, floor)


def _hits(mesh, origin, direction):
    """Sorted distances along the ray to every triangle it crosses (Moeller-Trumbore, no rtree)."""
    o, d = np.array(origin, float), np.array(direction, float)
    tri = mesh.triangles
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    pv = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, pv)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    tv = o - tri[:, 0]
    u = np.einsum("ij,ij->i", tv, pv) * inv
    qv = np.cross(tv, e1)
    v = (qv @ d) * inv
    t = np.einsum("ij,ij->i", e2, qv) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-9)
    return sorted(set(np.round(t[hit], 6)))


def test_no_passages_leaves_the_mesh_unchanged():
    spec = building_spec(9, {"building": "apartments", "building:levels": "5", "roof:shape": "flat"}, BLOCK)
    a, _ = building_mesh(spec, base=100.0)
    b, _ = building_mesh(spec, base=100.0, passages=[])
    assert np.array_equal(a.vertices, b.vertices) and np.array_equal(a.faces, b.faces)


def test_passage_opens_both_walls_and_keeps_the_wall_above():
    walls = _block([_passage()])
    # A ray along the passage at head height meets no wall; at 4 m (above the 3.5 m opening) it does.
    assert len(_hits(walls, [-5, 101.5, 6], [1, 0, 0])) == 0
    assert len(_hits(walls, [-5, 104.0, 6], [1, 0, 0])) == 2
    # Beside the opening the wall is still closed (ground-floor height, 3 m off the axis).
    assert len(_hits(walls, [-5, 101.5, 9], [1, 0, 0])) == 2


def test_passage_has_side_walls_and_a_ceiling_at_the_clearance():
    walls = _block([_passage()])
    up = _hits(walls, [10, 100.2, 6], [0, 1, 0])
    assert np.isclose(100.2 + up[0], 103.5), "ceiling at floor + clearance"
    sides = _hits(walls, [10, 101.5, 6], [0, 0, 1])
    assert np.isclose(6 + sides[0], 7.5), "side wall at half width"
    assert walls.volume > 0


def test_passage_ceiling_follows_floor_and_height_limit():
    # Floor on a slope 1 m above the base: ceiling is relative to the floor.
    walls = _block([_passage(floor=101.0)])
    assert np.isclose(101.2 + _hits(walls, [10, 101.2, 6], [0, 1, 0])[0], 104.5)
    # A low building (3 m) cannot be driven through at 3.5 m: clearance is capped under the roof,
    # and a passage that would leave less than 2.2 m is skipped.
    spec = building_spec(9, {"building": "garage", "height": "3", "roof:shape": "flat"}, BLOCK)
    walls, _ = building_mesh(spec, base=100.0, passages=[_passage(floor=100.0)])
    assert np.isclose(100.2 + _hits(walls, [10, 100.2, 6], [0, 1, 0])[0], 102.6)
    spec = building_spec(9, {"building": "garage", "height": "2.4", "roof:shape": "flat"}, BLOCK)
    walls, _ = building_mesh(spec, base=100.0, passages=[_passage()])
    assert len(_hits(walls, [-5, 101.0, 6], [1, 0, 0])) == 2, "stays closed"


def test_passage_not_reaching_the_outside_or_missing_the_building_is_ignored():
    inside = Passage(1, LineString([(8, 4), (12, 4)]), 1.5, 3.5, 100.0)
    away = _passage(line=((-3, 30), (23, 30)))
    for p in (inside, away):
        walls = _block([p])
        assert len(_hits(walls, [-5, 101.5, 6], [1, 0, 0])) == 2


def test_dead_end_passage_is_open_on_one_side_only():
    walls = _block([_passage(line=((-3, 6), (10, 6)))])
    assert _hits(walls, [-5, 101.5, 6], [1, 0, 0])[0] == 15.0, "the passage ends at x = 10"


def test_crossing_passages_and_determinism():
    a = _passage()
    b = Passage(2, LineString([(10, -3), (10, 15)]), 1.5, 4.0, 100.0)
    w1, w2 = _block([a, b]), _block([a, b])
    assert np.array_equal(w1.vertices, w2.vertices)
    assert len(_hits(w1, [10, 101.5, -5], [0, 0, 1])) == 0
    assert len(_hits(w1, [-5, 101.5, 6], [1, 0, 0])) == 0


def test_passage_in_a_building_with_a_courtyard_and_a_gabled_roof():
    # Ring block with a courtyard (hole x 6..14, z 4..8); the passage crosses the south wing from
    # outside into the courtyard: the courtyard wall above the opening is kept as well.
    ring = Polygon([(0, 0), (20, 0), (20, 12), (0, 12)], [[(6, 4), (14, 4), (14, 8), (6, 8)]])
    spec = building_spec(9, {"building": "house"}, ring)
    line = LineString([(10, -3), (10, 5)])
    walls, roof = building_mesh(spec, base=100.0, passages=[Passage(1, line, 1.5, 3.5, 100.0)])
    assert roof is not None
    assert _hits(walls, [10, 101.5, -5], [0, 0, 1])[0] == 13.0, "open through the south wing, first wall is the north wing"
    assert len(_hits(walls, [10, 104.0, -5], [0, 0, 1])) >= 2, "wall above the 3.5 m opening"
    assert _hits(walls, [10, 104.0, 3.0], [0, 0, 1])[0] == 1.0, "courtyard wall (z = 4) above the opening is kept"
    assert len(_hits(walls, [4, 101.5, -5], [0, 0, 1])) >= 2, "wall beside the opening"


def test_crossing_passages_with_different_ceilings_share_one_ceiling():
    low = Passage(1, LineString([(-3, 6), (23, 6)]), 1.5, 2.6, 100.0)
    high = Passage(2, LineString([(10, -3), (10, 15)]), 1.5, 4.5, 100.0)
    walls = _block([low, high])
    for z in (2, 6, 10):
        assert np.isclose(100.2 + _hits(walls, [10, 100.2, z], [0, 1, 0])[0], 104.5), "one ceiling, no step"
    assert np.isclose(walls.volume, _block([high, low]).volume), "order does not matter"


def test_footway_beside_a_bus_passage_does_not_lower_it():
    bus = Passage(1, LineString([(-3, 6), (23, 6)]), 2.0, 4.0, 100.0)
    footway = Passage(2, LineString([(-3, 7.5), (23, 7.5)]), 1.0, 2.5, 100.0)  # overlaps the bus corridor
    walls = _block([bus, footway])
    assert np.isclose(100.2 + _hits(walls, [10, 100.2, 5], [0, 1, 0])[0], 104.0), "bus clearance kept along its whole length"
    assert np.isclose(100.2 + _hits(walls, [2, 100.2, 6], [0, 1, 0])[0], 104.0)


def test_shop_fronts_skip_the_side_walls_of_a_passage():
    spec = building_spec(9, {"building": "apartments", "building:levels": "5", "roof:shape": "flat"}, BLOCK)
    walls, _ = building_mesh(spec, base=100.0, passages=[_passage()])
    roads = LineString([(-20, 6), (40, 6)])  # runs along the passage axis, beside its side walls
    assert shopfront_faces(walls, roads).any(), "without the outline the side walls count"
    assert not shopfront_faces(walls, roads, outline=spec.footprint.boundary).any()


def test_clearance_rules():
    assert passage_clearance({}, "road") == 3.5
    assert passage_clearance({}, "bus") == 4.0
    assert passage_clearance({}, "footway") == 2.5
    assert passage_clearance({"maxheight": "2.9"}, "road") == 2.9
    assert passage_clearance({"maxheight": "3.2 m", "height": "5"}, "road") == 3.2
    assert passage_clearance({"height": "4,5"}, "footway") == 4.5
    assert passage_clearance({"maxheight": "default"}, "road") == 3.5
    assert passage_clearance({"maxheight": "1.2"}, "road") == 2.2, "clamped to a sane minimum"


def test_passage_for_way_kinds():
    xz = np.array([[0.0, 0.0], [10.0, 0.0]])
    tags = {"highway": "service", "tunnel": "building_passage"}
    assert is_passage(tags) and not is_passage({"highway": "service"}) and not is_passage({"tunnel": "building_passage"})
    road = passage_for_way(5, tags, xz, 100.0)
    assert road.clearance == 3.5 and road.half_width >= 1.0
    bus = passage_for_way(5, tags, xz, 100.0, bus=True)
    assert bus.clearance == 4.0 and bus.half_width >= 2.0
    foot = passage_for_way(6, {"highway": "footway", "tunnel": "building_passage"}, xz, 100.0)
    assert foot.clearance == 2.5 and foot.half_width < road.half_width + 1
    assert passage_for_way(7, {"highway": "proposed"}, xz, 100.0) is None


def test_passage_ending_on_a_wall_vertex_leaves_no_sliver_of_wall():
    # Real case (Linz, way 144463170): both way nodes are vertices of the footprint ring, the
    # walls are oblique to the way. No wall face may remain across the opening.
    poly = Polygon([(-16.46, -4.41), (-12.05, -10.12), (-11.05, -11.41), (-5.0, -2.18), (-3.66, -3.9), (-2.55, -5.35),
                    (-3.41, -0.96), (-20.0, 4.0)]).buffer(0)
    line = LineString([(-12.05, -10.12), (-3.66, -3.9)])
    spec = building_spec(9, {"building": "apartments", "building:levels": "5", "roof:shape": "flat"}, poly)
    walls, _ = building_mesh(spec, base=0.0, passages=[Passage(1, line, 1.75, 3.5, 0.0)])
    d = np.array([8.39, 6.22]) / np.hypot(8.39, 6.22)
    assert _hits(walls, [-12.05 - 8 * d[0], 1.5, -10.12 - 8 * d[1]], [d[0], 0, d[1]]) == [], "open at both ends"


def test_passage_side_walls_are_blind_and_the_facades_are_not():
    walls = _block([_passage()])
    blind = passage_wall_faces(walls, BLOCK.boundary)
    centres = walls.triangles_center
    assert blind.any()
    # Side walls at z = 6 +- 1.5 inside the building; the outer walls (incl. above the opening) keep windows.
    assert np.allclose(np.abs(centres[blind][:, 2] - 6.0), 1.5)
    assert np.all((centres[blind][:, 0] > 0) & (centres[blind][:, 0] < 20))
    facade = (np.abs(walls.face_normals[:, 1]) < 0.3) & ~blind
    on_outline = (np.isclose(centres[:, 0], 0) | np.isclose(centres[:, 0], 20)
                  | np.isclose(centres[:, 2], 0) | np.isclose(centres[:, 2], 12))
    assert np.all(on_outline[facade])
    assert not passage_wall_faces(_block(), BLOCK.boundary).any(), "no passage, no blind walls"


def test_passage_zones_follow_the_cut():
    zones = passage_zones(BLOCK, [_passage()], 115.0)
    assert len(zones) == 1
    assert zones[0].region.bounds == (0.0, 4.5, 20.0, 7.5), "what is cut"
    assert zones[0].area.bounds == (-1.0, 4.5, 21.0, 7.5), "candidate walls up to 1 m past the building"
    assert passage_zones(BLOCK, [_passage()], 102.4) == [], "too low to be cut: no zone"
    assert passage_zones(BLOCK, [_passage(line=((-3, 30), (23, 30)))], 115.0) == []


def _neighbour_blind(cut: Polygon, passage: Passage, neighbour: Polygon):
    """Centres (x, z) of the neighbour's blind wall faces and of its other vertical faces."""
    zones = passage_zones(cut, [passage], 115.0)
    spec = building_spec(8, {"building": "apartments", "building:levels": "5", "roof:shape": "flat"},
                         split_footprint(neighbour, zones))
    walls = building_mesh(spec, base=100.0)[0]
    blind = neighbour_passage_faces(walls, zones)
    vertical = np.abs(walls.face_normals[:, 1]) < 0.3
    return walls.triangles_center[blind][:, [0, 2]], walls.triangles_center[vertical & ~blind][:, [0, 2]]


def test_neighbour_wall_is_blind_exactly_along_the_passage():
    # The way runs 1.3 m from the block's north wall (z = 12); the neighbour's wall (z = 12.2) is
    # longer than the block on both sides and stands inside the corridor (half width 1.5).
    blind, other = _neighbour_blind(BLOCK, _passage(line=((-3, 10.7), (23, 10.7))),
                                    Polygon([(-8, 12.2), (28, 12.2), (28, 20), (-8, 20)]))
    assert len(blind) and np.allclose(blind[:, 1], 12.2)
    assert blind[:, 0].min() > 0 and blind[:, 0].max() < 20, "only along the block, not past the mouths"
    wall = other[np.isclose(other[:, 1], 12.2)]
    assert np.any(wall[:, 0] < 0) and np.any(wall[:, 0] > 20), "the rest of that wall keeps its windows"


def test_neighbour_wall_at_an_oblique_passage_mouth():
    # A parallelogram block (45 degree end walls); the blind part of the neighbour's wall ends where
    # the block's slanted walls meet it, not where a cut square to the way would.
    rhombus = Polygon([(0, 0), (20, 0), (32, 12), (12, 12)])
    blind, other = _neighbour_blind(rhombus, _passage(line=((-3, 10.7), (40, 10.7))),
                                    Polygon([(0, 12.2), (45, 12.2), (45, 20), (0, 20)]))
    assert len(blind)
    assert blind[:, 0].min() > 11.5 and blind[:, 0].max() < 32.5
    wall = other[np.isclose(other[:, 1], 12.2)]
    assert np.any(wall[:, 0] < 11.5) and np.any(wall[:, 0] > 32.5)


def test_neighbour_wall_when_the_way_ends_just_inside_the_walls():
    # The way stops 0.5 m short of both end walls; the cut (and the blind wall) still spans the block.
    blind, other = _neighbour_blind(BLOCK, _passage(line=((0.5, 10.7), (19.5, 10.7))),
                                    Polygon([(0, 12.2), (20, 12.2), (20, 20), (0, 20)]))
    assert len(blind) == 2 and np.allclose(blind[:, 1], 12.2), "the whole wall, not split 0.5 m short"
    assert not np.any(np.isclose(other[:, 1], 12.2))


def test_split_footprint_adds_vertices_next_to_the_cut_corners():
    zones = passage_zones(BLOCK, [_passage(line=((-3, 10.7), (23, 10.7)))], 115.0)
    neighbour = Polygon([(-8, 12.2), (28, 12.2), (28, 20), (-8, 20)])
    split = split_footprint(neighbour, zones)
    assert split.equals(neighbour)
    added = {tuple(np.round(c, 6)) for c in split.exterior.coords} - {tuple(c) for c in neighbour.exterior.coords}
    assert added == {(0.0, 12.2), (20.0, 12.2)}
    far = Polygon([(-8, 30), (28, 30), (28, 40), (-8, 40)])
    assert list(split_footprint(far, zones).exterior.coords) == list(far.exterior.coords)


def test_shopfront_faces_with_a_road_index_are_the_same():
    rng = np.random.default_rng(5)
    roads = shapely.union_all([LineString(rng.random((4, 2)) * 120 - 60) for _ in range(12)])
    fronts = 0
    for k in range(20):
        x, z = rng.random(2) * 80 - 40
        spec = building_spec(k, {"building": "retail"}, Polygon([(x, z), (x + 12, z), (x + 12, z + 9), (x, z + 9)]))
        walls, _ = building_mesh(spec, base=300.0)
        want = shopfront_faces(walls, roads)
        assert np.array_equal(shopfront_faces(walls, NearestEdge(roads)), want)
        fronts += want.any()
    assert fronts > 3


# --- Raised buildings (min_height / building:min_level) and open roofs ---

def test_min_level_raises_the_building_off_the_ground():
    # Way 180331832 (Linz): a glass skywalk over a road, levels 3 counted from the ground.
    spec = building_spec(1, {"building": "bridge", "building:levels": "3", "building:min_level": "2",
                             "roof:shape": "flat"}, SQUARE)
    assert spec.min_height == 6.0 and spec.height == 9.0 and spec.levels == 1
    walls, roof = building_mesh(spec, base=100.0)
    assert roof is None
    assert np.isclose(walls.vertices[:, 1].min(), 106.0), "nothing below the lowest level"
    assert np.isclose(walls.vertices[:, 1].max(), 109.0)
    assert walls.volume > 0
    under = walls.face_normals[np.isclose(walls.triangles_center[:, 1], 106.0)]
    assert len(under) > 0 and np.all(under[:, 1] < -0.99), "a closed underside facing down"


def test_min_height_tag_wins_over_min_level():
    spec = building_spec(1, {"building": "yes", "height": "7.5", "min_height": "4", "building:min_level": "2",
                             "roof:shape": "flat"}, SQUARE)
    assert spec.min_height == 4.0 and spec.height == 7.5


def test_bridge_building_without_min_tags_gets_clearance():
    spec = building_spec(1, {"building": "bridge"}, SQUARE)
    assert spec.min_height >= 4.5 and spec.height - spec.min_height >= 2.5


def test_min_level_without_levels_keeps_a_storey():
    spec = building_spec(1, {"building": "yes", "building:min_level": "2", "roof:shape": "flat"}, SQUARE)
    assert spec.min_height == 6.0 and spec.height >= 9.0 and spec.levels >= 1


def test_open_roof_is_a_canopy_not_a_block():
    spec = building_spec(1, {"building": "roof"}, SQUARE)
    assert spec.min_height >= 3.5, "a bus fits under it"
    assert 0 < spec.height - spec.min_height <= 1.0


def test_ground_buildings_are_unchanged():
    spec = building_spec(1, {"building": "apartments", "building:levels": "5", "roof:shape": "flat"}, SQUARE)
    assert spec.min_height == 0.0
    walls, _ = building_mesh(spec, base=100.0)
    assert np.isclose(walls.vertices[:, 1].min(), 99.5), "still sunk into the ground"


def test_courtyard_footprint_keeps_its_hole():
    ring = Polygon([(0, 0), (40, 0), (40, 30), (0, 30)], [[(10, 10), (30, 10), (30, 20), (10, 20)]])
    spec = building_spec(1, {"building": "office", "building:levels": "4"}, ring)
    walls, _ = building_mesh(spec, base=0.0)
    assert np.isclose(walls.volume, (1200 - 200) * (12.0 + 0.5), rtol=1e-6)
    assert len(_hits(walls, [20, 5, 15], [0, 1, 0])) == 0, "open sky above the courtyard"



def test_open_roof_with_one_level_still_clears_a_bus():
    spec = building_spec(1, {"building": "roof", "building:levels": "1"}, SQUARE)
    assert spec.min_height >= 3.5 and 0 < spec.height - spec.min_height <= 1.0
    spec = building_spec(2, {"building": "roof", "height": "3"}, SQUARE)
    assert spec.height == 3.0, "a mapped height is kept"
