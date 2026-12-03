"""Junction polygons on synthetic road layouts (tile frame: x east, z south, metres)."""

import math

import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, Point

from omniabus_importer.junctions import (MAX_SETBACK, RoadLine, build_junctions, crossing_marking, is_marked_crossing,
                                         kerb_radius,
                                         offset_normals, split_line)
from omniabus_importer.road_network import FLAT_MARGIN
from omniabus_importer.road_profile import road_profile


def line(nodes, xz, highway="residential", height=None, **tags) -> RoadLine:
    xz = np.array(xz, float)
    dense = [xz[0]]
    for a, b in zip(xz[:-1], xz[1:]):
        n = max(1, int(math.ceil(np.linalg.norm(b - a) / 2.0)))
        dense += [a + (b - a) * k / n for k in range(1, n + 1)]
    pts = np.array(dense)
    ys = np.zeros(len(pts)) if height is None else height(pts)
    return RoadLine(nodes, xz, pts, ys, road_profile({"highway": highway, **tags}))


def ribbon(ln: RoadLine, d0=0.0, d1=None) -> shapely.Geometry:
    d1 = ln.length if d1 is None else d1
    if d1 - d0 < 1e-6:
        return shapely.Polygon()
    pts = [ln.at(d)[0] for d in np.linspace(d0, d1, max(2, int((d1 - d0) / 0.5)))]
    return LineString(pts).buffer(ln.prof.width / 2, cap_style="flat", join_style="mitre")


def trimmed(lines, layout):
    parts = []
    for i, ln in enumerate(lines):
        for piece in split_line(ln, layout.cuts.get(i, [])):
            parts.append(ribbon(ln, piece.d0, piece.d1))
    return shapely.union_all(parts)


def check_clean(lines, layout, tol=1.0):
    """Trimmed ribbons + junction polygons cover all the original roads, without overlapping."""
    original = shapely.union_all([ribbon(ln) for ln in lines])
    roads = trimmed(lines, layout)
    polys = [j.polygon for j in layout.junctions]
    for p in polys:
        assert p.is_valid and p.area > 1.0
        assert roads.intersection(p).area < tol, "junction polygon overlaps a road ribbon"
    covered = shapely.union_all([roads, *polys])
    assert original.difference(covered).area < tol, "gap between road ends and junction polygon"


def faces_up(verts, faces):
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    ny = (b[:, 2] - a[:, 2]) * (c[:, 0] - a[:, 0]) - (b[:, 0] - a[:, 0]) * (c[:, 2] - a[:, 2])
    return bool(np.all(ny > 0))


def t_junction(sidewalks=True):
    side = {"sidewalk": "both"} if sidewalks else {}
    main = line([1, 2, 3], [(-100, 0), (0, 0), (100, 0)], "secondary", **side)
    stem = line([4, 2], [(0, 100), (0, 0)], "residential", **side)  # comes from the south
    return [main, stem]


def test_kerb_radius_grows_with_road_class():
    assert kerb_radius(1) < kerb_radius(3) < kerb_radius(5) < kerb_radius(7)
    assert 3.0 <= kerb_radius(1) and kerb_radius(9) <= 8.0


def test_t_junction_trims_roads_and_fills_the_gap():
    lines = t_junction()
    layout = build_junctions(lines)
    assert [j.node for j in layout.junctions] == [2]
    j = layout.junctions[0]
    assert len(j.arms) == 3
    (a, b), = layout.cuts[0]
    assert a < 100 < b  # the main road is cut around the node...
    # ...at least past the side road's edge plus its kerb corner.
    stem_half = lines[1].prof.width / 2
    assert b - 100 >= stem_half + 3.0 and 100 - a >= stem_half + 3.0
    (c, d), = layout.cuts[1]
    assert d == pytest.approx(100.0) and c < 100 - lines[0].prof.width / 2
    assert j.polygon.contains(Point(0, 0))
    check_clean(lines, layout)
    v, f = j.surface()
    assert faces_up(v, f)
    assert np.allclose(v[:, 1], 0.0)


def test_t_junction_kerbs_follow_the_corners_and_the_far_side():
    layout = build_junctions(t_junction())
    kerbs = layout.junctions[0].kerbs
    assert len(kerbs) == 3  # two rounded corners and the straight kerb opposite the side road
    straight = [k for k, _ in kerbs if len(k) == 2]
    assert len(straight) == 1 and np.allclose(straight[0][:, 1], -lines_half("secondary"))
    for pts, ys in kerbs:
        assert len(pts) == len(ys)
        # Corners stay on the sidewalk side of the junction: never on the far side of the stem.
        assert np.all(pts[:, 1] <= -lines_half("secondary") + 1e-6) or np.all(pts[:, 1] >= lines_half("secondary") - 1e-6)


def lines_half(hw):
    return road_profile({"highway": hw}).width / 2


def test_no_sidewalks_no_kerbs():
    layout = build_junctions(t_junction(sidewalks=False))
    assert layout.junctions[0].kerbs == []


def test_x_junction_has_four_rounded_corners():
    ns = line([1, 2, 3], [(0, -100), (0, 0), (0, 100)], "tertiary", sidewalk="both")
    ew = line([4, 2, 5], [(-100, 0), (0, 0), (100, 0)], "tertiary", sidewalk="both")
    lines = [ns, ew]
    layout = build_junctions(lines)
    j, = layout.junctions
    assert len(j.arms) == 4 and len(j.kerbs) == 4
    check_clean(lines, layout)
    hw = ns.prof.width / 2
    r = kerb_radius(5)
    # Rounded corner: the polygon reaches into the corner block, up to the arc.
    bis = np.array([1.0, 1.0]) / math.sqrt(2)
    corner = np.array([hw, hw])
    reach = r * (math.sqrt(2) - 1)
    assert j.polygon.contains(Point(*(corner + bis * (reach - 0.2))))
    assert not j.polygon.contains(Point(*(corner + bis * (reach + 0.2))))
    for pts, _ in j.kerbs:
        assert len(pts) >= 5  # arc points
    assert faces_up(*j.surface())


def test_junction_heights_follow_the_roads():
    slope = lambda p: 0.05 * p[:, 0]  # rises 5 % to the east
    ns = line([1, 2, 3], [(0, -100), (0, 0), (0, 100)], "tertiary", height=slope)
    ew = line([4, 2, 5], [(-100, 0), (0, 0), (100, 0)], "tertiary", height=slope)
    layout = build_junctions([ns, ew])
    v, f = layout.junctions[0].surface()
    # Flat-across roads of different slopes meet: corners blend between them, close to the plane.
    assert np.allclose(v[:, 1], 0.05 * v[:, 0], atol=0.05 * ns.prof.width / 2 + 0.01)
    assert faces_up(v, f)
    # Road ends meet the junction outline exactly (mouth points carry the road height).
    j = layout.junctions[0]
    for arm in j.arms:
        p, y, left = [ns, ew][arm.line].at(arm.along(arm.setback))
        side = left if arm.forward else -left
        for q in (p + side * arm.half, p - side * arm.half):
            k = int(np.argmin(np.linalg.norm(j.outline - q, axis=1)))
            assert np.linalg.norm(j.outline[k] - q) < 1e-6 and j.outline_y[k] == pytest.approx(y)


def test_acute_y_junction_stays_valid():
    a = line([1, 2], [(-200, 0), (0, 0)], "secondary")
    b = line([2, 3], [(0, 0), (200, 0)], "secondary")
    ang = math.radians(15)
    c = line([2, 4], [(0, 0), (200 * math.cos(ang), -200 * math.sin(ang))], "secondary")
    lines = [a, b, c]
    layout = build_junctions(lines)
    j, = layout.junctions
    assert j.polygon.is_valid and j.polygon.area > 10
    for arm in j.arms:
        assert arm.setback <= MAX_SETBACK + 1e-9
    assert faces_up(*j.surface())
    # The thin gore between the two branches is no hole in the road surface near the node.
    covered = shapely.union_all([trimmed(lines, layout), j.polygon])
    assert covered.contains(Point(5.0, -0.3))


def test_small_roundabout_loop():
    r = 20.0
    ang = np.linspace(0, 2 * math.pi, 33)[:-1]
    ring = np.column_stack([r * np.cos(ang), -r * np.sin(ang)])  # counter-clockwise from above
    ids = list(range(100, 132))
    loop = line(ids + [ids[0]], np.vstack([ring, ring[:1]]), "residential", junction="roundabout")
    lines = [loop]
    for k, i in enumerate((0, 8, 16, 24)):
        out = ring[i] / r * (r + 60)
        lines.append(line([ids[i], 200 + k], [ring[i], out], "residential"))
    layout = build_junctions(lines)
    assert sorted(j.node for j in layout.junctions) == [100, 108, 116, 124]
    quarter = 2 * math.pi * r / 4
    for j in layout.junctions:
        assert j.polygon.is_valid
        assert faces_up(*j.surface())
        for arm in j.arms:
            if arm.line == 0:
                assert arm.setback <= quarter / 2 + 1e-6
    # Cuts on the loop never overlap and stay inside the ring.
    cuts = layout.cuts[0]
    assert all(b0 <= a1 for (_, b0), (a1, _) in zip(cuts, cuts[1:]))
    assert len(split_line(lines[0], cuts)) == 4


def test_dual_carriageway_touching_a_side_road():
    north = line([1, 2, 3], [(100, -4), (0, -4), (-100, -4)], "primary", oneway="yes")  # westbound
    south = line([4, 5, 6], [(-100, 4), (0, 4), (100, 4)], "primary", oneway="yes")  # eastbound
    side = line([7, 2, 5, 8], [(0, -80), (0, -4), (0, 4), (0, 80)], "residential")
    lines = [north, south, side]
    layout = build_junctions(lines)
    assert sorted(j.node for j in layout.junctions) == [2, 5]
    for j in layout.junctions:
        assert j.polygon.is_valid
        for arm in j.arms:
            if arm.line == 2 and abs(arm.direction[1]) > 0.9 and np.sign(arm.direction[1]) == (1 if j.node == 2 else -1):
                assert arm.setback <= 4.0 + 1e-6  # half the 8 m between the carriageways
    # The 8 m stretch between the carriageways is filled completely (no strip of grass).
    covered = shapely.union_all([trimmed(lines, layout)] + [j.polygon for j in layout.junctions])
    assert covered.contains(LineString([(0, -4), (0, 4)]))


def test_straight_join_is_no_junction_but_a_bend_or_width_change_is():
    a = line([1, 2], [(-100, 0), (0, 0)])
    b = line([2, 3], [(0, 0), (100, 5)])
    assert build_junctions([a, b]).junctions == []
    assert build_junctions([a, b]).joins == {2}
    bend = line([2, 3], [(0, 0), (60, 60)])
    j, = build_junctions([a, bend]).junctions
    assert len(j.arms) == 2 and j.polygon.is_valid
    check_clean([a, bend], build_junctions([a, bend]))
    wide = line([2, 3], [(0, 0), (100, 0)], "primary", lanes="4")
    layout = build_junctions([a, wide])
    j, = layout.junctions
    # The wide road tapers down to the narrow one instead of starting with a step.
    assert j.polygon.is_valid and len(j.kerbs) == 0
    roads = trimmed([a, wide], layout)
    assert roads.intersection(j.polygon).area < 1.0
    assert shapely.union_all([roads, j.polygon]).contains(ribbon(a).buffer(-0.01))
    assert j.polygon.contains(Point(-0.5, 2.8)) and not j.polygon.contains(Point(0.5, 6.4))


def test_interior_bend_of_one_way_is_no_junction():
    a = line([1, 2, 3], [(-100, 0), (0, 0), (0, 100)])
    layout = build_junctions([a])
    assert layout.junctions == [] and layout.cuts == {}


def test_short_road_between_two_junctions_is_shared_fairly():
    a = line([1, 2, 3, 4], [(-100, 0), (0, 0), (6, 0), (100, 0)], "secondary")
    b = line([5, 2], [(0, 100), (0, 0)], "secondary")
    c = line([3, 6], [(6, 0), (6, -100)], "secondary")
    layout = build_junctions([a, b, c])
    cuts = layout.cuts[0]
    assert len(cuts) == 1 or all(b0 <= a1 + 1e-9 for (_, b0), (a1, _) in zip(cuts, cuts[1:]))
    for j in layout.junctions:
        for arm in j.arms:
            if arm.line == 0 and ((j.node == 2 and arm.forward) or (j.node == 3 and not arm.forward)):
                assert arm.setback <= 3.0 + 1e-6


def test_split_line_interpolates_cut_ends():
    ln = line([1, 2], [(0, 0), (10, 0)], height=lambda p: p[:, 0] * 0.1)
    pieces = split_line(ln, [(0.0, 2.5), (7.0, 8.0)])
    assert [(round(p.d0, 3), round(p.d1, 3)) for p in pieces] == [(2.5, 7.0), (8.0, 10.0)]
    p = pieces[0]
    assert np.allclose(p.pts[0], [2.5, 0]) and np.allclose(p.pts[-1], [7.0, 0])
    assert p.ys[0] == pytest.approx(0.25) and p.ys[-1] == pytest.approx(0.7)
    assert split_line(ln, [(0, 10)]) == []
    assert len(split_line(ln, [])) == 1


def test_offset_normals_keep_a_constant_band_width_around_a_corner():
    pts = np.array([[0, 0], [10, 0], [10, -10]], float)
    n = offset_normals(pts)
    assert np.allclose(n[0], [0, -1]) and np.allclose(n[2], [-1, 0])  # left of east is north, of north west
    assert np.allclose(n[1], [-1, -1])  # mitre: sqrt(2) long at the 90 degree corner


def test_marked_crossing_tags():
    assert is_marked_crossing({"highway": "crossing", "crossing": "zebra"})
    assert is_marked_crossing({"highway": "crossing", "crossing": "uncontrolled"})
    assert is_marked_crossing({"highway": "crossing", "crossing": "marked"})
    assert is_marked_crossing({"highway": "crossing", "crossing_ref": "zebra"})
    assert is_marked_crossing({"highway": "crossing", "crossing:markings": "zebra"})
    assert is_marked_crossing({"highway": "crossing", "crossing": "traffic_signals"})
    assert not is_marked_crossing({"highway": "crossing", "crossing": "unmarked"})
    assert not is_marked_crossing({"highway": "crossing", "crossing": "zebra", "crossing:markings": "no"})
    assert not is_marked_crossing({"highway": "traffic_signals"})
    assert is_marked_crossing({"footway": "crossing", "crossing": "zebra"}, way=True)
    assert not is_marked_crossing({"footway": "crossing", "crossing": "unmarked"}, way=True)
    assert not is_marked_crossing({"highway": "footway", "crossing": "zebra"}, way=True)
    # Three states: a bare crossing node or an untagged crossing way does not say.
    assert crossing_marking({"highway": "crossing"}) is None
    assert crossing_marking({"footway": "crossing"}, way=True) is None
    assert crossing_marking({"highway": "crossing", "crossing": "unmarked"}) is False
    assert crossing_marking({"highway": "street_lamp"}) is None


def test_zebra_crossing_stripes_span_the_carriageway_and_interrupt_lines():
    main = line([1, 2, 3], [(-100, 0), (0, 0), (100, 0)], "secondary")
    layout = build_junctions([main], crossings={2})
    bars = layout.zebras
    w = main.prof.width
    assert len(bars) == int((w - 0.5) // 1.0)
    for s in bars:
        assert s.line == 0 and s.d0 == pytest.approx(98.5) and s.d1 == pytest.approx(101.5)
        assert -w / 2 < s.o1 < s.o2 < w / 2 and s.o2 - s.o1 == pytest.approx(0.5)
    assert any(a <= 98.5 and b >= 101.5 for a, b in layout.mark_gaps[0])
    assert any(a <= 98.5 and b >= 101.5 for a, b in layout.edge_gaps[0])


def test_markings_stop_at_the_junction_unless_they_have_priority():
    lines = t_junction()
    layout = build_junctions(lines)
    # The main road keeps its centre line across a minor side road; edge lines stop.
    assert 0 not in layout.mark_gaps or not any(a < 100 < b for a, b in layout.mark_gaps[0])
    assert any(a < 100 < b for a, b in layout.edge_gaps[0])
    assert any(b >= 100 - 1e-6 for _, b in layout.mark_gaps[1])
    # Equal roads: every line stops at the junction edge.
    ns = line([1, 2, 3], [(0, -100), (0, 0), (0, 100)], "tertiary")
    ew = line([4, 2, 5], [(-100, 0), (0, 0), (100, 0)], "tertiary")
    layout = build_junctions([ns, ew])
    assert any(a < 100 < b for a, b in layout.mark_gaps[0]) and any(a < 100 < b for a, b in layout.mark_gaps[1])


def test_stop_line_on_the_minor_road_inbound_lanes():
    main = line([1, 2, 3], [(-100, 0), (0, 0), (100, 0)], "primary")
    minor = line([4, 2], [(0, 100), (0, 0)], "tertiary", lanes="2")  # has a centre line
    layout = build_junctions([main, minor])
    stops = layout.stop_lines
    assert len(stops) == 1
    s = stops[0]
    arm = [a for a in layout.junctions[0].arms if a.line == 1][0]
    assert s.line == 1 and s.d1 <= 100 - arm.setback + 1e-6 and s.d0 < s.d1
    # Traffic drives north towards the junction: the stop line covers the right half only.
    hw = minor.prof.width / 2
    assert s.o1 == pytest.approx(-hw + 0.25) and s.o2 == pytest.approx(0.0)


def test_stop_line_moves_behind_a_crossing_near_the_junction():
    main = line([1, 2, 3], [(-100, 0), (0, 0), (100, 0)], "primary")
    minor = line([4, 5, 2], [(0, 100), (0, 12), (0, 0)], "tertiary", lanes="2")
    layout = build_junctions([main, minor], crossings={5})
    s, = layout.stop_lines
    assert s.d1 <= 88 - 1.5 + 1e-6  # before the zebra (which spans 86.5..89.5 along the line)


def test_signals_give_stop_lines_on_all_marked_arms():
    ns = line([1, 2, 3], [(0, -100), (0, 0), (0, 100)], "secondary", oneway="yes", lanes="2")
    ew = line([4, 2, 5], [(-100, 0), (0, 0), (100, 0)], "secondary", lanes="2")
    layout = build_junctions([ns, ew], signals={2})
    # One-way road: only the arm the traffic comes from; two-way road: both arms.
    assert sorted(s.line for s in layout.stop_lines) == [0, 1, 1]


def test_carve_lines_cover_the_junction():
    layout = build_junctions(t_junction())
    lines = layout.carve_lines()
    assert lines
    for pts, ys, half in lines:
        assert len(pts) == len(ys) and half > 0
    discs = [shapely.Point(*q).buffer(half + FLAT_MARGIN) for pts, _, half in lines for q in pts]
    assert shapely.union_all(discs).contains(layout.junctions[0].polygon)


def test_surface_falls_back_to_a_triangulation_when_the_fan_would_fold():
    from shapely.geometry import Polygon
    from omniabus_importer.junctions import Junction
    # L-shaped outline (counter-clockwise from above) with the node in the notch, outside the shape.
    ring = np.array([(0, 0), (10, 0), (10, -4), (4, -4), (4, -10), (0, -10)], float)
    j = Junction(1, np.array([8.0, -8.0]), 0.0, [], outline=ring, outline_y=ring[:, 0] * 0.1,
                 polygon=Polygon(ring))
    v, f = j.surface()
    assert faces_up(v, f) and len(f) == 4
    assert np.allclose(v[:, 1], v[:, 0] * 0.1)
    # A self-touching (bow-tie) outline is repaired; new vertices get blended heights.
    bow = np.array([(0, 0), (10, -10), (10, 0), (0, -10)], float)
    j = Junction(2, np.array([5.0, -5.0]), 1.0, [], outline=bow, outline_y=np.ones(4),
                 polygon=shapely.make_valid(Polygon(bow)).geoms[0])
    v, f = j.surface()
    assert faces_up(v, f) and np.allclose(v[:, 1], 1.0)


def test_no_zebra_on_the_junction_node_itself():
    layout = build_junctions(t_junction(), crossings={2})
    assert layout.zebras == []


def test_stop_line_never_lands_on_one_of_two_close_zebras():
    main = line([1, 2, 3], [(-100, 0), (0, 0), (100, 0)], "primary")
    # Zebras 7 m and 12 m from the junction; the first lies partly inside the setback.
    minor = line([4, 5, 6, 2], [(0, 100), (0, 12), (0, 7), (0, 0)], "tertiary", lanes="2")
    layout = build_junctions([main, minor], crossings={5, 6})
    s, = layout.stop_lines
    zebras = [(z.d0, z.d1) for z in layout.zebras]
    assert all(s.d1 <= a or s.d0 >= b for a, b in zebras)
    assert s.d1 <= 88 - 1.5 + 1e-6


def test_no_stop_line_far_behind_a_row_of_zebras():
    main = line([1, 2, 3], [(-100, 0), (0, 0), (100, 0)], "primary")
    ids = list(range(10, 20))
    pts = [(0, 100)] + [(0, 30 - 3 * k) for k in range(10)] + [(0, 0)]
    minor = line([4, *ids, 2], pts, "tertiary", lanes="2")
    layout = build_junctions([main, minor], crossings=set(ids))
    assert layout.stop_lines == []


@pytest.mark.parametrize("bend", [-9.9, -8.0, -4.0, 4.0, 8.0, 9.9, 15.0])
def test_main_road_bent_at_a_t_leaves_no_hole(bend):
    a = math.radians(bend)
    # Main road kinks at the node (positive: its ends lie north, away from the side road in
    # the south); one side of the kink is a little over 180 deg.
    main = line([1, 2, 3], [(-100 * math.cos(a), -100 * math.sin(a)), (0, 0),
                            (100 * math.cos(a), -100 * math.sin(a))], "secondary", sidewalk="both")
    stem = line([4, 2], [(0, 100), (0, 0)], "residential")
    check_clean([main, stem], build_junctions([main, stem]))


@pytest.mark.parametrize("towards", [True, False])
def test_oneway_minus_one_gets_the_stop_line_on_the_inbound_arm(towards):
    main = line([1, 2, 3], [(-100, 0), (0, 0), (100, 0)], "primary")
    pts = [(0, 100), (0, 0)] if towards else [(0, 0), (0, 100)]
    nodes = [4, 2] if towards else [2, 4]
    minor = line(nodes, pts, "tertiary", oneway="-1", lanes="2")
    stops = build_junctions([main, minor]).stop_lines
    # oneway=-1 drawn towards the node: traffic leaves the junction, so no stop line.
    assert (stops == []) if towards else (len(stops) == 1)


def test_nearly_straight_width_change_at_a_t_follows_the_outer_edges():
    a = math.radians(3)
    # Ends lie south: the far (north) side of the kink is 186 deg, between roads of different
    # widths whose edges meet far away.
    west = line([1, 2], [(-100 * math.cos(a), 100 * math.sin(a)), (0, 0)], "secondary")
    east = line([2, 3], [(0, 0), (100 * math.cos(a), 100 * math.sin(a))], "primary", lanes="4")
    stem = line([4, 2], [(0, 100), (0, 0)], "residential")
    layout = build_junctions([west, east, stem])
    j, = layout.junctions
    assert j.polygon.is_valid
    # The far side runs along both road edges at the node (no far-away mitre point).
    assert np.max(np.linalg.norm(j.outline, axis=1)) < 40
    roads = trimmed([west, east, stem], layout)
    assert roads.intersection(j.polygon).area < 1.0
    assert j.polygon.contains(Point(0.5, -6.0))  # the wide road's edge at the node is kept


@pytest.mark.parametrize("radius", [60.0, 30.0])
def test_curved_side_road_leaves_no_hole(radius):
    main = line([1, 2, 3], [(-100, 0), (0, 0), (100, 0)], "secondary")
    # Side road leaves the node southwards and curves east (circle through the node).
    ang = np.linspace(math.pi, math.pi / 2, 40)
    arc = np.column_stack([radius + radius * np.cos(ang), radius * np.sin(ang)])
    ids = [2] + list(range(100, 139))
    stem = line(ids, arc, "residential")
    check_clean([main, stem], build_junctions([main, stem]))


def test_signal_on_the_approach_gives_stop_lines():
    main = line([1, 2, 3], [(-100, 0), (0, 0), (100, 0)], "secondary", lanes="2")
    side = line([4, 5, 6, 2], [(0, 100), (0, 30), (0, 15), (0, 0)], "secondary", lanes="2")
    layout = build_junctions([main, side], signals={5})  # lights 30 m up the side road
    j, = layout.junctions
    assert j.signals
    side_stop = [s for s in layout.stop_lines if s.line == 1]
    assert len(side_stop) == 1 and side_stop[0].d1 == pytest.approx(70.0)
    assert len([s for s in layout.stop_lines if s.line == 0]) == 2  # the other arms stop at the mouth
    far = build_junctions([main, line([4, 5, 2], [(0, 100), (0, 60), (0, 0)], "secondary", lanes="2")],
                          signals={5})
    assert not far.junctions[0].signals  # 60 m away: not this junction's lights


def test_stop_line_respects_lanes_forward():
    main = line([1, 2, 3], [(-100, 0), (0, 0), (100, 0)], "primary")
    minor = line([4, 2], [(0, 100), (0, 0)], "secondary", lanes="3", **{"lanes:forward": "1"})
    s, = build_junctions([main, minor]).stop_lines
    lane = minor.prof.width / 3
    assert minor.prof.centre_offset == pytest.approx(-minor.prof.width / 2 + lane)
    offsets = sorted(m.offset for m in minor.prof.markings if abs(m.offset) < minor.prof.width / 2 - 0.5)
    assert offsets == [pytest.approx(-minor.prof.width / 2 + lane), pytest.approx(-minor.prof.width / 2 + 2 * lane)]
    # One forward lane on the right: the stop line ends at the centre line.
    assert s.o2 == pytest.approx(minor.prof.centre_offset) and s.o2 - s.o1 < minor.prof.width / 2


def test_surface_height_lookup_matches_the_mesh():
    from omniabus_importer.junctions import Surfaces
    slope = lambda p: 0.06 * p[:, 0] + 0.004 * p[:, 1] ** 2
    main = line([1, 2, 3], [(-100, 0), (0, 0), (100, 0)], "secondary", height=slope)
    stem = line([4, 5, 2], [(0, 100), (0, 6), (0, 0)], "residential", height=slope)
    layout = build_junctions([main, stem])
    surf = Surfaces(layout.junctions)
    v, f = surf.meshes[0]
    # At every vertex and every triangle centre the lookup returns the mesh height.
    centres = v[f].mean(axis=1)
    for pts in (v, centres):
        assert np.allclose(surf.height(pts[:, [0, 2]]), pts[:, 1], atol=1e-6)
    assert np.isnan(surf.height(np.array([[50.0, 50.0]]))).all()
    assert len(Surfaces([]).height(np.zeros((3, 2)))) == 3


def test_drape_moves_paint_onto_the_junction_but_not_a_bridge_above():
    from omniabus_importer.junctions import Surfaces
    slope = lambda p: 0.06 * p[:, 0]
    main = line([1, 2, 3], [(-100, 0), (0, 0), (100, 0)], "secondary", height=slope)
    stem = line([4, 2], [(0, 100), (0, 0)], "residential", height=slope)
    surf = Surfaces(build_junctions([main, stem]).junctions)
    paint = np.array([[0.5, 0.3, 1.0], [0.5, 6.0, 1.0], [80.0, 0.0, 80.0]])  # near, bridge 6 m up, outside
    out = surf.drape(paint, 0.012)
    assert out[0, 1] == pytest.approx(surf.height(np.array([[0.5, 1.0]]))[0] + 0.012)
    assert out[1, 1] == 6.0 and out[2, 1] == 0.0
    assert surf.drape(paint[1:], 0.012) is None


def test_neighbouring_junctions_do_not_stack_surfaces():
    # Two side roads 6 m apart on a wide main road: their corners reach into each other.
    main = line([1, 2, 3, 4], [(-100, 0), (0, 0), (6, 0), (100, 0)], "primary", lanes="4")
    a = line([5, 2], [(0, 100), (0, 0)], "secondary")
    b = line([6, 3], [(6, 100), (6, 0)], "secondary")
    layout = build_junctions([main, a, b])
    p, q = (j.polygon for j in layout.junctions)
    assert p.is_valid and q.is_valid
    assert p.intersection(q).area < 0.05
    for j in layout.junctions:
        assert faces_up(*j.surface())


def test_cut_out_junction_meets_its_neighbour_without_a_step():
    from omniabus_importer.junctions import Surfaces
    slope = lambda p: 0.08 * p[:, 0] + 0.05 * p[:, 1]
    main = line([1, 2, 3, 4], [(-100, 0), (0, 0), (6, 0), (100, 0)], "primary", height=slope, lanes="4")
    a = line([5, 2], [(0, 100), (0, 0)], "secondary", height=slope)
    b = line([6, 3], [(6, 100), (6, 0)], "secondary", height=slope)
    layout = build_junctions([main, a, b])
    first, second = layout.junctions
    # Vertices of the later junction lying on the earlier one carry the earlier surface height.
    h = Surfaces([first]).height(second.outline)
    on = ~np.isnan(h)
    assert on.any()
    assert np.allclose(second.outline_y[on], h[on], atol=1e-6)


@pytest.mark.parametrize("radius", [30.0, 15.0, 9.0])
def test_curved_arm_cut_vertices_carry_the_road_height(radius):
    slope = lambda p: 0.07 * p[:, 0] - 0.05 * p[:, 1] + 0.01 * p[:, 1] ** 2
    main = line([1, 2, 3], [(-100, 0), (0, 0), (100, 0)], "secondary", height=slope, lanes="4")
    ang = np.linspace(math.pi, math.pi / 2, 40)
    arc = np.column_stack([radius + radius * np.cos(ang), radius * np.sin(ang)])
    stem = line([2] + list(range(100, 139)), arc, "residential", height=slope)
    layout = build_junctions([main, stem])
    j, = layout.junctions
    lines = [main, stem]
    for arm in j.arms:
        p, y, left = lines[arm.line].at(arm.along(arm.setback), 1 if arm.forward else -1)
        side = left if arm.forward else -left
        a, b = p + side * arm.half, p - side * arm.half
        # Every outline vertex on the cut edge has the road height there (flat across).
        ab = b - a
        t = (j.outline - a) @ ab / (ab @ ab)
        d = np.linalg.norm(a + np.outer(np.clip(t, 0, 1), ab) - j.outline, axis=1)
        on = (d < 1e-4)
        assert on.sum() >= 2
        assert np.allclose(j.outline_y[on], y, atol=1e-6)


def test_vertices_on_a_cut_edge_always_take_the_road_height():
    from shapely.geometry import Polygon
    from omniabus_importer.junctions import Junction, _adopt
    ring = np.array([(0, 0), (10, 0), (10, -10), (5, -10), (0, -10)], float)
    j = Junction(1, np.array([5.0, -5.0]), 0.0, [])
    # The cut runs along z = -10; a corner point (5, -10) on it carries another height.
    j.cut_edges = [(np.array([10.0, -10.0]), np.array([0.0, -10.0]), 2.0)]
    _adopt(j, Polygon(ring), [(ring, np.array([0.0, 0.0, 1.0, 3.5, 1.0]))])
    on_cut = np.isclose(j.outline[:, 1], -10.0)
    assert on_cut.sum() == 3 and np.allclose(j.outline_y[on_cut], 2.0)
    assert np.allclose(j.outline_y[~on_cut], 0.0)


def test_on_edges_prefers_strip_then_flat_edges():
    from omniabus_importer.junctions import _on_edges
    q = np.array([5.0, 0.0])
    # Corner outline: a sloped edge through q (heights 0 -> 10 gives 5 at q).
    corner = (np.array([(0, 0), (10, 0), (10, -5)], float), np.array([0.0, 10.0, 10.0]))
    # A curved-arm strip edge through q (flat at 2) wins over the corner edge.
    strip = (np.array([(5, 5), (5, -5), (6, -5)], float), np.array([2.0, 2.0, 2.0]))
    assert _on_edges(q, [corner, strip]) == pytest.approx(2.0)
    # Without a strip, a flat edge (a cut) wins over a sloped one.
    flat = np.array([(5, 5), (5, -5), (0, 0), (10, 0), (10, -5)], float)
    flat_y = np.array([3.0, 3.0, 0.0, 10.0, 10.0])
    assert _on_edges(q, [(flat, flat_y)]) == pytest.approx(3.0)
    assert _on_edges(np.array([50.0, 50.0]), [corner]) is None
