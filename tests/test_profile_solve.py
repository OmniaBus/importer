import numpy as np

from omniabus_importer.junctions import RoadLine, build_junctions
from omniabus_importer.profile_solve import (BANK_RUN, GRADE_WINDOW, PLANE_MARGIN, SUPPORT_SPACING, apply_planes,
                                             fade_along, grade_change_limit, junction_specs)
from omniabus_importer.road_network import NetWay, RoadNetwork
from omniabus_importer.road_profile import road_profile
from omniabus_importer.tile_build import Terrain

PRIMARY = road_profile({"highway": "primary"})
RESIDENTIAL = road_profile({"highway": "residential"})


def _terrain(f, size=200.0, spacing=1.0):
    n = int(2 * size / spacing) + 1
    ax = -size + np.arange(n) * spacing
    x, z = np.meshgrid(ax, ax)
    return Terrain(f(x, z).astype(np.float32), spacing, -size, -size)


def _network(t, roads, junctions=True):
    """roads: (way id, nodes, xz, profile). Returns (net, ways, lines) solved like tile_build."""
    ways = [NetWay(i, nodes, np.array(xz, float), p.total_half_width, False, rank=p.rank) for i, nodes, xz, p in roads]
    profs = [p for *_, p in roads]
    specs = []
    if junctions:
        flat = [RoadLine(w.nodes, w.xz, w.xz, np.zeros(len(w.xz)), p) for w, p in zip(ways, profs)]
        specs = junction_specs(build_junctions(flat))
    net = RoadNetwork(ways, t, 0.1, junctions=specs)
    lines = [RoadLine(w.nodes, w.xz, *net.profile(w), p) for w, p in zip(ways, profs)]
    return net, ways, lines


def _curvature(pts, y):
    d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    g = np.diff(y) / d
    return np.diff(g) / ((d[:-1] + d[1:]) / 2)


def test_a_side_street_up_a_hill_does_not_pull_the_main_road():
    # Level main road along x; the side street climbs 4 m north (-z) right from the junction.
    hill = _terrain(lambda x, z: np.where(z < -6, np.minimum(-z - 6, 4.0), 0.0))
    main = (1, [1, 2, 3], [[-150, 0], [0, 0], [150, 0]], PRIMARY)
    side = (2, [2, 4], [[0, 0], [0, -120]], RESIDENTIAL)
    net_a, ways_a, _ = _network(hill, [main])
    net_b, ways_b, _ = _network(hill, [main, side])
    _, ya = net_a.profile(ways_a[0])
    _, yb = net_b.profile(ways_b[0])
    # The side street only nudges the junction plane (its arm must lie on it).
    assert np.abs(ya - yb).max() < 0.03
    assert np.abs(yb - 0.1).max() < 0.03  # the main road stays on its level ground


def test_junction_arms_lie_on_one_plane_that_tilts_mainly_along_the_main_road():
    slope = _terrain(lambda x, z: 0.05 * x + 0.02 * np.sin(z / 7.0))
    main = (1, [1, 2, 3], [[-150, 0], [0, 0], [150, 0]], PRIMARY)
    side = (2, [2, 4], [[0, 0], [0, -120]], RESIDENTIAL)
    net, ways, lines = _network(slope, [main, side])
    pl = net.planes[2]
    assert abs(pl.g[1]) < 0.005 and abs(pl.g[0] - 0.05) < 0.005
    layout = build_junctions(lines)
    (j,) = layout.junctions
    for a in j.arms:
        ln = lines[a.line]
        # Main-road arms lie on the plane to their cut; side streets to their last support
        # point before it (apply_planes closes the rest of the edge).
        reach = a.setback if a.line == 0 else a.setback - SUPPORT_SPACING
        d = np.linspace(a.d0, a.along(max(reach, 0.0)), 7)
        pts = np.column_stack([np.interp(d, ln.dist, ln.pts[:, 0]), np.interp(d, ln.dist, ln.pts[:, 1])])
        assert np.allclose(np.interp(d, ln.dist, ln.ys), pl.height(pts), atol=1e-6)


def test_junction_surface_kerbs_and_road_ends_share_the_plane():
    # A side street meeting a main road on a 6 % slope: the cut ends of the side street must be
    # moved and tilted onto the plane so their edges meet the junction outline exactly.
    slope = _terrain(lambda x, z: 0.06 * x)
    main = (1, [1, 2, 3], [[-150, 0], [0, 0], [150, 0]], PRIMARY)
    side = (2, [2, 4], [[0, 0], [0, -120]], road_profile({"highway": "residential", "sidewalk": "both"}))
    net, ways, lines = _network(slope, [main, side])
    layout = build_junctions(lines)
    banks, shifts = apply_planes(layout, lines, net.planes)
    for li, ends in shifts.items():  # as tile_build does
        lines[li].ys = lines[li].ys + fade_along(lines[li].dist, lines[li].length, ends, layout.cuts.get(li, []))
    pl = net.planes[2]
    (j,) = layout.junctions
    assert np.allclose(j.outline_y, pl.height(j.outline))
    assert abs(j.height - pl.height(j.centre)) < 1e-9
    for p, y in j.kerbs:
        assert np.allclose(y, pl.height(p))
    arm = next(a for a in j.arms if a.line == 1)
    ln = lines[1]
    d = arm.along(arm.setback)
    p, y, left = ln.at(d)
    b = fade_along(np.array([d]), ln.length, banks[1], layout.cuts[1])[0]
    for o in (-arm.half, arm.half):  # both edges of the cut end
        assert abs(y + b * o - pl.height(p + left * o)) < 1e-6
    # Back to level a little further out.
    for ends in (banks[1], shifts[1]):
        assert fade_along(np.array([d + BANK_RUN + 1.0]), ln.length, ends, layout.cuts[1])[0] == 0.0


def test_equal_streets_crossing_get_a_plane_tilted_both_ways():
    tilt = _terrain(lambda x, z: 0.03 * x + 0.04 * z)
    a = (1, [1, 2, 3], [[-120, 0], [0, 0], [120, 0]], RESIDENTIAL)
    b = (2, [4, 2, 5], [[0, -120], [0, 0], [0, 120]], RESIDENTIAL)
    net, _, _ = _network(tilt, [a, b])
    assert np.allclose(net.planes[2].g, [0.03, 0.04], atol=0.003)


def test_grade_change_limit_holds_on_a_bumpy_road():
    rng = np.random.default_rng(7)
    k = rng.uniform(0.3, 0.9, 6)
    ph = rng.uniform(0, 6, 6)
    bumps = _terrain(lambda x, z: sum(0.02 * np.sin(kk * x + p) for kk, p in zip(k, ph)) + 0.01 * x)
    road = (1, [1, 2], [[-180, 0], [180, 0]], RESIDENTIAL)
    net, ways, _ = _network(bumps, [road], junctions=False)
    w = ways[0]
    y = np.array([net.height[s] for s in w.sid])
    curv = _curvature(w.sxz, y)
    assert np.abs(curv).max() * GRADE_WINDOW <= grade_change_limit(RESIDENTIAL.rank) * 1.05
    ground = bumps.sample(w.sxz[:, 0], w.sxz[:, 1]) + 0.1
    assert np.abs(y - ground).max() < 0.25


def test_ways_continuing_into_each_other_join_smoothly():
    # Terrain with a sharp V (3 % down, 3 % up) at the join node: the ways must not kink there.
    vee = _terrain(lambda x, z: 0.03 * np.abs(x))
    a = (1, [1, 2], [[-150, 0], [0, 0]], RESIDENTIAL)
    b = (2, [2, 3], [[0, 0], [150, 0]], RESIDENTIAL)
    net, ways, _ = _network(vee, [a, b], junctions=False)
    sid = ways[0].sid + ways[1].sid[1:]
    pts = np.vstack([ways[0].sxz, ways[1].sxz[1:]])
    y = np.array([net.height[s] for s in sid])
    assert np.abs(_curvature(pts, y)).max() * GRADE_WINDOW <= grade_change_limit(RESIDENTIAL.rank) * 1.05


def test_the_solve_is_deterministic():
    t = _terrain(lambda x, z: 2 * np.sin(x / 13.0) + np.cos(z / 9.0))
    roads = [(1, [1, 2, 3], [[-150, 5], [0, 0], [150, -5]], PRIMARY),
             (2, [2, 4], [[0, 0], [10, -120]], RESIDENTIAL),
             (3, [5, 3, 6], [[150, -100], [150, -5], [160, 100]], RESIDENTIAL)]
    first, _, _ = _network(t, roads)
    second, _, _ = _network(t, roads)
    assert first.height == second.height
    assert {k: (p.h0, tuple(p.g)) for k, p in first.planes.items()} == \
        {k: (p.h0, tuple(p.g)) for k, p in second.planes.items()}


def test_plane_reaches_past_the_setback():
    assert PLANE_MARGIN > 4.0  # at least one support spacing, so ribbon ends lie on the plane


def test_approaches_meet_fixed_deck_heights_smoothly():
    # A deck decided elsewhere (structures: clearance over a road below) sits 1.5 m above the
    # flat ground: the approaches must climb to it without a kink at the abutments.
    from omniabus_importer.profile_solve import solve_profiles
    flat = _terrain(lambda x, z: 0.0 * x)
    ways = [NetWay(1, [1, 2], np.array([[-180.0, 0.0], [-30.0, 0.0]]), 3.0, False, rank=RESIDENTIAL.rank),
            NetWay(2, [2, 3], np.array([[-30.0, 0.0], [30.0, 0.0]]), 3.0, True, rank=RESIDENTIAL.rank),
            NetWay(3, [3, 4], np.array([[30.0, 0.0], [180.0, 0.0]]), 3.0, False, rank=RESIDENTIAL.rank)]
    RoadNetwork(ways, flat, 0.1)  # fills the support points
    fixed = {s: 1.6 for s in ways[1].sid}
    h, _, _ = solve_profiles(ways, [w.rank for w in ways], flat, 0.1, deck=[False, True, False], fixed=fixed)
    assert all(h[s] == 1.6 for s in ways[1].sid)
    sid = ways[0].sid + ways[1].sid[1:] + ways[2].sid[1:]
    pts = np.vstack([ways[0].sxz, ways[1].sxz[1:], ways[2].sxz[1:]])
    y = np.array([h[s] for s in sid])
    assert np.abs(_curvature(pts, y)).max() * GRADE_WINDOW <= grade_change_limit(RESIDENTIAL.rank) * 1.05


def test_short_bent_deck_without_terrain_or_smoothness_rows_is_still_solved():
    # Two tiny deck ways bending 90 degrees: their middle point has no terrain, no curvature
    # row and no join row. The system must stay solvable (it used to go NaN).
    flat = _terrain(lambda x, z: 0.0 * x)
    ways = [NetWay(1, [1, 2], np.array([[-50.0, 0.0], [0.0, 0.0]]), 3.0, False, rank=RESIDENTIAL.rank),
            NetWay(2, [2, 3], np.array([[0.0, 0.0], [0.0, 3.0]]), 3.0, True, rank=RESIDENTIAL.rank),
            NetWay(3, [3, 4], np.array([[0.0, 3.0], [3.0, 3.0]]), 3.0, True, rank=RESIDENTIAL.rank),
            NetWay(4, [4, 5], np.array([[3.0, 3.0], [3.0, 50.0]]), 3.0, False, rank=RESIDENTIAL.rank)]
    net = RoadNetwork(ways, flat, 0.1)
    assert all(np.isfinite(y) for y in net.height.values())


def test_fade_counts_the_node_of_a_road_through_a_junction_once():
    ends = [(56.0, 0.01, 1, 50.0), (44.0, 0.02, -1, 50.0)]
    v = fade_along(np.array([45.0, 50.0, 55.0]), 100.0, ends, [(44.0, 56.0)])
    assert v[0] == 0.02 and v[1] == 0.01 and v[2] == 0.01


def test_close_junctions_share_a_plane_only_while_compact():
    from omniabus_importer.profile_solve import CLUSTER_SPAN
    t = _terrain(lambda x, z: 0.02 * x)
    main = (1, [1, 2, 3, 4], [[-150, 0], [0, 0], [12, 0], [150, 0]], PRIMARY)
    a = (2, [2, 5], [[0, 0], [0, -100]], RESIDENTIAL)
    b = (3, [3, 6], [[12, 0], [12, 100]], RESIDENTIAL)
    net, _, _ = _network(t, [main, a, b])
    assert net.planes[2] is net.planes[3]  # 12 m apart, the planes overlap: one plane
    far = (1, [1, 2, 3, 4], [[-150, 0], [0, 0], [CLUSTER_SPAN + 30, 0], [200, 0]], PRIMARY)
    b2 = (3, [3, 6], [[CLUSTER_SPAN + 30, 0], [CLUSTER_SPAN + 30, 100]], RESIDENTIAL)
    net2, _, _ = _network(t, [far, a, b2])
    assert net2.planes[2] is not net2.planes[3]


def test_corner_sidewalks_tilt_with_the_junction_plane():
    slope = _terrain(lambda x, z: 0.06 * x)
    main = (1, [1, 2, 3], [[-150, 0], [0, 0], [150, 0]], road_profile({"highway": "primary", "sidewalk": "both"}))
    side = (2, [2, 4], [[0, 0], [0, -120]], road_profile({"highway": "residential", "sidewalk": "both"}))
    net, ways, lines = _network(slope, [main, side])
    layout = build_junctions(lines)
    apply_planes(layout, lines, net.planes)
    (j,) = layout.junctions
    pl = net.planes[2]
    assert j.kerbs and len(j.kerb_banks) == len(j.kerbs)
    from omniabus_importer.junctions import offset_normals
    for (p, y), kb in zip(j.kerbs, j.kerb_banks):
        outer = p - offset_normals(p) * 2.0  # sidewalk outer edge (right of the kerb line)
        assert np.allclose(y - kb * 2.0, pl.height(outer), atol=1e-6)


def test_terrain_without_data_does_not_poison_the_network():
    def holey(x, z):
        h = 0.01 * x
        return np.where((np.abs(x) < 5) & (np.abs(z) < 2), np.nan, h)
    t = _terrain(holey)
    road = (1, [1, 2], [[-150, 0], [150, 0]], RESIDENTIAL)
    net, ways, _ = _network(t, [road], junctions=False)
    y = np.array([net.height[s] for s in ways[0].sid])
    assert np.all(np.isfinite(y))
    assert np.abs(y[np.abs(ways[0].sxz[:, 0]) > 20] - (0.01 * ways[0].sxz[np.abs(ways[0].sxz[:, 0]) > 20, 0] + 0.1)).max() < 0.1


def test_fade_keeps_the_node_of_a_road_ending_at_a_junction():
    # A line ending at the junction node (backward arm only): its node keeps the value.
    v = fade_along(np.array([95.0, 99.9, 100.0]), 100.0, [(94.0, 0.05, -1, 100.0)], [(94.0, 100.0)])
    assert np.allclose(v, 0.05)


def test_missing_terrain_takes_its_neighbours_height_not_zero():
    def holey(x, z):
        h = 300.0 + 0.01 * x
        return np.where((np.abs(x) < 5) & (np.abs(z) < 2), np.nan, h)
    road = (1, [1, 2], [[-150, 0], [150, 0]], RESIDENTIAL)
    net, ways, _ = _network(_terrain(holey), [road], junctions=False)
    y = np.array([net.height[s] for s in ways[0].sid])
    assert np.all(np.abs(y - (300.1 + 0.01 * ways[0].sxz[:, 0])) < 0.1)
    assert np.isnan(net.deviation).sum() <= 4  # only the points over the hole


def test_banked_carve_strips_stay_below_the_tilted_road_without_a_deep_trench():
    from omniabus_importer.tile_build import _banked_carve, _centreline_from
    pts = np.column_stack([np.linspace(0, 20, 11), np.zeros(11)])
    c = _centreline_from(pts, np.full(11, 10.0), np.full(11, 0.06))
    strips = _banked_carve(c, 4.0)
    assert [float(np.mean(y)) for _, y, _ in strips] == sorted(float(np.mean(y)) for _, y, _ in strips)
    for p, y, half in strips:
        o = float((p[0] - pts[0]) @ c.left[0])  # strip centre offset
        assert np.all(y <= 10.0 + 0.06 * (o - half) + 1e-9)  # never above the road over the strip
        assert np.all(y >= 10.0 + 0.06 * (o - half) - 1e-9)


def test_carve_strips_only_the_tilted_stretches_each_sorted_on_its_own():
    from omniabus_importer.tile_build import _carve_with_banks
    pts = np.column_stack([np.linspace(0, 100, 51), np.zeros(51)])
    ys = np.full(51, 10.0)
    bank = np.zeros(51)
    bank[:5] = 0.15   # one end tilts left up
    bank[-5:] = -0.15  # the other the other way
    tilted, level = _carve_with_banks(pts, ys, bank, 4.0)
    assert len(tilted) == 4 + 4  # strips at both ends
    assert len(level) == 1 and len(level[0][0]) >= 40  # one plain line between
    for group in (tilted[:4], tilted[4:]):  # each end sorted by its own heights, lowest first
        means = [float(np.mean(y)) for _, y, _ in group]
        assert means == sorted(means)


def test_ground_stays_below_the_low_edge_of_a_tilted_end_at_the_line_end():
    from omniabus_importer.road_network import carve
    from omniabus_importer.tile_build import _carve_with_banks, _centreline_from
    pts = np.column_stack([np.arange(0.0, 101.0, 2.0), np.zeros(51)])
    ys = np.full(51, 10.1)
    dist = pts[:, 0]
    b = fade_along(dist, 100.0, [(95.0, 0.25, -1, 100.0)], [(95.0, 100.0)])  # tilted end at x 95..100
    t = Terrain(np.full((121, 121), 12.0, np.float32), 1.0, -10.0, -60.0)
    tilted, level = _carve_with_banks(pts, ys, b, 4.0)
    carve(t, tilted + level, 0.1)
    c = _centreline_from(pts, ys, b)
    for i in np.nonzero(b != 0)[0]:
        for o in (-4.0, 4.0):
            q = c.p[i] + c.left[i] * o
            assert float(t.sample(q[0], q[1])) <= float(c.at_offset(o)[i]) + 1e-6  # never above the road


def test_junctions_with_a_bridge_or_tunnel_arm_get_no_plane():
    main = (1, [1, 2, 3], [[-150, 0], [0, 0], [150, 0]], PRIMARY)
    side = (2, [2, 4], [[0, 0], [0, -120]], RESIDENTIAL)
    ways = [NetWay(i, n, np.array(xz, float), p.total_half_width, False, rank=p.rank) for i, n, xz, p in (main, side)]
    flat = [RoadLine(ways[0].nodes, ways[0].xz, ways[0].xz, np.zeros(3), PRIMARY),
            RoadLine(ways[1].nodes, ways[1].xz, ways[1].xz, np.zeros(2), RESIDENTIAL, True)]  # tube/deck arm
    assert junction_specs(build_junctions(flat)) == []


def test_floors_hold_a_deck_up_and_let_go_where_the_line_passes_above():
    """Floors are lower bounds: a deck point below its floor is lifted onto it, a floor below the
    natural line has no effect, and the deck meets its approaches without a kink."""
    from omniabus_importer.profile_solve import solve_profiles
    flat = _terrain(lambda x, z: 0.0 * x)
    ways = [NetWay(1, [1, 2], np.array([[-180.0, 0.0], [-40.0, 0.0]]), 3.0, False, rank=RESIDENTIAL.rank),
            NetWay(2, [2, 3], np.array([[-40.0, 0.0], [40.0, 0.0]]), 3.0, True, rank=RESIDENTIAL.rank),
            NetWay(3, [3, 4], np.array([[40.0, 0.0], [180.0, 0.0]]), 3.0, False, rank=RESIDENTIAL.rank)]
    RoadNetwork(ways, flat, 0.1)  # fills the support points
    mid = ways[1].sid[len(ways[1].sid) // 2]
    low = ways[1].sid[1]
    floor = {mid: 2.0, low: -5.0}  # one that must hold, one far below the line
    h, _, _ = solve_profiles(ways, [w.rank for w in ways], flat, 0.1, deck=[False, True, False], floor=floor)
    assert h[mid] >= 2.0 - 1e-9
    assert h[low] > -1.0, "a floor below the line does not pull it down"
    sid = ways[0].sid + ways[1].sid[1:] + ways[2].sid[1:]
    pts = np.vstack([ways[0].sxz, ways[1].sxz[1:], ways[2].sxz[1:]])
    y = np.array([h[s] for s in sid])
    assert np.abs(_curvature(pts, y)).max() * GRADE_WINDOW <= grade_change_limit(RESIDENTIAL.rank) * 1.5
    assert abs(h[ways[0].sid[0]] - 0.1) < 0.05, "far out the road stays on the terrain"


def test_a_deck_with_a_ramp_joining_it_is_continuous_and_clears_the_road_below():
    """A deck that is not a simple chain (a ramp joins it on the bridge; the A7 Talübergang
    Auhof) used to be interpolated between its two nearest anchors: a 5 m step mid-deck."""
    from omniabus_importer import structures as st
    t = _terrain(lambda x, z: np.where(x > 60.0, 6.0, 0.0))  # the east bank is 6 m higher
    c = st.Clearance()
    # A road in a cutting (reachable within the grade: junction decks do not raise approaches).
    c.add(np.array([[0.0, -150.0], [0.0, 150.0]]), np.array([-4.0, -4.0]), 4.0, 4.5, 0, ramp=True)
    ways = [NetWay(1, [1, 2], np.array([[-180.0, 0.0], [-60.0, 0.0]]), 4.0, False, rank=PRIMARY.rank),
            NetWay(2, [2, 3], np.array([[-60.0, 0.0], [30.0, 0.0]]), 4.0, True, layer=1, rank=PRIMARY.rank),
            NetWay(3, [3, 4], np.array([[30.0, 0.0], [90.0, 0.0]]), 4.0, True, layer=1, rank=PRIMARY.rank),
            NetWay(4, [3, 5], np.array([[30.0, 0.0], [90.0, 40.0]]), 3.0, True, layer=1, rank=PRIMARY.rank),
            NetWay(5, [4, 6], np.array([[90.0, 0.0], [180.0, 0.0]]), 4.0, False, rank=PRIMARY.rank),
            NetWay(6, [5, 7], np.array([[90.0, 40.0], [180.0, 100.0]]), 3.0, False, rank=PRIMARY.rank)]
    net = RoadNetwork(ways, t, 0.1, c)
    for w in ways[1:4]:
        y = np.array([net.height[s] for s in w.sid])
        assert np.abs(np.diff(y)).max() < 0.6, f"no step on deck way {w.way_id}"
    pts, y = net.profile(ways[1])
    at = np.argmin(np.abs(pts[:, 0]))
    # Deck pieces end at the junction node: this arm is 90 m long.
    assert y[at] - st.deck_depth(st.BEAM, st.ROAD, 90.0) - (-4.0) >= 4.5 - 0.05


def test_an_overpass_ramp_never_lifts_a_tunnel_portal():
    """The ramps an overpass raises stop at a tunnel portal: the tube is fixed in the ground
    (lifting the road at the portal made steep ramps against the fixed tube)."""
    from omniabus_importer import structures as st
    t = _terrain(lambda x, z: 0.0 * x)
    c = st.Clearance()
    c.add(np.array([[0.0, -150.0], [0.0, 150.0]]), np.array([0.1, 0.1]), 7.0, 4.5, 0, ramp=True)
    ways = [NetWay(1, [1, 2], np.array([[-190.0, 0.0], [-60.0, 0.0]]), 4.0, False, True, -1, rank=PRIMARY.rank),
            NetWay(2, [2, 3], np.array([[-60.0, 0.0], [-26.0, 0.0]]), 4.0, False, rank=PRIMARY.rank),
            NetWay(3, [3, 4], np.array([[-26.0, 0.0], [26.0, 0.0]]), 4.0, True, layer=1, rank=PRIMARY.rank),
            NetWay(4, [4, 5], np.array([[26.0, 0.0], [190.0, 0.0]]), 4.0, False, rank=PRIMARY.rank),
            NetWay(9, [8, 1], np.array([[-199.0, 0.0], [-190.0, 0.0]]), 4.0, False, rank=PRIMARY.rank)]
    net = RoadNetwork(ways, t, 0.1, c)
    portal = ways[1].sid[0]
    assert abs(net.height[portal] - 0.1) < 0.3, "the portal stays where the tube is"
    y = [net.height[s] for s in ways[1].sid]
    assert max(y) > 1.0, "the ramp is still raised towards the deck"
