import struct
from types import SimpleNamespace

import numpy as np
import osmium
import pytest
import shapely
from shapely.geometry import LineString, Point, Polygon

from omniabus_importer import structures as st
from omniabus_importer.road_network import NetWay, RoadNetwork
from omniabus_importer.tile_build import Terrain, _crossings


def _flat(h=0.0):
    return lambda x, z: np.full(np.shape(np.asarray(x, float)), h)


def _way(osm_id, nodes, pts, y, carries=st.ROAD, half=4.0, bridge=True, tunnel=None, layer=1, tags=None):
    pts = st.densify(np.asarray(pts, float), st.DECK_STEP)
    return st.StructureWay(osm_id, carries, nodes, pts, np.full(len(pts), y) if np.isscalar(y) else y, half, layer,
                           tags or {}, bridge, tunnel)


# --- profiles ---------------------------------------------------------------------------------


def test_deck_profile_keeps_the_ends_and_has_a_crest():
    s = np.linspace(0, 200, 101)
    y = st.deck_profile(s, 10.0, 12.0)
    assert y[0] == 10.0 and y[-1] == 12.0
    mid = y[50] - 11.0
    assert 0.5 < mid <= 0.8 + 1e-9  # 0.4 % of 200 m


def test_deck_profile_clears_a_road_underneath_within_the_grade():
    s = np.linspace(0, 300, 151)
    req = np.full(len(s), -np.inf)
    req[70:80] = 8.0  # a road at y = 2 needs the deck top at 8 here
    y = st.deck_profile(s, 0.0, 0.0, req)
    assert (y[70:80] >= 8.0 - 1e-9).all()
    grade = np.abs(np.diff(y)) / np.diff(s)
    # The ramps run at the grade; rounding off their corners steepens them a little.
    assert grade.max() <= st.MAX_GRADE[st.ROAD] + 0.01
    change = np.abs(np.diff(grade * np.sign(np.diff(y)))) / np.diff(s)[1:]
    assert change.max() < 0.01, "no kink: the grade changes by less than 1 % per metre"


def test_deck_profile_requirement_near_the_end_is_capped_by_the_grade():
    s = np.linspace(0, 100, 51)
    req = np.full(len(s), -np.inf)
    req[2] = 20.0  # unreachable 4 m from the end
    y = st.deck_profile(s, 0.0, 0.0, req)
    assert y[2] <= 0.06 * 4 + 0.2 + 1e-6
    assert np.abs(np.diff(y) / np.diff(s)).max() <= 0.06 + 0.01


def test_deck_and_approach_form_one_smooth_line_where_a_path_passes_under_the_end():
    """Nibelungenbruecke, Urfahr end: a riverside path passes under the deck close to its end.
    The deck used to be solved alone between fixed ends: its clearance cone made a 6 % up / 6 %
    down spike right after the abutment (a ski jump). Decks are now solved with their approaches
    (the requirement is a floor), so the grade changes smoothly across the end."""
    t = Terrain(np.zeros((200, 200), np.float32), 2.0, -200.0, -200.0)
    c = st.Clearance()
    c.add(np.array([[-100.0, -40.0], [-100.0, 40.0]]), np.array([-4.0, -4.0]), 1.5, st.CLEARANCE["path"], 0)
    ways = [NetWay(1, [1, 2], np.array([[-190.0, 0.0], [-125.0, 0.0]]), 6.0, False, rank=7),
            NetWay(2, [2, 3], np.array([[-125.0, 0.0], [125.0, 0.0]]), 6.0, True, layer=1, rank=7),
            NetWay(3, [3, 4], np.array([[125.0, 0.0], [190.0, 0.0]]), 6.0, False, rank=7)]
    net = RoadNetwork(ways, t, 0.1, c)
    pts = np.vstack([w.sxz for w in ways])
    ys = np.concatenate([[net.height[s] for s in w.sid] for w in ways])
    keep = np.concatenate([[True], np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-6])
    pts, ys = pts[keep], ys[keep]
    s = st.arclength(pts)
    g = np.diff(ys) / np.diff(s)
    near = (s[1:-1] > 30.0) & (s[1:-1] < 110.0)  # 40 m either side of the west abutment
    assert np.abs(np.diff(g))[near].max() < 0.03, "no kink (was 12 %): the grade changes by < 3 % per support"
    x = pts[:, 0]
    deck = float(np.interp(-100.0, x, ys))
    depth = st.deck_depth(st.BEAM, st.ROAD, 250.0, np.array([25.0]))[0]
    assert deck - depth - (-4.0) >= st.CLEARANCE["path"] - 0.05, "the path keeps its clearance"
def test_straight_level_is_linear_by_distance():
    p = np.array([[0.0, 0.0], [30.0, 0.0], [30.0, 10.0]])
    y = st.straight_level(p, 1.0, 5.0)
    assert y.tolist() == pytest.approx([1.0, 4.0, 5.0])


def test_tunnel_profile_stays_under_the_ceiling_where_reachable():
    s = np.linspace(0, 400, 201)
    ceiling = np.where((s > 150) & (s < 250), -6.0, 50.0)  # a shallow section in the middle
    y = st.tunnel_profile(s, 0.0, 0.0, ceiling)
    assert y[0] == 0.0 and y[-1] == 0.0
    assert (y[(s > 150) & (s < 250)] <= -6.0 + 1e-9).all()
    assert np.abs(np.diff(y) / np.diff(s)).max() <= st.MAX_GRADE[st.ROAD] + 1e-9


def test_tunnel_profile_never_drops_steeply_at_the_ends():
    s = np.linspace(0, 40, 21)
    y = st.tunnel_profile(s, 0.0, 0.0, np.full(len(s), -20.0))
    assert np.abs(np.diff(y) / np.diff(s)).max() <= st.MAX_GRADE[st.ROAD] + 1e-9


# --- clearance ----------------------------------------------------------------------------------


def test_clearance_counts_only_lower_unconnected_ways():
    c = st.Clearance()
    c.add(np.array([[0.0, -50.0], [0.0, 50.0]]), np.array([2.0, 2.0]), 4.0, 4.5, 0, nodes=[7])
    bridge = np.column_stack([np.linspace(-50, 50, 51), np.zeros(51)])
    req = c.required(bridge, 5.0, 1)
    assert req.max() == pytest.approx(6.5)
    assert np.isinf(req[0]) and np.isinf(req[-1])
    assert np.isinf(c.required(bridge, 5.0, 0)).all(), "same layer does not count"
    assert np.isfinite(c.required(bridge, 5.0, 1, nodes=[7])).any(), "a connected way crossing elsewhere counts"
    c2 = st.Clearance()
    c2.add(np.array([[0.0, -50.0], [0.0, 0.0]]), np.array([2.0, 2.0]), 4.0, 4.5, 0, nodes=[7, 8])  # ends on the bridge
    assert np.isinf(c2.required(bridge, 5.0, 1, nodes=[8])).all(), "a way joining at a shared node does not count"
    assert c.blocked(1).contains(Polygon([(-1, -1), (1, -1), (1, 1), (-1, 1)]))


def test_bridge_over_a_road_clears_it_in_the_network():
    t = Terrain(np.zeros((120, 120), np.float32), 2.0, -120.0, -120.0)
    c = st.Clearance()
    under = NetWay(10, [20, 21], np.array([[0.0, -100.0], [0.0, 100.0]]), 4.0, False)
    ways = [NetWay(1, [1, 2], np.array([[-170.0, 0.0], [-150.0, 0.0]]), 4.0, False),
            NetWay(2, [2, 3], np.array([[-150.0, 0.0], [150.0, 0.0]]), 4.0, True, layer=1),
            NetWay(3, [3, 4], np.array([[150.0, 0.0], [170.0, 0.0]]), 4.0, False), under]
    net = RoadNetwork(ways, t, 0.1, c)
    pts, y = net.profile(ways[1])
    at = np.argmin(np.abs(pts[:, 0]))
    depth = st.deck_depth(st.BEAM, st.ROAD, 300.0)
    assert y[at] >= 0.1 + st.CLEARANCE["road"] + depth - 0.05


def test_tunnel_dead_end_is_dropped_and_a_through_tunnel_is_lowered():
    h = np.zeros((120, 120), np.float32)
    h[:, 50:70] = 3.0  # a low embankment across x = -20..20
    t = Terrain(h, 2.0, -120.0, -120.0)
    ways = [NetWay(1, [1, 2], np.array([[-110.0, 0.0], [-70.0, 0.0]]), 4.0, False),
            NetWay(2, [2, 3], np.array([[-70.0, 0.0], [70.0, 0.0]]), 4.0, False, True, -1),
            NetWay(3, [3, 4], np.array([[70.0, 0.0], [110.0, 0.0]]), 4.0, False),
            NetWay(4, [5, 6], np.array([[0.0, -100.0], [0.0, -60.0]]), 3.0, False, True, -1)]
    net = RoadNetwork(ways, t, 0.1)
    assert net.dropped == {4}
    pts, y = net.profile(ways[1])
    mid = np.abs(pts[:, 0]) < 5
    assert (y[mid] <= 3.0 - st.TUBE_HEIGHT[st.ROAD] - st.PROFILE_COVER + 1e-6).all()


# --- decks and supports ----------------------------------------------------------------------


def test_two_bridge_ways_make_one_deck_with_abutments_only_at_the_ends():
    a = _way(1, [1, 2], [[0, 0], [60, 0]], 10.0)
    b = _way(2, [2, 3], [[60, 0], [120, 0]], 10.0)
    decks = st.build_decks([a, b], [], st.Clearance(), _flat(0.0))
    assert len(decks) == 1
    d = decks[0]
    assert d.length == pytest.approx(120.0)
    abut = [u for u in d.supports if u.kind == st.ABUTMENT]
    assert [u.station for u in abut] == [2.0, 118.0]
    piers = [u for u in d.supports if u.kind != st.ABUTMENT]
    assert len(piers) == 3  # 120 m at 35 m spacing
    s = st.arclength(d.pts)
    for u in piers:
        assert u.y_top == pytest.approx(10.0 - np.interp(u.station, s, d.depth))
        assert u.y_bottom == pytest.approx(-0.5)
    assert d.depth[0] < d.depth[len(s) // 2], "the girder is thinner at the abutments"


def test_piers_avoid_a_road_underneath_and_low_decks_get_none():
    c = st.Clearance()
    c.add(np.array([[60.0, -50.0], [60.0, 50.0]]), np.array([0.0, 0.0]), 5.0, 4.5, 0)
    d = st.build_decks([_way(1, [1, 2], [[0, 0], [120, 0]], 10.0)], [], c, _flat(0.0))[0]
    for u in d.supports:
        if u.kind != st.ABUTMENT:
            assert abs(u.x - 60.0) > 5.0 + 1.0 + u.width / 2 - 1e-6
    low = st.build_decks([_way(1, [1, 2], [[0, 0], [120, 0]], 2.0)], [], st.Clearance(), _flat(0.0))[0]
    assert all(u.kind == st.ABUTMENT for u in low.supports)


def test_each_road_on_an_outline_has_its_own_deck_at_its_own_height():
    outline = st.Outline(900, Polygon([(-2, -12), (102, -12), (102, 12), (-2, 12)]), {"bridge:structure": "arch"})
    a = _way(1, [1, 2], [[0, 5], [100, 5]], 25.0, half=4.0)  # two carriageways, high enough for an arch below
    b = _way(2, [3, 4], [[0, -5], [100, -5]], 24.0, half=4.0)
    decks = sorted(st.build_decks([a, b], [outline], st.Clearance(), _flat(0.0)), key=lambda d: d.osm_id)
    assert [d.osm_id for d in decks] in ([2, 900], [1, 900])
    for d in decks:
        assert d.structure == st.ARCH and d.depth.min() < d.depth.max(), "arch soffit"
        mid = len(d.pts) // 2
        # Own width outside; inside the two decks meet halfway (no gap, no railing between them).
        assert sorted([d.w_left[mid], d.w_right[mid]]) == pytest.approx([4.5, 5.0])
        inner_left = d.w_left[mid] > d.w_right[mid]
        assert (d.parapet_left, d.parapet_right)[0 if inner_left else 1] == st.P_NONE
        assert (d.parapet_left, d.parapet_right)[1 if inner_left else 0] != st.P_NONE
    assert {round(float(d.y.max()), 3) for d in decks} == {25.0, 24.0}


def test_paths_beside_a_road_widen_its_deck_and_far_paths_get_their_own():
    outline = st.Outline(901, Polygon([(-2, -40), (102, -40), (102, 12), (-2, 12)]), {})
    road = _way(1, [1, 2], [[0, 0], [100, 0]], 12.0, half=4.0)
    near = _way(2, [3, 4], [[0, 7], [100, 7]], 11.0, carries=st.PATH, half=1.5)
    far = _way(3, [5, 6], [[0, -35], [100, -35]], 11.0, carries=st.PATH, half=1.5)
    decks = st.build_decks([road, near, far], [outline], st.Clearance(), _flat(0.0))
    assert sorted(d.osm_id for d in decks) == [3, 901]
    d = next(d for d in decks if d.osm_id == 901)
    mid = len(d.pts) // 2
    # Left of a way running +x is -z: the path at z = +7 widens the right side.
    assert d.w_right[mid] == pytest.approx(7.0 + 1.5 + st.PARAPET_MARGIN) and d.w_left[mid] == pytest.approx(4.5)
    assert near.y == pytest.approx(np.full(len(near.y), 12.0)), "levelled onto the deck"


def test_rail_deck_is_at_formation_level():
    r = _way(5, [1, 2], [[0, 0], [40, 0]], 10.65, carries=st.RAIL, half=st.RAIL_HALF)
    d = st.build_decks([r], [], st.Clearance(), _flat(0.0))[0]
    assert d.y == pytest.approx(np.full(len(d.y), 10.0))
    assert d.carries == st.RAIL


# --- tunnels --------------------------------------------------------------------------------------


def test_tube_runs_from_portal_to_portal_with_portal_holes():
    """The tube follows the OSM tunnel way end to end (a bored tunnel under a hill); each portal gets
    a hole; roads have their approach carved by the road carve, so no cutting."""
    def hill(x, z):  # steep portal faces: the ground covers the roof right at the OSM ends
        x = np.asarray(x, float)
        return np.clip(30.0 - np.abs(x - 100.0) * 0.5, 0.0, None) + np.where(np.abs(x - 100.0) <= 100.0, 10.0, 0.0)

    w = _way(7, [1, 2], [[0, 0], [200, 0]], 0.0, bridge=False, tunnel="tunnel", layer=-1)
    tubes, holes, cuts = st.build_tubes([w], hill)
    assert len(tubes) == 1 and len(holes) == 2 and not cuts
    tb = tubes[0]
    assert tb.pts[0] == pytest.approx([0, 0]) and tb.pts[-1] == pytest.approx([200, 0])
    assert tb.portal_start and tb.portal_end and tb.shape == st.ARCHED
    assert np.diff(st.arclength(tb.pts)).max() <= st.TUNNEL_STEP + 1e-9
    for h in holes:
        assert Polygon(h).is_valid and Polygon(h).area > 0
        # From HOLE_OUTWARD outside the portal to a few metres inside (the fill covers the rest).
        assert Polygon(h).bounds[2] - Polygon(h).bounds[0] < st.HOLE_OUTWARD + st.PORTAL_HOLE_IN + 5.0


def test_culvert_is_a_pipe():
    w = _way(8, [1, 2], [[0, 0], [12, 0]], 1.0, carries=st.WATER, half=0.75, bridge=False, tunnel="culvert",
             layer=-1)
    tubes, holes, _ = st.build_tubes([w], _flat(3.0))
    assert len(tubes) == 1 and not holes
    assert tubes[0].shape == st.PIPE and tubes[0].carries == st.WATER and tubes[0].width == pytest.approx(1.5)


# --- split and pack -------------------------------------------------------------------------------


def test_split_by_owner_shares_the_cut_point():
    pts = np.column_stack([np.linspace(-10, 10, 11), np.zeros(11), np.zeros(11)])
    attrs = np.column_stack([np.linspace(0, 1, 11)])

    def owners(p):
        p = np.asarray(p).reshape(-1, 3)
        return np.where(p[:, 0] < 0.5, 0, 1)

    pieces = st.split_by_owner(pts, attrs, owners)
    assert [p.owner for p in pieces] == [0, 1]
    a, b = pieces
    assert np.allclose(a.pts[-1], b.pts[0]) and abs(a.pts[-1, 0] - 0.5) < 1e-3
    assert a.attrs[-1, 0] == pytest.approx(0.525, abs=1e-3)
    assert (a.open_start, a.open_end, b.open_start, b.open_end) == (False, True, True, False)


def test_pack_layout_and_roundtrip():
    pts = np.arange(12, dtype=float).reshape(2, 6)
    sups = [(st.ABUTMENT, st.CONCRETE, 1, 2, 3, 0, 0.5, 8, 2)]
    tun = (st.ARCHED, st.ROAD, st.UNLIT, st.OSM_WAY, 42, 9.0, 4.7, np.zeros((3, 3)))
    hole = np.array([[0, 0], [1, 0], [1, 1]], float)
    raw = st.pack([(st.TRUSS, st.STEEL, st.RAIL, st.END_OPEN, 1, 2, st.OSM_WAY, 2 ** 40, 0, 0, 5.0, pts, sups)],
                  [tun], [hole])
    assert len(raw) == 20 + (32 + 2 * 24 + 4 + 32) + (28 + 3 * 12) + (4 + 3 * 8)
    assert struct.unpack_from("<4sIIII", raw) == (b"OBST", 1, 1, 1, 1)
    back = st.unpack(raw)
    d = back["decks"][0]
    assert (d["structure"], d["material"], d["carries"], d["flags"], d["osm_id"]) == \
        (st.TRUSS, st.STEEL, st.RAIL, st.END_OPEN, 2 ** 40)
    assert np.allclose(d["points"], pts) and d["supports"][0][:2] == (st.ABUTMENT, st.CONCRETE)
    assert back["tunnels"][0]["osm_id"] == 42 and back["tunnels"][0]["flags"] == st.UNLIT
    assert np.allclose(back["holes"][0], hole)
    assert back["decks"][0]["supports"][0][6] == pytest.approx(0.5, abs=1e-6), "unpack inverts pack"


def test_supports_go_across_the_deck_in_the_game_convention():
    # The game draws a support's long axis along (cos h, -sin h) in x, z (src/structures; its
    # test puts a wall pier across an east-running deck with h = pi/2). A pier of a deck
    # running east must reach the wire that way, or the game draws it along the deck (and a
    # pylon's legs one behind the other in the lanes).
    d = st.build_decks([_way(1, [1, 2], [[0, 0], [120, 0]], 12.0)], [], st.Clearance(), _flat(0.0))[0]
    pier = next(u for u in d.supports if u.kind != st.ABUTMENT)
    pts = np.array([[0.0, 12.0, 0.0, 4.5, 4.5, 1.5], [120.0, 12.0, 0.0, 4.5, 4.5, 1.5]])
    raw = st.pack([(st.BEAM, st.CONCRETE, st.ROAD, 0, 1, 1, st.OSM_WAY, 1, 0, 0, 0.0, pts,
                    [(pier.kind, pier.material, pier.x, pier.y_top, pier.z, pier.y_bottom, pier.heading,
                      pier.length, pier.width)])], [], [])
    wire = struct.unpack_from("<BBH7f", raw, 20 + 32 + 2 * 24 + 4)[7]
    assert abs(np.cos(wire)) == pytest.approx(0.0, abs=1e-6), "long axis across the east-running deck"
    assert abs(np.sin(wire)) == pytest.approx(1.0, abs=1e-6)


# --- carve ----------------------------------------------------------------------------------------


def test_carve_cuts_ground_poking_into_the_deck_and_keeps_the_gap():
    h = np.zeros((40, 40), np.float32)
    h[:, :8] = 9.5  # a bank under the west end of the deck
    t = Terrain(h, 2.0, -40.0, -40.0)
    pts = np.column_stack([np.linspace(-30, 30, 31), np.zeros(31)])
    ys = np.full(31, 10.0)
    st.carve(t, [(pts, ys, np.full(31, 5.0), np.full(31, 5.0), np.full(31, 1.3))])
    assert t.sample(-30.0, 0.0) <= 10.0 - 1.3 + 1e-5
    assert t.sample(0.0, 0.0) == pytest.approx(0.0)
    assert t.sample(-30.0, 20.0) == pytest.approx(9.5), "outside the deck untouched"


def test_carve_depth_keeps_the_embankment_at_true_ends():
    d = st.Deck(1, st.OSM_WAY, st.BEAM, st.CONCRETE, st.ROAD, 1, np.column_stack([np.linspace(0, 40, 21), np.zeros(21)]),
                np.full(21, 10.0), np.full(21, 5.0), np.full(21, 5.0), np.full(21, 2.0), st.P_CONCRETE, st.P_CONCRETE,
                open_end=True)
    below = d.carve_below()
    assert below[0] == pytest.approx(0.1) and below[10] == pytest.approx(2.3) and below[-1] == pytest.approx(2.3)


def test_tags():
    assert st.tunnel_kind({"tunnel": "building_passage"}) is None
    assert st.tunnel_kind({"tunnel": "yes"}) == "tunnel"
    assert st.tunnel_kind({"tunnel": "culvert"}) == "culvert"
    assert st.layer_of({"layer": "x"}, 1) == 1 and st.layer_of({"layer": "-2"}, 0) == -2
    assert st.layer_of({}, -1) == -1
    assert st.layer_of({"layer": "inf"}, 1) == 1 and st.layer_of({"layer": "nan"}, 0) == 0


def test_layer_of_reads_osmium_tag_lists(tmp_path):
    # osmium's TagList.get only accepts a string default: an int default made every OSM layer
    # read as the default (all bridges layer 1), so stacked ramps never cleared each other.
    osm = tmp_path / "w.osm"
    osm.write_text('<osm version="0.6"><node id="1" lat="0" lon="0"/><node id="2" lat="0" lon="0.001"/>'
                   '<way id="7"><nd ref="1"/><nd ref="2"/><tag k="bridge" v="yes"/><tag k="layer" v="2"/></way>'
                   '<way id="8"><nd ref="1"/><nd ref="2"/><tag k="bridge" v="yes"/></way></osm>')
    got = {w.id: st.layer_of(w.tags, 1) for w in osmium.FileProcessor(str(osm), osmium.osm.WAY)}
    assert got == {7: 2, 8: 1}
    assert st.structure_type({"bridge:structure": "humpback"}) == st.ARCH
    assert st.material_of({}, st.TRUSS) == st.STEEL and st.material_of({"bridge:material": "wood"}, st.BEAM) == st.WOOD


def test_bridge_way_split_by_a_ground_node_in_its_middle():
    t = Terrain(np.zeros((120, 120), np.float32), 2.0, -120.0, -120.0)
    ways = [NetWay(1, [1, 2], np.array([[-110.0, 0.0], [-60.0, 0.0]]), 4.0, False),
            NetWay(2, [2, 3, 4], np.array([[-60.0, 0.0], [0.0, 0.0], [60.0, 0.0]]), 4.0, True, layer=1),
            NetWay(3, [4, 5], np.array([[60.0, 0.0], [110.0, 0.0]]), 4.0, False),
            NetWay(4, [3, 6], np.array([[0.0, 0.0], [0.0, 50.0]]), 2.0, False)]  # ramp down to the ground
    net = RoadNetwork(ways, t, 0.1, st.Clearance())
    _, y = net.profile(ways[1])
    assert np.isfinite(y).all()


def test_a_road_outline_deck_ignores_tram_and_path_profiles_and_levels_the_paths():
    outline = st.Outline(901, Polygon([(-2, -10), (102, -10), (102, 10), (-2, 10)]), {})
    road = _way(1, [1, 2], [[0, 0], [100, 0]], 12.0)
    path = _way(2, [3, 4], [[0, 7], [100, 7]], 9.0, carries=st.PATH, half=1.5)
    tram = _way(3, [5, 6], [[0, -4], [100, -4]], 8.0, carries=st.RAIL, half=st.RAIL_HALF)
    d = st.build_decks([road, path, tram], [outline], st.Clearance(), _flat(0.0))
    assert len(d) == 1 and d[0].carries == st.MIXED
    assert d[0].y == pytest.approx(np.full(len(d[0].y), 12.0))
    assert path.y == pytest.approx(np.full(len(path.y), 12.0))


def test_long_bridges_get_longer_spans_and_trams_on_road_bridges_have_no_deck():
    d = st.build_decks([_way(1, [1, 2], [[0, 0], [250, 0]], 20.0)], [], st.Clearance(), _flat(0.0))[0]
    assert len([u for u in d.supports if u.kind != st.ABUTMENT]) == 3
    tram = st.RawWay(9, [1, 2], np.array([[0.0, 1.0], [100.0, 1.0]]), {"railway": "tram"}, st.RAIL, st.RAIL_HALF, 1,
                     True, None)
    rail = st.RawWay(10, [3, 4], np.array([[0.0, 50.0], [100.0, 50.0]]), {"railway": "rail"}, st.RAIL, st.RAIL_HALF,
                     1, True, None)
    own = st.own_rail_structures([tram, rail], [(np.array([[0.0, 0.0], [100.0, 0.0]]), 5.0)])
    assert [w.osm_id for w in own] == [10]
    assert st.navigable({"CEMT": "VIb"}) and not st.navigable({"waterway": "river"})


def test_culvert_bed_lies_in_the_channel_below_the_road():
    def embankment(x, z):  # a 3 m road embankment over a channel 1 m deep running along x
        x, z = np.asarray(x, float), np.asarray(z, float)
        return np.where(np.abs(x) < 8, 3.0, 0.0) - np.where(np.abs(z) < 1.5, 1.0, 0.0)

    p = st.densify(np.array([[-6.0, 0.0], [6.0, 0.0]]), 2.0)  # OSM culvert ends on the embankment
    y = st.culvert_bed(p, embankment, 1.0)
    assert y[0] <= -0.9 and y[-1] <= -0.9
    assert (y <= embankment(p[:, 0], p[:, 1]) - 1.5 + 1e-9).all()


def test_tunnel_split_into_ways_is_one_tube_without_inner_portals():
    def hill(x, z):  # covers the roof right at the OSM ends
        x = np.asarray(x, float)
        return np.clip(30.0 - np.abs(x - 100.0) * 0.5, 0.0, None) + np.where(np.abs(x - 100.0) <= 100.0, 10.0, 0.0)

    a = _way(7, [1, 2], [[0, 0], [100, 0]], 0.0, bridge=False, tunnel="tunnel", layer=-1)
    b = _way(8, [2, 3], [[100, 0], [200, 0]], 0.0, bridge=False, tunnel="tunnel", layer=-1)
    c = _way(9, [2, 4], [[100, 0], [100, 60]], 0.0, bridge=False, tunnel="tunnel", layer=-1)  # junction inside
    tubes, holes, _ = st.build_tubes([a, b, c], hill)
    assert len(holes) == 3  # portals at the three real ends only
    portals = sorted([tuple(np.round(t.pts[0])) for t in tubes if t.portal_start] +
                     [tuple(np.round(t.pts[-1])) for t in tubes if t.portal_end])
    assert portals == [(0.0, 0.0), (100.0, 60.0), (200.0, 0.0)]
    # The branch opens into the main tube (widened over the junction): no wall across its lanes.
    for z in np.arange(0.0, 58.0, 2.0):
        for x in (97.0, 100.0, 103.0):
            assert _inside(tubes, x, z, 0.5), (x, z)


def test_tube_bridges_a_dip_in_the_cover():
    def hills(x, z):
        x = np.asarray(x, float)
        return np.where(np.abs(x - 100.0) < 10.0, 2.0, np.clip(30.0 - np.abs(x - 100.0) * 0.3, 0.0, None))

    w = _way(7, [1, 2], [[0, 0], [200, 0]], 0.0, bridge=False, tunnel="tunnel", layer=-1)
    tubes, holes, _ = st.build_tubes([w], hills)
    assert len(tubes) == 1 and len(holes) == 2


def test_rail_tunnel_tube_floor_is_the_formation_and_path_tunnels_get_no_tube_and_no_hole():
    """Rail has its own approach bed (rail.carve): its tube floor is the formation. A footway or
    path tunnel (a passage under a station, a subway under a street) stays underground: no tube,
    no portal hole, nothing carved at the surface."""
    def hill(x, z):
        return np.clip(30.0 - np.abs(np.asarray(x, float) - 100.0) * 0.5, 0.0, None)

    w = _way(7, [1, 2], [[0, 0], [200, 0]], 0.65, carries=st.RAIL, half=st.RAIL_HALF, bridge=False, tunnel="tunnel",
             layer=-1)
    tubes, _, _ = st.build_tubes([w], hill)
    assert tubes[0].y == pytest.approx(np.zeros(len(tubes[0].y)))
    p = _way(8, [3, 4], [[0, 50], [200, 50]], 0.3, carries=st.PATH, half=1.5, bridge=False, tunnel="tunnel", layer=-1)
    assert st.build_tubes([p], hill) == ([], [], [])


def test_cable_stayed_bridges_get_a_pylon_and_low_arches_become_tied_arches():
    cs = st.build_decks([_way(1, [1, 2], [[0, 0], [300, 0]], 20.0, tags={"bridge:structure": "cable-stayed"})],
                        [], st.Clearance(), _flat(0.0))[0]
    pylons = [u for u in cs.supports if u.kind == st.PYLON]
    assert len(pylons) == 1 and abs(pylons[0].station - 150.0) < 80.0 and cs.super_height >= 15.0
    low = st.build_decks([_way(2, [1, 2], [[0, 0], [300, 0]], 8.0, tags={"bridge:structure": "arch"})],
                         [], st.Clearance(), _flat(0.0))[0]
    assert low.structure == st.TIED_ARCH and low.super_height >= 6.0
    high = st.build_decks([_way(3, [1, 2], [[0, 0], [60, 0]], 25.0, tags={"bridge:structure": "arch"})],
                          [], st.Clearance(), _flat(0.0))[0]
    assert high.structure == st.ARCH and high.super_height == 0.0


def test_the_pylon_stands_on_the_deck_over_the_river_not_on_a_longer_ramp_of_the_outline():
    # VOEST-Brücke bypass (Urfahr): one cable-stayed outline holds a long on-ramp over land and
    # the shorter deck over the Danube; the pylon and its cables belong over the river.
    c = st.Clearance()
    river = np.column_stack([np.full(41, 300.0), np.linspace(-200, 200, 41)])
    c.add(river, np.zeros(41), 60.0, st.NAVIGABLE_CLEARANCE, 0, water=True)
    ramp = _way(1, [1, 2], [[-120, 0], [200, 0]], 12.0)  # 320 m, ends before the river
    main = _way(2, [2, 3], [[200, 0], [420, 0]], 12.0)  # 220 m over the river
    link = _way(3, [4, 2], [[100, -7], [200, 0]], 12.0, half=2.0)  # joins at node 2: three chains
    outline = st.Outline(906, Polygon([(-125, -8), (425, -8), (425, 8), (-125, 8)]), {"bridge:structure": "cable-stayed"})
    decks = st.build_decks([ramp, main, link], [outline], c, _flat(0.0))
    pylons = [(d, u) for d in decks for u in d.supports if u.kind == st.PYLON]
    assert len(pylons) == 1
    d, u = pylons[0]
    assert d.structure == st.CABLE_STAYED and 200.0 < u.x < 420.0
    assert all(d.structure == st.BEAM for d in decks if d.pts[:, 0].max() <= 200.0 + 1e-6)


def test_a_ditch_under_a_side_road_does_not_take_the_pylon_from_the_main_deck():
    c = st.Clearance()
    c.add(np.array([[-60.0, 50.0], [-60.0, -50.0]]), np.zeros(2), 0.5, 0.5, 0, water=True)  # 1 m ditch
    main = _way(1, [1, 2], [[0, 0], [300, 0]], 20.0)
    side = _way(2, [3, 1], [[-60, -5], [0, 0]], 20.0, half=2.0)  # joins at node 1, over the ditch
    stub = _way(3, [1, 4], [[0, 0], [-20, 5]], 20.0, half=2.0)  # a third way at node 1: three chains
    outline = st.Outline(908, Polygon([(-65, -8), (305, -8), (305, 8), (-65, 8)]), {"bridge:structure": "cable-stayed"})
    decks = st.build_decks([main, side, stub], [outline], c, _flat(0.0))
    pylons = [(d, u) for d in decks for u in d.supports if u.kind == st.PYLON]
    assert len(pylons) == 1 and pylons[0][1].x > 50.0, "the pylon stays on the 300 m main deck"


def _pylon_legs(u):
    """Footprints of the two legs the game draws for a wide pylon (an H across the deck)."""
    along = np.array([-np.sin(u.heading), -np.cos(u.heading)])  # long axis, as in st._footprint
    across = np.array([along[1], -along[0]])
    leg = max(u.width, 1.0)
    out = []
    for side in (-1.0, 1.0):
        c = np.array([u.x, u.z]) + along * side * (u.length / 2 - leg / 2)
        out.append(Polygon([c + along * a + across * b for a, b in
                            ((leg / 2, u.width / 2), (-leg / 2, u.width / 2), (-leg / 2, -u.width / 2),
                             (leg / 2, -u.width / 2))]))
    return out


def test_pylon_legs_stand_beside_every_deck_of_the_outline():
    # Two carriageways of one cable-stayed outline side by side (VOEST-Brücke) and a ramp of
    # another bridge alongside: the pylon is an H whose legs stand on none of their surfaces.
    c = st.Clearance()
    c.add(np.array([[150.0, -60.0], [150.0, 60.0]]), np.zeros(2), 60.0, st.NAVIGABLE_CLEARANCE, 0, water=True)
    north = _way(1, [1, 2], [[0, 5], [300, 5]], 20.0, half=4.5)
    south = _way(2, [3, 4], [[0, -5], [300, -5]], 20.0, half=4.5)
    ramp = _way(3, [5, 6], [[0, 20], [300, 20]], 16.0, half=3.0)  # another bridge, 6 m lower
    outline = st.Outline(907, Polygon([(-2, -12), (302, -12), (302, 12), (-2, 12)]), {"bridge:structure": "cable-stayed"})
    decks = st.build_decks([north, south, ramp], [outline], c, _flat(0.0))
    pylons = [u for d in decks for u in d.supports if u.kind == st.PYLON]
    assert len(pylons) == 1
    u = pylons[0]
    assert u.length > 3.0 * u.width, "an H across the decks, not a block in the lanes"
    for leg in _pylon_legs(u):
        for d in decks:
            assert not leg.intersects(_footprint(d)), f"a pylon leg stands on deck {d.osm_id}"
    for d in decks:  # the cross girder passes under the decks between the legs
        if d.osm_id in (1, 2, 907):
            k = int(np.argmin(np.abs(d.pts[:, 0] - u.x)))
            assert u.y_top <= d.y[k] - d.depth[k] + 1e-6
    assert u.y_top > 14.0, "not under the lower ramp beside the legs"


def _stayed(c, extra=(), length=200.0):
    main = _way(1, [1, 2], [[0, 0], [length, 0]], 20.0, half=4.0, tags={"bridge:structure": "cable-stayed"})
    decks = st.build_decks([main, *extra], [], c, _flat(0.0))
    d = next(d for d in decks if d.osm_id == 1 and any(u.kind == st.PYLON for u in d.supports))
    return d, next(u for u in d.supports if u.kind == st.PYLON), decks


def test_pylon_legs_may_stand_in_the_river_the_bridge_crosses():
    c = st.Clearance()
    c.add(np.array([[100.0, -80.0], [100.0, 80.0]]), np.zeros(2), 60.0, st.NAVIGABLE_CLEARANCE, 0, water=True)
    _, u, _ = _stayed(c)
    assert u.length == pytest.approx(2 * (4.0 + st.PARAPET_MARGIN + st.PYLON_GAP + st.PYLON_LEG))


def test_a_pylon_moves_along_the_deck_off_a_road_crossing_under_its_station():
    c = st.Clearance()
    c.add(np.array([[100.0, -80.0], [100.0, 80.0]]), np.zeros(2), 4.0, 4.5, 0, ramp=True)
    d, u, _ = _stayed(c)
    assert u.length < 2 * (4.5 + st.PYLON_GAP + st.PYLON_LEG) + 1e-6, "legs right beside the deck"
    road = Polygon([(96.0 - 1.0, -80), (104.0 + 1.0, -80), (104.0 + 1.0, 80), (96.0 - 1.0, 80)])
    for leg in _pylon_legs(u):
        assert not leg.intersects(road)


@pytest.mark.parametrize("length", [200.0, 120.0])  # super_height 30 m / 18 m (< the game's 25 m)
def test_the_pylon_keeps_its_height_when_its_girder_drops_under_a_lower_deck(length):
    alone_d, alone, _ = _stayed(st.Clearance(), length=length)
    low = _way(5, [8, 9], [[0, 8], [length, 8]], 8.0, half=1.5, carries=st.PATH)  # alongside, 12 m lower
    d, u, decks = _stayed(st.Clearance(), [low], length=length)
    assert u.y_top < alone.y_top - 5.0, "the girder passes under the low deck between the legs"
    def game_top(sup, deck):
        return sup.y_top + max(deck.super_height, st.GAME_MIN_PYLON)

    assert game_top(u, d) == pytest.approx(game_top(alone, alone_d), abs=1e-6)


def test_a_short_overpass_lifts_its_approaches_to_clear_the_motorway():
    t = Terrain(np.zeros((160, 160), np.float32), 2.0, -160.0, -160.0)
    c = st.Clearance()
    motorway = NetWay(10, [20, 21], np.array([[0.0, -150.0], [0.0, 150.0]]), 7.0, False)
    ways = [NetWay(1, [1, 2], np.array([[-150.0, 0.0], [-26.0, 0.0]]), 4.0, False),
            NetWay(2, [2, 3], np.array([[-26.0, 0.0], [26.0, 0.0]]), 4.0, True, layer=1),
            NetWay(3, [3, 4], np.array([[26.0, 0.0], [150.0, 0.0]]), 4.0, False), motorway]
    net = RoadNetwork(ways, t, 0.1, c)
    pts, y = net.profile(ways[1])
    depth = st.deck_depth(st.BEAM, st.ROAD, 52.0)
    under = y[np.argmin(np.abs(pts[:, 0]))] - depth - 0.1
    assert under >= st.CLEARANCE["road"] - 0.05, f"clearance {under:.2f}"
    ap, ay = net.profile(ways[0])
    grade = np.abs(np.diff(ay)) / np.linalg.norm(np.diff(ap, axis=0), axis=1)
    assert grade.max() <= st.MAX_GRADE[st.ROAD] + 0.02, "the approach ramps at the grade"
    _, my = net.profile(motorway)
    assert np.abs(my - 0.1).max() < 1e-6, "the motorway below stays on the ground"


def test_ways_along_a_bridge_do_not_count_as_passing_underneath():
    c = st.Clearance()
    # Tram track at grade continuing the bridge's line (approach), and a road crossing it.
    c.add(np.array([[-40.0, 0.0], [5.0, 0.0]]), np.array([0.0, 0.0]), 2.0, 5.7, 0, ramp=True)
    bridge = np.column_stack([np.linspace(0, 100, 51), np.zeros(51)])
    assert np.isinf(c.required(bridge, 5.0, 1)).all()
    c.add(np.array([[50.0, -30.0], [50.0, 30.0]]), np.array([0.0, 0.0]), 4.0, 4.5, 0, ramp=True)
    c.add(np.array([[70.0, -30.0], [70.0, 30.0]]), np.array([0.0, 0.0]), 1.0, 0.8, 0)  # a stream
    assert c.required(bridge, 5.0, 1).max() == pytest.approx(4.5)
    req = c.required(bridge, 5.0, 1, ramps_only=True)
    assert np.isinf(req[bridge[:, 0] > 65]).all(), "only roads and railways may lift the approaches"


def test_rail_tunnel_formation_stays_under_the_street_and_profiles_by_way_id():
    def street(x, z):
        return np.zeros(np.shape(np.asarray(x, float)))

    w = st.RawWay(5, [1, 2, 3], np.array([[0.0, 0.0], [500.0, 0.0], [1000.0, 0.0]]), {"railway": "tram"}, st.RAIL,
                  st.RAIL_HALF, -1, False, "tunnel")
    w2 = st.RawWay(6, [3, 4], np.array([[1000.0, 0.0], [1100.0, 0.0]]), {"railway": "tram"}, st.RAIL,
                   st.RAIL_HALF, -1, False, "tunnel")
    (sw,) = st.standalone([w, w2], street, lambda w: st.TRACK_HEIGHT, None)
    floor = sw.y - st.TRACK_HEIGHT
    mid = np.abs(sw.pts[:, 0] - 550.0) < 100
    assert (floor[mid] <= -(st.TRAM_TUBE_HEIGHT + st.PROFILE_COVER) + 1e-6).all()
    slope = np.abs(np.diff(floor)) / np.diff(st.arclength(sw.pts))
    assert slope.max() <= 0.06 + 1e-9
    prof = st.structure_profiles([sw])
    assert set(prof) == {5, 6} and prof[5][1] is sw.y


def _tram_tunnel(osm_id, nodes, pts, layer=-2):
    return st.RawWay(osm_id, nodes, np.asarray(pts, float), {"railway": "tram"}, st.RAIL, st.RAIL_HALF, layer, False,
                     "tunnel")


def test_tunnel_junctions_and_underground_track_ends_stay_under_the_street():
    """A tram tunnel under a station: two portals (nodes 1 and 3, where ground tracks join), a
    junction underground (node 2) and a siding ending underground (node 4). The junction and the
    siding's end stay below the street with cover (they used to rise to the street, each chain
    standing on the ground at its ends); only the two portals get holes."""
    ways = [_tram_tunnel(1, [1, 2], [[0, 0], [300, 0]]), _tram_tunnel(2, [2, 3], [[300, 0], [600, 0]]),
            _tram_tunnel(3, [2, 4], [[300, 0], [300, 150]])]
    deep = -(st.TRAM_TUBE_HEIGHT + st.PROFILE_COVER) + st.TRACK_HEIGHT + 1e-6
    out = st.standalone(ways, _flat(0.0), lambda w: st.TRACK_HEIGHT, None, daylight={1, 3})
    assert len(out) == 3
    for sw in out:
        at = {sw.nodes[0]: sw.y[0], sw.nodes[-1]: sw.y[-1]}
        for n in (2, 4):
            if n in at:
                assert at[n] <= deep, (sw.osm_id, n, at[n])
        for n in (1, 3):
            if n in at:
                assert at[n] == pytest.approx(st.TRACK_HEIGHT)
    tubes, holes, cuts = st.build_tubes(out, _flat(0.0))
    assert len(holes) == 2 and len(cuts) == 2
    ends = [(tb.pts[0], tb.portal_start) for tb in tubes] + [(tb.pts[-1], tb.portal_end) for tb in tubes]
    portals = sorted(tuple(np.round(p).astype(int)) for p, portal in ends if portal)
    # (on flat ground each portal moves in to where the ground covers the roof; the ramps in
    # front of them are open cuttings)
    assert len(portals) == 2 and 60 < portals[0][0] < 140 and 460 < portals[1][0] < 540
    assert all(p[1] == 0 for p in portals)
    for tb in tubes:  # every crown under the street, away from the portal ramps
        s = st.arclength(tb.pts)
        inner = (np.linalg.norm(tb.pts - [0, 0], axis=1) > 150) & (np.linalg.norm(tb.pts - [600, 0], axis=1) > 150)
        assert (tb.y[inner] + tb.height <= -st.PROFILE_COVER + 1e-6).all()
        assert s[-1] > 0


def test_a_tunnel_system_without_any_portal_lies_under_cover():
    """Tunnel ways that meet the surface nowhere (an underground loop between basements) are no
    ramp to the street at their ends."""
    ways = [_tram_tunnel(1, [1, 2], [[0, 0], [100, 0]]), _tram_tunnel(2, [2, 3], [[100, 0], [100, 100]]),
            _tram_tunnel(3, [2, 4], [[100, 0], [200, 0]])]
    out = st.standalone(ways, _flat(10.0), lambda w: st.TRACK_HEIGHT, None, daylight=set())
    floor = np.concatenate([sw.y for sw in out]) - st.TRACK_HEIGHT
    assert floor.max() <= 10.0 - st.TRAM_TUBE_HEIGHT - st.PROFILE_COVER + 1e-6
    tubes, holes, _ = st.build_tubes(out, _flat(10.0))
    assert not holes and not any(tb.portal_start or tb.portal_end for tb in tubes)


def test_no_abutment_on_a_road_passing_right_at_the_deck_end():
    c = st.Clearance()
    c.add(np.array([[3.0, -30.0], [3.0, 30.0]]), np.array([0.0, 0.0]), 3.0, 4.5, 0, ramp=True)  # road under the west end
    c.add(np.array([[37.0, -30.0], [37.0, 30.0]]), np.array([0.0, 0.0]), 1.0, 0.8, 0)  # a stream at the east bank
    d = st.build_decks([_way(1, [1, 2], [[0, 0], [40, 0]], 8.0, half=2.0)], [], c, _flat(0.0))[0]
    abut = [u for u in d.supports if u.kind == st.ABUTMENT]
    assert [round(u.station) for u in abut] == [38]


def test_a_sidewalk_along_the_approach_does_not_remove_the_abutment():
    c = st.Clearance()
    c.add(np.array([[-30.0, 3.0], [4.0, 3.0]]), np.array([0.0, 0.0]), 1.0, 2.5, 0)  # sidewalk beside the approach
    d = st.build_decks([_way(1, [1, 2], [[0, 0], [40, 0]], 8.0, half=2.0)], [], c, _flat(0.0))[0]
    assert sum(1 for u in d.supports if u.kind == st.ABUTMENT) == 2


def test_a_bridge_over_a_ramped_approach_clears_the_raised_ramp():
    t = Terrain(np.zeros((200, 200), np.float32), 2.0, -200.0, -200.0)
    c = st.Clearance()
    motorway = NetWay(10, [20, 21], np.array([[0.0, -190.0], [0.0, 190.0]]), 7.0, False)
    ways = [NetWay(1, [1, 2], np.array([[-190.0, 0.0], [-26.0, 0.0]]), 4.0, False),
            NetWay(2, [2, 3], np.array([[-26.0, 0.0], [26.0, 0.0]]), 4.0, True, layer=1),
            NetWay(3, [3, 4], np.array([[26.0, 0.0], [190.0, 0.0]]), 4.0, False), motorway,
            # A higher bridge crossing the (raised) eastern approach at x = 40.
            NetWay(5, [30, 31], np.array([[40.0, -190.0], [40.0, -60.0]]), 3.0, False),
            NetWay(6, [31, 32], np.array([[40.0, -60.0], [40.0, 60.0]]), 3.0, True, layer=2),
            NetWay(7, [32, 33], np.array([[40.0, 60.0], [40.0, 190.0]]), 3.0, False)]
    net = RoadNetwork(ways, t, 0.1, c)
    ap, ay = net.profile(ways[2])
    ramp_y = float(np.interp(40.0, ap[:, 0], ay))
    assert ramp_y > 1.0, "the approach was raised"
    bp, by = net.profile(ways[5])
    deck = float(by[np.argmin(np.abs(bp[:, 1]))])
    assert deck - st.deck_depth(st.BEAM, st.ROAD, 120.0) - ramp_y >= st.CLEARANCE["road"] - 0.05


def test_pack_refuses_non_finite_and_out_of_range_values():
    good = np.array([[0, 0, 0, 2, 2, 1], [5, 0, 0, 2, 2, 1]], float)
    deck = (st.BEAM, st.CONCRETE, st.ROAD, 0, 1, 1, st.OSM_WAY, 1, 0.0, 0.0, 0.0)
    st.pack([(*deck, good, [])], [], [])
    with pytest.raises(ValueError):
        st.pack([(*deck, np.where(good == 5, np.nan, good), [])], [], [])
    with pytest.raises(ValueError):
        st.pack([(*deck, np.where(good == 1, 50.0, good), [])], [], [])  # depth > 30
    with pytest.raises(ValueError):
        st.pack([], [(st.BOX, st.ROAD, 0, st.OSM_WAY, 1, 2.0, 4.0, np.zeros((2, 3)))], [])  # width < 3


def test_split_points_shares_cut_points_and_respects_the_limit():
    assert st.split_points(10, 16) == [(0, 9)]
    r = st.split_points(40000)
    assert r[0][0] == 0 and r[-1][1] == 39999
    assert all(b - a + 1 <= st.MAX_ITEM_POINTS for a, b in r)
    assert all(r[i][1] == r[i + 1][0] for i in range(len(r) - 1))


def test_pack_enforces_the_v03_limits_and_enums():
    pts = np.array([[0, 0, 0, 2, 2, 1], [5, 0, 0, 2, 2, 1]], float)
    deck = [st.BEAM, st.CONCRETE, st.ROAD, 0, 1, 1, st.OSM_WAY, 1, 0.0, 0.0, 0.0]
    tun = [st.BOX, st.ROAD, 0, st.OSM_WAY, 1, 8.0, 5.0, np.zeros((2, 3))]

    def deck_with(i, v):
        d = list(deck)
        d[i] = v
        return (*d, pts, [])

    for i, v in ((0, 6), (1, 5), (2, 4), (3, 8), (4, 6), (6, 3)):
        with pytest.raises(ValueError):
            st.pack([deck_with(i, v)], [], [])
    with pytest.raises(ValueError):  # pipe only for water, water only as pipe
        st.pack([], [(st.PIPE, st.ROAD, *tun[2:])], [])
    with pytest.raises(ValueError):
        st.pack([], [(st.BOX, st.WATER, 0, st.OSM_WAY, 1, 1.0, 1.0, np.zeros((2, 3)))], [])
    st.pack([], [(st.PIPE, st.WATER, 0, st.OSM_WAY, 1, 1.0, 1.0, np.zeros((2, 3)))], [])
    with pytest.raises(ValueError):
        st.pack([(*deck, pts, [(st.COLUMN, st.CONCRETE, 0, 1, 0, 0, 0, 1, 1)] * (st.MAX_DECK_SUPPORTS + 1))], [], [])
    with pytest.raises(ValueError):
        st.pack([(*deck, np.tile(pts[:1], (st.MAX_ITEM_POINTS + 1, 1)), [])], [], [])
    ring = np.column_stack([np.cos(np.arange(st.MAX_HOLE_VERTICES + 1)), np.sin(np.arange(st.MAX_HOLE_VERTICES + 1))])
    with pytest.raises(ValueError):
        st.pack([], [], [ring])
    with pytest.raises(ValueError):
        st.pack([], [], [ring[:4000]] * 17)  # 68000 hole vertices in one tile


def test_wide_culverts_are_pipes_too():
    w = _way(8, [1, 2], [[0, 0], [12, 0]], 1.0, carries=st.WATER, half=2.5, bridge=False, tunnel="culvert", layer=-1)
    tubes, _, _ = st.build_tubes([w], _flat(3.0))
    assert tubes[0].shape == st.PIPE and tubes[0].width == pytest.approx(5.0)


def test_road_clearance_from_maxheight_tags():
    assert st.road_clearance({}) == st.CLEARANCE["road"]
    assert st.road_clearance({"maxheight": "default"}) == st.CLEARANCE["road"]
    assert st.road_clearance({"maxheight": "3.5"}) == pytest.approx(3.5 + st.MAXHEIGHT_MARGIN)
    assert st.road_clearance({"maxheight": "3,8 m", "maxheight:physical": "4.05"}) == pytest.approx(4.05)
    assert st.road_clearance({"maxheight": "13'6\""}) == pytest.approx(13 * 0.3048 + 6 * 0.0254 + st.MAXHEIGHT_MARGIN)
    assert st.road_clearance({"maxheight": "below_default"}) == st.BELOW_DEFAULT_CLEARANCE
    assert st.parse_height("none") is None and st.parse_height("signals") is None
    assert st.parse_height("1'") is None and st.parse_height("100'") is None, "out of range in feet too"


def test_a_footbridge_clears_the_road_below_even_if_its_ends_sit_low():
    """Lentos footbridge over the Untere Donaulaende: the path's ends lie on low ground in the
    terrain model; the old profile kept the 8 % path grade and left the bus 1.9 m. Roads (and
    railways) below are now cleared in full: steep ramps (stairs), else raised deck ends."""
    road = st.Clearance()
    road.add(np.array([[40.0, -30.0], [40.0, 30.0]]), np.array([0.0, 0.0]), 4.0, 4.5, 0, ramp=True)
    for length in (84.0, 12.0):
        w = st.RawWay(7, [1, 2], np.array([[40.0 - length / 2, 0.0], [40.0 + length / 2, 0.0]]),
                      {"highway": "footway", "bridge": "yes"}, st.PATH, 1.5, 1, True, None)
        (sw,) = st.standalone([w], _flat(0.0), lambda w: 0.0, road)
        at = np.argmin(np.abs(sw.pts[:, 0] - 40.0))
        depth = st.deck_depth(st.BEAM, st.PATH, length, st.arclength(sw.pts))[at]
        assert sw.y[at] - depth >= 4.5 - 1e-3, f"{length} m footbridge clears the road"


def test_mapped_piers_set_the_pier_stations():
    piers = np.array([[50.0, 0.3], [50.0, -0.3], [80.0, 0.0], [300.0, 0.0]])  # two nodes of one pier, one elsewhere
    d = st.build_decks([_way(1, [1, 2], [[0, 0], [120, 0]], 10.0)], [], st.Clearance(), _flat(0.0), piers)[0]
    # Mapped piers are trusted: no extra pier in their 50 m span.
    assert [round(u.station) for u in d.supports if u.kind != st.ABUTMENT] == [50, 80]
    # One mapped pier on a long deck: the rest of it is not left unsupported.
    d = st.build_decks([_way(1, [1, 2], [[0, 0], [300, 0]], 10.0)], [], st.Clearance(), _flat(0.0),
                       np.array([[50.0, 0.0]]))[0]
    stations = [u.station for u in d.supports if u.kind != st.ABUTMENT]
    spacing = min(300.0 / 3.5, st.MAX_LONG_SPAN)  # a long bridge: 3-4 spans
    assert 50 in [round(x) for x in stations] and len(stations) >= 3
    assert max(np.diff([0.0] + stations + [300.0])) <= 2.5 * spacing


def test_a_partly_mapped_long_bridge_gets_no_overlong_span():
    piers = np.array([[100.0, 0.0], [300.0, 0.0]])
    d = st.build_decks([_way(1, [1, 2], [[0, 0], [600, 0]], 20.0)], [], st.Clearance(), _flat(0.0), piers)[0]
    stations = [u.station for u in d.supports if u.kind != st.ABUTMENT]
    assert {100, 300} <= {round(x) for x in stations}
    assert max(np.diff([0.0] + stations + [600.0])) <= st.MAPPED_MAX_SPAN + 1e-6


def test_mapped_towers_of_a_suspension_bridge_get_no_pier_in_the_main_span():
    w = _way(1, [1, 2], [[0, 0], [500, 0]], 40.0, tags={"bridge:structure": "suspension"})
    d = st.build_decks([w], [], st.Clearance(), _flat(0.0), np.array([[100.0, 0.0], [400.0, 0.0]]))[0]
    inner = [u for u in d.supports if u.kind != st.ABUTMENT and 110.0 < u.station < 390.0]
    assert not inner, "the 300 m main span stays open"


@pytest.mark.parametrize("kind,length,pier", [("cable-stayed", 600, 50.0), ("suspension", 800, 50.0),
                                               ("suspension", 800, 160.0)])
def test_a_side_deck_of_a_long_span_outline_fills_mapped_gaps_like_a_beam(kind, length, pier):
    outline = st.Outline(905, Polygon([(-2, -20), (length + 2, -20), (length + 2, 20), (-2, 20)]),
                         {"bridge:structure": kind})
    main = _way(1, [1, 2], [[0, 6], [length, 6]], 40.0, half=5.0)
    side = _way(2, [3, 4], [[0, -6], [300, -6]], 40.0, half=5.0)
    decks = st.build_decks([main, side], [outline], st.Clearance(), _flat(0.0), np.array([[pier, -6.0]]))
    d = next(d for d in decks if d.osm_id == 2)
    stations = [u.station for u in d.supports if u.kind != st.ABUTMENT]
    assert max(np.diff([0.0] + stations + [d.length])) <= st.MAPPED_MAX_SPAN + 1e-6


def test_a_pier_mapped_under_a_lower_bridge_does_not_carry_the_upper_one():
    low = _way(1, [1, 2], [[100, -60], [100, 60]], 8.0, layer=1)
    high = _way(2, [3, 4], [[0, 0], [200, 0]], 20.0, layer=2)
    decks = st.build_decks([low, high], [], st.Clearance(), _flat(0.0), np.array([[100.0, 0.0]]))
    d = next(d for d in decks if d.osm_id == 2)
    assert not d.pier_mapped
    assert len([u for u in d.supports if u.kind != st.ABUTMENT]) >= 3


def _crossing_ramp_ways():
    """A layer-1 bridge (x -150..150 along z = 0) with a layer-2 flyover ramp that leaves it at
    x = -120 and crosses back over it at x = 40, then lands on the ground at z = -150."""
    return [NetWay(1, [1, 2], np.array([[-300.0, 0.0], [-150.0, 0.0]]), 4.0, False),
            NetWay(2, [2, 3], np.array([[-150.0, 0.0], [-120.0, 0.0]]), 4.0, True, layer=1),
            NetWay(3, [3, 4], np.array([[-120.0, 0.0], [150.0, 0.0]]), 4.0, True, layer=1),
            NetWay(4, [4, 5], np.array([[150.0, 0.0], [300.0, 0.0]]), 4.0, False),
            NetWay(5, [3, 6, 7, 8], np.array([[-120.0, 0.0], [-40.0, 50.0], [40.0, 50.0], [40.0, -150.0]]), 3.0,
                   True, layer=2),
            NetWay(6, [8, 9], np.array([[40.0, -150.0], [40.0, -300.0]]), 3.0, False)]


def test_a_higher_layer_ramp_clears_the_bridge_it_leaves_and_crosses():
    # One connected deck network (an interchange): the flyover is part of the same component
    # as the bridge it crosses, yet must pass over it with the full clearance.
    t = Terrain(np.zeros((320, 320), np.float32), 2.0, -320.0, -320.0)
    ways = _crossing_ramp_ways()
    net = RoadNetwork(ways, t, 0.1, st.Clearance())
    bp, by = net.profile(ways[2])
    rp, ry = net.profile(ways[4])
    low = float(np.interp(40.0, bp[:, 0], by))
    k = np.argmin(np.hypot(rp[:, 0] - 40.0, rp[:, 1]))
    depth = st.deck_depth(st.BEAM, st.ROAD, 374.0)
    assert ry[k] - depth - low >= st.CLEARANCE["road"] - 0.05, f"{ry[k]:.2f} over {low:.2f}"
    grade = np.abs(np.diff(ry)) / np.maximum(np.linalg.norm(np.diff(rp, axis=0), axis=1), 1e-9)
    assert grade.max() <= st.MAX_GRADE[st.ROAD] + 0.02


def _footprint(d):
    nl = st.left_normals(d.pts)
    return Polygon(np.vstack([d.pts + nl * d.w_left[:, None], (d.pts - nl * d.w_right[:, None])[::-1]])).buffer(0)


def _side_parapets(d):
    return d.parapet_left, d.parapet_right


def test_decks_merging_at_a_node_have_no_parapet_where_they_run_side_by_side():
    # A link deck converging onto the main deck at node 2 (both at the same height, no outline):
    # where they run side by side the parapet between them would stand in the other's lane.
    main = _way(1, [1, 2, 3], [[0, 0], [100, 0], [200, 0]], 10.0)
    link = _way(2, [4, 2], [[0, 40], [50, 22], [80, 6], [100, 0]], 10.0, half=2.5)
    decks = st.build_decks([main, link], [], st.Clearance(), _flat(0.0))
    for d in decks:
        if d.length < 1.0:
            continue
        others = [o for o in decks if o is not d]
        nl = st.left_normals(d.pts)
        for k in range(0, len(d.pts), 3):
            for o in others:
                ol = LineString(o.pts)
                q = np.asarray(ol.interpolate(ol.project(Point(d.pts[k]))).coords[0])
                off = float(np.dot(q - d.pts[k], nl[k]))
                dist = float(np.linalg.norm(q - d.pts[k]))
                if dist < 1e-6 or abs(off) < 0.7 * dist:
                    continue  # ahead/behind (its continuation), not beside
                w_self = d.w_left[k] if off > 0 else d.w_right[k]
                w_o = float(np.median(np.maximum(o.w_left, o.w_right)))
                if dist < w_self + w_o - 0.5:  # the decks overlap here: no parapet on that side
                    assert _side_parapets(d)[0 if off > 0 else 1] == st.P_NONE, (d.osm_id, k, dist)
        for o in others:  # no parapet standing on another deck (up to the junction node)
            inside = _footprint(o).buffer(-0.5)
            for c, sgn in ((0, 1.0), (1, -1.0)):
                edge = d.pts + nl * (sgn * (d.w_left if c == 0 else d.w_right))[:, None]
                if any(inside.contains(Point(e)) for e in edge[1:-1]):
                    assert _side_parapets(d)[c] == st.P_NONE, (d.osm_id, o.osm_id, c)
    pieces = [d for d in decks if d.osm_id == 1 and d.pts[:, 0].max() <= 100.0 + 1e-6]
    assert len(pieces) >= 2, "the main deck is cut where the link comes alongside"
    assert any(st.P_NONE not in _side_parapets(d) for d in pieces), "away from the link it keeps its parapets"
    ends = sorted((tuple(d.pts[0].round(6)), tuple(d.pts[-1].round(6)), d.open_start, d.open_end) for d in pieces)
    for a, b in zip(ends[:-1], ends[1:]):
        assert a[1] == b[0] and a[3] and b[2], "pieces share the cut point and are open there"
    assert sum(1 for d in pieces for u in d.supports if u.kind == st.ABUTMENT) == 1, "one abutment, at x = 0"


def test_outline_decks_alongside_for_a_short_stretch_lose_the_parapet_only_there():
    # VOEST-Brücke: a link deck on the outline comes alongside the motorway deck only near its
    # end (less than half its length): no parapet there, the rest keeps it.
    outline = st.Outline(902, Polygon([(-5, -10), (205, -10), (205, 70), (-5, 70)]), {})
    main = _way(1, [1, 2], [[0, 0], [200, 0]], 12.0)
    link = _way(2, [3, 4, 5], [[0, 60], [120, 30], [200, 9]], 12.0, half=2.5)
    decks = st.build_decks([main, link], [outline], st.Clearance(), _flat(0.0))
    mains = sorted((d for d in decks if d.pts[:, 1].max() < 1.0), key=lambda d: d.pts[0, 0])
    assert len(mains) >= 2
    # The link lies at +z, i.e. on the right of the main deck (left of +x is -z).
    assert mains[0].parapet_right != st.P_NONE and mains[-1].parapet_right == st.P_NONE
    assert all(d.parapet_left != st.P_NONE for d in mains)


def _junction(ring, y):
    """RoadSurfaces of one level junction."""
    poly = Polygon(ring)
    return st.RoadSurfaces([], [poly], lambda _, q: np.where(shapely.intersects_xy(poly, q[:, 0], q[:, 1]), y, np.nan))


def test_a_junction_at_the_bridge_end_has_no_parapet_across_its_mouths():
    # Dießenleitenbachbrücke (line 33): the two-lane bridge ends at a three-lane road where a side
    # street joins; the junction reaches 10 m onto the bridge and lies 0.2 m below its profile.
    ring = [(20, -3.5), (24, -3.7), (26, -14), (32, -14), (34, -5), (34, 5), (20, 3.5)]  # the side street at -z (left)
    way = _way(1, [1, 2], [[0, 0], [30, 0]], 10.0)
    decks = st.build_decks([way], [], st.Clearance(), _flat(6.0), None, _junction(ring, 9.8))
    edge = lambda d, side, w: d.pts + st.left_normals(d.pts) * (side * w)[:, None]
    mouth = Polygon(ring).buffer(-st.EDGE_INSIDE)
    for d in decks:
        for side, w, kind in ((1, d.w_left, d.parapet_left), (-1, d.w_right, d.parapet_right)):
            assert kind == st.P_NONE or not LineString(edge(d, side, w)).intersects(mouth)
    assert [d.parapet_left != st.P_NONE for d in decks] == [True, False], "it stands up to the side street"
    assert all(d.parapet_right != st.P_NONE for d in decks), "the other side only spreads out a little"
    assert decks[-1].w_right[-1] > decks[0].w_right[0] + 0.3, "... and its parapet follows the carriageway"
    for d in decks:
        on = d.pts[:, 0] > 20.5
        assert np.all(d.y[on] <= 9.8 + 1e-9) and np.all(d.y[d.pts[:, 0] < 19.5] == 10.0), "the deck stays under the road"


def test_a_junction_below_a_bridge_leaves_its_parapets():
    way = _way(1, [1, 2], [[0, 0], [60, 0]], 10.0)
    ring = [(20, -15), (40, -15), (40, 15), (20, 15)]
    (d,) = st.build_decks([way], [], st.Clearance(), _flat(4.0), None, _junction(ring, 4.5))
    assert st.P_NONE not in _side_parapets(d) and np.all(d.y == 10.0)


def test_a_junction_corner_on_a_deck_point_is_no_error():
    # The cross line at that point may miss the polygon by rounding: an empty intersection.
    rng = np.random.default_rng(1)
    for a in rng.uniform(0, 2 * np.pi, 200):
        u = np.array([np.cos(a), np.sin(a)])
        way = _way(1, [1, 2], [[0, 0], 30 * u], 10.0)
        c = way.pts[len(way.pts) // 2]
        ring = [c, c + 9 * u + 4 * u[::-1] * [-1, 1], c + 9 * u - 4 * u[::-1] * [-1, 1]]
        assert st.build_decks([way], [], st.Clearance(), _flat(6.0), None, _junction(ring, 10.0))


def test_a_taper_without_a_side_road_keeps_its_parapets_at_the_wider_edge():
    # Two lanes grow to four over the bridge end: 2.5 m more on both sides, no road beside it.
    ring = [(20, -4), (26, -6.5), (40, -6.5), (40, 6.5), (26, 6.5), (20, 4)]
    way = _way(1, [1, 2], [[0, 0], [40, 0]], 10.0)
    decks = st.build_decks([way], [], st.Clearance(), _flat(6.0), None, _junction(ring, 10.0))
    assert all(st.P_NONE not in _side_parapets(d) for d in decks)
    assert decks[-1].w_left[-2] == pytest.approx(6.5 + st.PARAPET_MARGIN)


def test_paths_riding_on_a_deck_come_down_with_it():
    road = _way(1, [1, 2], [[0, 0], [60, 0]], 10.0)
    path = _way(2, [3, 4], [[0, 6], [60, 6]], 9.0, carries=st.PATH, half=1.0)
    outline = st.Outline(9, Polygon([(0, -5), (60, -5), (60, 8), (0, 8)]), {"man_made": "bridge"})
    decks = st.build_decks([road, path], [outline], st.Clearance(), _flat(4.0), None,
                           _junction([(40, -4), (60, -4), (60, 4), (40, 4)], 9.5))
    x = path.pts[:, 0]
    assert np.allclose(path.y[x > 41], 9.5) and np.allclose(path.y[x < 39], 10.0)
    assert min(float(d.y.min()) for d in decks) == pytest.approx(9.5)


def test_overlapping_junctions_count_at_their_own_heights():
    polys = [Polygon([(20, -6), (40, -6), (40, 6), (20, 6)]), Polygon([(22, -5), (38, -5), (38, 5), (22, 5)])]
    for ys in ((10.0, 4.0), (4.0, 10.0)):
        roads = st.RoadSurfaces([], polys, lambda j, q: np.where(
            shapely.intersects_xy(polys[j], q[:, 0], q[:, 1]), ys[j], np.nan))
        at = np.array([[30.0, 0.0]])
        assert roads.on(at, np.array([10.0]), st.TOUCH_DY)[0] and roads.on(at, np.array([4.0]), st.TOUCH_DY)[0]
        assert not roads.on(at, np.array([7.0]), st.TOUCH_DY)[0]
        (d, *_) = st.build_decks([_way(1, [1, 2], [[0, 0], [60, 0]], 10.0)], [], st.Clearance(), _flat(0.0), None, roads)
        upper = polys[ys.index(10.0)].bounds[3]
        assert d.y.min() == 10.0 and max(d.w_left.max(), d.w_right.max()) == pytest.approx(upper + st.PARAPET_MARGIN)


def test_overlapping_junctions_do_not_widen_a_deck_twice():
    wide = [Polygon([(20, -h), (40, -h), (40, h), (20, h)]) for h in (6.5, 9.5)]
    for polys in (wide, wide[::-1]):
        roads = st.RoadSurfaces([], polys, lambda j, q: np.where(
            shapely.intersects_xy(polys[j], q[:, 0], q[:, 1]), 10.0, np.nan))
        decks = st.build_decks([_way(1, [1, 2], [[0, 0], [60, 0]], 10.0)], [], st.Clearance(), _flat(4.0), None, roads)
        assert max(float(d.w_left.max()) for d in decks) == pytest.approx(6.5 + st.PARAPET_MARGIN)


def test_a_track_with_a_path_follows_no_road_junction():
    rail = _way(1, [1, 2], [[0, 0], [60, 0]], 10.0, carries=st.RAIL, half=2.5)
    path = _way(2, [3, 4], [[0, 4], [60, 4]], 9.9, carries=st.PATH, half=1.0)
    outline = st.Outline(9, Polygon([(0, -4), (60, -4), (60, 6), (0, 6)]), {"man_made": "bridge"})
    ring = [(40, -5), (60, -5), (60, 7), (40, 7)]
    (a,), (b,) = (st.build_decks([rail, path], [outline], st.Clearance(), _flat(4.0), None, r)
                  for r in (None, _junction(ring, 9.3)))
    assert a.carries == st.MIXED and np.array_equal(a.y, b.y) and np.array_equal(a.w_left, b.w_left)


def test_a_very_short_bridge_opens_to_a_side_street_too():
    way = _way(1, [1, 2], [[0, 0], [1.9, 0]], 10.0)
    ring = [(-5, -4), (-3, -20), (5, -20), (7, -4), (7, 4), (-5, 4)]  # the side street at -z (left)
    (d,) = st.build_decks([way], [], st.Clearance(), _flat(8.0), None, _junction(ring, 10.0))
    assert len(d.pts) == 2 and d.parapet_left == st.P_NONE and d.parapet_right != st.P_NONE


def test_a_narrow_side_street_between_two_deck_points_is_seen():
    way = _way(1, [1, 2], [[0, 0], [40, 0]], 10.0)
    i = len(way.pts) // 2
    (a, _), (b, _) = way.pts[i], way.pts[i + 1]
    m, h = (a + b) / 2, 0.35 * (b - a) + st.EDGE_INSIDE
    assert m - h + st.EDGE_INSIDE > a  # no deck point's edge is well inside it
    roads = st.RoadSurfaces([(np.array([[m, -30.0], [m, 0.0]]), np.array([10.0, 10.0]), h)])
    decks = st.build_decks([way], [], st.Clearance(), _flat(4.0), None, roads)
    d = next(d for d in decks if d.pts[0, 0] <= m <= d.pts[-1, 0])
    assert d.parapet_left == st.P_NONE and d.parapet_right != st.P_NONE
    assert len(decks) > 1 and decks[0].parapet_left != st.P_NONE


def test_parallel_decks_without_a_shared_node_have_no_parapet_in_each_others_lane():
    # A7: an exit deck and the main deck (no outline, no common node) overlap where they part.
    main = _way(1, [1, 2], [[0, 0], [80, 0]], 10.0)
    ramp = _way(2, [3, 4], [[0, 5], [30, 5.5], [80, 25]], 10.0, half=2.5)
    roads = st.RoadSurfaces([(w.pts, w.y, w.half) for w in (main, ramp)])
    decks = st.build_decks([main, ramp], [], st.Clearance(), _flat(4.0), None, roads)
    for d in decks:
        for side, w, kind in ((1, d.w_left, d.parapet_left), (-1, d.w_right, d.parapet_right)):
            e = d.pts + st.left_normals(d.pts) * (side * w)[:, None]
            assert kind == st.P_NONE or not roads.on(e[1:-1], d.y[1:-1], st.TOUCH_DY).any()
    last = max((d for d in decks if d.osm_id == 1), key=lambda d: d.pts[-1, 0])
    assert st.P_NONE not in _side_parapets(last), "apart from each other both keep them"


def test_stacking_conflicts_report_crossing_decks_without_clear_height():
    low = _way(1, [1, 2], [[-50, 0], [50, 0]], 6.0)
    high = _way(2, [3, 4], [[1, -50], [1, 50]], 9.0)  # 3 m above: bodies nearly touch
    clear = _way(3, [5, 6], [[20, -50], [20, 50]], 14.0)  # 8 m above: fine
    joined = _way(4, [2, 7], [[50, 0], [80, 40]], 6.0)  # continues the low deck at node 2
    decks = st.build_decks([low, high, clear, joined], [], st.Clearance(), _flat(0.0))
    got = st.stacking_conflicts(decks)
    assert [(c.upper, c.lower) for c in got] == [(2, 1)]
    assert got[0].gap < 3.0 and got[0].need == st.CLEARANCE["road"]
    assert (got[0].x, got[0].z) == pytest.approx((1.0, 0.0))


def test_stacking_conflicts_report_a_shallow_crossing():
    # A flyover crossing a ramp at ~20 degrees (VOEST-Brücke, Urfahr: the layer-2 bypass over
    # the on-ramp): shallow, but it leaves the other deck on both sides, so it is a crossing.
    low = _way(1, [1, 2], [[-100, 0], [100, 0]], 6.0)
    high = _way(2, [3, 4], [[-100, -36], [100, 36]], 9.0, layer=2)
    got = st.stacking_conflicts(st.build_decks([low, high], [], st.Clearance(), _flat(0.0)))
    assert [(c.upper, c.lower) for c in got] == [(2, 1)]
    assert (got[0].x, got[0].z) == pytest.approx((0.0, 0.0), abs=0.5)


def test_a_shallow_crossing_needs_the_clearance_but_a_way_running_along_does_not():
    c = st.Clearance()
    bridge = np.column_stack([np.linspace(-100, 100, 101), np.zeros(101)])
    # A tram track at grade that ends under the deck at a shallow angle: it never leaves it.
    c.add(np.array([[-100.0, -12.0], [0.0, 0.0]]), np.array([0.0, 0.0]), 1.5, 5.7, 0, ramp=True)
    assert np.isinf(c.required(bridge, 4.0, 1)).all()
    # A road crossing at ~20 degrees from one side of the deck to the other.
    c.add(np.array([[-100.0, -36.0], [100.0, 36.0]]), np.array([2.0, 2.0]), 3.0, 4.5, 0, ramp=True)
    req = c.required(bridge, 4.0, 1)
    assert req.max() == pytest.approx(6.5)
    assert np.isinf(req[np.abs(bridge[:, 0]) > 60]).all(), "only where the road is under the deck"


def test_a_shallow_crossing_counts_when_the_way_below_is_split_right_after_it():
    # One OSM way ends 15 m past the crossing, the next continues it: together they cross.
    c = st.Clearance()
    bridge = np.column_stack([np.linspace(-100, 100, 101), np.zeros(101)])
    k = np.array([-100.0, -36.0]), np.array([100.0, 36.0])
    cut = np.array([14.1, 5.08])  # ~15 m past the crossing at the origin
    c.add(np.array([k[0], cut]), np.array([2.0, 2.0]), 3.0, 4.5, 0, [1, 2], ramp=True)
    c.add(np.array([cut, k[1]]), np.array([2.0, 2.0]), 3.0, 4.5, 0, [2, 3], ramp=True)
    assert c.required(bridge, 4.0, 1).max() == pytest.approx(6.5)


def test_a_layer_2_flyover_clears_a_ramp_it_crosses_at_a_shallow_angle():
    t = Terrain(np.zeros((320, 320), np.float32), 2.0, -320.0, -320.0)
    ways = [NetWay(1, [1, 2], np.array([[-300.0, 0.0], [-150.0, 0.0]]), 4.0, False),
            NetWay(2, [2, 3], np.array([[-150.0, 0.0], [150.0, 0.0]]), 4.0, True, layer=1),
            NetWay(3, [3, 4], np.array([[150.0, 0.0], [300.0, 0.0]]), 4.0, False),
            NetWay(4, [5, 6], np.array([[-300.0, -110.0], [-150.0, -55.0]]), 3.0, False),
            NetWay(5, [6, 7], np.array([[-150.0, -55.0], [150.0, 55.0]]), 3.0, True, layer=2),
            NetWay(6, [7, 8], np.array([[150.0, 55.0], [300.0, 110.0]]), 3.0, False)]
    net = RoadNetwork(ways, t, 0.1, st.Clearance())
    bp, by = net.profile(ways[1])
    fp, fy = net.profile(ways[4])
    k = np.argmin(np.hypot(fp[:, 0], fp[:, 1]))
    low = float(np.interp(0.0, bp[:, 0], by))
    depth = st.deck_depth(st.BEAM, st.ROAD, 320.0)
    assert fy[k] - depth - low >= st.CLEARANCE["road"] - 0.05, f"{fy[k]:.2f} over {low:.2f}"


def test_a_ramp_merging_on_a_bridge_is_level_with_the_deck_where_they_touch():
    # The link starts on a 12 m high bank and joins the flat main deck at node 3 (0, 0): where
    # the two run side by side their surfaces must meet (no step between merging lanes).
    h = np.zeros((200, 200), np.float32)
    h[100:, :60] = 12.0  # the bank under the link's ground start (x < -80, z > 0)
    t = Terrain(h, 2.0, -200.0, -200.0)
    ways = [NetWay(1, [1, 2], np.array([[-190.0, 0.0], [-120.0, 0.0]]), 4.0, False, rank=9),
            NetWay(2, [2, 3, 4], np.array([[-120.0, 0.0], [0.0, 0.0], [120.0, 0.0]]), 4.0, True, layer=1, rank=9),
            NetWay(3, [4, 5], np.array([[120.0, 0.0], [190.0, 0.0]]), 4.0, False, rank=9),
            NetWay(4, [6, 7], np.array([[-190.0, 60.0], [-90.0, 45.0]]), 3.0, False, rank=7),
            NetWay(5, [7, 8, 3], np.array([[-90.0, 45.0], [-40.0, 9.0], [0.0, 0.0]]), 3.0, True, layer=1, rank=7)]
    net = RoadNetwork(ways, t, 0.1, st.Clearance())
    mp, my = net.profile(ways[1])
    lp, ly = net.profile(ways[4])
    main = LineString(mp)
    side = [k for k in range(len(lp)) if 0.5 < main.distance(Point(lp[k])) < 4.0 + 3.0]
    assert len(side) > 5
    step = [abs(ly[k] - np.interp(main.project(Point(lp[k])), st.arclength(mp), my)) for k in side]
    assert max(step) < 0.05, f"step {max(step):.2f} m between the merging decks"


def test_two_outline_decks_converging_on_one_node_have_no_parapet_between_them():
    # VOEST-Brücke north end: two link carriageways meet at one node and continue as one deck.
    # Near the node they meet halfway (_close_groups) with their centrelines a metre apart.
    outline = st.Outline(903, Polygon([(-5, -40), (205, -40), (205, 40), (-5, 40)]), {})
    a = _way(1, [1, 3], [[0, 30], [40, 2], [100, 0]], 12.0, half=2.5)
    b = _way(2, [2, 3], [[0, -30], [40, -2], [100, 0]], 12.0, half=2.5)
    c = _way(3, [3, 4], [[100, 0], [200, 0]], 12.0)
    decks = st.build_decks([a, b, c], [outline], st.Clearance(), _flat(0.0))
    node = np.array([100.0, 0.0])
    for d in decks:
        if d.pts[:, 0].max() > 100.0 + 1e-6 or np.linalg.norm(d.pts[-1] - node) > 1e-6:
            continue  # only the pieces of a and b reaching the node
        facing = 0 if d.pts[0, 1] > 0 else 1  # left of +x is -z: a (z > 0) has b on its left
        assert _side_parapets(d)[facing] == st.P_NONE, (d.osm_id, d.pts[0], _side_parapets(d))


def test_a_tunnel_of_two_layers_is_one_tube_network_not_a_dead_end():
    # A layer -1 tunnel way continuing as a layer -2 way between two portals: one network.
    h = np.zeros((120, 120), np.float32)
    h[:, 40:80] = 12.0  # a hill over x = -40..40
    t = Terrain(h, 2.0, -120.0, -120.0)
    ways = [NetWay(1, [1, 2], np.array([[-110.0, 0.0], [-60.0, 0.0]]), 4.0, False),
            NetWay(2, [2, 3], np.array([[-60.0, 0.0], [0.0, 0.0]]), 4.0, False, True, -1),
            NetWay(3, [3, 4], np.array([[0.0, 0.0], [60.0, 0.0]]), 4.0, False, True, -2),
            NetWay(4, [4, 5], np.array([[60.0, 0.0], [110.0, 0.0]]), 4.0, False)]
    net = RoadNetwork(ways, t, 0.1, st.Clearance())
    assert net.dropped == set()
    _, y = net.profile(ways[2])
    assert y.min() < 12.0 - st.TUBE_HEIGHT[st.ROAD], "the tube runs under the hill"


def test_cut_deck_pieces_keep_the_supports_of_the_whole_deck(monkeypatch):
    def build():
        main = _way(1, [1, 2, 3], [[0, 0], [100, 0], [200, 0]], 10.0)
        link = _way(2, [4, 2], [[0, 40], [50, 22], [80, 6], [100, 0]], 10.0, half=2.5)
        return [d for d in st.build_decks([main, link], [], st.Clearance(), _flat(0.0)) if d.osm_id == 1]

    pieces = build()
    monkeypatch.setattr(st, "_touch_runs", lambda decks, roads=None: {})
    (whole,) = build()
    assert len(pieces) >= 2
    got = sorted((u.kind, round(u.x, 1)) for d in pieces for u in d.supports)
    want = sorted((u.kind, round(u.x, 1)) for u in whole.supports)
    assert got == want and any(k != st.ABUTMENT for k, _ in want)
    for d in pieces:
        for u in d.supports:
            assert -1e-6 <= u.station <= d.length + 1e-6
            assert u.x == pytest.approx(float(np.interp(u.station, st.arclength(d.pts), d.pts[:, 0])), abs=1.0)


def test_stacking_conflicts_over_a_rail_deck_count_from_the_rail():
    rail = _way(1, [1, 2], [[-50, 0], [50, 0]], 6.0 + st.TRACK_HEIGHT, carries=st.RAIL)  # formation 6
    road = _way(2, [3, 4], [[1, -50], [1, 50]], 6.0 + 5.7 + 0.3 + 2.3)  # 5.7 + 0.3 over the formation
    decks = st.build_decks([rail, road], [], st.Clearance(), _flat(0.0))
    got = st.stacking_conflicts(decks)
    assert [(c.upper, c.lower) for c in got] == [(2, 1)], "only 0.3 m less the track over the rail"


def test_a_tunnel_starting_at_a_bridge_is_not_dropped():
    # Bridge over a ditch straight into a tunnel under a hill (they share node 3).
    h = np.zeros((140, 140), np.float32)
    h[:, 70:110] = 14.0  # the hill over x = 0..80
    h[:, 30:50] = -4.0  # the ditch under the bridge, x = -80..-40
    t = Terrain(h, 2.0, -140.0, -140.0)
    ways = [NetWay(1, [1, 2], np.array([[-130.0, 0.0], [-90.0, 0.0]]), 4.0, False),
            NetWay(2, [2, 3], np.array([[-90.0, 0.0], [-10.0, 0.0]]), 4.0, True, layer=1),
            NetWay(3, [3, 4], np.array([[-10.0, 0.0], [90.0, 0.0]]), 4.0, False, True, -1),
            NetWay(4, [4, 5], np.array([[90.0, 0.0], [130.0, 0.0]]), 4.0, False)]
    net = RoadNetwork(ways, t, 0.1, st.Clearance())
    assert net.dropped == set()
    _, ty = net.profile(ways[2])
    assert ty.max() < 14.0 - st.TUBE_HEIGHT[st.ROAD], "the tube stays under the hill"
    _, by = net.profile(ways[1])
    assert by.max() < 3.0, "the bridge does not climb onto a tube left at the terrain"


def test_cut_pieces_of_a_cable_stayed_deck_keep_one_pylon_deck():
    main = _way(1, [1, 2, 3], [[0, 0], [100, 0], [200, 0]], 30.0, tags={"bridge:structure": "cable-stayed"})
    link = _way(2, [4, 2], [[0, 40], [50, 22], [80, 6], [100, 0]], 30.0, half=2.5)
    pieces = [d for d in st.build_decks([main, link], [], st.Clearance(), _flat(0.0)) if d.osm_id == 1]
    assert len(pieces) >= 2
    stayed = [d for d in pieces if d.structure == st.CABLE_STAYED]
    assert len(stayed) == 1 and any(u.kind == st.PYLON for u in stayed[0].supports)
    assert all(d.structure == st.BEAM and d.super_height == 0.0 for d in pieces if d is not stayed[0])


def test_cut_pieces_of_a_truss_deck_keep_one_truss():
    main = _way(1, [1, 2, 3], [[0, 0], [100, 0], [200, 0]], 12.0, tags={"bridge:structure": "truss"})
    link = _way(2, [4, 2], [[0, 40], [50, 22], [80, 6], [100, 0]], 12.0, half=2.5)
    pieces = [d for d in st.build_decks([main, link], [], st.Clearance(), _flat(0.0)) if d.osm_id == 1]
    assert len(pieces) >= 2
    truss = [d for d in pieces if d.structure == st.TRUSS]
    assert len(truss) == 1 and truss[0].length == max(d.length for d in pieces)
    assert all(d.structure == st.BEAM and d.super_height == 0.0 for d in pieces if d is not truss[0])


def test_stacking_conflicts_use_the_maxheight_of_the_lower_deck():
    low = _way(1, [1, 2], [[-50, 0], [50, 0]], 6.0, tags={"maxheight": "3.5"})
    high = _way(2, [3, 4], [[1, -50], [1, 50]], 6.0 + 4.0 + 2.3)  # ~4 m under it: enough for 3.6 m
    decks = st.build_decks([low, high], [], st.Clearance(), _flat(0.0))
    assert next(d for d in decks if d.osm_id == 1).clear_under == pytest.approx(3.6)
    assert st.stacking_conflicts(decks) == []
    tall = _way(1, [1, 2], [[-50, 0], [50, 0]], 6.0, tags={"maxheight:physical": "5.2"})
    got = st.stacking_conflicts(st.build_decks([tall, high], [], st.Clearance(), _flat(0.0)))
    assert [(c.upper, c.lower, c.need) for c in got] == [(2, 1, 5.2)]


def test_a_bridge_whose_layer_changes_along_it_keeps_its_profile():
    def deck(layer2):
        t = Terrain(np.zeros((240, 240), np.float32), 2.0, -240.0, -240.0)
        ways = [NetWay(1, [1, 2], np.array([[-230.0, 0.0], [-200.0, 0.0]]), 4.0, False),
                NetWay(2, [2, 3], np.array([[-200.0, 0.0], [0.0, 0.0]]), 4.0, True, layer=1),
                NetWay(3, [3, 4], np.array([[0.0, 0.0], [200.0, 0.0]]), 4.0, True, layer=layer2),
                NetWay(4, [4, 5], np.array([[200.0, 0.0], [230.0, 0.0]]), 4.0, False),
                NetWay(5, [6, 7], np.array([[-60.0, -100.0], [-60.0, 100.0]]), 4.0, False)]  # under it
        net = RoadNetwork(ways, t, 0.1, st.Clearance())
        return np.concatenate([net.profile(ways[1])[1], net.profile(ways[2])[1]])

    assert deck(2) == pytest.approx(deck(1), abs=0.01), "layer 1 -> 2 along one bridge: same as all layer 1"


def test_a_flyover_continuing_into_the_lower_deck_network_still_clears_it():
    # VOEST bypass: the layer-2 flyover runs on as a layer-1 bridge (a plain continuation, no
    # junction) that joins the network of the deck it crosses: still split by layer.
    t = Terrain(np.zeros((320, 320), np.float32), 2.0, -320.0, -320.0)
    ways = _crossing_ramp_ways()[:5] + [
        NetWay(6, [8, 9], np.array([[40.0, -150.0], [150.0, -150.0]]), 3.0, True, layer=1),
        NetWay(7, [9, 4], np.array([[150.0, -150.0], [150.0, 0.0]]), 3.0, True, layer=1)]
    net = RoadNetwork(ways, t, 0.1, st.Clearance())
    bp, by = net.profile(ways[2])
    rp, ry = net.profile(ways[4])
    low = float(np.interp(40.0, bp[:, 0], by))
    k = np.argmin(np.hypot(rp[:, 0] - 40.0, rp[:, 1]))
    assert ry[k] - st.deck_depth(st.BEAM, st.ROAD, 374.0) - low >= st.CLEARANCE["road"] - 0.05


@pytest.mark.parametrize("x_first", [False, True])
def test_a_deck_over_the_lower_part_of_a_layer_changing_bridge_clears_it(x_first):
    t = Terrain(np.zeros((240, 240), np.float32), 2.0, -240.0, -240.0)
    a = [NetWay(1, [1, 2], np.array([[-230.0, 0.0], [-200.0, 0.0]]), 4.0, False),
         NetWay(2, [2, 3], np.array([[-200.0, 0.0], [0.0, 0.0]]), 4.0, True, layer=1),
         NetWay(3, [3, 4], np.array([[0.0, 0.0], [200.0, 0.0]]), 4.0, True, layer=2),
         NetWay(4, [4, 5], np.array([[200.0, 0.0], [230.0, 0.0]]), 4.0, False)]
    x = [NetWay(5, [6, 7], np.array([[-100.0, -230.0], [-100.0, -150.0]]), 4.0, False),
         NetWay(6, [7, 8], np.array([[-100.0, -150.0], [-100.0, 150.0]]), 4.0, True, layer=2),
         NetWay(7, [8, 9], np.array([[-100.0, 150.0], [-100.0, 230.0]]), 4.0, False)]
    ways = x + a if x_first else a + x
    net = RoadNetwork(ways, t, 0.1, st.Clearance())
    ap, ay = net.profile(a[1])
    xp, xy = net.profile(x[1])
    low = float(np.interp(-100.0, ap[:, 0], ay))
    top = float(np.interp(0.0, xp[:, 1], xy))
    assert top - st.deck_depth(st.BEAM, st.ROAD, 300.0) - low >= st.CLEARANCE["road"] - 0.05, (top, low)


@pytest.mark.parametrize("x_first", [False, True])
def test_a_middle_layer_deck_over_the_low_part_of_a_layer_1_to_3_bridge_does_not_cut_it(x_first):
    t = Terrain(np.zeros((240, 240), np.float32), 2.0, -240.0, -240.0)
    a = [NetWay(1, [1, 2], np.array([[-230.0, 0.0], [-200.0, 0.0]]), 4.0, False),
         NetWay(2, [2, 3], np.array([[-200.0, 0.0], [0.0, 0.0]]), 4.0, True, layer=1),
         NetWay(3, [3, 4], np.array([[0.0, 0.0], [200.0, 0.0]]), 4.0, True, layer=3),
         NetWay(4, [4, 5], np.array([[200.0, 0.0], [230.0, 0.0]]), 4.0, False)]
    x = [NetWay(5, [6, 7], np.array([[-100.0, -230.0], [-100.0, -150.0]]), 4.0, False),
         NetWay(6, [7, 8], np.array([[-100.0, -150.0], [-100.0, 150.0]]), 4.0, True, layer=2),
         NetWay(7, [8, 9], np.array([[-100.0, 150.0], [-100.0, 230.0]]), 4.0, False)]
    net = RoadNetwork(x + a if x_first else a + x, t, 0.1, st.Clearance())
    ap, ay = net.profile(a[1])
    xp, xy = net.profile(x[1])
    ya = float(np.interp(-100.0, ap[:, 0], ay))
    yx = float(np.interp(0.0, xp[:, 1], xy))
    hi, lo = max(ya, yx), min(ya, yx)
    assert hi - st.deck_depth(st.BEAM, st.ROAD, 300.0) - lo >= st.CLEARANCE["road"] - 0.05, (ya, yx)


@pytest.mark.parametrize("split", ["main", "ramp", "both"])
def test_merging_decks_stay_level_across_split_osm_ways(split):
    h = np.zeros((200, 200), np.float32)
    h[100:, :60] = 12.0
    t = Terrain(h, 2.0, -200.0, -200.0)
    if split in ("main", "both"):
        main = [NetWay(2, [2, 20], np.array([[-120.0, 0.0], [-20.0, 0.0]]), 4.0, True, layer=1, rank=9),
                NetWay(21, [20, 3, 4], np.array([[-20.0, 0.0], [0.0, 0.0], [120.0, 0.0]]), 4.0, True, layer=1, rank=9)]
    else:
        main = [NetWay(2, [2, 3, 4], np.array([[-120.0, 0.0], [0.0, 0.0], [120.0, 0.0]]), 4.0, True, layer=1, rank=9)]
    if split in ("ramp", "both"):
        ramp = [NetWay(5, [7, 8, 30], np.array([[-90.0, 45.0], [-40.0, 9.0], [-20.0, 4.5]]), 3.0, True, layer=1, rank=7),
                NetWay(51, [30, 3], np.array([[-20.0, 4.5], [0.0, 0.0]]), 3.0, True, layer=1, rank=7)]
    else:
        ramp = [NetWay(5, [7, 8, 3], np.array([[-90.0, 45.0], [-40.0, 9.0], [0.0, 0.0]]), 3.0, True, layer=1, rank=7)]
    ways = [NetWay(1, [1, 2], np.array([[-190.0, 0.0], [-120.0, 0.0]]), 4.0, False, rank=9), *main,
            NetWay(3, [4, 5], np.array([[120.0, 0.0], [190.0, 0.0]]), 4.0, False, rank=9),
            NetWay(4, [6, 7], np.array([[-190.0, 60.0], [-90.0, 45.0]]), 3.0, False, rank=7), *ramp]
    net = RoadNetwork(ways, t, 0.1, st.Clearance())
    mp = np.vstack([net.profile(w)[0] for w in main])
    my = np.concatenate([net.profile(w)[1] for w in main])
    order = np.argsort(mp[:, 0])
    mp, my = mp[order], my[order]
    main_line = LineString(mp)
    lp = np.vstack([net.profile(w)[0] for w in ramp])
    ly = np.concatenate([net.profile(w)[1] for w in ramp])
    side = [k for k in range(len(lp)) if 0.5 < main_line.distance(Point(lp[k])) < 4.0 + 3.0]
    assert len(side) > 5
    step = [abs(ly[k] - np.interp(lp[k, 0], mp[:, 0], my)) for k in side]
    assert max(step) < 0.05, f"step {max(step):.2f} m between the merging decks"


def test_merge_ties_near_the_node_survive_a_lower_class_far_piece():
    h = np.zeros((200, 200), np.float32)
    h[100:, :60] = 12.0
    t = Terrain(h, 2.0, -200.0, -200.0)
    main = NetWay(2, [2, 3, 4], np.array([[-120.0, 0.0], [0.0, 0.0], [120.0, 0.0]]), 4.0, True, layer=1, rank=9)
    far = NetWay(5, [7, 8, 30], np.array([[-90.0, 45.0], [-40.0, 9.0], [-20.0, 4.5]]), 3.0, True, layer=1, rank=5)
    near = NetWay(51, [30, 3], np.array([[-20.0, 4.5], [0.0, 0.0]]), 3.0, True, layer=1, rank=7)
    ways = [NetWay(1, [1, 2], np.array([[-190.0, 0.0], [-120.0, 0.0]]), 4.0, False, rank=9), main,
            NetWay(3, [4, 5], np.array([[120.0, 0.0], [190.0, 0.0]]), 4.0, False, rank=9),
            NetWay(4, [6, 7], np.array([[-190.0, 60.0], [-90.0, 45.0]]), 3.0, False, rank=5), far, near]
    net = RoadNetwork(ways, t, 0.1, st.Clearance())
    mp, my = net.profile(main)
    lp, ly = net.profile(near)
    step = [abs(ly[k] - np.interp(lp[k, 0], mp[:, 0], my)) for k in range(len(lp))]
    assert max(step) < 0.02, f"step {max(step):.3f} m next to the node"


# --- tunnels: covered roads, shared and separate tubes, cover fill --------------------------------


def test_tunnel_kinds_covered_roads_and_arcades():
    assert st.tunnel_kind({"highway": "motorway", "covered": "yes"}) == "covered"  # Einhausung Niedernhart
    assert st.tunnel_kind({"highway": "primary", "tunnel": "covered"}) == "covered"
    assert st.tunnel_kind({"highway": "residential", "covered": "yes", "tunnel:name": "Einhausung"}) == "covered"
    assert st.tunnel_kind({"highway": "motorway", "tunnel": "yes", "covered": "yes"}) == "tunnel"
    assert st.tunnel_kind({"highway": "service", "covered": "yes"}) is None  # roof over a yard
    assert st.tunnel_kind({"highway": "footway", "covered": "yes"}) is None  # arcade
    assert st.tunnel_kind({"highway": "service", "tunnel": "covered"}) == "tunnel"
    assert st.tunnel_kind({"highway": "primary", "tunnel": "building_passage", "covered": "yes"}) is None
    assert st.tunnel_kind({"railway": "rail", "covered": "yes"}) is None
    # A path keeps its tunnel even with a tunnel:name (paths are not covered roads).
    assert st.tunnel_kind({"highway": "footway", "tunnel": "covered", "tunnel:name": "Passage"}) == "tunnel"
    assert st.tunnel_kind({"highway": "footway", "covered": "yes", "tunnel:name": "Passage"}) is None


def _road_tube(osm_id, nodes, pts, y=0.0, half=6.0, oneway=True, kind="tunnel", layer=-1):
    return _way(osm_id, nodes, pts, y, half=half, bridge=False, tunnel=kind, layer=layer,
                tags={"highway": "motorway", "oneway": "yes" if oneway else "no"})


def _inside(tubes, x, z, y, margin=0.0):
    """Is the point (x, y, z) in the clear space of one of the tubes (straight pieces)?"""
    for tb in tubes:
        line = LineString(tb.pts)
        if line.distance(Point(x, z)) > tb.width / 2 - margin:
            continue
        t = line.project(Point(x, z))
        if 0.0 <= t <= line.length:
            fy = float(np.interp(t, st.arclength(tb.pts), tb.y))
            if fy - 0.01 <= y <= fy + tb.height:
                return True
    return False


def test_separate_carriageways_get_a_tube_each_with_their_portals():
    """Bindermichl: two carriageways clearly apart, two tubes, four portals and holes."""
    a = _road_tube(1, [1, 2], [[0, 0], [400, 0]])
    b = _road_tube(2, [3, 4], [[400, 25], [0, 25]])
    tubes, holes, _ = st.build_tubes([a, b], _flat(30.0))
    assert sorted(t.osm_id for t in tubes) == [1, 2]
    assert all(t.portal_start and t.portal_end for t in tubes) and len(holes) == 4
    for t in tubes:
        assert t.width == pytest.approx(13.0)


def test_carriageways_close_together_share_one_tube():
    """Römerbergtunnel: both directions in one bore (centrelines 8 m apart, edges overlapping):
    one tube holds both carriageways, with portals at its ends and no wall between the lanes."""
    a = _road_tube(1, [1, 2], [[0, 0], [300, 0]], half=4.0)
    b = _road_tube(2, [3, 4], [[300, 8], [0, 8]], half=4.0)
    tubes, holes, _ = st.build_tubes([a, b], _flat(30.0))
    assert len(tubes) == 1 and len(holes) == 2
    tb = tubes[0]
    assert tb.portal_start and tb.portal_end
    assert tb.width == pytest.approx(4.5 * 2 + 8.0, abs=0.01)
    assert np.abs(tb.pts[:, 1] - 4.0).max() < 0.01  # centred between the carriageways
    for x in np.linspace(1.0, 299.0, 40):
        for z in (-4.0, 0.0, 4.0, 8.0, 12.0):
            assert _inside(tubes, x, z, 0.5)


def test_a_ramp_leaving_underground_widens_the_tube_and_no_wall_stands_in_a_lane():
    main_in = _road_tube(1, [1, 2], [[0, 0], [200, 0]])
    main_out = _road_tube(2, [2, 3], [[200, 0], [500, 0]])
    ramp = _road_tube(3, [2, 4], [[200, 0], [300, 9], [500, 40]], half=3.0)
    tubes, holes, _ = st.build_tubes([main_in, main_out, ramp], _flat(40.0))
    assert len(holes) == 3  # three real portals, none at the junction
    for w in (main_in, main_out, ramp):
        nl = st.left_normals(w.pts)
        for k in range(0, len(w.pts), 3):
            for f in (-0.95, 0.0, 0.95):  # across the carriageway (lane edges included)
                x, z = w.pts[k] + nl[k] * f * (w.half - 0.5)
                s = st.arclength(w.pts)[k]
                if 1.0 < s < st.arclength(w.pts)[-1] - 1.0:
                    assert _inside(tubes, x, z, 1.0), (w.osm_id, k, f)
    # Where the ramp is clear of the main carriageway it has a tube of its own.
    assert any(t.osm_id == 3 for t in tubes)
    assert all(t.width <= st.MAX_TUBE_WIDTH for t in tubes)


def test_tubes_at_different_levels_stay_apart():
    upper = _road_tube(1, [1, 2], [[0, 0], [300, 0]], y=20.0)
    lower = _road_tube(2, [3, 4], [[0, 3], [300, 3]], y=0.0)
    tubes, _, _ = st.build_tubes([upper, lower], _flat(60.0))
    assert sorted(t.osm_id for t in tubes) == [1, 2]
    assert all(t.width == pytest.approx(13.0) for t in tubes)


def test_a_covered_road_at_ground_level_is_a_box_from_end_to_end():
    w = _road_tube(1, [1, 2], [[0, 0], [300, 0]], y=0.2, kind="covered", layer=0)
    tubes, holes, _ = st.build_tubes([w], _flat(0.0))
    assert len(tubes) == 1 and len(holes) == 2
    tb = tubes[0]
    assert tb.shape == st.BOX and tb.portal_start and tb.portal_end
    assert tb.y == pytest.approx(np.full(len(tb.y), 0.2))


def _grid(h=0.0, n=161, sp=2.0):
    return Terrain(np.full((n, n), h, float), sp, -(n // 2) * sp, -(n // 2) * sp)


def test_fill_buries_the_roof_and_no_terrain_reaches_into_the_tube():
    terrain = _grid(0.0)
    pts = st.densify(np.array([[-100.0, 0.0], [100.0, 0.0]]), st.DECK_STEP)
    floor, half, height = np.full(len(pts), 0.2), 6.5, 5.5
    st.fill(terrain, [(pts, floor, half, height, False, False)])
    crown = 0.2 + height
    xs = terrain.min_x + np.arange(terrain.h.shape[1]) * terrain.spacing
    zs = terrain.min_z + np.arange(terrain.h.shape[0]) * terrain.spacing
    X, Z = np.meshgrid(xs, zs)
    on = (np.abs(X) < 99.0) & (np.abs(Z) <= half + st.TUBE_SHELL)
    assert terrain.h[on].min() == pytest.approx(crown + st.FILL_COVER)
    # Bilinear terrain over the clear space never dips below the roof top (no triangle inside).
    for z in np.linspace(-half, half, 27):
        assert float(terrain.sample(np.array([0.0]), np.array([z]))[0]) >= crown + st.TUBE_SHELL - 1e-6
    # Away from the tube the ground is untouched.
    far = np.abs(Z) > half + st.TUBE_SHELL + 2 * terrain.spacing
    assert np.all(terrain.h[far] == 0.0)


def test_fill_keeps_higher_ground_and_protected_roads_above_the_crown():
    terrain = _grid(0.0)
    terrain.h[:, :] = 0.0
    xs = terrain.min_x + np.arange(terrain.h.shape[1]) * terrain.spacing
    hill = xs > 20.0
    terrain.h[:, hill] = 40.0  # deep under the hill: nothing to fill
    street = (np.abs(xs + 30.0) < 4.0)
    terrain.h[:, street] = 6.0  # a street crossing over the tunnel, above its crown (5.7)
    protect = np.zeros(terrain.h.shape, bool)
    protect[:, street] = True
    pts = st.densify(np.array([[-100.0, 0.0], [100.0, 0.0]]), st.DECK_STEP)
    st.fill(terrain, [(pts, np.full(len(pts), 0.2), 6.5, 5.5, False, False)], protect)
    assert np.all(terrain.h[:, hill] == 40.0)
    assert np.all(terrain.h[:, street] == 6.0)


def test_thin_fill_falls_off_beside_the_tube_but_not_onto_roads_and_open_cuttings():
    pts = st.densify(np.array([[-60.0, 0.0], [60.0, 0.0]]), st.DECK_STEP)
    tube = (pts, np.zeros(len(pts)), 3.75, 3.3, False, False, st.SPAN_COVER)
    zs = _grid(n=161, sp=1.0).min_z + np.arange(161)
    beside = (zs >= 7.0) & (zs <= 12.0)
    mask = np.repeat(beside[:, None], 161, axis=1)
    dry, wet = np.zeros(mask.shape, bool), mask
    for kw, kept in (({}, False), ({"protect": mask}, True), ({"protect": mask, "water": dry}, True),
                     ({"protect": mask, "water": wet}, True), ({"water": dry, "lanes": mask}, True)):
        terrain = _grid(0.0, n=161, sp=1.0)
        st.fill(terrain, [tube], **kw)
        at = dict(zip(zs.round().astype(int), terrain.h[:, 80]))
        assert at[0] == pytest.approx(3.3 + st.SPAN_COVER)
        assert at[-10] == pytest.approx(3.3 + st.SPAN_COVER - (10.0 - 3.75 - st.TUBE_SHELL - 1.0) * st.SPAN_SLOPE)
        assert (at[10] == 0.0) == kept, kw
        assert at[-20] == 0.0


def test_fill_leaves_the_ground_in_front_of_a_portal_to_the_approach_road():
    terrain = _grid(0.0)
    pts = st.densify(np.array([[0.0, 0.0], [100.0, 0.0]]), st.DECK_STEP)
    st.fill(terrain, [(pts, np.zeros(len(pts)), 6.5, 5.5, True, False)])
    xs = terrain.min_x + np.arange(terrain.h.shape[1]) * terrain.spacing
    assert np.all(terrain.h[:, xs < 1.5 * terrain.spacing] == 0.0)  # approach and the portal's edge
    assert float(terrain.sample(np.array([20.0]), np.array([0.0]))[0]) == pytest.approx(5.5 + st.FILL_COVER)
    # The slope between them lies inside the portal hole.
    w = _road_tube(1, [1, 2], [[0, 0], [100, 0]], kind="covered", layer=0)
    _, holes, _ = st.build_tubes([w], _flat(0.0))
    assert max(Polygon(h).bounds[2] for h in holes if Polygon(h).bounds[0] < 0) >= 2.5 * terrain.spacing


def test_a_short_underpass_keeps_under_the_embankment_over_it():
    """A 30 m road tunnel under a 5 m railway embankment (the grade cannot take it deeper): the tube
    is lowered to the room under the embankment, never below MIN_ROOM; long tunnels keep theirs."""
    def bank(x, z):
        return np.where(np.abs(np.asarray(x, float) - 15.0) < 6.0, 5.0, 0.0)

    w = _road_tube(1, [1, 2], [[0, 0], [30, 0]], y=0.0, oneway=False)
    tb = st.build_tubes([w], bank)[0][0]
    assert tb.height == pytest.approx(5.0 - st.TUBE_SHELL - st.ROOM_MARGIN)
    # A 2 m embankment covers no tube of MIN_ROOM: an open cutting, no box standing out of it.
    low = st.build_tubes([w], lambda x, z: np.where(np.abs(np.asarray(x, float) - 15.0) < 6.0, 2.0, 0.0))
    assert not low[0] and len(low[2]) == 1
    # Donaulaende: 4 m above the road, and the road cannot get lower: room for a bus, not an earth wall.
    short = st.build_tubes([w], lambda x, z: np.where(np.abs(np.asarray(x, float) - 15.0) < 6.0, 4.0, 0.0))
    assert short[0][0].height == pytest.approx(4.0 - st.TUBE_SHELL) and st.MIN_ROOM[st.ROAD] >= 3.2
    deep = st.build_tubes([w], _flat(40.0))[0][0]
    assert deep.height == pytest.approx(st.TUBE_HEIGHT[st.ROAD])
    covered = _road_tube(2, [3, 4], [[0, 0], [30, 0]], kind="covered", layer=0)
    covered.tags["tunnel:name"] = "Einhausung"
    assert st.build_tubes([covered], _flat(0.0))[0][0].height == pytest.approx(st.TUBE_HEIGHT[st.ROAD])


def test_a_tunnel_network_with_an_underground_ramp_is_smooth_and_lowered():
    """Bindermichl: a carriageway in a tunnel with a ramp leaving it underground is not a chain.
    Its heights run smoothly between the portals (no plateaus at different levels joined by
    steep links), stay under the hill where the grade allows, and keep the grade on every link."""
    n = 400
    xs = (np.arange(n) - n // 2) * 2.0
    X, Z = np.meshgrid(xs, xs)
    # A hill around (0, 0) on ground rising 15 m to the east: the portals lie at different heights.
    h = (np.clip(25.0 - np.hypot(X, Z * 2.0) * 0.12, 0.0, None) + (X + 400.0) * 0.02).astype(np.float32)
    t = Terrain(h, 2.0, xs[0], xs[0])
    ways = [NetWay(1, [1, 2], np.array([[-390.0, 0.0], [-250.0, 0.0]]), 6.0, False),
            NetWay(2, [2, 3], np.array([[-250.0, 0.0], [-20.0, 0.0]]), 6.0, False, True, -1),
            NetWay(3, [3, 4], np.array([[-20.0, 0.0], [250.0, 0.0]]), 6.0, False, True, -1),
            NetWay(4, [4, 5], np.array([[250.0, 0.0], [390.0, 0.0]]), 6.0, False),
            NetWay(5, [3, 8, 6], np.array([[-20.0, 0.0], [100.0, 15.0], [230.0, 60.0]]), 3.0, False, True, -1),
            NetWay(6, [6, 7], np.array([[230.0, 60.0], [390.0, 60.0]]), 3.0, False)]
    net = RoadNetwork(ways, t, 0.1)
    assert not net.dropped
    for w in ways[1:3] + ways[4:5]:
        pts, y = net.profile(w)
        ds = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        assert np.abs(np.diff(y) / np.maximum(ds, 1e-9)).max() <= st.TUNNEL_GRADE[st.ROAD] + 1e-3, w.way_id
    pts, y = net.profile(ways[1])
    ground = t.sample(pts[:, 0], pts[:, 1])
    deep = np.abs(pts[:, 0]) < 60
    assert (y[deep] <= ground[deep] - st.TUBE_HEIGHT[st.ROAD] - st.PROFILE_COVER + 0.5).all()


def test_portal_holes_are_valid_polygons_at_a_sharp_bend():
    w = _road_tube(1, [1, 2], [[0, 0], [4, 0], [4, 3], [-30, 3]], kind="covered", layer=0)  # hairpin at a portal
    w.tags["tunnel:name"] = "Kehre"
    _, holes, _ = st.build_tubes([w], _flat(0.0))
    assert holes and all(Polygon(h).is_valid and Polygon(h).area > 0 for h in holes)


def test_all_tubes_of_a_tunnel_system_share_one_shape():
    """A long tunnel split by an underground junction into short chains stays arched throughout."""
    def hill(x, z):
        return np.full(np.shape(np.asarray(x, float)), 60.0)

    a = _road_tube(1, [1, 2], [[0, 0], [40, 0]], oneway=False)
    b = _road_tube(2, [2, 3], [[40, 0], [300, 0]], oneway=False)
    c = _road_tube(3, [2, 4], [[40, 0], [40, -200]], oneway=False)
    tubes, _, _ = st.build_tubes([a, b, c], hill)
    assert {t.shape for t in tubes} == {st.ARCHED}
    short = _road_tube(4, [5, 6], [[0, 100], [30, 100]], oneway=False)
    assert st.build_tubes([short], hill)[0][0].shape == st.BOX


def test_no_flat_vault_over_several_carriageways():
    """Tunnel Bindermichl, 20 routes: four lanes each way in one tube of 33 m. Its vault was so flat that
    a bus in the outer lane touched it. Tunnels joined to it get the same shape, others keep theirs."""
    def hill(x, z):
        return np.full(np.shape(np.asarray(x, float)), 60.0)

    a = _road_tube(1, [1, 2], [[0, 0], [300, 0]], half=7.0)
    b = _road_tube(2, [3, 4], [[300, 16], [0, 16]], half=7.0)
    on = _road_tube(3, [2, 5], [[300, 0], [500, -60]], half=3.0)
    far = _road_tube(4, [6, 7], [[0, 200], [300, 200]], half=7.0)
    tubes, _, _ = st.build_tubes([a, b, on, far], hill)
    assert max(t.width for t in tubes) > st.WIDEST_VAULT
    assert {t.shape for t in tubes if t.osm_id == 4} == {st.ARCHED}
    others = [t for t in tubes if t.osm_id != 4]
    assert {t.shape for t in others} == {st.BOX} and max(t.pts[:, 0].max() for t in others) > 490.0  # the ramp, too


def test_a_covered_road_runs_smoothly_between_its_portals_whatever_the_terrain_model_shows():
    """Einhausung Niedernhart: the terrain model shows the ground beside a raised stretch (or not
    the road under the roof). A covered road is solved like a tunnel without the cover ceiling:
    straight between its portals, never lowered under the ground."""
    h = np.zeros((120, 120), np.float32)
    h[:, 50:70] = -15.0  # the terrain model drops beside a raised stretch
    h[:, 70:] = 1.0
    t = Terrain(h, 2.0, -120.0, -120.0)
    ways = [NetWay(1, [1, 2], np.array([[-110.0, 0.0], [-60.0, 0.0]]), 6.0, False),
            NetWay(2, [2, 3], np.array([[-60.0, 0.0], [60.0, 0.0]]), 6.0, False, covered=True),
            NetWay(3, [3, 4], np.array([[60.0, 0.0], [110.0, 0.0]]), 6.0, False)]
    net = RoadNetwork(ways, t, 0.1)
    pts, y = net.profile(ways[1])
    straight = np.interp(pts[:, 0], [pts[0, 0], pts[-1, 0]], [y[0], y[-1]])
    assert np.abs(y - straight).max() < 0.05
    assert y.min() > -1.0


def test_a_tube_floor_follows_the_road_through_a_sag():
    """Tube points every 10 m would cut a chord above the road in a sag (the floor slab collides
    with the bus): extra points keep the floor within TUBE_TOLERANCE of the road profile."""
    pts = np.column_stack([np.linspace(0, 200, 101), np.zeros(101)])
    y = 0.0015 * (pts[:, 0] - 100.0) ** 2  # a sag, 30 cm per 10 m chord at the bottom
    w = st.StructureWay(1, st.ROAD, [1, 2], pts, y, 6.0, -1, {"highway": "primary"}, False, "tunnel")
    tb = st.build_tubes([w], _flat(80.0))[0][0]
    yy = np.interp(pts[:, 0], tb.pts[:, 0], tb.y)
    assert np.abs(yy - y).max() <= st.TUBE_TOLERANCE + 1e-9
    assert np.diff(st.arclength(tb.pts)).max() <= st.TUNNEL_STEP + 1e-9


def test_a_short_way_at_a_portal_keeps_the_height_of_its_long_tunnel():
    def hill(x, z):
        return np.clip(30.0 - np.abs(np.asarray(x, float) - 200.0) * 0.2, 0.0, None)

    portal = _road_tube(1, [1, 2], [[0, 0], [8, 0]], oneway=False)  # its own OSM way, no ground over it
    rest = _road_tube(2, [2, 3], [[8, 0], [400, 0]], oneway=False)
    ramp = _road_tube(3, [2, 4], [[8, 0], [100, -60]], oneway=False, half=3.0)  # (a junction at node 2)
    tubes, _, _ = st.build_tubes([portal, rest, ramp], hill)
    assert all(t.height == pytest.approx(st.TUBE_HEIGHT[st.ROAD]) for t in tubes)


def test_a_ramp_portal_taken_into_the_carriageway_tube_keeps_its_hole():
    """The ramp's tunnel starts beside the carriageway's (within SHARED_GAP): the carriageway tube
    takes the ramp's first metres in, and the ramp's opening still gets a portal hole."""
    main = _road_tube(1, [1, 2], [[0, 0], [300, 0]])
    ramp = _road_tube(2, [3, 4], [[40, 11], [300, 60]], half=3.0)
    tubes, holes, _ = st.build_tubes([main, ramp], _flat(40.0))
    assert not any(t.osm_id == 2 and t.portal_start for t in tubes)  # taken in at its start
    assert len(holes) == 4
    assert any(Polygon(h).contains(Point(42.0, 11.4)) for h in holes)


def test_a_street_mapped_over_a_covered_road_runs_on_its_roof():
    """Niedernharter Straße runs over the Einhausung, tagged without a layer: it is lifted onto the
    soil over the box; the motorway's own approaches keep their level."""
    t = Terrain(np.zeros((160, 160), np.float32), 2.0, -160.0, -160.0)
    ways = [NetWay(1, [1, 2], np.array([[-150.0, 0.0], [-80.0, 0.0]]), 6.0, False),
            NetWay(2, [2, 3], np.array([[-80.0, 0.0], [80.0, 0.0]]), 6.0, False, covered=True),
            NetWay(3, [3, 4], np.array([[80.0, 0.0], [150.0, 0.0]]), 6.0, False),
            NetWay(4, [5, 6, 7], np.array([[-150.0, 4.0], [0.0, 4.0], [150.0, 30.0]]), 3.0, False)]
    net = RoadNetwork(ways, t, 0.1)
    _, yc = net.profile(ways[1])
    pts, y = net.profile(ways[3])
    over = (pts[:, 0] > -40) & (pts[:, 0] < 20)
    assert (y[over] >= yc.max() + st.TUBE_HEIGHT[st.ROAD] + st.FILL_COVER - 0.05).all()
    for w in (ways[0], ways[2]):
        assert np.abs(net.profile(w)[1]).max() < 1.0


def test_a_ground_road_running_inside_a_tube_gets_a_terrain_hole_and_one_over_it_does_not():
    tube = st.Tube(1, st.BOX, st.ROAD, 0, np.array([[0.0, 0.0], [200.0, 0.0]]), np.array([0.0, 0.0]), 20.0, 5.5)
    p = st.densify(np.array([[-40.0, 6.0], [60.0, 6.0]]), st.DECK_STEP)  # a ramp's approach reaching in
    holes = st.inner_road_holes([tube], [(p, np.zeros(len(p)), 3.0)])
    assert len(holes) == 1
    hole = Polygon(holes[0])
    assert hole.is_valid and hole.contains(Point(30.0, 6.0)) and not hole.contains(Point(-20.0, 6.0))
    over = st.densify(np.array([[100.0, -60.0], [100.0, 60.0]]), st.DECK_STEP)  # a street over the roof
    assert not st.inner_road_holes([tube], [(over, np.full(len(over), 7.0), 4.0)])


def test_a_lower_carriageway_taken_in_leaves_no_sawtooth_floor():
    """Both carriageways in one bore, the second 1.5 m lower and mapped every 3 m: the shared tube's
    floor stays under the lower road all along (no slab standing in its lanes between stations)."""
    a = _road_tube(1, [1, 2], [[0, 0], [300, 0]], y=1.5, half=4.0)
    pts = np.column_stack([np.arange(300.0, -0.1, -3.0), np.full(101, 8.0)])
    b = st.StructureWay(2, st.ROAD, [3, 4], pts, np.zeros(len(pts)), 4.0, -1,
                        {"highway": "motorway", "oneway": "yes"}, False, "tunnel")
    tubes, _, _ = st.build_tubes([a, b], _flat(40.0))
    assert len({t.osm_id for t in tubes}) == 1
    for t in tubes:
        s = st.arclength(t.pts)
        inner = (t.pts[:, 0] > 3.0) & (t.pts[:, 0] < 297.0)
        assert (t.y[inner] <= 0.0 + 1e-6).all()


def test_fill_raises_a_water_bed_only_to_the_roof_top():
    """A river over a shallow tube keeps its bed where it is above the roof; a bed carved deeper
    (into the tube) comes up to the roof top, never stays inside the tube."""
    terrain = _grid(0.0)
    xs = terrain.min_x + np.arange(terrain.h.shape[1]) * terrain.spacing
    high, deep = np.abs(xs - 30.0) < 6.0, np.abs(xs + 30.0) < 6.0
    terrain.h[:, high] = -2.0
    terrain.h[:, deep] = -6.0
    water = np.zeros(terrain.h.shape, bool)
    water[:, high | deep] = True
    pts = st.densify(np.array([[-100.0, 0.0], [100.0, 0.0]]), st.DECK_STEP)
    st.fill(terrain, [(pts, np.full(len(pts), -9.0), 6.5, 5.5, False, False)], water=water)
    zs = terrain.min_z + np.arange(terrain.h.shape[0]) * terrain.spacing
    over = np.abs(zs) <= 6.5
    assert np.all(terrain.h[over][:, high] == -2.0)  # above the roof top (-3.0): kept
    assert np.allclose(terrain.h[over][:, deep], -9.0 + 5.5 + st.TUBE_SHELL)  # up to the roof top only
    assert float(terrain.sample(np.array([-60.0]), np.array([0.0]))[0]) == pytest.approx(0.0)  # ground above target


def test_over_covered_lifts_an_unconnected_street_near_a_portal_but_not_a_road_beside_the_box():
    t = Terrain(np.zeros((160, 160), np.float32), 2.0, -160.0, -160.0)
    ways = [NetWay(1, [1, 2], np.array([[-150.0, 0.0], [-80.0, 0.0]]), 6.0, False),
            NetWay(2, [2, 3], np.array([[-80.0, 0.0], [80.0, 0.0]]), 6.0, False, covered=True),
            NetWay(3, [3, 4], np.array([[80.0, 0.0], [150.0, 0.0]]), 6.0, False),
            # a street crossing over the box 20 m inside the portal, not joined to the motorway
            NetWay(4, [5, 6], np.array([[-60.0, -60.0], [-60.0, 60.0]]), 3.0, False),
            # a road running beside the box (clear of its walls)
            NetWay(5, [7, 8], np.array([[-50.0, 12.0], [50.0, 12.0]]), 2.0, False),
            # a far road with a broken width tag (3500 instead of 3.5)
            NetWay(6, [9, 10], np.array([[-50.0, 140.0], [50.0, 140.0]]), 1750.0, False)]
    net = RoadNetwork(ways, t, 0.1)
    assert np.abs(net.profile(ways[5])[1]).max() < 1.0
    _, yc = net.profile(ways[1])
    pts, y = net.profile(ways[3])
    assert y[np.abs(pts[:, 1]) < 3.0].min() >= yc.max() + st.TUBE_HEIGHT[st.ROAD] + st.FILL_COVER - 0.05
    assert np.abs(net.profile(ways[4])[1]).max() < 1.0


def test_a_non_finite_width_tag_is_ignored():
    from omniabus_importer.road_profile import _float
    assert _float("inf") is None and _float("nan") is None and _float("7,5 m") == pytest.approx(7.5)
    w = _road_tube(1, [1, 2], [[0, 0], [100, 0]], kind="covered", layer=0, half=float("inf"))
    tubes, holes, _ = st.build_tubes([w], _flat(0.0))
    assert tubes and all(np.isfinite(t.width) and t.width <= st.MAX_TUBE_WIDTH for t in tubes)
    assert all(Polygon(h).is_valid for h in holes)


def test_fill_raises_a_protected_water_bed_out_of_the_roof_slab():
    """A water bed is in `protect` too: one just above the crown (inside the roof slab) still comes
    up to the roof top."""
    terrain = _grid(0.0)
    xs = terrain.min_x + np.arange(terrain.h.shape[1]) * terrain.spacing
    bed = np.abs(xs - 30.0) < 6.0
    terrain.h[:, bed] = -3.3  # crown -3.5, roof top -3.0
    water = np.zeros(terrain.h.shape, bool)
    water[:, bed] = True
    pts = st.densify(np.array([[-100.0, 0.0], [100.0, 0.0]]), st.DECK_STEP)
    st.fill(terrain, [(pts, np.full(len(pts), -9.0), 6.5, 5.5, False, False)], protect=water.copy(), water=water)
    zs = terrain.min_z + np.arange(terrain.h.shape[0]) * terrain.spacing
    assert np.allclose(terrain.h[np.abs(zs) <= 6.5][:, bed], -3.0)


def test_junctions_on_structures_are_elevated_with_their_kerbs_and_sidewalks():
    from types import SimpleNamespace

    from omniabus_importer.tile_build import _add_junctions, _MeshBucket

    def junction(x0, line):
        poly = Polygon([(x0, 0), (x0 + 10, 0), (x0 + 10, 10), (x0, 10)])
        kerb = (np.array([[x0, 12.0], [x0 + 10, 12.0]]), np.zeros(2))
        return SimpleNamespace(arms=[SimpleNamespace(line=line)], kerbs=[kerb], kerb_banks=[], polygon=poly,
                               surface=lambda: (np.array([[x0, 0, 0], [x0 + 10, 0, 0], [x0, 0, 10]], float),
                                                np.array([[0, 1, 2]])))

    lines = [SimpleNamespace(bridge=True), SimpleNamespace(bridge=False)]
    layout = SimpleNamespace(junctions=[junction(0.0, 0), junction(100.0, 1)], zebras=[], stop_lines=[])
    buckets = [_MeshBucket() for _ in range(4)]
    elevated = {"roads": set(), "sidewalks": set(), "kerbs": set()}
    _add_junctions(layout, lines, *buckets, elevated=elevated)
    carriageway, sidewalks, kerbs, _ = buckets
    assert elevated["roads"] == {0} and len(carriageway.parts) == 2
    assert elevated["sidewalks"] == {0} and len(sidewalks.parts) == 2
    assert elevated["kerbs"] == {0} and len(kerbs.parts) == 2


def test_a_ramp_portal_left_with_a_single_station_still_gets_its_hole():
    main = _road_tube(1, [1, 2], [[0, 0], [300, 0]])
    ramp = _road_tube(2, [3, 4], [[40, 13.5], [41.5, 11], [250, 11], [300, 70]], half=3.0)
    tubes, holes, _ = st.build_tubes([main, ramp], _flat(40.0))
    assert any(Polygon(h).contains(Point(40.2, 13.2)) for h in holes)
    assert all(len(t.pts) >= 2 and st.arclength(t.pts)[-1] > 0.0 for t in tubes)


def test_a_short_covered_stretch_without_a_tunnel_name_gets_no_box():
    short = _road_tube(1, [1, 2], [[0, 0], [30, 0]], kind="covered", layer=0)
    assert not st.build_tubes([short], _flat(0.0))[0]
    named = _road_tube(2, [3, 4], [[0, 50], [30, 50]], kind="covered", layer=0)
    named.tags["tunnel:name"] = "Kurze Einhausung"
    assert st.build_tubes([named], _flat(0.0))[0]


def test_junction_caps_inside_tubes_are_elevated_and_bridges_get_none():
    from types import SimpleNamespace

    from omniabus_importer.tile_build import _add_junction_caps, _MeshBucket

    def way(wid, nodes, xz, tunnel=False, bridge=False):
        xz = np.asarray(xz, float)
        nw = NetWay(wid, nodes, xz, 4.0, bridge, tunnel, -1 if tunnel else 0)
        pts = st.densify(xz, 2.0)
        return nw, SimpleNamespace(width=8.0), pts, np.zeros(len(pts))

    profiles = [way(1, [1, 2], [[0, 0], [50, 0]], tunnel=True), way(2, [2, 3], [[50, 0], [100, 2]], tunnel=True),
                way(3, [4, 5], [[0, 50], [50, 50]]), way(4, [5, 6], [[50, 50], [100, 52]]),
                way(5, [7, 8], [[0, 99], [50, 99]], bridge=True), way(6, [8, 9], [[50, 99], [100, 101]], bridge=True)]
    carriageway, elevated = _MeshBucket(), set()
    _add_junction_caps(profiles, {2, 5, 8}, carriageway, elevated)
    assert len(carriageway.parts) == 2 and elevated == {0}


def test_short_covered_systems_are_ground_roads_unless_named():
    a = (1, [1, 2], np.array([[0.0, 0.0], [20.0, 0.0]]), {"highway": "primary", "covered": "yes"})
    b = (2, [2, 3], np.array([[20.0, 0.0], [40.0, 0.0]]), {"highway": "primary", "covered": "yes"})
    far = (3, [7, 8], np.array([[0.0, 90.0], [30.0, 90.0]]), {"highway": "primary", "covered": "yes",
                                                           "tunnel:name": "Kurz"})
    long_ = (4, [4, 5], np.array([[0.0, 50.0], [80.0, 50.0]]), {"highway": "primary", "covered": "yes"})
    assert st.short_covered([a, b, far, long_]) == {1, 2}


def test_a_covered_road_at_a_dead_end_is_kept():
    t = Terrain(np.zeros((120, 120), np.float32), 2.0, -120.0, -120.0)
    ways = [NetWay(1, [1, 2], np.array([[-110.0, 0.0], [-60.0, 0.0]]), 6.0, False),
            NetWay(2, [2, 3], np.array([[-60.0, 0.0], [100.0, 0.0]]), 6.0, False, covered=True)]
    net = RoadNetwork(ways, t, 0.1)
    assert not net.dropped
    assert np.abs(net.profile(ways[1])[1]).max() < 1.0
    # A tunnel dead end behind it (a garage ramp) is still left out; the covered road stays.
    ways.append(NetWay(3, [3, 4], np.array([[100.0, 0.0], [110.0, 30.0]]), 3.0, False, True, -1))
    assert RoadNetwork(ways, t, 0.1).dropped == {3}


def test_a_tube_widened_earlier_still_takes_in_a_carriageway_close_to_its_new_wall():
    """C1 widened over a ramp now ends 2.5 m from C2 (< SHARED_GAP): they share one tube, no
    two walls with a slot of rock between them."""
    c1 = _road_tube(1, [1, 2], [[0, 0], [300, 0]], half=5.0)
    ramp = _road_tube(2, [3, 4], [[0, 11.5], [300, 11.5]], half=3.0)
    c2 = _road_tube(3, [5, 6], [[0, 24], [300, 24]], half=6.0)
    tubes, _, _ = st.build_tubes([c1, ramp, c2], _flat(40.0))
    mid = [t for t in tubes if t.pts[:, 0].min() < 150 < t.pts[:, 0].max()]
    assert len(mid) == 1


def test_a_bridge_over_a_covered_road_at_a_dead_end_clears_its_box():
    t = Terrain(np.zeros((160, 160), np.float32), 2.0, -160.0, -160.0)
    c = st.Clearance()
    box = st.TUBE_HEIGHT[st.ROAD] + st.FILL_COVER
    ways = [NetWay(10, [20, 21], np.array([[0.0, -150.0], [0.0, -60.0]]), 6.0, False),
            NetWay(11, [21, 22], np.array([[0.0, -60.0], [0.0, 100.0]]), 6.0, False, clearance=box, covered=True),
            NetWay(1, [1, 2], np.array([[-170.0, 0.0], [-150.0, 0.0]]), 4.0, False),
            NetWay(2, [2, 3], np.array([[-150.0, 0.0], [150.0, 0.0]]), 4.0, True, layer=1),
            NetWay(3, [3, 4], np.array([[150.0, 0.0], [170.0, 0.0]]), 4.0, False)]
    net = RoadNetwork(ways, t, 0.1, c)
    assert not net.dropped
    pts, y = net.profile(ways[3])
    at = np.argmin(np.abs(pts[:, 0]))
    assert y[at] >= 0.1 + box + st.deck_depth(st.BEAM, st.ROAD, 300.0) - 0.05


def test_ways_mapped_below_the_surface_without_a_tunnel_tag_are_underground():
    assert st.underground({"highway": "steps", "level": "-1"})
    assert st.underground({"highway": "corridor", "level": "-2;-1"})
    assert st.underground({"highway": "footway", "location": "underground"})
    assert not st.underground({"highway": "steps", "level": "-1;0"})  # from the street down
    assert not st.underground({"highway": "footway", "layer": "-1"})  # under a bridge, at the surface
    assert not st.underground({"highway": "footway", "level": "basement"})


def test_a_tube_starts_where_the_ground_covers_its_roof_and_the_ramp_before_it_is_an_open_cutting():
    """A tram descending from the street (portal at x=0) at 6 %: the first stretch has its roof
    above the street; the tube begins where it is buried, the ramp is an open cutting."""
    s = np.arange(0.0, 301.0, 2.0)
    floor = np.maximum(-0.06 * s, -12.0)
    w = _way(7, [1, 2], [[0, 0], [300, 0]], floor + st.TRACK_HEIGHT, carries=st.RAIL, half=st.RAIL_HALF,
             bridge=False, tunnel="tunnel", layer=-1, tags={"railway": "tram"})
    tubes, holes, cuts = st.build_tubes([w], _flat(0.0))
    (tb,) = tubes
    assert tb.portal_start and tb.portal_end
    x0 = float(tb.pts[0, 0])
    crown = tb.y[0] + tb.height + st.TUBE_SHELL
    assert crown <= st.BURIED_TOLERANCE + 1e-6 and 80.0 < x0 < 130.0
    (cut,) = cuts  # the ramp only (the far end is buried)
    assert cut[0][0, 0] == pytest.approx(0.0) and cut[0][-1, 0] == pytest.approx(x0)
    assert cut[1] == pytest.approx(np.interp(cut[0][:, 0], s, floor))
    assert len(holes) == 2  # the new portal at x0 and the buried far end


@pytest.mark.parametrize("turned", [False, True])
def test_an_underpass_begins_with_a_lower_ceiling_where_its_full_height_is_not_covered_yet(turned):
    """Wiener Strasse under the Westbahn: the road dips from 6.0 m to 7.5 m below the tracks over the first
    12 m. That stretch was left an open cutting, which nothing digs through the track bed over it."""
    s = np.arange(0.0, 61.0, 2.0)
    floor = -np.interp(s, [0.0, 12.0, 60.0], [5.0, 6.5, 6.5])
    pts = [[0, 0], [60, 0]]
    if turned:
        pts, floor = pts[::-1], floor[::-1]
    w = _way(7, [1, 2], pts, floor, half=6.5, bridge=False, tunnel="yes", layer=-1)
    tubes, holes, cuts = st.build_tubes([w], _flat(0.0))
    assert not cuts and len(holes) == 2
    ends = [tb for tb in tubes if np.abs(tb.pts[:, 0]).min() < 0.1]
    assert len(ends) == 1 and ends[0].portal_end == turned and ends[0].portal_start == (not turned)
    for tb in tubes:
        assert tb.height >= st.MIN_ROOM[st.ROAD] - 1e-6
        assert np.max(tb.y + tb.height) + st.TUBE_SHELL <= st.BURIED_TOLERANCE + st.ROOF_SLACK + 1e-6
    assert max(tb.height for tb in tubes) == pytest.approx(5.5, abs=0.31), "further in the full height"


def _steps(*at):
    """Ground that steps along x: ((x up to, height), ..., height behind)."""
    def ground(x, z):
        x = np.asarray(x, float)
        h = np.full(x.shape, float(at[-1]))
        for end, y in reversed(at[:-1]):
            h = np.where(x < end, y, h)
        return h
    return ground


def _mouth_road(osm_id=7, z=0.0, half=3.5, length=60.0):
    return _way(osm_id, [osm_id * 10, osm_id * 10 + 1], [[0, z], [length, z]], -6.5, half=half, bridge=False,
                tunnel="yes", layer=-1)


def _check_mouth(tubes, ground, floor=-6.5):
    """No roof out of the ground, room for a bus, no pit beside the road."""
    for tb in tubes:
        crown = tb.y + tb.height + st.TUBE_SHELL
        assert np.max(crown - ground(tb.pts[:, 0], tb.pts[:, 1])) <= st.BURIED_TOLERANCE + st.ROOF_SLACK + 1e-6
        assert tb.height >= st.MIN_ROOM[st.ROAD] - 1e-6
        assert np.min(tb.y) >= floor - st.FLOOR_SLACK - 1e-6


@pytest.mark.parametrize("low", [1.0, 3.0, 9.0])  # m: one station, two, five
@pytest.mark.parametrize("carriageways", [1, 2])
def test_no_roof_of_a_low_mouth_stands_out_of_the_ground(low, carriageways):
    ground = _steps((low, -1.7), 0.0)
    ways = [_mouth_road(7 + k, 8.5 * k) for k in range(carriageways)]
    tubes, holes, cuts = st.build_tubes(ways, ground)
    assert not cuts and min(tb.pts[:, 0].min() for tb in tubes) < 0.1
    assert max(tb.width for tb in tubes) > 15.0 or carriageways == 1, "both carriageways in one tube"
    assert max(tb.height for tb in tubes) == pytest.approx(5.5, abs=0.31)
    _check_mouth(tubes, ground)


@pytest.mark.parametrize("host_floor, ceiling", [(-6.5, -1.9), (-5.3, -1.3)])  # the second: UNDERPASS_ROOM for the host
def test_a_tube_that_takes_in_a_low_mouth_stays_under_the_ground_there(host_floor, ceiling):
    """The embankment reaches the mouth of the wider carriageway, not that of the one beside it."""
    def ground(x, z):
        return np.where((np.asarray(x, float) < 9.0) & (np.asarray(z, float) > 4.0), -1.7, 1.0)
    wide = _way(7, [1, 2], [[0, 0], [60, 0]], host_floor, half=4.0, bridge=False, tunnel="yes", layer=-1)
    tubes, _, cuts = st.build_tubes([wide, _mouth_road(8, 8.5)], ground)
    assert not cuts and max(tb.width for tb in tubes) > 15.0
    roof = [float(np.interp(4.0, tb.pts[:, 0], tb.y)) + tb.height for tb in tubes
            if tb.pts[:, 0].min() <= 4.0 <= tb.pts[:, 0].max()]
    assert roof and ceiling - 1e-6 <= max(roof) <= ceiling + st.ROOF_SLACK + 1e-6
    assert all(tb.height >= 4.0 - 1e-6 for tb in tubes)


@pytest.mark.parametrize("carries, floor, half, ceiling", [(st.ROAD, -5.1, 3.5, 0.4), (st.RAIL, -6.5, 2.0, 0.0)])
def test_a_low_mouth_does_not_lower_the_tube_further_in(carries, floor, half, ceiling):
    """A carriageway that climbs, or a railway, beside the road in one tube: its full height again."""
    ground = _steps((9.0, -1.7), 3.0)
    s = np.arange(0.0, 121.0, 2.0)
    y = np.interp(s, [0.0, 20.0, 40.0], [-6.5, -6.5, floor]) + (st.TRACK_HEIGHT if carries == st.RAIL else 0.0)
    beside = _way(8, [3, 4], [[0, 8.0], [120, 8.0]], y, carries=carries, half=half, bridge=False, tunnel="yes", layer=-1)
    tubes, _, _ = st.build_tubes([_mouth_road(length=120.0, half=4.0), beside], ground)
    roof = [float(np.interp(60.0, tb.pts[:, 0], tb.y)) + tb.height for tb in tubes
            if tb.pts[:, 0].min() <= 60.0 <= tb.pts[:, 0].max()]
    assert len(roof) == 1 and roof[0] == pytest.approx(ceiling, abs=0.01)


def test_a_low_mouth_keeps_room_for_a_higher_carriageway_it_takes_in():
    """The embankment ends over the mouth of the lower road; the one 1.9 m higher beside it is covered."""
    def ground(x, z):
        return np.where((np.asarray(x, float) < 9.0) & (np.asarray(z, float) < 4.0), -1.7, 3.0)
    higher = _way(8, [3, 4], [[0, 8.5], [60, 8.5]], -4.6, half=3.5, bridge=False, tunnel="yes", layer=-1)
    tubes, _, _ = st.build_tubes([_mouth_road(half=4.0), higher], ground)
    roof = [float(np.interp(4.0, tb.pts[:, 0], tb.y)) + tb.height for tb in tubes
            if tb.pts[:, 0].min() <= 4.0 <= tb.pts[:, 0].max()]
    assert len(roof) == 1 and roof[0] >= -4.6 + st.MIN_ROOM[st.ROAD] - 1e-6


def test_a_short_tunnel_may_have_a_low_mouth_at_both_ends():
    ground = _steps((5.0, -1.7), (19.0, 0.0), -1.5)
    tubes, holes, cuts = st.build_tubes([_mouth_road(length=24.0)], ground)
    assert not cuts and len(holes) == 2
    _check_mouth(tubes, ground)


def test_a_low_mouth_has_one_ceiling_as_high_as_the_ground_allows_all_along_it():
    ground = _steps((4.0, -1.0), (9.0, -1.8), 0.0)
    tubes, _, cuts = st.build_tubes([_mouth_road()], ground)
    assert not cuts
    mouth = next(tb for tb in tubes if tb.portal_start)
    assert mouth.height == pytest.approx(6.5 - 1.8 + st.BURIED_TOLERANCE - st.TUBE_SHELL, abs=st.ROOM_TOLERANCE)
    _check_mouth(tubes, ground)


@pytest.mark.parametrize("inner, starts", [(0.0, 9.0), (-1.5, 0.0)])
def test_a_tunnel_of_full_height_has_no_mouth_too_low_for_a_lorry(inner, starts):
    """Room for 3.8 m at the mouth: a tunnel that has its full height further in stays an open cutting there, an
    underpass the ground keeps low all along begins at its portal."""
    tubes, _, _ = st.build_tubes([_mouth_road()], _steps((9.0, -2.5), inner))
    assert min(tb.pts[:, 0].min() for tb in tubes) == pytest.approx(starts, abs=2.0)
    assert (max(tb.height for tb in tubes) >= st.TUBE_HEIGHT[st.ROAD] - 1e-6) == (starts > 0.0)


@pytest.mark.parametrize("apart", [0.05, 0.15, 0.5, 1.0])
def test_carriageways_side_by_side_at_slightly_different_levels_begin_alike(apart):
    """A tunnel of full height and one a little higher (so a little less high): no low tube beside an open cutting."""
    low, high = _mouth_road(7), _mouth_road(8, 8.5)
    high.y = high.y + apart
    tubes, _, _ = st.build_tubes([low, high], _steps((9.0, -2.5), -6.5 + 5.5 + st.TUBE_SHELL + st.ROOM_MARGIN))
    assert min(tb.pts[:, 0].min() for tb in tubes) == pytest.approx(9.0, abs=2.0)
    assert all(tb.height >= st.UNDERPASS_ROOM - 1e-6 for tb in tubes)


@pytest.mark.parametrize("apart", [0.1, 0.3, 0.5])
def test_the_higher_of_two_carriageways_begins_with_the_lower_one_under_an_embankment(apart):
    """Room for 4.35 m at the mouth of the lower one, a little less over the one beside it: a tube for both."""
    higher = _mouth_road(8, 8.5)
    higher.y = higher.y + apart
    tubes, _, cuts = st.build_tubes([_mouth_road(7), higher], _steps((9.0, -2.25), -0.15))
    assert not cuts
    assert min(tb.pts[:, 0].min() for tb in tubes) < 0.1


@pytest.mark.parametrize("height, room", [(5.5, 4.0), (5.35, 3.85), (4.8, 3.3), (3.3, 3.3)])
def test_the_mouth_of_a_road_tunnel_may_be_lower_the_lower_the_tunnel(height, room):
    assert st.mouth_room(st.ROAD, height) == pytest.approx(room)


@pytest.mark.parametrize("lower", [0.7, 0.9])
def test_a_tunnel_of_full_height_keeps_its_room_where_it_takes_in_a_low_mouth(lower):
    """Room for 4.05 m at the mouth of the lower carriageway beside it: still UNDERPASS_ROOM over the host's road."""
    beside = _mouth_road(8, 8.5)
    beside.y = beside.y - lower
    top = -6.5 - lower + 4.05 + st.TUBE_SHELL - st.BURIED_TOLERANCE

    def ground(x, z):
        return np.where((np.asarray(x, float) < 9.0) & (np.asarray(z, float) > 4.0), top, 1.0)
    tubes, _, _ = st.build_tubes([_mouth_road(half=4.0), beside], ground)
    roof = [float(np.interp(4.0, tb.pts[:, 0], tb.y)) + tb.height for tb in tubes
            if tb.pts[:, 0].min() <= 4.0 <= tb.pts[:, 0].max()]
    assert roof and max(roof) >= -6.5 + st.UNDERPASS_ROOM - 1e-6


def _short_tunnel(length=40.0, spans=True):
    """A bus road at 0 m that the ground (8 m) covers between x 15 and 25 only."""
    w = _way(7, [70, 71], [[0, 0], [length, 0]], 0.0, half=3.5, bridge=False, tunnel="yes", layer=-1)
    w.spans = spans
    return w, lambda x, z: np.where((np.asarray(x, float) > 15.0) & (np.asarray(x, float) < 25.0), 8.0, 0.0)


def _over(x, y, half=2.0, what="road 9"):
    return st.Crossing(np.array([[x, -30.0], [x, 30.0]]), None if y is None else np.full(2, float(y)), half, what)


def _reach(tubes):
    return min(t.pts[:, 0].min() for t in tubes), max(t.pts[:, 0].max() for t in tubes)


@pytest.mark.parametrize("over, start", [
    (_over(8.0, 8.0), 0.0), (_over(8.0, 5.0, what=st.TRACK), 0.0), (_over(8.0, None), 0.0),  # to the mouth: it is near
    (_over(8.0, 3.0), 15.0), (_over(8.0, 3.0, what=st.TRACK), 15.0),  # no room for a bus: it stays as it is
    (_over(8.0, 0.2), 15.0)])  # a road at its own level does not cross over it
def test_a_short_tunnel_of_a_bus_route_spans_what_crosses_its_cutting(over, start):
    w, ground = _short_tunnel()
    tubes, _, _ = st.build_tubes([w], ground, over=[over])
    assert _reach(tubes)[0] == pytest.approx(start, abs=2.5)
    assert _reach(tubes)[1] == pytest.approx(25.0, abs=2.5)
    assert all(t.height >= st.MIN_ROOM[st.ROAD] - 1e-6 for t in tubes)


@pytest.mark.parametrize("x", [8.0, 32.0])
@pytest.mark.parametrize("what", ["road 9", st.TRACK])
@pytest.mark.parametrize("clear", [3.6, 3.7, 3.9, 4.1, 5.0])
def test_the_roof_of_a_spanning_tube_stays_under_the_road_or_track_it_spans(x, what, clear):
    """The ground (8 m) gives the tunnel its full height further in; in front of that the roof is as low as needed."""
    w, _ = _short_tunnel()

    def ground(x, z):  # long enough for the roof to rise inside
        return np.where((np.asarray(x, float) > 11.0) & (np.asarray(x, float) < 29.0), 8.0, 0.0)
    y = clear + st.TUBE_SHELL + 1e-6
    tubes, _, _ = st.build_tubes([w], ground, over=[_over(x, y, what=what)])
    assert _reach(tubes)[0 if x < 20.0 else 1] == pytest.approx(0.0 if x < 20.0 else 40.0, abs=2.5)
    at = np.arange(x - 2.0, x + 2.1, 0.5)
    under = [t for t in tubes if t.pts[:, 0].min() <= x <= t.pts[:, 0].max()]
    roof = np.max([np.interp(at, t.pts[:, 0], t.y) + t.height for t in under], axis=0)
    assert np.all(roof + st.TUBE_SHELL <= y + 1e-6) and np.all(roof >= st.MIN_ROOM[st.ROAD] - 1e-6)
    assert np.min(roof) >= min(clear - st.ROOF_SLACK, st.UNDERPASS_ROOM) - 1e-6  # no lower than that needs


@pytest.mark.parametrize("x", [8.0, 32.0])
def test_a_road_too_low_or_joining_at_either_end_leaves_the_tunnel_as_it_is(x):
    w, ground = _short_tunnel()
    beyond = 4.0 if x < 20.0 else 36.0
    for over in ([_over(x, 3.0)], [_over(x, 4.0, what=st.TRACK)], [_over(x, 0.2), _over(beyond, 8.0, what="road 10")]):
        assert _reach(st.build_tubes([w], ground, over=over)[0]) == _reach(st.build_tubes([w], ground)[0])


@pytest.mark.parametrize("apart, beside_spans, spans", [
    (8.0, False, False), (9.0, False, False), (10.5, False, True), (9.0, True, True)])
def test_a_tube_does_not_raise_the_ground_onto_the_open_lane_close_beside_it(apart, beside_spans, spans):
    """Two carriageways in tunnels of their own, a path over both; only the first has a bus route, or both."""
    w, ground = _short_tunnel()
    beside = _way(8, [80, 81], [[0, apart], [40, apart]], 0.0, half=3.5, bridge=False, tunnel="yes", layer=-1)
    beside.spans = beside_spans
    said = []
    tubes, _, _ = st.build_tubes([w, beside], ground, over=[_over(8.0, None, 1.0)], say=said.append)
    assert (min(t.pts[:, 0].min() for t in tubes if t.osm_id == 7) < 6.0) == spans
    assert ("warning: tunnel 7 stays open beside the cutting of tunnel 8" in said) == (not spans)
    assert spans or not any("tunnel 7 spans" in m for m in said)


@pytest.mark.parametrize("z", [7.5, 8.5, 9.3, 11.0])
def test_a_road_beside_the_tunnel_does_not_cross_over_it(z):
    """At its own level, its shoulder or its edge in the lane."""
    w, ground = _short_tunnel()
    beside = st.Crossing(np.array([[-20.0, z], [60.0, z]]), np.zeros(2), 3.5, "road 9")
    said = []
    assert _reach(st.build_tubes([w], ground, over=[beside], say=said.append)[0]) == _reach(st.build_tubes([w], ground)[0])
    assert not said


@pytest.mark.parametrize("z, y, spans", [(7.5, 0.0, False), (9.0, 0.0, False), (9.0, -3.0, False), (9.0, 8.0, True), (10.0, 0.0, True)])
def test_a_tube_does_not_raise_the_ground_onto_a_road_close_beside_it(z, y, spans):
    """A path crosses both; only a road lower than the roof and within a sample of the wall is in the way."""
    w, ground = _short_tunnel()
    beside = st.Crossing(np.array([[-20.0, z], [14.0, z]]), np.full(2, y), 3.5, "road 9")
    said = []
    tubes, _, _ = st.build_tubes([w], ground, over=[_over(8.0, None, 1.0), beside], say=said.append)
    assert (_reach(tubes)[0] < 6.0) == spans
    assert ("warning: tunnel 7 stays open beside road 9" in said) == (not spans)


@pytest.mark.parametrize("x", [6.0, 34.0])
@pytest.mark.parametrize("under, room", [(3.9, None), (4.2, 3.4), (6.0, 4.0), (-3.0, 4.0)])  # None: as it is
def test_a_low_bridge_over_the_cutting_keeps_the_tube_from_going_under_it(x, under, room):
    """The height its deck cuts the ground down to; one below the tunnel carries it."""
    w, ground = _short_tunnel()
    over = [_over(8.0 if x < 20.0 else 32.0, None, 1.0), _over(x, under, what=st.BRIDGE)]
    said = []
    tubes, _, _ = st.build_tubes([w], ground, over=over, say=said.append)
    if room is None:
        assert _reach(tubes) == _reach(st.build_tubes([w], ground)[0])
        assert said == ["warning: tunnel 7 stays open under a bridge: 3.4 m clear of 3.6 m"]
    else:
        assert _reach(tubes)[0 if x < 20.0 else 1] == pytest.approx(4.0 if x < 20.0 else 36.0, abs=2.5)
        roof = max(np.interp(x, t.pts[:, 0], t.y) + t.height for t in tubes if t.pts[:, 0].min() <= x <= t.pts[:, 0].max())
        assert room - 1e-6 <= roof <= room + st.ROOF_SLACK + 1e-6
    alone = st.build_tubes([w], ground, over=over[1:])[0]
    assert _reach(alone) == _reach(st.build_tubes([w], ground)[0])  # it needs no tube


def test_a_bridge_is_handed_on_with_the_height_under_its_deck():
    n = 11
    deck = st.Deck(1, st.OSM_WAY, st.BEAM, st.CONCRETE, st.ROAD, 1, np.column_stack([np.linspace(0, 40, n), np.zeros(n)]),
                   np.full(n, 6.0), np.full(n, 3.0), np.full(n, 4.0), np.full(n, 0.9), 0, 0)
    (over,) = _crossings([], [], SimpleNamespace(carve_lines=lambda: []), [deck])
    assert over.what == st.BRIDGE and over.half == 4.0
    assert over.y[n // 2] == pytest.approx(4.8) and over.y[0] == pytest.approx(5.1)  # the margin of the carve; the abutment


@pytest.mark.parametrize("path", [[[8.0, 20.0], [8.0, 0.0]], [[0.0, 4.2], [14.0, 4.2]], [[0.0, 3.0], [14.0, 3.0]]])
def test_a_path_that_ends_on_the_tunnel_road_or_runs_along_it_does_not_cross_over_it(path):
    w, ground = _short_tunnel()
    over = [st.Crossing(np.array(path), None, 1.0, "path")]
    assert _reach(st.build_tubes([w], ground, over=over)[0]) == _reach(st.build_tubes([w], ground)[0])


def test_a_tunnel_that_goes_on_from_the_mouth_is_no_cutting_beside_it():
    w, ground = _short_tunnel()
    fork = [_way(8 + k, [70, 81 + k], [[0, 0], [-8, z]], 0.0, half=3.5, bridge=False, tunnel="yes", layer=-1)
            for k, z in enumerate((-8, 8))]
    tubes, _, _ = st.build_tubes([w, *fork], ground, over=[_over(6.0, None, 1.0)])
    assert _reach(tubes)[0] < 2.5


def test_what_crosses_behind_a_road_too_low_to_pass_under_changes_nothing():
    """A bus is stuck at the road at x 9 the roof would cut: no tube under the paths beyond it and at the other end either."""
    w, ground = _short_tunnel()
    said = []
    tubes, _, _ = st.build_tubes([w], ground, over=[_over(9.0, 3.0), _over(4.0, None, 1.0), _over(32.0, None, 1.0)], say=said.append)
    assert _reach(tubes) == _reach(st.build_tubes([w], ground)[0])
    assert [t.cover for t in tubes] == [st.FILL_COVER] * len(tubes)
    assert any("stays open under road 9" in m for m in said)


def test_a_road_that_joins_in_the_cutting_keeps_a_tube_from_going_through_it():
    """It lies at the tunnel's own level (x 8), the road the tube would go on for crosses further out (x 4)."""
    w, ground = _short_tunnel()
    said = []
    for y in (0.2, 1.2):
        tubes, _, _ = st.build_tubes([w], ground, over=[_over(8.0, y), _over(4.0, 8.0, what="road 10")], say=said.append)
        assert _reach(tubes) == _reach(st.build_tubes([w], ground)[0])
    assert [m for m in said if "road 9" in m] == ["warning: tunnel 7 stays open at road 9, which joins it there"] * 2
    tubes, _, _ = st.build_tubes([w], ground, over=[_over(0.0, 0.2), _over(4.0, 8.0)])  # the junction in front of it
    assert _reach(tubes)[0] == 0.0


def test_a_path_in_front_of_the_mouth_or_beside_the_tunnel_does_not_cross_over_it():
    w, ground = _short_tunnel()
    ends = st.Crossing(np.array([[0.0, 0.0], [-10.0, 10.0]]), None, 1.0, "path")
    beside = st.Crossing(np.array([[0.0, 5.0], [14.0, 5.0]]), None, 1.0, "path")
    for path in (_over(0.0, None, 1.0), ends, beside):
        assert _reach(st.build_tubes([w], ground, over=[path])[0]) == _reach(st.build_tubes([w], ground)[0])


def test_the_portal_hole_of_a_spanning_tube_is_no_wider_than_it():
    w, ground = _short_tunnel()
    (tube,), holes, _ = st.build_tubes([w], ground, over=[_over(8.0, None)])
    west = min((Polygon(h) for h in holes), key=lambda h: h.bounds[0])
    assert west.bounds[3] == pytest.approx(tube.width / 2 + st.TUBE_SHELL - 0.05)
    assert west.bounds[2] == pytest.approx((st.THIN_INSET + 1.5) * 1.6)


def test_each_tunnel_is_told_once_with_the_lift_of_its_paths():
    """A second tunnel behind it that is opened lets the decision run again."""
    w, ground = _short_tunnel()
    other = _way(8, [90, 91], [[0, 100], [30, 100]], 0.0, half=3.5, bridge=False, tunnel="yes", layer=-1)
    said = []
    st.build_tubes([w, other], ground, over=[_over(8.0, None)], say=said.append)
    assert len(said) == len(set(said)) == 2
    assert said[1].startswith("  tunnel 7") and not said[1].endswith(" 0.0 m higher")


def test_long_tunnels_and_roads_without_a_bus_route_stay_as_they_are():
    for w, ground in (_short_tunnel(60.0), _short_tunnel(spans=False)):
        before = st.build_tubes([w], ground)
        after = st.build_tubes([w], ground, over=[_over(8.0, 8.0), _over(32.0, None)])
        assert _reach(before[0]) == _reach(after[0])
        assert [t.cover for t in after[0]] == [st.FILL_COVER] * len(after[0])
        assert all(np.array_equal(a, b) for a, b in zip(before[1], after[1]))


def test_the_road_cap_in_the_mouth_of_a_thin_tube_is_no_ground():
    """A cap around the node in the mouth (x 0): what reaches into the tube belongs to the tunnel, the road over it not."""
    tube = st.Tube(1, st.BOX, st.ROAD, 0, np.array([[0.0, 0.0], [30.0, 0.0]]), np.zeros(2), 7.5, 3.75, True, True, st.SPAN_COVER)
    v = np.array([[0.0, 0, 0], [-4, 0, 2], [-4, 0, -2], [4, 0, 2], [4, 0, -2], [4, 8, 2], [4, 8, -2], [9, 8, 0]])
    f = np.array([[0, 1, 2], [0, 3, 4], [5, 6, 7]])
    assert st.faces_in_thin_tubes([tube], v, f).tolist() == [False, True, False]
    tube.cover = st.FILL_COVER
    assert not st.faces_in_thin_tubes([tube], v, f).any()


def test_the_roof_of_a_low_mouth_leaves_room_over_the_higher_road_still_in_its_cutting():
    """The lower road has a low mouth, the tube of the one 0.36 m above it begins at x 8 to 10: the piece in front
    of that is as wide already."""
    beside = _mouth_road(8, 8.5, half=4.0)
    beside.y = beside.y + 0.36

    def ground(x, z):
        return np.where(np.asarray(x, float) < 8.16, -2.91, -0.83)
    tubes, _, _ = st.build_tubes([_mouth_road(half=4.0), beside], ground)
    over = [tb for tb in tubes if max(abs(tb.pts[:, 1])) + tb.width / 2 > 8.5]  # the shared tube
    assert over
    for tb in over:
        assert np.min(tb.y + tb.height) >= beside.y[0] + st.MIN_ROOM[st.ROAD] - 1e-6


@pytest.mark.parametrize("low, ground_low", [(st.LOW_MOUTH + 5.0, -1.7), (9.0, -3.6)])  # too long; no room for a bus
def test_where_no_low_mouth_fits_the_ramp_stays_an_open_cutting(low, ground_low):
    tubes, _, cuts = st.build_tubes([_mouth_road()], _steps((low, ground_low), 0.0))
    assert len(cuts) == 1 and cuts[0][0][:, 0].max() == pytest.approx(low, abs=2.0)
    assert min(tb.pts[:, 0].min() for tb in tubes) == pytest.approx(low, abs=2.0)


def test_a_tunnel_the_ground_covers_nowhere_is_no_tube():
    """An underground car park helix mapped at street level (tunnel=yes, ground everywhere above
    the roof): an open cutting, no box standing on the street."""
    w = _road_tube(1, [1, 2], [[0, 0], [40, 0], [40, 20], [0, 20]], y=0.2)
    tubes, holes, cuts = st.build_tubes([w], _flat(0.0))
    assert not tubes and not holes and len(cuts) == 1


def test_stacked_tubes_of_a_station_are_not_merged_into_one_tall_tube():
    """Two tram tunnels one above the other (floors 4 m apart, side by side within SHARED_GAP):
    each keeps its own tube, no 10 m tall merged one reaching up through the street."""
    a = _way(1, [1, 2], [[0, 0], [200, 0]], -20.0 + st.TRACK_HEIGHT, carries=st.RAIL, half=st.RAIL_HALF,
             bridge=False, tunnel="tunnel", layer=-2, tags={"railway": "tram"})
    b = _way(2, [3, 4], [[0, 5], [200, 5]], -16.0 + st.TRACK_HEIGHT, carries=st.RAIL, half=st.RAIL_HALF,
             bridge=False, tunnel="tunnel", layer=-2, tags={"railway": "tram"})
    tubes, _, _ = st.build_tubes([a, b], _flat(0.0))
    assert sorted(t.osm_id for t in tubes) == [1, 2]
    assert all(t.height <= st.TRAM_TUBE_HEIGHT + 1e-6 for t in tubes)


def test_a_shared_tube_keeps_its_roof_on_what_it_holds():
    """Two tram tracks side by side in one tube, one dipping 1.2 m below the other in the middle
    (Neue Westbahn, the tram tunnel to Linz Hbf): the shared tube's roof follows the higher
    ceiling it holds and its floor the lower floor, each within the slack, everywhere along it
    (no piece whose one height, the largest room in it, lifts its roof out of the ground)."""
    xs = np.linspace(0.0, 300.0, 151)
    dip = -1.2 * np.sin(np.pi * xs / 300.0)
    track_a = _way(1, [1, 2], [[0, 0], [300, 0]], -10.0 + st.TRACK_HEIGHT, carries=st.RAIL, half=st.RAIL_HALF,
                   bridge=False, tunnel="tunnel", layer=-1, tags={"railway": "tram"})
    track_b = _way(2, [3, 4], [[0, 4.5], [300, 4.5]], 0.0, carries=st.RAIL, half=st.RAIL_HALF,
                   bridge=False, tunnel="tunnel", layer=-1, tags={"railway": "tram"})
    track_b.y = np.interp(track_b.pts[:, 0], xs, -10.0 + dip) + st.TRACK_HEIGHT
    tubes, _, _ = st.build_tubes([track_a, track_b], _flat(30.0))
    held = [t for t in tubes if t.width > 2 * st.RAIL_HALF + 1.0 + 1.0]  # the shared pieces
    assert held
    spread = 0.1  # m: what a station holds also spreads to its neighbours (MERGE_SPREAD, on the slope)
    for tb in held:
        x = tb.pts[:, 0]
        floor_b = np.interp(x, xs, -10.0 + dip)
        lo = np.minimum(-10.0, floor_b)
        hi = np.maximum(-10.0, floor_b) + st.TRAM_TUBE_HEIGHT
        assert np.all(tb.y + tb.height <= hi + st.ROOF_SLACK + spread)
        assert np.all(tb.y + tb.height >= hi - 1e-6)  # the clear height above both tracks
        assert np.all(tb.y >= lo - st.FLOOR_SLACK - spread)
        assert np.all(tb.y <= lo + 1e-6)


def test_where_a_lower_carriageway_comes_in_the_roof_does_not_jump_up():
    """A carriageway 2 m lower joining a shared tube from the side (Einhausung Niedernhart): the
    piece of one step where the tube widens keeps the roof of what it holds, it does not stand
    MERGE_STEP above it at the narrow end."""
    main = _road_tube(1, [1, 2], [[0, 0], [300, 0]], y=0.0, half=4.0)
    low = _road_tube(2, [3, 4], [[100, 9], [300, 9]], y=-2.0, half=4.0)
    tubes, _, _ = st.build_tubes([main, low], _flat(30.0))
    for tb in tubes:
        roof = tb.y + tb.height
        assert roof.max() <= st.TUBE_HEIGHT[st.ROAD] + st.ROOF_SLACK + 1e-6, (tb.osm_id, roof.max())
        # ... and every piece still holds what is in it: the floor at or under the lower road where
        # that road runs inside, the roof over the higher road's clear height.
        assert roof.min() >= st.TUBE_HEIGHT[st.ROAD] - 1e-6, tb.osm_id
        holds_low = (tb.pts[:, 1] - tb.width / 2 < 9.0 - 4.0) & (tb.pts[:, 1] + tb.width / 2 > 9.0 + 4.0)
        assert np.all(tb.y[holds_low] <= -2.0 + 1e-6), tb.osm_id


def test_a_merged_piece_over_the_height_limit_keeps_its_floor_under_what_it_holds():
    """A room over MAX_TUBE_HEIGHT (clamped): the roof gives, the floor stays under the floor held."""
    p = st.densify(np.array([[0.0, 0.0], [40.0, 0.0]]), st.DECK_STEP)
    b = st._Bore(1, st.BOX, st.ROAD, 0, p, np.zeros(len(p)), 6.0, 5.5, True, True)
    b.hi = np.full(len(p), st.MAX_TUBE_HEIGHT + 3.0)  # something 18 m up held in it
    (tb, _, floor), = st._bore_tubes(b)
    assert tb.height == pytest.approx(st.MAX_TUBE_HEIGHT)
    assert np.all(floor <= b.lo + 1e-9)


@pytest.mark.parametrize("at_end", [False, True])
def test_a_track_joining_inside_a_portal_leaves_no_pit_in_the_mouth(at_end):
    """A second track 1.5 m lower joins one station inside the portal (a one-step piece at the
    mouth): the portal floor stays at the track's formation (within FLOOR_SLACK). Portal at the
    start or at the end of the bore."""
    p = st.densify(np.array([[0.0, 0.0], [60.0, 0.0]]), st.DECK_STEP)
    b = st._Bore(1, st.ARCHED, st.RAIL, 0, p, np.zeros(len(p)), 3.0, 6.5, not at_end, at_end)
    if at_end:
        b.lo[:-1] = -1.5  # what it holds up to the last station but one: a lower track
    else:
        b.lo[1:] = -1.5
    b.hi[:] = 6.5
    pieces = st._bore_tubes(b)
    tb, _, floor = pieces[-1] if at_end else pieces[0]
    mouth = -1 if at_end else 0
    assert (tb.portal_end if at_end else tb.portal_start)
    assert floor[mouth] >= -st.FLOOR_SLACK - 1e-9
    assert floor[mouth] + tb.height >= b.hi[mouth] - 1e-9  # the roof gives (the facade covers it)


def test_an_underground_loop_the_ground_covers_nowhere_is_no_tube():
    """A car park helix of tunnel ways joined in a loop (no portal at any way end) lying at street
    level: no box on the street."""
    ways = [_road_tube(1, [1, 2], [[0, 0], [20, 0], [20, 20]], y=0.2),
            _road_tube(2, [2, 1], [[20, 20], [0, 20], [0, 0]], y=0.2)]
    tubes, holes, cuts = st.build_tubes(ways, _flat(0.0))
    assert not tubes and not holes and cuts


def test_a_short_way_at_the_mouth_left_open_hands_its_portal_to_the_tunnel_behind_it():
    """Bindermichl south: an 8 m tunnel way mapped at the mouth (its roof above the ground) in front
    of the long tunnel way: the short one is open cutting, the long one gets the portal (facade and
    hole) instead of an open end standing in the cutting."""
    mouth = _road_tube(1, [1, 2], [[0, 0], [8, 0]], y=0.0)
    rest = _road_tube(2, [2, 3], [[8, 0], [300, 0]], y=0.0)
    ramp = _road_tube(3, [4, 2], [[8, -60], [8, 0]], y=0.0, half=4.0)  # a link merging at the mouth
    ramp.tags["highway"] = "motorway_link"
    tubes, holes, cuts = st.build_tubes([mouth, rest, ramp], lambda x, z: np.where(
        (np.asarray(x, float) > 10.0) | (np.asarray(z, float) < -6.0), 30.0, 0.0))
    main = [t for t in tubes if t.osm_id == 2]
    assert main and not any(t.osm_id == 1 for t in tubes)
    assert main[0].portal_start and 8.0 <= main[0].pts[0, 0] <= 14.0
    assert any(c[0][0, 0] == pytest.approx(0.0) for c in cuts) and holes


def test_a_tunnel_along_a_hillside_is_judged_on_its_centreline():
    """Cross slope 1:1, 4 m of cover over the crown at the centreline: still a tube (the valley side
    of the wall is the fill's job), not an open cutting along its whole length."""
    w = _road_tube(1, [1, 2], [[0, 0], [300, 0]], y=0.0, half=4.0)
    crown = st.TUBE_HEIGHT[st.ROAD] + st.TUBE_SHELL
    tubes, _, cuts = st.build_tubes([w], lambda x, z: crown + 4.0 + np.asarray(z, float))
    assert len(tubes) == 1 and not cuts


def test_tunnel_tagged_ways_at_a_negative_level_are_not_underground_ways():
    assert not st.underground({"highway": "footway", "tunnel": "yes", "level": "-1"})
    assert not st.underground({"highway": "service", "tunnel": "building_passage", "level": "-1"})


def test_an_open_ramp_cutting_never_lowers_the_carriageways_beside_it():
    """A tram ramp in the median beside a carriageway (real road carve, its flat margin reaching
    into the ramp): the ramp is cut down to its floor over its whole width, the carriageway keeps
    its ground. A street crossing over the open stretch keeps its ground too."""
    from omniabus_importer.road_network import carve
    from omniabus_importer.tile_build import ROAD_LIFT, _carve_cuttings
    n = 41
    zs = np.linspace(-20.0, 20.0, n)
    ramp = (np.column_stack([np.zeros(n), zs]), np.full(n, 5.0), 2.25)
    road = (np.column_stack([np.full(n, -6.0), zs]), np.full(n, 10.0), 3.5)  # carriageway at x = -6
    terrain = _grid(10.0, n=n, sp=1.0)  # x, z in -20..20
    weight = carve(terrain, [road], ROAD_LIFT)
    _carve_cuttings(terrain, [ramp], weight >= 1.0, [road])
    xs = terrain.min_x + np.arange(n) * terrain.spacing
    core = np.abs(xs) <= 2.25
    assert (terrain.h[20, core] < 6.0).all(), "the whole ramp width is cut"
    on_road = np.abs(xs + 6.0) <= 3.5
    assert np.allclose(terrain.h[20, on_road], 10.0 - ROAD_LIFT - 0.0, atol=0.5), "the carriageway keeps its ground"

    street = (np.column_stack([np.linspace(-20.0, 20.0, n), np.zeros(n)]), np.full(n, 10.0), 3.0)  # across at z=0
    terrain = _grid(10.0, n=n, sp=1.0)
    weight = carve(terrain, [street], ROAD_LIFT)
    before = terrain.h.copy()
    _carve_cuttings(terrain, [ramp], weight >= 1.0, [street])
    under = np.abs(terrain.min_z + np.arange(n) * terrain.spacing) <= 3.0
    assert np.allclose(terrain.h[under, 20], before[under, 20]), "the crossing street keeps its ground"
    assert terrain.h[5, 20] < 6.0, "the ramp is cut away from the street"

    # A track on a 3 m embankment beside the ramp: its blend slope (protected, a rail bed change)
    # reaches into the ramp, but only its bed covers cells; the ramp is cut over its whole width.
    from omniabus_importer import rail
    terrain = _grid(10.0, n=n, sp=1.0)
    track = (np.column_stack([np.full(n, 6.0), zs]), np.full(n, 13.0), 1.6)
    before = terrain.h.copy()
    rail.carve(terrain, [track])
    _carve_cuttings(terrain, [ramp], terrain.h != before, [track])
    assert (terrain.h[20, core] < 6.0).all(), "the track's blend slope does not refill the ramp"

    # A track crossing over the open stretch on a 1 m embankment keeps its bed.
    terrain = _grid(10.0, n=n, sp=1.0)
    across = (np.column_stack([np.linspace(-20.0, 20.0, n), np.zeros(n)]), np.full(n, 11.0), 1.6)
    before = terrain.h.copy()
    rail.carve(terrain, [across])
    bed = terrain.h.copy()
    _carve_cuttings(terrain, [ramp], terrain.h != before, [across])
    under = np.abs(terrain.min_z + np.arange(n) * terrain.spacing) <= 1.6
    assert np.allclose(terrain.h[under, 20], bed[under, 20]), "the crossing track keeps its bed"

def test_a_tunnel_branch_of_a_covered_box_stays_in_a_tube():
    """A covered motorway (two ways joined at node 2) with a tunnel link joining it there at ground
    level: the box has no portal at node 2, so the link is not opened into a cutting ending in the
    box wall; it stays in a tube (taken into the box where they run side by side)."""
    a = _road_tube(1, [1, 2], [[0, 0], [150, 0]], y=0.0, kind="covered", layer=0)
    b = _road_tube(2, [2, 3], [[150, 0], [300, 0]], y=0.0, kind="covered", layer=0)
    for w in (a, b):
        w.tags["tunnel:name"] = "Einhausung"
    link = _road_tube(3, [4, 2], [[150, -80], [150, 0]], y=0.0, half=4.0)
    link.tags["highway"] = "motorway_link"
    tubes, holes, cuts = st.build_tubes([a, b, link], _flat(0.0))
    assert not cuts
    for z in (-60.0, -30.0, -10.0):
        assert _inside(tubes, 150.0, z, 0.5), z


@pytest.mark.parametrize("backwards", (False, True))
def test_a_few_metres_open_on_one_side_do_not_open_that_side_of_a_deck_open_on_the_other(backwards):
    # A slip road beside its main deck from 3.7 m on (left); at its start another carriageway lies under its
    # right edge for 2 m (Linz, way 9679048: 95 m of outer parapet went with them).
    p = np.column_stack([np.arange(0.0, 91.0, 1.8), np.zeros(51)])
    way = _way(1, [1, 2], p[::-1] if backwards else p, 8.0, half=2.0)
    left = (np.array([[3.7, 3.0], [95.0, 3.0]]), np.array([8.0, 8.0]), 2.5)
    right = (np.array([[0.5, -6.0], [0.5, 0.0]]), np.array([8.0, 8.0]), 1.8)
    for side in (1, -1):
        roads = st.RoadSurfaces([(q * [1, side], y, h) for q, y, h in (left, right)])
        decks = st.build_decks([way], [], st.Clearance(), _flat(0.0), None, roads)
        outer = [d for d in decks for par in [d.parapet_left if (side > 0) != backwards else d.parapet_right] if par]
        assert sum(np.hypot(*np.diff(d.pts, axis=0).T).sum() for d in outer) > 82.0
        assert all(np.abs(d.pts[:, 0]).min() > 2.0 for d in outer)  # none over the carriageway at the start
        inner = [d.parapet_right if (side > 0) != backwards else d.parapet_left for d in decks]
        assert not any(inner)
