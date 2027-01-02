"""Railway/tram tracks, switches, level crossings and overhead lines (part rail.bin)."""

import hashlib
import math
from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import box
from conftest import RegionView, build_town_region, make_town, read_part
from omniabus_importer import rail, structures
from omniabus_importer.tile_build import FORMAT_VERSION, Terrain

TRAM, MAIN, SIDING, CROSSING_ROAD = 200, 210, 214, 105
BESIDE, ZONE, OWN = 250, 260, 270  # trams beside a road, in a pedestrian street, on their own right of way


def make_rail_town(b):
    """The fixture town plus a tram in Hauptstrasse, an electrified main line with a level
    crossing over road 105, a switch to a siding, and a short rail bridge."""
    make_town(b)
    # Tram along Hauptstrasse, 1 m north of its centre line (inside the carriageway).
    for i, dx in enumerate((-250, -125, 0, 125, 250)):
        b.node(201 + i, dx, 1.0)
    b.way(TRAM, [201, 202, 203, 204, 205], railway="tram", gauge="900", electrified="contact_line", voltage="600")
    # Road 105 runs north-south west of the side road; the main line crosses it at node 231.
    b.node(230, -60, -200)
    b.node(231, -60, -80, railway="level_crossing", **{"crossing:barrier": "half", "crossing:light": "yes"})
    b.node(232, -60, -30)
    b.way(CROSSING_ROAD, [230, 231, 232], highway="residential", name="Bahnweg")
    # Main line west -> east at y = -80, switch at node 212, siding branching off to the south-east.
    b.node(211, -250, -80)
    b.node(212, 100, -80, railway="switch", **{"railway:switch": "default"})
    b.node(213, 250, -80)
    common = {"railway": "rail", "gauge": "1435", "electrified": "contact_line", "voltage": "15000"}
    b.way(MAIN, [211, 231, 212, 213], **common)
    b.node(215, 250, -100)
    b.way(SIDING, [212, 215], service="siding", **common)
    # Trams in streets but off the carriageway (paved), and one on its own right of way (ballast).
    b.node(251, -250, 6.5)
    b.node(252, -150, 6.5)
    b.way(BESIDE, [251, 252], railway="tram", gauge="900")  # beside Hauptstrasse, on the sidewalk side
    b.node(261, -250, 200)
    b.node(262, -100, 200)
    b.way(266, [261, 262], highway="pedestrian", name="Fussgaengerzone")
    b.node(263, -240, 200.5)
    b.node(264, -110, 200.5)
    b.way(ZONE, [263, 264], railway="tram", gauge="900")
    b.node(271, 100, 150)
    b.node(272, 250, 150)
    b.way(OWN, [271, 272], railway="tram", gauge="900")
    # A disused track is never emitted.
    b.node(240, -250, -150)
    b.node(241, 250, -150)
    b.way(220, [240, 241], railway="disused", gauge="1435")
    return b


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """One built region shared by the integration tests (building takes a few seconds)."""
    from conftest import OsmBuilder
    import rasterio
    from rasterio.transform import from_origin
    from conftest import LAT0, LON0
    d = tmp_path_factory.mktemp("rail")
    pbf = make_rail_town(OsmBuilder()).write(d / "rail_town.osm.pbf")
    dem = d / "dem.tif"
    h = w = 400
    data = 300.0 + np.tile(np.arange(w, dtype=np.float32) * 0.01, (h, 1))
    with rasterio.open(dem, "w", driver="GTiff", width=w, height=h, count=1, dtype="float32", crs="EPSG:4326",
                       transform=from_origin(LON0 - 0.02, LAT0 + 0.02, 0.0001, 0.0001), nodata=-9999.0) as ds:
        ds.write(data, 1)
    out = d / "region"
    stats = build_town_region(pbf, str(dem), out, samples=257, ground=False)  # beds against the carved terrain
    return out, stats, pbf, str(dem)


def _rail_parts(region):
    v = RegionView(region)
    parts = {}
    for k, t in v.manifest["tiles"].items():
        if "rail.bin" in t["parts"]:
            parts[k] = rail.unpack(read_part(region, k, "rail.bin"))
    return v, parts


def _view(v, key, pts):
    return v._move(key, np.asarray(pts, float).reshape(-1, 3))


# --- tags ---------------------------------------------------------------------------------------

def test_track_tags():
    t = rail.track_tags({"railway": "tram", "gauge": "900", "electrified": "contact_line"})
    assert (t.kind, t.gauge, t.electrified, t.bed, t.wood, t.tracks) == (rail.TRAM, 900, True, rail.BALLAST, False, 1)
    assert rail.track_tags({"railway": "disused"}) is None
    assert rail.track_tags({"railway": "platform"}) is None
    t = rail.track_tags({"railway": "rail", "service": "yard", "tunnel": "building_passage", "gauge": "1435;1000"})
    assert t.service and t.wood and not t.tunnel and t.gauge == 1435
    assert rail.track_tags({"railway": "rail", "tunnel": "yes"}).tunnel
    assert rail.track_tags({"railway": "narrow_gauge", "gauge": "1000", "electrified": "rail"}).electrified is False
    assert rail.track_tags({"railway": "tram", "surface": "grass"}).bed == rail.GRASS
    assert rail.track_tags({"railway": "tram", "embedded": "yes"}).bed == rail.PAVED
    assert rail.track_tags({"railway": "rail", "railway:sleeper": "wood"}).wood
    assert rail.track_tags({"railway": "rail", "tracks": "2"}).tracks == 2
    assert rail.track_tags({"railway": "rail", "tracks": "x"}).tracks == 1
    assert rail.parse_gauge("abc") == rail.parse_gauge("5") == rail.parse_gauge(None) == 1435
    assert rail.parse_gauge("inf") == rail.parse_gauge("1e400") == rail.parse_gauge("nan") == 1435


def test_crossing_flags():
    assert rail.crossing_flags({"railway": "level_crossing", "crossing:barrier": "full"}, 0) == 1 | 8
    assert rail.crossing_flags({"railway": "level_crossing", "crossing:barrier": "double_half",
                                "crossing:light": "yes", "crossing:bell": "yes"}, 0) == 2 | 4 | 8 | 16
    assert rail.crossing_flags({"railway": "tram_level_crossing"}, 0) == 0
    assert rail.crossing_flags({"railway": "crossing", "crossing:saltire": "yes"}, 1) == 8


def test_toe_half_width_scales_with_gauge():
    assert rail.toe_half_width(1435) == pytest.approx(1.9675)
    assert rail.toe_half_width(900) == pytest.approx(1.7)
    assert rail.toe_half_width(300) == 1.4 and rail.toe_half_width(100) == 1.3


# --- geometry helpers ---------------------------------------------------------------------------

def test_split_by_owner_cuts_at_the_edge_and_drops_nothing():
    owner = lambda p: np.where(np.asarray(p).reshape(-1, 3)[:, 0] < 0, 0, 1)  # noqa: E731
    pts = np.array([[-10.0, 0, 0], [-3, 0, 0], [7, 0, 0]])
    pieces = rail.split_by_owner(pts, owner)
    assert [o for o, _, _ in pieces] == [0, 1]
    assert np.array_equal(pieces[0][1][-1], pieces[1][1][0])
    assert abs(pieces[0][1][-1][0]) < 1e-3
    assert pieces[1][2] == pytest.approx(10.0, abs=1e-3)  # start distance of the second piece


def test_split_by_owner_marks_outside_pieces():
    owner = lambda p: np.where(np.abs(np.asarray(p).reshape(-1, 3)[:, 0]) < 5, 0, -1)  # noqa: E731
    x = np.linspace(-10, 10, 11)  # dense points (tracks are densified to 2 m)
    pieces = rail.split_by_owner(np.column_stack([x, np.zeros(11), np.zeros(11)]), owner)
    assert [o for o, _, _ in pieces] == [-1, 0, -1]
    assert pieces[1][1][0][0] == pytest.approx(-5, abs=1e-3) and pieces[1][2] == pytest.approx(5, abs=1e-3)


def test_carve_sets_the_formation_and_spares_protected_cells():
    t = Terrain(np.full((41, 41), 10.0, np.float32), 1.0, -20.0, -20.0)
    pts = np.column_stack([np.linspace(-20, 20, 21), np.zeros(21)])
    protect = np.zeros_like(t.h, bool)
    protect[:, :5] = True
    rail.carve(t, [(pts, np.full(21, 9.0), 2.0)], protect)
    assert t.h[20, 20] == pytest.approx(9.0)  # on the track
    assert t.h[20, 2] == pytest.approx(10.0)  # protected (road) cell
    assert t.h[0, 20] == pytest.approx(10.0)  # far away
    assert t.h[17, 20] == pytest.approx(9.5)  # 3 m out: half 2 m + blend over max(2 samples, 1.5 * 1 m)
    assert t.h[16, 20] == pytest.approx(10.0)


def test_pieces_split_where_the_bed_changes():
    w = rail.RailWay(1, [1, 2], np.array([[0.0, 0], [10, 0]]), rail.track_tags({"railway": "rail"}))
    pts = np.column_stack([np.arange(6) * 2.0, np.zeros(6)])
    bed = np.array([0, 0, 1, 1, 0, 0])
    road = np.array([0, 0, 7, 7, 0, 0])
    t = rail.Track(w, 0, pts, np.arange(6), np.zeros(6, bool), bed, road, np.zeros(6))
    ps = rail._pieces(t)
    assert [(p.i0, p.i1, p.bed, p.road) for p in ps] == [(0, 2, 0, 0), (2, 3, 1, 7), (3, 5, 0, 0)]


def test_structure_heights_run_straight_between_the_ends():
    from scipy import sparse
    pos = np.column_stack([np.arange(5) * 10.0, np.zeros(5)])
    y = np.array([100.0, np.nan, np.nan, np.nan, 104.0])
    rows = [0, 1, 2, 3, 1, 2, 3, 4]
    cols = [1, 2, 3, 4, 0, 1, 2, 3]
    adj = sparse.csr_matrix((np.ones(8), (rows, cols)), shape=(5, 5))
    todo = np.isnan(y)
    rail.structure_heights(y, todo, adj, pos, lambda x, z: np.zeros(len(x)))
    assert y == pytest.approx([100, 101, 102, 103, 104])


def test_pack_layout_sizes():
    assert (rail.HEADER.size, rail.TRACK.size, rail.SWITCH.size, rail.CROSSING.size, rail.SUPPORT.size,
            rail.WIRE.size) == (28, 32, 32, 44, 40, 24)
    with pytest.raises(ValueError):
        rail.unpack(rail.HEADER.pack(b"OBWT", 1, 0, 0, 0, 0, 0))
    with pytest.raises(ValueError):
        rail.unpack(rail.HEADER.pack(b"OBRL", 1, 0, 0, 0, 0, 0) + b"x")


# --- region -------------------------------------------------------------------------------------

def test_manifest_lists_rail_parts(built):
    region, stats, _, _ = built
    v, parts = _rail_parts(region)
    assert parts and stats["rail_tracks"] > 0 and stats["rail_supports"] > 0
    for k, t in v.manifest["tiles"].items():
        p = t["parts"].get("rail.bin")
        if p is None:
            continue
        blob = (region / k / "rail.bin.zst").read_bytes()
        assert p["file"] == "rail.bin.zst" and p["part_version"] == 1
        assert p["sha256"] == hashlib.sha256(blob).hexdigest() and p["size"] == len(blob)
        assert p["raw_size"] == len(read_part(region, k, "rail.bin"))
    assert all(t["format_version"] == FORMAT_VERSION for t in v.manifest["tiles"].values())  # no bump by the part


def test_tram_is_embedded_flush_with_the_road(built):
    region, _, _, _ = built
    v, parts = _rail_parts(region)
    trams = [(k, t) for k, p in parts.items() for t in p["tracks"] if t["osm_id"] == TRAM]
    assert trams and all(t["kind"] == rail.TRAM and t["gauge"] == 900 for _, t in trams)
    emb = [(k, t) for k, t in trams if t["bed"] == rail.EMBEDDED]
    assert sum(len(t["points"]) for _, t in emb) > 200
    assert {t["road_osm_id"] for _, t in emb} <= {100, 101} and all(t["flags"] & rail.F_ELECTRIFIED for _, t in emb)
    road = v.triangles("roads")
    from shapely import STRtree, polygons, points
    tree = STRtree(polygons(road[:, :, [0, 2]]))
    gaps = []
    for k, t in emb:
        p = _view(v, k, t["points"])[::7]
        qi, ti = tree.query(points(p[:, [0, 2]]), predicate="intersects")
        for q, tt in zip(qi, ti):
            y = rail._tri_height(road[tt], p[q, [0, 2]])
            if y is not None:
                gaps.append(abs(y - p[q, 1]))
    assert gaps and max(gaps) < 0.02  # the rail top lies on the road mesh


def test_main_line_ballast_bed_and_level_crossing(built):
    region, _, _, _ = built
    v, parts = _rail_parts(region)
    main = [(k, t) for k, p in parts.items() for t in p["tracks"] if t["osm_id"] == MAIN]
    beds = {t["bed"] for _, t in main}
    assert rail.BALLAST in beds and rail.EMBEDDED in beds
    # Road 105 at the tagged crossing node; road 103 is crossed without a shared node (geometry decides).
    assert {t["road_osm_id"] for _, t in main if t["bed"] == rail.EMBEDDED} == {CROSSING_ROAD, 103}
    assert all(t["road_osm_id"] == 0 for _, t in main if t["bed"] != rail.EMBEDDED)
    # The terrain lies at the formation level under the ballast bed.
    for k, t in main:
        if t["bed"] != rail.BALLAST:
            continue
        for p in _view(v, k, t["points"])[::10]:
            if abs(p[0] + 60) > 15 and abs(p[0]) > 15:  # away from the crossed roads
                assert v.height(p[0], p[2]) == pytest.approx(p[1] - rail.FORMATION_DEPTH, abs=0.05)
    xs = [(k, c) for k, p in parts.items() for c in p["crossings"]]
    assert len(xs) == 1
    k, c = xs[0]
    assert (c["osm_id"], c["kind"], c["flags"], c["gauge"]) == (231, 0, 2 | 4 | 8, 1435)
    assert c["road_width"] > 4
    pos = _view(v, k, c["position"])[0]
    assert pos[[0, 2]] == pytest.approx([-60, 80], abs=0.1)
    # Track runs east-west, the road north-south (headings 0 = -z/north, mod pi).
    assert abs(math.sin(c["track_heading"])) == pytest.approx(1, abs=0.02)
    assert abs(math.sin(c["road_heading"])) == pytest.approx(0, abs=0.02)


def test_switch_points_towards_the_diverging_tracks(built):
    region, _, _, _ = built
    v, parts = _rail_parts(region)
    sw = [(k, s) for k, p in parts.items() for s in p["switches"]]
    assert [s["osm_id"] for _, s in sw] == [212]
    k, s = sw[0]
    assert s["kind"] == 0 and s["gauge"] == 1435
    assert _view(v, k, s["position"])[0][[0, 2]] == pytest.approx([100, 80], abs=0.5)  # fixture lon/lat is approximate
    # Both diverging branches head east (+x): heading of (+x, 0) is -pi/2.
    assert s["heading"] == pytest.approx(-math.pi / 2, abs=0.1)
    siding = [t for p in parts.values() for t in p["tracks"] if t["osm_id"] == SIDING]
    assert siding and all(t["flags"] & rail.F_SERVICE and t["flags"] & rail.F_WOOD for t in siding)


def test_tracks_continue_across_tile_edges(built):
    region, _, _, _ = built
    v, parts = _rail_parts(region)
    for osm in (TRAM, MAIN):
        pieces = sorted(((t["start_m"], _view(v, k, t["points"])) for k, p in parts.items() for t in p["tracks"]
                         if t["osm_id"] == osm), key=lambda x: x[0])
        assert len(pieces) >= 2
        for (s0, a), (s1, b) in zip(pieces, pieces[1:]):
            assert np.linalg.norm(a[-1] - b[0]) < 0.01  # shared cut/boundary point
            along = s0 + np.linalg.norm(np.diff(a, axis=0), axis=1).sum()
            assert s1 == pytest.approx(along, abs=0.02)
        assert pieces[0][0] == 0.0
        for _, p in pieces:
            assert np.linalg.norm(np.diff(p, axis=0), axis=1).max() <= 2.0 + 1e-3


def test_overhead_line(built):
    region, _, _, _ = built
    v, parts = _rail_parts(region)
    supports = [(k, s) for k, p in parts.items() for s in p["supports"]]
    wires = [(k, w) for k, p in parts.items() for w in p["wires"]]
    assert {w["track_osm_id"] for _, w in wires} == {TRAM, MAIN, SIDING}
    assert all(w["kind"] == (rail.TROLLEY if w["track_osm_id"] == TRAM else rail.CATENARY) for _, w in wires)
    assert all(w["system_height"] == pytest.approx(0.0 if w["kind"] == rail.TROLLEY else rail.SYSTEM_HEIGHT)
               for _, w in wires)
    attach = {tuple(np.round(_view(v, k, s["attach"])[0], 2)) for k, s in supports}
    wire_pts = {tuple(np.round(p, 2)) for k, w in wires for p in _view(v, k, w["points"])}
    assert attach <= wire_pts  # every support holds a wire point
    road = v.triangles("roads")
    from shapely import STRtree, points, polygons
    on_road = STRtree(polygons(road[:, :, [0, 2]]))
    for k, s in supports:
        foot = _view(v, k, s["foot"])[0]
        att = _view(v, k, s["attach"])[0]
        assert s["kind"] in (rail.MAST, rail.SPAN_POLE, rail.WALL_ANCHOR)
        assert foot[1] == pytest.approx(v.height(foot[0], foot[2]), abs=0.05)
        assert 0 < s["height"] <= 20 and s["height"] > att[1] - foot[1]
        assert len(on_road.query(points(foot[[0, 2]]), predicate="intersects")) == 0
    # Main line spans: about 55 m on straight track, contact wire 5.5 m above the rail top.
    main = [w for _, w in wires if w["track_osm_id"] == MAIN]
    pts = np.vstack([w["points"] for w in main])
    assert len(pts) >= 8
    tram = [_view(v, k, w["points"]) for k, w in wires if w["track_osm_id"] == TRAM]
    gaps = np.concatenate([np.linalg.norm(np.diff(p, axis=0), axis=1) for p in tram])
    assert gaps.max() <= rail.SPAN["tram"] + 0.01


def test_spans_belong_to_the_tile_of_their_first_support(built):
    region, _, _, _ = built
    v, parts = _rail_parts(region)
    spans = 0
    for k, p in parts.items():
        feet = {tuple(np.round(s["attach"], 3)): s["foot"] for s in p["supports"]}
        for w in p["wires"]:
            spans += len(w["points"]) - 1
            for q in w["points"][:-1]:
                foot = feet.get(tuple(np.round(q, 3)))
                pt = _view(v, k, foot if foot is not None else q)[0]
                assert v.owner(pt[0], pt[2]) == k
    assert spans > 0


def test_disused_track_is_not_emitted(built):
    region, _, _, _ = built
    v, parts = _rail_parts(region)
    assert all(t["osm_id"] != 220 for p in parts.values() for t in p["tracks"])


def test_rail_build_is_deterministic(built, tmp_path):
    region, _, pbf, dem = built
    out = tmp_path / "again"
    build_town_region(pbf, dem, out, samples=257, ground=False)
    for k in RegionView(region).manifest["tiles"]:
        a, b = region / k / "rail.bin.zst", out / k / "rail.bin.zst"
        assert a.exists() == b.exists()
        if a.exists():
            assert a.read_bytes() == b.read_bytes()


def test_region_without_rail_has_no_rail_part(town, flat_dem, tmp_path):
    out = tmp_path / "r"
    build_town_region(town, flat_dem, out)
    v = RegionView(out)
    assert all("rail.bin" not in t["parts"] for t in v.manifest["tiles"].values())


def test_street_trams_are_paved_and_own_right_of_way_is_ballast(built):
    region, _, _, _ = built
    v, parts = _rail_parts(region)
    beds = {}
    for p in parts.values():
        for t in p["tracks"]:
            beds.setdefault(t["osm_id"], set()).add(t["bed"])
    assert beds[BESIDE] == {rail.PAVED}
    assert beds[ZONE] == {rail.PAVED}
    assert beds[OWN] == {rail.BALLAST}
    # A paved bed sits just above the ground (no ballast trench).
    for k, p in parts.items():
        for t in p["tracks"]:
            if t["osm_id"] == ZONE:
                for q in _view(v, k, t["points"])[::10]:
                    assert q[1] - v.height(q[0], q[2]) == pytest.approx(rail.FLAT_BED_DEPTH, abs=0.05)


def test_carve_keeps_footway_ground():
    t = Terrain(np.full((41, 41), 10.0, np.float32), 1.0, -20.0, -20.0)
    pts = np.column_stack([np.linspace(-20, 20, 21), np.zeros(21)])
    footway = np.array([[-20.0, 3.0], [20.0, 3.0]])
    rail.carve(t, [(pts, np.full(21, 9.0), 2.0)], keep=[(footway, 1.0)])
    assert t.h[20, 20] == pytest.approx(9.0)
    assert t.h[23, 20] == pytest.approx(10.0)  # on the footway
    assert t.h[22, 20] == pytest.approx(10.0)  # its half width


def _plan(tmp_path, build, ground=lambda x, z: np.full(np.shape(x), 300.0), roads=()):
    """build_tracks on a tiny OSM file (`build(OsmBuilder)`), working frame = fixture metres (z = -north)."""
    from conftest import OsmBuilder
    b = OsmBuilder()
    build(b)
    pbf = b.write(tmp_path / "t.osm.pbf")
    to_w = lambda lon, lat: ((np.asarray(lon) - 14.3) * 74_100.0, -(np.asarray(lat) - 48.3) * 111_200.0)  # noqa: E731
    region = box(-1e4, -1e4, 1e4, 1e4)
    data = rail.read(pbf, to_w, region, lambda tags: (None, None))
    # Bridge/tunnel track levels come from the structures module, as in tile_build.
    extras = structures.scan_osm(pbf, to_w, region)
    beds = rail.BedIndex(list(roads), ways=data.ways)
    ways = structures.standalone(structures.own_rail_structures(extras.rails, []), ground,
                                 lambda w: structures.TRACK_HEIGHT, None,
                                 lambda w, p: rail.approach_level(beds, w.tags, p, ground), None,
                                 {n for w in data.ways if not (w.tags.bridge or w.tags.tunnel)
                                  for n in (w.nodes[0], w.nodes[-1])})
    return rail.build_tracks(data, ground, list(roads), structure_levels=structures.structure_profiles(ways))


def _tunnel_line(b, **tunnel_tags):
    for i, x in enumerate((-300, -200, 200, 300)):
        b.node(1 + i, x, 0)
    b.way(10, [1, 2], railway="tram", gauge="900")
    b.way(11, [2, 3], railway="tram", gauge="900", tunnel="yes", layer="-1", **tunnel_tags)
    b.way(12, [3, 4], railway="tram", gauge="900")


PORTAL = 300.0 + rail.LIFT[rail.BALLAST]  # ballasted approach on flat 300 m ground: the tunnel starts there


def test_tram_tunnel_follows_the_structures_profile(tmp_path):
    """A tram tunnel lies at the structures module's tunnel level (one profile owner): below the
    terrain by clear height + cover, grade-limited, and the ground tracks meet it at the portals."""
    plan = _plan(tmp_path, _tunnel_line)
    t = next(t for t in plan.tracks if t.way.osm_id == 11)
    clear = structures.TRAM_TUBE_HEIGHT + structures.PROFILE_COVER
    mid = len(t.y) // 2
    assert t.y[mid] - rail.FORMATION_DEPTH == pytest.approx(300.0 - clear, abs=0.01)
    assert np.abs(np.diff(t.y)).max() <= rail.DENSIFY * 0.06 + 1e-6
    assert t.y[0] == pytest.approx(PORTAL, abs=0.01) and t.y[-1] == pytest.approx(PORTAL, abs=0.01)
    ground = [u for u in plan.tracks if u.way.osm_id in (10, 12)]
    ends = [u.y[-1] if u.way.osm_id == 10 else u.y[0] for u in ground]
    assert ends == pytest.approx([PORTAL, PORTAL], abs=1e-6)  # shared portal nodes: no step


def _wall(x, z):
    """A cutting at 300 m, and the wall over the mouth at x = -200 as the terrain model shows it: a slope
    5 m wide up to a street at 306 m. The OSM node lies 4.2 m up on it."""
    return np.interp(np.asarray(x, float), [-203.5, -198.5], [300.0, 306.0])


@pytest.mark.parametrize("pieces", [(), (1.5,), (3.0,), (1.0, 2.0, 3.0)])
def test_tunnel_mouth_at_the_foot_of_a_wall(tmp_path, pieces):
    """The tunnel starts at the level of the cutting, not up on the wall, wherever OSM splits the way
    before it (`pieces`: metres before the mouth)."""
    def build(b):
        if not pieces:
            _tunnel_line(b)
        else:
            for i, x in enumerate((-300, -200, 200, 300)):
                b.node(1 + i, x, 0)
            for k, m in enumerate(pieces):
                b.node(20 + k, -200 - m, 0)
            line = [2, *range(20, 20 + len(pieces)), 1]
            for k, (a, c) in enumerate(zip(line, line[1:])):
                b.way(10 if c == 1 else 20 + k, [c, a] if k % 2 else [a, c], railway="tram", gauge="900")
            b.way(11, [2, 3], railway="tram", gauge="900", tunnel="yes", layer="-1")
            b.way(12, [3, 4], railway="tram", gauge="900")
    plan = _plan(tmp_path, build, _wall)
    t = next(t for t in plan.tracks if t.way.osm_id == 11)
    assert t.y[0] == pytest.approx(PORTAL + 4 * 0.06, abs=0.01)  # the cutting's ground 4 m before, at a tram's 6 %
    for a in plan.tracks:
        if a.way.osm_id not in (11, 12):
            assert a.y.max() < PORTAL + 0.3  # no hump before the mouth


def test_tunnel_mouth_with_a_very_short_track_before_it(tmp_path):
    """A track that begins 3 m before the mouth: its far end tells the most there is."""
    def build(b):
        for i, x in enumerate((-203, -200, 200)):
            b.node(1 + i, x, 0)
        b.way(10, [1, 2], railway="tram", gauge="900")
        b.way(11, [2, 3], railway="tram", gauge="900", tunnel="yes", layer="-1")
    t = next(t for t in _plan(tmp_path, build, _wall).tracks if t.way.osm_id == 11)
    assert t.y[0] == pytest.approx(float(_wall(-203, 0)) + 3 * 0.06 + rail.LIFT[rail.BALLAST], abs=0.01)


def test_tunnel_mouth_of_a_railway_is_held_to_its_own_grade(tmp_path):
    def build(b):
        for i, x in enumerate((-300, -200, 200)):
            b.node(1 + i, x, 0)
        b.way(10, [1, 2], railway="rail")
        b.way(11, [2, 3], railway="rail", tunnel="yes", layer="-1")
    t = next(t for t in _plan(tmp_path, build, _wall).tracks if t.way.osm_id == 11)
    assert t.y[0] == pytest.approx(PORTAL + 4 * 0.025, abs=0.01)


@pytest.mark.parametrize("tags", [{"railway": "funicular"}, {"railway": "narrow_gauge", "rack": "riggenbach"}])
def test_tunnel_mouth_of_a_railway_that_climbs_at_any_grade(tmp_path, tags):
    """40 % on even ground: no wall, and no limit to the grade."""
    def build(b):
        for i, x in enumerate((-300, -200, 200)):
            b.node(1 + i, x, 0)
        b.way(10, [1, 2], **tags)
        b.way(11, [2, 3], tunnel="yes", layer="-1", **tags)
    plan = _plan(tmp_path, build, lambda x, z: 300.0 + 0.4 * np.asarray(x, float))
    t = next(t for t in plan.tracks if t.way.osm_id == 11)
    assert t.y[0] == pytest.approx(220.0 + rail.LIFT[rail.BALLAST], abs=0.01)


def test_the_track_before_a_mouth_goes_on_along_the_straightest_way():
    tags = SimpleNamespace(bridge=False, tunnel=False)
    way = lambda *p: SimpleNamespace(xz=np.array(p, float), tags=tags)  # noqa: E731
    first = [[0, 0], [2, 0]]
    main, branch, sharp = [[2, 0], [9, 1]], [[9, 5], [2, 0]], [[2, 0], [2, 9]]  # 8, 36 and 90 degrees
    for ways in ([main, branch, sharp], [sharp, branch, main]):
        got = rail._track_before(rail.BedIndex([], ways=[way(*first), *(way(*w) for w in ways)]), np.array(first, float), 6.0)
        assert got.tolist() == [[0, 0], [2, 0], [9, 1]]
    alone = rail._track_before(rail.BedIndex([], ways=[way(*first), way(*sharp)]), np.array(first, float), 6.0)
    assert alone.tolist() == first  # no track goes round a corner


def test_bridge_end_on_a_rising_bank_keeps_its_level(tmp_path):
    """The rule for tunnel mouths is not for bridges."""
    def build(b):
        for i, x in enumerate((-300, -200, 200)):
            b.node(1 + i, x, 0)
        b.way(10, [1, 2], railway="tram")
        b.way(11, [2, 3], railway="tram", bridge="yes", layer="1")
    plan = _plan(tmp_path, build, _wall)
    t = next(t for t in plan.tracks if t.way.osm_id == 11)
    assert t.y[0] == pytest.approx(float(_wall(-200, 0)) + rail.LIFT[rail.BALLAST], abs=0.01)


def test_tunnel_mouth_where_the_track_comes_uphill(tmp_path):
    """A track climbing to its tunnel (3 %) keeps the ground's level at the mouth."""
    plan = _plan(tmp_path, _tunnel_line, lambda x, z: 300.0 + 0.03 * np.asarray(x, float))
    t = next(t for t in plan.tracks if t.way.osm_id == 11)
    assert t.y[0] == pytest.approx(294.0 + rail.LIFT[rail.BALLAST], abs=0.01)


def _bridge_line(b):
    for i, x in enumerate((-300, -200, 200, 300)):
        b.node(1 + i, x, 0)
    b.way(10, [1, 2], railway="rail")
    b.way(11, [2, 3], railway="rail", bridge="yes", layer="1")
    b.way(12, [3, 4], railway="rail")


def test_bridge_end_down_on_the_slope_of_the_embankment(tmp_path):
    """Voestschleife, 34 routes: the OSM node lies 4 m down the end slope of the embankment; the bridge
    started there and hung too low over the road."""
    def ground(x, z):  # the embankment ends 8 m before the bridge ends, its slope reaches under the bridge
        return np.interp(np.abs(np.asarray(x, float)), [192.0, 208.0], [292.0, 300.0])
    plan = _plan(tmp_path, _bridge_line, ground)
    t = next(t for t in plan.tracks if t.way.osm_id == 11)
    # The top of the slope is 8 m before the bridge: from there down at a railway's 2.5 %.
    assert t.y[[0, -1]] == pytest.approx(300.0 - 8 * 0.025 + rail.LIFT[rail.BALLAST], abs=0.01)
    for u in (u for u in plan.tracks if u.way.osm_id != 11):
        assert u.y == pytest.approx(PORTAL, abs=0.5), u.y  # the track does not go down the slope


def test_bridge_end_on_a_long_slope(tmp_path):
    """Linz, way 27186569: the end slope is 20 m long before the bridge ends."""
    def ground(x, z):
        return np.interp(np.abs(np.asarray(x, float)), [170.0, 180.0, 220.0], [290.0, 292.0, 300.0])
    t = next(t for t in _plan(tmp_path, _bridge_line, ground).tracks if t.way.osm_id == 11)
    assert t.y[[0, -1]] == pytest.approx(300.0 - 20 * 0.025 + rail.LIFT[rail.BALLAST], abs=0.01)


@pytest.mark.parametrize("gap", [5, 8, 12, 20])
def test_bridge_end_just_before_a_tunnel_mouth(tmp_path, gap):
    """The wall over the mouth is no embankment: the track does not come from up there."""
    def line(b):
        for i, x in enumerate((-300, -200, -140, -140 + gap, 200, 300)):
            b.node(1 + i, x, 0)
        b.way(10, [1, 2], railway="rail")
        b.way(11, [2, 3], railway="rail", bridge="yes", layer="1")
        b.way(12, [3, 4], railway="rail")
        b.way(13, [4, 5], railway="rail", tunnel="yes", layer="-1")
        b.way(14, [5, 6], railway="rail")

    def ground(x, z):  # level; the wall over the mouth: 8 m, as a slope 4 m wide, the node half way up
        return np.interp(np.asarray(x, float) - (-140 + gap), [-2.0, 2.0], [300.0, 308.0])
    t = next(t for t in _plan(tmp_path, line, ground).tracks if t.way.osm_id == 11)
    assert t.y[-1] == pytest.approx(300.0 + rail.LIFT[rail.BALLAST], abs=0.01)


@pytest.mark.parametrize("tags", [{"railway": "funicular"}, {"railway": "narrow_gauge", "rack": "yes"}])
def test_bridge_end_of_a_track_that_may_climb_at_any_grade(tmp_path, tags):
    """A track coming steeply down to its bridge on even ground: the ground's own level."""
    def line(b):
        for i, x in enumerate((-300, -200, 200, 300)):
            b.node(1 + i, x, 0)
        b.way(10, [1, 2], **tags)
        b.way(11, [2, 3], bridge="yes", layer="1", **tags)
        b.way(12, [3, 4], **tags)

    def ground(x, z):
        return 300.0 + 0.3 * np.maximum(np.abs(np.asarray(x, float)) - 200.0, 0.0)
    plan = _plan(tmp_path, line, ground)
    beds = rail.BedIndex([], ways=[t.way for t in plan.tracks])
    for t in plan.tracks:
        if t.way.osm_id == 11:
            for p in (t.way.xz[0], t.way.xz[-1]):
                lift = rail.LIFT[rail.track_tags(tags).bed]
                assert rail.approach_level(beds, tags, p, ground) == pytest.approx(300.0 + lift, abs=0.01)


def _valley(x, z):  # level at 300 m, 8 m lower between the abutments at x = -200 and x = 200
    return np.where(np.abs(np.asarray(x, float)) < 199.0, 292.0, 300.0)


def _levels(plan):
    return {t.way.osm_id: t.y for t in plan.tracks}


def test_bridge_that_begins_at_a_switch_on_another_bridge(tmp_path):
    """Turmstrasse, line 25: the second bridge came down towards the street at the switch."""
    def line(b):
        for i, (x, z) in enumerate([(-300, 0), (-200, 0), (0, 0), (200, 0), (300, 0), (200, -40), (300, -40)]):
            b.node(1 + i, x, z)
        b.way(10, [1, 2], railway="rail")
        b.way(11, [2, 3, 4], railway="rail", bridge="yes", layer="1")
        b.way(12, [4, 5], railway="rail")
        b.way(13, [3, 6], railway="rail", bridge="yes", layer="1")
        b.way(14, [6, 7], railway="rail")
    y = _levels(_plan(tmp_path, line, _valley))
    assert y[11] == pytest.approx(PORTAL, abs=0.01)
    assert y[13] == pytest.approx(PORTAL, abs=0.01)


def test_three_bridges_that_meet_at_a_switch(tmp_path):
    """No bridge passes the switch: it lies between its abutments (here 300, 300 and 303 m, 200 m away each)."""
    def line(b):
        for i, (x, z) in enumerate([(-300, 0), (-200, 0), (0, 0), (200, 0), (300, 0), (0, -200), (0, -300)]):
            b.node(1 + i, x, z)
        b.way(10, [1, 2], railway="rail")
        b.way(11, [2, 3], railway="rail", bridge="yes", layer="1")
        b.way(12, [3, 4], railway="rail", bridge="yes", layer="1")
        b.way(13, [4, 5], railway="rail")
        b.way(14, [3, 6], railway="rail", bridge="yes", layer="1")
        b.way(15, [6, 7], railway="rail")

    def ground(x, z):
        return _valley(x, z) + np.where(np.abs(np.asarray(z, float)) > 199.0, 11.0, 0.0)
    y = _levels(_plan(tmp_path, line, ground))
    assert [y[11][-1], y[12][0], y[14][0]] == pytest.approx([PORTAL + 1.0] * 3, abs=0.05)
    assert [y[11][0], y[12][-1], y[14][-1]] == pytest.approx([PORTAL, PORTAL, PORTAL + 3.0], abs=0.05)


def test_ground_track_that_begins_between_two_bridges(tmp_path):
    """Two bridges end to end, the abutment between them on a hill 4 m higher, where a siding begins."""
    def line(b):
        for i, (x, z) in enumerate([(-300, 0), (-200, 0), (0, 0), (200, 0), (300, 0), (20, -90)]):
            b.node(1 + i, x, z)
        b.way(10, [1, 2], railway="rail")
        b.way(11, [2, 3], railway="rail", bridge="yes", layer="1")
        b.way(12, [3, 4], railway="rail", bridge="yes", layer="1")
        b.way(13, [4, 5], railway="rail")
        b.way(14, [3, 6], railway="rail")

    def ground(x, z):
        return np.where(np.abs(np.asarray(x, float)) < 40.0, 304.0, _valley(x, z))
    y = _levels(_plan(tmp_path, line, ground))
    assert [y[11][-1], y[12][0]] == pytest.approx([PORTAL + 4.0] * 2, abs=0.01)
    assert y[11][len(y[11]) // 2] == pytest.approx(PORTAL + 2.0, abs=0.1), "straight in between"


def test_parallel_tracks_hang_on_the_osm_end_nodes(tmp_path):
    """tracks=2 copies are tied to the neighbouring ways: their tunnel ramps from the portals."""
    plan = _plan(tmp_path, lambda b: _tunnel_line(b, tracks="2"))
    copies = [t for t in plan.tracks if t.way.osm_id == 11]
    assert len(copies) == 2
    for t in copies:
        assert t.y[0] == pytest.approx(PORTAL, abs=0.2) and t.y[-1] == pytest.approx(PORTAL, abs=0.2)
        assert t.y[len(t.y) // 2] < PORTAL - 5


def test_path_crossing_pins_only_flat_beds(tmp_path):
    """Grass/paved tracks are flush with a crossing footway; ballasted lines keep their profile."""
    def build(b):
        b.node(1, -100, 0)
        b.node(2, 0, 0, railway="crossing")
        b.node(3, 100, 0)
        b.way(10, [1, 2, 3], railway="tram", surface="grass")
        b.node(4, -100, 50)
        b.node(5, 0, 50, railway="crossing")
        b.node(6, 100, 50)
        b.way(11, [4, 5, 6], railway="rail")
    plan = _plan(tmp_path, build)
    grass = next(t for t in plan.tracks if t.way.osm_id == 10)
    assert grass.y[int(np.nonzero(grass.keys == 2)[0][0])] == pytest.approx(300.0 + rail.PATH_SURFACE_LIFT)
    ballast = next(t for t in plan.tracks if t.way.osm_id == 11)
    assert ballast.y == pytest.approx(300.0 + rail.LIFT[rail.BALLAST])


def test_parallel_ways_join_copy_by_copy(tmp_path):
    """tracks=2 on all three ways: the copies continue into the tunnel without a step."""
    def build(b):
        for i, x in enumerate((-300, -200, 200, 300)):
            b.node(1 + i, x, 0)
        b.way(10, [1, 2], railway="tram", gauge="900", tracks="2")
        b.way(11, [2, 3], railway="tram", gauge="900", tunnel="yes", tracks="2")
        b.way(12, [4, 3], railway="tram", gauge="900", tracks="2")  # reversed: copies swap sides
    plan = _plan(tmp_path, build)
    for t in (t for t in plan.tracks if t.way.osm_id == 11):
        assert t.y[0] == pytest.approx(PORTAL, abs=0.2) and t.y[-1] == pytest.approx(PORTAL, abs=0.2)
        assert t.y[len(t.y) // 2] < PORTAL - 5
    for t in (t for t in plan.tracks if t.way.osm_id in (10, 12)):  # smoothed into the portal level
        assert t.y == pytest.approx(PORTAL, abs=0.35)


def test_bridge_masts_stand_on_the_deck(tmp_path):
    def build(b):
        for i, x in enumerate((-300, -100, 100, 300)):
            b.node(1 + i, x, 0)
        b.way(10, [1, 2], railway="rail", electrified="contact_line")
        b.way(11, [2, 3], railway="rail", electrified="contact_line", bridge="yes")
        b.way(12, [3, 4], railway="rail", electrified="contact_line")
    valley = lambda x, z: np.where(np.abs(np.asarray(x)) < 90, 280.0, 300.0)  # noqa: E731
    plan = _plan(tmp_path, build, valley)
    rail.place_overhead(plan, [], [], valley)
    on_deck = [s for s in plan.supports if s.on_deck]
    assert on_deck
    for s in on_deck:
        assert s.attach[1] - s.foot[1] == pytest.approx(rail.CONTACT_HEIGHT["rail"] + rail.FORMATION_DEPTH, abs=0.01)
    for s in plan.supports:
        assert s.foot[1] < s.attach[1] - 1.0  # never a foot above the wire


def test_bridge_masts_keep_clear_of_the_other_track(tmp_path):
    def build(b):
        for i, x in enumerate((-300, -100, 100, 300)):
            b.node(1 + i, x, 0)
        b.way(10, [1, 2], railway="rail", electrified="contact_line", tracks="2")
        b.way(11, [2, 3], railway="rail", electrified="contact_line", bridge="yes", tracks="2")
        b.way(12, [3, 4], railway="rail", electrified="contact_line", tracks="2")
    valley = lambda x, z: np.where(np.abs(np.asarray(x)) < 90, 280.0, 300.0)  # noqa: E731
    plan = _plan(tmp_path, build, valley)
    rail.place_overhead(plan, [], [], valley)
    lines = [t.pts for t in plan.tracks]
    from shapely.geometry import LineString, Point
    on_deck = [s for s in plan.supports if s.on_deck]
    assert on_deck
    for s in on_deck:
        d = min(LineString(p).distance(Point(s.foot[[0, 2]])) for p in lines)
        assert d >= rail.TRACK_CLEARANCE["rail"] - 1e-6


def test_carve_agrees_across_a_tile_seam():
    """Two tiles sharing the column x = 0 carve it identically, whichever holds the track."""
    a = Terrain(np.full((41, 41), 30.0, np.float32), 1.0, -40.0, -20.0)  # x -40..0
    b = Terrain(np.full((41, 41), 30.0, np.float32), 1.0, 0.0, -20.0)  # x 0..40
    pts = np.column_stack([np.full(41, -8.0), np.linspace(-20, 20, 41)])  # track 8 m west of the seam
    for t in (a, b):
        rail.carve(t, [(pts, np.full(41, 20.0), 2.0)])
    assert a.h[:, -1] == pytest.approx(b.h[:, 0])
    assert a.h[20, -1] < 30.0  # the seam lies on the slope


def test_carve_blend_is_capped():
    t = Terrain(np.full((81, 81), 30.0, np.float32), 1.0, -40.0, -40.0)
    pts = np.column_stack([np.linspace(-40, 40, 41), np.zeros(41)])
    rail.carve(t, [(pts, np.full(41, 0.0), 2.0)])  # 30 m deep cut
    assert t.h[40 - int(2 + rail.MAX_BLEND + 1), 40] == pytest.approx(30.0)
    assert t.h[40 - 8, 40] < 30.0


def test_deck_masts_ignore_roads_below_the_bridge(tmp_path):
    def build(b):
        for i, x in enumerate((-300, -100, 100, 300)):
            b.node(1 + i, x, 0)
        b.way(10, [1, 2], railway="rail", electrified="contact_line")
        b.way(11, [2, 3], railway="rail", electrified="contact_line", bridge="yes")
        b.way(12, [3, 4], railway="rail", electrified="contact_line")
    valley = lambda x, z: np.where(np.abs(np.asarray(x)) < 90, 280.0, 300.0)  # noqa: E731
    plan = _plan(tmp_path, build, valley)
    # A wide road at the valley floor runs under the bridge at a shallow angle.
    under = rail.RoadRef(99, np.array([[-80.0, -30.0], [80.0, 30.0]]), np.array([280.1, 280.1]), 7.0, False)
    rail.place_overhead(plan, [under], [], valley)
    on_deck = [s for s in plan.supports if s.on_deck]
    assert on_deck and all(s.kind == rail.MAST for s in on_deck)
    for s in on_deck:
        d = float(np.hypot(*(s.foot[[0, 2]] - s.attach[[0, 2]])))
        assert d <= rail.POLE_OFFSET["rail"][1] + 0.5  # beside the track, not hanging in the air


@pytest.mark.parametrize("bend", [0, 45, 60])
def test_parallel_ways_join_at_sharp_joints(tmp_path, bend):
    def build(b):
        a = math.radians(bend)
        b.node(1, -300, 0)
        b.node(2, -200, 0)
        b.node(3, -200 + 400 * math.cos(a), 400 * math.sin(a))
        b.node(4, -200 + 500 * math.cos(a), 500 * math.sin(a))
        b.way(10, [1, 2], railway="tram", gauge="900", tracks="2")
        b.way(11, [2, 3], railway="tram", gauge="900", tunnel="yes", tracks="2")
        b.way(12, [3, 4], railway="tram", gauge="900", tracks="2")
    plan = _plan(tmp_path, build)
    tunnel = [t for t in plan.tracks if t.way.osm_id == 11]
    for t in tunnel:
        assert t.y[0] == pytest.approx(PORTAL, abs=0.01) and t.y[-1] == pytest.approx(PORTAL, abs=0.01)
    # Each ground copy ends next to a tunnel copy end and is tied to it: no step at the portal.
    ends = [(t.pts[i], t.y[i]) for t in tunnel for i in (0, -1)]
    for g in (t for t in plan.tracks if t.way.osm_id in (10, 12)):
        i = -1 if g.way.osm_id == 10 else 0
        p, y = min(ends, key=lambda e: float(np.hypot(*(e[0] - g.pts[i]))))
        assert float(np.hypot(*(p - g.pts[i]))) < rail.TRACK_SPACING[rail.TRAM] / 2
        assert g.y[i] == pytest.approx(y, abs=0.15)


def test_rail_carve_spares_water_beds(tmp_path):
    """A ballasted line beside the fixture pond: the pond bed keeps the water carve, the track
    bed is still carved."""
    import test_water
    from conftest import OsmBuilder, make_town
    from omniabus_importer.osm_routes import find_routes
    from omniabus_importer.tile_build import RegionConfig, build_region, region_tiles_for_routes

    def region(with_rail):
        b = test_water.make_water(make_town(OsmBuilder()))
        if with_rail:
            b.node(3001, -300, 82)
            b.node(3002, -60, 82)
            b.way(3000, [3001, 3002], railway="rail")
        d = tmp_path / ("rail" if with_rail else "plain")
        d.mkdir()
        pbf = b.write(d / "w.osm.pbf")
        routes = find_routes(pbf, "99")
        cfg = RegionConfig("wet", pbf, test_water._dem(d / "dem.tif"), region_tiles_for_routes(routes, 16, 1),
                           geoid=48.0, samples=257)
        build_region(cfg, routes, str(d / "out"))
        return RegionView(d / "out")

    plain, wet = region(False), region(True)
    # Inside the pond, more than one sample from its shore (bilinear sampling mixes in shore cells),
    # but within the bed blend of the track 4 m north (view z = -north).
    for x, z in ((-185, -77.5), (-195, -77.5), (-178, -77)):
        assert wet.height(x, z) == pytest.approx(plain.height(x, z), abs=0.011)
    assert wet.height(-120, -82) < plain.height(-120, -82) - 0.2  # the track bed beside it is carved


@pytest.mark.parametrize("half", [3.5, 7.0, 10.0])
def test_tram_on_a_wide_road_bridge_keeps_its_supports(tmp_path, half):
    def build(b):
        for i, x in enumerate((-300, -100, 100, 300)):
            b.node(1 + i, x, 0)
        b.way(10, [1, 2], railway="tram", gauge="900", electrified="contact_line")
        b.way(11, [2, 3], railway="tram", gauge="900", electrified="contact_line", bridge="yes")
        b.way(12, [3, 4], railway="tram", gauge="900", electrified="contact_line")
    valley = lambda x, z: np.where(np.abs(np.asarray(x)) < 90, 280.0, 300.0)  # noqa: E731
    from conftest import OsmBuilder
    b = OsmBuilder()
    build(b)
    pbf = b.write(tmp_path / "t.osm.pbf")
    data = rail.read(pbf, lambda lon, lat: ((np.asarray(lon) - 14.3) * 74_100.0, -(np.asarray(lat) - 48.3) * 111_200.0),
                     box(-1e4, -1e4, 1e4, 1e4), lambda tags: (None, None))
    xs = np.linspace(-100, 100, 101)
    deck = rail.RoadRef(77, np.column_stack([xs, np.zeros(101)]), np.full(101, 300.1), half, True, half + 2.0)
    plan = rail.build_tracks(data, valley, [deck])
    t = next(t for t in plan.tracks if t.way.osm_id == 11)
    assert (t.bed[5:-5] == rail.EMBEDDED).all()
    rail.place_overhead(plan, [deck], [], valley)
    on_deck = [s for s in plan.supports if s.on_deck]
    assert len(on_deck) >= 4
    for s in on_deck:
        assert abs(s.foot[2]) >= half - 1e-6  # off the carriageway
        assert abs(s.foot[2]) <= half + 2.0 + 1.0 + 1e-6  # on the deck (corridor + 1 m)


def test_tram_between_the_carriageways_of_a_road_bridge_rides_on_its_deck(tmp_path):
    """Nibelungenbruecke: the tram tracks run between the two carriageway decks, off both
    carriageways. They used to fall back to a straight line between ground-track ends anchored in
    the terrain gap at the bridgehead, 4 m under the deck. They ride on the outline's deck now."""
    def build(b):
        for i, x in enumerate((-300, -100, 100, 300)):
            b.node(1 + i, x, 0)
        b.way(10, [1, 2], railway="tram", gauge="900")
        b.way(11, [2, 3], railway="tram", gauge="900", bridge="yes")
        b.way(12, [3, 4], railway="tram", gauge="900")
    valley = lambda x, z: np.where(np.abs(np.asarray(x)) < 120, 280.0, 300.0)  # noqa: E731
    from conftest import OsmBuilder
    b = OsmBuilder()
    build(b)
    pbf = b.write(tmp_path / "t.osm.pbf")
    data = rail.read(pbf, lambda lon, lat: ((np.asarray(lon) - 14.3) * 74_100.0, -(np.asarray(lat) - 48.3) * 111_200.0),
                     box(-1e4, -1e4, 1e4, 1e4), lambda tags: (None, None))
    xs = np.linspace(-100, 100, 101)
    roads = [rail.RoadRef(77 + k, np.column_stack([xs, np.full(101, z)]), np.full(101, 300.1), 3.5, True, 4.0)
             for k, z in enumerate((-8.0, 8.0))]
    deck = structures.Deck(900, structures.OSM_WAY, structures.BEAM, structures.CONCRETE, structures.MIXED, 1,
                           np.column_stack([xs, np.full(101, 8.0)]), np.full(101, 300.1), np.full(101, 8.0),
                           np.full(101, 4.5), np.full(101, 2.0), structures.P_NONE, structures.P_RAILING,
                           nodes=frozenset({2, 3}))
    viaduct = structures.Deck(901, structures.OSM_WAY, structures.BEAM, structures.CONCRETE, structures.ROAD, 2,
                              np.column_stack([np.zeros(11), np.linspace(-50, 50, 11)]), np.full(11, 320.0),
                              np.full(11, 30.0), np.full(11, 30.0), np.full(11, 2.0), structures.P_RAILING,
                              structures.P_RAILING, nodes=frozenset({50, 51}))  # passes high over the tram
    # With and without a structures profile of its own (a rider on the outline keeps one).
    straight = {11: (np.array([[-100.0, 0.0], [100.0, 0.0]]), np.array([280.65, 280.65]))}
    for levels in (None, straight):
        plan = rail.build_tracks(data, valley, roads, structure_levels=levels,
                                 deck_surface=structures.deck_surface([deck, viaduct]))
        t = next(t for t in plan.tracks if t.way.osm_id == 11)
        assert (t.bed[5:-5] == rail.EMBEDDED).all()
        assert np.abs(t.y[5:-5] - 300.1).max() < 0.05, "the rail top is flush with the deck surface"


def test_tunnels_below_do_not_block_surface_poles(tmp_path):
    plan = _plan(tmp_path, _tunnel_line)
    clear = rail._Clearance(plan.tracks, [], [])
    assert clear.free(np.array([0.0, 1.0]), "tram")  # 1 m from the tunnel's centreline, but it runs below
    assert not clear.free(np.array([-250.0, 1.0]), "tram")  # 1 m from a surface track



def test_tram_tunnel_from_a_street_starts_at_the_road_surface(tmp_path):
    """The approach rides on a road (embedded): the structures profile starts at the road
    surface, so there is no step at the portal (verify finding)."""
    xs = np.linspace(-320, -195, 126)
    street = rail.RoadRef(77, np.column_stack([xs, np.zeros(len(xs))]), np.full(len(xs), 300.1), 4.0, False)
    plan = _plan(tmp_path, _tunnel_line, roads=[street])
    approach = next(t for t in plan.tracks if t.way.osm_id == 10)
    tunnel = next(t for t in plan.tracks if t.way.osm_id == 11)
    assert (approach.bed == rail.EMBEDDED).all()
    assert approach.y[-1] == pytest.approx(300.1, abs=1e-6)
    assert tunnel.y[0] == pytest.approx(300.1, abs=1e-6)  # same node, same level
    assert abs(tunnel.y[1] - tunnel.y[0]) <= rail.DENSIFY * 0.06 + 1e-6


def test_structure_width_counts_parallel_tracks():
    assert structures.rail_half({"railway": "rail"}) == structures.RAIL_HALF
    assert structures.rail_half({"railway": "rail", "tracks": "2"}) == pytest.approx(
        structures.RAIL_HALF + rail.TRACK_SPACING[rail.RAIL] / 2)
    assert structures.rail_half({"railway": "tram", "tracks": "3"}) == pytest.approx(
        structures.RAIL_HALF + rail.TRACK_SPACING[rail.TRAM])
    assert structures.rail_half({"railway": "monorail"}) == structures.RAIL_HALF



def test_grass_approach_sets_the_bridge_end_level(tmp_path):
    """The approach way's own bed decides where an (untagged) bridge starts: grass track on
    flat ground -> terrain + the grass lift, no hump at the abutment (verify-2 finding)."""
    def build(b):
        for i, x in enumerate((-300, -100, 100, 300)):
            b.node(1 + i, x, 0)
        b.way(10, [1, 2], railway="tram", gauge="900", surface="grass")
        b.way(11, [2, 3], railway="tram", gauge="900", bridge="yes")
        b.way(12, [3, 4], railway="tram", gauge="900", surface="grass")
    plan = _plan(tmp_path, build)
    deck = next(t for t in plan.tracks if t.way.osm_id == 11)
    level = 300.0 + rail.LIFT[rail.GRASS]
    assert deck.y[0] == pytest.approx(level) and deck.y[-1] == pytest.approx(level)
    for t in (t for t in plan.tracks if t.way.osm_id in (10, 12)):
        assert t.y == pytest.approx(level, abs=1e-6)  # flat: no hump towards the abutments
