"""Bridges and tunnels in a built region: a road bridge over the side road and a stream, a rail
bridge, a culvert under the main road and a road tunnel through a hill (synthetic data)."""

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from omniabus_importer import structures as st
from conftest import LAT0, LON0, RegionView, build_town_region, make_town, read_meta, read_part


def _scene(b):
    make_town(b)
    # Road bridge (way 201) over the side road (x = 0, z from -200 to 0) and a stream at x = 40.
    for nid, dx in ((200, -260), (201, -150), (202, 150), (203, 260)):
        b.node(nid, dx, -100)
    b.way(200, [200, 201], highway="residential")
    b.way(201, [201, 202], highway="residential", bridge="yes", layer="1", name="Testbruecke")
    b.way(202, [202, 203], highway="residential")
    # Stream north -> south under the bridge, through a culvert under the main road (z = 0).
    for nid, dy in ((210, 300), (211, 12), (212, -12), (213, -300)):
        b.node(nid, 40, dy)
    b.way(210, [210, 211], waterway="stream")
    b.way(211, [211, 212], waterway="stream", tunnel="culvert")
    b.way(212, [212, 213], waterway="stream")
    # Railway with a bridge over the stream.
    for nid, dx in ((220, -200), (221, 10), (222, 70), (223, 200)):
        b.node(nid, dx, -250)
    b.way(220, [220, 221], railway="rail")
    b.way(221, [221, 222], railway="rail", bridge="yes", layer="1")
    b.way(222, [222, 223], railway="rail")
    # Road tunnel through the hill at z = 200 (town north = +dy).
    for nid, dx in ((230, -300), (231, -160), (232, 160), (233, 300)):
        b.node(nid, dx, 200)
    b.way(230, [230, 231], highway="residential")
    b.way(231, [231, 232], highway="residential", tunnel="yes", layer="-1")
    b.way(232, [232, 233], highway="residential")
    return b


def _structures(out):
    view = RegionView(out)
    decks, tunnels, holes = [], [], []
    for key, entry in view.manifest["tiles"].items():
        meta = view.metas[key]
        if "structures.bin" not in entry["parts"]:
            assert "structures" not in meta
            continue
        assert entry["parts"]["structures.bin"]["part_version"] == 1
        part = st.unpack(read_part(out, key, "structures.bin"))
        assert meta["structures"] == {"encoding": "omniabus-structures-v1", "decks": len(part["decks"]),
                                      "tunnels": len(part["tunnels"]), "holes": len(part["holes"])}
        for d in part["decks"]:
            d["view"] = view._move(key, d["points"][:, :3].astype(float))
            for s in d["supports"]:
                d.setdefault("support_view", []).append(view._move(key, [s[2], s[3], s[4]])[0])
            decks.append(d)
        for t in part["tunnels"]:
            t["view"] = view._move(key, t["points"].astype(float))
            tunnels.append(t)
        holes += [(key, h) for h in part["holes"]]
    return view, decks, tunnels, holes


def test_structures_in_a_region(osm, tmp_path, hill_dem):
    pbf = _scene(osm).write(tmp_path / "scene.osm.pbf")
    out = tmp_path / "region"
    stats = build_town_region(pbf, hill_dem, out)
    view, decks, tunnels, holes = _structures(out)
    assert stats["decks"] == len(decks) and stats["tunnels"] == len(tunnels)

    road = [d for d in decks if d["osm_id"] == 201]
    assert road and all(d["carries"] == st.ROAD for d in road)
    pts = np.vstack([d["view"] for d in road])
    # Over the side road (x = 0, z = +100 in the view: town north is -z).
    at = pts[np.argmin(np.abs(pts[:, 0]) + np.abs(pts[:, 2] - 100.0))]
    ground = view.height(0.0, 100.0)
    assert at[1] - ground >= st.CLEARANCE["road"] + 2.0, "the deck clears the road underneath"
    # Abutments at both true ends, piers never on the side road.
    sups = [(s, v) for d in road for s, v in zip(d["supports"], d.get("support_view", []))]
    assert sum(1 for s, _ in sups if s[0] == st.ABUTMENT) == 2
    for s, v in sups:
        assert s[5] < s[3], "support foot below its top"
        if s[0] != st.ABUTMENT:
            assert abs(v[0]) > 5.0
    # The road surface follows the deck.
    rv = view.vertices("roads")
    near = rv[(np.abs(rv[:, 0]) < 3) & (np.abs(rv[:, 2] - 100.0) < 3)]
    assert len(near) and near[:, 1].max() > ground + st.CLEARANCE["road"]

    rail = [d for d in decks if d["osm_id"] == 221]
    assert rail and rail[0]["carries"] == st.RAIL
    rp = rail[0]["view"]
    # Formation = straight between the natural ground at the deck ends (track = formation + 0.65).
    # (The test heightfields are coarse, ~6.6 m: compare with the ground 10 m beyond the ends.)
    out_dir = (rp[-1] - rp[0]) / np.linalg.norm(rp[-1] - rp[0])
    for p, sign in ((rp[0], -1), (rp[-1], 1)):
        q = p + sign * 10.0 * out_dir
        assert p[1] == pytest.approx(view.height(q[0], q[2]), abs=0.3)
    slope = np.diff(rp[:, 1]) / np.linalg.norm(np.diff(rp[:, [0, 2]], axis=0), axis=1)
    assert np.ptp(slope) < 1e-3, "rail deck straight between its ends"

    culverts = [t for t in tunnels if t["carries"] == st.WATER]
    assert len(culverts) == 1 and culverts[0]["shape"] == st.PIPE and culverts[0]["osm_id"] == 211

    road_tubes = [t for t in tunnels if t["osm_id"] == 231]
    assert road_tubes, "a tube through the hill"
    for t in road_tubes:
        assert 3.0 <= t["width"] <= 60.0 and 2.5 <= t["height"] <= 15.0
        for p in t["view"]:
            if abs(p[0]) < 90.0:  # away from the portals (their holes and cuttings)
                assert view.height(p[0], p[2]) >= p[1] + t["height"], "the ground covers the tube"
    assert holes, "portal holes"
    # Tunnel roads are drawn (below the hill), no longer skipped.
    assert 231 in view.roads()


def test_structures_are_deterministic(osm, tmp_path, hill_dem):
    pbf = _scene(osm).write(tmp_path / "scene.osm.pbf")
    a, b = tmp_path / "a", tmp_path / "b"
    build_town_region(pbf, hill_dem, a)
    build_town_region(pbf, hill_dem, b)
    assert (a / "manifest.json").read_bytes() == (b / "manifest.json").read_bytes()


def test_a_route_over_a_bridge_follows_the_deck(osm, tmp_path, flat_dem):
    from osmium.osm.mutable import Way

    make_town(osm)
    # The second half of the line (way 101, x = 0..300) becomes a bridge over a stream at x = 150,
    # continued by a ground road east of it.
    osm.ways = [Way(id=101, nodes=w.nodes, tags={**dict(w.tags), "bridge": "yes", "layer": "1"}) if w.id == 101 else w
                for w in osm.ways]
    osm.node(6, 450, 0)
    osm.way(105, [5, 6], highway="secondary")
    osm.node(300, 150, 200)
    osm.node(301, 150, -200)
    osm.way(300, [300, 301], waterway="stream")
    pbf = osm.write(tmp_path / "scene.osm.pbf")
    out = tmp_path / "region"
    build_town_region(pbf, flat_dem, out)
    view = RegionView(out)
    pts = np.vstack([view._move(k, r["points"]) for k, m in view.metas.items() for r in m["routes"]])
    at = pts[np.argmin(np.abs(pts[:, 0] - 150.0) + np.abs(pts[:, 2]))]
    assert abs(at[0] - 150.0) < 1.0
    assert at[1] - view.height(150.0, 0.0) > 3.0, "the route runs on the deck, not on the ground below"


def test_a_long_bridge_is_cut_at_tile_edges_with_shared_points_and_supports_once(osm, tmp_path, hill_dem):
    _scene(osm)
    for nid, dx in ((400, -700), (401, -600), (402, 600), (403, 700)):
        osm.node(nid, dx, -160)
    osm.way(400, [400, 401], highway="residential")
    osm.way(401, [401, 402], highway="residential", bridge="yes", layer="1")
    osm.way(402, [402, 403], highway="residential")
    pbf = osm.write(tmp_path / "scene.osm.pbf")
    out = tmp_path / "region"
    build_town_region(pbf, hill_dem, out)
    view, decks, _, _ = _structures(out)
    pieces = [d for d in decks if d["osm_id"] == 401]
    assert len(pieces) >= 2, "the 1.2 km bridge crosses tile edges"
    starts = [d["view"][0] for d in pieces if d["flags"] & st.START_OPEN]
    ends = [d["view"][-1] for d in pieces if d["flags"] & st.END_OPEN]
    assert len(starts) == len(ends) == len(pieces) - 1
    for p in starts:
        assert min(np.linalg.norm(np.asarray(ends) - p, axis=1)) < 0.01, "a cut point appears in both tiles"
    sups = np.array([s for d in pieces for s in d.get("support_view", [])])
    assert len(sups) >= 3
    d = np.linalg.norm(sups[:, None, [0, 2]] - sups[None, :, [0, 2]], axis=2) + np.eye(len(sups)) * 1e9
    assert d.min() > 1.0, "every support appears once"
    assert sum(1 for d in pieces for s in d["supports"] if s[0] == st.ABUTMENT) == 2


@pytest.fixture
def embankment_dem(tmp_path) -> str:
    """Flat ground at 300 m with a 3.3 m embankment, 16 m wide at its top, running north-south at x = 150."""
    path, px, n = tmp_path / "embankment.tif", 0.00004, 1000
    x0, y1 = LON0 - 0.02, LAT0 + 0.02
    dx = (x0 + (np.arange(n) + 0.5) * px - LON0) * 74_100.0
    row = 300.0 + np.clip((14.0 - np.abs(dx - 150.0)) / 2.0, 0.0, 3.3)
    with rasterio.open(path, "w", driver="GTiff", width=n, height=n, count=1, dtype="float32", crs="EPSG:4326",
                       transform=from_origin(x0, y1, px, px), nodata=-9999.0) as ds:
        ds.write(np.tile(row.astype(np.float32), (n, 1)), 1)
    return str(path)


@pytest.mark.parametrize("bus", [False, True])
def test_a_path_over_the_cutting_of_a_short_bus_tunnel_lies_on_its_tube(osm, tmp_path, embankment_dem, bus):
    """What the tile build hands on: what crosses, the thin ground over the tube, the road at the mouth not being ground."""
    with rasterio.open(embankment_dem, "r+") as ds:  # higher: nothing has to be lowered
        h = ds.read(1)
        ds.write(np.where(h > 300.0, 300.0 + (h - 300.0) * 3.0, h).astype(np.float32), 1)
    make_town(osm)
    for i, (dx, dy) in enumerate(((0, -100), (130, -100), (170, -100), (300, -100), (135, -160), (135, -40))):
        osm.node(600 + i, dx, dy)
    for i, dx in enumerate((0, 130, 170, 300)):  # another tunnel beside it, without a bus
        osm.node(620 + i, dx, -115)
    for k, tags in ((600, {"highway": "secondary", "lanes": "4"}), (620, {"highway": "residential"})):
        osm.way(k, [k, k + 1], **tags)
        osm.way(k + 1, [k + 1, k + 2], tunnel="yes", layer="-1", **tags)
        osm.way(k + 2, [k + 2, k + 3], **tags)
    osm.way(610, [604, 605], highway="footway")
    if bus:
        osm.relation(501, [("w", w, "") for w in (600, 601, 602)], type="route", route="bus", ref="98",
                     name="Bus 98", operator="Test Linien")
    out = tmp_path / "region"
    build_town_region(osm.write(tmp_path / "scene.osm.pbf"), embankment_dem, out, samples=257)
    view, _, tunnels, holes = _structures(out)
    tube = np.vstack([t["view"] for t in tunnels if t["osm_id"] == 601])
    mouth = tube[np.argmin(tube[:, 0])]
    if not bus:
        assert mouth[0] > 136.0, "the cutting stays open under the path"
        return
    assert mouth[0] == pytest.approx(130.0, abs=1.0)
    for x in np.arange(133.5, 142.0, 0.5):  # right behind the mouth, too
        for side in (-4.0, 0.0, 4.0):
            assert view.height(x, 100.0 + side) > mouth[1] + st.MIN_ROOM[st.ROAD], f"no ground in the lane at {x}, {side}"
    for x in (133.0, 134.0):
        assert view.height(x, 115.0) < mouth[1] + 0.5, f"the cutting of the other tunnel stays free at {x}"


@pytest.mark.parametrize("bus", [False, True])
def test_an_underpass_is_lowered_where_a_bus_runs_and_the_footway_beside_it_follows(osm, tmp_path, embankment_dem, bus):
    """What the tile build hands on: the room a residential road needs (only with a bus route) and the level of
    the footway tunnel's ends beside it."""
    make_town(osm)
    for k, (dy, tags) in enumerate(((-100, {"highway": "residential"}), (-107, {"highway": "footway"}))):
        n = 600 + 10 * k
        for i, dx in enumerate((0, 140, 160, 300)):
            osm.node(n + i, dx, dy)
        osm.way(n, [n, n + 1], **tags)
        osm.way(n + 1, [n + 1, n + 2], tunnel="yes", layer="-1", **tags)
        osm.way(n + 2, [n + 2, n + 3], **tags)
    if bus:
        osm.relation(501, [("w", w, "") for w in (600, 601, 602)], type="route", route="bus", ref="98",
                     name="Bus 98", operator="Test Linien")
    said = []
    out = tmp_path / "region"
    build_town_region(osm.write(tmp_path / "scene.osm.pbf"), embankment_dem, out, samples=257, progress=said.append)
    view = RegionView(out)

    def level(mesh, z):
        """Surface in the middle of the tunnel, over the ground in front of the embankment."""
        v = view.vertices(mesh)
        v = v[(np.abs(v[:, 2] - z) < 2.5) & (np.abs(v[:, 0] - 150.0) < 8.0)]
        return float(v[:, 1].min()) - view.height(110.0, z)
    road, footway = level("roads", 100.0), level("sidewalks", 107.0)
    assert any("1 underpasses lowered" in m for m in said) == bus
    if bus:
        assert road <= 3.3 - st.UNDERPASS_ROOM - st.TUBE_SHELL + 0.05 and footway < 0.0
    else:
        assert road > -0.5 and footway > 1.0


def test_ground_pilot_leaves_bridges_and_tunnels_to_structures(osm, tmp_path, hill_dem):
    import json

    import trimesh

    from conftest import read_terrain
    from omniabus_importer import ground_mesh as gm
    from omniabus_importer.osm_routes import find_routes
    from omniabus_importer.tile_build import region_tiles_for_routes
    pbf = _scene(osm).write(tmp_path / "scene.osm.pbf")
    out = tmp_path / "region"
    tiles = region_tiles_for_routes(find_routes(pbf, "99"), 16, 1)
    log: list[str] = []
    build_town_region(pbf, hill_dem, out, ground_tiles=tiles, ground_preview=True, progress=log.append)
    man = json.loads((out / "manifest.json").read_text())
    # The reference mesh of every pilot tile is closed.
    import ast
    stats = [ast.literal_eval(m.split(": ground ", 1)[1]) for m in log if ": ground {" in m]
    assert len(stats) == len(tiles)
    assert all(g["cracks"] == g["nonmanifold_edges"] == g["unmatched_vertices"] == 0 for g in stats)
    worst, holes, elevated = 0.0, 0, 0
    for key in man["tiles"]:
        meta = read_meta(out, key)
        part = gm.GroundPart.decode(read_part(out, key, "ground.bin"))
        h = read_terrain(out, key, meta) + 3.0  # the preview sank the heightfield by 3 m
        for f in part.faces:
            holes += gm.CLASSES[f.cls] == "hole"
            if gm.CLASSES[f.cls] not in gm.DECIDED:
                continue
            for r, hh in zip(f.rings, f.heights):
                for (x, z), y in zip(part.xz[r] * gm.QUANT, hh * gm.QUANT):
                    d = abs(y - bilinear_inside(h, meta["terrain"], x, z))
                    if d > worst:
                        worst, at = d, (key, x, z, y)
        names = trimesh.load(trimesh.util.wrap_as_stream(read_part(out, key, "meshes.glb")), file_type="glb").geometry
        elevated += sum(n.startswith("roads_elevated_") for n in names)
        # Every road face of the tile is either ground (replaced by the ground mesh) or elevated.
        assert not any(n.startswith("roads_") and n.split("_")[1] not in ("elevated", "ground") for n in names)
    assert worst < 1.5, ("a bridge deck or tunnel road leaked into the ground", at)
    # The main road over the culvert (the stream at x = 40 is carved under it) stays ground: no
    # hole and no gap under the lanes.
    from shapely.geometry import Point
    from omniabus_importer.grid import TileId
    lon, lat = LON0 + 40 / 74_100.0, LAT0
    for dz in (-2.0, 0.0, 2.0):
        found = []
        for key in man["tiles"]:
            t = TileId.parse(key)
            p = t.frame().to_godot(lon, lat + dz / 111_200.0, 350.0)
            part = gm.GroundPart.decode(read_part(out, key, "ground.bin"))
            found += [gm.CLASSES[f.cls] for f in part.faces if part.polygon(f).buffer(0.005).contains(Point(p[0], p[2]))]
        assert found == ["road"], (dz, found)
    assert holes > 0, "the tunnel portals are holes of the ground"
    assert elevated > 0, "the preview keeps the bridge surfaces"


def bilinear_inside(h, grid, x, z):
    from conftest import bilinear
    n = (h.shape[0] - 1) * grid["spacing"]
    return bilinear(h, grid, min(max(x, grid["min_x"]), grid["min_x"] + n), min(max(z, grid["min_z"]), grid["min_z"] + n))


def test_a_covered_motorway_gets_box_tubes_buried_under_the_ground(osm, tmp_path, flat_dem):
    """Einhausung Niedernhart: both carriageways of a motorway tagged covered=yes (at ground level)
    get a box tube each, with portals and holes at their ends, and the ground over them is filled up
    above their roofs (grass on top)."""
    make_town(osm)
    for nid, dx in ((300, -280), (301, -120), (302, 120), (303, 280)):
        osm.node(nid, dx, -240)
        osm.node(nid + 10, -dx, -262)
    for wid, a, b, covered in ((300, 300, 301, False), (301, 301, 302, True), (302, 302, 303, False)):
        tags = {"highway": "motorway", "oneway": "yes", "lanes": "2", "ref": "A7"}
        if covered:
            tags.update(covered="yes", name="Einhausung")
        osm.way(wid, [a, b], **tags)
        osm.way(wid + 10, [a + 10, b + 10], **tags)
    pbf = osm.write(tmp_path / "scene.osm.pbf")
    out = tmp_path / "region"
    build_town_region(pbf, flat_dem, out, samples=129)
    view, decks, tunnels, holes = _structures(out)
    boxes = [t for t in tunnels if t["osm_id"] in (301, 311)]
    assert {t["osm_id"] for t in boxes} == {301, 311}, "one tube per carriageway"
    assert all(t["shape"] == st.BOX and t["carries"] == st.ROAD for t in boxes)
    ends = [p for t in boxes for p, flag in ((t["view"][0], st.START_OPEN), (t["view"][-1], st.END_OPEN))
            if not t["flags"] & flag]
    assert sorted(round(float(p[0]) / 10) * 10 for p in ends) == [-120, -120, 120, 120], "portals at the OSM ends"
    assert len(holes) >= 4
    for t in boxes:
        for p in t["view"]:
            if abs(p[0]) < 100.0:  # away from the portals
                assert view.height(p[0], p[2]) >= p[1] + t["height"] + 1.0, "the ground covers the roof"
    # The carriageway in the box is drawn at its level (not on the raised ground) and stays at ground level.
    assert {301, 311} <= set(view.roads())
    ground_road = view.height(-200.0, -240.0)
    assert boxes[0]["view"][:, 1].min() == pytest.approx(ground_road, abs=1.5)


def test_a_ramp_leaving_inside_a_cover_keeps_the_ground_over_its_junction(osm, tmp_path, flat_dem):
    """A covered carriageway with a covered ramp leaving it inside the box: the junction of the two
    is not ground (it is drawn at its level, like the roads), so the cover fill over it stays."""
    make_town(osm)
    osm.node(300, -280, -240)
    osm.node(301, -120, -240)
    osm.node(305, 0, -240)
    osm.node(302, 120, -240)
    osm.node(303, 280, -240)
    osm.node(306, 110, -226)
    osm.node(307, 260, -200)
    motorway = {"highway": "motorway", "oneway": "yes", "lanes": "2"}
    osm.way(300, [300, 301], **motorway)
    osm.way(301, [301, 305], covered="yes", **motorway)
    osm.way(304, [305, 302], covered="yes", **motorway)
    osm.way(302, [302, 303], **motorway)
    osm.way(320, [305, 306], highway="motorway_link", oneway="yes", covered="yes")
    osm.way(321, [306, 307], highway="motorway_link", oneway="yes")
    pbf = osm.write(tmp_path / "scene.osm.pbf")
    out = tmp_path / "region"
    build_town_region(pbf, flat_dem, out, samples=129)
    view, _, tunnels, _ = _structures(out)
    boxes = [t for t in tunnels if t["osm_id"] in (301, 304, 320)]
    assert boxes
    floor = min(float(t["view"][:, 1].min()) for t in boxes)
    for x in (-5.0, 0.0, 5.0, 10.0):
        assert view.height(x, 240.0) >= floor + st.TUBE_HEIGHT[st.ROAD], "the ground over the junction is filled"


def test_a_covered_road_split_into_two_ways_keeps_the_ground_over_their_join(osm, tmp_path, flat_dem):
    """Two covered ways continuing into each other: no ground disc (junction cap) at their join
    pulls the terrain down into the box."""
    make_town(osm)
    for nid, dx in ((300, -280), (301, -120), (305, 0), (302, 120), (303, 280)):
        osm.node(nid, dx, -240)
    motorway = {"highway": "motorway", "oneway": "yes", "lanes": "2"}
    osm.way(300, [300, 301], **motorway)
    osm.way(301, [301, 305], covered="yes", **motorway)
    osm.way(304, [305, 302], covered="yes", **motorway)
    osm.way(302, [302, 303], **motorway)
    pbf = osm.write(tmp_path / "scene.osm.pbf")
    out = tmp_path / "region"
    build_town_region(pbf, flat_dem, out, samples=129)
    view, _, tunnels, _ = _structures(out)
    floor = min(float(t["view"][:, 1].min()) for t in tunnels if t["osm_id"] in (301, 304))
    for x in (-3.0, 0.0, 3.0):
        assert view.height(x, 240.0) >= floor + st.TUBE_HEIGHT[st.ROAD]


def test_a_short_covered_stretch_is_an_ordinary_ground_road(osm, tmp_path, flat_dem):
    """covered=yes for 30 m on a main road (under a skywalk): no box, no fill, a ground road like
    its neighbours (carved, its surface on the ground)."""
    make_town(osm)
    for nid, dx in ((300, -120), (301, -15), (302, 15), (303, 120)):
        osm.node(nid, dx, -240)
    osm.way(300, [300, 301], highway="primary")
    osm.way(301, [301, 302], highway="primary", covered="yes")
    osm.way(302, [302, 303], highway="primary")
    osm.node(310, 0, -300)
    osm.node(311, 0, -180)
    osm.way(310, [310, 311], highway="residential")  # crosses over it, not joined (no box to climb onto)
    pbf = osm.write(tmp_path / "scene.osm.pbf")
    out = tmp_path / "region"
    build_town_region(pbf, flat_dem, out, samples=129)
    view, _, tunnels, holes = _structures(out)
    assert not [t for t in tunnels if t["osm_id"] == 301]
    rv = view.vertices("roads")
    near = rv[(np.abs(rv[:, 0]) < 6.0) & (np.abs(rv[:, 2] - 240.0) < 6.0)]
    assert len(near) and near[:, 1].max() < view.height(-60.0, 240.0) + 1.0, "the crossing street is not lifted"
    assert 301 in view.roads()
    ground = view.height(0.0, 240.0)
    assert ground == pytest.approx(view.height(-60.0, 240.0), abs=0.6)  # no cover mound


def test_a_tram_tunnel_has_its_portal_at_the_surface_track_and_stays_buried_at_an_underground_end(
        osm, tmp_path, hill_dem):
    """daylight wiring: a tram tunnel joined by a surface track at its west end and by indoor steps
    mapped at level=-1 (no tunnel tag) at its east end. Only the west end is a portal; the east end
    stays under the ground (no portal there), and the level=-1 steps are not drawn."""
    make_town(osm)
    for nid, dx in ((400, -330), (401, -170), (402, 150), (403, 175)):
        osm.node(nid, dx, 200)
    osm.way(400, [400, 401], railway="tram")
    osm.way(401, [401, 402], railway="tram", tunnel="yes", layer="-1")
    osm.way(402, [402, 403], highway="steps", level="-1")
    pbf = osm.write(tmp_path / "scene.osm.pbf")
    out = tmp_path / "region"
    build_town_region(pbf, hill_dem, out, samples=129)
    view, decks, tunnels, holes = _structures(out)
    tram = [t for t in tunnels if t["osm_id"] == 401]
    assert tram and all(t["carries"] == st.RAIL for t in tram)
    portals = [p for t in tram for p, flag in ((t["view"][0], st.START_OPEN), (t["view"][-1], st.END_OPEN))
               if not t["flags"] & flag]
    assert portals and all(float(p[0]) < 0.0 for p in portals), "a portal only at the surface track (west)"
    east = max((p for t in tram for p in t["view"]), key=lambda p: float(p[0]))
    assert view.height(east[0], east[2]) >= east[1] + st.TRAM_TUBE_HEIGHT, "the east end stays buried"
    assert 402 not in set(view.roads())


def test_a_road_runs_level_under_the_tracks_of_a_solid_embankment(osm, tmp_path, flat_dem):
    import rasterio
    with rasterio.open(flat_dem, "r+") as ds:  # a railway embankment 6 m high across the main road, no opening
        h = ds.read(1)
        x = (ds.transform.c + (np.arange(ds.width) + 0.5) * ds.transform.a - LON0) * 74_100.0
        ds.write((h + np.interp(np.abs(x - 80.0), [30.0, 38.0], [6.0, 0.0])).astype(np.float32), 1)
    make_town(osm)
    for k, dx in enumerate(range(52, 110, 5)):
        for j, dy in enumerate((-300, -12, 0, 12, 300)):
            osm.node(1000 + 10 * k + j, dx, dy)
        n = [1000 + 10 * k + j for j in range(5)]
        osm.way(1000 + 10 * k, n[:2], railway="rail")
        osm.way(1001 + 10 * k, n[1:3], railway="rail", bridge="yes", layer="1")
        osm.way(1002 + 10 * k, n[2:4], railway="rail", bridge="yes", layer="1")
        osm.way(1003 + 10 * k, n[3:], railway="rail")
    out = tmp_path / "r"
    build_town_region(osm.write(tmp_path / "t.osm.pbf"), flat_dem, out, samples=129)
    v = RegionView(out).triangles("roads").reshape(-1, 3)
    road = v[(np.abs(v[:, 2]) < 6.0) & (np.abs(v[:, 0] - 80) < 60)]
    assert np.ptp(road[:, 1]) < 1.0, "it does not climb to the tracks"
