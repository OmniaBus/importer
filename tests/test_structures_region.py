"""Bridges and tunnels in a built region: a road bridge over the side road and a stream, a rail
bridge, a culvert under the main road and a road tunnel through a hill (synthetic data)."""

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from omniabus_importer import structures as st
from conftest import LAT0, LON0, RegionView, build_town_region, make_town, read_meta, read_part


@pytest.fixture
def hill_dem(tmp_path) -> str:
    """The gentle slope of the town DEM plus a 30 m hill around (0, 200) m (town metres)."""
    path = tmp_path / "hill.tif"
    n, px = 400, 0.0001
    x0, y1 = LON0 - 0.02, LAT0 + 0.02
    lon = x0 + (np.arange(n) + 0.5) * px
    lat = y1 - (np.arange(n) + 0.5) * px
    dx = (lon[None, :] - LON0) * 74_100.0
    dy = (lat[:, None] - LAT0) * 111_200.0
    data = 300.0 + np.arange(n, dtype=np.float32)[None, :] * 0.01 + 30.0 * np.exp(-((dx / 90.0) ** 2 + ((dy - 200.0) / 60.0) ** 2))
    with rasterio.open(path, "w", driver="GTiff", width=n, height=n, count=1, dtype="float32", crs="EPSG:4326",
                       transform=from_origin(x0, y1, px, px), nodata=-9999.0) as ds:
        ds.write(data.astype(np.float32), 1)
    return str(path)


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
                    worst = max(worst, abs(y - bilinear_inside(h, meta["terrain"], x, z)))
        names = trimesh.load(trimesh.util.wrap_as_stream(read_part(out, key, "meshes.glb")), file_type="glb").geometry
        elevated += sum(n.startswith("roads_elevated_") for n in names)
        # Every road face of the tile is either ground (replaced by the ground mesh) or elevated.
        assert not any(n.startswith("roads_") and n.split("_")[1] not in ("elevated", "ground") for n in names)
    assert worst < 1.5, "a bridge deck or tunnel road leaked into the ground"
    assert holes > 0, "the tunnel portals are holes of the ground"
    assert elevated > 0, "the preview keeps the bridge surfaces"


def bilinear_inside(h, grid, x, z):
    from conftest import bilinear
    n = (h.shape[0] - 1) * grid["spacing"]
    return bilinear(h, grid, min(max(x, grid["min_x"]), grid["min_x"] + n), min(max(z, grid["min_z"]), grid["min_z"] + n))
