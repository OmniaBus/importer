"""Characterisation of the tile 0.7 output (omniabus/docs/formats/tile-v0.md, contract tile-0.7),
built from synthetic data: layout, manifest, frames, seams between tiles, determinism."""

import hashlib
import json
import struct

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from omniabus_importer.elevation import ElevationModel
from omniabus_importer.geo import EnuFrame, geodetic_to_ecef
from omniabus_importer.grid import TileId, godot_transform, tile_xy
from omniabus_importer.osm_routes import find_routes
from omniabus_importer.tile_build import (FORMAT_VERSION, LAMP_RECORD, MIN_MESHER, ROAD_LIFT, DemCoverageError,
                                          RegionConfig, build_region, region_tiles_for_routes)
from omniabus_importer.vegetation import GROUND_PALETTE
from conftest import (LAT0, LON0, OsmBuilder, RegionView, bilinear, build_town_region, make_town, read_groundcover,
                      read_meta, read_part, read_terrain)

PARTS = ["groundcover.bin", "lamps.bin", "meshes.glb", "terrain.bin", "tile.json", "trees.bin"]
OPTIONAL_PARTS = {"objects.bin": 1, "water.bin": 1}  # optional part -> part_version (contract tile-parts)


def _parts(manifest, key):
    """Required parts plus the optional ones this tile lists."""
    return sorted(PARTS + [p for p in OPTIONAL_PARTS if p in manifest["tiles"][key]["parts"]])
GEOID = 48.0
ZOOM = 17  # ~200 m tiles: the 600 m fixture line crosses several of them


def _dem(path, shift_lon: float = 0.0, data=None) -> str:
    """Gently sloping DEM (EPSG:4326, ~7 x 11 m pixels) around the fixture town; rises 1 cm per pixel to the east."""
    if data is None:
        data = 300.0 + np.tile(np.arange(400, dtype=np.float32) * 0.01, (400, 1))
    with rasterio.open(path, "w", driver="GTiff", width=data.shape[1], height=data.shape[0], count=1, dtype="float32",
                       crs="EPSG:4326", transform=from_origin(LON0 - 0.02 + shift_lon, LAT0 + 0.02, 0.0001, 0.0001),
                       nodata=-9999.0) as ds:
        ds.write(data, 1)
    return str(path)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    d = tmp_path_factory.mktemp("region")
    # Module-scoped, so it cannot use the function-scoped fixtures from conftest.
    pbf = make_town(OsmBuilder()).write(d / "town.osm.pbf")
    dem = _dem(d / "dem.tif")
    routes = find_routes(pbf, "99")
    # The classic parts (ground.bin and what it changes: test_ground_mesh).
    cfg = RegionConfig("town", pbf, dem, region_tiles_for_routes(routes, ZOOM, 0), geoid=GEOID, name="Testville",
                       ground=False)
    out = d / "out"
    msgs = []
    stats = build_region(cfg, routes, str(out), progress=msgs.append)
    manifest = json.loads((out / "manifest.json").read_text())
    return out, manifest, stats, msgs, (pbf, dem, cfg, routes)


def test_directory_layout(built):
    out, manifest, *_ = built
    keys = list(manifest["tiles"])
    assert sorted(p.name for p in out.iterdir()) == ["17", "manifest.json"]
    files = sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file())
    assert files == sorted(["manifest.json"] + [f"{k}/{p}.zst" for k in keys for p in _parts(manifest, k)])
    assert any("objects.bin" in manifest["tiles"][k]["parts"] for k in keys)


def test_region_tiles_cover_the_line(built):
    _, manifest, _, _, (_, _, cfg, routes) = built
    keys = list(manifest["tiles"])
    assert keys == [str(t) for t in sorted(cfg.tiles)] and len(keys) >= 3
    xs = {int(k.split("/")[1]) for k in keys}
    ys = {int(k.split("/")[2]) for k in keys}
    assert len(ys) == 1 and len(xs) == len(keys)  # the east-west line: one row of tiles
    lons, lats = zip(*routes[0].points)
    tx, ty = tile_xy(lons, lats, ZOOM)
    assert set(tx.tolist()) <= xs and set(ty.tolist()) <= ys


def test_manifest_top_level(built):
    _, m, *_ = built
    assert m["format"] == "omniabus-tile-manifest"
    assert m["format_version"] == FORMAT_VERSION == "0.9"
    assert (m["id"], m["name"]) == ("town", "Testville")
    assert m["importer"]["name"] == "omniabus-importer" and m["importer"]["version"]
    assert m["grid"] == {"scheme": "web-mercator-xyz", "z": ZOOM}
    assert m["frame"] == "enu-v1"
    assert any("OpenStreetMap" in a for a in m["attribution"]) and any("BEV" in a for a in m["attribution"])
    src = {s["id"]: s for s in m["sources"]}
    assert src["osm"]["file"] == "town.osm.pbf" and len(src["osm"]["sha256"]) == 64 and src["osm"]["license"] == "ODbL-1.0"
    assert src["osm"]["timestamp"] is None  # the synthetic extract has no replication timestamp
    assert src["dem"]["file"] == "dem.tif" and len(src["dem"]["sha256"]) == 64
    assert src["geoid"] == {"id": "geoid", "constant": GEOID}


def test_manifest_parts_match_files(built):
    out, m, *_ = built
    for key, entry in m["tiles"].items():
        assert entry["format_version"] == "0.9" and entry["min_mesher"] == MIN_MESHER == 1
        assert sorted(entry["parts"]) == _parts(m, key)
        for part, p in entry["parts"].items():
            assert p.get("part_version") == OPTIONAL_PARTS.get(part)
            blob = (out / key / f"{part}.zst").read_bytes()
            assert p["file"] == f"{part}.zst"
            assert p["sha256"] == hashlib.sha256(blob).hexdigest()
            assert p["size"] == len(blob)
            assert p["raw_size"] == len(read_part(out, key, part))
        t = TileId.parse(key)
        assert entry["bounds_lonlat"] == pytest.approx(list(t.bounds()), abs=1e-12)
        assert (entry["origin"]["lon"], entry["origin"]["lat"]) == pytest.approx(t.centre(), abs=1e-12)
        assert entry["dem_covered_fraction"] == 1.0


def test_tile_json_frame_and_bounds(built):
    out, m, *_ = built
    for key in m["tiles"]:
        meta = read_meta(out, key)
        assert meta["format"] == "omniabus-tile" and meta["format_version"] == "0.9"
        assert meta["id"] == key and meta["name"] == "Testville" and meta["frame"] == "enu-v1"
        t = TileId.parse(key)
        o = meta["origin"]
        assert (o["lon"], o["lat"], o["h"]) == pytest.approx((*t.centre(), 0.0), abs=1e-12)
        assert o["ecef"] == pytest.approx(list(geodetic_to_ecef(o["lon"], o["lat"], 0.0)), abs=1e-6)
        # Corners: ENU of the geodetic corners NW, NE, SE, SW (x = east, z = -north).
        f = EnuFrame(o["lon"], o["lat"])
        for (lon, lat), (x, z) in zip(t.corners(), meta["corners"]):
            e, n, _ = f.to_enu(lon, lat)
            assert (x, z) == pytest.approx((e, -n), abs=1e-3)
        (nw, ne, se, sw) = meta["corners"]
        assert nw[0] < ne[0] and nw[1] < sw[1]  # west is -x, north is -z
        # Bounds enclose the whole tile: corners and the (bulging) edges between them, tightly.
        b = meta["bounds"]
        w, s_, e_, n_ = t.bounds()
        edge = np.array([(lon, lat) for lon in np.linspace(w, e_, 101) for lat in (s_, n_)] +
                        [(lon, lat) for lat in np.linspace(s_, n_, 101) for lon in (w, e_)])
        ex, en, _ = f.to_enu(edge[:, 0], edge[:, 1]).T
        assert b["min_x"] <= ex.min() + 1e-6 and b["max_x"] >= ex.max() - 1e-6
        assert b["min_z"] <= (-en).min() + 1e-6 and b["max_z"] >= (-en).max() - 1e-6
        assert (b["min_x"], b["max_x"], b["min_z"], b["max_z"]) == pytest.approx(
            (ex.min(), ex.max(), (-en).min(), (-en).max()), abs=2e-3)
        for k in ("file", "sha256"):
            assert k not in meta["terrain"] and k not in meta["groundcover"]
        assert "spawn" not in meta


def test_heightfield_grid(built):
    out, m, *_ = built
    for key in m["tiles"]:
        meta = read_meta(out, key)
        t = meta["terrain"]
        assert t["encoding"] == "int16-le-pred2d" and t["width"] == t["depth"] == 1025
        e = max(abs(v) for c in meta["corners"] for v in c)
        assert t["spacing"] == pytest.approx(np.ceil(e / 511 * 1e4) / 1e4, abs=1e-12)
        assert t["min_x"] == t["min_z"] == pytest.approx(-512 * t["spacing"])
        assert 511 * t["spacing"] >= e  # >= one sample of overlap beyond the tile on every side
        assert t["step"] == 0.01 and t["offset"] == pytest.approx(round(t["offset"] / 0.01) * 0.01, abs=1e-9)
        assert len(read_part(out, key, "terrain.bin")) == 1025 * 1025 * 2


def test_heights_are_ellipsoidal_with_curvature(built):
    """Terrain y = DEM height + geoid undulation, minus the Earth-curvature drop away from the origin."""
    out, m, _, _, (_, dem, *_) = built
    view = RegionView(out)
    model = ElevationModel(dem)
    try:
        # Town points 40+ m north of the main road (z = 0), away from the side road and the house: no carving.
        for tx, tz in ((-250.0, -45.0), (-200.0, -40.0), (120.0, -45.0), (250.0, -40.0)):
            key = view.owner(tx, tz)
            meta = view.metas[key]
            t = meta["terrain"]
            f = EnuFrame(meta["origin"]["lon"], meta["origin"]["lat"])
            lon, lat, _ = view.frame.godot_to_geodetic(np.array([tx, 0.0, tz]))
            x, _, z = f.to_godot(lon, lat)
            c, r = int(round((x - t["min_x"]) / t["spacing"])), int(round((z - t["min_z"]) / t["spacing"]))
            sx, sz = t["min_x"] + c * t["spacing"], t["min_z"] + r * t["spacing"]
            h = read_terrain(out, key, meta)[r, c]
            # Where the tile's vertical through (sx, sz) meets the ground: ellipsoidal height of the
            # geodetic point, lowered by the curvature drop (x^2 + z^2) / 2R of the tangent plane.
            lon, lat, _ = f.godot_to_geodetic(np.array([sx, h, sz]))
            expected = float(model.sample(lon, lat)[0]) + GEOID - (sx * sx + sz * sz) / (2 * 6_378_137.0)
            assert h == pytest.approx(expected, abs=0.006), (tx, tz)
            assert abs(h - (300 + GEOID)) < 5
    finally:
        model.close()


def test_neighbours_agree_in_the_overlap(built):
    """Samples of one tile that lie in its neighbour's grid match the neighbour's heights."""
    out, m, *_ = built
    keys = list(m["tiles"])
    for a, b in zip(keys, keys[1:]):
        ma, mb = read_meta(out, a), read_meta(out, b)
        ha, hb = read_terrain(out, a, ma), read_terrain(out, b, mb)
        ab = godot_transform(TileId.parse(a).frame(), TileId.parse(b).frame())
        ta = ma["terrain"]
        s = ta["spacing"]
        # Samples of A beyond its eastern edge that fall into B's grid, every 10th row.
        checked = 0
        for c in range(1015, 1025):
            for r in range(5, 1020, 10):
                p = np.array([ta["min_x"] + c * s, ha[r, c], ta["min_z"] + r * s])
                q = ab[:3, :3] @ p + ab[:3, 3]
                if q[0] < mb["terrain"]["min_x"]:
                    continue
                checked += 1
                assert bilinear(hb, mb["terrain"], q[0], q[2]) == pytest.approx(q[1], abs=0.02)
        assert checked >= 100


def _owned(key, meta, pts):
    lon, lat, _ = EnuFrame(meta["origin"]["lon"], meta["origin"]["lat"]).godot_to_geodetic(np.asarray(pts, float))
    tx, ty = tile_xy(lon, lat, ZOOM)
    t = TileId.parse(key)
    return (tx == t.x) & (ty == t.y)


def test_objects_are_owned_by_their_tile_and_stand_on_its_terrain(built):
    out, m, *_ = built
    for key in m["tiles"]:
        meta = read_meta(out, key)
        h = read_terrain(out, key, meta)
        trees = np.frombuffer(read_part(out, key, "trees.bin"), "<f4").reshape(-1, 5)
        assert len(trees) == meta["trees"]["count"]
        if len(trees):
            assert _owned(key, meta, trees[:, :3]).all()
        for x, y, z, *_ in trees:
            assert y == pytest.approx(bilinear(h, meta["terrain"], x, z), abs=2e-3)
        for st in meta["stops"]:
            x, y, z = st["position"]
            assert _owned(key, meta, [st["position"]]).all()
            assert y == pytest.approx(bilinear(h, meta["terrain"], x, z) + ROAD_LIFT, abs=0.0051)
        lamps = np.frombuffer(read_part(out, key, "lamps.bin"), "<f4").reshape(-1, LAMP_RECORD)
        assert len(lamps) == meta["lamps"]["count"] and meta["lamps"]["record_floats"] == LAMP_RECORD == 13
        assert set(lamps[:, 4]) <= {0.0, 1.0}
        for rec in lamps[lamps[:, 4] == 0]:
            foot_x, foot_y, foot_z = rec[5:8]
            assert foot_y == pytest.approx(bilinear(h, meta["terrain"], foot_x, foot_z) + ROAD_LIFT, abs=2e-3)
            assert _owned(key, meta, [rec[5:8]]).all()
            # The arm (head - foot) points along the heading: (-sin, -cos) in x, z.
            d = rec[0:3:2] - rec[5:8:2]
            assert np.arctan2(-d[0], -d[1]) == pytest.approx(rec[3], abs=1e-3)


def test_mesh_triangles_are_owned_by_centroid(built):
    import trimesh
    out, m, *_ = built
    view = RegionView(out)
    for key in m["tiles"]:
        sc = view.scene(key)
        meta = view.metas[key]
        for node in sc.graph.nodes_geometry:
            tf, geom = sc.graph[node]
            g = sc.geometry[geom]
            centres = trimesh.transform_points(g.vertices, tf)[g.faces].mean(axis=1)
            assert _owned(key, meta, centres).all(), node


def test_no_duplicates_or_gaps_across_tiles(built, tmp_path):
    """The same roads cut into many z16 tiles or held by one z14 tile: the same triangles, once each."""
    _, _, _, _, (pbf, dem, _, routes) = built
    many, one = tmp_path / "many", tmp_path / "one"
    build_town_region(pbf, dem, many, zoom=16, buffer=1, samples=33)
    build_town_region(pbf, dem, one, zoom=14, buffer=0, samples=65)
    a, b = RegionView(many), RegionView(one)
    assert len(a.metas) >= 9 and len(b.metas) == 1
    for prefix in ("roads_", "sidewalks_", "kerbs_", "markings_", "buildings_"):
        assert a.faces(prefix) == b.faces(prefix) > 0, prefix
        ca, cb = a.triangles(prefix).mean(axis=1), b.triangles(prefix).mean(axis=1)
        # Same triangles (road surfaces do not depend on the cut; buildings stand on each
        # tile's terrain, which agrees to quantisation): match every centroid one to one.
        from scipy.spatial import cKDTree
        dist, idx = cKDTree(cb).query(ca)
        assert dist.max() < 0.03 and len(set(idx.tolist())) == len(ca), prefix


def test_routes_are_split_into_pieces_with_shared_vertices(built):
    out, m, *_ = built
    view = RegionView(out)
    (line,) = m["lines"]
    assert line["osm_relation"] == 500 and line["ref"] == "99" and line["name"] == "Bus 99: Alpha => Beta"
    assert line["stops"] == [20, 21]
    assert len(line["tiles"]) >= 3 and [p["tile"] for p in line["pieces"]] == line["tiles"]
    pieces, served = [], []
    for ref in line["pieces"]:
        key = ref["tile"]
        (p,) = [r for r in view.metas[key]["routes"] if r["osm_relation"] == 500 and r["seq"] == ref["seq"]]
        assert set(p) - {"stops"} == {"osm_relation", "ref", "name", "seq", "points", "lane_offsets"}
        assert p.get("stops") != []  # left out when the piece has no stop
        served += p.get("stops", [])
        assert len(p["points"]) == len(p["lane_offsets"]) >= 2
        pieces.append(view._move(key, p["points"]))
    assert served == [[20, 0, "right"], [21, 0, "right"]]  # each stop on one piece, no platforms here
    for a, b in zip(pieces, pieces[1:]):
        assert a[-1] == pytest.approx(b[0], abs=2e-3)  # the same split vertex, in both frames
    pts = np.vstack([pieces[0]] + [p[1:] for p in pieces[1:]])
    xs = pts[:, 0]
    assert (np.diff(xs) > 0).all() and xs[-1] - xs[0] == pytest.approx(600, abs=10)  # east = +x
    assert np.abs(pts[:, 2]).max() < 1.0  # the line runs along z = 0 of the town frame
    stops = {s["osm_id"]: s for s in view.stops()}
    assert sorted(stops) == [20, 21] and [stops[k]["name"] for k in (20, 21)] == ["Alpha", "Beta"]
    assert {stops[k]["role"] for k in (20, 21)} == {"stop"}


def test_spawn_is_on_the_route_heading_east(built):
    out, m, *_ = built
    view = RegionView(out)
    spawn = m["spawn"]
    assert spawn["tile"] in m["tiles"] and len(spawn["position"]) == 3
    assert _owned(spawn["tile"], view.metas[spawn["tile"]], [spawn["position"]]).all()
    # East along the route: rotation about +y from -z (north) to +x is -90 degrees.
    assert spawn["heading_deg"] == pytest.approx(-90, abs=5)
    p = view._move(spawn["tile"], spawn["position"])[0]
    assert abs(p[0] - (-150)) < 10  # at stop Alpha


def test_roads_listed_where_they_cross(built):
    out, m, *_ = built
    view = RegionView(out)
    assert set(view.roads()) == {100, 101, 103}
    r100 = view.roads()[100]
    assert set(r100) == {"osm_id", "highway", "name", "width", "lanes", "oneway", "bridge"}
    assert sum(100 in {r["osm_id"] for r in meta["roads"]} for meta in view.metas.values()) >= 2


def test_groundcover_grid(built):
    out, m, *_ = built
    for key in m["tiles"]:
        meta = read_meta(out, key)
        g, t = meta["groundcover"], meta["terrain"]
        assert g["spacing"] == 4.0 and (g["min_x"], g["min_z"]) == (t["min_x"], t["min_z"])
        assert g["width"] == g["depth"] == int(np.ceil(round(1024 * t["spacing"] / 4.0, 6))) + 1
        assert g["palette"] == list(GROUND_PALETTE) and g["palette"][0] == "default"
        assert (read_groundcover(out, key, meta) == 0).all()  # the base town maps no land use


def test_glb_nodes(built):
    out, m, *_ = built
    view = RegionView(out)
    names = [n for k in m["tiles"] for n in view.scene(k).graph.nodes_geometry]
    for prefix in ("roads_", "sidewalks_", "kerbs_", "markings_", "buildings_"):
        assert any(n.startswith(prefix) for n in names), prefix
    assert not any(n.startswith("terrain") for n in names)
    # Building chunk nodes are lifted to a reference height: facade data in UV stays in range.
    for k in m["tiles"]:
        sc = view.scene(k)
        for node in sc.graph.nodes_geometry:
            if node.startswith("buildings_"):
                tf, geom = sc.graph[node]
                assert tf[1, 3] > 300  # ellipsoidal heights
                uv = sc.geometry[geom].visual.uv
                ground = uv[:, 0] % 1000 - 500
                assert (np.abs(ground) < 5).all()


def test_empty_tile_has_a_valid_empty_glb(built, tmp_path):
    _, _, _, _, (pbf, dem, _, routes) = built
    out = tmp_path / "empty"
    far = TileId(ZOOM, *(int(v) for v in tile_xy(LON0 + 0.01, LAT0 + 0.01, ZOOM)))
    tiles = region_tiles_for_routes(routes, ZOOM, 0) + [far]
    build_region(RegionConfig("e", pbf, dem, tiles, geoid=GEOID, samples=33), routes, str(out))
    glb = read_part(out, str(far), "meshes.glb")
    magic, version, length = struct.unpack("<4sII", glb[:12])
    assert (magic, version, length) == (b"glTF", 2, len(glb))
    doc = json.loads(glb[20:].decode())
    assert doc["scenes"] == [{"nodes": []}]
    assert read_part(out, str(far), "lamps.bin") == b"" and read_part(out, str(far), "trees.bin") == b""


def test_output_is_deterministic(built, tmp_path):
    out, _, _, _, (pbf, dem, cfg, routes) = built
    again = tmp_path / "again"
    build_region(cfg, routes, str(again))
    files = sorted(p.relative_to(out) for p in out.rglob("*") if p.is_file())
    assert files == sorted(p.relative_to(again) for p in again.rglob("*") if p.is_file())
    for f in files:
        assert (out / f).read_bytes() == (again / f).read_bytes(), f


def test_stats_and_progress(built):
    _, m, stats, msgs, _ = built
    assert stats["tiles"] == len(m["tiles"]) and stats["roads"] == 3 and stats["stops"] == 2
    assert stats["buildings"] == 1 and stats["trees"] == 1 and stats["lamps"] >= 1 and stats["triangles"] > 0
    assert stats["bytes"] == sum(p["size"] for t in m["tiles"].values() for p in t["parts"].values())
    assert msgs[0].startswith("region:") and msgs[-1].startswith("tile ")


def test_geoid_raster(built, tmp_path):
    """A geoid raster gives the same heights as the equal constant and is listed as a source."""
    _, _, _, _, (pbf, dem, _, routes) = built
    geoid = str(tmp_path / "geoid.tif")
    with rasterio.open(geoid, "w", driver="GTiff", width=20, height=20, count=1, dtype="float32", crs="EPSG:4326",
                       transform=from_origin(LON0 - 1, LAT0 + 1, 0.1, 0.1)) as ds:
        ds.write(np.full((20, 20), GEOID, np.float32), 1)
    a, b = tmp_path / "a", tmp_path / "b"
    routes_short = find_routes(pbf, "99")
    full = region_tiles_for_routes(routes_short, ZOOM, 0)
    build_region(RegionConfig("g", pbf, dem, full, geoid=geoid, samples=33), routes, str(a))
    build_region(RegionConfig("g", pbf, dem, full, geoid=GEOID, samples=33), routes, str(b))
    ma = json.loads((a / "manifest.json").read_text())
    src = {s["id"]: s for s in ma["sources"]}
    assert src["geoid"]["file"] == "geoid.tif" and len(src["geoid"]["sha256"]) == 64
    assert any("Geoid" in s for s in ma["attribution"])
    for key in ma["tiles"]:
        ha = read_terrain(a, key, read_meta(a, key))
        hb = read_terrain(b, key, read_meta(b, key))
        assert np.abs(ha - hb).max() < 0.011


def test_geoid_outside_its_raster_is_rejected(built, tmp_path):
    _, _, _, _, (pbf, dem, _, routes) = built
    geoid = str(tmp_path / "geoid.tif")
    with rasterio.open(geoid, "w", driver="GTiff", width=2, height=2, count=1, dtype="float32", crs="EPSG:4326",
                       transform=from_origin(0.0, 1.0, 0.1, 0.1)) as ds:
        ds.write(np.full((2, 2), GEOID, np.float32), 1)
    with pytest.raises(DemCoverageError, match="geoid"):
        build_town_region(pbf, dem, tmp_path / "x", zoom=ZOOM, buffer=0, samples=33, geoid=geoid)


# ---- DEM coverage -------------------------------------------------------------------------------------------


def test_tile_partly_outside_dem_is_rejected_by_default(built, tmp_path):
    _, _, _, _, (pbf, dem, _, _) = built
    partial = _dem(tmp_path / "partial.tif", shift_lon=0.0145)
    with pytest.raises(DemCoverageError, match=r"tile 17/\d+/\d+: .*no data for part of the tile.*covers only [0-9.]+%"):
        build_town_region(pbf, partial, tmp_path / "p", zoom=ZOOM, buffer=0, samples=33)


def test_region_fully_outside_dem_is_always_rejected(built, tmp_path):
    _, _, _, _, (pbf, dem, _, _) = built
    far = _dem(tmp_path / "far.tif", shift_lon=1.0)
    with pytest.raises(DemCoverageError, match="no data"):
        build_town_region(pbf, far, tmp_path / "f", zoom=ZOOM, buffer=0, samples=33, min_dem_coverage=0.0)


def test_allow_partial_dem_fills_with_nearest_and_reports_fraction(built, tmp_path):
    _, _, _, _, (pbf, dem, _, _) = built
    partial = _dem(tmp_path / "partial.tif", shift_lon=0.0145)
    msgs = []
    out = tmp_path / "p"
    st = build_town_region(pbf, partial, out, zoom=ZOOM, buffer=0, samples=65, min_dem_coverage=0.0,
                           progress=msgs.append)
    frac = st["dem_uncovered_fraction"]
    assert 0.0 < frac <= 1.0
    m = json.loads((out / "manifest.json").read_text())
    worst = min(m["tiles"], key=lambda k: m["tiles"][k]["dem_covered_fraction"])
    assert m["tiles"][worst]["dem_covered_fraction"] == pytest.approx(1 - frac, abs=1e-6)
    assert any("warning" in s and worst in s and "outside the elevation model" in s for s in msgs)
    assert np.isfinite(read_terrain(out, worst, read_meta(out, worst))).all()


def test_min_dem_coverage_is_validated(built, tmp_path, capsys):
    from omniabus_importer.cli import main
    _, _, _, _, (pbf, dem, cfg, routes) = built
    for bad in (1.5, -0.1, float("nan")):
        with pytest.raises(ValueError, match="min_dem_coverage"):
            RegionConfig("x", pbf, dem, cfg.tiles, min_dem_coverage=bad)
    assert main(["build-region", "--pbf", pbf, "--dem", dem, "--geoid-constant", "0", "--ref", "99", "--id", "x",
                 "--out", str(tmp_path / "x"), "--min-dem-coverage", "2"]) == 2
    assert "within 0..1" in capsys.readouterr().err


def test_region_config_is_validated(built):
    _, _, _, _, (pbf, dem, cfg, _) = built
    with pytest.raises(ValueError, match="at least one tile"):
        RegionConfig("x", pbf, dem, [])
    with pytest.raises(ValueError, match="same zoom"):
        RegionConfig("x", pbf, dem, [TileId(14, 1, 1), TileId(15, 1, 1)])
    with pytest.raises(ValueError, match="odd"):
        RegionConfig("x", pbf, dem, cfg.tiles, samples=64)


def test_rejected_build_closes_the_dem(built, tmp_path, monkeypatch):
    from omniabus_importer import tile_build
    _, _, _, _, (pbf, dem, _, _) = built
    far = _dem(tmp_path / "far.tif", shift_lon=1.0)
    closed = []
    real = tile_build.ElevationModel.close
    monkeypatch.setattr(tile_build.ElevationModel, "close", lambda self: (closed.append(1), real(self))[1])
    with pytest.raises(DemCoverageError):
        build_town_region(pbf, far, tmp_path / "f", zoom=ZOOM, buffer=0, samples=33)
    assert closed
