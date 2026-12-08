"""Water (contract water, part water.bin): kinds, surface levels, carving, clipping at tile edges, sea."""

import json
import struct

import numpy as np
import pytest
import rasterio
import shapely
from rasterio.transform import from_origin
from shapely.geometry import Polygon

from omniabus_importer import water
from omniabus_importer.grid import TileId
from omniabus_importer.osm_routes import find_routes
from omniabus_importer.tile_build import FORMAT_VERSION, RegionConfig, RegionError, build_region, region_tiles_for_routes
from conftest import LAT0, LON0, OsmBuilder, RegionView, _lonlat, make_town, read_meta, read_part

ZOOM = 17  # ~200 m tiles: rows end at north 366 / 163 / -40 / -243 m of the fixture town
GEOID = 48.0
COAST = -150.0  # m north of the town: the sea lies south of it


# --- fixtures ---------------------------------------------------------------------------------


def make_water(b: OsmBuilder) -> OsmBuilder:
    """A river (multipolygon with an island) south of the main road flowing west, its centreline,
    a pond, and a stream from the north that crosses the main road in a culvert and runs into the river."""
    def ring(first_id, pts):
        ids = [b.node(first_id + k, x, y) for k, (x, y) in enumerate(pts)]
        return ids + ids[:1]

    b.way(1901, ring(1000, [(-800, -60), (-200, -62), (600, -60), (600, -110), (-200, -108), (-800, -110)]))
    b.way(1902, ring(1010, [(-20, -95), (20, -95), (20, -104), (-20, -104)]))
    b.relation(1900, [("w", 1901, "outer"), ("w", 1902, "inner")], type="multipolygon", natural="water",
               water="river", name="Testfluss")
    b.way(1903, [b.node(1020, 600, -80), b.node(1021, 0, -80), b.node(1022, -800, -80)], waterway="river",
          name="Testfluss")
    b.way(1910, ring(1030, [(-200, 60), (-170, 60), (-170, 80), (-200, 80)]), natural="water")
    b.node(1040, 100, 150)
    b.node(1041, 100, 40)
    b.node(1042, 100, -40)
    b.node(1043, 100, -79)
    b.way(1920, [1040, 1041], waterway="stream", width="3 m")
    b.way(1921, [1041, 1042], waterway="stream", tunnel="culvert")
    b.way(1922, [1042, 1043], waterway="stream", intermittent="yes")
    return b


def write_shp(path, polygons) -> str:
    """Minimal ESRI shapefile (.shp only, type 5 Polygon); `polygons` = lists of (n, 2) lon/lat rings
    (outer rings clockwise, holes counter-clockwise, closed)."""
    records, boxes = [], []
    for rings in polygons:
        pts = np.vstack(rings)
        bbox = (*pts.min(axis=0), *pts.max(axis=0))
        boxes.append(bbox)
        offsets = np.cumsum([0] + [len(r) for r in rings[:-1]])
        records.append(struct.pack("<i4d2i", 5, *bbox, len(rings), len(pts)) +
                       struct.pack(f"<{len(rings)}i", *offsets) + pts.astype("<f8").tobytes())
    body = b"".join(struct.pack(">2i", k + 1, len(c) // 2) + c for k, c in enumerate(records))
    b = np.array(boxes)
    allbox = (b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()) if len(b) else (0, 0, 0, 0)
    head = struct.pack(">7i", 9994, 0, 0, 0, 0, 0, (100 + len(body)) // 2) + struct.pack("<2i", 1000, 5) + \
        struct.pack("<8d", *allbox, 0, 0, 0, 0)
    with open(path, "wb") as f:
        f.write(head + body)
    return str(path)


def _ll(x, y):
    return list(_lonlat(x, y))


def sea_shapefile(path) -> str:
    """The sea south of COAST (clockwise outer ring), with a small island, split in two records like
    the osmdata files (the split line is no coast)."""
    west = [_ll(-2000, COAST), _ll(0, COAST), _ll(0, -3000), _ll(-2000, -3000), _ll(-2000, COAST)]
    east = [_ll(0, COAST), _ll(2000, COAST), _ll(2000, -3000), _ll(0, -3000), _ll(0, COAST)]
    island = [_ll(-250, -200), _ll(-230, -200), _ll(-230, -180), _ll(-250, -180), _ll(-250, -200)]  # ccw
    far = [_ll(50000, 50000), _ll(50100, 50000), _ll(50100, 49900), _ll(50000, 49900), _ll(50000, 50000)]
    return write_shp(path, [[np.array(west), np.array(island)], [np.array(east)], [np.array(far)]])


def _dem(path) -> str:
    """Rises 1 cm per ~7 m pixel to the east; the coast south of COAST is at orthometric 1 m."""
    data = 300.0 + np.tile(np.arange(400, dtype=np.float32) * 0.01, (400, 1))
    rows = np.arange(400)
    north = (LAT0 + 0.02 - (rows + 0.5) * 0.0001 - LAT0) * 111_200.0
    data[north < COAST + 20] = 1.0
    with rasterio.open(path, "w", driver="GTiff", width=400, height=400, count=1, dtype="float32",
                       crs="EPSG:4326", transform=from_origin(LON0 - 0.02, LAT0 + 0.02, 0.0001, 0.0001)) as ds:
        ds.write(data, 1)
    return str(path)


def _build(d, out, sea=True, **kw):
    pbf = make_water(make_town(OsmBuilder())).write(d / "water.osm.pbf")
    routes = find_routes(pbf, "99")
    cfg = RegionConfig("wet", pbf, _dem(d / "dem.tif"), region_tiles_for_routes(routes, ZOOM, 1), geoid=GEOID,
                       samples=129, water_polygons=sea_shapefile(d / "water_polygons.shp") if sea else None, **kw)
    return build_region(cfg, routes, str(out))


@pytest.fixture(scope="module")
def wet(tmp_path_factory):
    d = tmp_path_factory.mktemp("wet")
    stats = _build(d, d / "out")
    return d / "out", RegionView(d / "out"), stats


def _water(view, key):
    return water.decode(read_part(view.dir, key, "water.bin"))


def _areas(view, kind=None, osm_id=None):
    """All area pieces as (tile key, area, rings moved into the view frame)."""
    out = []
    for k, e in view.manifest["tiles"].items():
        if "water.bin" not in e["parts"]:
            continue
        for a in _water(view, k)[0]:
            if (kind is None or a["kind"] == kind) and (osm_id is None or a["osm_id"] == osm_id):
                out.append((k, a, [view._move(k, r) for r in a["rings"]]))
    return out


def _lines(view, osm_id):
    out = []
    for k, e in view.manifest["tiles"].items():
        if "water.bin" in e["parts"]:
            out += [(k, ln, view._move(k, ln["points"])) for ln in _water(view, k)[1] if ln["osm_id"] == osm_id]
    return out


def _poly(rings):
    """View-frame polygon (x, north) of area rings."""
    return Polygon(rings[0][:, [0, 2]] * [1, -1], [r[:, [0, 2]] * [1, -1] for r in rings[1:]])


# --- unit tests -------------------------------------------------------------------------------


def test_kinds_and_widths():
    assert water.area_kind({"natural": "water"}) == water.LAKE
    assert water.area_kind({"natural": "water", "water": "river"}) == water.RIVER
    assert water.area_kind({"natural": "water", "water": "lock"}) == water.CANAL
    assert water.area_kind({"natural": "water", "water": "wastewater"}) == water.POND
    assert water.area_kind({"waterway": "riverbank"}) == water.RIVER
    assert water.area_kind({"landuse": "reservoir"}) == water.LAKE
    assert water.area_kind({"landuse": "basin"}) == water.POND
    assert water.area_kind({"landuse": "basin", "basin": "retention"}) is None
    assert water.area_kind({"natural": "water", "covered": "yes"}) is None
    assert water.area_kind({"landuse": "grass"}) is None
    assert water.line_kind({"waterway": "drain"}) == water.LINE_DITCH
    assert water.line_kind({"waterway": "stream", "tunnel": "culvert"}) is None
    assert water.line_kind({"waterway": "stream", "tunnel": "no"}) == water.LINE_STREAM
    assert water.line_kind({"waterway": "river", "location": "underground"}) is None
    assert water.line_kind({"waterway": "weir"}) is None
    assert water.line_width({"width": "3 m"}, water.LINE_STREAM) == 3.0
    assert water.line_width({"width": "4.5m"}, water.LINE_STREAM) == 4.5
    assert water.line_width({"width": "0"}, water.LINE_STREAM) == 2.0
    assert water.line_width({"width": "wide"}, water.LINE_RIVER) == 10.0
    assert water.line_width({"width": "0.1"}, water.LINE_DITCH) == water.MIN_WIDTH
    assert water.line_width({"width": "9000"}, water.LINE_RIVER) == water.MAX_WIDTH


def test_monotone_decreasing():
    assert water.monotone_decreasing([3, 2, 2.5, 1]).tolist() == [3, 2.25, 2.25, 1]
    assert water.monotone_decreasing([1, 2, 3]).tolist() == [2, 2, 2]
    assert water.monotone_decreasing([1, 3], [3, 1]).tolist() == [1.5, 1.5]
    assert len(water.monotone_decreasing([])) == 0


def test_encode_decode_roundtrip():
    ring = np.array([[0, 1, 0], [10, 1, 0], [10, 1, 10]], float)
    hole = np.array([[2, 1, 2], [3, 1, 2], [3, 1, 3]], float)
    line = np.array([[0, 2, 0], [5, 1.5, 5]], float)
    data = water.encode([(water.RIVER, 0, water.OSM_RELATION, 2**40 + 7, [ring, hole])],
                        [(water.LINE_STREAM, water.FLAG_IN_AREA, water.OSM_WAY, 9, 2.5, line)])
    assert data[:4] == b"OBWT" and struct.unpack_from("<3I", data, 4) == (1, 1, 1)
    assert len(data) == 16 + 16 + 2 * (4 + 36) + 20 + 24
    areas, lines = water.decode(data)
    assert areas[0]["osm_id"] == 2**40 + 7 and areas[0]["kind"] == water.RIVER and areas[0]["osm_type"] == 2
    assert np.array_equal(areas[0]["rings"][1], hole)
    assert lines[0]["width"] == 2.5 and lines[0]["flags"] == water.FLAG_IN_AREA and np.array_equal(lines[0]["points"], line)
    with pytest.raises(ValueError):
        water.decode(data + b"\0")
    with pytest.raises(ValueError):
        water.encode([(0, 0, 1, 1, [np.zeros((water.MAX_VERTICES + 1, 3))])], [])


def test_read_water_polygons(tmp_path):
    path = sea_shapefile(tmp_path / "w.shp")
    lo0, la0 = _lonlat(-500, -500)
    lo1, la1 = _lonlat(500, 500)
    polys = water.read_water_polygons(path, (lo0, la0, lo1, la1))
    assert len(polys) == 2  # the far record is skipped by its bounds
    assert len(polys[0].interiors) == 1 and len(polys[1].interiors) == 0
    assert water.read_water_polygons(path, (0.0, 0.0, 1.0, 1.0)) == []
    (tmp_path / "w.prj").write_text('PROJCS["ETRS89 / LAEA Europe"]')
    with pytest.raises(ValueError, match="WGS84"):
        water.read_water_polygons(path, (lo0, la0, lo1, la1))
    (tmp_path / "x.shp").write_bytes(b"\0" * 100)
    with pytest.raises(ValueError, match="not an ESRI shapefile"):
        water.read_water_polygons(str(tmp_path / "x.shp"), (lo0, la0, lo1, la1))


def test_cell_polygons_share_their_edges_exactly():
    from omniabus_importer.geo import EnuFrame
    frame = EnuFrame(LON0, LAT0, 0.0)

    def to_w(lon, lat):
        p = frame.to_godot(lon, lat, 300.0)
        return p[..., 0], p[..., 2]

    tiles = [TileId(ZOOM, x, y) for x in (70740, 70741, 70742) for y in (45397, 45398)]
    cells = water.cell_polygons(tiles, to_w)
    union = shapely.union_all(list(cells.values()))
    assert union.area == pytest.approx(sum(c.area for c in cells.values()), rel=1e-9)  # no overlaps
    assert isinstance(union, Polygon) and not union.interiors  # no gaps
    a = {tuple(p) for p in np.asarray(cells[tiles[0]].exterior.coords)}
    b = {tuple(p) for p in np.asarray(cells[tiles[2]].exterior.coords)}  # the eastern neighbour
    assert len(a & b) == water.EDGE_POINTS + 1  # the whole shared edge, bit for bit
    for t, c in cells.items():  # the corners are the geodetic tile corners
        x, z = to_w(*np.array(t.corners()).T)
        corners = {tuple(p) for p in np.asarray(c.exterior.coords)}
        assert all(any(np.hypot(px - cx, pz - cz) < 1e-6 for cx, cz in corners) for px, pz in zip(x, z))


# --- the built region -------------------------------------------------------------------------


def test_water_part_in_manifest_and_tile_json(wet):
    out, view, stats = wet
    with_water = 0
    for key, entry in view.manifest["tiles"].items():
        meta = view.metas[key]
        assert entry["format_version"] == meta["format_version"] == FORMAT_VERSION
        if "water.bin" not in entry["parts"]:
            assert "water" not in meta
            continue
        with_water += 1
        p = entry["parts"]["water.bin"]
        assert p["file"] == "water.bin.zst" and p["part_version"] == 1
        assert p["raw_size"] == len(read_part(out, key, "water.bin"))
        areas, lines = _water(view, key)
        assert meta["water"] == {"encoding": "omniabus-water-v1", "areas": len(areas), "lines": len(lines)}
    assert 0 < with_water < len(view.manifest["tiles"])  # the northern row has no water
    assert view.manifest["sources"][-1]["id"] == "water-polygons"
    assert stats["water_areas"] > 0 and stats["water_lines"] > 0


def test_river_is_clipped_exactly_without_gaps_or_overlaps(wet):
    _, view, _ = wet
    pieces = _areas(view, osm_id=1900)
    assert len({k for k, _, _ in pieces}) >= 5  # crosses several tiles
    assert all(a["kind"] == water.RIVER and a["osm_type"] == water.OSM_RELATION for _, a, _ in pieces)
    polys = [_poly(r) for _, _, r in pieces]
    union = shapely.union_all(polys)
    assert union.area == pytest.approx(sum(p.area for p in polys), rel=1e-6)  # no overlaps
    # Within the region the river is complete: between two tile edges, its full width minus the island.
    probe = shapely.box(-450, -120, 250, -50)
    expected = Polygon([(-800, -60), (-200, -62), (600, -60), (600, -110), (-200, -108), (-800, -110)]) \
        .difference(shapely.box(-20, -104, 20, -95)).intersection(probe)
    assert union.intersection(probe).area == pytest.approx(expected.area, rel=2e-3)
    assert any(len(r) > 1 for _, _, r in pieces)  # the island stays a hole


def test_shared_edge_vertices_are_identical_in_both_tiles(wet):
    _, view, _ = wet
    pts = {}
    for k, _, rings in _areas(view):
        for r in rings:
            for p in r:
                pts.setdefault(k, []).append(p)
    keys = sorted(pts)
    shared = 0
    for i, a in enumerate(keys):
        pa = np.array(pts[a])
        for b in keys[i + 1:]:
            pb = np.array(pts[b])
            d = np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=2)
            close = d < 0.05
            if close.any():
                shared += int(close.sum())
                assert d[close].max() < 2e-3  # float32 in each tile frame: the same point (x, y and z)
    assert shared > 20


def test_river_surface_slopes_downstream_and_terrain_lies_below(wet):
    _, view, _ = wet
    verts = np.vstack([np.vstack(r) for _, _, r in _areas(view, osm_id=1900)])
    west, east = verts[verts[:, 0] < -400], verts[verts[:, 0] > 200]
    assert west[:, 1].mean() < east[:, 1].mean()  # the DEM rises east; the river flows west
    shore = verts[-verts[:, 2] > -63.0]  # north shore, sorted west to east
    shore = shore[np.argsort(shore[:, 0])]
    for x in (-300.0, -100.0, 150.0, 300.0):
        level = float(np.interp(x, shore[:, 0], shore[:, 1]))  # the surface as the game interpolates it
        ground = view.height(x, 85.0)  # view z = -north: mid-river at north -85
        assert level - water.AREA_MAX_DEPTH[water.RIVER] - 0.05 <= ground <= level - 0.3
        assert view.height(x, 63.5) < level  # one sample (1.6 m) inside the shore
        assert view.height(x, 20.0) > level  # the bank north of the river stays dry
    assert view.cover(-300.0, 85.0) == "water"


def test_pond_is_level_and_small_standing_water_is_a_pond(wet):
    _, view, _ = wet
    (key, a, rings), = _areas(view, osm_id=1910)
    assert a["kind"] == water.POND and a["osm_type"] == water.OSM_WAY
    assert np.ptp(rings[0][:, 1]) < 1e-3
    assert view.height(-185.0, -70.0) < rings[0][0, 1] - 0.3


def test_stream_strip_culvert_and_in_area_part(wet):
    _, view, _ = wet
    north = _lines(view, 1920)
    assert north and all(ln["kind"] == water.LINE_STREAM and ln["width"] == 3.0 and ln["flags"] == 0 for _, ln, _ in north)
    pts = np.vstack([p for _, _, p in north])
    assert -pts[0, 2] > -pts[-1, 2]  # in flow direction: north to south
    assert np.all(np.diff(np.vstack([p for _, _, p in north])[:, 1]) <= 1e-3)  # never rises downstream
    assert max(np.linalg.norm(np.diff(p, axis=0), axis=1).max() for _, _, p in north) <= water.OUT_STEP + 1e-3
    assert _lines(view, 1921) == []  # the culvert is left out
    south = _lines(view, 1922)
    flags = {ln["flags"] for _, ln, _ in south}
    assert flags == {water.FLAG_INTERMITTENT, water.FLAG_INTERMITTENT | water.FLAG_IN_AREA}
    inside = np.vstack([p for _, ln, p in south if ln["flags"] & water.FLAG_IN_AREA])
    assert (-inside[:, 2] <= -60 + 1e-3).all()  # the part in the river
    # Its carved channel lies below the strip (too narrow for the 4 m ground-cover samples).
    mid = pts[len(pts) // 2]
    assert view.height(mid[0], mid[2]) < mid[1] - 0.25
    river_centre = _lines(view, 1903)
    assert river_centre and all(ln["flags"] & water.FLAG_IN_AREA and ln["kind"] == water.LINE_RIVER
                                for _, ln, _ in river_centre)


def test_sea(wet):
    _, view, _ = wet
    sea = _areas(view, kind=water.SEA)
    assert sea and all(a["osm_type"] == water.OSM_NONE and a["osm_id"] == 0 for _, a, _ in sea)
    verts = np.vstack([np.vstack(r) for _, _, r in sea])
    # y = the geoid (orthometric 0) minus the Earth-curvature drop in the view frame.
    drop = (verts[:, 0] ** 2 + verts[:, 2] ** 2) / (2 * 6_371_000.0)
    assert np.abs(verts[:, 1] - (GEOID - drop)).max() < 0.02
    polys = [_poly(r) for _, _, r in sea]
    union = shapely.union_all(polys)
    assert union.area == pytest.approx(sum(p.area for p in polys), rel=1e-6)
    assert union.bounds[3] == pytest.approx(COAST, abs=0.5)
    assert any(len(r) > 1 for _, _, r in sea)  # the island
    assert len({k for k, _, _ in sea}) == len(sea)  # the split line of the two records is gone
    assert view.height(-100.0, 220.0) < GEOID - 0.3
    assert view.cover(-100.0, 220.0) == "water"


def test_surface_query_for_other_passes():
    """`Water.surface_at` gives other passes (bridge piers) the water level, NaN on land."""
    lake = water.Area(water.OSM_WAY, 1, water.LAKE, 0, shapely.box(0, 0, 100, 100))
    strip = water.Line(2, water.LINE_STREAM, 0, 2.0, np.array([[200.0, 0.0], [200.0, 100.0]]))
    w = water.Water([lake], [strip], lambda x, z: 10.0 - 0.01 * np.asarray(z), lambda x, z: np.zeros(len(x)),
                    shapely.box(-500, -500, 500, 500))
    y = w.surface_at([[50, 50], [200.5, 50], [150, 50]])
    assert 9.0 < y[0] < 10.0 and 9.0 < y[1] <= 10.0 and np.isnan(y[2])


def test_without_water_tiles_have_no_water_part(tmp_path):
    from conftest import build_town_region
    pbf = make_town(OsmBuilder()).write(tmp_path / "town.osm.pbf")
    stats = build_town_region(pbf, _dem(tmp_path / "dem.tif"), tmp_path / "out")
    m = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert all("water.bin" not in e["parts"] for e in m["tiles"].values())
    assert all("water" not in read_meta(tmp_path / "out", k) for k in m["tiles"])
    assert stats["water_areas"] == 0


def test_water_output_is_deterministic(wet, tmp_path):
    out, view, _ = wet
    _build(tmp_path, tmp_path / "again")
    m2 = json.loads((tmp_path / "again" / "manifest.json").read_text())
    for key, e in view.manifest["tiles"].items():
        assert e["parts"] == m2["tiles"][key]["parts"]


def test_bad_water_polygons_are_a_region_error(tmp_path):
    (tmp_path / "bad.shp").write_bytes(b"nope")
    pbf = make_town(OsmBuilder()).write(tmp_path / "town.osm.pbf")
    routes = find_routes(pbf, "99")
    cfg = RegionConfig("x", pbf, _dem(tmp_path / "dem.tif"), region_tiles_for_routes(routes, ZOOM, 0), geoid=GEOID,
                       samples=33, water_polygons=str(tmp_path / "bad.shp"))
    with pytest.raises(RegionError, match="water polygons"):
        build_region(cfg, routes, str(tmp_path / "out"))


def test_cli_passes_the_water_polygons(tmp_path, capsys):
    from omniabus_importer.cli import main
    (tmp_path / "bad.shp").write_bytes(b"nope")
    pbf = make_town(OsmBuilder()).write(tmp_path / "town.osm.pbf")
    rc = main(["build-region", "--pbf", pbf, "--dem", _dem(tmp_path / "dem.tif"), "--geoid-constant", "48", "--ref", "99",
               "--id", "x", "--zoom", "17", "--buffer-tiles", "0", "--out", str(tmp_path / "out"),
               "--water-polygons", str(tmp_path / "bad.shp")])
    assert rc == 2 and "water polygons" in capsys.readouterr().err


def test_carved_neighbours_agree_in_the_overlap(wet):
    """The carving is decided region-wide: where one tile's samples lie in its neighbour's grid, the
    heights match."""
    from omniabus_importer.grid import godot_transform
    from conftest import bilinear, read_terrain
    out, view, _ = wet
    diffs = []
    for a in view.metas:
        ta = TileId.parse(a)
        b = f"{ta.z}/{ta.x + 1}/{ta.y}"
        if b not in view.metas or "water.bin" not in view.manifest["tiles"][a]["parts"]:
            continue
        ma, mb = view.metas[a], view.metas[b]
        ha, hb = read_terrain(out, a, ma), read_terrain(out, b, mb)
        ab = godot_transform(ta.frame(), TileId.parse(b).frame())
        g = ma["terrain"]
        n = g["width"]
        for c in range(n - 6, n):
            for r in range(2, n - 2):
                p = np.array([g["min_x"] + c * g["spacing"], ha[r, c], g["min_z"] + r * g["spacing"]])
                q = ab[:3, :3] @ p + ab[:3, 3]
                if mb["terrain"]["min_x"] <= q[0] and mb["terrain"]["min_z"] <= q[2] <= -mb["terrain"]["min_z"]:
                    diffs.append(abs(bilinear(hb, mb["terrain"], q[0], q[2]) - q[1]))
    diffs = np.array(diffs)
    assert len(diffs) > 200
    assert diffs.max() < 0.03


@pytest.mark.parametrize("damage", ["negative_length", "past_end", "bad_parts", "nan", "short_header"])
def test_malformed_shapefiles_raise_value_error(tmp_path, damage):
    ring = np.array([[14.29, 48.30], [14.30, 48.30], [14.30, 48.29], [14.29, 48.29], [14.29, 48.30]])
    path = write_shp(tmp_path / "w.shp", [[ring]])
    data = bytearray(open(path, "rb").read())
    if damage == "negative_length":
        data[104:108] = struct.pack(">i", -4)
    elif damage == "past_end":
        data[104:108] = struct.pack(">i", 10_000)
    elif damage == "bad_parts":
        data[100 + 8 + 44:100 + 8 + 48] = struct.pack("<i", 3)  # the first ring must start at point 0
    elif damage == "nan":
        data[-16:-8] = struct.pack("<d", float("nan"))
    else:
        data[24:28] = struct.pack(">i", 10)
    open(path, "wb").write(bytes(data))
    with pytest.raises(ValueError):
        water.read_water_polygons(path, (14.0, 48.0, 15.0, 49.0))


def _model(lines, areas=()):
    return water.Water(list(areas), lines, lambda x, z: np.full(len(np.atleast_1d(x)), 10.0),
                       lambda x, z: np.zeros(len(x)), shapely.box(-500, -500, 500, 500))


def test_closed_and_clipped_waterways(tmp_path):
    """A moat (closed way) keeps its strip along the whole loop; ways are clipped to the region."""
    from omniabus_importer.geo import EnuFrame
    b = OsmBuilder()
    ids = [b.node(1 + k, x, y) for k, (x, y) in enumerate([(0, 0), (40, 0), (40, 40), (0, 40)])]
    b.way(10, ids + ids[:1], waterway="canal", width="4")
    b.way(11, [b.node(20, -2000, 100), b.node(21, 100, 100)], waterway="stream")
    pbf = b.write(tmp_path / "w.osm.pbf")
    frame = EnuFrame(LON0, LAT0, 0.0)

    def to_w(lon, lat):
        p = frame.to_godot(lon, lat, 0.0)
        return p[..., 0], p[..., 2]

    _, lines = water.read_osm(pbf, to_w, shapely.box(-500, -500, 500, 500))
    moat = [ln for ln in lines if ln.osm_id == 10]
    assert len(moat) == 2 and all(not np.array_equal(ln.xz[0], ln.xz[-1]) for ln in moat)
    stream, = [ln for ln in lines if ln.osm_id == 11]
    assert stream.xz[:, 0].min() == pytest.approx(-500.0, abs=1e-6)  # clipped at the region box
    w = _model(lines)
    # Every corner of the moat gets carved (strip points along the whole loop).
    for x, z in ((0, 0), (40, 0), (40, -40), (0, -40), (20, -40)):
        assert np.isfinite(w.surface_at([[x, z]])[0])


def test_overlapping_areas_are_de_overlapped_larger_first():
    big = water.Area(water.OSM_WAY, 1, water.LAKE, 0, shapely.box(0, 0, 100, 100))
    small = water.Area(water.OSM_WAY, 2, water.POND, 0, shapely.box(80, 80, 120, 120))
    w = _model([], [small, big])
    by_id = {a.osm_id: a.poly for a in w.areas}
    assert by_id[1].area == pytest.approx(10_000.0)
    assert by_id[2].area == pytest.approx(1600.0 - 400.0)  # minus the corner inside the big lake
    assert by_id[1].intersection(by_id[2]).area == pytest.approx(0.0)


def test_stream_next_to_a_wider_strip_keeps_the_wider_channel():
    """Where a narrow stream runs into a river strip, the river's deeper bed still wins."""
    river = water.Line(1, water.LINE_RIVER, 0, 10.0, np.array([[-100.0, 0.0], [100.0, 0.0]]))
    stream = water.Line(2, water.LINE_STREAM, 0, 1.0, np.array([[0.0, 50.0], [0.0, 0.0]]))
    w = _model([river, stream])
    from omniabus_importer.tile_build import Terrain
    n = 41
    terrain = Terrain(np.full((n, n), 20.0), 1.0, -20.0, -20.0)
    w.carve(terrain, np.eye(4), np.eye(4))
    # 3 m from the river centre, 1 m beside the stream: inside the river channel.
    col, row = 20 + 1, 20 + 3
    river_bed = 10.0 - min(water.LINE_MAX_DEPTH[water.LINE_RIVER], water.SHORE_DEPTH + water.DEPTH_SLOPE * 2.0)
    assert terrain.h[row, col] == pytest.approx(river_bed, abs=1e-6)
    assert w.surface_at([[1.0, 3.0]])[0] == pytest.approx(10.0)


def test_skipped_and_flagged_osm_water(tmp_path):
    from omniabus_importer.geo import EnuFrame
    b = OsmBuilder()

    def square(nid, wid, x0, **tags):
        ids = [b.node(nid + k, x, y) for k, (x, y) in enumerate([(x0, 0), (x0 + 30, 0), (x0 + 30, 30), (x0, 30)])]
        b.way(wid, ids + ids[:1], **tags)

    square(1, 10, 0, natural="water", covered="yes")
    square(10, 11, 100, landuse="basin", basin="retention")
    square(20, 12, 200, natural="water", intermittent="yes")
    b.way(13, [b.node(30, 0, 100), b.node(31, 50, 100)], waterway="stream", location="underground")
    b.way(14, [b.node(32, 0, 200), b.node(33, 50, 200)], waterway="ditch", seasonal="yes")
    pbf = b.write(tmp_path / "w.osm.pbf")
    frame = EnuFrame(LON0, LAT0, 0.0)

    def to_w(lon, lat):
        p = frame.to_godot(lon, lat, 0.0)
        return p[..., 0], p[..., 2]

    areas, lines = water.read_osm(pbf, to_w, shapely.box(-500, -500, 500, 500))
    assert [(a.osm_id, a.kind, a.flags) for a in areas] == [(12, water.POND, water.FLAG_INTERMITTENT)]
    assert [(ln.osm_id, ln.kind, ln.flags) for ln in lines] == [(14, water.LINE_DITCH, water.FLAG_INTERMITTENT)]


def test_water_limits_are_region_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(water, "MAX_VERTICES", 3)
    with pytest.raises(RegionError, match="water vertices"):
        _build(tmp_path, tmp_path / "out", sea=False)
    assert not (tmp_path / "out").exists()


def test_projected_prj_is_rejected(tmp_path):
    ring = np.array([[14.29, 48.30], [14.30, 48.30], [14.30, 48.29], [14.29, 48.29], [14.29, 48.30]])
    path = write_shp(tmp_path / "w.shp", [[ring]])
    (tmp_path / "w.prj").write_text('PROJCS["WGS 84 / UTM zone 33N",GEOGCS["WGS 84"]]')
    with pytest.raises(ValueError, match="WGS84"):
        water.read_water_polygons(path, (14.0, 48.0, 15.0, 49.0))
    (tmp_path / "w.prj").write_text('GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984"]]')
    assert len(water.read_water_polygons(path, (14.0, 48.0, 15.0, 49.0))) == 1
