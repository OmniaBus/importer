"""Characterisation of the tile v0 output against omniabus/docs/formats/tile-v0.md, built from synthetic data."""

import hashlib
import json

import numpy as np
import pytest
import trimesh

from omniabus_importer.osm_routes import find_routes
from omniabus_importer.tile_build import DemCoverageError, FORMAT_VERSION, LAMP_RECORD, ROAD_LIFT, TileConfig, build_tile
from omniabus_importer.vegetation import GROUND_PALETTE
from conftest import LAT0, LON0, OsmBuilder, make_town, read_groundcover, read_terrain


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    d = tmp_path_factory.mktemp("tile")
    # Module-scoped, so it cannot use the function-scoped fixtures from conftest.
    import rasterio
    from rasterio.transform import from_origin
    pbf = make_town(OsmBuilder()).write(d / "town.osm.pbf")
    dem = str(d / "dem.tif")
    data = (300.0 + np.tile(np.arange(400, dtype=np.float32) * 0.01, (400, 1)))
    with rasterio.open(dem, "w", driver="GTiff", width=400, height=400, count=1, dtype="float32",
                       crs="EPSG:4326", transform=from_origin(LON0 - 0.02, LAT0 + 0.02, 0.0001, 0.0001),
                       nodata=-9999.0) as ds:
        ds.write(data, 1)
    routes = find_routes(pbf, "99")
    cfg = TileConfig("t1", pbf, dem, (LON0 - 0.005, LAT0 - 0.003, LON0 + 0.005, LAT0 + 0.003), name="Testville")
    out = d / "tile"
    msgs = []
    stats = build_tile(cfg, routes, str(out), progress=msgs.append)
    return out, json.loads((out / "tile.json").read_text()), stats, msgs, (pbf, dem, cfg, routes)


def test_directory_layout(built):
    out, *_ = built
    assert sorted(p.name for p in out.iterdir()) == ["groundcover.bin", "lamps.bin", "meshes.glb", "terrain.bin", "tile.json",
                                                         "trees.bin"]


def test_top_level_metadata(built):
    _, meta, *_ = built
    assert meta["format"] == "omniabus-tile"
    assert meta["format_version"] == FORMAT_VERSION == "0.4"
    assert meta["frame"] == "flat-enu-v0"
    assert (meta["id"], meta["name"]) == ("t1", "Testville")
    assert meta["origin"]["lon"] == pytest.approx(LON0)
    assert meta["origin"]["lat"] == pytest.approx(LAT0)
    assert 300 < meta["origin"]["orthometric_height"] < 304
    assert any("OpenStreetMap" in a for a in meta["attribution"])
    assert any("BEV" in a for a in meta["attribution"])


def test_name_falls_back_to_id(built, tmp_path):
    _, _, _, _, (pbf, dem, cfg, routes) = built
    cfg2 = TileConfig("only-id", pbf, dem, cfg.bounds)
    build_tile(cfg2, routes, str(tmp_path / "tile2"))
    assert json.loads((tmp_path / "tile2" / "tile.json").read_text())["name"] == "only-id"


def test_checksums_match_files(built):
    out, meta, *_ = built
    for key in ("terrain", "groundcover", "meshes", "lamps", "trees"):
        entry = meta[key]
        assert entry["sha256"] == hashlib.sha256((out / entry["file"]).read_bytes()).hexdigest(), key


def test_terrain_bin_matches_declared_grid(built):
    out, meta, *_ = built
    t = meta["terrain"]
    assert t["encoding"] == "int16-le-pred2d-zstd" and t["spacing"] == 2.0
    assert t["step"] == 0.01  # a ~1 m slope: centimetres
    assert t["offset"] == pytest.approx(round(t["offset"] / t["step"]) * t["step"], abs=1e-9)
    h = read_terrain(out, meta)
    assert h.shape == (t["depth"], t["width"])
    assert t["min_x"] == meta["bounds"]["min_x"] and t["min_z"] == meta["bounds"]["min_z"]
    b = meta["bounds"]
    assert (b["max_x"] - b["min_x"]) / t["spacing"] + 1 == t["width"]
    assert (b["max_z"] - b["min_z"]) / t["spacing"] + 1 == t["depth"]
    assert abs(h).max() < 50  # heights are relative to the base height, here a ~1 m slope plus carving
    assert np.ptp(h) > 0.3  # the DEM slope survives quantisation


def test_objects_stand_on_the_decoded_terrain(built):
    """The importer quantises its terrain before placing trees, stops and lamps, so they match the decoded raster."""
    out, meta, *_ = built
    t = meta["terrain"]
    h = read_terrain(out, meta)

    def sample(x, z):
        fx, fz = (x - t["min_x"]) / t["spacing"], (z - t["min_z"]) / t["spacing"]
        c, r = int(np.floor(fx)), int(np.floor(fz))
        tx, tz = fx - c, fz - r
        top = h[r, c] * (1 - tx) + h[r, c + 1] * tx
        bot = h[r + 1, c] * (1 - tx) + h[r + 1, c + 1] * tx
        return top * (1 - tz) + bot * tz

    trees = np.fromfile(out / "trees.bin", "<f4").reshape(-1, 5)
    for x, y, z, *_ in trees:
        assert y == pytest.approx(sample(x, z), abs=2e-4)
    # Stops and mast feet stand ROAD_LIFT above it (stops are rounded to cm in tile.json).
    for st in meta["stops"]:
        x, y, z = st["position"]
        assert y == pytest.approx(sample(x, z) + ROAD_LIFT, abs=0.0051)
    lamps = np.fromfile(out / "lamps.bin", "<f4").reshape(-1, LAMP_RECORD)
    masts = lamps[lamps[:, 4] == 0]
    assert len(masts) >= 1
    for foot_x, foot_y, foot_z in masts[:, 5:8]:
        assert foot_y == pytest.approx(sample(foot_x, foot_z) + ROAD_LIFT, abs=2e-4)


def test_groundcover_grid_and_palette(built):
    out, meta, *_ = built
    g, t, b = meta["groundcover"], meta["terrain"], meta["bounds"]
    assert g["file"] == "groundcover.bin" and g["spacing"] == 4.0
    assert (g["min_x"], g["min_z"]) == (t["min_x"], t["min_z"])
    assert g["width"] == int(np.ceil((b["max_x"] - b["min_x"]) / 4.0)) + 1
    assert g["depth"] == int(np.ceil((b["max_z"] - b["min_z"]) / 4.0)) + 1
    assert g["palette"] == list(GROUND_PALETTE) and g["palette"][0] == "default"
    assert "colours" not in g
    cover = read_groundcover(out, meta)
    assert (out / "groundcover.bin").stat().st_size == g["width"] * g["depth"]
    assert (cover == 0).all()  # the base town maps no land use


def test_lamps_bin_record_layout(built):
    out, meta, *_ = built
    assert meta["lamps"]["record_floats"] == LAMP_RECORD == 13
    raw = np.fromfile(out / "lamps.bin", "<f4")
    assert raw.size == meta["lamps"]["count"] * LAMP_RECORD
    assert meta["lamps"]["count"] >= 1  # the mapped lamp + generated ones on the lit road
    recs = raw.reshape(-1, LAMP_RECORD)
    assert set(recs[:, 4]) <= {0.0, 1.0}  # kind: mast / suspended


def test_trees_bin_records(built):
    out, meta, *_ = built
    raw = np.fromfile(out / "trees.bin", "<f4")
    assert raw.size == meta["trees"]["count"] * 5
    recs = raw.reshape(-1, 5)
    assert meta["trees"]["count"] >= 1  # the mapped tree
    assert set(recs[:, 4]) <= {0.0, 1.0}
    assert (recs[:, 3] > 0).all()


def test_roads_stops_and_routes(built):
    _, meta, *_ = built
    ids = {r["osm_id"] for r in meta["roads"]}
    assert ids == {100, 101, 103}
    r100 = next(r for r in meta["roads"] if r["osm_id"] == 100)
    assert set(r100) == {"osm_id", "highway", "name", "width", "lanes", "oneway", "bridge"}
    assert r100["highway"] == "secondary" and r100["bridge"] is False

    assert [s["name"] for s in meta["stops"]] == ["Alpha", "Beta"]
    assert all(len(s["position"]) == 3 for s in meta["stops"])
    (route,) = meta["routes"]
    assert route["osm_relation"] == 500 and route["ref"] == "99"
    assert route["stops"] == [0, 1]
    assert len(route["points"]) == len(route["lane_offsets"]) == 5
    xs = [p[0] for p in route["points"]]
    assert xs == sorted(xs) and xs[-1] - xs[0] == pytest.approx(600, abs=10)  # east = +x


def test_spawn_is_on_the_route_heading_east(built):
    _, meta, *_ = built
    spawn = meta["spawn"]
    assert len(spawn["position"]) == 3
    # East along the route: rotation about +y from -z (north) to +x is -90 degrees.
    assert spawn["heading_deg"] == pytest.approx(-90, abs=5)
    first_stop = meta["stops"][0]["position"]
    assert abs(spawn["position"][0] - first_stop[0]) < 10


def test_glb_contains_documented_node_prefixes(built):
    out, *_ = built
    scene = trimesh.load(out / "meshes.glb")
    names = list(scene.geometry) + list(scene.graph.nodes)
    for prefix in ("roads_", "sidewalks_", "kerbs_", "markings_", "buildings_"):
        assert any(n.startswith(prefix) for n in names), prefix
    assert not any(n.startswith("terrain") for n in names), "0.4: the game meshes the terrain"


def test_stats_and_progress(built):
    _, meta, stats, msgs, _ = built
    assert stats["roads"] == 3 and stats["stops"] == 2
    assert stats["buildings"] == 1
    assert stats["trees"] == meta["trees"]["count"] and stats["lamps"] == meta["lamps"]["count"]
    assert stats["triangles"] > 0
    assert msgs[0].startswith("terrain") and msgs[-1] == "writing files"


def test_nodata_inside_the_tile_is_rejected(built, tmp_path):
    import rasterio
    _, _, _, _, (pbf, dem, cfg, routes) = built
    holey = str(tmp_path / "holey.tif")
    with rasterio.open(dem) as src:
        data, profile = src.read(1), src.profile
    data[:, :] = -9999.0
    with rasterio.open(holey, "w", **profile) as ds:
        ds.write(data, 1)
    cfg2 = TileConfig("holey", pbf, holey, cfg.bounds)
    with pytest.raises(DemCoverageError, match="no data"):
        build_tile(cfg2, routes, str(tmp_path / "holey_tile"))


def _shifted_dem(dem, tmp_path, name, shift_lon):
    """Copy of the DEM moved east by shift_lon degrees (so the tile hangs partly outside it)."""
    import rasterio
    from rasterio.transform import Affine
    out = str(tmp_path / name)
    with rasterio.open(dem) as src:
        data, profile = src.read(1), src.profile
    profile["transform"] = src.transform @ Affine.translation(shift_lon / src.transform.a, 0)
    with rasterio.open(out, "w", **profile) as ds:
        ds.write(data, 1)
    return out


def test_tile_partly_outside_dem_is_rejected_by_default(built, tmp_path):
    _, _, _, _, (pbf, dem, cfg, routes) = built
    partial = _shifted_dem(dem, tmp_path, "partial.tif", 0.0195)
    with pytest.raises(DemCoverageError, match=r"no data for part of the tile.*DEM covers only [0-9.]+%"):
        build_tile(TileConfig("p", pbf, partial, cfg.bounds), routes, str(tmp_path / "p_tile"))


def test_tile_fully_outside_dem_is_always_rejected(built, tmp_path):
    _, _, _, _, (pbf, dem, cfg, routes) = built
    far = _shifted_dem(dem, tmp_path, "far.tif", 1.0)
    with pytest.raises(DemCoverageError, match="DEM covers only 0.0%"):
        build_tile(TileConfig("f", pbf, far, cfg.bounds, min_dem_coverage=0.0), routes, str(tmp_path / "f_tile"))


def test_allow_partial_dem_fills_with_nearest_and_reports_fraction(built, tmp_path):
    _, _, stats, _, (pbf, dem, cfg, routes) = built
    partial = _shifted_dem(dem, tmp_path, "partial.tif", 0.0195)
    msgs = []
    cfg2 = TileConfig("p", pbf, partial, cfg.bounds, min_dem_coverage=0.0)
    st = build_tile(cfg2, routes, str(tmp_path / "p_tile"), progress=msgs.append)
    frac = st["dem_uncovered_fraction"]
    assert 0.0 < frac < 1.0
    assert any("warning" in m and "outside the elevation model" in m and f"{frac * 100:.1f}%" in m for m in msgs)
    meta = json.loads((tmp_path / "p_tile" / "tile.json").read_text())["terrain"]
    terrain = read_terrain(tmp_path / "p_tile", meta)
    assert np.isfinite(terrain).all()
    # The DEM ramp rises eastwards and ends west of the tile, so the uncovered western strip is flat
    # (copied from the nearest covered column) and the covered part keeps rising.
    k = int(frac * terrain.shape[1])
    assert k > 2
    # Filled cells copy covered heights from the western DEM edge only: the strip spans a few cm
    # (the ramp rises 1 cm per ~7 m pixel) instead of continuing the slope.
    fill = terrain[:, :k - 8]
    assert np.ptp(fill) < 0.2
    assert terrain[:, -1].mean() > terrain[:, k + 8].mean()  # the covered part still follows the ramp


def test_fully_covered_tile_reports_zero_uncovered(built):
    _, _, stats, _, _ = built
    assert stats["dem_uncovered_fraction"] == 0.0


def test_min_dem_coverage_threshold(built, tmp_path):
    _, _, _, _, (pbf, dem, cfg, routes) = built
    partial = _shifted_dem(dem, tmp_path, "partial.tif", 0.0195)
    cfg2 = TileConfig("p", pbf, partial, cfg.bounds, min_dem_coverage=0.01)
    st = build_tile(cfg2, routes, str(tmp_path / "p_tile"), progress=lambda m: None)
    assert st["dem_uncovered_fraction"] > 0


def test_min_dem_coverage_above_actual_is_rejected(built, tmp_path):
    _, _, _, _, (pbf, dem, cfg, routes) = built
    partial = _shifted_dem(dem, tmp_path, "partial.tif", 0.0195)
    cfg2 = TileConfig("p", pbf, partial, cfg.bounds, min_dem_coverage=0.999)
    with pytest.raises(DemCoverageError):
        build_tile(cfg2, routes, str(tmp_path / "p_tile"))


def test_gap_at_tile_centre_gives_sane_origin_height(built, tmp_path):
    import rasterio
    _, meta, _, _, (pbf, dem, cfg, routes) = built
    holed = str(tmp_path / "hole.tif")
    with rasterio.open(dem) as src:
        data, profile = src.read(1), src.profile
        r, c = src.index(LON0, LAT0)
    data[r - 5:r + 6, c - 5:c + 6] = -9999.0
    with rasterio.open(holed, "w", **profile) as ds:
        ds.write(data, 1)
    st = build_tile(TileConfig("h", pbf, holed, cfg.bounds, min_dem_coverage=0.0), routes, str(tmp_path / "h_tile"))
    assert st["dem_uncovered_fraction"] > 0
    h = json.loads((tmp_path / "h_tile" / "tile.json").read_text())["origin"]["orthometric_height"]
    assert 300 < h < 304


def test_min_dem_coverage_is_validated(built, tmp_path, capsys):
    from omniabus_importer.cli import main
    _, _, _, _, (pbf, dem, cfg, routes) = built
    for bad in (1.5, -0.1, float("nan")):
        with pytest.raises(ValueError, match="min_dem_coverage"):
            TileConfig("x", pbf, dem, cfg.bounds, min_dem_coverage=bad)
    assert main(["build-tile", "--pbf", pbf, "--dem", dem, "--ref", "99", "--id", "x", "--out", str(tmp_path / "x"),
                 "--min-dem-coverage", "2"]) == 2
    assert "within 0..1" in capsys.readouterr().err


def test_rejected_build_closes_the_dem(built, tmp_path, monkeypatch):
    from omniabus_importer import tile_build
    _, _, _, _, (pbf, dem, cfg, routes) = built
    far = _shifted_dem(dem, tmp_path, "far.tif", 1.0)
    closed = []
    real = tile_build.ElevationModel.close
    monkeypatch.setattr(tile_build.ElevationModel, "close", lambda self: (closed.append(1), real(self))[1])
    with pytest.raises(DemCoverageError):
        build_tile(TileConfig("f", pbf, far, cfg.bounds), routes, str(tmp_path / "f_tile"))
    assert closed
