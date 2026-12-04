"""Region-level behaviour of build_region: route splitting, atomic output, early failures, limits."""

import json

import numpy as np
import pytest

from omniabus_importer.geo import EnuFrame
from omniabus_importer.grid import TileId
from omniabus_importer.osm_routes import find_routes
from conftest import read_meta
from omniabus_importer.tile_build import (MIN_PIECE_LENGTH, OWNER_TOLERANCE, RegionConfig, RegionError, _Owners,
                                          _source, _split_route, build_region, region_tiles_for_routes)

# A 2 x 2 block of z17 tiles; the working frame sits on their common corner.
Z = 17
TILES = [TileId(Z, x, y) for x in (70741, 70742) for y in (45398, 45399)]
CORNER_LON, CORNER_LAT = TILES[3].corners()[0]  # NW corner of (70742, 45399) = the shared corner
WORK = EnuFrame(CORNER_LON, CORNER_LAT, 0.0)
OWNERS = _Owners(WORK, TILES)


def _p(x, z):
    return np.array([x, 0.0, z], float)


def _route(*xz):
    return np.array([_p(x, z) for x, z in xz])


def _owner_id(i):
    t = TILES[i]
    return (t.x, t.y)


def _check_pieces(pieces, pts):
    """Pieces chain up (shared split points), keep every source vertex and lie in their owner."""
    for (_, a, _), (_, b, _) in zip(pieces, pieces[1:]):
        assert np.array_equal(a[-1], b[0])
    srcs = [s for k, (_, _, src) in enumerate(pieces) for s in (src if k == 0 else src[1:])]
    assert srcs == sorted(srcs) and set(srcs) == set(range(len(pts)))
    for k, (o, p, _) in enumerate(pieces):
        # Route vertices inside a piece belong to its tile; split points (first/last) may lie up
        # to OWNER_TOLERANCE on either side of the edge.
        inner = np.array(p[1:-1]).reshape(-1, 3)
        assert (OWNERS(inner) == o).all()
        assert k > 0 or OWNERS(np.array(p[:1]))[0] == o
        assert k < len(pieces) - 1 or OWNERS(np.array(p[-1:]))[0] == o


def test_split_straight_east_west():
    pts = _route((-100, -50), (100, -50))  # north of the corner: west tile -> east tile
    pieces = _split_route(pts, OWNERS)
    assert [_owner_id(o) for o, _, _ in pieces] == [(70741, 45398), (70742, 45398)]
    split = pieces[0][1][-1]
    assert abs(split[0]) < 0.05 and split[2] == pytest.approx(-50)  # on the meridian through the corner
    _check_pieces(pieces, pts)


def test_split_north_south_with_reentry():
    pts = _route((50, -100), (50, 100), (50, -80))  # south, then back north
    pieces = _split_route(pts, OWNERS)
    assert [_owner_id(o) for o, _, _ in pieces] == [(70742, 45398), (70742, 45399), (70742, 45398)]
    assert [s for s in pieces[1][2]] == [0, 1, 1]  # turn vertex 1 lives in the middle piece
    _check_pieces(pieces, pts)


def test_split_vertex_exactly_on_edge_makes_no_tiny_piece():
    lon_edge_x = WORK.to_godot(CORNER_LON, CORNER_LAT + 0.0005)[0]
    pts = _route((-100, -60), (lon_edge_x, -60), (100, -60))
    pieces = _split_route(pts, OWNERS)
    assert len(pieces) == 2
    for _, p, _ in pieces:
        assert sum(np.linalg.norm(np.diff(np.array(p), axis=0), axis=1)) >= MIN_PIECE_LENGTH
    _check_pieces(pieces, pts)


def test_split_through_corner_merges_the_clipped_piece():
    """A diagonal through (almost) the shared corner clips a third tile for a few mm only."""
    d = 0.002
    pts = _route((-100 + d, -100), (100 + d, 100))  # NW -> SE, passing the corner 1.4 mm off
    pieces = _split_route(pts, OWNERS)
    assert 2 <= len(pieces) <= 3
    for _, p, _ in pieces:
        assert sum(np.linalg.norm(np.diff(np.array(p), axis=0), axis=1)) >= MIN_PIECE_LENGTH
    assert np.array_equal(pieces[0][1][0], pts[0]) and np.array_equal(pieces[-1][1][-1], pts[-1])
    for (_, a, _), (_, b, _) in zip(pieces, pieces[1:]):
        assert np.array_equal(a[-1], b[0])


def test_split_tiny_first_piece_is_dropped():
    pts = _route((-0.01, -50), (100, -50))  # starts 1 cm west of the edge
    pieces = _split_route(pts, OWNERS)
    assert len(pieces) == 1 and _owner_id(pieces[0][0]) == (70742, 45398)
    assert np.array_equal(pieces[0][1][0], pts[0]) and pieces[0][2][0] == 0


def test_split_rejects_bad_routes():
    with pytest.raises(RegionError, match="at least two points"):
        _split_route(_route((0, 0)), OWNERS)
    with pytest.raises(RegionError, match="leaves the region"):
        _split_route(_route((-100, -50), (-5000, -50)), OWNERS)
    with pytest.raises(RegionError, match="leaves the region"):
        _split_route(_route((-5000, -50), (100, -50)), OWNERS)


def test_split_precision():
    pts = _route((-100, 30), (100, 30))
    (_, a, _), _ = _split_route(pts, OWNERS)
    split = a[-1]
    lo, hi = split - [OWNER_TOLERANCE, 0, 0], split + [OWNER_TOLERANCE, 0, 0]
    assert OWNERS(lo[None])[0] != OWNERS(hi[None])[0]


def test_source_provenance(tmp_path):
    f = tmp_path / "x.tif"
    f.write_bytes(b"abc")
    local = _source("dem", str(f), "CC-BY-4.0")
    assert local["file"] == "x.tif" and len(local["sha256"]) == 64 and "url" not in local
    remote = _source("dem", "/vsicurl/https://example.org/dtm.tif?X-Signature=secret", "CC-BY-4.0")
    assert remote == {"id": "dem", "url": "/vsicurl/https://example.org/dtm.tif", "license": "CC-BY-4.0"}
    assert _source("dem", "https://example.org/a.tif?token=1", "x")["url"] == "https://example.org/a.tif"
    assert _source("dem", "/vsicurl/https://user:pw@example.org:8443/a.tif#frag", "x")["url"] == \
        "/vsicurl/https://example.org:8443/a.tif"
    assert _source("dem", "s3://key:secret@bucket/dtm.tif", "x")["url"] == "s3://bucket/dtm.tif"
    assert _source("dem", "/vsis3/bucket/dtm.tif?x=1", "x")["url"] == "/vsis3/bucket/dtm.tif"


def test_region_limits(town, flat_dem):
    routes = find_routes(town, "99")
    tiles = region_tiles_for_routes(routes, Z, 0)
    with pytest.raises(RegionError, match="more than the limit"):
        RegionConfig("t", town, flat_dem, tiles, max_tiles=len(tiles) - 1)
    with pytest.raises(RegionError, match="zoom"):
        RegionConfig("t", town, flat_dem, [TileId(18, 0, 0)])
    with pytest.raises(RegionError, match="zoom"):
        RegionConfig("t", town, flat_dem, [TileId(11, 0, 0)])


def _cfg(town, dem, **kw):
    routes = find_routes(town, "99")
    return RegionConfig("t", town, dem, region_tiles_for_routes(routes, Z, 0), geoid=0.0, samples=33, **kw), routes


def test_rebuild_replaces_the_region_atomically(town, flat_dem, tmp_path):
    cfg, routes = _cfg(town, flat_dem)
    out = tmp_path / "o" / "region"
    build_region(cfg, routes, str(out))
    (out / "17" / "1" / "2").mkdir(parents=True)  # stale leftovers of an older, bigger region
    (out / "17" / "1" / "2" / "tile.json.zst").write_bytes(b"old")
    build_region(cfg, routes, str(out))
    assert not (out / "17" / "1").exists()
    assert sorted(p.name for p in out.parent.iterdir()) == ["region"]  # no partial/old dirs left behind
    m = json.loads((out / "manifest.json").read_text())
    files = {str(p.relative_to(out)) for p in out.rglob("*.zst")}
    assert files == {f"{k}/{p}" for k, t in m["tiles"].items() for p in (v["file"] for v in t["parts"].values())}


def test_failed_build_keeps_the_previous_region(town, flat_dem, tmp_path):
    cfg, routes = _cfg(town, flat_dem)
    out = tmp_path / "o" / "region"
    build_region(cfg, routes, str(out))
    before = {str(p.relative_to(out)): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    far = RegionConfig("t", town, flat_dem, [TileId(Z, 0, 0)], geoid=0.0, samples=33)
    with pytest.raises(RegionError):
        build_region(far, routes, str(out))
    after = {str(p.relative_to(out)): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    assert after == before and sorted(p.name for p in out.parent.iterdir()) == ["region"]


def test_refuses_to_replace_a_foreign_directory(town, flat_dem, tmp_path):
    cfg, routes = _cfg(town, flat_dem)
    out = tmp_path / "data"
    out.mkdir()
    (out / "precious.txt").write_text("keep me")
    with pytest.raises(RegionError, match="not a region directory"):
        build_region(cfg, routes, str(out))
    assert (out / "precious.txt").read_text() == "keep me"
    build_region(cfg, routes, str(tmp_path / "empty"))  # an empty or missing directory is fine
    (tmp_path / "empty2").mkdir()
    build_region(cfg, routes, str(tmp_path / "empty2"))


def test_missing_spawn_fails_before_writing_anything(town, flat_dem, tmp_path, monkeypatch):
    cfg, routes = _cfg(town, flat_dem)
    from omniabus_importer import tile_build
    written = []
    monkeypatch.setattr(tile_build, "_part", lambda *a, **k: written.append(a) or {})
    no_stops = [r.__class__(**{**r.__dict__, "stops": []}) for r in routes]
    with pytest.raises(RegionError, match="no spawn point"):
        build_region(cfg, no_stops, str(tmp_path / "x"))
    assert not written and not (tmp_path / "x").exists()


def test_split_tiny_last_piece_and_two_tiny_first_pieces():
    pts = _route((-100, -50), (0.01, -50))  # ends 1 cm east of the edge
    pieces = _split_route(pts, OWNERS)
    assert len(pieces) == 1 and _owner_id(pieces[0][0]) == (70741, 45398)
    assert np.array_equal(pieces[0][1][-1], pts[-1]) and pieces[0][2][-1] == 1
    # Starts 1 cm NW of the shared corner: clips two tiles for ~1 cm each before the third.
    pts = _route((-0.007, -0.007), (0.007, 0.007), (80, 80))
    pieces = _split_route(pts, OWNERS)
    assert len(pieces) == 1 and _owner_id(pieces[0][0]) == (70742, 45399)
    assert np.array_equal(pieces[0][1][0], pts[0]) and np.array_equal(pieces[0][1][-1], pts[-1])


def test_source_location_edge_cases():
    assert _source("d", "https://h/a.tif;jsessionid=S?x=1", "x")["url"] == "https://h/a.tif"
    assert _source("d", "/vsicurl?url=https%3A%2F%2Fu%3Ap%40h%2Fa.tif%3Ftoken%3D1&use_head=no", "x")["url"] == \
        "/vsicurl?url=https://h/a.tif"
    assert _source("d", "https://h:notaport/a.tif", "x")["url"] == "https://"
    with pytest.raises(RegionError, match="cannot read"):
        _source("d", "/nonexistent/x.pbf", "x")


def test_tile_cap_is_checked_before_creating_tiles(town):
    from omniabus_importer.grid import tiles_covering
    with pytest.raises(ValueError, match="more than the limit"):
        tiles_covering((9.0, 46.0, 17.0, 49.0), 17, 8, max_tiles=64)
    routes = find_routes(town, "99")
    with pytest.raises(RegionError, match="more than the limit"):
        region_tiles_for_routes(routes, Z, 8, max_tiles=10)


def test_spawn_falls_back_to_the_next_route_with_a_stop(town, flat_dem, tmp_path):
    cfg, routes = _cfg(town, flat_dem)
    first = routes[0].__class__(**{**routes[0].__dict__, "stops": [], "relation_id": 1})
    build_region(cfg, [first, *routes], str(tmp_path / "o"))
    m = json.loads((tmp_path / "o" / "manifest.json").read_text())
    assert m["lines"][0]["stops"] == [] and m["lines"][1]["stops"]
    first_stop = m["lines"][1]["stops"][0]
    owner = next(k for k in m["tiles"] if any(st["osm_id"] == first_stop for st in read_meta(tmp_path / "o", k)["stops"]))
    assert m["spawn"]["tile"] == owner


def test_refuses_a_directory_with_a_foreign_manifest(town, flat_dem, tmp_path):
    cfg, routes = _cfg(town, flat_dem)
    out = tmp_path / "app"
    out.mkdir()
    (out / "manifest.json").write_text('{"name": "my web app"}')
    (out / "index.html").write_text("<html></html>")
    with pytest.raises(RegionError, match="not a region directory"):
        build_region(cfg, routes, str(out))
    assert (out / "index.html").exists()


def test_out_containing_the_cwd_is_refused_and_symlinks_are_followed(town, flat_dem, tmp_path, monkeypatch):
    cfg, routes = _cfg(town, flat_dem)
    here = tmp_path / "here"
    (here / "sub").mkdir(parents=True)
    monkeypatch.chdir(here / "sub")
    for out in (".", "..", str(here)):
        with pytest.raises(RegionError, match="current directory"):
            build_region(cfg, routes, out)
    target = tmp_path / "target"
    link = tmp_path / "link"
    build_region(cfg, routes, str(target))
    link.symlink_to(target)
    build_region(cfg, routes, str(link))
    assert link.is_symlink() and (target / "manifest.json").is_file()
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith(".")) == []


def test_swap_failure_rolls_back(town, flat_dem, tmp_path, monkeypatch):
    import pathlib
    cfg, routes = _cfg(town, flat_dem)
    out = tmp_path / "o" / "region"
    build_region(cfg, routes, str(out))
    before = (out / "manifest.json").read_bytes()
    real = pathlib.Path.rename

    def flaky(self, target):
        if self.name.startswith(".region.partial-") and not self.name.endswith(".old"):
            raise OSError("disk on fire")
        return real(self, target)
    monkeypatch.setattr(pathlib.Path, "rename", flaky)
    with pytest.raises(OSError, match="disk on fire"):
        build_region(cfg, routes, str(out))
    assert (out / "manifest.json").read_bytes() == before
    assert sorted(p.name for p in out.parent.iterdir()) == ["region"]


def test_leftover_work_dirs_are_kept_and_an_orphaned_region_is_reported(town, flat_dem, tmp_path):
    cfg, routes = _cfg(town, flat_dem)
    parent = tmp_path / "o"
    out = parent / "region"
    build_region(cfg, routes, str(out))
    other = parent / ".regionx.partial-1"  # another region's work dir (and glob-like names) are untouched
    other.mkdir()
    (parent / ".region.partial-2").mkdir()  # maybe a build that is still running: kept
    build_region(cfg, routes, str(out))
    assert other.is_dir() and (parent / ".region.partial-2").is_dir()
    # Killed between the two renames: the old region only survives in the .old dir.
    orphan = parent / ".region.partial-3.old"
    out.rename(orphan)
    with pytest.raises(RegionError, match="interrupted build left the previous region"):
        build_region(cfg, routes, str(out))
    assert (orphan / "manifest.json").is_file() and not out.exists()
    brackets = parent / "a[b]"
    build_region(cfg, routes, str(brackets))  # glob metacharacters in the name are harmless
    assert (brackets / "manifest.json").is_file() and other.is_dir()


def test_failed_cleanup_of_the_old_region_is_a_warning(town, flat_dem, tmp_path, monkeypatch):
    from omniabus_importer import tile_build
    cfg, routes = _cfg(town, flat_dem)
    out = tmp_path / "o" / "region"
    build_region(cfg, routes, str(out))
    real = tile_build.shutil.rmtree

    def stubborn(path, *a, **k):
        if str(path).endswith(".old"):
            raise OSError("busy")
        return real(path, *a, **k)
    monkeypatch.setattr(tile_build.shutil, "rmtree", stubborn)
    msgs = []
    build_region(cfg, routes, str(out), progress=msgs.append)
    assert (out / "manifest.json").is_file() and any("could not be removed" in m for m in msgs)


def test_region_must_be_compact(town, flat_dem):
    with pytest.raises(RegionError, match="compact"):
        RegionConfig("t", town, flat_dem, [TileId(17, 0, 0), TileId(17, 131071, 131071)])


def test_local_virtual_paths_do_not_leak_directories(tmp_path):
    assert _source("d", "/vsigzip//home/me/secret/dem.tif.gz", "x")["url"] == "/vsigzip/dem.tif.gz"
    assert _source("d", "/vsizip/vsigzip//home/me/a.zip/dem.tif", "x")["url"] == "/vsizip/vsigzip/dem.tif"
    f = tmp_path / "dem.tif"
    f.write_bytes(b"x")
    local = _source("d", f"file://{f}", "x")
    assert local["file"] == "dem.tif" and "sha256" in local and "url" not in local


def test_cli_reports_input_errors_without_traceback(town, flat_dem, tmp_path, capsys):
    from omniabus_importer.cli import main
    base = ["build-region", "--pbf", town, "--ref", "99", "--id", "t", "--zoom", "17", "--buffer-tiles", "0"]
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "x.txt").write_text("x")
    cases = [
        ([*base, "--dem", flat_dem, "--geoid-constant", "0", "--out", str(foreign)], "not a region directory"),
        ([*base, "--dem", str(tmp_path / "missing.tif"), "--geoid-constant", "0", "--out", str(tmp_path / "a")],
         "elevation model"),
        ([*base, "--dem", flat_dem, "--geoid", str(tmp_path / "missing.tif"), "--out", str(tmp_path / "b")],
         "geoid model"),
        ([*base, "--dem", flat_dem, "--geoid-constant", "nan", "--out", str(tmp_path / "c")], "geoid model"),
    ]
    for argv, msg in cases:
        assert main(argv) == 2, argv
        err = capsys.readouterr().err
        assert "error:" in err and msg in err and "Traceback" not in err


def test_region_dir_gets_normal_permissions(town, flat_dem, tmp_path):
    import os
    cfg, routes = _cfg(town, flat_dem)
    out = tmp_path / "o" / "region"
    build_region(cfg, routes, str(out))
    sibling = tmp_path / "o" / "plain"
    sibling.mkdir()
    assert (out.stat().st_mode & 0o777) == (sibling.stat().st_mode & 0o777)
    build_region(cfg, routes, str(out))  # also after a rebuild (swap)
    assert (out.stat().st_mode & 0o777) == (sibling.stat().st_mode & 0o777)
    assert os.access(out, os.R_OK | os.X_OK)


def test_region_dir_with_foreign_files_is_not_replaced(town, flat_dem, tmp_path):
    cfg, routes = _cfg(town, flat_dem)
    out = tmp_path / "o" / "region"
    build_region(cfg, routes, str(out))
    (out / "notes.txt").write_text("mine")
    with pytest.raises(RegionError, match="not a region directory"):
        build_region(cfg, routes, str(out))
    assert (out / "notes.txt").read_text() == "mine"


def test_part_and_samples_limits(town, flat_dem, tmp_path, monkeypatch):
    from omniabus_importer import tile_build
    with pytest.raises(RegionError, match="samples"):
        RegionConfig("t", town, flat_dem, [TileId(Z, 70741, 45398)], samples=tile_build.MAX_SAMPLES + 2)
    monkeypatch.setattr(tile_build, "MAX_PART_RAW_SIZE", 100)
    cfg, routes = _cfg(town, flat_dem)
    with pytest.raises(RegionError, match="more than the 100"):
        build_region(cfg, routes, str(tmp_path / "x"))
    assert not (tmp_path / "x").exists()


def _holey_dem(path):
    """300 m everywhere except a nodata block right under the fixture town's line."""
    import rasterio
    from rasterio.transform import from_origin
    from conftest import LAT0, LON0
    data = np.full((400, 400), 300.0, np.float32)
    data[190:210, 195:205] = -9999.0  # LON0/LAT0 is pixel (200, 200); smaller than a z17 tile
    with rasterio.open(path, "w", driver="GTiff", width=400, height=400, count=1, dtype="float32", crs="EPSG:4326",
                       transform=from_origin(LON0 - 0.02, LAT0 + 0.02, 0.0001, 0.0001), nodata=-9999.0) as ds:
        ds.write(data, 1)
    return str(path)


def test_elevation_model_fills_nodata_but_reports_it(tmp_path):
    from conftest import LAT0, LON0
    from omniabus_importer.elevation import ElevationModel
    dem = ElevationModel(_holey_dem(tmp_path / "holey.tif"))
    try:
        assert dem.sample(LON0, LAT0)[0] == pytest.approx(300.0)
        assert not dem.covered(LON0, LAT0)[0] and dem.covered(LON0 - 0.015, LAT0 + 0.015)[0]
    finally:
        dem.close()


def test_nodata_under_roads_and_stops_is_filled_when_allowed(town, tmp_path):
    dem = _holey_dem(tmp_path / "holey.tif")
    routes = find_routes(town, "99")
    tiles = region_tiles_for_routes(routes, Z, 0)
    with pytest.raises(RegionError, match="covers only"):
        build_region(RegionConfig("t", town, dem, tiles, geoid=0.0, samples=33), routes, str(tmp_path / "strict"))
    out = tmp_path / "o"
    build_region(RegionConfig("t", town, dem, tiles, geoid=0.0, samples=33, min_dem_coverage=0.0), routes, str(out))
    m = json.loads((out / "manifest.json").read_text())
    ys = []
    for k in m["tiles"]:
        meta = read_meta(out, k)
        ys += [p[1] for r in meta["routes"] for p in r["points"]] + [s["position"][1] for s in meta["stops"]]
    assert ys and all(280.0 < y < 310.0 for y in ys)  # ~300 m minus the curvature drop, never the -9999 marker
