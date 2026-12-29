"""DEM mirror (docs/dem-mirror.md): reads through the mirror are byte-identical to the source."""

import hashlib
import json
import shutil

import numpy as np
import pytest
from affine import Affine
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.transform import from_origin

from conftest import LAT0, LON0
from omniabus_importer import dem_mirror as dm
from omniabus_importer.climb import ClimbDem, climb_read
from omniabus_importer.cli import main
from omniabus_importer.dem_window import cut_dem_window
from omniabus_importer.grid import TileId, tile_xy

BLOCK = 300


def _tiles(z: int = 17) -> list[TileId]:
    x, y = (int(v) for v in tile_xy(LON0, LAT0, z))
    return [TileId(z, x, y), TileId(z, x + 1, y)]


@pytest.fixture
def origin(tmp_path, monkeypatch):
    """A BEV-like source: EPSG:3035, 1 m, half-pixel origin, rough float32 heights, -9999 nodata
    in one block, overviews (as in a COG)."""
    ex, ny = Transformer.from_crs(4326, 3035, always_xy=True).transform(LON0, LAT0)
    x0, y1 = round(ex) - 1000.5, round(ny) + 1000.5
    w = h = 2000
    rng = np.random.default_rng(7)
    data = (300.0 + np.add.outer(np.arange(h) * 0.01, np.arange(w) * 0.02)
            + rng.normal(0.0, 0.3, (h, w))).astype(np.float32)
    data[3 * BLOCK:4 * BLOCK, 3 * BLOCK:4 * BLOCK] = -9999.0  # block 3/3 (under the tiles) is all nodata
    path = tmp_path / "src" / "ALS_DTM.tif"
    path.parent.mkdir()
    with rasterio.open(path, "w", driver="GTiff", width=w, height=h, count=1, dtype="float32", crs="EPSG:3035",
                       transform=from_origin(x0, y1, 1.0, 1.0), nodata=-9999.0, tiled=True, blockxsize=256,
                       blockysize=256, compress="deflate") as ds:
        ds.write(data, 1)
        ds.build_overviews([2, 4, 8, 16, 32], Resampling.average)
    # Local test paths get the BEV licence (seeding refuses sources without a known licence).
    monkeypatch.setitem(dm.PROVENANCE, str(tmp_path), {"licence": "CC BY 4.0", "attribution": "test"})
    return str(path)


def _seed(tmp_path, origin, climb=True, block=BLOCK, manifest=None):
    out = tmp_path / "seed"
    r = dm.seed(out, manifest or dm.empty_manifest(), [dm.DemRead("t", [origin], _tiles())],
                [origin] if climb else [], block_px=block)
    return out, r


def _sha(p) -> str:
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def _mirror(tmp_path, out, m=None):
    return dm.DemMirror(m or json.loads((out / "dem-mirror.json").read_text()), tmp_path / "cache",
                        (out / "cdn").as_uri() + "/")


def test_window_through_the_mirror_is_byte_identical_without_the_source(tmp_path, origin):
    out, r = _seed(tmp_path, origin)
    st = r["stats"]
    assert st["blocks_new"] > 4 and st["blocks_empty"] == 1  # the nodata block is not stored
    cut_dem_window([origin], _tiles(), str(tmp_path / "direct.tif"))
    hidden = tmp_path / "hidden.tif"
    shutil.move(origin, hidden)  # the source is "down"
    mirror = _mirror(tmp_path, out)
    info = cut_dem_window([origin], _tiles(), str(tmp_path / "mirror.tif"), mirror=mirror, fallback=False)
    assert info["mirrored"] == 1
    assert _sha(tmp_path / "direct.tif") == _sha(tmp_path / "mirror.tif")
    assert mirror.fetched == st["blocks_new"] and not mirror.failed


def test_manifest_provenance_and_object_list(tmp_path, origin):
    out, r = _seed(tmp_path, origin)
    m = r["manifest"]
    (key, e), = m["sources"].items()
    assert key == origin and e["licence"] == "CC BY 4.0" and e["attribution"] == "test"
    assert e["block_px"] == BLOCK and e["width"] == 2000 and e["dtype"] == "float32" and e["nodata"] == -9999.0
    assert rasterio.crs.CRS.from_wkt(e["crs"]).to_epsg() == 3035
    keys = (out / "mirror.objects").read_text().split()
    doc = (out / "dem-mirror.json").read_bytes()
    assert f"{dm.DEM_PREFIX}{hashlib.sha256(doc).hexdigest()}.json" in keys  # its own provenance record
    for k in keys:  # content-addressed: every object hashes to its name
        assert k.rsplit("/", 1)[1].split(".")[0] == _sha(out / "cdn" / k)
    b = next(v for v in e["blocks"].values() if not v.get("empty"))
    with rasterio.open(out / "cdn" / f"{dm.DEM_PREFIX}{b['sha256']}.tif") as ds:
        assert ds.tags()["OMNIABUS_MIRROR_SOURCE"] == origin and ds.tags()["LICENSE"] == "CC BY 4.0"


def test_a_missing_block_falls_back_to_the_source_or_misses(tmp_path, origin):
    out, r = _seed(tmp_path, origin)
    m = r["manifest"]
    e = m["sources"][origin]
    del e["blocks"][sorted(k for k, v in e["blocks"].items() if not v.get("empty"))[0]]
    cut_dem_window([origin], _tiles(), str(tmp_path / "direct.tif"))
    info = cut_dem_window([origin], _tiles(), str(tmp_path / "fb.tif"), mirror=_mirror(tmp_path, out, m))
    assert info["mirrored"] == 0 and _sha(tmp_path / "direct.tif") == _sha(tmp_path / "fb.tif")
    with pytest.raises(dm.DemMirrorMiss):
        cut_dem_window([origin], _tiles(), str(tmp_path / "x.tif"), mirror=_mirror(tmp_path, out, m), fallback=False)


def test_a_corrupt_object_is_never_used(tmp_path, origin):
    out, r = _seed(tmp_path, origin)
    b = next(v for v in r["manifest"]["sources"][origin]["blocks"].values() if not v.get("empty"))
    obj = out / "cdn" / f"{dm.DEM_PREFIX}{b['sha256']}.tif"
    raw = bytearray(obj.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    obj.write_bytes(bytes(raw))
    mirror = _mirror(tmp_path, out)
    cut_dem_window([origin], _tiles(), str(tmp_path / "fb.tif"), mirror=mirror)
    assert mirror.failed == [f"{dm.DEM_PREFIX}{b['sha256']}.tif"]
    assert not (tmp_path / "cache" / dm.DEM_PREFIX / f"{b['sha256']}.tif").exists()
    cut_dem_window([origin], _tiles(), str(tmp_path / "direct.tif"))
    assert _sha(tmp_path / "direct.tif") == _sha(tmp_path / "fb.tif")


def test_climb_through_the_mirror_is_identical_without_the_source(tmp_path, origin):
    out, _r = _seed(tmp_path, origin)
    ll = Transformer.from_crs(3035, 4326, always_xy=True)
    with rasterio.open(origin) as ds:
        b = ds.bounds
        direct, _t, shape = climb_read(ds)
    xs = np.linspace(b.left + 50, b.right - 50, 40)
    lon, lat = ll.transform(xs, np.full_like(xs, b.top - 100))  # north of the nodata block
    h_direct, ok_direct = ClimbDem([origin]).heights(lon, lat)
    shutil.move(origin, tmp_path / "hidden.tif")
    mirror = _mirror(tmp_path, out)
    assert mirror.climb_array(origin, *map(int, shape.split("x"))).tobytes() == direct.tobytes()
    h_mirror, ok_mirror = ClimbDem([origin], mirror=mirror, fallback=False).heights(lon, lat)
    assert ok_direct.all() and np.array_equal(ok_direct, ok_mirror) and np.array_equal(h_direct, h_mirror)


def test_climb_mirror_only_skips_unmirrored_rasters(tmp_path, origin):
    out, _r = _seed(tmp_path, origin, climb=False)
    with rasterio.open(origin) as ds:
        b = ds.bounds
    lon, lat = Transformer.from_crs(3035, 4326, always_xy=True).transform([b.left + 500], [b.top - 500])
    _h, ok = ClimbDem([origin], mirror=_mirror(tmp_path, out), fallback=False).heights(lon, lat)
    assert not ok.any()
    _h, ok = ClimbDem([origin], mirror=_mirror(tmp_path, out)).heights(lon, lat)  # falls back
    assert ok.all()


def test_seed_is_incremental_and_refuses_a_changed_source(tmp_path, origin):
    out, r = _seed(tmp_path, origin)
    again = dm.seed(tmp_path / "again", r["manifest"], [dm.DemRead("t", [origin], _tiles())], [origin],
                    block_px=BLOCK)
    assert again["stats"]["blocks_new"] == again["stats"]["climb_new"] == 0
    assert again["manifest"] == r["manifest"]
    with rasterio.open(origin, "r+") as ds:
        ds.nodata = -1.0
    with pytest.raises(dm.DemMirrorError, match="differs"):
        dm.seed(tmp_path / "changed", r["manifest"], [dm.DemRead("t", [origin], _tiles())], block_px=BLOCK)


def test_prove_reports_identical_reads(tmp_path, origin):
    out, r = _seed(tmp_path, origin)
    recs = dm.prove(r["manifest"], (out / "cdn").as_uri() + "/", tmp_path / "prove",
                    [dm.DemRead("t", [origin], _tiles())], [origin])
    assert [x["same"] for x in recs] == [True, True]


def test_files_are_mirrored_and_verified(tmp_path, origin):
    f = tmp_path / "src" / "geoid.tif"
    f.write_bytes(b"geoid bytes")
    url = f.as_uri()
    sha = _sha(f)
    dm.PROVENANCE[url] = {"licence": "CC BY 4.0", "attribution": "geoid test"}
    try:
        r = dm.seed(tmp_path / "seed", dm.empty_manifest(), files={url: sha})
    finally:
        del dm.PROVENANCE[url]
    e = r["manifest"]["files"][url]
    assert e["key"] == f"{dm.FILE_PREFIX}{sha}.tif" and e["licence"] == "CC BY 4.0"
    mirror = _mirror(tmp_path, tmp_path / "seed")
    f.unlink()
    assert mirror.file(url, sha).read_bytes() == b"geoid bytes"
    assert mirror.file(url, "0" * 64) is None  # another pin is never served from the mirror


def test_manifest_is_validated(tmp_path):
    m = dm.empty_manifest()
    assert dm.check_manifest(m) is m
    for bad in ({**m, "format": "x"}, {**m, "format_version": 2}, {**m, "base_url": "https://x"},
                {**m, "files": {"u": {"sha256": "0" * 64, "size": 1, "key": "tiles/x"}}}):
        with pytest.raises(dm.DemMirrorError):
            dm.check_manifest(bad)


def test_committed_manifest_is_valid_and_unchanged_by_the_build_code():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    m = dm.load_manifest(root / "ci" / "dem-mirror.json")
    assert m["base_url"] == dm.DEFAULT_BASE_URL
    assert (root / "ci" / "dem-mirror.json").read_bytes() == dm.dump_manifest(m)  # canonical form
    for key in m["sources"]:
        dm.provenance(key)  # every mirrored source has a known licence


def test_cli_seed_plan_prove_and_dem_window(tmp_path, origin, capsys):
    tiles = [str(t) for t in _tiles()]
    # Seed through the library (the CLI takes its windows from build areas), then use the CLI.
    out, _r = _seed(tmp_path, origin)
    base = (out / "cdn").as_uri() + "/"
    shutil.copy(origin, tmp_path / "copy.tif")
    rc = main(["dem-window", "--tile", *tiles, "--src", origin, "--out", str(tmp_path / "a.tif"),
               "--mirror", str(out / "dem-mirror.json"), "--mirror-base", base, "--mirror-only",
               "--mirror-cache", str(tmp_path / "c")])
    assert rc == 0 and "1 of 1 source(s) from the mirror" in capsys.readouterr().out
    rc = main(["dem-window", "--tile", *tiles, "--src", str(tmp_path / "copy.tif"), "--out", str(tmp_path / "b.tif"),
               "--mirror", str(out / "dem-mirror.json"), "--mirror-base", base, "--mirror-only"])
    assert rc == 3
    cut_dem_window([origin], _tiles(), str(tmp_path / "direct.tif"))
    assert _sha(tmp_path / "a.tif") == _sha(tmp_path / "direct.tif")


def test_build_windows_match_the_build_plan():
    from pathlib import Path
    from omniabus_importer import build_plan as bp
    root = Path(__file__).resolve().parents[1]
    ws = dm.build_windows(root / "ci" / "build-areas.toml", ["linz"])
    cfg = bp.load_areas(root / "ci" / "build-areas.toml")
    entries = bp.chunk_entries(bp.plan(cfg, areas=["linz"]), cfg)
    assert [w.label for w in ws] == [f"linz:{e['chunk']}" for e in entries]
    assert all(" ".join(str(t) for t in w.tiles) == e["context"] for w, e in zip(ws, entries))


def test_bases_are_tried_in_order(tmp_path, origin):
    out, r = _seed(tmp_path, origin, climb=False)
    empty = tmp_path / "empty"
    empty.mkdir()
    mirror = dm.DemMirror(r["manifest"], tmp_path / "cache", [empty.as_uri() + "/", (out / "cdn").as_uri() + "/"])
    info = cut_dem_window([origin], _tiles(), str(tmp_path / "m.tif"), mirror=mirror, fallback=False)
    assert info["mirrored"] == 1 and not mirror.failed


def test_cut_off_and_broken_downloads_are_retried(tmp_path, origin, monkeypatch):
    import http.client
    import io
    out, r = _seed(tmp_path, origin, climb=False)
    b = next(v for v in r["manifest"]["sources"][origin]["blocks"].values() if not v.get("empty"))
    key = f"{dm.DEM_PREFIX}{b['sha256']}.tif"
    body = (out / "cdn" / key).read_bytes()
    answers = [http.client.IncompleteRead(b"x"), io.BytesIO(body[:10]), io.BytesIO(body)]

    def fake_urlopen(req, timeout=None):
        a = answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a
    monkeypatch.setattr(dm.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(dm.time, "sleep", lambda s: None)
    mirror = dm.DemMirror(r["manifest"], tmp_path / "cache", "https://cdn.invalid/")
    assert mirror._fetch(key, b["sha256"], b["size"]).read_bytes() == body and not answers


def test_incremental_seed_does_not_read_climb_rasters_again(tmp_path, origin, monkeypatch):
    import omniabus_importer.climb as climb
    _out, r = _seed(tmp_path, origin)
    monkeypatch.setattr(climb, "climb_read", lambda *a, **k: pytest.fail("read again"))
    again = dm.seed(tmp_path / "again", r["manifest"], climb_sources=[origin])
    assert again["stats"]["climb_new"] == 0


def test_a_base_that_keeps_failing_is_skipped(tmp_path, origin, monkeypatch):
    out, r = _seed(tmp_path, origin, climb=False)
    calls = []

    def hang(req, timeout=None):
        calls.append(req.full_url)
        raise TimeoutError("timed out")
    monkeypatch.setattr(dm.urllib.request, "urlopen", hang)
    monkeypatch.setattr(dm.time, "sleep", lambda s: None)
    mirror = dm.DemMirror(r["manifest"], tmp_path / "cache", "https://cdn.invalid/")
    blocks = [v for v in r["manifest"]["sources"][origin]["blocks"].values() if not v.get("empty")]
    for b in blocks[:5]:
        assert mirror._fetch(f"{dm.DEM_PREFIX}{b['sha256']}.tif", b["sha256"], b["size"]) is None
    assert len(calls) == dm.BASE_FAILURES_MAX * dm.FETCH_ATTEMPTS, "no requests while the base rests"
    # After the rest it is half-open: one more failed object (one object's attempts) rests it again.
    now = [dm.time.monotonic() + dm.BASE_COOLDOWN_S + 1]
    monkeypatch.setattr(dm.time, "monotonic", lambda: now[0])
    calls.clear()
    for b in blocks[:3]:
        assert mirror._fetch(f"{dm.DEM_PREFIX}{b['sha256']}.tif", b["sha256"], b["size"]) is None
    assert len(calls) == dm.FETCH_ATTEMPTS, "a half-open base costs one object, not two"
    # After the next rest the base is asked again and a success brings it fully back.
    body = {f"https://cdn.invalid/{dm.DEM_PREFIX}{b['sha256']}.tif": (out / "cdn" / dm.DEM_PREFIX / f"{b['sha256']}.tif")
            for b in blocks}
    import io
    monkeypatch.setattr(dm.urllib.request, "urlopen", lambda req, timeout=None: io.BytesIO(body[req.full_url].read_bytes()))
    now[0] += dm.BASE_COOLDOWN_S + 1
    b = blocks[5]
    assert mirror._fetch(f"{dm.DEM_PREFIX}{b['sha256']}.tif", b["sha256"], b["size"]) is not None
    assert mirror._base_failures["https://cdn.invalid/"] == 0


def test_manifest_keys_and_base_are_strict():
    m = dm.empty_manifest()
    sha = "a" * 64
    for key in (f"{dm.FILE_PREFIX}{sha}.tif", f"{dm.FILE_PREFIX}{sha}"):
        dm.check_manifest({**m, "files": {"u": {"sha256": sha, "size": 1, "key": key}}})
    for key in (f"{dm.FILE_PREFIX}../../heads/1/x.json", f"{dm.FILE_PREFIX}{'b' * 64}.tif"):
        with pytest.raises(dm.DemMirrorError):
            dm.check_manifest({**m, "files": {"u": {"sha256": sha, "size": 1, "key": key}}})
    for base in ("http://cdn.omniabus.org/", "file:///tmp/", "https://cdn.omniabus.org"):
        with pytest.raises(dm.DemMirrorError):
            dm.check_manifest({**m, "base_url": base})


def _quadrants(origin, tmp_path, seam=1150):
    """Split the origin raster into 4 rasters of the same grid at a seam that is not on the
    block grid (like BEV's 50 km tiles; order: the one with the tiles first)."""
    with rasterio.open(origin) as src:
        data, t, prof = src.read(1), src.transform, src.profile
    out = []
    for name, (c0, c1, r0, r1) in (("nw", (0, seam, 0, seam)), ("ne", (seam, 2000, 0, seam)),
                                   ("sw", (0, seam, seam, 2000)), ("se", (seam, 2000, seam, 2000))):
        win = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)
        p = tmp_path / "src" / f"q_{name}.tif"
        with rasterio.open(p, "w", **dict(prof, width=c1 - c0, height=r1 - r0,
                                           transform=rasterio.windows.transform(win, t))) as ds:
            ds.write(data[r0:r1, c0:c1], 1)
        out.append(str(p))
    return out


def test_a_window_across_four_sources_is_byte_identical_through_the_mirror(tmp_path, origin):
    quads = _quadrants(origin, tmp_path)
    r = dm.seed(tmp_path / "seed", dm.empty_manifest(), [dm.DemRead("t", quads, _tiles())], block_px=BLOCK)
    m = r["manifest"]
    assert set(m["sources"]) == set(quads), "every source the window touches is mirrored"
    cut_dem_window(quads, _tiles(), str(tmp_path / "direct.tif"))
    cut_dem_window([origin], _tiles(), str(tmp_path / "single.tif"))
    with rasterio.open(tmp_path / "direct.tif") as a, rasterio.open(tmp_path / "single.tif") as b:
        assert a.bounds == b.bounds and np.array_equal(a.read(1), b.read(1)), "the seam leaves no gap or shift"
    # One source not mirrored: it is read directly, the others from the mirror; same bytes.
    mixed = json.loads(json.dumps(m))
    del mixed["sources"][quads[3]]
    info = cut_dem_window(quads, _tiles(), str(tmp_path / "mixed.tif"), mirror=_mirror(tmp_path, tmp_path / "seed", mixed))
    assert info["mirrored"] == 3 and _sha(tmp_path / "mixed.tif") == _sha(tmp_path / "direct.tif")
    for q in quads:
        shutil.move(q, q + ".hidden")
    info = cut_dem_window(quads, _tiles(), str(tmp_path / "mirror.tif"), mirror=_mirror(tmp_path, tmp_path / "seed"),
                          fallback=False)
    assert info["mirrored"] == 4 and _sha(tmp_path / "mirror.tif") == _sha(tmp_path / "direct.tif")


def test_a_source_away_from_the_window_changes_nothing(tmp_path, origin):
    """Adding the neighbouring tiles to an area leaves the windows that do not reach them
    byte-identical (their tiles are not rebuilt differently)."""
    with rasterio.open(origin) as src:
        prof, t = src.profile, src.transform
    far = tmp_path / "src" / "far.tif"
    with rasterio.open(far, "w", **dict(prof, width=500, height=500, transform=t @ Affine.translation(5000, 0))) as ds:
        ds.write(np.full((500, 500), 1.0, np.float32), 1)
    cut_dem_window([origin], _tiles(), str(tmp_path / "one.tif"))
    cut_dem_window([origin, str(far)], _tiles(), str(tmp_path / "two.tif"))
    assert _sha(tmp_path / "one.tif") == _sha(tmp_path / "two.tif")
    r = dm.seed(tmp_path / "seed", dm.empty_manifest(), [dm.DemRead("t", [origin, str(far)], _tiles())],
                block_px=BLOCK)
    assert r["manifest"]["sources"][str(far)]["blocks"] == {}, "no block of a source the window misses"
    info = cut_dem_window([origin, str(far)], _tiles(), str(tmp_path / "m.tif"),
                          mirror=_mirror(tmp_path, tmp_path / "seed"), fallback=False)
    assert info["mirrored"] == 2 and _sha(tmp_path / "m.tif") == _sha(tmp_path / "one.tif")


def test_overlapping_sources_first_wins_through_the_mirror(tmp_path, origin):
    """BEV neighbours overlap by one pixel: the first raster's values win, also through the
    mirror (here the second raster differs in the shared column)."""
    with rasterio.open(origin) as src:
        data, t, prof = src.read(1), src.transform, src.profile
    seam = 1150
    paths = []
    for name, c0, c1, bump in (("w", 0, seam + 1, 0.0), ("e", seam, 2000, 100.0)):  # column `seam` in both
        win = rasterio.windows.Window(c0, 0, c1 - c0, 2000)
        p = tmp_path / "src" / f"o_{name}.tif"
        with rasterio.open(p, "w", **dict(prof, width=c1 - c0, transform=rasterio.windows.transform(win, t))) as ds:
            d = data[:, c0:c1].copy()
            d[d != -9999.0] += bump
            ds.write(d, 1)
        paths.append(str(p))
    cut_dem_window(paths, _tiles(), str(tmp_path / "direct.tif"))
    cut_dem_window([origin], _tiles(), str(tmp_path / "single.tif"))
    with rasterio.open(tmp_path / "direct.tif") as a, rasterio.open(tmp_path / "single.tif") as b:
        col = int(round((t.c + seam * t.a - a.transform.c) / a.transform.a))
        assert np.array_equal(a.read(1)[:, col], b.read(1)[:, col]), "the shared column comes from the first raster"
    dm.seed(tmp_path / "seed", dm.empty_manifest(), [dm.DemRead("t", paths, _tiles())], block_px=BLOCK)
    for q in paths:
        shutil.move(q, q + ".hidden")
    info = cut_dem_window(paths, _tiles(), str(tmp_path / "mirror.tif"), mirror=_mirror(tmp_path, tmp_path / "seed"),
                          fallback=False)
    assert info["mirrored"] == 2 and _sha(tmp_path / "mirror.tif") == _sha(tmp_path / "direct.tif")
