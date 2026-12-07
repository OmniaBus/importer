import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from conftest import LAT0, LON0
from omniabus_importer.cli import main
from omniabus_importer.dem_window import DemWindowError, cut_dem_window, tiles_bounds
from omniabus_importer.grid import TileId, tile_xy


def _tiles(z: int = 17) -> list[TileId]:
    x, y = (int(v) for v in tile_xy(LON0, LAT0, z))
    return [TileId(z, x, y), TileId(z, x + 1, y)]


def _raster(path, crs, x0, y1, px, w, h, base=0.0) -> str:
    data = (base + np.arange(w * h, dtype=np.float32).reshape(h, w))
    with rasterio.open(path, "w", driver="GTiff", width=w, height=h, count=1, dtype="float32", crs=crs,
                       transform=from_origin(x0, y1, px, px), nodata=-9999.0) as ds:
        ds.write(data, 1)
    return str(path)


def test_window_covers_tiles_plus_margin_and_keeps_source_values(flat_dem, tmp_path):
    tiles = _tiles()
    out = tmp_path / "w.tif"
    info = cut_dem_window([flat_dem], tiles, str(out), margin_m=100.0)
    w, s, e, n = tiles_bounds(tiles)
    with rasterio.open(out) as ds, rasterio.open(flat_dem) as src:
        b = ds.bounds
        # ~100 m margin: ~0.0009 deg of latitude, more in longitude.
        assert b.left < w - 0.0012 and b.right > e + 0.0012 and b.bottom < s - 0.0008 and b.top > n + 0.0008
        assert ds.res == src.res and ds.crs == src.crs and ds.profile["compress"] == "deflate"
        # Same pixel grid, no resampling: the window equals the source cells it covers.
        win = rasterio.windows.from_bounds(*b, transform=src.transform)
        assert np.array_equal(ds.read(1), src.read(1, window=win.round_offsets().round_lengths()))
    assert info["covered_fraction"] == 1.0
    assert not (tmp_path / "w.tif.partial").exists()


def test_two_sources_are_mosaicked_like_one(flat_dem, tmp_path):
    with rasterio.open(flat_dem) as src:
        data, t, prof = src.read(1), src.transform, src.profile
    halves = []
    for i, cols in enumerate((slice(0, 200), slice(200, 400))):
        p = tmp_path / f"half{i}.tif"
        win = rasterio.windows.Window(cols.start, 0, 200, data.shape[0])
        prof2 = dict(prof, width=200, transform=rasterio.windows.transform(win, t))
        with rasterio.open(p, "w", **prof2) as ds:
            ds.write(data[:, cols], 1)
        halves.append(str(p))
    tiles = _tiles()
    cut_dem_window([flat_dem], tiles, str(tmp_path / "one.tif"))
    cut_dem_window(halves, tiles, str(tmp_path / "two.tif"))
    with rasterio.open(tmp_path / "one.tif") as a, rasterio.open(tmp_path / "two.tif") as b:
        assert a.bounds == b.bounds and np.array_equal(a.read(1), b.read(1))


def test_projected_source_gets_a_metric_margin(tmp_path):
    # A small EPSG:3035 raster around the fixture origin (~E 4 640 000, N 2 800 000), 10 m pixels.
    from pyproj import Transformer
    ex, ny = Transformer.from_crs(4326, 3035, always_xy=True).transform(LON0, LAT0)
    src = _raster(tmp_path / "laea.tif", "EPSG:3035", ex - 3000, ny + 3000, 10.0, 600, 600)
    out = tmp_path / "w.tif"
    info = cut_dem_window([src], _tiles(), str(out), margin_m=50.0)
    left, bottom, right, top = info["bounds"]
    # Snapped to the 10 m grid of the source.
    assert all(abs((v - (ex - 3000)) / 10.0 - round((v - (ex - 3000)) / 10.0)) < 1e-6 for v in (left, right))
    with rasterio.open(out) as ds:
        assert ds.crs.to_epsg() == 3035 and ds.res == (10.0, 10.0)


def test_partly_covered_window_keeps_nodata(tmp_path):
    # Source ends in the middle of the region: the rest is nodata, the coverage says so.
    src = _raster(tmp_path / "part.tif", "EPSG:4326", LON0 - 0.02, LAT0 + 0.02, 0.0001, 200, 400)
    info = cut_dem_window([src], _tiles(z=15), str(tmp_path / "w.tif"))
    assert 0.0 < info["covered_fraction"] < 1.0


def test_nan_nodata_counts_as_uncovered(tmp_path):
    p = tmp_path / "nan.tif"
    data = np.full((400, 400), np.nan, np.float32)
    data[:, :200] = 300.0
    with rasterio.open(p, "w", driver="GTiff", width=400, height=400, count=1, dtype="float32", crs="EPSG:4326",
                       transform=from_origin(LON0 - 0.02, LAT0 + 0.02, 0.0001, 0.0001), nodata=float("nan")) as ds:
        ds.write(data, 1)
    info = cut_dem_window([str(p)], _tiles(z=15), str(tmp_path / "w.tif"))
    assert 0.0 < info["covered_fraction"] < 1.0


@pytest.mark.parametrize("case", ["no-sources", "crs", "no-overlap", "margin", "no-tiles", "grid", "south-up"])
def test_errors(flat_dem, tmp_path, case):
    tiles = _tiles()
    if case == "no-sources":
        args = ([], tiles)
    elif case == "crs":
        other = _raster(tmp_path / "o.tif", "EPSG:3035", 4_640_000, 2_800_000, 1.0, 10, 10)
        args = ([flat_dem, other], tiles)
    elif case == "no-overlap":
        far = _raster(tmp_path / "far.tif", "EPSG:4326", 10.0, 45.0, 0.001, 10, 10)
        args = ([far], tiles)
    elif case == "margin":
        with pytest.raises(DemWindowError):
            cut_dem_window([flat_dem], tiles, str(tmp_path / "w.tif"), margin_m=float("nan"))
        return
    elif case == "grid":
        # Same CRS and resolution, shifted by half a pixel: would be resampled.
        shifted = _raster(tmp_path / "s.tif", "EPSG:4326", LON0 - 0.02 + 0.00005, LAT0 + 0.02, 0.0001, 50, 50)
        args = ([flat_dem, shifted], tiles)
    elif case == "south-up":
        p = tmp_path / "su.tif"
        with rasterio.open(p, "w", driver="GTiff", width=10, height=10, count=1, dtype="float32", crs="EPSG:4326",
                           transform=rasterio.Affine(0.0001, 0, LON0, 0, 0.0001, LAT0)) as ds:
            ds.write(np.zeros((10, 10), np.float32), 1)
        args = ([str(p)], tiles)
    else:
        args = ([flat_dem], [])
    with pytest.raises(DemWindowError):
        cut_dem_window(*args, str(tmp_path / "w.tif"))
    assert not (tmp_path / "w.tif").exists()


def test_cli_dem_window(town, flat_dem, tmp_path, capsys):
    out = tmp_path / "w.tif"
    rc = main(["dem-window", "--pbf", town, "--ref", "99", "--zoom", "17", "--buffer-tiles", "0",
               "--src", flat_dem, "--out", str(out)])
    assert rc == 0 and out.is_file()
    assert "100.0 % covered" in capsys.readouterr().out


def test_cli_dem_window_errors(town, flat_dem, tmp_path, capsys):
    assert main(["dem-window", "--pbf", town, "--ref", "nope", "--src", flat_dem, "--out", str(tmp_path / "a.tif")]) == 1
    far = _raster(tmp_path / "far.tif", "EPSG:4326", 10.0, 45.0, 0.001, 10, 10)
    assert main(["dem-window", "--pbf", town, "--ref", "99", "--src", far, "--out", str(tmp_path / "b.tif")]) == 2
    assert main(["dem-window", "--pbf", town, "--ref", "99", "--max-tiles", "1", "--src", flat_dem,
                 "--out", str(tmp_path / "c.tif")]) == 2
    assert "error:" in capsys.readouterr().err


def test_cli_dem_window_for_tiles(flat_dem, tmp_path, capsys):
    from omniabus_importer.grid import tiles_covering
    from conftest import LAT0, LON0
    tiles = [str(t) for t in tiles_covering((LON0 - 0.001, LAT0 - 0.001, LON0 + 0.001, LAT0 + 0.001), 17)]
    out = tmp_path / "t.tif"
    assert main(["dem-window", "--tile", *tiles, "--src", flat_dem, "--out", str(out)]) == 0 and out.is_file()
    assert f"for {len(tiles)} tiles" in capsys.readouterr().out
    assert main(["dem-window", "--src", flat_dem, "--out", str(out)]) == 2
    assert main(["dem-window", "--tile", "14/1", "--src", flat_dem, "--out", str(out)]) == 2
    assert "error:" in capsys.readouterr().err
