import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
import zstandard
from affine import Affine
from rasterio.transform import from_origin

from omniabus_importer.catalogue import build_catalogue
from omniabus_importer.catalogue_scan import scan_extract
from omniabus_importer.cli import main
from omniabus_importer.climb import ClimbDem, climb_of, resample_chain, variant_climbs
from conftest import LAT0, LON0, OsmBuilder
from test_catalogue import SNAP, decode, line_osm, town

FIXTURES = Path(__file__).parent / "fixtures" / "climb"
PX = 0.0001  # degrees per pixel of the synthetic rasters (~7.4 m east, ~11 m north at 48.3°)


def e6(lon: float, lat: float) -> tuple[int, int]:
    return round(lat * 1e6), round(lon * 1e6)


def raster(path, data, west=LON0 - 0.01, north=LAT0 + 0.01, px=PX, nodata=None) -> str:
    data = np.asarray(data, np.float32)
    with rasterio.open(path, "w", driver="GTiff", width=data.shape[1], height=data.shape[0], count=1,
                       dtype="float32", crs="EPSG:4326", transform=from_origin(west, north, px, px),
                       nodata=nodata) as ds:
        ds.write(data, 1)
    return str(path)


def ramp(tmp_path, name="ramp.tif", per_px=1.0, **kw) -> str:
    """Rises `per_px` metres per pixel eastwards; covers LON0-0.01 .. LON0+0.03, LAT0±0.01."""
    return raster(tmp_path / name, np.tile(np.arange(400) * per_px, (200, 1)), **kw)


def east(x0: float, x1: float, lat: float = LAT0) -> list[tuple[int, int]]:
    """A chain due east from LON0+x0 to LON0+x1 (degrees), a node every 0.001°."""
    n = round(abs(x1 - x0) / 0.001)
    return [e6(LON0 + x0 + (x1 - x0) * i / n, lat) for i in range(n + 1)]


def test_resample_chain_spacing_and_ends():
    chain = east(0.0, 0.01)  # ~741 m
    lon, lat = resample_chain(chain, 50.0)
    assert lon.size == 16  # 15 steps of ~49 m, both ends included
    assert lon[0] == pytest.approx(LON0) and lon[-1] == pytest.approx(LON0 + 0.01)
    assert np.allclose(lat, LAT0)
    assert np.allclose(np.diff(lon), 0.01 / 15)
    assert resample_chain(chain[:1])[0].size == 0
    assert resample_chain([chain[0], chain[0]])[0].size == 0  # no length


def test_climb_of_sums_only_gains():
    assert climb_of([0, 5, 3, 10, 10, 2]) == 12
    assert climb_of([7]) == 0


def test_variant_climbs_up_down_gap_and_unknown(tmp_path):
    dem = ClimbDem([ramp(tmp_path)])
    up = east(0.0, 0.01)  # 100 pixels east: 100 m up
    down = up[::-1]
    # Two chains with a gap: 50 m up each; the 100 m between them is not climbed.
    gap = [east(0.0, 0.005), east(0.015, 0.02)]
    outside = east(0.02, 0.05)  # leaves the raster at LON0+0.03
    got = variant_climbs([[up], [down], gap, [outside], [], [up[:1]]], dem)
    assert got[0] == 100
    assert got[1] == 0
    assert got[2] == 100
    assert got[3] is None, "a partly covered path has no climb"
    assert got[4] is None and got[5] is None, "no path, no climb"


def test_the_first_raster_with_data_wins(tmp_path):
    flat = np.full((200, 400), 500.0)
    flat[:, 200:] = -9999.0  # nodata east of LON0+0.01
    first = raster(tmp_path / "flat.tif", flat, nodata=-9999.0)
    second = ramp(tmp_path)
    got = variant_climbs([[east(-0.005, 0.005)], [east(0.015, 0.025)], [east(-0.005, 0.025)]],
                         ClimbDem([first, second]))
    assert got[0] == 0, "flat where the first raster has data"
    assert got[1] == 100, "the second raster where the first is nodata"
    # Across the seam: flat at 500 m, then the ramp from ~200 m up to ~350 m; the drop at the
    # seam is not climbed.
    assert got[2] == 150


def test_rasters_away_from_the_samples_are_not_read(tmp_path, monkeypatch):
    far = raster(tmp_path / "far.tif", np.zeros((10, 10)), west=LON0 + 1.0)
    reads = []
    orig = rasterio.io.DatasetReader.read

    def spy(self, *a, **kw):
        reads.append(self.name)
        return orig(self, *a, **kw)

    monkeypatch.setattr(rasterio.io.DatasetReader, "read", spy)
    assert variant_climbs([[east(0.0, 0.01)]], ClimbDem([far, ramp(tmp_path)])) == [100]
    assert reads == [str(tmp_path / "ramp.tif")]


def test_averaging_removes_small_bumps(tmp_path):
    """A 1 m-ish raster with ±1 m bumps on every other pixel: read point by point it climbs
    every bump; averaged to ~32 m only the ramp is left."""
    base = np.tile(np.arange(4000) * 0.1, (60, 1))  # 0.1 m per pixel up
    bumps = np.where((np.arange(4000) // 2) % 2 == 0, 1.0, -1.0)
    path = raster(tmp_path / "bumpy.tif", base + bumps, west=LON0 - 0.001, north=LAT0 + 0.0003, px=0.00001)
    chain = [east(0.0, 0.03)]  # 3000 pixels = 300 m up over ~2.2 km
    raw = variant_climbs([chain], ClimbDem([path], resolution_m=0.5), step=1.0)[0]
    smooth = variant_climbs([chain], ClimbDem([path], resolution_m=32.0))[0]
    assert raw > 1000
    assert smooth == pytest.approx(300, abs=5)


def test_climb_dem_arguments():
    with pytest.raises(ValueError):
        ClimbDem([])
    with pytest.raises(ValueError):
        ClimbDem(["x.tif"], resolution_m=0)


def line38():
    fix = json.loads((FIXTURES / "line38.json").read_text(encoding="utf-8"))
    return fix, [[[tuple(p) for p in c] for c in v["chains"]] for v in fix["variants"]]


def test_line_38_climbs_about_40_m(tmp_path):
    """MVP line 38 on the BEV DTM averaged to 32 m (CLAUDE.md: "~40 m climb"). The 1 m model,
    read every 25 m, gives 51 m / 9 m."""
    fix, variants = line38()
    d = fix["dem"]
    path = tmp_path / "bev32.tif"
    data = np.asarray(d["dm"], np.float32) / 10
    with rasterio.open(path, "w", driver="GTiff", width=data.shape[1], height=data.shape[0], count=1,
                       dtype="float32", crs=d["crs"], transform=Affine(*d["transform"])) as ds:
        ds.write(data, 1)
    got = dict(zip([v["relation"] for v in fix["variants"]], variant_climbs(variants, ClimbDem([str(path)]))))
    assert got == {32260: 47, 1148636: 9}  # Rudolfstraße -> Jäger im Tal climbs; the way back mostly descends


def test_catalogue_writes_climb_m(tmp_path):
    b = OsmBuilder()
    town(b)
    line_osm(b)
    scan = scan_extract(b.write(tmp_path / "town.osm.pbf"))
    # The route runs 0..600 m east of LON0 (~0.0081°): 81 pixels, 0.5 m each = 40.5 m.
    dem = ClimbDem([ramp(tmp_path, per_px=0.5)])
    doc = decode_country(build_catalogue([scan], snapshot=SNAP, dem=dem))
    climbs = {v["relation"]: v.get("climb_m") for v in doc["lines"][0]["variants"]}
    assert climbs == {500: 40, 501: 0}
    plain = decode_country(build_catalogue([scan], snapshot=SNAP))
    assert all("climb_m" not in v for v in plain["lines"][0]["variants"]), "no terrain, no field"


def decode_country(cat) -> dict:
    name = next(n for n in cat.files if n.endswith(".AT.json.zst"))
    return json.loads(zstandard.ZstdDecompressor().decompress(cat.files[name]))


@pytest.mark.filterwarnings("ignore::rasterio.errors.NotGeoreferencedWarning")
def test_cli_dem(tmp_path, capsys):
    b = OsmBuilder()
    town(b)
    line_osm(b)
    pbf = b.write(tmp_path / "town.osm.pbf")
    out = tmp_path / "o"
    assert main(["catalogue", "--pbf", pbf, "--out", str(out), "--snapshot", SNAP,
                 "--dem", ramp(tmp_path, per_px=0.5), "--dem-resolution", "10"]) == 0
    assert "climb_m for 2 of 2 variants" in capsys.readouterr().out
    doc = decode(next(out.glob("*.AT.json.zst")))
    assert [v["climb_m"] for v in doc["lines"][0]["variants"]] == [40, 0]
    assert main(["catalogue", "--pbf", pbf, "--out", str(out), "--snapshot", SNAP,
                 "--dem", "x.tif", "--dem-resolution", "0"]) == 2
    capsys.readouterr()
    assert main(["catalogue", "--pbf", pbf, "--out", str(out), "--snapshot", SNAP,
                 "--dem", str(tmp_path / "missing.tif")]) == 2
    assert "error: terrain raster" in capsys.readouterr().err
    nocrs = tmp_path / "nocrs.tif"
    with rasterio.open(nocrs, "w", driver="GTiff", width=4, height=4, count=1, dtype="float32") as ds:
        ds.write(np.zeros((4, 4), np.float32), 1)
    assert main(["catalogue", "--pbf", pbf, "--out", str(out), "--snapshot", SNAP, "--dem", str(nocrs)]) == 2
    assert "has no CRS" in capsys.readouterr().err
