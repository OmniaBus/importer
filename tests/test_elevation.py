import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from omniabus_importer.elevation import ElevationModel, profile_along


@pytest.fixture
def ramp_dem(tmp_path):
    """Synthetic DEM: height rises 1 m per pixel eastwards (EPSG:4326, 0.001 deg pixels)."""
    path = tmp_path / "ramp.tif"
    data = np.tile(np.arange(100, dtype=np.float32), (100, 1))
    with rasterio.open(path, "w", driver="GTiff", width=100, height=100, count=1, dtype="float32",
                       crs="EPSG:4326", transform=from_origin(14.0, 48.1, 0.001, 0.001)) as ds:
        ds.write(data, 1)
    return ElevationModel(str(path))


def test_bilinear_sampling(ramp_dem):
    # Pixel centre of column 10 is at lon 14.0105.
    assert ramp_dem.sample(14.0105, 48.05)[0] == pytest.approx(10.0)
    assert ramp_dem.sample(14.0110, 48.05)[0] == pytest.approx(10.5)


def test_profile_ascent_and_grade(ramp_dem):
    pts = [(14.0105, 48.05), (14.0905, 48.05)]  # 80 pixels east: 80 m rise over ~5.95 km
    prof = profile_along(pts, ramp_dem, step=10.0)
    assert prof.total_ascent == pytest.approx(80.0, abs=1.0)
    assert prof.max_grade() == pytest.approx(80.0 / prof.distance[-1], rel=0.05)


def test_nodata_value_is_exposed(tmp_path):
    path = tmp_path / "nd.tif"
    with rasterio.open(path, "w", driver="GTiff", width=4, height=4, count=1, dtype="float32", crs="EPSG:4326",
                       transform=from_origin(14.0, 48.1, 0.001, 0.001), nodata=-9999.0) as ds:
        ds.write(np.full((4, 4), 5.0, np.float32), 1)
    m = ElevationModel(str(path))
    assert m.nodata == -9999.0
    m.close()


def test_projected_dem_is_reprojected_from_wgs84(tmp_path):
    """Heights in a metric CRS (like the BEV EPSG:3035 tiles) must be found via lon/lat."""
    from pyproj import Transformer
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True).transform(14.3, 48.3)
    path = tmp_path / "laea.tif"
    data = np.tile(np.arange(200, dtype=np.float32), (200, 1))  # +1 m per 10 m pixel eastwards
    with rasterio.open(path, "w", driver="GTiff", width=200, height=200, count=1, dtype="float32",
                       crs="EPSG:3035", transform=from_origin(x - 1000, y + 1000, 10.0, 10.0)) as ds:
        ds.write(data, 1)
    m = ElevationModel(str(path))
    assert m.sample(14.3, 48.3)[0] == pytest.approx(99.5, abs=0.1)  # centre column
    m.close()


def test_sampling_outside_the_raster_still_clamps_but_is_reported_uncovered(ramp_dem):
    """sample() keeps clamping (bit-identical heights); covered() tells which points are real data."""
    assert ramp_dem.sample(20.0, 48.05)[0] == pytest.approx(99.0)
    assert ramp_dem.sample(10.0, 48.05)[0] == pytest.approx(0.0)
    lon = [14.05, 20.0, 10.0, 14.05, 14.05]
    lat = [48.05, 48.05, 48.05, 50.0, 40.0]
    assert ramp_dem.covered(lon, lat).tolist() == [True, False, False, False, False]


def test_covered_includes_the_raster_border(ramp_dem):
    # Extent is lon 14.0..14.1, lat 48.0..48.1; the edge half-pixel counts as covered.
    assert ramp_dem.covered([14.0001, 14.0999], [48.0001, 48.0999]).tolist() == [True, True]


def test_covered_excludes_nodata_cells(tmp_path):
    path = tmp_path / "hole.tif"
    data = np.full((10, 10), 5.0, np.float32)
    data[4:6, 4:6] = -9999.0
    with rasterio.open(path, "w", driver="GTiff", width=10, height=10, count=1, dtype="float32", crs="EPSG:4326",
                       transform=from_origin(14.0, 48.1, 0.001, 0.001), nodata=-9999.0) as ds:
        ds.write(data, 1)
    m = ElevationModel(str(path))
    # Inside the hole and on its bilinear fringe -> uncovered; far away -> covered.
    assert m.covered([14.0045, 14.0035, 14.0085], [48.0955, 48.0955, 48.0955]).tolist() == [False, False, True]
    m.close()


def test_covered_excludes_nan_cells(tmp_path):
    path = tmp_path / "nan.tif"
    data = np.full((6, 6), 5.0, np.float32)
    data[2, 2] = np.nan
    with rasterio.open(path, "w", driver="GTiff", width=6, height=6, count=1, dtype="float32", crs="EPSG:4326",
                       transform=from_origin(14.0, 48.1, 0.001, 0.001)) as ds:
        ds.write(data, 1)
    m = ElevationModel(str(path))
    assert m.covered([14.0025], [48.0975]).tolist() == [False]
    m.close()


def test_covered_handles_non_finite_coordinates_and_nan_nodata(tmp_path):
    path = tmp_path / "nannd.tif"
    data = np.full((6, 6), 5.0, np.float32)
    data[0, 0] = np.nan
    with rasterio.open(path, "w", driver="GTiff", width=6, height=6, count=1, dtype="float32", crs="EPSG:4326",
                       transform=from_origin(14.0, 48.1, 0.001, 0.001), nodata=np.nan) as ds:
        ds.write(data, 1)
    m = ElevationModel(str(path))
    got = m.covered([float("nan"), float("inf"), 14.0045, 14.0005], [48.05, 48.05, 48.0955, 48.0995])
    assert got.tolist() == [False, False, True, False]
    m.close()


def _float64_reference(data: np.ndarray, nodata) -> np.ndarray:
    """The heights the model held before it kept float32 rasters: a float64 copy, every nodata/NaN
    cell replaced by its nearest valid cell (scipy's tie-break)."""
    from scipy.ndimage import distance_transform_edt
    d = data.astype(np.float64)
    bad = ~np.isfinite(d) | ((d == nodata) if nodata is not None else False)
    _, (ri, ci) = distance_transform_edt(bad, return_indices=True)
    return d[ri, ci]


@pytest.mark.parametrize("nodata", [-9999.0, None, float(np.finfo(np.float32).min), 1e39])
def test_float32_raster_samples_like_the_float64_copy(tmp_path, nodata):
    rng = np.random.default_rng(7)
    data = (300.0 + rng.random((40, 50)) * 50.0).astype(np.float32)
    data[5:12, 3:9] = np.nan
    if nodata is not None and nodata != 1e39:
        data[20:31, 30:47] = nodata
        data[0, :] = nodata
    m = ElevationModel.from_array(data, from_origin(14.0, 48.1, 0.001, 0.001), rasterio.crs.CRS.from_epsg(4326),
                                  nodata)
    assert m._data.dtype == np.float32
    assert np.isnan(data[5, 3])  # from_array leaves the caller's array alone
    ref = _float64_reference(data, None if nodata == 1e39 else nodata)
    assert np.array_equal(m._data.astype(np.float64), ref)
    lon = 14.0 + rng.random(5000) * 0.05
    lat = 48.1 - rng.random(5000) * 0.04
    ref_m = ElevationModel.from_array(ref, from_origin(14.0, 48.1, 0.001, 0.001), rasterio.crs.CRS.from_epsg(4326))
    got = m.sample(lon, lat)
    assert got.dtype == np.float64
    assert np.array_equal(got, ref_m.sample(lon, lat))
