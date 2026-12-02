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


def test_sampling_outside_the_raster_clamps_to_the_edge(ramp_dem):
    """Known limitation (reported): out-of-extent points get the edge value instead of an error/nodata."""
    assert ramp_dem.sample(20.0, 48.05)[0] == pytest.approx(99.0)
    assert ramp_dem.sample(10.0, 48.05)[0] == pytest.approx(0.0)
