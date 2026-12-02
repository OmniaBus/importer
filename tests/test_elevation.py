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
