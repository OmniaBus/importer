"""Performance guards for dense build cells (c003 = Linz centre: ~10^5 buildings and road segments).

Not timings of a whole build (a synthetic town large enough to hurt would make the suite slow);
instead each guard pins one mechanism that made the dense cell run out of memory or time, with
inputs where the old way is many times over its budget and the current one far below it:
- the DEM window is loaded with a bounded memory peak per raster cell (tracemalloc: exact, not timed);
- lamp wall rays and nearest-road lookups use an index, not a walk over every building/segment.
"""

import time
import tracemalloc

import numpy as np
import rasterio
import shapely
from rasterio.transform import from_origin
from shapely.geometry import LineString, box

from omniabus_importer import street_lights
from omniabus_importer.elevation import ElevationModel
from omniabus_importer.nearest import NearestEdge
from omniabus_importer.styles import LINZ

# Bytes of memory peak per DEM cell while the model is set up (float32 raster with 20 % nodata):
# 17.8 today; a float64 copy + the EDT distance array + a full fancy-indexed copy took 49.4.
DEM_PEAK_PER_CELL = 24.0


def test_dem_load_memory_peak_per_cell(tmp_path):
    n = 1500
    rng = np.random.default_rng(0)
    data = (300 + rng.random((n, n)) * 10).astype(np.float32)
    data[:, : n // 5] = -9999.0
    path = tmp_path / "dem.tif"
    with rasterio.open(path, "w", driver="GTiff", width=n, height=n, count=1, dtype="float32", crs="EPSG:4326",
                       transform=from_origin(14.0, 48.3, 1e-5, 1e-5), nodata=-9999.0) as ds:
        ds.write(data, 1)
    del data
    tracemalloc.start()
    try:
        m = ElevationModel(str(path))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    m.close()
    assert peak / (n * n) < DEM_PEAK_PER_CELL


def _elapsed(fn):
    t = time.perf_counter()
    out = fn()
    return time.perf_counter() - t, out


def test_wall_rays_of_a_long_lit_street_among_many_houses():
    """~20 000 houses (100 000 wall vertices), a 30 km lit street: ~2000 wall rays. Intersecting
    each with the union of all houses took ~8 s here (and > 20 min on the c003 cell)."""
    houses = [box(x, z, x + 9, z + 12) for x in np.arange(0, 3000, 11.0) for z in np.arange(0, 3000, 40.0)]
    walls = street_lights.Walls(shapely.union_all(houses))
    line = np.array([[0, 26.0], [3000, 26.0], [3000, 66.0], [0, 66.0]] * 5)
    took, (lamps, _) = _elapsed(lambda: street_lights.suspended_along(line, 6.0, walls, LINZ.lighting))
    assert len(lamps) > 100
    assert took < 2.0


def test_nearest_road_of_many_points():
    """20 000 points against 150 000 road segments: `shortest_line` against the road union took ~12 s."""
    rng = np.random.default_rng(0)
    roads = shapely.union_all([LineString(np.column_stack([np.linspace(0, 3000, 1500), np.full(1500, z) + rng.random(1500)]))
                               for z in range(0, 3000, 30)])
    pts = shapely.points(rng.random((20000, 2)) * 3000)
    took, q = _elapsed(lambda: NearestEdge(roads).nearest_xy(pts))
    assert q.shape == (20000, 2)
    assert took < 3.0
