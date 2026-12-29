"""ci/build-areas.toml: the DEM rasters of every area cover every chunk's DEM window.

BEV ALS DTM tiles are named by their south-west corner in EPSG:3035
(…_CRS3035RES50000mN<north>E<east>.tif: 50001 x 50001 pixels of 1 m centred on whole metres, so
the raster spans <east> - 0.5 … <east> + 50000.5 and neighbours overlap by one pixel; checked
against data.bev.gv.at on 2026-12-29). The test takes the 50 km square inside it.
The window of a chunk is its z11 cell's decided tiles (the cell plus margin rings) +
DEFAULT_MARGIN_M, as `dem-window` reads it (dem_mirror.build_windows).
"""

import re
from pathlib import Path

from rasterio.crs import CRS
from rasterio.warp import transform_bounds

from omniabus_importer import dem_mirror as dm
from omniabus_importer.dem_window import DEFAULT_MARGIN_M, tiles_bounds

ROOT = Path(__file__).resolve().parents[1]
NAME = re.compile(r"CRS3035RES(\d+)mN(\d+)E(\d+)\.tif$")


def _extent(src: str):
    m = NAME.search(src)
    assert m, f"{src}: not a BEV ALS DTM tile name"
    size, n, e = (int(v) for v in m.groups())
    return e, n, e + size, n + size  # left, bottom, right, top


def _axis(lo: float, hi: float, step: float) -> list[float]:
    """lo, lo + step, … and always hi itself (the far edge is checked too)."""
    n = int((hi - lo) // step)
    return [lo + i * step for i in range(n + 1)] + ([hi] if lo + n * step < hi else [])


def _uncovered(box, extents, step=100.0) -> int:
    """Grid points (every `step` m, edges included) of `box` outside every extent."""
    left, bottom, right, top = box
    return sum(1 for y in _axis(bottom, top, step) for x in _axis(left, right, step)
               if not any(a <= x <= c and b <= y <= d for a, b, c, d in extents))


def test_coverage_check_sees_a_strip_at_the_far_edges():
    inside = [(0.0, 0.0, 1000.0, 1000.0)]
    assert _uncovered((0.0, 0.0, 1000.0, 1000.0), inside) == 0
    assert _uncovered((0.0, 0.0, 1050.0, 1000.0), inside) > 0, "a 50 m strip in the east"
    assert _uncovered((0.0, 0.0, 1000.0, 1050.0), inside) > 0, "a 50 m strip in the north"


def test_every_chunk_window_lies_inside_the_area_rasters():
    for w in dm.build_windows(ROOT / "ci" / "build-areas.toml", ["all"]):
        extents = [_extent(s) for s in w.sources]
        left, bottom, right, top = transform_bounds(CRS.from_epsg(4326), CRS.from_epsg(3035),
                                                    *tiles_bounds(w.tiles), densify_pts=64)
        m = DEFAULT_MARGIN_M + 2.0
        box = (left - m, bottom - m, right + m, top + m)
        assert _uncovered(box, extents) == 0, f"{w.label}: DEM window {box} not covered by {w.sources}"


def test_area_rasters_exist_in_the_catalogue_list():
    """The catalogue lists every BEV tile of the release (they are read weekly); an area may only
    name those, so a typo cannot slip in."""
    import tomllib
    cat = tomllib.loads((ROOT / "ci" / "catalogue.toml").read_text(encoding="utf-8"))
    known = {s for c in cat["country"] for s in c.get("dem", [])}
    areas = tomllib.loads((ROOT / "ci" / "build-areas.toml").read_text(encoding="utf-8"))
    for a in areas["area"]:
        for s in a["dem"]:
            if "data.bev.gv.at" in s:
                assert s in known, f"area {a['id']}: {s} is not a tile of the BEV release"
