"""Cut the DEM window a region needs out of large (usually remote) rasters.

`build-region` reads its DEM into memory as a whole, so a CI build cannot pass the 6.5 GB BEV
ALS DTM tiles directly. `cut_dem_window` reads only the window that covers the region's tiles
(plus a margin) from one or more rasters of the same grid — local files or GDAL virtual paths
such as `/vsicurl/https://…` (cloud-optimised GeoTIFFs are read by range requests) — and writes
it as a local tiled, compressed GeoTIFF in the sources' CRS and resolution, without resampling.
Several sources are mosaicked (first one wins where they overlap): a region may straddle the
edge of two 50 km BEV tiles.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np
import rasterio
from rasterio.merge import merge
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds

from . import __version__
from .grid import TileId

if TYPE_CHECKING:
    from .dem_mirror import DemMirror

Progress = Callable[[str], None]

# Margin around the tiles (metres): bilinear sampling at the tile edge and the carving of
# roads, embankments and tunnels just outside it read a little beyond the tiles.
DEFAULT_MARGIN_M = 250.0


class DemWindowError(ValueError):
    pass


def tiles_bounds(tiles: Sequence[TileId]) -> tuple[float, float, float, float]:
    """Geodetic bounds (west, south, east, north) of the union of `tiles`."""
    if not tiles:
        raise DemWindowError("no tiles")
    b = [t.bounds() for t in tiles]
    return (min(v[0] for v in b), min(v[1] for v in b), max(v[2] for v in b), max(v[3] for v in b))


def _gdal_env() -> dict:
    """GDAL options for remote reads: no directory listing per open, retries; a project
    User-Agent unless the caller set one (servers such as BEV's reject requests without)."""
    env = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "GDAL_HTTP_MAX_RETRY": "5",
           "GDAL_HTTP_RETRY_DELAY": "2", "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.tiff"}
    if not os.environ.get("GDAL_HTTP_USERAGENT"):
        env["GDAL_HTTP_USERAGENT"] = f"omniabus-importer/{__version__} (+https://github.com/OmniaBus/importer)"
    return env


def snapped_bounds(crs, transform, res, tiles: Sequence[TileId],
                   margin_m: float = DEFAULT_MARGIN_M) -> tuple[float, float, float, float]:
    """(left, bottom, right, top) in `crs` of the window `cut_dem_window` reads for `tiles`:
    their geodetic bounds (densified), plus `margin_m`, snapped outwards to the pixel grid given
    by `transform` and `res`. The DEM mirror (dem_mirror.py) computes its blocks with this too."""
    if not margin_m >= 0.0:
        raise DemWindowError("margin must be >= 0")
    west, south, east, north = tiles_bounds(tiles)
    # Densified: tile edges are not straight lines in a projected CRS.
    left, bottom, right, top = transform_bounds("EPSG:4326", crs, west, south, east, north, densify_pts=64)
    if crs.is_geographic:
        # ~111 km per degree of latitude; longitude degrees shrink towards the poles.
        m_lat = margin_m / 111_000.0
        m_lon = m_lat / max(math.cos(math.radians(max(abs(south), abs(north)))), 0.01)
        left, bottom, right, top = left - m_lon, bottom - m_lat, right + m_lon, top + m_lat
    else:
        left, bottom, right, top = left - margin_m, bottom - margin_m, right + margin_m, top + margin_m
    # Snap outwards to the pixel grid (no resampling: merge aligns to it).
    t = transform
    rx, ry = res
    left = t.c + math.floor((left - t.c) / rx) * rx
    right = t.c + math.ceil((right - t.c) / rx) * rx
    top = t.f - math.floor((t.f - top) / ry) * ry
    bottom = t.f - math.ceil((t.f - bottom) / ry) * ry
    return left, bottom, right, top


def cut_dem_window(sources: Sequence[str], tiles: Sequence[TileId], out: str,
                   margin_m: float = DEFAULT_MARGIN_M, progress: Progress | None = None,
                   mirror: "DemMirror | None" = None, fallback: bool = True) -> dict:
    """Write the part of `sources` that covers `tiles` (+ `margin_m`) to the GeoTIFF `out`.

    The window is snapped outwards to the pixel grid of the first source. Raises DemWindowError
    if the sources differ in CRS or resolution, or none of them overlaps the window. Cells no
    source covers stay nodata (`build-region` checks coverage itself). Returns a summary.

    With a `mirror` (dem_mirror.DemMirror), a source the mirror holds the whole window of is read
    from the mirror's verified blocks instead (the same pixels: the result is byte-identical);
    the others are read from where they are, or — without `fallback` — raise DemMirrorMiss."""
    if not sources:
        raise DemWindowError("no DEM sources")
    if not margin_m >= 0.0:
        raise DemWindowError("margin must be >= 0")
    tiles_bounds(tiles)
    used = list(sources)
    if mirror is not None:
        used = mirror.window_sources(sources, tiles, margin_m, fallback=fallback)
    with rasterio.Env(**_gdal_env()):
        datasets = [rasterio.open(s) for s in used]
        try:
            first = datasets[0]
            if first.crs is None:
                raise DemWindowError(f"{sources[0]} has no CRS")
            for s, ds in zip(sources, datasets):
                t = ds.transform
                if t.b != 0.0 or t.d != 0.0 or t.e >= 0.0:
                    raise DemWindowError(f"{s} is not a north-up raster")
                if ds is first:
                    continue
                if ds.crs != first.crs or ds.res != first.res:
                    raise DemWindowError(f"{s} differs from {sources[0]} in CRS or resolution")
                # Same pixel grid: merge would otherwise resample this source by nearest neighbour.
                off_x = (t.c - first.transform.c) / first.res[0]
                off_y = (t.f - first.transform.f) / first.res[1]
                if abs(off_x - round(off_x)) > 1e-6 or abs(off_y - round(off_y)) > 1e-6:
                    raise DemWindowError(f"{s} is not on the pixel grid of {sources[0]}")
            left, bottom, right, top = snapped_bounds(first.crs, first.transform, first.res, tiles, margin_m)
            if not any(ds.bounds.left < right and ds.bounds.right > left and ds.bounds.bottom < top
                       and ds.bounds.top > bottom for ds in datasets):
                raise DemWindowError("no DEM source overlaps the region")
            if progress:
                progress(f"reading DEM window {right - left:.0f} x {top - bottom:.0f} "
                         f"({first.crs.to_string()}) from {len(sources)} source(s)")
            nodata = first.nodata if first.nodata is not None else -9999.0
            data, transform = merge(datasets, bounds=(left, bottom, right, top), res=first.res,
                                    nodata=nodata, indexes=[1])
            profile = {"driver": "GTiff", "width": data.shape[2], "height": data.shape[1], "count": 1,
                       "dtype": data.dtype, "crs": first.crs, "transform": transform, "nodata": nodata,
                       "tiled": True, "blockxsize": 512, "blockysize": 512, "compress": "deflate",
                       "predictor": 3 if data.dtype.kind == "f" else 2, "BIGTIFF": "IF_SAFER"}
        finally:
            for ds in datasets:
                ds.close()
    tmp = f"{out}.partial"
    with rasterio.open(tmp, "w", **profile) as dst:
        dst.write(data)
    os.replace(tmp, out)
    valid = ~np.isnan(data[0]) if math.isnan(nodata) else data[0] != nodata
    covered = float(valid.mean()) if data.size else 0.0
    return {"width": profile["width"], "height": profile["height"], "crs": first.crs.to_string(),
            "bounds": (left, bottom, right, top), "covered_fraction": covered,
            "mirrored": sum(1 for s, u in zip(sources, used) if s != u)}


SYNTHETIC_PX = 4.0


def synthetic_window(tiles: Sequence[TileId], out: str, margin_m: float = DEFAULT_MARGIN_M) -> dict:
    """Write smooth made-up terrain (EPSG:3035, 4 m pixels) over the window of `tiles` (+
    `margin_m`): pull-request dry runs exercise the whole pipeline without reading the real
    terrain (docs/dem-mirror.md). Returns a summary like `cut_dem_window`."""
    left, bottom, right, top = transform_bounds("EPSG:4326", "EPSG:3035", *tiles_bounds(tiles), densify_pts=64)
    px, m = SYNTHETIC_PX, margin_m + 2 * SYNTHETIC_PX
    x0, y1 = math.floor((left - m) / px) * px, math.ceil((top + m) / px) * px
    w, h = math.ceil((right + m - x0) / px), math.ceil((y1 - (bottom - m)) / px)
    x = x0 + px * (np.arange(w) + 0.5)
    y = y1 - px * (np.arange(h) + 0.5)
    data = (300.0 + 20.0 * np.sin(y[:, None] / 900.0) + 15.0 * np.cos(x[None, :] / 700.0)).astype(np.float32)
    profile = {"driver": "GTiff", "width": w, "height": h, "count": 1, "dtype": "float32", "crs": "EPSG:3035",
               "transform": from_origin(x0, y1, px, px), "nodata": -9999.0, "tiled": True, "blockxsize": 512,
               "blockysize": 512, "compress": "deflate", "predictor": 3}
    tmp = f"{out}.partial"
    with rasterio.open(tmp, "w", **profile) as dst:
        dst.write(data, 1)
    os.replace(tmp, out)
    return {"width": w, "height": h, "crs": "EPSG:3035", "bounds": (x0, y1 - h * px, x0 + w * px, y1),
            "covered_fraction": 1.0, "mirrored": 0, "synthetic": True}
