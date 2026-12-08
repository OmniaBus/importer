"""Climb of a catalogue variant (`climb_m`, ADR 0019 §2): metres climbed along the route.

The variant's path (its way chains, `catalogue.chain_ways`) is resampled every `CLIMB_STEP_M`
metres, the heights are read bilinearly from a terrain model averaged down to about
`DEM_RESOLUTION_M`, and `climb_m` is the sum of the positive height differences between
consecutive samples, rounded to whole metres. Every chain counts on its own: the jump across
a gap of an incomplete route is not climbed.

The averaging is the smoothing. A 1 m terrain model read point by point also climbs every
kerb and embankment; a ~32 m average follows the grade of the road. Checked on Linz lines
38, 27 and 46 against the BEV 1 m model read every 25 m: within ~5 % (line 38 Rudolfstraße ->
Jäger im Tal 47 m vs 51 m, the way back 9 m vs 9 m). A surface model such as Copernicus GLO-30
is not good enough: it climbs the trees and buildings beside the road (line 38: 74 m and
40 m).

The rasters are read once each, at the overview that matches the resolution (cloud-optimised
GeoTIFFs: a few MB per 50 km tile by range requests), and only if a sample lies inside them.
A variant with any sample outside every raster or on nodata gets no climb (unknown): a
partial climb would look like a real one.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
import rasterio
import rasterio.errors
from affine import Affine
from pyproj import Transformer
from rasterio.enums import Resampling

from .dem_window import _gdal_env
from .elevation import ElevationModel

CLIMB_STEP_M = 50.0
DEM_RESOLUTION_M = 32.0
EARTH_RADIUS_M = 6371008.8  # catalogue.haversine_m
METRES_PER_DEGREE = 111_320.0  # of latitude, near enough to pick an overview

Chain = Sequence[tuple[int, int]]  # (lat_e6, lon_e6) points
Progress = Callable[[str], None]


class ClimbError(ValueError):
    """A terrain raster cannot be opened or read."""


def resample_chain(chain: Chain, step: float = CLIMB_STEP_M) -> tuple[np.ndarray, np.ndarray]:
    """(lon, lat) in degrees every ~`step` metres along `chain`, both ends included (the
    spacing is the chain length divided evenly). Empty for chains without length."""
    if len(chain) < 2:
        return np.empty(0), np.empty(0)
    lat = np.radians(np.array([p[0] for p in chain], float) / 1e6)
    lon = np.radians(np.array([p[1] for p in chain], float) / 1e6)
    a = (np.sin(np.diff(lat) / 2) ** 2
         + np.cos(lat[:-1]) * np.cos(lat[1:]) * np.sin(np.diff(lon) / 2) ** 2)
    cum = np.concatenate([[0.0], np.cumsum(2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a)))])
    if cum[-1] <= 0.0:
        return np.empty(0), np.empty(0)
    d = np.linspace(0.0, cum[-1], max(1, round(cum[-1] / step)) + 1)
    return np.degrees(np.interp(d, cum, lon)), np.degrees(np.interp(d, cum, lat))


def climb_of(heights: np.ndarray) -> float:
    """Sum of the positive differences between consecutive heights."""
    dh = np.diff(np.asarray(heights, float))
    return float(dh[dh > 0].sum())


class ClimbDem:
    """Terrain heights for the climb from one or more rasters (local files or GDAL paths such as
    `/vsicurl/https://…`); where they overlap the first one with data wins. Each raster is read
    as a whole, averaged down to about `resolution_m` (its overviews, if it has them)."""

    def __init__(self, sources: Sequence[str], resolution_m: float = DEM_RESOLUTION_M,
                 progress: Progress | None = None):
        if not sources:
            raise ValueError("no terrain rasters")
        if not resolution_m > 0.0:
            raise ValueError("resolution must be > 0")
        self.sources = list(sources)
        self.resolution_m = resolution_m
        self.progress = progress

    def heights(self, lon, lat) -> tuple[np.ndarray, np.ndarray]:
        """(heights, covered): heights where `covered`, 0 elsewhere."""
        lon = np.asarray(lon, float)
        lat = np.asarray(lat, float)
        h = np.zeros(lon.shape)
        ok = np.zeros(lon.shape, bool)
        read = 0
        projected: dict[str, tuple[np.ndarray, np.ndarray]] = {}  # all samples, once per CRS
        with rasterio.Env(**_gdal_env()):
            for src in self.sources:
                todo = np.flatnonzero(~ok)
                if not todo.size:
                    break
                try:
                    model, factor, w, hh, idx = self._read(src, lon, lat, todo, projected)
                except rasterio.errors.RasterioError as e:
                    raise ClimbError(f"terrain raster {src}: {e}") from e
                if model is None:
                    continue
                read += 1
                cov = model.covered(lon[idx], lat[idx])
                h[idx[cov]] = model.sample(lon[idx[cov]], lat[idx[cov]])
                ok[idx[cov]] = True
                if self.progress:
                    self.progress(f"climb: read {src.rsplit('/', 1)[-1]} at 1/{factor} ({w}x{hh}), "
                                  f"{int(cov.sum())} samples")
        if self.progress:
            self.progress(f"climb: {read} of {len(self.sources)} rasters read, "
                          f"{int(ok.sum())} of {ok.size} samples covered")
        return h, ok

    def _read(self, src, lon, lat, todo, projected):
        """(model, factor, width, height, sample indices) of the raster `src` averaged down, or
        model None when none of the samples `todo` lies inside it (then it is not read)."""
        with rasterio.open(src) as ds:
            if ds.crs is None:
                raise ClimbError(f"terrain raster {src} has no CRS")
            key = ds.crs.to_wkt()
            if key not in projected:
                projected[key] = Transformer.from_crs("EPSG:4326", ds.crs, always_xy=True).transform(lon, lat)
            x, y = projected[key][0][todo], projected[key][1][todo]
            b = ds.bounds
            idx = todo[(x >= b.left) & (x <= b.right) & (y >= b.bottom) & (y <= b.top)]
            if not idx.size:
                return None, 0, 0, 0, idx
            # Pixel height in metres (degrees of latitude in a geographic CRS).
            px_m = abs(ds.res[1]) * (METRES_PER_DEGREE if ds.crs.is_geographic else 1.0)
            factor = max(1, math.floor(self.resolution_m / px_m))
            w, hh = max(2, -(-ds.width // factor)), max(2, -(-ds.height // factor))
            data = ds.read(1, out_shape=(hh, w), resampling=Resampling.average)
            transform = ds.transform @ Affine.scale(ds.width / w, ds.height / hh)
            return ElevationModel.from_array(data, transform, ds.crs, ds.nodata), factor, w, hh, idx


def variant_climbs(variants: Sequence[Sequence[Chain]], dem: ClimbDem,
                   step: float = CLIMB_STEP_M) -> list[int | None]:
    """`climb_m` of each variant (given as its chains), None where unknown: no path, or a
    sample outside the terrain rasters. All samples are read in one pass over the rasters."""
    per_chain: list[list[int]] = []  # sample count of each chain, per variant
    lons, lats = [], []
    for chains in variants:
        counts = []
        for c in chains:
            lo, la = resample_chain(c, step)
            if lo.size:
                lons.append(lo)
                lats.append(la)
                counts.append(lo.size)
        per_chain.append(counts)
    if not lons:
        return [None] * len(variants)
    h, ok = dem.heights(np.concatenate(lons), np.concatenate(lats))
    out: list[int | None] = []
    i = 0
    for counts in per_chain:
        n = sum(counts)
        if not counts or not ok[i:i + n].all():
            out.append(None)
        else:
            total, j = 0.0, i
            for c in counts:
                total += climb_of(h[j:j + c])
                j += c
            out.append(int(round(total)))
        i += n
    return out
