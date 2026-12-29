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
from typing import TYPE_CHECKING

import numpy as np
import rasterio
import rasterio.errors
from affine import Affine
from pyproj import Transformer
from rasterio.enums import Resampling

from .dem_window import _gdal_env
from .dem_mirror import RasterMeta
from .elevation import ElevationModel

if TYPE_CHECKING:
    from .dem_mirror import DemMirror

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
                 progress: Progress | None = None, mirror: "DemMirror | None" = None, fallback: bool = True):
        if not sources:
            raise ValueError("no terrain rasters")
        if not resolution_m > 0.0:
            raise ValueError("resolution must be > 0")
        self.sources = list(sources)
        self.resolution_m = resolution_m
        self.progress = progress
        self.mirror = mirror
        self.fallback = fallback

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
        model None when none of the samples `todo` lies inside it (then it is not read). With a
        mirror that holds `src`, its header comes from the manifest and the averaged read from
        the mirror (the same array); the source is opened only for what the mirror lacks."""
        meta = self.mirror.meta(src) if self.mirror is not None else None
        if meta is None:
            if self.mirror is not None and not self.fallback:
                if self.progress:
                    self.progress(f"climb: {src.rsplit('/', 1)[-1]} is not mirrored, skipped")
                return None, 0, 0, 0, todo[:0]
            with rasterio.open(src) as ds:
                return self._read_from(src, RasterMeta.of(ds), lambda: ds, lon, lat, todo, projected)
        return self._read_from(src, meta, None, lon, lat, todo, projected)

    def _read_from(self, src, meta, open_ds, lon, lat, todo, projected):
        if meta.crs is None:
            raise ClimbError(f"terrain raster {src} has no CRS")
        key = meta.crs.to_wkt()
        if key not in projected:
            projected[key] = Transformer.from_crs("EPSG:4326", meta.crs, always_xy=True).transform(lon, lat)
        x, y = projected[key][0][todo], projected[key][1][todo]
        b = meta.bounds
        idx = todo[(x >= b.left) & (x <= b.right) & (y >= b.bottom) & (y <= b.top)]
        if not idx.size:
            return None, 0, 0, 0, idx
        w, hh = climb_shape(meta.width, meta.height, meta.res[1], meta.crs.is_geographic, self.resolution_m)
        factor = climb_factor(meta.res[1], meta.crs.is_geographic, self.resolution_m)
        data = None
        if open_ds is None:
            data = self.mirror.climb_array(src, w, hh)
            if data is None:
                if not self.fallback:
                    if self.progress:
                        self.progress(f"climb: no mirrored read of {src.rsplit('/', 1)[-1]}, skipped")
                    return None, 0, 0, 0, idx[:0]
                if self.progress:
                    self.progress(f"climb: reading {src.rsplit('/', 1)[-1]} from the source")
                with rasterio.open(src) as ds:
                    data, _t, _s = climb_read(ds, self.resolution_m)
        else:
            data, _t, _s = climb_read(open_ds(), self.resolution_m)
        transform = meta.transform @ Affine.scale(meta.width / w, meta.height / hh)
        return ElevationModel.from_array(data, transform, meta.crs, meta.nodata), factor, w, hh, idx


def climb_factor(px: float, geographic: bool, resolution_m: float = DEM_RESOLUTION_M) -> int:
    """Averaging factor for a raster with pixel height `px` (degrees if `geographic`)."""
    px_m = abs(px) * (METRES_PER_DEGREE if geographic else 1.0)
    return max(1, math.floor(resolution_m / px_m))


def climb_shape(width: int, height: int, px: float, geographic: bool,
                resolution_m: float = DEM_RESOLUTION_M) -> tuple[int, int]:
    """(width, height) a raster is read at for the climb."""
    factor = climb_factor(px, geographic, resolution_m)
    return max(2, -(-width // factor)), max(2, -(-height // factor))


def climb_read(ds, resolution_m: float = DEM_RESOLUTION_M) -> tuple[np.ndarray, Affine, str]:
    """(array, its transform, "<w>x<h>") of the open raster `ds` averaged down for the climb (its
    overviews, if it has them). The DEM mirror stores exactly this array."""
    w, hh = climb_shape(ds.width, ds.height, ds.res[1], ds.crs.is_geographic, resolution_m)
    data = ds.read(1, out_shape=(hh, w), resampling=Resampling.average)
    return data, ds.transform @ Affine.scale(ds.width / w, ds.height / hh), f"{w}x{hh}"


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
