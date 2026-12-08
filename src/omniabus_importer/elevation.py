"""Elevation sampling from raster DEMs (e.g. Copernicus GLO-30, national 1 m models)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import rasterio
from pyproj import Transformer

from .geo import EnuFrame


class ElevationModel:
    """Bilinear sampling of one raster DEM. Heights as stored in the raster
    (Copernicus: orthometric, EGM2008 geoid).

    Nodata/NaN cells are filled with the height of the nearest valid cell when the raster is
    opened, so `sample()` never returns the nodata marker; `covered()` still reports them."""

    def __init__(self, path: str):
        self._ds = rasterio.open(path)
        self._setup(self._ds.read(1), self._ds.transform, self._ds.crs, self._ds.nodata, owned=True)

    @classmethod
    def from_array(cls, data: np.ndarray, transform, crs, nodata=None) -> "ElevationModel":
        """A model of an in-memory raster (e.g. a decimated read of a remote one)."""
        m = cls.__new__(cls)
        m._ds = None
        m._setup(data, transform, crs, nodata)
        return m

    def _setup(self, data: np.ndarray, transform, crs, nodata, owned: bool = False) -> None:
        data = np.asarray(data)
        # A float32 raster stays float32 (a 1 m DEM window of a dense build cell is ~300 M cells):
        # `sample()` mixes it with float64 weights, so the heights are the same as from a float64
        # copy (float32 -> float64 is exact). Other types become float64, as before.
        if data.dtype == np.float32:
            self._data = data if owned else data.copy()
        else:
            self._data = data.astype(np.float64)
        self._inv = ~transform
        epsg = crs.to_epsg() if crs else 4326
        self._to_raster = None if epsg == 4326 else Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        self.nodata = nodata
        bad = ~np.isfinite(self._data)
        if self.nodata is not None:
            # Exactly the cells whose float64 value equals the marker: a marker no float32 holds
            # matches none of a float32 raster.
            with np.errstate(over="ignore"):
                exact = self._data.dtype != np.float32 or float(np.float32(self.nodata)) == float(self.nodata)
            if exact:
                bad |= self._data == self._data.dtype.type(self.nodata)
        ok = ~bad
        # Per cell: all four corners of the bilinear stencil starting here are valid data.
        self._valid_cells = ok[:-1, :-1] & ok[:-1, 1:] & ok[1:, :-1] & ok[1:, 1:]
        del ok
        if bad.any() and not bad.all():
            from scipy.ndimage import distance_transform_edt
            # Only the nearest-valid-cell indices (no distance array), and only the bad cells
            # are written: the same heights as a full fancy-indexed copy, in a fraction of the memory.
            ri, ci = distance_transform_edt(bad, return_distances=False, return_indices=True)
            self._data[bad] = self._data[ri[bad], ci[bad]]

    def close(self) -> None:
        if self._ds is not None:
            self._ds.close()

    def _locate(self, lon, lat):
        """Continuous pixel coordinates (pixel centres at integers) of lon/lat points."""
        lon = np.atleast_1d(np.asarray(lon, float))
        lat = np.atleast_1d(np.asarray(lat, float))
        if self._to_raster is not None:
            lon, lat = self._to_raster.transform(lon, lat)
        with np.errstate(invalid="ignore"):  # inf/NaN input is legal; covered() reports it as outside
            col, row = self._inv @ (lon, lat)
        # Pixel centres are at +0.5.
        return np.asarray(col) - 0.5, np.asarray(row) - 0.5

    def sample(self, lon, lat) -> np.ndarray:
        """Bilinear heights. Points outside the raster are clamped to the edge value without
        any marker, so combine with `covered()` wherever the result must be trustworthy."""
        x, y = self._locate(lon, lat)
        x0 = np.clip(np.floor(x).astype(int), 0, self._data.shape[1] - 2)
        y0 = np.clip(np.floor(y).astype(int), 0, self._data.shape[0] - 2)
        fx = np.clip(x - x0, 0.0, 1.0)
        fy = np.clip(y - y0, 0.0, 1.0)
        d = self._data
        top = d[y0, x0] * (1 - fx) + d[y0, x0 + 1] * fx
        bottom = d[y0 + 1, x0] * (1 - fx) + d[y0 + 1, x0 + 1] * fx
        return top * (1 - fy) + bottom * fy

    def covered(self, lon, lat) -> np.ndarray:
        """Boolean mask: the point lies inside the raster extent and none of the four cells
        `sample()` interpolates between is nodata/NaN."""
        x, y = self._locate(lon, lat)
        h, w = self._data.shape
        x = np.nan_to_num(x, nan=-1e9, posinf=-1e9, neginf=-1e9)  # non-finite -> outside, no cast warning
        y = np.nan_to_num(y, nan=-1e9, posinf=-1e9, neginf=-1e9)
        inside = (x >= -0.5) & (x <= w - 0.5) & (y >= -0.5) & (y <= h - 0.5)
        x0 = np.clip(np.floor(x).astype(int), 0, w - 2)
        y0 = np.clip(np.floor(y).astype(int), 0, h - 2)
        return inside & self._valid_cells[y0, x0]


@dataclass
class Profile:
    distance: np.ndarray  # m along the polyline
    height: np.ndarray  # m
    uncovered_fraction: float = 0.0  # share of samples outside the DEM / on nodata (heights there are clamped)

    @property
    def total_ascent(self) -> float:
        dh = np.diff(self.height)
        return float(dh[dh > 0].sum())

    def max_grade(self, window: float = 100.0) -> float:
        """Steepest average grade (fraction) over any `window` metres."""
        best = 0.0
        j = 0
        for i in range(len(self.distance)):
            while j < len(self.distance) and self.distance[j] - self.distance[i] < window:
                j += 1
            if j >= len(self.distance):
                break
            best = max(best, abs(self.height[j] - self.height[i]) / (self.distance[j] - self.distance[i]))
        return best


def profile_along(points: list[tuple[float, float]], dem: ElevationModel, step: float = 10.0) -> Profile:
    """Resample a lon/lat polyline every `step` metres and sample heights."""
    lons, lats = (np.asarray(v) for v in zip(*points))
    frame = EnuFrame(float(lons[0]), float(lats[0]))
    enu = frame.to_enu(lons, lats)[:, :2]
    seg = np.hypot(*np.diff(enu, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    dist = np.arange(0.0, cum[-1], step)
    e = np.interp(dist, cum, enu[:, 0])
    n = np.interp(dist, cum, enu[:, 1])
    lon, lat, _ = frame.to_geodetic(np.stack([e, n, np.zeros_like(e)], axis=-1))
    return Profile(dist, dem.sample(lon, lat), float(1.0 - dem.covered(lon, lat).mean()))


class Geoid:
    """Geoid undulation N (m), so that ellipsoidal height = orthometric height + N (ADR 0007).

    Either a raster of N (e.g. the PROJ grid `at_bev_GEOID_GRS80_Oesterreich.tif` for heights
    in EVRF2000 Austria, or `us_nga_egm08_25.tif` for EGM2008), or a constant (tests, or DEMs
    that already hold ellipsoidal heights: 0).
    """

    def __init__(self, source: str | float):
        self.source = source
        self._raster = ElevationModel(source) if isinstance(source, str) else None
        self._constant = None if isinstance(source, str) else float(source)
        if self._constant is not None and not np.isfinite(self._constant):
            raise ValueError("constant geoid undulation must be finite")

    def close(self) -> None:
        if self._raster is not None:
            self._raster.close()

    def undulation(self, lon, lat) -> np.ndarray:
        if self._raster is None:
            return np.full(np.shape(np.atleast_1d(np.asarray(lon, float))), self._constant)
        return self._raster.sample(lon, lat)

    def covered(self, lon, lat) -> np.ndarray:
        if self._raster is None:
            return np.ones(np.shape(np.atleast_1d(np.asarray(lon, float))), bool)
        return self._raster.covered(lon, lat)
