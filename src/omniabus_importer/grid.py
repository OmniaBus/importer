"""Global tile grid (ADR 0012): Web-Mercator XYZ tiles with one true ENU frame per tile.

- Tile ids are `z/x/y` in the OSM "slippy map" scheme (x from the antimeridian eastwards,
  y from the north). Base tiles are z14 (~1.6 km at Linz).
- A tile owns everything whose reference point lies inside its geodetic bounds, half-open:
  west <= lon < east and south < lat <= north (the same rule as `floor` of the Mercator
  tile coordinates), so every point has exactly one owner.
- Each tile has its own frame `enu-v1`: true East-North-Up at the geodetic point of the
  Mercator tile centre, ellipsoidal height 0 (ADR 0007), mapped to Godot x = E, y = U, z = -N.
  Neighbouring frames differ by an exact rigid transform via ECEF (`godot_transform`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .geo import EnuFrame, geodetic_to_ecef

MAX_LAT = 85.0511287798066  # Web-Mercator latitude limit


@dataclass(frozen=True, order=True)
class TileId:
    z: int
    x: int
    y: int

    def __post_init__(self):
        if not (0 <= self.z <= 29 and 0 <= self.x < (1 << self.z) and 0 <= self.y < (1 << self.z)):
            raise ValueError(f"invalid tile {self.z}/{self.x}/{self.y}")

    def __str__(self) -> str:
        return f"{self.z}/{self.x}/{self.y}"

    @classmethod
    def parse(cls, text: str) -> "TileId":
        try:
            z, x, y = (int(v) for v in text.split("/"))
        except ValueError:
            raise ValueError(f"tile id must be z/x/y, got {text!r}") from None
        return cls(z, x, y)

    def bounds(self) -> tuple[float, float, float, float]:
        """Geodetic bounds (west, south, east, north) in degrees."""
        return (tile_lon(self.x, self.z), tile_lat(self.y + 1, self.z),
                tile_lon(self.x + 1, self.z), tile_lat(self.y, self.z))

    def centre(self) -> tuple[float, float]:
        """lon/lat of the Mercator centre of the tile (the origin of its frame)."""
        return tile_lon(self.x + 0.5, self.z), tile_lat(self.y + 0.5, self.z)

    def frame(self) -> EnuFrame:
        return EnuFrame(*self.centre(), 0.0)

    def corners(self) -> list[tuple[float, float]]:
        """Geodetic corners NW, NE, SE, SW as (lon, lat)."""
        w, s, e, n = self.bounds()
        return [(w, n), (e, n), (e, s), (w, s)]


def tile_lon(x: float, z: int) -> float:
    return x / (1 << z) * 360.0 - 180.0


def tile_lat(y: float, z: int) -> float:
    return math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * y / (1 << z)))))


def tile_xy(lon, lat, z: int) -> tuple[np.ndarray, np.ndarray]:
    """Integer Mercator tile coordinates (x, y) of lon/lat points (vectorised)."""
    lon = np.asarray(lon, float)
    lat = np.clip(np.asarray(lat, float), -MAX_LAT, MAX_LAT)
    n = 1 << z
    fx = (lon + 180.0) / 360.0 * n
    r = np.radians(lat)
    fy = (1.0 - np.log(np.tan(r) + 1.0 / np.cos(r)) / math.pi) / 2.0 * n
    x = np.clip(np.floor(fx), 0, n - 1).astype(np.int64)
    y = np.clip(np.floor(fy), 0, n - 1).astype(np.int64)
    return x, y


def tiles_covering(bbox: tuple[float, float, float, float], z: int, buffer: int = 0,
                   max_tiles: int | None = None) -> list[TileId]:
    """All tiles of zoom `z` that intersect the lon/lat box (min_lon, min_lat, max_lon, max_lat),
    plus `buffer` rings of neighbours, sorted by (x, y). Raises ValueError (before creating any)
    if there would be more than `max_tiles`."""
    min_lon, min_lat, max_lon, max_lat = bbox
    if not (min_lon <= max_lon and min_lat <= max_lat):
        raise ValueError(f"empty bounding box {bbox}")
    if buffer < 0:
        raise ValueError("buffer must be >= 0")
    x0, y1 = (int(v) for v in tile_xy(min_lon, min_lat, z))
    x1, y0 = (int(v) for v in tile_xy(max_lon, max_lat, z))
    n = 1 << z
    xs = range(max(x0 - buffer, 0), min(x1 + buffer, n - 1) + 1)
    ys = range(max(y0 - buffer, 0), min(y1 + buffer, n - 1) + 1)
    if max_tiles is not None and len(xs) * len(ys) > max_tiles:
        raise ValueError(f"the region has {len(xs) * len(ys)} tiles, more than the limit of {max_tiles}")
    return [TileId(z, x, y) for x in xs for y in ys]


def godot_transform(src: EnuFrame, dst: EnuFrame) -> np.ndarray:
    """4x4 matrix mapping Godot coordinates (x = E, y = U, z = -N) of frame `src` to frame
    `dst` — the exact rigid transform through ECEF."""
    g = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])  # ENU -> Godot (orthonormal)
    rs, rd = src.rotation(), dst.rotation()
    rot = g @ rd @ rs.T @ g.T
    os_ = np.array(geodetic_to_ecef(src.lon, src.lat, src.h))
    od = np.array(geodetic_to_ecef(dst.lon, dst.lat, dst.h))
    t = g @ rd @ (os_ - od)
    m = np.eye(4)
    m[:3, :3] = rot
    m[:3, 3] = t
    return m


def apply(m: np.ndarray, pts) -> np.ndarray:
    """Transform points (..., 3) with a 4x4 matrix."""
    p = np.asarray(pts, float)
    return p @ m[:3, :3].T + m[:3, 3]
