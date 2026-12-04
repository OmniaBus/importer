"""Coordinate systems (ADR 0007).

- Global reference: WGS84 geodetic (lon/lat in degrees, ellipsoidal height in m)
  and ECEF (metres).
- Local frame: East-North-Up (ENU) tangent plane at an origin, in metres.
- Godot mapping: x = east, y = up, z = -north.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# WGS84 ellipsoid
_A = 6378137.0
_F = 1.0 / 298.257223563
_E2 = _F * (2.0 - _F)


def geodetic_to_ecef(lon_deg, lat_deg, h=0.0):
    """WGS84 lon/lat (degrees) + ellipsoidal height (m) -> ECEF x, y, z (m)."""
    lon = np.radians(lon_deg)
    lat = np.radians(lat_deg)
    sin_lat = np.sin(lat)
    n = _A / np.sqrt(1.0 - _E2 * sin_lat * sin_lat)
    x = (n + h) * np.cos(lat) * np.cos(lon)
    y = (n + h) * np.cos(lat) * np.sin(lon)
    z = (n * (1.0 - _E2) + h) * sin_lat
    return x, y, z


def ecef_to_geodetic(x, y, z):
    """ECEF (m) -> WGS84 lon/lat (degrees) + ellipsoidal height (m). Bowring's method."""
    b = _A * (1.0 - _F)
    ep2 = (_A * _A - b * b) / (b * b)
    p = np.hypot(x, y)
    theta = np.arctan2(z * _A, p * b)
    lon = np.arctan2(y, x)
    lat = np.arctan2(z + ep2 * b * np.sin(theta) ** 3, p - _E2 * _A * np.cos(theta) ** 3)
    n = _A / np.sqrt(1.0 - _E2 * np.sin(lat) ** 2)
    h = p / np.cos(lat) - n
    return np.degrees(lon), np.degrees(lat), h


@dataclass(frozen=True)
class EnuFrame:
    """Local East-North-Up frame with its origin on the WGS84 ellipsoid (h = 0 by default)."""

    lon: float
    lat: float
    h: float = 0.0

    def rotation(self) -> np.ndarray:
        lon = np.radians(self.lon)
        lat = np.radians(self.lat)
        sl, cl = np.sin(lon), np.cos(lon)
        sp, cp = np.sin(lat), np.cos(lat)
        # Rows: east, north, up expressed in ECEF.
        return np.array([
            [-sl, cl, 0.0],
            [-sp * cl, -sp * sl, cp],
            [cp * cl, cp * sl, sp],
        ])

    def to_enu(self, lon_deg, lat_deg, h=0.0) -> np.ndarray:
        """Geodetic -> ENU metres. Returns an array of shape (..., 3): east, north, up."""
        ox, oy, oz = geodetic_to_ecef(self.lon, self.lat, self.h)
        x, y, z = geodetic_to_ecef(np.asarray(lon_deg, float), np.asarray(lat_deg, float), np.asarray(h, float))
        d = np.stack([x - ox, y - oy, z - oz], axis=-1)
        return d @ self.rotation().T

    def to_geodetic(self, enu) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """ENU metres (..., 3) -> geodetic lon, lat (degrees), h (m)."""
        ox, oy, oz = geodetic_to_ecef(self.lon, self.lat, self.h)
        d = np.asarray(enu, float) @ self.rotation()
        return ecef_to_geodetic(d[..., 0] + ox, d[..., 1] + oy, d[..., 2] + oz)

    def to_godot(self, lon_deg, lat_deg, h=0.0) -> np.ndarray:
        """Geodetic -> Godot coordinates (x = east, y = up, z = -north) in this frame."""
        return enu_to_godot(self.to_enu(lon_deg, lat_deg, h))

    def godot_to_geodetic(self, xyz) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Godot coordinates (..., 3) in this frame -> geodetic lon, lat (degrees), h (m)."""
        p = np.asarray(xyz, float)
        return self.to_geodetic(np.stack([p[..., 0], -p[..., 2], p[..., 1]], axis=-1))


def enu_to_godot(enu) -> np.ndarray:
    """ENU (east, north, up) -> Godot (x, y, z) = (east, up, -north)."""
    enu = np.asarray(enu, float)
    return np.stack([enu[..., 0], enu[..., 2], -enu[..., 1]], axis=-1)
