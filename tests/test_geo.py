import numpy as np
import pytest
from pyproj import Geod

from omniabus_importer.geo import EnuFrame, enu_to_godot, ecef_to_geodetic, geodetic_to_ecef

LINZ = (14.2858, 48.3069)  # Hauptplatz, lon/lat


def test_ecef_roundtrip():
    lon, lat, h = 14.2858, 48.3069, 266.0
    back = ecef_to_geodetic(*geodetic_to_ecef(lon, lat, h))
    assert back == pytest.approx((lon, lat, h), abs=1e-6)


def test_ecef_matches_pyproj():
    from pyproj import Transformer
    t = Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True)
    expected = t.transform(14.2858, 48.3069, 266.0)
    assert geodetic_to_ecef(14.2858, 48.3069, 266.0) == pytest.approx(expected, abs=1e-3)


def test_origin_is_zero():
    f = EnuFrame(*LINZ)
    assert f.to_enu(*LINZ) == pytest.approx([0.0, 0.0, 0.0], abs=1e-6)


def test_axes_point_east_north_up():
    f = EnuFrame(*LINZ)
    east = f.to_enu(LINZ[0] + 0.001, LINZ[1])
    north = f.to_enu(LINZ[0], LINZ[1] + 0.001)
    up = f.to_enu(LINZ[0], LINZ[1], 10.0)
    assert east[0] > 70 and abs(east[1]) < 0.01
    assert north[1] > 110 and abs(north[0]) < 1e-6
    assert up == pytest.approx([0, 0, 10], abs=1e-6)


@pytest.mark.parametrize("dlon,dlat", [(0.01, 0.0), (0.0, 0.01), (0.02, -0.015)])
def test_local_distances_are_true_metres(dlon, dlat):
    """Within a few km, ENU distances match geodesic distances (curvature drop only)."""
    f = EnuFrame(*LINZ)
    p = f.to_enu(LINZ[0] + dlon, LINZ[1] + dlat)
    _, _, geodesic = Geod(ellps="WGS84").inv(LINZ[0], LINZ[1], LINZ[0] + dlon, LINZ[1] + dlat)
    assert np.hypot(p[0], p[1]) == pytest.approx(geodesic, rel=1e-5)


def test_enu_roundtrip():
    f = EnuFrame(*LINZ)
    pts = np.array([[1200.0, -800.0, 35.0], [-3000.0, 4500.0, -12.0]])
    lon, lat, h = f.to_geodetic(pts)
    assert f.to_enu(lon, lat, h) == pytest.approx(pts, abs=1e-6)


def test_godot_mapping():
    assert enu_to_godot([1.0, 2.0, 3.0]).tolist() == [1.0, 3.0, -2.0]
