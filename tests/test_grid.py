"""Global tile grid (grid.py): tile ids, ownership, coverage and frame transforms."""

import math

import numpy as np
import pytest

from omniabus_importer.geo import EnuFrame
from omniabus_importer.grid import MAX_LAT, TileId, apply, godot_transform, tile_lat, tile_lon, tile_xy, tiles_covering

LINZ = TileId(14, 8842, 5674)


def test_tile_id_parse_and_str_round_trip():
    assert TileId.parse("14/8842/5674") == LINZ and str(LINZ) == "14/8842/5674"
    for bad in ("14/8842", "a/b/c", "14/8842/5674/1", ""):
        with pytest.raises(ValueError, match="z/x/y"):
            TileId.parse(bad)


@pytest.mark.parametrize("z,x,y", [(14, -1, 0), (14, 1 << 14, 0), (14, 0, 1 << 14), (-1, 0, 0), (30, 0, 0)])
def test_tile_id_rejects_out_of_range(z, x, y):
    with pytest.raises(ValueError, match="invalid tile"):
        TileId(z, x, y)


def test_bounds_centre_and_corners():
    w, s, e, n = LINZ.bounds()
    assert w < e and s < n and (e - w) == pytest.approx(360 / 2 ** 14)
    assert 14.28 < w < 14.30 and 48.29 < s < 48.31  # Linz
    lon, lat = LINZ.centre()
    assert lon == pytest.approx((w + e) / 2)
    assert s < lat < n and lat != pytest.approx((s + n) / 2, abs=1e-9)  # Mercator centre, not geodetic mid
    assert LINZ.corners() == [(w, n), (e, n), (e, s), (w, s)]


def test_ownership_is_half_open():
    """west <= lon < east, south < lat <= north: edges and corners have exactly one owner."""
    w, s, e, n = LINZ.bounds()
    cases = {
        (w, (s + n) / 2): (8842, 5674),  # west edge -> this tile
        (e, (s + n) / 2): (8843, 5674),  # east edge -> eastern neighbour
        ((w + e) / 2, n): (8842, 5674),  # north edge -> this tile
        ((w + e) / 2, s): (8842, 5675),  # south edge -> southern neighbour
        (w, n): (8842, 5674),  # NW corner
        (e, s): (8843, 5675),  # SE corner
    }
    for (lon, lat), want in cases.items():
        x, y = tile_xy(lon, lat, 14)
        assert (int(x), int(y)) == want, (lon, lat)


def test_tile_xy_is_vectorised_and_clamped():
    x, y = tile_xy([-180.0, 180.0, 0.0], [90.0, -90.0, 0.0], 3)
    assert x.tolist() == [0, 7, 4] and y.tolist() == [0, 7, 4]
    assert tile_lat(0, 3) == pytest.approx(MAX_LAT) and tile_lon(8, 3) == 180.0


def test_tiles_covering():
    w, s, e, n = LINZ.bounds()
    eps = 1e-9
    assert tiles_covering((w + eps, s + eps, e - eps, n - eps), 14) == [LINZ]
    ring = tiles_covering((w + eps, s + eps, e - eps, n - eps), 14, buffer=1)
    assert len(ring) == 9 and ring == sorted(ring) and LINZ in ring
    two = tiles_covering((w + eps, s + eps, e + eps, n - eps), 14)  # just past the east edge
    assert [str(t) for t in two] == ["14/8842/5674", "14/8843/5674"]
    # Clipped at the edges of the world instead of producing invalid tiles.
    corner = tiles_covering((-180.0, 80.0, -179.9, MAX_LAT), 4, buffer=2)
    assert {(t.x, t.y) for t in corner} == {(x, y) for x in range(3) for y in range(4)}  # y 0..1 plus 2 rings
    with pytest.raises(ValueError, match="empty"):
        tiles_covering((e, s, w, n), 14)
    with pytest.raises(ValueError, match="buffer"):
        tiles_covering((w, s, e, n), 14, buffer=-1)


def test_godot_transform_is_rigid_and_round_trips():
    a, b = LINZ.frame(), TileId(14, 8843, 5675).frame()
    m, back = godot_transform(a, b), godot_transform(b, a)
    r = m[:3, :3]
    assert r @ r.T == pytest.approx(np.eye(3), abs=1e-12) and np.linalg.det(r) == pytest.approx(1.0)
    pts = np.array([[0.0, 0.0, 0.0], [812.0, 300.0, -812.0], [-1234.5, -20.0, 77.0]])
    assert apply(back, apply(m, pts)) == pytest.approx(pts, abs=1e-6)
    assert godot_transform(a, a) == pytest.approx(np.eye(4), abs=1e-9)


def test_godot_transform_matches_geodetic_positions():
    """A geodetic point expressed in frame a and moved to frame b equals its direct position in b."""
    a, b = LINZ.frame(), TileId(14, 8841, 5673).frame()
    lon, lat, h = 14.31, 48.31, 280.0
    pa, pb = a.to_godot(lon, lat, h), b.to_godot(lon, lat, h)
    assert apply(godot_transform(a, b), pa) == pytest.approx(pb, abs=1e-6)


def test_frame_is_true_enu_at_the_mercator_centre():
    f = LINZ.frame()
    assert isinstance(f, EnuFrame) and (f.lon, f.lat, f.h) == (*LINZ.centre(), 0.0)
    east = f.to_godot(f.lon + 0.001, f.lat, 0.0)
    north = f.to_godot(f.lon, f.lat + 0.001, 0.0)
    assert east[0] > 0 and abs(east[2]) < 1e-3 and north[2] < 0 and abs(north[0]) < 1e-3
    assert east[1] < 0 and math.isclose(east[1], -(east[0] ** 2) / (2 * 6.39e6), rel_tol=0.01)  # curvature drop
