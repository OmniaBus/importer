import numpy as np
from shapely.geometry import Polygon, box

from omniabus_importer.surface import (SURFACE_PALETTE, R_BASE, R_GREEN, cell_centres,
                                       SurfacePaints, rasterize_surface, surface_paint)


def name(tags, from_way=False):
    p = surface_paint(tags, from_way)
    return p[0] if p else None


def test_tag_mapping():
    assert name({"landuse": "recreation_ground", "surface": "asphalt"}) == "paved"
    assert name({"highway": "pedestrian", "area": "yes", "surface": "sett"}) == "paving"
    assert name({"highway": "pedestrian", "area": "yes"}) == "paving"
    assert name({"highway": "footway", "area": "yes"}) == "paved"
    assert name({"place": "square"}) == "paving"
    assert name({"amenity": "parking"}) == "paved"
    assert name({"amenity": "parking", "parking": "underground"}) is None
    assert name({"amenity": "parking", "surface": "grass"}) == "grass"
    assert name({"natural": "beach", "surface": "gravel"}) == "gravel"
    assert name({"natural": "scree"}) == "gravel"
    assert name({"landuse": "construction"}) == "sand"
    assert name({"landuse": "education"}) == "paved"
    assert name({"landuse": "residential"}) is None  # untagged ground stays grass: no halos around houses
    assert name({"landuse": "forest", "surface": "asphalt"}) == "grass"  # natural covers keep their look
    assert name({"building": "yes", "surface": "asphalt"}) is None
    assert name({"man_made": "bridge"}) is None  # the deck is a mesh; the ground below stays as it is
    assert name({"leisure": "pitch"}) is None
    assert name({"surface": "ice"}) is None
    # site outlines are a base: green cover inside them wins
    assert surface_paint({"man_made": "works"})[1] == R_BASE
    assert surface_paint({"landuse": "harbour"})[1] == R_BASE
    # underground parking is no parking lot, whatever surface it says
    assert name({"amenity": "parking", "parking": "underground", "surface": "asphalt"}) is None
    # linear highways closed into a loop (roundabout, footway around a house) are not areas ...
    assert name({"highway": "tertiary", "junction": "roundabout"}, from_way=True) is None
    assert name({"highway": "footway", "surface": "asphalt"}, from_way=True) is None
    assert name({"highway": "pedestrian"}, from_way=True) is None
    # ... unless tagged area=yes or mapped as a multipolygon relation
    assert name({"highway": "pedestrian", "area": "yes"}, from_way=True) == "paving"
    assert name({"highway": "footway"}, from_way=False) == "paved"
    # verges and rest areas are lawns
    assert name({"area:highway": "verge"}) is None
    assert name({"area:highway": "residential"}) == "paved"
    assert name({"highway": "rest_area"}) is None


def test_cell_centres_cover_the_extent():
    c = cell_centres(-10.0, 5.0, 2.0)
    assert len(c) == 8 and c[0] == -9.0 and c[-1] >= 5.0 - 2.0


def grid(n=50, step=2.0):
    cx = cell_centres(0.0, n * step, step)
    return np.meshgrid(cx, cx), step


def test_rank_order_and_cell_centres():
    (gx, gz), step = grid()
    paints = [("grass", R_GREEN, box(0, 0, 40, 100)), ("paved", R_BASE, box(0, 0, 100, 100)),
              ("gravel", 40, box(10, 10, 20, 20))]
    idx = rasterize_surface(SurfacePaints(paints), gx, gz)
    assert idx.dtype == np.uint8 and idx.shape == gx.shape
    assert SURFACE_PALETTE[idx[0, 0]] == "grass"  # green beats the paved base
    assert SURFACE_PALETTE[idx[0, 30]] == "paved"
    assert SURFACE_PALETTE[idx[7, 7]] == "gravel"  # cell centre (15, 15)
    assert SURFACE_PALETTE[idx[3, 3]] == "grass"  # cell [6, 8) is outside the gravel box
    assert idx[3, 3] == 0


def test_equal_rank_smaller_area_wins_and_holes_stay_open():
    (gx, gz), step = grid()
    ring = Polygon(box(0, 0, 60, 60).exterior.coords, [box(20, 20, 40, 40).exterior.coords])
    paints = [("sand", R_BASE, box(25, 25, 35, 35)), ("paved", R_BASE, ring), ("gravel", R_BASE, box(0, 0, 100, 100))]
    idx = rasterize_surface(SurfacePaints(paints), gx, gz)
    at = lambda x, z: SURFACE_PALETTE[idx[int(z // step), int(x // step)]]
    assert at(10, 10) == "paved"  # smaller than the gravel plot, painted after it
    assert at(30, 30) == "sand"  # the hole of the ring: the small sand patch lies on the gravel below it
    assert at(22, 22) == "gravel"  # hole, not covered by the sand patch
    assert at(80, 80) == "gravel"


def test_rotated_grid_and_far_polygons_use_the_same_cells():
    # a grid turned by 20 degrees: the row/column windows must not lose cells at the polygon edge
    cx = cell_centres(0.0, 100.0)
    gx, gz = np.meshgrid(cx, cx)
    a = np.radians(20)
    rx, rz = gx * np.cos(a) - gz * np.sin(a), gx * np.sin(a) + gz * np.cos(a)
    poly = box(10, 20, 55, 70)
    paints = SurfacePaints([("paved", R_BASE, poly), ("sand", R_BASE, box(5000, 5000, 5100, 5100))])
    idx = rasterize_surface(paints, rx, rz)
    import shapely
    expect = shapely.intersects_xy(poly, rx.ravel(), rz.ravel()).reshape(rx.shape)
    assert ((idx == SURFACE_PALETTE.index("paved")) == expect).all() and expect.any()
    assert not (idx == SURFACE_PALETTE.index("sand")).any()
