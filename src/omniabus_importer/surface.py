"""Hard-ground surface classes (part surface.bin, contract/ground): which free ground is paved.

The ground-cover raster (vegetation.py) only tints grass; this one tells the game where the
ground is not grass at all. It comes from tagged areas only (surface=*, parking, squares,
pedestrian areas, quarries, ...), painted in rank order: land-use base < green cover < specific
features < explicit surface=*.

Untagged ground (lawns around houses, yards) stays grass: every heuristic that guessed paved
ground next to buildings (a belt, narrow-gap rule) showed up as dark halos around houses.

Cells (not points) of SURFACE_SPACING m; the cell centre decides.
"""

from __future__ import annotations

import math

import numpy as np
import shapely
from shapely.geometry import Polygon

SURFACE_SPACING = 2.0  # m, cell size of the raster
SURFACE_PALETTE = ("grass", "paved", "paving", "gravel", "sand")  # index 0 = no override
PART_VERSION = 1

R_BASE, R_GREEN, R_FEATURE, R_SURFACE = 10, 20, 30, 40  # paint ranks, later wins

# surface=* value -> class. Unlisted values are ignored.
SURFACE_TAG = {
    "asphalt": "paved", "paved": "paved", "concrete": "paved", "concrete:plates": "paved",
    "concrete:lanes": "paved", "tartan": "paved", "acrylic": "paved", "rubber": "paved", "synthetic": "paved",
    "chipseal": "paved", "bitumen": "paved", "metal": "paved", "plastic": "paved",
    "sett": "paving", "paving_stones": "paving", "cobblestone": "paving", "unhewn_cobblestone": "paving",
    "stone": "paving", "pavers": "paving", "brick": "paving", "bricks": "paving", "wood": "paving",
    "gravel": "gravel", "fine_gravel": "gravel", "compacted": "gravel", "pebblestone": "gravel",
    "unpaved": "gravel", "rock": "gravel", "shells": "gravel",
    "sand": "sand", "dirt": "sand", "ground": "sand", "earth": "sand", "mud": "sand", "clay": "sand",
    "soil": "sand", "woodchips": "sand",
    "grass": "grass", "grass_paver": "grass", "artificial_turf": "grass", "turf": "grass",
}
# Natural covers that surface=* never overrides.
NATURAL = {"forest", "wood", "scrub", "meadow", "farmland", "orchard", "wetland", "water", "vineyard"}

GREEN = {
    ("landuse", v) for v in ("forest", "meadow", "grass", "village_green", "allotments", "orchard", "cemetery",
                             "farmland", "farmyard", "vineyard", "greenfield", "plant_nursery")
} | {("natural", v) for v in ("wood", "scrub", "grassland", "wetland", "heath")} | {
    ("leisure", v) for v in ("park", "garden", "golf_course", "nature_reserve", "common", "dog_park")}
BASE_PAVED = {
    ("landuse", "commercial"), ("landuse", "retail"), ("landuse", "industrial"), ("landuse", "education"),
    ("amenity", "school"), ("amenity", "college"), ("amenity", "university"), ("amenity", "hospital"),
    ("amenity", "police"), ("amenity", "fire_station"), ("landuse", "harbour"), ("man_made", "works"),
}
BASE_OTHER = {("landuse", "railway"): "gravel", ("landuse", "quarry"): "gravel", ("landuse", "construction"): "sand",
              ("landuse", "brownfield"): "sand"}
FEATURE_PAVED = {
    ("amenity", v) for v in ("parking", "parking_space", "fuel", "marketplace", "bus_station", "bicycle_parking",
                             "motorcycle_parking", "car_sharing", "car_rental", "taxi", "charging_station",
                             "recycling", "car_wash", "parking_entrance")
} | {("landuse", "garages"), ("man_made", "pier")}
FEATURE_OTHER = {("natural", "scree"): "gravel", ("natural", "shingle"): "gravel", ("natural", "sand"): "sand",
                 ("natural", "beach"): "sand", ("place", "square"): "paving"}


# highway / area:highway values that are real paved areas (squares, yards, carriageway areas).
HIGHWAY_AREA = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "service",
                "living_street", "pedestrian", "footway", "path", "cycleway", "track", "steps", "traffic_island"}


def _is(tags, pairs) -> bool:
    return any((k, tags.get(k)) in pairs for k in ("landuse", "natural", "leisure", "amenity", "man_made"))


def surface_paint(tags, from_way: bool = False) -> tuple[str, int] | None:
    """(class, rank) this area paints into the surface raster, or None. Class is one of
    SURFACE_PALETTE. `from_way`: the area is a closed way (not a multipolygon relation): a closed
    highway way is a roundabout or a footway loop, not an area, unless it says area=yes."""
    if "building" in tags or "building:part" in tags:
        return None
    if from_way and "highway" in tags and tags.get("area") != "yes":
        return None
    if tags.get("parking") in ("underground", "multi-storey") and tags.get("amenity") == "parking":
        return None  # a roof or a cellar: the ground below is not the parking lot
    natural = any(tags.get(k) in NATURAL for k in ("landuse", "natural", "leisure"))
    s = SURFACE_TAG.get(tags.get("surface", ""))
    if s and not natural:
        return s, R_SURFACE
    if _is(tags, GREEN):
        return "grass", R_GREEN
    for k, v in FEATURE_OTHER.items():
        if tags.get(k[0]) == k[1]:
            return v, R_FEATURE
    if "pedestrian" in (tags.get("highway"), tags.get("area:highway")):
        return "paving", R_FEATURE
    if _is(tags, FEATURE_PAVED) or tags.get("area:highway") in HIGHWAY_AREA or tags.get("highway") in HIGHWAY_AREA:
        return "paved", R_FEATURE  # sett etc. via surface=*
    for k, v in BASE_OTHER.items():
        if tags.get(k[0]) == k[1]:
            return v, R_BASE
    if _is(tags, BASE_PAVED):
        return "paved", R_BASE
    return None


def cell_centres(lo: float, hi: float, spacing: float = SURFACE_SPACING) -> np.ndarray:
    """Centres of the cells covering [lo, hi] (the last cell may overhang hi)."""
    n = max(int(math.ceil(round((hi - lo) / spacing, 6))), 1)
    return lo + (np.arange(n) + 0.5) * spacing


class SurfacePaints:
    """The area paints of a region, sorted once (rank, then larger areas first) with a spatial
    index, so each tile only looks at the polygons near it."""

    def __init__(self, paints: list[tuple[str, int, Polygon]]):
        order = sorted(range(len(paints)), key=lambda i: (paints[i][1], -paints[i][2].area, i))
        self.classes = [SURFACE_PALETTE.index(paints[i][0]) for i in order]
        self.polys = [paints[i][2] for i in order]
        self.tree = shapely.STRtree(self.polys)

    def near(self, minx: float, minz: float, maxx: float, maxz: float) -> list[int]:
        """Indices (= paint order) of the polygons whose bounds touch the box."""
        return sorted(int(i) for i in self.tree.query(shapely.box(minx, minz, maxx, maxz)))


def rasterize_surface(paints: SurfacePaints, cell_x: np.ndarray, cell_z: np.ndarray) -> np.ndarray:
    """SURFACE_PALETTE index (uint8) per cell centre; later paints win (see SurfacePaints)."""
    idx = np.zeros(cell_x.shape, np.uint8)
    # Per row / column extent: a polygon only tests the rows and columns its bounds can touch
    # (the tile grid is rotated a little against the world axes, so this is a band, not a point).
    row_x, row_z = (cell_x.min(axis=1), cell_x.max(axis=1)), (cell_z.min(axis=1), cell_z.max(axis=1))
    col_x, col_z = (cell_x.min(axis=0), cell_x.max(axis=0)), (cell_z.min(axis=0), cell_z.max(axis=0))
    for i in paints.near(cell_x.min(), cell_z.min(), cell_x.max(), cell_z.max()):
        poly = paints.polys[i]
        minx, minz, maxx, maxz = poly.bounds
        rows = np.nonzero((row_x[1] >= minx) & (row_x[0] <= maxx) & (row_z[1] >= minz) & (row_z[0] <= maxz))[0]
        cols = np.nonzero((col_x[1] >= minx) & (col_x[0] <= maxx) & (col_z[1] >= minz) & (col_z[0] <= maxz))[0]
        if not len(rows) or not len(cols):
            continue
        sub = np.ix_(rows, cols)
        hit = shapely.intersects_xy(poly, cell_x[sub].ravel(), cell_z[sub].ravel()).reshape(len(rows), len(cols))
        block = idx[sub]
        block[hit] = paints.classes[i]
        idx[sub] = block
    return idx
