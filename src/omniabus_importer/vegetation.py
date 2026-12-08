"""Vegetation and ground cover from OSM: single trees, tree rows, woods, land-use classes.

Placement inside woods is pseudo-random with the OSM id as seed, so a re-import gives the
same forest. Trees are never placed on roads or inside buildings.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import Polygon

from .nearest import NearestEdge

BROADLEAF, CONIFER = 0, 1
WOOD_SPACING = 7.0  # m, mean distance between trees in woods
ROW_SPACING = 8.0  # m between trees in a tree row

# Ground colour (sRGB) by land use / natural surface. Unlisted: default grass.
GROUND_DEFAULT = (0.36, 0.48, 0.27)
GROUND_COLOURS = {
    "forest": (0.20, 0.32, 0.16), "wood": (0.20, 0.32, 0.16), "scrub": (0.33, 0.40, 0.22),
    "meadow": (0.42, 0.55, 0.28), "grass": (0.40, 0.54, 0.29), "village_green": (0.40, 0.54, 0.29),
    "park": (0.38, 0.52, 0.28), "garden": (0.37, 0.50, 0.27), "orchard": (0.38, 0.49, 0.25),
    "farmland": (0.52, 0.47, 0.30), "farmyard": (0.47, 0.44, 0.36),
    "residential": (0.43, 0.46, 0.36), "commercial": (0.47, 0.47, 0.44), "retail": (0.47, 0.47, 0.44),
    "industrial": (0.46, 0.45, 0.42), "railway": (0.42, 0.39, 0.35), "cemetery": (0.36, 0.45, 0.28),
    "allotments": (0.40, 0.48, 0.28), "construction": (0.50, 0.45, 0.38), "parking": (0.40, 0.40, 0.40),
    "water": (0.22, 0.33, 0.40), "wetland": (0.32, 0.40, 0.30),
}
# Draw order: later entries win where areas overlap.
GROUND_PRIORITY = ["residential", "commercial", "retail", "industrial", "railway", "construction",
                   "farmland", "farmyard", "meadow", "grass", "village_green", "allotments", "orchard",
                   "cemetery", "park", "garden", "scrub", "wetland", "forest", "wood", "parking", "water"]
# Ground-cover palette of the tile (groundcover.bin values index it): 0 = no land-use area.
# The game owns the colours (a copy of GROUND_DEFAULT / GROUND_COLOURS).
GROUND_PALETTE = ("default", *GROUND_PRIORITY)


@dataclass
class Tree:
    x: float
    z: float
    height: float
    kind: int  # BROADLEAF or CONIFER


def ground_class(tags) -> str | None:
    for key in ("landuse", "natural", "leisure", "amenity"):
        v = tags.get(key)
        if v in GROUND_COLOURS:
            return v
    return None


def tree_kind(tags, default: int = BROADLEAF) -> int:
    leaf = tags.get("leaf_type")
    if leaf == "needleleaved":
        return CONIFER
    if leaf == "broadleaved":
        return BROADLEAF
    if leaf == "mixed":
        return -1  # caller picks per tree
    return default


def tree_height(tags, rng: random.Random, kind: int) -> float:
    try:
        return float(tags.get("height", "").replace("m", "").strip())
    except ValueError:
        pass
    return rng.uniform(14.0, 24.0) if kind == CONIFER else rng.uniform(8.0, 16.0)


def fill_wood(osm_id: int, poly: Polygon, tags, blocked) -> list[Tree]:
    """Jittered grid of trees inside a wood polygon, skipping `blocked` areas (roads, buildings)."""
    rng = random.Random(osm_id)
    kind_default = tree_kind(tags)
    minx, miny, maxx, maxy = poly.bounds
    xs = np.arange(minx, maxx, WOOD_SPACING)
    zs = np.arange(miny, maxy, WOOD_SPACING)
    if len(xs) == 0 or len(zs) == 0:
        return []
    gx, gz = np.meshgrid(xs, zs)
    jit = np.array([[rng.uniform(-0.4, 0.4) * WOOD_SPACING for _ in range(2)] for _ in range(gx.size)])
    px = gx.ravel() + jit[:, 0]
    pz = gz.ravel() + jit[:, 1]
    inside = shapely.contains_xy(poly, px, pz)
    if blocked is not None:
        inside &= ~shapely.contains_xy(blocked, px, pz)
    trees = []
    for x, z in zip(px[inside], pz[inside]):
        kind = kind_default if kind_default >= 0 else (CONIFER if rng.random() < 0.5 else BROADLEAF)
        trees.append(Tree(float(x), float(z), tree_height({}, rng, kind), kind))
    return trees


def clear_of(trees: list[Tree], blocked, max_shift: float = 4.5, margin: float = 1.0) -> list[Tree]:
    """Mapped trees standing in a `blocked` area (roads, buildings): OSM positions are often a few
    metres off, so move each one to just outside the nearest edge (`margin` beyond it); drop it if
    that is more than `max_shift` away or the new spot is blocked as well."""
    if blocked is None or not trees:
        return trees
    xs = np.array([t.x for t in trees])
    zs = np.array([t.z for t in trees])
    inside = shapely.contains_xy(blocked, xs, zs)
    edge = NearestEdge(blocked.boundary) if inside.any() else None
    kept = []
    for t, hit in zip(trees, inside):
        if not hit:
            kept.append(t)
            continue
        p = shapely.Point(t.x, t.z)
        q = edge.nearest(p)
        d = p.distance(q)
        if d + margin > max_shift or d < 1e-6:
            continue
        nx = q.x + (q.x - t.x) / d * margin
        nz = q.y + (q.y - t.z) / d * margin
        if shapely.contains_xy(blocked, nx, nz):
            continue
        kept.append(Tree(float(nx), float(nz), t.height, t.kind))
    return kept


def tree_row(osm_id: int, line: np.ndarray, tags) -> list[Tree]:
    rng = random.Random(osm_id)
    kind = max(tree_kind(tags), 0)
    seg = np.linalg.norm(np.diff(line, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    trees = []
    for d in np.arange(ROW_SPACING / 2, cum[-1], ROW_SPACING):
        i = min(int(np.searchsorted(cum, d)) - 1, len(seg) - 1)
        t = (d - cum[i]) / max(seg[i], 1e-9)
        p = line[i] + (line[i + 1] - line[i]) * t
        trees.append(Tree(float(p[0]), float(p[1]), tree_height(tags, rng, kind), kind))
    return trees


def rasterize_ground(classes: list[tuple[str, Polygon]], grid_x: np.ndarray, grid_z: np.ndarray) -> np.ndarray:
    """GROUND_PALETTE index (uint8) per grid point from land-use polygons; priority order decides overlaps."""
    idx = np.zeros(grid_x.shape, np.uint8)
    order = {c: i for i, c in enumerate(GROUND_PALETTE)}
    for cls, poly in sorted(classes, key=lambda cp: order[cp[0]]):
        minx, minz, maxx, maxz = poly.bounds
        sel = (grid_x >= minx) & (grid_x <= maxx) & (grid_z >= minz) & (grid_z <= maxz)
        if not sel.any():
            continue
        inside = shapely.intersects_xy(poly, grid_x[sel], grid_z[sel])  # boundary counts
        rows, cols = np.nonzero(sel)
        idx[rows[inside], cols[inside]] = order[cls]
    return idx
