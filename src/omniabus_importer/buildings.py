"""Buildings from OSM footprints: extruded walls with flat or gabled roofs.

Heights come from `height`, else `building:levels` (+ `roof:levels`), else a default per
building type. Colours are picked deterministically from the OSM id, so a re-import
produces the same town.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np
import trimesh
from shapely.geometry import Polygon

LEVEL_HEIGHT = 3.0  # m
ROOF_PITCH = math.radians(35.0)
SINK = 0.5  # m, walls start below the lowest ground point so no gap shows on slopes

# Default number of levels by building type (Austrian town/suburb).
DEFAULT_LEVELS = {
    "house": 2, "detached": 2, "semidetached_house": 2, "terrace": 2, "bungalow": 1,
    "residential": 3, "apartments": 4, "dormitory": 4,
    "garage": 1, "garages": 1, "carport": 1, "shed": 1, "hut": 1, "cabin": 1, "roof": 1,
    "greenhouse": 1, "barn": 1, "farm_auxiliary": 1, "stable": 1,
    "commercial": 3, "retail": 2, "office": 4, "industrial": 2, "warehouse": 2,
    "school": 3, "kindergarten": 1, "hospital": 5, "church": 3, "chapel": 1,
    "public": 3, "civic": 3, "hotel": 4, "service": 1, "transformer_tower": 1,
}
GABLED_TYPES = {"house", "detached", "semidetached_house", "terrace", "bungalow", "farm",
                "barn", "farm_auxiliary", "stable", "hut", "cabin", "chapel"}
FLAT_ROOF_SHAPES = {"flat"}
PITCHED_ROOF_SHAPES = {"gabled", "hipped", "half-hipped", "gambrel", "mansard", "saltbox"}

# Typical Upper Austrian facade plaster tones (kept below pure white so walls read in sunlight).
WALL_COLOURS = [(0.80, 0.77, 0.70), (0.84, 0.80, 0.68), (0.78, 0.74, 0.66), (0.82, 0.76, 0.66),
                (0.74, 0.74, 0.72), (0.80, 0.72, 0.62), (0.85, 0.82, 0.74), (0.76, 0.70, 0.64),
                (0.83, 0.78, 0.60), (0.78, 0.70, 0.68)]
ROOF_RED = [(0.55, 0.22, 0.16), (0.48, 0.20, 0.15), (0.40, 0.25, 0.20), (0.35, 0.33, 0.32)]
ROOF_FLAT = [(0.42, 0.42, 0.42), (0.50, 0.49, 0.47), (0.36, 0.37, 0.38)]


@dataclass
class BuildingSpec:
    osm_id: int
    footprint: Polygon  # tile frame (x, z)
    height: float  # m, ground to eave (flat roof: to the top)
    gabled: bool
    levels: int = 1  # storeys below the eave (from building:levels, else estimated)


def _num(v: str | None) -> float | None:
    if not v:
        return None
    try:
        return float(v.replace("m", "").replace(",", ".").split(";")[0].strip())
    except ValueError:
        return None


def building_spec(osm_id: int, tags, footprint: Polygon) -> BuildingSpec | None:
    btype = tags.get("building", "yes")
    if btype in ("no", "construction", "ruins", "collapsed") or footprint.area < 4.0:
        return None
    roof_shape = tags.get("roof:shape")
    area = footprint.area
    rect = footprint.minimum_rotated_rectangle
    rectangular = rect.area > 0 and area / rect.area > 0.85
    if roof_shape in PITCHED_ROOF_SHAPES:
        gabled = rectangular
    elif roof_shape in FLAT_ROOF_SHAPES:
        gabled = False
    else:
        gabled = rectangular and (btype in GABLED_TYPES or (btype == "yes" and area < 250.0))

    height = _num(tags.get("height"))
    levels = _num(tags.get("building:levels"))
    if height is not None:
        if gabled:
            # `height` includes the roof: estimate the eave height.
            height = max(2.5, height - _gable_rise(rect))
    else:
        if levels is None:
            levels = DEFAULT_LEVELS.get(btype, 2 if area < 400 else 3)
        height = max(levels, 1) * LEVEL_HEIGHT
        if btype in ("industrial", "warehouse"):
            height = max(height, 7.0)
    if levels is None:
        levels = height / LEVEL_HEIGHT
    return BuildingSpec(osm_id, footprint, height, gabled, max(1, int(round(levels))))


def facade_uv(n_vertices: int, base: float, levels: int, eave: float) -> np.ndarray:
    """Per-vertex facade data for the game's building shader, stored as UV:
    u = levels * 1000 + (base + 500), v = eave height (absolute metres).
    The shader derives storey height = (eave - base) / levels and lays out window rows
    from the ground floor up; nothing above the eave (gables) gets windows."""
    return np.tile([levels * 1000.0 + base + 500.0, eave], (n_vertices, 1))


def _gable_rise(rect: Polygon) -> float:
    pts = np.array(rect.exterior.coords)[:4]
    sides = [np.linalg.norm(pts[i] - pts[(i + 1) % 4]) for i in range(2)]
    return 0.5 * min(sides) * math.tan(ROOF_PITCH)


def _to_world(mesh: trimesh.Trimesh, base: float) -> trimesh.Trimesh:
    """trimesh extrudes in the XY plane along +Z; map (x, y, z) -> (x, base + z, y).
    Swapping axes mirrors the mesh, so the faces are flipped back to point outwards."""
    v = mesh.vertices
    out = trimesh.Trimesh(np.column_stack([v[:, 0], base + v[:, 2], v[:, 1]]), mesh.faces[:, ::-1], process=False)
    return out


def building_mesh(spec: BuildingSpec, base: float) -> tuple[trimesh.Trimesh, trimesh.Trimesh | None]:
    """(walls incl. flat roof, pitched roof or None). `base` = lowest ground height under the footprint."""
    poly = spec.footprint.buffer(0)
    if poly.geom_type != "Polygon":
        poly = max(poly.geoms, key=lambda g: g.area)
    walls = _to_world(trimesh.creation.extrude_polygon(poly, spec.height + SINK), base - SINK)
    if not spec.gabled:
        return walls, None
    rect = np.array(spec.footprint.minimum_rotated_rectangle.exterior.coords)[:4]
    # Ridge along the long axis.
    if np.linalg.norm(rect[1] - rect[0]) < np.linalg.norm(rect[2] - rect[1]):
        rect = np.roll(rect, -1, axis=0)
    a, b, c, d = rect  # a-b and c-d are the long sides
    eave = base + spec.height
    rise = 0.5 * np.linalg.norm(c - b) * math.tan(ROOF_PITCH)
    m1 = (a + d) / 2
    m2 = (b + c) / 2
    P = lambda p, y: [p[0], y, p[1]]
    verts = np.array([P(a, eave), P(b, eave), P(c, eave), P(d, eave), P(m1, eave + rise), P(m2, eave + rise)])
    # Two roof planes and two gable triangles; winding fixed below by orienting normals outwards.
    faces = np.array([[0, 1, 5], [0, 5, 4], [2, 3, 4], [2, 4, 5], [1, 2, 5], [3, 0, 4]])
    roof = trimesh.Trimesh(verts, faces, process=False)
    centre = verts[:4].mean(axis=0)
    n = roof.face_normals
    fc = roof.triangles_center
    flip = np.einsum("ij,ij->i", n, fc - centre) < 0
    roof.faces[flip] = roof.faces[flip][:, ::-1]
    return walls, roof


def colours(osm_id: int, gabled: bool) -> tuple[tuple, tuple]:
    rng = random.Random(osm_id)
    wall = rng.choice(WALL_COLOURS)
    roof = rng.choice(ROOF_RED if gabled else ROOF_FLAT)
    return wall, roof


SHOP_BUILDING_TYPES = {"retail", "commercial", "supermarket", "kiosk"}
SHOP_AMENITIES = {"restaurant", "cafe", "pharmacy", "bank", "fast_food", "bar", "pub",
                  "ice_cream", "post_office", "bureau_de_change"}
SHOPFRONT_ROAD_DISTANCE = 30.0  # m: a wall farther from any road is a back wall


def is_shop_poi(tags) -> bool:
    return "shop" in tags or tags.get("amenity") in SHOP_AMENITIES


def shopfront_faces(walls: trimesh.Trimesh, roads) -> np.ndarray:
    """Boolean mask of wall faces that face a road (shop fronts).

    A vertical face counts when the nearest road is within SHOPFRONT_ROAD_DISTANCE and lies
    in front of it (outward normal pointing towards the road). `roads`: shapely geometry of
    road centre lines in the tile frame (x, z).
    """
    import shapely

    normals = walls.face_normals
    vertical = np.abs(normals[:, 1]) < 0.3
    mask = np.zeros(len(normals), bool)
    if roads is None or not vertical.any():
        return mask
    centres = walls.triangles_center
    idx = np.nonzero(vertical)[0]
    pts = shapely.points(centres[idx][:, [0, 2]])
    nearest = shapely.shortest_line(pts, roads)
    coords = shapely.get_coordinates(nearest).reshape(-1, 2, 2)
    d = coords[:, 1] - coords[:, 0]
    dist = np.linalg.norm(d, axis=1)
    toward = np.einsum("ij,ij->i", normals[idx][:, [0, 2]], d / np.maximum(dist[:, None], 1e-9))
    mask[idx] = (dist < SHOPFRONT_ROAD_DISTANCE) & (toward > 0.4)
    return mask
