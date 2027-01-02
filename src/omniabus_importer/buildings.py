"""Buildings from OSM footprints: extruded walls with flat or gabled roofs.

Heights come from `height`, else `building:levels` (+ `roof:levels`), else a default per
building type. A building with `min_height` / `building:min_level` (a skywalk, an upper floor
over a passage) starts that high above the ground; so do building=bridge and building=roof
(an open shelter: a thin slab) without them. Colours are picked deterministically from the
OSM id, so a re-import produces the same town.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import shapely
import trimesh
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from .nearest import NearestEdge

LEVEL_HEIGHT = 3.0  # m
ROOF_PITCH = math.radians(35.0)
SINK = 0.5  # m, walls start below the lowest ground point so no gap shows on slopes
BRIDGE_CLEARANCE = 4.5  # m under a building=bridge (skywalk) without min_height/building:min_level
ROOF_TOP = 4.0  # m: top of a building=roof without height/building:levels (a bus fits under it)
ROOF_CANOPY = 0.5  # m: thickness of a building=roof without min_height/building:min_level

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
    levels: int = 1  # storeys between min_height and the eave (from building:levels, else estimated)
    min_height: float = 0.0  # m above the ground where the building starts (0: on the ground)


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
    tagged_height = height is not None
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

    # Raised buildings. building:levels counts from the ground, the levels below min_level included.
    min_height = _num(tags.get("min_height"))
    min_level = _num(tags.get("building:min_level"))
    if min_height is None and min_level:
        min_height = min_level * LEVEL_HEIGHT
    thickness = LEVEL_HEIGHT
    if min_height is None and btype == "roof":
        if not tagged_height:  # building:levels=1 alone (3 m) would still hit a bus
            height = max(height, ROOF_TOP)
        min_height = max(height - ROOF_CANOPY, 0.0)
    if btype == "roof":
        thickness = ROOF_CANOPY
    if min_height is None and btype == "bridge":
        min_height = BRIDGE_CLEARANCE
    min_height = max(min_height or 0.0, 0.0)
    if min_height > 0 and (height <= min_height or (not tagged_height and height - min_height < thickness)):
        height = min_height + thickness

    if min_height > 0:
        if levels is not None and min_level is not None and levels - min_level >= 1:
            levels -= min_level
        else:
            levels = (height - min_height) / LEVEL_HEIGHT
    elif levels is None:
        levels = height / LEVEL_HEIGHT
    return BuildingSpec(osm_id, footprint, height, gabled, max(1, int(round(levels))), min_height)


BLIND_EAVE_DROP = 1.0  # m: blind walls get their eave this far below the ground (facade_uv)


def facade_uv(n_vertices: int, base: float, levels: int, eave: float,
              blind: np.ndarray | None = None) -> np.ndarray:
    """Per-vertex facade data for the game's building shader, stored as UV:
    u = levels * 1000 + (base + 500), v = eave height (absolute metres).
    The shader derives storey height = (eave - base) / levels and lays out window rows
    from the ground floor up; nothing above the eave (gables) gets windows.
    `blind` (per-vertex mask): plain walls without windows or cornice, e.g. inside a passage.
    Their eave is put below the ground height (BLIND_EAVE_DROP), so no storey row lies below it
    and the cornice band under the eave stays underground."""
    uv = np.tile([levels * 1000.0 + base + 500.0, eave], (n_vertices, 1))
    if blind is not None:
        uv[blind, 1] = base - BLIND_EAVE_DROP
    return uv


def _gable_rise(rect: Polygon) -> float:
    pts = np.array(rect.exterior.coords)[:4]
    sides = [np.linalg.norm(pts[i] - pts[(i + 1) % 4]) for i in range(2)]
    return 0.5 * min(sides) * math.tan(ROOF_PITCH)


# --- Building passages (tunnel=building_passage): the way runs through a building, so the walls
# get an opening where it enters and leaves, with side walls and a ceiling in between.
PASSAGE_CLEARANCE = {"road": 3.5, "bus": 4.0, "footway": 2.5}  # m, without a maxheight/height tag
PASSAGE_MIN_CLEARANCE = 2.2  # m: a lower opening (low building, odd tag) is not cut
PASSAGE_MAX_CLEARANCE = 6.0
PASSAGE_LINTEL = 0.4  # m of wall kept above the ceiling, at least
PASSAGE_END_OVERSHOOT = 1.5  # m: the way ends on the wall; the opening is cut a bit beyond it
PASSAGE_MIN_HALF_WIDTH = 1.0
BUS_MIN_HALF_WIDTH = 2.0


@dataclass
class Passage:
    way_id: int
    line: LineString  # tile frame (x, z)
    half_width: float  # m, the opening is this wide to either side of the line
    clearance: float  # m above `floor`
    floor: float  # absolute y of the passage floor (the highest ground along it)
    beside: Polygon | None = None  # the opening takes this in too (the carriageway lies further out)


def passage_clearance(tags, kind: str) -> float:
    """Free height: maxheight, else height, else the default for `kind` (road | bus | footway)."""
    for key in ("maxheight", "height"):
        v = _num(tags.get(key))
        if v is not None:
            return min(max(v, PASSAGE_MIN_CLEARANCE), PASSAGE_MAX_CLEARANCE)
    return PASSAGE_CLEARANCE[kind]


def is_passage(tags) -> bool:
    return tags.get("tunnel") == "building_passage" and "highway" in tags


def passage_for_way(way_id: int, tags, xz: np.ndarray, floor: float, bus: bool = False) -> Passage | None:
    """A passage from a building_passage way (`xz` tile-frame points); None when the way is no
    route for traffic (e.g. an unknown highway value)."""
    from .road_profile import path_width, road_profile  # local: road_profile is unrelated to the mesher

    if len(xz) < 2:
        return None
    prof = road_profile(tags)
    if prof is not None:
        half = prof.total_half_width
        kind = "bus" if bus else "road"
    else:
        pw = path_width(tags)
        if pw is None:
            return None
        half, kind = pw / 2, "footway"
    if bus:
        half = max(half, BUS_MIN_HALF_WIDTH)
    return Passage(way_id, LineString(xz), max(half, PASSAGE_MIN_HALF_WIDTH), passage_clearance(tags, kind), floor)


def building_opening(poly: Polygon, passage: Passage):
    """(part of the building the passage runs through, the whole corridor, its axis: the way
    extended past the walls); None unless the passage reaches the outside. The shell is cut with the corridor (it reaches past the walls),
    not with the part inside: a way node on a wall would leave a zero-width sliver of wall."""
    line = passage.line
    pts = [np.array(c) for c in line.coords]

    def beyond(end: int, nxt: int):
        d = pts[end] - pts[nxt]
        n = np.linalg.norm(d)
        end_pt = shapely.Point(pts[end])
        at_wall = not poly.contains(end_pt) or poly.boundary.distance(end_pt) < PASSAGE_END_OVERSHOOT
        # A way that ends inside the building (not at a wall) stays a dead end.
        return [pts[end] + d / n * PASSAGE_END_OVERSHOOT] if n > 0 and at_wall else []

    axis = LineString(beyond(0, 1) + pts + beyond(-1, -2))
    corridor = axis.buffer(passage.half_width, cap_style="flat", join_style="mitre")
    if passage.beside is not None:
        corridor = unary_union([corridor, passage.beside])
    region = corridor.intersection(poly)
    # (the walls against the corridor: the corners of `region` are rounded off an oblique wall)
    if region.is_empty or region.area < 1.0 or poly.boundary.intersection(corridor).length < 0.5:
        return None
    return region, corridor, axis


def _polygons(g) -> list[Polygon]:
    parts = [g] if g.geom_type == "Polygon" else [x for x in getattr(g, "geoms", []) if x.geom_type == "Polygon"]
    return [x for x in parts if x.area > 0.05]


def _openings(poly: Polygon, passages, top: float) -> list[tuple[Polygon, float, Polygon]]:
    """(region, ceiling y, corridor) per passage that cuts through the building. Passages whose
    regions overlap share one ceiling (the highest, so no passage ends up lower than its own
    clearance, e.g. a footway running beside a bus passage), so there is no step in it."""
    found = []
    for p in passages:
        opening = building_opening(poly, p)
        if opening is None:
            continue
        ceiling = min(p.floor + p.clearance, top - PASSAGE_LINTEL)
        if ceiling - p.floor < PASSAGE_MIN_CLEARANCE:
            continue  # the building is too low to be driven through
        found.append([opening[0], ceiling, opening[1]])
    merged = True
    while merged:
        merged = False
        for i in range(len(found)):
            for j in range(i + 1, len(found)):
                if found[i][0].intersection(found[j][0]).area > 0.05:
                    found[i] = [unary_union([found[i][0], found[j][0]]), max(found[i][1], found[j][1]),
                                unary_union([found[i][2], found[j][2]])]
                    del found[j]
                    merged = True
                    break
            if merged:
                break
    return [(region, ceiling, corridor) for region, ceiling, corridor in found if region.area > 0.05]


def _lintel(poly: Polygon, region, ceiling: float, top: float) -> trimesh.Trimesh:
    """The wall mass above an opening: its underside is the ceiling, its top continues the roof
    deck. Only the faces on the building's walls (outer ring and courtyards) are kept (the sides above the opening are
    inside the neighbouring walls)."""
    pieces = [_to_world(trimesh.creation.extrude_polygon(g, top - ceiling), ceiling) for g in _polygons(region)]
    m = trimesh.util.concatenate(pieces)
    vertical = np.abs(m.face_normals[:, 1]) < 0.3
    centres = m.triangles_center
    on_wall = shapely.distance(shapely.points(centres[:, [0, 2]]), poly.boundary) < 1e-3
    return trimesh.Trimesh(m.vertices, m.faces[~vertical | on_wall], process=False)


def _to_world(mesh: trimesh.Trimesh, base: float) -> trimesh.Trimesh:
    """trimesh extrudes in the XY plane along +Z; map (x, y, z) -> (x, base + z, y).
    Swapping axes mirrors the mesh, so the faces are flipped back to point outwards."""
    v = mesh.vertices
    out = trimesh.Trimesh(np.column_stack([v[:, 0], base + v[:, 2], v[:, 1]]), mesh.faces[:, ::-1], process=False)
    return out


def building_mesh(spec: BuildingSpec, base: float,
                  passages: tuple[Passage, ...] | list[Passage] = ()) -> tuple[trimesh.Trimesh, trimesh.Trimesh | None]:
    """(walls incl. flat roof, pitched roof or None). `base` = lowest ground height under the footprint.

    `passages` (tunnel=building_passage ways through this building) are cut into the walls as
    short tunnels: an opening where the way enters and leaves, side walls and a ceiling."""
    poly = spec.footprint.buffer(0)
    if poly.geom_type != "Polygon":
        poly = max(poly.geoms, key=lambda g: g.area)
    top = base + spec.height
    if spec.min_height > 0:
        # Raised (skywalk, canopy): nothing below the lowest level, so no passage to cut either.
        walls = _to_world(trimesh.creation.extrude_polygon(poly, spec.height - spec.min_height), base + spec.min_height)
        return walls, _gable(spec, base)
    openings = _openings(poly, passages, top)
    if openings:
        # (on a 0.1 mm grid: no wall of zero thickness where a side of the footprint lies on the cut)
        shell = poly.difference(unary_union([corridor for _, _, corridor in openings]), grid_size=1e-4)
        pieces = [_to_world(trimesh.creation.extrude_polygon(g, spec.height + SINK), base - SINK)
                  for g in _polygons(shell)]
        for region, ceiling, _ in openings:
            pieces.append(_lintel(poly, region, ceiling, top))
        walls = trimesh.util.concatenate(pieces)
    else:
        walls = _to_world(trimesh.creation.extrude_polygon(poly, spec.height + SINK), base - SINK)
    return walls, _gable(spec, base)


def _gable(spec: BuildingSpec, base: float) -> trimesh.Trimesh | None:
    """The pitched roof on the eave (base + spec.height), or None for a flat roof."""
    if not spec.gabled:
        return None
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
    return roof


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


def _on_outline(walls: trimesh.Trimesh, outline) -> np.ndarray:
    """Boolean mask of faces lying on `outline` (the footprint's boundary, tile frame (x, z))."""
    return shapely.distance(shapely.points(walls.triangles_center[:, [0, 2]]), outline) < 1e-3


def passage_wall_faces(walls: trimesh.Trimesh, outline) -> np.ndarray:
    """Boolean mask of the side walls of passages: vertical faces off the footprint's boundary
    (outer ring and courtyards). They get no windows (facade_uv `blind`)."""
    return (np.abs(walls.face_normals[:, 1]) < 0.3) & ~_on_outline(walls, outline)


PASSAGE_NEIGHBOUR_REACH = 1.0  # m: a neighbour's wall this close to a cut building borders its passage


class PassageZone(NamedTuple):
    """A passage cut through a building, as its neighbours see it."""
    area: Polygon  # the corridor near the building (within PASSAGE_NEIGHBOUR_REACH): candidate walls
    region: Polygon  # the part of the building the passage runs through (what is cut)
    axis: LineString  # the way, extended past the walls like the cut
    half_width: float


def passage_zones(poly: Polygon, passages, top: float) -> list[PassageZone]:
    """The passages cut through the building `poly` (as building_mesh cuts them, `top` = absolute
    roof deck height), for the walls of neighbours they run along."""
    reach = poly.buffer(PASSAGE_NEIGHBOUR_REACH)
    out = []
    for p in passages:  # one at a time, to keep each one's axis (crossing passages share a cut)
        if not _openings(poly, [p], top):
            continue  # not cut (e.g. too low)
        region, corridor, axis = building_opening(poly, p)
        area = corridor.intersection(reach)
        if not area.is_empty:
            out.append(PassageZone(area, region, axis, p.half_width))
    return out


def split_footprint(poly: Polygon, zones) -> Polygon:
    """`poly` with extra vertices next to the corners of the cut `zones` (PassageZone.region) within
    PASSAGE_NEIGHBOUR_REACH, so a wall along a passage is split where the passage ends (a wall is
    extruded as two full-height triangles per segment, classified by their centres)."""
    corners = shapely.points(np.vstack([shapely.get_coordinates(z.region.boundary) for z in zones]))

    def ring(coords):
        line = LineString(coords)
        near = corners[shapely.distance(corners, line) <= PASSAGE_NEIGHBOUR_REACH]
        if not len(near):
            return list(coords)
        d = sorted({line.project(q) for q in shapely.points([c[:2] for c in coords[:-1]])}
                   | {line.project(q) for q in near})
        out = [line.interpolate(x).coords[0] for x in d]
        out = [c for k, c in enumerate(out) if k == 0 or np.hypot(c[0] - out[k - 1][0], c[1] - out[k - 1][1]) > 1e-6]
        return out + [out[0]]

    return Polygon(ring(list(poly.exterior.coords)), [ring(list(r.coords)) for r in poly.interiors])


def neighbour_passage_faces(walls: trimesh.Trimesh, zones) -> np.ndarray:
    """Boolean mask of a building's vertical faces that form a side of the passages `zones` cut
    through other buildings (the way runs along its wall), so they get no windows. A face counts
    when it lies in a zone's area, faces the way, and a ray from it sideways towards the way meets
    the cut part of the building within PASSAGE_NEIGHBOUR_REACH: a street facade at the passage
    mouth, or a wall continuing past the mouth, keeps its facade."""
    normals = walls.face_normals
    mask = np.zeros(len(normals), bool)
    vertical = np.abs(normals[:, 1]) < 0.3
    if not zones or not vertical.any():
        return mask
    centres = walls.triangles_center[:, [0, 2]]
    pts = shapely.points(centres)
    for z in zones:
        idx = np.flatnonzero(vertical & shapely.intersects(pts, z.area))
        if not len(idx):
            continue
        near = shapely.get_coordinates(shapely.line_interpolate_point(z.axis, shapely.line_locate_point(z.axis, pts[idx])))
        d = near - centres[idx]
        dist = np.linalg.norm(d, axis=1)
        d /= np.maximum(dist[:, None], 1e-9)
        facing = np.einsum("ij,ij->i", normals[idx][:, [0, 2]], d) > 0.7
        # A short ray from the wall sideways towards the way must meet the cut part of the building.
        ray = shapely.linestrings(np.stack([centres[idx], centres[idx] + d * np.minimum(dist, PASSAGE_NEIGHBOUR_REACH)[:, None]], axis=1))
        mask[idx[facing & shapely.intersects(ray, z.region)]] = True
    return mask


def shopfront_faces(walls: trimesh.Trimesh, roads, outline=None) -> np.ndarray:
    """Boolean mask of wall faces that face a road (shop fronts).

    A vertical face counts when the nearest road is within SHOPFRONT_ROAD_DISTANCE and lies
    in front of it (outward normal pointing towards the road). `roads`: shapely geometry of
    road centre lines in the tile frame (x, z), or a `NearestEdge` of it (the same mask, faster).
    `outline` (the footprint's boundary): when given, only faces on it count, so the side walls of
    a passage are no shop fronts.
    """
    normals = walls.face_normals
    vertical = np.abs(normals[:, 1]) < 0.3
    mask = np.zeros(len(normals), bool)
    if roads is None or not vertical.any():
        return mask
    centres = walls.triangles_center
    idx = np.nonzero(vertical)[0]
    xz = centres[idx][:, [0, 2]]
    pts = shapely.points(xz)
    if isinstance(roads, NearestEdge):
        d = roads.nearest_xy(pts) - xz
    else:
        coords = shapely.get_coordinates(shapely.shortest_line(pts, roads)).reshape(-1, 2, 2)
        d = coords[:, 1] - coords[:, 0]
    dist = np.linalg.norm(d, axis=1)
    toward = np.einsum("ij,ij->i", normals[idx][:, [0, 2]], d / np.maximum(dist[:, None], 1e-9))
    mask[idx] = (dist < SHOPFRONT_ROAD_DISTANCE) & (toward > 0.4)
    if outline is not None:
        mask &= _on_outline(walls, outline)
    return mask
