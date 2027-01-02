"""Bridges and tunnels: profiles, structure geometry and the optional tile part structures.bin.

The road (or path, or track) surface on a bridge or in a tunnel stays with the roads (meshes.glb)
and with RAIL; this module decides the HEIGHTS of those ways and the structure around them
(contract `structures`, part_version 1):

- Bridges: a deck per bridge (ways chained end to end; all ways on one man_made=bridge outline
  share one deck that spans the outline). Road and path decks follow a vertical curve between
  their abutments: a slight crest, raised where something of a lower layer passes underneath
  (road, rail, path, waterway) so it keeps its clearance, with grades limited from the ends.
  Rail decks are a straight interpolation between the track heights at their ends (cross-pair
  rule with RAIL). Supports: abutments at both true ends, piers spaced by type that never stand
  on a way underneath and only where the deck is high enough.
- Tunnels (tunnel=yes|covered, covered major roads, culverts): the way keeps its course; a
  tunnel's level runs straight between its ends and is lowered (grade-limited) where the ground
  would not cover the tube; a covered road ("Einhausung") stays at its ground level. The tube
  runs from portal to portal (the OSM ends); carriageways close together share one tube, a tube
  widens where a ramp branches off inside it. At each portal a terrain hole removes the ground
  that would cover the tube mouth.
- Carve pass (last, after roads/water/rail): the cover fill
  raises the ground over a tube to above its roof (cut-and-cover: the park on top); ground
  poking into a deck is cut below its underside.

Everything is decided once in the region's working frame; `split_by_owner` then cuts decks and
tubes at tile edges (the cut point appears in both tiles, flagged OPEN) and `pack` writes a
tile's part.
"""

from __future__ import annotations

import math
import re
import struct
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import scipy.sparse as sp
import shapely
from scipy.sparse.linalg import spsolve
from shapely.geometry import LineString, Polygon
from shapely.ops import nearest_points, substring

PART_VERSION = 1
ENCODING = "omniabus-structures-v1"
MAGIC = b"OBST"

# Deck structure types (contract)
BEAM, ARCH, TRUSS, SUSPENSION, CABLE_STAYED, TIED_ARCH = range(6)
# Materials
CONCRETE, STEEL, STONE, BRICK, WOOD = range(5)
# Carries
ROAD, RAIL, PATH, MIXED, WATER = range(5)
# Flags
START_OPEN, END_OPEN, NO_DECK_TOP = 1, 2, 4
UNLIT, GALLERY = 4, 8
# Parapets
P_NONE, P_RAILING, P_CONCRETE, P_STONE, P_NOISE, P_WOOD = range(6)
# Supports
COLUMN, WALL_PIER, ABUTMENT, PYLON = range(4)
# Tunnel shapes
BOX, ARCHED, PIPE = range(3)
OSM_WAY, OSM_RELATION = 1, 2

DECK_STEP = 2.0  # m, max distance between deck points
TUNNEL_STEP = 10.0  # m, max distance between tunnel points
TUBE_TOLERANCE = 0.02  # m a tube's floor/centre may leave the road's own profile between its points
TRACK_HEIGHT = 0.65  # m, rail track level above the formation (deck top / tube floor), cross-pair rule
PARAPET_MARGIN = 0.5  # m, deck edge beyond the outermost surface (parapet)
MIN_PIER_HEIGHT = 2.0  # m of free space under the deck before a pier is placed
MAX_GRADE = {ROAD: 0.06, PATH: 0.08, RAIL: 0.025}
# Clearance above something passing underneath (m, from its surface to the deck underside).
CLEARANCE = {"road": 4.5, "path": 2.5, "rail": 5.7, "river": 3.0, "canal": 3.0, "stream": 0.8, "ditch": 0.5}
# Clear tube heights (m above the road/formation) and the ground cover a tube needs.
# Clear height floor -> crown (contract tile-parts 14:15, binding for rail + structures).
TUBE_HEIGHT = {ROAD: 5.5, PATH: 2.7, RAIL: 6.5}
TRAM_TUBE_HEIGHT = 5.0  # m, tram / light rail / funicular
PROFILE_COVER = 1.5  # m of cover the tunnel profile is lowered to (coordinator rule 13:30)
TUNNEL_GRADE = {ROAD: 0.07, PATH: 0.08}  # rail: tram/light rail 6 %, heavy rail 2.5 % (tunnel_grade)
PORTAL_COVER = 1.5  # m above the crown: where the portal hole ends inside the hill
HOLE_MARGIN = 1.0  # m, hole wider than the tube on each side
PORTAL_HOLE_IN = 6.0  # m, a portal hole reaches at least this far into the tube (over the fill's edge)
HOLE_OUTWARD = 4.0  # m, hole reaches this far out of the portal over the cutting
TUBE_SHELL = 0.5  # m, wall and roof thickness the game draws around a road/rail/path tube
FILL_COVER = PORTAL_COVER  # m above the crown: the ground over a tube is filled up to this
BURIED_TOLERANCE = 0.3  # m a tube roof (with its shell) may stand above the ground and still count as buried
MIN_TUBE_LENGTH = 6.0  # m: a shorter buried stretch between a portal and the other end is no tube (open cutting)
SHARED_GAP = 3.0  # m: tunnel carriageways whose clear spaces come closer than this share one tube
MERGE_STEP = 2.5  # m: tubes whose floors differ more (stacked levels of a station) keep their own tubes
MERGE_TOLERANCE = 1.5  # m a merged tube's walls may stand off what it holds
ROOF_SLACK = 0.3  # m a merged tube's roof may stand above the highest ceiling it holds
FLOOR_SLACK = 0.3  # m its floor may lie below the lowest floor it holds
ROOM_TOLERANCE = ROOF_SLACK + FLOOR_SLACK  # m the room (ceiling - floor) may vary along one piece
MERGE_SPREAD = 2  # stations (2 m each) over which what a widened station holds spreads to its neighbours
MAX_TUBE_WIDTH, MAX_TUBE_HEIGHT = 60.0, 15.0  # contract limits (clear width / height)
MIN_ROOM = {ROAD: 3.3, PATH: 2.5, RAIL: 4.5}  # m, lowest clear height of a tunnel under an embankment (road: a bus fits)
UNDERPASS_ROOM = 4.0  # m, clear height a larger road goes down for under a low embankment (RoadNetwork._dip)
WIDEST_VAULT = 20.0  # m: a wider vault would hang low over its outer lanes: the tunnel system is a box ...
WIDE_STRETCH = 50.0  # m ... if its tubes are that wide over this length (not only where a ramp branches off)
MOUTH_LOWER = 1.5  # m a road tunnel's mouth may be lower than the tunnel further in (see mouth_room)
SPAN_LENGTH = 45.0  # m: a tunnel of a bus route up to this long also spans what crosses in front of its covered part
ROAD_SHOULDER = 2.0  # m of ground beside a road the road carve keeps level (road_network.FLAT_MARGIN)
SPAN_COVER = TUBE_SHELL + 0.1  # m above the clear space: how thin the ground may lie on such a tube (a path over it)
AT_END = 1.0  # m from the end of a tunnel: what meets it there only leads to it or passes in front of it
PATH_BEYOND = 0.5  # m a path must reach beyond the middle of a tunnel to cross over it
SPAN_LEAD = 0.5  # m the mouth of such a tube lies further out than the rise of its cover needs
THIN_INSET = 0.5  # samples behind the mouth of such a tube where the ground over it begins (1.5 at others)
SPAN_SLOPE = 0.15  # grade at which the ground falls off beside it ...
SPAN_REACH = 8.0  # m ... this far
LOW_MOUTH = 15.0  # m: so far behind its portal a tube may have a lower ceiling (MIN_ROOM at least)
MOUTH_RISE = 0.15  # m per station (2 m) the ceiling rises behind it (more would tilt the floor under the road)
ROOM_MARGIN = 0.3  # m between a tube's roof and the highest ground over it, where that is low
COVERED_MIN_LENGTH = 50.0  # m: shorter covered=yes systems without tunnel:name / tunnel=covered get no box
PATH_HIGHWAYS = ("footway", "path", "cycleway", "steps", "pedestrian", "bridleway", "corridor", "platform",
                 "track")  # never a covered road: a covered path keeps its tunnel/ground handling
COVERED_HIGHWAYS = ("motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link",
                    "secondary", "secondary_link", "tertiary", "tertiary_link")
CUT_BELOW_SURFACE = 0.25  # m: the road carve puts the ground this far below the surface it is given
END_TAPER = 20.0  # m over which a girder thins towards a true end
END_DEPTH = 0.6  # of the depth left at a true end
BOUND_MAX = 1e8  # largest weight of a bound in smooth_above
MIN_DEPTH = 0.3  # m, thinnest girder (where the room above a way below is short)
GROUP_GAP = 3.0  # m between decks of one outline that still close up to each other
TOUCH_DY = 0.75  # m: decks of merging roads side by side within this height difference join (no parapet)
MIN_PIECE = 4.0  # m, shortest deck piece cut where a merging deck or a carriageway comes alongside
WIDEN = 3.5  # m (a lane) a deck edge follows a junction that spreads out at the bridge end; beyond it the side is open
EDGE_STEPS = 5  # parts of a deck edge between two deck points, each tested for a carriageway
EDGE_INSIDE = 0.3  # m: a deck edge this far inside another deck stands on it
HAUNCH = 1.6  # girder depth over a pier, relative to the span depth
HAUNCH_REACH = 0.25  # of the span over which the haunch fades out
HAUNCH_SPAN = 40.0  # m, shorter spans keep a constant depth
PYLON_LEG = 3.0  # m, pylon leg across the deck
PYLON_WIDTH = 3.0  # m, pylon along the deck
PYLON_GAP = 0.5  # m between a deck edge and a pylon leg
PYLON_REACH = 40.0  # m beyond the deck edge a pylon leg may move out to stand clear
GAME_MIN_PYLON = 25.0  # m: the game draws a pylon at least this far above y_top (max(super_height, 25))
PYLON_SHIFT_STEP = 2.5  # m: a pylon moves along the deck in these steps (up to 10 % of it) to stand clear
END_ZONE = 3.0  # m at a true deck end where the embankment may reach into the deck body (abutment)
PIER_SPACING = {  # (structure, carries) -> m between piers; None = no piers between abutments
    BEAM: {ROAD: 35.0, MIXED: 35.0, RAIL: 30.0, PATH: 25.0},
    ARCH: {ROAD: 60.0, MIXED: 60.0, RAIL: 50.0, PATH: 40.0},
    TRUSS: {ROAD: 70.0, MIXED: 70.0, RAIL: 60.0, PATH: 50.0},
    TIED_ARCH: {ROAD: 120.0, MIXED: 120.0, RAIL: 100.0, PATH: 80.0},
    SUSPENSION: {ROAD: 150.0, MIXED: 150.0, RAIL: 150.0, PATH: 120.0},
    CABLE_STAYED: {ROAD: 120.0, MIXED: 120.0, RAIL: 120.0, PATH: 100.0},
}
MIN_CROSSING_SIN = 0.42  # ~25 deg: shallower "crossings" are ways running along a bridge ...
SHALLOW_REACH = 120.0  # m: ... unless they leave each other's footprint on both sides within this
SHARED_NODE_GAP = 1.0  # m: an intersection this close to a node two ways share is where they join
SHARED_CROSSING_REACH = 10.0  # m beyond both half widths around a crossing of two connected ways
RIDER_REACH = 20.0  # m: paths/tracks this close to a road on the same outline ride on its deck
LONG_BRIDGE = 150.0  # m: longer decks get fewer, longer spans
MAX_LONG_SPAN = 90.0  # m
MAPPED_MAX_SPAN = 120.0  # m, longest beam span left between mapped piers (partly mapped long bridges)
MAXHEIGHT_MARGIN = 0.1  # m between a signed maxheight and the structure above it
BELOW_DEFAULT_CLEARANCE = 3.8  # m, maxheight=below_default (lower than the 4 m default, not signed)
STAIR_GRADE = 0.5  # a footbridge climbs this steeply (stairs, steep ramps) to clear a road or railway
NAVIGABLE_CLEARANCE = 7.0  # m above a navigable river (CEMT class, boat/ship=yes)
WATERWAY_WIDTH = {"river": 10.0, "stream": 2.0, "canal": 8.0, "ditch": 1.0, "drain": 1.0}

_STRUCTURES = {"beam": BEAM, "girder": BEAM, "simple-suspension": SUSPENSION, "suspension": SUSPENSION,
               "arch": ARCH, "humpback": ARCH, "truss": TRUSS, "cable-stayed": CABLE_STAYED,
               "tied-arch": TIED_ARCH, "tied_arch": TIED_ARCH}
_MATERIALS = {"concrete": CONCRETE, "reinforced_concrete": CONCRETE, "prestressed_concrete": CONCRETE,
              "steel": STEEL, "metal": STEEL, "iron": STEEL, "stone": STONE, "brick": BRICK, "wood": WOOD,
              "timber": WOOD}
RAILWAYS = ("rail", "light_rail", "tram", "subway", "narrow_gauge", "monorail", "funicular")


# ---------------------------------------------------------------------------------------------
# Tags


def layer_of(tags, default: int) -> int:
    """OSM layer (default where untagged or no number). Works with plain dicts and osmium tag
    lists alike (osmium's get only takes a string default)."""
    value = tags.get("layer")
    try:
        return int(float(value)) if value is not None else default
    except (ValueError, OverflowError):
        return default


def parse_height(value: str | None) -> float | None:
    """A height tag in metres ("4.2", "4,2 m", "13'6\"" in feet and inches); None if it is no number
    (default, none, below_default, ...)."""
    if not value:
        return None
    v = value.strip().lower()
    ft = re.fullmatch(r"(\d+(?:\.\d+)?)\s*'\s*(?:(\d+(?:\.\d+)?)\s*\"?)?", v)
    if ft:
        h = float(ft.group(1)) * 0.3048 + float(ft.group(2) or 0.0) * 0.0254
    else:
        m = re.fullmatch(r"(\d+(?:[.,]\d+)?)\s*(m)?", v)
        if not m:
            return None
        h = float(m.group(1).replace(",", "."))
    return h if 0.5 <= h <= 30.0 else None


def road_clearance(tags) -> float:
    """Clear height a road needs under a bridge (m): maxheight:physical as tagged, else the signed
    maxheight + MAXHEIGHT_MARGIN (the sign stays below the structure), else the default
    CLEARANCE["road"] (also for maxheight=default/none: no restriction, a bus or lorry fits);
    maxheight=below_default (an unsigned low structure, under 4 m): BELOW_DEFAULT_CLEARANCE."""
    phys = parse_height(tags.get("maxheight:physical"))
    if phys is not None:
        return phys
    signed = parse_height(tags.get("maxheight"))
    if signed is not None:
        return signed + MAXHEIGHT_MARGIN
    if tags.get("maxheight") == "below_default":
        return BELOW_DEFAULT_CLEARANCE
    return CLEARANCE["road"]


def underpass_room(tags) -> float:
    """Clear height (m) a road goes down for: UNDERPASS_ROOM, or less where a lower one is signed."""
    return min(road_clearance(tags), UNDERPASS_ROOM)


def is_bridge(tags) -> bool:
    return tags.get("bridge") not in (None, "no")


def tunnel_kind(tags) -> str | None:
    """'tunnel', 'covered' or 'culvert' for ways that run in a tube; None otherwise.

    'covered' = a road in a cut-and-cover box at its own (ground) level: tunnel=covered or
    covered=yes on a major road (a motorway or main road under a cover, "Einhausung"), or on a
    road (not a path) with a tunnel:name. Elsewhere tunnel=covered stays a tunnel, covered=yes (arcades, roofs over service
    roads) and tunnel=building_passage/passage are ordinary ground ways (contract)."""
    t = tags.get("tunnel")
    if t == "yes":
        return "tunnel"
    if t in ("culvert", "flooded"):
        return "culvert"
    if t == "covered" or (t in (None, "no") and tags.get("covered") == "yes"):
        hw = tags.get("highway")
        if hw in COVERED_HIGHWAYS or (hw and hw not in PATH_HIGHWAYS and tags.get("tunnel:name")):
            return "covered"
        return "tunnel" if t == "covered" else None
    return None


def underground(tags) -> bool:
    """A way mapped below the surface without a tunnel tag (indoor mapping of a station's lower
    levels: steps, corridors, lifts at level=-1, location=underground): not drawn at the surface,
    and no portal where a tunnel way meets it."""
    if tags.get("tunnel") not in (None, "no"):
        return False  # tunnels (and building passages) are handled as such
    if tags.get("location") == "underground":
        return True
    try:
        levels = [float(v) for v in str(tags.get("level", "")).replace(",", ";").split(";") if v.strip()]
    except ValueError:
        return False
    return bool(levels) and max(levels) < 0


def short_covered(ways: Sequence[tuple[int, Sequence[int], np.ndarray, dict]]) -> set[int]:
    """Covered roads (tunnel_kind 'covered') of systems (joined at nodes) shorter than
    COVERED_MIN_LENGTH with no tunnel:name or tunnel=covered: a covered=yes stretch under a
    building or a skywalk. They are ordinary ground roads (no box). ways: (id, nodes, points, tags)."""
    parent = {w[0]: w[0] for w in ways}

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k
    by_node: dict[int, int] = {}
    for wid, nodes, _, _ in ways:
        for n in nodes:
            if n in by_node:
                parent[root(wid)] = root(by_node[n])
            by_node[n] = wid
    length: dict[int, float] = {}
    named: dict[int, bool] = {}
    for wid, _, pts, tags in ways:
        r = root(wid)
        length[r] = length.get(r, 0.0) + float(arclength(np.asarray(pts, float))[-1])
        named[r] = named.get(r, False) or bool(tags.get("tunnel:name")) or tags.get("tunnel") == "covered"
    return {wid for wid, *_ in ways if length[root(wid)] < COVERED_MIN_LENGTH and not named[root(wid)]}


def structure_type(tags) -> int:
    return _STRUCTURES.get(str(tags.get("bridge:structure", "")).lower(), BEAM)


def material_of(tags, structure: int) -> int:
    for key in ("bridge:material", "material"):
        m = _MATERIALS.get(str(tags.get(key, "")).lower())
        if m is not None:
            return m
    return STEEL if structure in (TRUSS, TIED_ARCH, SUSPENSION, CABLE_STAYED) else CONCRETE


def _width_tag(tags) -> float | None:
    try:
        w = float(str(tags.get("width", "")).replace("m", "").strip())
    except ValueError:
        return None
    return w if 0.2 <= w <= 200 else None


def waterway_width(tags) -> float:
    return _width_tag(tags) or WATERWAY_WIDTH.get(tags.get("waterway"), 2.0)


# ---------------------------------------------------------------------------------------------
# Polylines


def arclength(p: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])


def densify(p: np.ndarray, step: float) -> np.ndarray:
    """Polyline with extra points so no segment is longer than `step` (original points kept)."""
    out = [p[0]]
    for a, b in zip(p[:-1], p[1:]):
        n = max(1, int(math.ceil(float(np.linalg.norm(b - a)) / step)))
        out.extend(a + (b - a) * (np.arange(1, n + 1) / n)[:, None])
    return np.array(out)


def left_normals(p: np.ndarray) -> np.ndarray:
    """Unit vectors to the left of a polyline in (x, z) (Godot: x east, z south; left of the
    travel direction, as tile_build's centrelines)."""
    tang = np.zeros_like(p, dtype=float)
    tang[1:-1] = p[2:] - p[:-2]
    tang[0] = p[1] - p[0]
    tang[-1] = p[-1] - p[-2]
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
    return np.stack([tang[:, 1], -tang[:, 0]], axis=1)


def straight_level(p: np.ndarray, y0: float, y1: float) -> np.ndarray:
    """Heights along the polyline `p` interpolated linearly by distance from y0 to y1.

    Shared with RAIL: rail bridges and tunnels keep the track at exactly this level between
    the ground-track heights at the structure ends (deck top / tube floor = track - TRACK_HEIGHT)."""
    s = arclength(np.asarray(p, float))
    if s[-1] <= 0:
        return np.full(len(s), float(y0))
    return y0 + (y1 - y0) * s / s[-1]


def deck_floor(s: np.ndarray, y0: float, y1: float, required: np.ndarray | None = None,
               grade: float = MAX_GRADE[ROAD], camber: float | None = None,
               hard: np.ndarray | None = None) -> np.ndarray:
    """Lowest deck top heights at the stations `s` between abutments at y0 and y1: a parabolic
    crest (`camber`, default 0.4 % of the length, at most 1 m) over the straight line, raised to
    `required` (minimum heights per station, -inf where nothing), spread along the deck with
    `grade`. A requirement is never asked above what `grade` allows from the two ends (the deck
    stays drivable). `hard`: requirements that must be met even steeper, up to STAIR_GRADE from
    the ends (a footbridge over a road climbs by stairs or steep ramps rather than block it)."""
    s = np.asarray(s, float)
    L = float(s[-1])
    if L <= 0:
        return np.full(len(s), float(y0))
    t = s / L
    if camber is None:
        camber = min(0.004 * L, 1.0) if L >= 15.0 else 0.0
    y = y0 + (y1 - y0) * t + camber * 4.0 * t * (1.0 - t)
    if required is not None and np.isfinite(required).any():
        req = np.where(np.isfinite(required), required, -np.inf)
        req = np.minimum(req, np.minimum(y0 + grade * s, y1 + grade * (L - s)))
        y = np.maximum(y, _cones(np.maximum(req, -1e9), s, grade))
    if hard is not None and np.isfinite(hard).any():
        steep = max(grade, STAIR_GRADE)
        req = np.where(np.isfinite(hard), hard, -np.inf)
        req = np.minimum(req, np.minimum(y0 + steep * s, y1 + steep * (L - s)))
        y = np.maximum(y, _cones(np.maximum(req, -1e9), s, steep))
    y[0], y[-1] = y0, y1
    return y


def _cones(req: np.ndarray, s: np.ndarray, grade: float) -> np.ndarray:
    """max_j(req_j - grade * |s_i - s_j|): each requirement spread with the grade (two passes)."""
    c = req.copy()
    for i in range(1, len(c)):
        c[i] = max(c[i], c[i - 1] - grade * (s[i] - s[i - 1]))
    for i in range(len(c) - 2, -1, -1):
        c[i] = max(c[i], c[i + 1] - grade * (s[i + 1] - s[i]))
    return c


def smooth_above(s: np.ndarray, floor: np.ndarray, ceiling: np.ndarray | None = None,
                 length: float = 15.0) -> np.ndarray:
    """A smooth line through floor[0] and floor[-1] that stays on or above `floor` (and on or
    below `ceiling`, if given): it follows the floor where the floor is straight and rounds off
    its corners over about `length` metres (least squares: curvature + a light pull to the
    floor, the floor a hard lower bound), so a ramp keeps its grade and gets no kink."""
    s = np.asarray(s, float)
    floor = np.asarray(floor, float)
    n = len(s)
    if n < 3:
        return floor.copy()
    m = n - 2  # unknowns: the inner points
    h = np.maximum(np.diff(s), 1e-3)
    l1, l2 = h[:-1], h[1:]
    wc = np.sqrt((l1 + l2) / 2)
    k = np.arange(m)
    ca, cb, cc = 2 / (l1 * (l1 + l2)) * wc, -2 / (l1 * l2) * wc, 2 / (l2 * (l1 + l2)) * wc
    curv = sp.csr_matrix((np.concatenate([ca[1:], cb, cc[:-1]]),
                          (np.concatenate([k[1:], k, k[:-1]]), np.concatenate([k[1:] - 1, k, k[:-1] + 1]))),
                         shape=(m, m))
    rhs = np.zeros(m)
    rhs[0] -= ca[0] * floor[0]
    rhs[-1] -= cc[-1] * floor[-1]
    f = floor[1:-1]
    top = np.full(m, np.inf) if ceiling is None else np.maximum(np.asarray(ceiling, float)[1:-1], f)
    cc_mat = (curv.T @ curv).tocsc()
    cc_rhs = curv.T @ rhs
    pull = wc ** 2 / length ** 4  # weight of the pull to the floor (squared)
    # The bounds by penalty: a point outside gets a growing weight towards the bound, a held
    # point the line leaves on the inside again is let go.
    w_lo, w_hi = np.zeros(m), np.zeros(m)
    y = f.copy()
    for _ in range(60):
        diag = pull + w_lo + w_hi
        b = cc_rhs + pull * f + w_lo * f + w_hi * np.where(np.isfinite(top), top, 0.0)
        y = spsolve((cc_mat + sp.diags(diag)).tocsc(), b)
        lo, hi = y < f - 1e-4, y > top + 1e-4
        free_lo = (y > f + 1e-4) & (w_lo > 0)
        free_hi = (y < top - 1e-4) & (w_hi > 0)
        if not (lo.any() or hi.any() or free_lo.any() or free_hi.any()):
            break
        if not (free_lo.any() or free_hi.any()) and (w_lo[lo] >= BOUND_MAX).all() and (w_hi[hi] >= BOUND_MAX).all():
            break  # the bounds are at full weight: what is left is millimetres (clipped below)
        w_lo[lo] = np.minimum(np.maximum(w_lo[lo] * 10.0, 1.0), BOUND_MAX)
        w_hi[hi] = np.minimum(np.maximum(w_hi[hi] * 10.0, 1.0), BOUND_MAX)
        w_lo[free_lo] = 0.0
        w_hi[free_hi] = 0.0
    y = np.minimum(np.maximum(y, f), np.maximum(top, f))
    return np.concatenate([[floor[0]], y, [floor[-1]]])


def deck_profile(s: np.ndarray, y0: float, y1: float, required: np.ndarray | None = None,
                 grade: float = MAX_GRADE[ROAD], camber: float | None = None,
                 hard: np.ndarray | None = None) -> np.ndarray:
    """Deck top heights at the stations `s` (0 .. length) between abutments at y0 and y1: the
    smoothest line on or above `deck_floor` (no corners where a requirement starts). The ends
    keep y0 and y1. In the road network the decks are solved together with their approaches
    (`profile_solve`, the floor is a lower bound there); this is the profile of a deck alone."""
    s = np.asarray(s, float)
    floor = deck_floor(s, y0, y1, required, grade, camber, hard)
    if not any(r is not None and np.isfinite(r).any() for r in (required, hard)):
        return floor
    # Never steeper from an end than the grade allows (the floor is spread with it already).
    return smooth_above(s, floor, np.minimum(y0 + grade * s, y1 + grade * (s[-1] - s)))


def tunnel_profile(s: np.ndarray, y0: float, y1: float, ceiling: np.ndarray,
                   grade: float = MAX_GRADE[ROAD]) -> np.ndarray:
    """Tunnel floor heights: straight from y0 to y1, lowered to stay below `ceiling` (ground
    minus clear height minus cover) with the descent limited to `grade`. Ends keep y0, y1."""
    s = np.asarray(s, float)
    y = straight_level(np.column_stack([s, np.zeros_like(s)]), y0, y1)
    if len(y) < 3:
        return y
    L = float(s[-1])
    g = max(grade, abs(y1 - y0) / max(L, 1e-9) * 1.5)
    # Never lower than the grade allows from the two ends (the ends stay where they are).
    reachable = np.maximum(np.asarray(ceiling, float), np.maximum(y0 - g * s, y1 - g * (L - s)))
    y[1:-1] = np.minimum(y[1:-1], reachable[1:-1])
    for i in range(1, len(y) - 1):
        y[i] = min(y[i], y[i - 1] + g * (s[i] - s[i - 1]))
    for i in range(len(y) - 2, 0, -1):
        y[i] = min(y[i], y[i + 1] + g * (s[i + 1] - s[i]))
    return y


# ---------------------------------------------------------------------------------------------
# What passes underneath


@dataclass
class _Under:
    line: LineString
    pts: np.ndarray  # (n, 2) densified
    ys: np.ndarray  # (n,) surface heights
    half: float
    clearance: float
    layer: int
    nodes: frozenset
    ramp: bool  # a road or railway: may lift the approaches of a bridge too low to clear it
    water: bool = False  # a waterway


def _direction(line: LineString, at: float) -> np.ndarray:
    a = np.asarray(line.interpolate(max(at - 1.0, 0.0)).coords[0])
    b = np.asarray(line.interpolate(min(at + 1.0, line.length)).coords[0])
    d = b - a
    return d / max(float(np.linalg.norm(d)), 1e-9)


def _leaves_on_both_sides(under: LineString, bridge: LineString, c, apart: float) -> bool:
    """`under` gets farther than `apart` from `bridge` on both sides of the point `c` where
    they meet, within SHALLOW_REACH along it: it crosses from one side to the other (a way
    running along the bridge, or ending under it, stays within reach on at least one side)."""
    at = under.project(c)
    for sign in (-1.0, 1.0):
        t = at + sign * np.arange(2.0, SHALLOW_REACH + 2.0, 2.0)
        t = t[(t >= 0.0) & (t <= under.length)]
        if not len(t) or float(shapely.distance(shapely.line_interpolate_point(under, t), bridge).max()) <= apart:
            return False
    return True


def _course(lines: Sequence[LineString], k: int, same: Callable[[int], bool], tree=None) -> LineString:
    """Line k continued through the lines (`same(j)`) that start or end where it does, as far
    as SHALLOW_REACH beyond both ends: one OSM way often ends right after a crossing."""
    tree = tree if tree is not None else shapely.STRtree(lines)
    parts, ends, seen = [lines[k]], [], {k}
    for e in (lines[k].coords[0], lines[k].coords[-1]):
        ends.append((shapely.Point(e), 0.0))
    while ends:
        pt, used = ends.pop()
        if used >= SHALLOW_REACH:
            continue
        for j in sorted(int(v) for v in tree.query(pt.buffer(1e-3))):
            if j in seen or not same(j):
                continue
            a, b = shapely.Point(lines[j].coords[0]), shapely.Point(lines[j].coords[-1])
            if a.distance(pt) <= 1e-3:
                far = b
            elif b.distance(pt) <= 1e-3:
                far = a
            else:
                continue
            seen.add(j)
            parts.append(lines[j])
            ends.append((far, used + lines[j].length))
    if len(parts) == 1:
        return lines[k]
    merged = shapely.line_merge(shapely.union_all(parts))
    mid = lines[k].interpolate(0.5, normalized=True)
    for g in getattr(merged, "geoms", [merged]):
        if g.distance(mid) <= 1e-6:
            return g
    return lines[k]


def _is_crossing(under: LineString, bridge: LineString, c, min_sin: float, apart: float | None,
                 course: Callable[[], LineString] | None = None) -> bool:
    """`under` and `bridge` meeting at `c` cross there: at an angle of at least `min_sin`, or
    shallower but leaving each other on both sides (`apart`: the two half widths; None: only
    the angle counts; `course()`: `under` with the ways continuing it, see `_course`, only
    asked for in the shallow case)."""
    du = _direction(under, under.project(c))
    db = _direction(bridge, bridge.project(c))
    if abs(du[0] * db[1] - du[1] * db[0]) >= min_sin:
        return True
    return apart is not None and _leaves_on_both_sides(course() if course else under, bridge, c, apart)


def _crosses(under: LineString, bridge: LineString, min_sin: float = MIN_CROSSING_SIN,
             apart: float | None = None, course: Callable[[], LineString] | None = None) -> bool:
    """`under` passes under `bridge`: their courses intersect at an angle (ways running along
    the bridge or its approach, such as tram tracks or sidewalks at grade, do not), or with
    `apart` (the two half widths) at a shallow angle from one side of it to the other."""
    inter = under.intersection(bridge)
    if inter.is_empty:
        return False
    pts = [inter] if inter.geom_type == "Point" else [g for g in getattr(inter, "geoms", [inter])]
    for g in pts:
        c = g.representative_point() if g.geom_type != "Point" else g
        if _is_crossing(under, bridge, c, min_sin, apart, course):
            return True
    return False


def _shared_vertices(a: np.ndarray, b: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    """Vertices of polyline `a` that are also vertices of `b` (the nodes two ways share)."""
    if not len(a) or not len(b):
        return np.zeros((0, 2))
    d = np.abs(a[:, None, :] - b[None, :, :]).max(axis=2)
    return a[(d <= tol).any(axis=1)]


def _crossings(under: LineString, bridge: LineString, shared: np.ndarray,
               min_sin: float = MIN_CROSSING_SIN, apart: float | None = None,
               course: Callable[[], LineString] | None = None) -> list[tuple[float, float]]:
    """Points where `under` crosses `bridge` (at an angle, or shallower from one side to the
    other with `apart`, see `_crosses`), at least SHARED_NODE_GAP from the shared vertices
    `shared` (where a ramp branches off, the two only touch)."""
    inter = under.intersection(bridge)
    if inter.is_empty:
        return []
    out = []
    for g in getattr(inter, "geoms", [inter]):
        c = g if g.geom_type == "Point" else g.representative_point()
        if len(shared) and np.hypot(shared[:, 0] - c.x, shared[:, 1] - c.y).min() < SHARED_NODE_GAP:
            continue
        if _is_crossing(under, bridge, c, min_sin, apart, course):
            out.append((c.x, c.y))
    return out


class Clearance:
    """Ways a bridge must clear: their course, surface height, width, layer and OSM nodes."""

    def __init__(self):
        self.items: list[_Under] = []
        self._tree = None
        self._lines: list[LineString] = []
        self._courses: dict | None = None

    def add(self, pts: np.ndarray, ys: np.ndarray, half: float, clearance: float, layer: int,
            nodes: Sequence[int] = (), ramp: bool = False, water: bool = False) -> None:
        pts = np.asarray(pts, float)
        if len(pts) < 2:
            return
        self.items.append(_Under(LineString(pts), pts, np.asarray(ys, float), half, clearance, layer,
                                 frozenset(nodes), ramp, water))
        self._tree = None
        self._courses = None

    def _query(self, geom):
        if not self.items:
            return []
        if self._tree is None:
            self._lines = [u.line for u in self.items]
            self._tree = shapely.STRtree(self._lines)
        return self._tree.query(geom)

    def required(self, pts: np.ndarray, half: float, layer: int, nodes: Sequence[int] = (),
                 ramps_only: bool = False) -> np.ndarray:
        """Minimum deck TOP height per point (-inf where nothing passes underneath), before the
        deck depth is added: the surface below + its clearance. Only ways that cross the bridge
        count; ways at the same or a higher layer and (with `ramps_only`) anything but roads and
        railways do not. A way sharing a node with the structure (its approach, a deck it
        branches off) counts only where it crosses the structure away from the shared nodes (a
        flyover ramp passing back over the deck it left)."""
        pts = np.asarray(pts, float)
        req = np.full(len(pts), -np.inf)
        if len(pts) < 2:
            return req
        nodes = set(nodes)
        reach = 6.0  # m beyond both half widths: support points of the road network are <= 10 m apart
        bridge = LineString(pts)
        for k in self._query(bridge.buffer(half + reach + 30.0)):
            u = self.items[int(k)]
            if u.layer >= layer or (ramps_only and not u.ramp):
                continue
            d = shapely.distance(shapely.points(pts), u.line)
            near = d <= u.half + half + reach
            if nodes and u.nodes & nodes:
                at = _crossings(u.line, bridge, _shared_vertices(u.pts, pts), apart=u.half + half,
                                course=lambda k=int(k): self._course(k))
                if not at:
                    continue
                # Only around the crossings: beside the shared node the two run side by side.
                around = u.half + half + reach + SHARED_CROSSING_REACH
                near &= shapely.distance(shapely.points(pts), shapely.multipoints(at)) <= around
            elif not _crosses(u.line, bridge, apart=u.half + half, course=lambda k=int(k): self._course(k)):
                continue
            if not near.any():
                continue
            # Surface height of the way below at its nearest point.
            proj = shapely.line_locate_point(u.line, shapely.points(pts[near]))
            su = arclength(u.pts)
            yb = np.interp(proj, su, u.ys)
            req[near] = np.maximum(req[near], yb + u.clearance)
        return req

    def water_crossed(self, pts: np.ndarray, half: float, layer: int) -> float:
        """Widest river or canal (m) below `layer` that a structure along `pts` crosses (0: none;
        streams and ditches, which need less clearance, do not count)."""
        bridge = LineString(np.asarray(pts, float))
        return max((2.0 * u.half for k in self._query(bridge) for u in [self.items[int(k)]]
                    if u.water and u.clearance >= CLEARANCE["river"] and u.layer < layer
                    and _crosses(u.line, bridge, apart=u.half + half)), default=0.0)

    def _course(self, k: int) -> LineString:
        """Item k continued through the items at its layer joining its ends (cached)."""
        if self._courses is None:
            self._courses = {}
        if k not in self._courses:
            self._query(self.items[k].line)  # builds the tree and the line list
            layer = self.items[k].layer
            self._courses[k] = _course(self._lines, k, lambda j: self.items[j].layer == layer, self._tree)
        return self._courses[k]

    def blocked(self, layer: int, nodes: Sequence[int] = (), near=None, crossing: LineString | None = None,
                ramps_only: bool = False, dry: bool = False):
        """Footprint (shapely geometry) where no pier may stand under a deck at `layer`
        (only ways within the geometry `near`, if given; only ways crossing `crossing`, if given;
        only roads and railways with `ramps_only`; no waterways with `dry`)."""
        nodes = set(nodes)
        idx = self._query(near) if near is not None else range(len(self.items))
        geoms = [self.items[int(k)].line.buffer(self.items[int(k)].half + 1.0) for k in sorted(idx)
                 if self.items[int(k)].layer < layer and not (nodes and self.items[int(k)].nodes & nodes)
                 and (crossing is None or _crosses(self.items[int(k)].line, crossing))
                 and (not ramps_only or self.items[int(k)].ramp) and not (dry and self.items[int(k)].water)]
        return shapely.union_all(geoms) if geoms else None


# ---------------------------------------------------------------------------------------------
# Structures in the working frame


@dataclass
class Support:
    kind: int
    material: int
    x: float
    y_top: float
    z: float
    y_bottom: float
    heading: float  # rad about +y, direction of the long axis (across the deck)
    length: float
    width: float
    station: float  # m along the deck (for the tile split)


@dataclass
class Deck:
    osm_id: int
    osm_type: int
    structure: int
    material: int
    carries: int
    layer: int
    pts: np.ndarray  # (n, 2) x, z
    y: np.ndarray  # (n,) deck top (road surface; rail: formation)
    w_left: np.ndarray
    w_right: np.ndarray
    depth: np.ndarray
    parapet_left: int
    parapet_right: int
    open_start: bool = False  # continues in another deck (no end face / abutment)
    open_end: bool = False
    super_height: float = 0.0
    nodes: frozenset = frozenset()
    end_nodes: tuple[int, int] = (0, 0)
    primary: bool = True  # the main deck of its outline (pylons stand only there)
    along_road: bool = False  # its line is a road's (MIXED alone may also be a track with a path)
    supports: list[Support] = field(default_factory=list)
    group: int = 0  # man_made=bridge outline it belongs to (0: none)
    room: np.ndarray | None = None  # per point: deepest the girder may be (what passes under it)
    pier_at: list[float] | None = None  # stations for piers (mapped, or the outline's main deck's); gaps get generated ones
    pier_mapped: bool = False  # pier_at comes from mapped bridge:support=pier nodes
    clear_under: float = 0.0  # m its traffic needs under a structure above (0: CLEARANCE by carries)

    @property
    def length(self) -> float:
        return float(arclength(self.pts)[-1])

    def carve_below(self, clearance: float = 0.3) -> np.ndarray:
        """Per point: how far below the deck top the ground must stay. In the spans: under the
        underside; within END_ZONE of a true end the embankment may fill the deck body (hidden
        inside it, the abutment stands there), so only the top must stay clear."""
        s = arclength(self.pts)
        below = self.depth + clearance
        near = np.zeros(len(s), bool)
        if not self.open_start:
            near |= s < END_ZONE
        if not self.open_end:
            near |= s > s[-1] - END_ZONE
        return np.where(near, np.minimum(below, 0.1), below)


@dataclass
class Tube:
    osm_id: int
    shape: int
    carries: int
    flags: int  # UNLIT / GALLERY
    pts: np.ndarray  # (n, 2)
    y: np.ndarray  # floor: road surface / rail formation / stream bed
    width: float
    height: float
    portal_start: bool = True
    portal_end: bool = True
    cover: float = FILL_COVER  # ground over its clear space, at least


TRACK = "track"  # Crossing.what of a railway or tram track
BRIDGE = "bridge"  # ... that is a deck


@dataclass
class Crossing:
    """A way at the ground that may cross over a short tunnel: points, surface height (None: it lies on whatever
    ground there is, a path), half width. Or a BRIDGE over it: the height its deck cuts the ground down to."""
    pts: np.ndarray
    y: np.ndarray | None
    half: float
    what: str = "way"  # for the messages


@dataclass
class StructureWay:
    """A bridge or tunnel way with its decided profile (dense points, heights), working frame."""
    osm_id: int
    carries: int
    nodes: list[int]
    pts: np.ndarray  # (n, 2) dense (<= 2 m)
    y: np.ndarray  # surface: road/path surface; rail: track level; water: bed
    half: float  # half width of the surface (carriageway + sidewalks / path / track bed)
    layer: int
    tags: dict
    bridge: bool
    tunnel: str | None
    sidewalks: tuple[bool, bool] = (False, False)
    way_ids: list[int] = field(default_factory=list)  # OSM ways of the chain (standalone profiles)
    spans: bool = False  # a road tunnel of a bus route: a short one spans what crosses it (build_tubes `over`)
    buried: frozenset = frozenset()  # end nodes that stay underground: no portal there (standalone tunnels)


def deck_depth(structure: int, carries: int, length: float, s: np.ndarray | None = None,
               open_ends: tuple[bool, bool] = (False, False)):
    """Default deck depth (top to soffit) by type and length; with the stations `s`, per station:
    girders get thinner towards a true end (END_DEPTH of it at the end, over END_TAPER), so the
    end span clears what passes under it close to the abutment."""
    if carries == PATH:
        d = float(np.clip(0.4 + length / 80.0, 0.4, 1.5))
    elif carries == RAIL:
        d = float(np.clip(1.0 + length / 50.0, 1.2, 3.5))
    elif structure == TRUSS:
        d = 1.0
    else:
        d = float(np.clip(0.6 + length / 60.0, 0.8, 3.0))
    if s is None:
        return d
    s = np.asarray(s, float)
    depth = np.full(len(s), d)
    if structure in (BEAM, TIED_ARCH, CABLE_STAYED, SUSPENSION) and length > 0:
        run = min(END_TAPER, length / 4)
        for is_open, dist in ((open_ends[0], s), (open_ends[1], length - s)):
            if is_open or run <= 0:
                continue
            u = np.clip(dist / run, 0.0, 1.0)
            depth = np.minimum(depth, d * (END_DEPTH + (1.0 - END_DEPTH) * u * u * (3 - 2 * u)))
    return np.maximum(depth, min(d, 0.4 if carries == PATH else 0.6))


def _default_parapet(carries: int, material: int, sidewalk: bool, highway: str | None) -> int:
    if carries == PATH or sidewalk:
        return P_WOOD if material == WOOD else P_RAILING
    if carries == RAIL:
        return P_RAILING
    if material in (STONE, BRICK):
        return P_STONE
    return P_CONCRETE


def _chains(ways: list[StructureWay]) -> list[list[tuple[StructureWay, bool]]]:
    """Ways joined end to end where exactly two ways of the same carries meet at a node (no
    other way of the set touches it). Returns chains of (way, reversed)."""
    ends: dict[int, list[int]] = {}
    touch: dict[int, int] = {}
    for i, w in enumerate(ways):
        for n in w.nodes:
            touch[n] = touch.get(n, 0) + 1
        for n in {w.nodes[0], w.nodes[-1]}:
            ends.setdefault(n, []).append(i)

    def joinable(n, i):
        others = [j for j in ends.get(n, []) if j != i]
        return len(others) == 1 and touch[n] == 2 and ways[others[0]].carries == ways[i].carries \
            and ways[others[0]].nodes[0] != ways[others[0]].nodes[-1] and others[0]

    used: set[int] = set()
    chains = []
    for i in range(len(ways)):
        if i in used:
            continue
        # Walk back to the start of the chain.
        start, rev, seen = i, False, {i}
        while True:
            w = ways[start]
            head = w.nodes[-1] if rev else w.nodes[0]
            j = joinable(head, start) if w.nodes[0] != w.nodes[-1] else False
            if j is False or j is None or j in seen:
                break
            seen.add(j)
            rev = ways[j].nodes[0] == head  # the previous way ends at head: walk it backwards
            start = j
        chain, cur, rev_cur = [], start, rev
        while cur is not None and cur not in used:
            used.add(cur)
            chain.append((ways[cur], rev_cur))
            w = ways[cur]
            tail = w.nodes[0] if rev_cur else w.nodes[-1]
            j = joinable(tail, cur) if w.nodes[0] != w.nodes[-1] else False
            if j is False or j is None or j in used:
                break
            rev_cur = ways[j].nodes[-1] == tail
            cur = j
        chains.append(chain)
    return chains


def _concat(chain: list[tuple[StructureWay, bool]]):
    pts, ys, nodes = [], [], []
    for k, (w, rev) in enumerate(chain):
        p, y, n = (w.pts[::-1], w.y[::-1], w.nodes[::-1]) if rev else (w.pts, w.y, w.nodes)
        if k > 0:
            p, y, n = p[1:], y[1:], n[1:]
        pts.append(p)
        ys.append(y)
        nodes.extend(n)
    return np.vstack(pts), np.concatenate(ys), nodes


def _outline_widths(pts: np.ndarray, poly: Polygon, own_left: np.ndarray, own_right: np.ndarray):
    """Distance from each point to the outline along its left/right normal (the edge of the
    piece of the cross line that holds the point); the deck's own width where the point lies
    outside the outline or the outline is narrower."""
    nl = left_normals(pts)
    wl, wr = own_left.copy(), own_right.copy()
    reach = 150.0
    inside = shapely.contains_xy(poly, pts[:, 0], pts[:, 1])
    for i in np.nonzero(inside)[0]:
        p = pts[i]
        seg = LineString([p - nl[i] * reach, p + nl[i] * reach]).intersection(poly)
        parts = getattr(seg, "geoms", [seg])
        for g in parts:
            if g.is_empty or g.geom_type != "LineString" or g.distance(shapely.Point(p)) > 1e-6:
                continue
            c = np.asarray(g.coords)
            proj = (c - p) @ nl[i]
            wl[i] = max(wl[i], min(float(proj.max()), 100.0))
            wr[i] = max(wr[i], min(float(-proj.min()), 100.0))
            break
    return wl, wr


@dataclass
class Outline:
    osm_id: int
    poly: Polygon
    tags: dict


class RoadSurfaces:
    """The carriageways decks may run into: the road ribbons between the junctions, (points (n, 2),
    heights, half width) each, and the junctions as (polygons, height lookup (index of the polygon,
    (n, 2)) -> y, NaN outside): overlapping junctions lie at their own heights."""

    def __init__(self, ribbons: Sequence[tuple[np.ndarray, np.ndarray, float]] = (), polygons: Sequence[Polygon] = (),
                 height: Callable[[int, np.ndarray], np.ndarray] | None = None):
        ribbons = [r for r in ribbons if len(r[0]) > 1]
        self.lines = np.array([LineString(p) for p, _, _ in ribbons], dtype=object)
        self.ribbons = [(arclength(np.asarray(p, float)), np.asarray(y, float), h) for p, y, h in ribbons]
        self.half = np.array([h for _, _, h in ribbons], float)
        self.tree = shapely.STRtree(self.lines) if len(self.lines) else None
        self.polygons = list(polygons)
        self.poly_tree = shapely.STRtree(self.polygons) if self.polygons else None
        self.height = height

    def on(self, xz: np.ndarray, y: np.ndarray, max_dy: float) -> np.ndarray:
        """Per point: it stands on a carriageway, at least EDGE_INSIDE from its edge and at most
        `max_dy` above or below it."""
        pts = shapely.points(xz)
        out = np.zeros(len(xz), bool)
        if self.tree is not None:
            pi, li = self.tree.query(pts, predicate="dwithin", distance=float(self.half.max()))
            near = shapely.distance(pts[pi], self.lines[li]) < self.half[li] - EDGE_INSIDE
            for i, k in zip(pi[near].tolist(), li[near].tolist()):
                s, ys, _ = self.ribbons[k]
                at = float(shapely.line_locate_point(self.lines[k], pts[i]))
                out[i] |= 0.0 < at < s[-1] and abs(float(np.interp(at, s, ys)) - y[i]) <= max_dy
        if self.poly_tree is not None:
            pi, k = self.poly_tree.query(pts, predicate="intersects")
            for i, j in zip(pi.tolist(), k.tolist()):
                if not out[i] and self.polygons[j].boundary.distance(pts[i]) > EDGE_INSIDE:
                    out[i] = abs(float(self.height(j, xz[i:i + 1])[0]) - y[i]) <= max_dy  # (NaN: False)
        return out

    def fit(self, d: "Deck") -> None:
        """A junction reaching onto the bridge (the lane count changes at its end, a side road joins
        there): the deck's edges follow the junction's where it is up to WIDEN wider, and its top
        stays under the junction's surface, which may be lower than the bridge road's own profile."""
        if self.poly_tree is None:
            return
        pi, k = self.poly_tree.query(shapely.points(d.pts), predicate="intersects")
        if not len(pi):
            return
        nl = left_normals(d.pts)
        y = d.y.copy()
        own = {id(w): w.copy() for w in (d.w_left, d.w_right)}  # overlapping junctions do not add up
        for i, j in zip(pi.tolist(), k.tolist()):
            p = d.pts[i]
            if not abs(float(self.height(j, p[None])[0]) - d.y[i]) <= TOUCH_DY:
                continue  # a junction above or below the bridge
            reach = max(own[id(d.w_left)][i], own[id(d.w_right)][i]) + WIDEN + 1.0
            cross = LineString([p - nl[i] * reach, p + nl[i] * reach]).intersection(self.polygons[j])
            for g in shapely.get_parts(cross):
                if g.is_empty or g.geom_type != "LineString" or g.distance(shapely.Point(p)) > 1e-6:
                    continue
                across = (np.asarray(g.coords) - p) @ nl[i]
                for w, edge in ((d.w_left, across.max()), (d.w_right, -across.min())):
                    if w[i] < edge + PARAPET_MARGIN <= own[id(w)][i] + WIDEN:
                        w[i] = edge + PARAPET_MARGIN
            t = np.arange(-d.w_right[i], d.w_left[i] + 0.5, 0.5)
            h = self.height(j, p + nl[i] * t[:, None])
            h = h[np.abs(h - d.y[i]) <= TOUCH_DY]
            if len(h):
                y[i] = min(y[i], float(h.min()))
        d.y = y


def build_decks(ways: list[StructureWay], outlines: list[Outline], clearance: Clearance,
                ground: Callable[[np.ndarray, np.ndarray], np.ndarray],
                piers: np.ndarray | None = None, surfaces: RoadSurfaces | None = None) -> list[Deck]:
    """Decks for the bridge ways (profiles already decided), with supports.

    `ground(x, z)`: natural ground height (bare earth) in the working frame. `piers`: mapped
    pier positions (bridge:support=pier nodes, (n, 2)); a deck over some of them puts its piers
    there. `surfaces`: the carriageways no parapet may stand on."""
    bridges = [w for w in ways if w.bridge]
    # Ways running mostly on a man_made=bridge outline belong to it (the first outline wins).
    member_of: dict[int, int] = {}
    lines = [LineString(w.pts) for w in bridges]
    tree = shapely.STRtree(lines) if lines else None
    for oi, o in enumerate(outlines):
        area = o.poly.buffer(1.0)
        for wi in sorted(int(k) for k in tree.query(area)) if tree is not None else []:
            ls = lines[wi]
            if wi not in member_of and ls.length > 0 and ls.intersection(area).length >= 0.6 * ls.length:
                member_of[wi] = oi
    decks: list[Deck] = []
    levelled: dict[int, list[StructureWay]] = {}  # index of a road deck -> the paths levelled onto it
    groups: dict[int, list[int]] = {}
    for wi, oi in member_of.items():
        groups.setdefault(oi, []).append(wi)
    leftover: list[StructureWay] = []
    for oi, members in sorted(groups.items()):
        o = outlines[oi]
        mw = [bridges[i] for i in members]
        area = o.poly.buffer(1.0)
        cs = [(ch, *_concat(ch)) for ch in _chains(mw)]
        inside_len = [LineString(c[1]).intersection(o.poly).length for c in cs]
        roads = [k for k, c in enumerate(cs) if c[0][0][0].carries == ROAD]
        # Every road on the outline (both carriageways of a motorway, ramps) gets its own deck:
        # they run at their own heights. Paths and tracks beside a road ride on its deck.
        # Without a road, the longest chain carries the rest (parallel tracks, a footbridge).
        spines = roads or [int(np.argmax(inside_len))]
        # The main deck (pylons, the others' piers) carries the main span: the one over the
        # widest river or canal, else the longest (an on-ramp on the outline may be longer).
        water = {k: clearance.water_crossed(cs[k][1], max(w.half for w, _ in cs[k][0]),
                                            max(w.layer for w, _ in cs[k][0])) for k in spines}
        primary = max(spines, key=lambda k: (water[k], inside_len[k]))
        riders: dict[int, list[int]] = {k: [] for k in spines}
        for k, c in enumerate(cs):
            if k in spines:
                continue
            dist = {j: float(np.mean(shapely.distance(shapely.points(c[1]), LineString(cs[j][1])))) for j in spines}
            j = min(dist, key=dist.get)
            if roads and dist[j] > RIDER_REACH:
                leftover.extend(w for w, _ in c[0])  # a path or track of its own beside the roads
                continue
            riders[j].append(k)
        structure = structure_type(o.tags) if "bridge:structure" in o.tags else structure_type(cs[primary][0][0][0].tags)
        material = material_of(o.tags if ("bridge:material" in o.tags or "material" in o.tags)
                               else cs[primary][0][0][0].tags, structure)
        for j in spines:
            ch, p, y, nodes = cs[j]
            spine = ch[0][0]
            sl = LineString(p)
            s = arclength(p)
            nl = left_normals(p)
            top = y - TRACK_HEIGHT if spine.carries == RAIL else y.copy()
            own = max(w.half for w, _ in ch) + PARAPET_MARGIN
            wl, wr = np.full(len(p), own), np.full(len(p), own)
            group_ways = [w for w, _ in ch]
            on_top = levelled.setdefault(len(decks), [])
            for k in riders[j]:
                for w, _ in cs[k][0]:
                    group_ways.append(w)
                    inside = shapely.contains_xy(area, w.pts[:, 0], w.pts[:, 1])
                    st = shapely.line_locate_point(sl, shapely.points(w.pts))
                    idx = np.searchsorted(s, st).clip(0, len(s) - 1)
                    lat = np.einsum("ij,ij->i", w.pts - p[idx], nl[idx])
                    wy = w.y - TRACK_HEIGHT if w.carries == RAIL else w.y
                    for m in np.nonzero(inside)[0]:
                        i = int(idx[m])
                        lo, hi = max(i - 1, 0), min(i + 1, len(s) - 1)
                        if lat[m] >= 0:
                            wl[lo:hi + 1] = np.maximum(wl[lo:hi + 1], lat[m] + w.half + PARAPET_MARGIN)
                        else:
                            wr[lo:hi + 1] = np.maximum(wr[lo:hi + 1], -lat[m] + w.half + PARAPET_MARGIN)
                        if spine.carries != ROAD:
                            # Tracks and paths side by side: the deck lies under the lowest.
                            top[lo:hi + 1] = np.minimum(top[lo:hi + 1], wy[m])
                    if spine.carries == ROAD and w.carries == PATH:
                        w.y = np.where(inside, np.interp(st, s, top), w.y)  # levelled onto the road deck
                        on_top.append(w)
            # Never wider than the outline (where the outline is wider than the road itself).
            owl, owr = _outline_widths(p, o.poly, np.full(len(p), own), np.full(len(p), own))
            wl, wr = np.minimum(wl, owl), np.minimum(wr, owr)
            kinds = {w.carries for w in group_ways}
            carries = kinds.pop() if len(kinds) == 1 else MIXED
            side = any(w.carries == PATH or any(w.sidewalks) for w in group_ways)
            par = _default_parapet(carries, material, side, None)
            d = _make_deck(o.osm_id if j == primary else spine.osm_id, OSM_WAY, structure, material, carries,
                           max(w.layer for w in group_ways), p, top, wl, wr, par, par, nodes,
                           frozenset(n for w in group_ways for n in w.nodes))
            d.primary = j == primary
            d.along_road = spine.carries == ROAD
            d.group = o.osm_id
            d.clear_under = _clear_under(group_ways)
            decks.append(d)
    rest = [w for i, w in enumerate(bridges) if i not in member_of] + leftover
    for ch in _chains(rest):
        p, y, nodes = _concat(ch)
        w0 = ch[0][0]
        top = y - TRACK_HEIGHT if w0.carries == RAIL else y
        structure = structure_type(w0.tags)
        material = material_of(w0.tags, structure)
        half = max(w.half for w, _ in ch) + PARAPET_MARGIN
        sl, sr = w0.sidewalks if not ch[0][1] else w0.sidewalks[::-1]
        decks.append(_make_deck(w0.osm_id, OSM_WAY, structure, material, w0.carries, max(w.layer for w, _ in ch), p,
                                top, np.full(len(p), half), np.full(len(p), half),
                                _default_parapet(w0.carries, material, sl, None),
                                _default_parapet(w0.carries, material, sr, None), nodes, frozenset(nodes)))
        decks[-1].clear_under = _clear_under([w for w, _ in ch])
        decks[-1].along_road = w0.carries == ROAD
    # An end where another deck continues (a deck junction on the bridge) has no abutment.
    on_deck: dict[int, int] = {}
    for d in decks:
        for n in d.nodes:
            on_deck[n] = on_deck.get(n, 0) + 1
    for k, d in enumerate(decks):
        d.open_start = on_deck.get(d.end_nodes[0], 0) > 1
        d.open_end = on_deck.get(d.end_nodes[1], 0) > 1
        if surfaces is not None and d.along_road:
            before = d.y
            surfaces.fit(d)
            if d.y is not before:  # the paths riding on it come down with it
                sl, s = LineString(d.pts), arclength(d.pts)
                for w in levelled.get(k, []):
                    at = shapely.line_locate_point(sl, shapely.points(w.pts))
                    w.y = w.y + np.where(np.abs(np.interp(at, s, before) - w.y) < 1e-6, np.interp(at, s, d.y - before), 0.0)
        _room(d, clearance)
    _close_groups(decks)
    cuts = _touch_runs(decks, surfaces)
    # The main deck of an outline first: the others put their piers where it has them.
    order = sorted(range(len(decks)), key=lambda k: (decks[k].group, not decks[k].primary, k))
    main: dict[int, Deck] = {}
    for k in order:
        d = decks[k]
        m = main.get(d.group) if d.group else None
        mapped = _mapped_piers(d, piers, decks)
        if mapped:
            d.pier_at, d.pier_mapped = mapped, True
        elif m is not None:
            dl = LineString(d.pts)
            d.pier_at = sorted(float(dl.project(shapely.Point(u.x, u.z))) for u in m.supports
                               if u.kind in (COLUMN, WALL_PIER, PYLON)) or None
        _supports(d, clearance, ground, decks)
        _haunches(d)
        if d.group and d.primary:
            main[d.group] = d
    _pylon_tops(decks)
    return [p for k, d in enumerate(decks) for p in _cut(d, cuts.get(k))]


@dataclass
class Stacking:
    """Two decks crossing with less room between them than the lower one needs."""
    upper: int  # osm_id of the upper deck
    lower: int
    gap: float  # m from the lower deck top to the upper deck's underside (< 0: the bodies cut)
    need: float  # m the lower deck's traffic needs
    x: float
    z: float


def stacking_conflicts(decks: list[Deck]) -> list[Stacking]:
    """Crossing decks (centrelines crossing at an angle, away from nodes they share) whose upper
    underside is less than the lower deck's clearance (`clear_under`: maxheight tags of its
    roads, else CLEARANCE by what it carries) above the lower deck top: what the grade limits
    left unresolved, reported by the build."""
    need = {ROAD: CLEARANCE["road"], MIXED: CLEARANCE["road"], RAIL: CLEARANCE["rail"], PATH: CLEARANCE["path"],
            WATER: 0.0}
    lines = [LineString(d.pts) for d in decks]
    tree = shapely.STRtree(lines) if lines else None
    out = []
    for i, a in enumerate(decks):
        for j in sorted(int(k) for k in tree.query(lines[i])) if tree is not None else []:
            if j <= i:
                continue
            b = decks[j]
            shared = _shared_vertices(a.pts, b.pts)
            apart = float(np.median(np.maximum(a.w_left, a.w_right)) + np.median(np.maximum(b.w_left, b.w_right)))
            for x, z in _crossings(lines[i], lines[j], shared, apart=apart):
                p = shapely.Point(x, z)
                ya, da = (float(np.interp(lines[i].project(p), arclength(a.pts), v)) for v in (a.y, a.depth))
                yb, db = (float(np.interp(lines[j].project(p), arclength(b.pts), v)) for v in (b.y, b.depth))
                up, lo, gap = (a, b, ya - da - yb) if ya >= yb else (b, a, yb - db - ya)
                if lo.carries == RAIL:
                    gap -= TRACK_HEIGHT  # the rail clearance counts from the rail, above the formation
                clear = lo.clear_under or need[lo.carries]
                if gap < clear - 0.1:
                    out.append(Stacking(up.osm_id, lo.osm_id, round(gap, 2), clear, x, z))
    return out


def deck_surface(decks: list[Deck]) -> Callable[[np.ndarray, Sequence[int]], np.ndarray]:
    """(points (n, 2), OSM nodes of a way) -> top of the road (or mixed) deck under each point,
    nan elsewhere. Only decks that carry that way count (its nodes are among the deck's: a rider
    on the deck's outline) and the other decks of that outline, never a deck that merely passes
    over it."""
    road = [d for d in decks if d.carries in (ROAD, MIXED) and len(d.pts) >= 2]
    lines = [LineString(d.pts) for d in road]
    polys = []
    for d in road:
        nl = left_normals(d.pts)
        ring = np.vstack([d.pts + nl * d.w_left[:, None], (d.pts - nl * d.w_right[:, None])[::-1]])
        polys.append(shapely.make_valid(Polygon(ring)))
    tree = shapely.STRtree(polys) if polys else None
    cums = [arclength(d.pts) for d in road]

    def sample(pts: np.ndarray, nodes: Sequence[int]) -> np.ndarray:
        pts = np.asarray(pts, float)
        out = np.full(len(pts), np.nan)
        nodes = set(nodes)
        if tree is None or not len(pts) or not nodes:
            return out
        # The decks carrying the way, and the other decks of their outline (side by side).
        groups = {d.group for d in road if d.group and d.nodes & nodes}
        geoms = shapely.points(pts)
        pi, di = tree.query(geoms, predicate="intersects")
        for p, k in zip(pi.tolist(), di.tolist()):
            if not (road[k].nodes & nodes or road[k].group in groups):
                continue
            y = float(np.interp(lines[k].project(geoms[p]), cums[k], road[k].y))
            out[p] = y if np.isnan(out[p]) else max(out[p], y)
        return out
    return sample


def _mapped_piers(d: Deck, piers: np.ndarray | None, decks: Sequence[Deck] = ()) -> list[float]:
    """Stations of the mapped piers under the deck (within its width), if any; not those under
    a lower deck it crosses (they carry that one)."""
    if piers is None or not len(piers):
        return []
    dl = LineString(d.pts)
    reach = float(max(d.w_left.max(), d.w_right.max())) + 1.0
    pts = shapely.points(piers)
    near = shapely.distance(pts, dl) <= reach
    for o in decks:
        if o is d or o.layer >= d.layer or not near.any():
            continue
        near &= shapely.distance(pts, LineString(o.pts)) > float(max(o.w_left.max(), o.w_right.max())) + 1.0
    if not near.any():
        return []
    st_ = sorted(float(t) for t in shapely.line_locate_point(dl, pts[near]))
    out: list[float] = []
    for t in st_:  # one pier per station (a pier mapped as several nodes across the deck)
        if not out or t - out[-1] > 5.0:
            out.append(t)
    return out


def _room(d: Deck, clearance: Clearance) -> None:
    """Girder depth by type and length, thinner towards true ends, and never deeper than the
    room above what passes underneath (`room`: deck top - what it must clear)."""
    s = arclength(d.pts)
    d.depth = np.asarray(deck_depth(d.structure, d.carries, d.length, s, (d.open_start, d.open_end)), float)
    half = float(np.median((d.w_left + d.w_right) / 2))
    need = clearance.required(d.pts, half, d.layer, d.nodes)
    d.room = np.where(np.isfinite(need), d.y - need, np.inf)
    d.depth = np.clip(np.minimum(d.depth, d.room), MIN_DEPTH, 30.0)


def _close_groups(decks: list[Deck]) -> None:
    """Decks of one outline side by side (both carriageways, tracks between them) meet halfway
    between their centrelines: no gap down to the river between them and no railing in the
    middle of the bridge."""
    by_group: dict[int, list[Deck]] = {}
    for d in decks:
        if d.group:
            by_group.setdefault(d.group, []).append(d)
    for members in by_group.values():
        if len(members) < 2:
            continue
        for d in members:
            nl = left_normals(d.pts)
            for side, w in ((1.0, d.w_left), (-1.0, d.w_right)):
                touch = np.zeros(len(d.pts), bool)
                for o in members:
                    if o is d:
                        continue
                    ol = LineString(o.pts)
                    proj = shapely.line_locate_point(ol, shapely.points(d.pts))
                    q = np.array([ol.interpolate(t).coords[0] for t in proj])
                    off = np.einsum("ij,ij->i", q - d.pts, nl) * side  # > 0: o lies on this side
                    dist = np.linalg.norm(q - d.pts, axis=1)
                    o_w = float(np.median(np.maximum(o.w_left, o.w_right)))
                    near = (off > 0.5) & (dist < w + o_w + GROUP_GAP) & (np.abs(off) > 0.7 * dist)
                    w[near] = np.where(touch[near], np.minimum(w[near], dist[near] / 2), dist[near] / 2)
                    touch |= near
                if touch.mean() >= 0.5:
                    if side > 0:
                        d.parapet_left = P_NONE
                    else:
                        d.parapet_right = P_NONE


def _beside(d: Deck, o: Deck, side: float, w: np.ndarray, max_dy: float | None) -> np.ndarray:
    """Per point of `d`: deck `o` runs alongside on `side` (+1 left, -1 right) close enough to
    touch the edge `w` (within GROUP_GAP), or the edge lies on `o` (two decks converging on
    their junction node overlap), at most `max_dy` higher or lower (None: any height)."""
    ol = LineString(o.pts)
    proj = shapely.line_locate_point(ol, shapely.points(d.pts))
    q = np.array([ol.interpolate(t).coords[0] for t in proj])
    nl = left_normals(d.pts)
    off = np.einsum("ij,ij->i", q - d.pts, nl) * side
    dist = np.linalg.norm(q - d.pts, axis=1)
    o_w = float(np.median(np.maximum(o.w_left, o.w_right)))
    near = (off > 0.5) & (dist < w + o_w + GROUP_GAP) & (np.abs(off) > 0.7 * dist)
    # The edge on the other deck's surface (its own width, before `_close_groups` met it
    # halfway); nearest to its end means a deck continuing there, not one alongside.
    edge = shapely.points(d.pts + nl * (side * w)[:, None])
    at = shapely.line_locate_point(ol, edge)
    inner = (at > EDGE_INSIDE) & (at < ol.length - EDGE_INSIDE)
    near |= inner & (shapely.distance(edge, ol) < o_w - EDGE_INSIDE)
    if max_dy is not None:
        near &= np.abs(np.interp(proj, arclength(o.pts), o.y) - d.y) <= max_dy
    return near


def _touch_runs(decks: list[Deck], roads: RoadSurfaces | None = None) -> dict[int, list[list]]:
    """Decks of roads that merge or diverge on a bridge (they share a node) run side by side
    near the junction: the parapet between them would stand in the other's lane. Such a deck
    is cut where the other comes alongside (at about the same height, TOUCH_DY) or leaves it;
    the pieces alongside have no parapet on that side, the others keep theirs. The cut point is
    in both pieces, which are open there. A run shorter than MIN_PIECE takes
    the metres it lacks from a long neighbour, which keeps its parapet on the rest, or joins a
    short one; it has no parapet where either has none. Decks of one outline count too
    (`_close_groups` already drops the parapet of decks alongside for most of their length), and
    so does any carriageway of `roads` the edge of a road deck stands on.
    Returns deck index -> runs [i0, i1, no parapet left, no parapet right] for the decks to
    cut; `_cut` cuts them once the supports are laid out on the whole deck."""
    by_node: dict[int, list[int]] = {}
    for k, d in enumerate(decks):
        for n in d.nodes:
            by_node.setdefault(n, []).append(k)
    out: dict[int, list[list]] = {}
    for k, d in enumerate(decks):
        if len(d.pts) < 2:
            continue
        linked = {j for n in d.nodes for j in by_node[n] if j != k}
        if d.group:
            linked |= {j for j, o in enumerate(decks) if j != k and o.group == d.group}
        state = np.zeros((len(d.pts), 2), bool)  # touching on the left / right
        for j in sorted(linked):
            for c, (side, w) in enumerate(((1.0, d.w_left), (-1.0, d.w_right))):
                state[:, c] |= _beside(d, decks[j], side, w, TOUCH_DY)
        between = np.zeros((len(d.pts) - 1, 2), bool)  # the edge touches between a point and the next
        if roads is not None and d.along_road:
            nl = left_normals(d.pts)
            t = np.linspace(0.0, 1.0, EDGE_STEPS + 1)[1:-1, None, None]
            for c, (side, w) in enumerate(((1.0, d.w_left), (-1.0, d.w_right))):
                edge = np.column_stack([d.pts + nl * (side * w)[:, None], d.y])
                state[:, c] |= roads.on(edge[:, :2], edge[:, 2], TOUCH_DY)
                q = (edge[:-1] + t * (edge[1:] - edge[:-1])).reshape(-1, 3)
                between[:, c] = roads.on(q[:, :2], q[:, 2], TOUCH_DY).reshape(len(t), -1).any(axis=0)
        if not state.any() and not between.any():
            continue
        s = arclength(d.pts)
        # Runs of equal state (a point's state holds for the segment after it).
        runs = []  # [i0, i1, left, right]
        for i in range(len(s) - 1):
            st_ = tuple(bool(state[i, c] or state[i + 1, c] or between[i, c]) for c in (0, 1))
            if runs and (runs[-1][2], runs[-1][3]) == st_:
                runs[-1][1] = i + 1
            else:
                runs.append([i, i + 1, *st_])
        for _ in range(4 * len(runs)):  # every step merges two runs or makes a short one long
            if len(runs) < 2:
                break
            lengths = [s[r[1]] - s[r[0]] for r in runs]
            m = int(np.argmin(lengths))
            if lengths[m] >= MIN_PIECE:
                break
            if m == 0:
                n = 1
            elif m == len(runs) - 1:
                n = m - 1
            else:
                n = m - 1 if lengths[m - 1] <= lengths[m + 1] else m + 1
            state = [runs[m][2] or runs[n][2], runs[m][3] or runs[n][3]]
            if lengths[n] >= 2 * MIN_PIECE and state != runs[n][2:]:
                # A long neighbour gives up the metres the short run lacks and keeps its parapet on
                # the rest; the short run has none where either has none (no wall onto a lane).
                runs[m][2:] = state
                if n > m:
                    cut = int(np.searchsorted(s, s[runs[m][0]] + MIN_PIECE))
                    runs[m][1] = runs[n][0] = min(cut, runs[n][1] - 1)
                else:
                    cut = int(np.searchsorted(s, s[runs[m][1]] - MIN_PIECE, side="right")) - 1
                    runs[m][0] = runs[n][1] = max(cut, runs[n][0] + 1)
            else:
                a, b = sorted((m, n))
                runs[a:b + 1] = [[runs[a][0], runs[b][1], *state]]
            # neighbours that now have the same state are one run
            merged = [runs[0]]
            for r in runs[1:]:
                if merged[-1][2:] == r[2:]:
                    merged[-1][1] = r[1]
                else:
                    merged.append(r)
            runs = merged
        out[k] = runs
    return out


def _cut(d: Deck, runs: list[list] | None) -> list[Deck]:
    """The pieces of deck `d` for its runs (`_touch_runs`); each piece keeps the supports laid
    out on the whole deck within it (stations from the piece start)."""
    if not runs or d.structure == TIED_ARCH:  # one arch over the whole span: never cut
        return [d]
    s = arclength(d.pts)
    longest = max(range(len(runs)), key=lambda q: s[runs[q][1]] - s[runs[q][0]])
    out = []
    for q, (i0, i1, left, right) in enumerate(runs):
        sl = slice(i0, i1 + 1)
        a, b = float(s[i0]), float(s[i1])
        last = q == len(runs) - 1
        sup = [replace(u, station=u.station - a) for u in d.supports
               if a <= u.station < b or (last and u.station >= a)]
        structure, sup_h = d.structure, d.super_height
        if structure in (CABLE_STAYED, SUSPENSION) and not any(u.kind == PYLON for u in sup):
            structure, sup_h = BEAM, 0.0  # the approach spans of the long-span deck
        elif structure == TRUSS and q != longest:
            structure, sup_h = BEAM, 0.0  # one through truss (no truss wall in a merging lane)
        out.append(replace(d, structure=structure, super_height=sup_h, pts=d.pts[sl], y=d.y[sl], w_left=d.w_left[sl], w_right=d.w_right[sl],
                           depth=d.depth[sl], room=None if d.room is None else d.room[sl],
                           open_start=d.open_start if q == 0 else True, open_end=d.open_end if last else True,
                           parapet_left=P_NONE if left else d.parapet_left,
                           parapet_right=P_NONE if right else d.parapet_right,
                           primary=d.primary and q == longest, supports=sup))
    return out


def _haunches(d: Deck) -> None:
    """Beam bridges with piers: the girder is deeper over the piers (haunch) and slenderer in
    the spans (depth by span instead of total length), within the room above what is below.
    Supports keep the underside above them."""
    if d.structure != BEAM:
        return
    piers = [u.station for u in d.supports if u.kind in (COLUMN, WALL_PIER, PYLON)]
    if not piers:
        return
    s = arclength(d.pts)
    L = float(s[-1])
    stations = [0.0] + piers + [L]
    span = np.zeros(len(s))
    for a, b in zip(stations[:-1], stations[1:]):
        span[(s >= a) & (s <= b)] = b - a
    if span.max() < HAUNCH_SPAN:
        return
    base = np.array([deck_depth(BEAM, d.carries, sp_) for sp_ in span])  # by span, not by length
    near = np.min(np.abs(s[:, None] - np.array(piers)[None]), axis=1)
    u = np.clip(near / np.maximum(HAUNCH_REACH * span, 1e-6), 0.0, 1.0)
    depth = base * (1.0 + (HAUNCH - 1.0) * (1.0 - u) ** 2)
    taper = np.asarray(deck_depth(BEAM, d.carries, L, s, (d.open_start, d.open_end)), float) / deck_depth(BEAM, d.carries, L)
    depth = depth * np.minimum(taper, 1.0)
    room = d.room if d.room is not None else np.full(len(s), np.inf)
    d.depth = np.clip(np.minimum(depth, room), MIN_DEPTH, 30.0)
    under = d.y - d.depth
    for sup in d.supports:
        top = float(np.interp(sup.station, s, under))
        sup.y_top = top
        sup.y_bottom = min(sup.y_bottom, top - 0.2)


def _clear_under(ways: list[StructureWay]) -> float:
    """What the roads on a deck need under a structure above (as the road network registers
    them: road_clearance by tags); 0 for decks without roads (CLEARANCE by what they carry)."""
    return max((road_clearance(w.tags) for w in ways if w.carries == ROAD), default=0.0)


def _make_deck(osm_id, osm_type, structure, material, carries, layer, p, top, wl, wr, pl, pr, chain_nodes,
               nodes) -> Deck:
    L = float(arclength(p)[-1])
    depth = np.full(len(p), deck_depth(structure, carries, L))
    super_h = float(np.clip(L / 12.0, 3.0, 8.0)) if structure == TRUSS else 0.0
    return Deck(osm_id, osm_type, structure, material, carries, layer, p, top, wl, wr, depth, pl, pr,
                super_height=super_h, nodes=nodes, end_nodes=(chain_nodes[0], chain_nodes[-1]))


def _footprint(x: float, z: float, heading: float, length: float, width: float) -> np.ndarray:
    """Corners (4, 2) of a support's footprint; long axis along `heading` (forward = (-sin, -cos))."""
    u = np.array([-math.sin(heading), -math.cos(heading)])  # long axis
    v = np.array([-u[1], u[0]])
    c = np.array([x, z])
    return np.array([c + u * length / 2 + v * width / 2, c - u * length / 2 + v * width / 2,
                     c - u * length / 2 - v * width / 2, c + u * length / 2 - v * width / 2])


def _ground_min(ground, fp: np.ndarray, x: float, z: float) -> float:
    pts = np.vstack([fp, [[x, z]]])
    return float(np.min(ground(pts[:, 0], pts[:, 1])))


def _supports(d: Deck, clearance: Clearance, ground, decks: Sequence[Deck] = ()) -> None:
    """Abutments at the deck's true ends and piers in between (see module docstring); pylons
    stand clear of `decks` (all decks, this one included)."""
    s = arclength(d.pts)
    L = float(s[-1])
    nl = left_normals(d.pts)
    # Piers stand on nothing that passes underneath, also not on a ramp branching off under the
    # deck (ways connected to it count here, unlike for the clearance).
    near = LineString(d.pts).buffer(float(max(d.w_left.max(), d.w_right.max())) + 60.0)
    blocked = clearance.blocked(d.layer, (), near)
    # Abutments sit on the approaches (connected ways), never on a road or railway passing under
    # the deck end (a stream or path beside an abutment is normal).
    under_ends = clearance.blocked(d.layer, d.nodes, near, LineString(d.pts), ramps_only=True)
    spacing = PIER_SPACING.get(d.structure, PIER_SPACING[BEAM]).get(d.carries, 35.0)
    if L > LONG_BRIDGE:
        spacing = max(spacing, min(L / 3.5, MAX_LONG_SPAN))  # big river bridges: 3-4 spans
    sup: list[Support] = []

    def across(i):  # heading of the axis across the deck at point i (forward = (-sin, -cos))
        n = nl[i]
        return math.atan2(-n[0], -n[1])

    def at(st):
        i = int(np.clip(np.searchsorted(s, st), 1, len(s) - 1))
        t = (st - s[i - 1]) / max(s[i] - s[i - 1], 1e-9)
        p = d.pts[i - 1] + (d.pts[i] - d.pts[i - 1]) * t
        return i, p, d.y[i - 1] + (d.y[i] - d.y[i - 1]) * t, d.depth[i - 1] + (d.depth[i] - d.depth[i - 1]) * t

    # Abutments inside the deck ends, their front face where the span's ground cut begins.
    abut_w = 2.0 if d.carries != PATH else 1.5
    inset = END_ZONE - abut_w / 2
    for st, is_open in ((min(inset, L / 2), d.open_start), (max(L - inset, L / 2), d.open_end)):
        if is_open or L < 3.0:
            continue
        i, p, y, dep = at(st)
        length = float(d.w_left[i] + d.w_right[i])
        fp = _footprint(p[0], p[1], across(i), length, abut_w)
        if under_ends is not None and under_ends.intersects(Polygon(fp)):
            continue  # the end stands right at a way below: the game draws the end face only
        top = y - dep
        bottom = min(_ground_min(ground, fp, p[0], p[1]) - 0.5, top - 0.2)
        sup.append(Support(ABUTMENT, CONCRETE if d.material not in (STONE, BRICK) else d.material,
                           float(p[0]), float(top), float(p[1]), float(bottom), across(i), length, abut_w, float(st)))
    # Piers (where the outline's main deck has them, if this deck shares an outline with it).
    big = L > 150.0
    anchors = sorted(t for t in (d.pier_at or []) if 5.0 <= t <= L - 5.0)
    targets = list(anchors)
    # Spans without a given pier get generated ones: mapped piers are trusted (only a span no
    # bridge of this type has is filled), inherited ones only cover the main deck's length.
    fill, split = 1.3 * spacing, spacing
    if d.pier_mapped:  # beam bridges have no span over MAPPED_MAX_SPAN; long-span types do
        # (side decks of a cable-stayed or suspension outline are beams: demoted after this)
        long_span = d.structure != BEAM and (d.primary or d.structure not in (CABLE_STAYED, SUSPENSION))
        if long_span:
            fill = 2.5 * spacing
        else:  # no beam span over the cap, also where the type's spacing is longer
            fill, split = min(2.5 * spacing, MAPPED_MAX_SPAN), min(spacing, MAPPED_MAX_SPAN)
    for a, b in zip([0.0] + anchors, anchors + [L]):
        if b - a >= fill:
            m = int(math.ceil((b - a) / split)) - 1
            targets += [a + (b - a) * k / (m + 1) for k in range(1, m + 1)]
    targets.sort()
    grouped = d.group != 0 and P_NONE in (d.parapet_left, d.parapet_right)
    if targets:
        for target in targets:
            for off in [0.0] + [sgn * j for j in range(1, int(spacing * 0.35) + 1) for sgn in (1, -1)]:
                st = target + off
                if st < 5.0 or st > L - 5.0:
                    continue
                i, p, y, dep = at(st)
                total = float(d.w_left[i] + d.w_right[i])
                wide = total > 12.0 or d.carries == RAIL or big
                kind = WALL_PIER if wide else COLUMN
                width = 3.0 if big else (2.0 if d.carries == RAIL else (0.6 if d.carries == PATH else 1.2))
                # Side by side with the outline's other decks: one pier wall under all of them.
                length = (total - 0.2 if grouped else 0.8 * total) if kind == WALL_PIER else width
                # Centre under the deck centre between the edges.
                c = p + nl[i] * (d.w_left[i] - d.w_right[i]) / 2
                fp = _footprint(c[0], c[1], across(i), length, width)
                if blocked is not None and blocked.intersects(Polygon(fp)):
                    continue
                g = _ground_min(ground, fp, c[0], c[1])
                if y - dep - g < MIN_PIER_HEIGHT:
                    continue
                sup.append(Support(kind, CONCRETE if d.material not in (STONE, BRICK) else d.material,
                                   float(c[0]), float(y - dep), float(c[1]), float(g - 0.5), across(i), length, width,
                                   float(st)))
                break
    sup.sort(key=lambda u: u.station)
    d.supports = sup
    if d.structure == ARCH:
        _arch_or_tied(d, ground)
    if d.structure in (CABLE_STAYED, SUSPENSION):
        if d.primary:
            _pylons(d, ground, at, across, nl, clearance.blocked(d.layer, (), near, dry=True),
                    [o for o in decks if o is not d])
        else:
            d.structure = BEAM  # approach ramps and side decks of a cable-stayed bridge



def _arch_or_tied(d: Deck, ground) -> None:
    """bridge:structure=arch says nothing about where the arch is. If the deck is too low above
    the ground for an arch under its longest span (rise span/6), the arches stand above the deck:
    a tied arch with super_height; otherwise the soffit is shaped as an arch."""
    s = arclength(d.pts)
    stations = [0.0] + [u.station for u in d.supports if u.kind != ABUTMENT] + [float(s[-1])]
    spans = np.diff(stations)
    k = int(np.argmax(spans))
    sel = (s >= stations[k]) & (s <= stations[k + 1])
    room = float(np.median(d.y[sel] - ground(d.pts[sel, 0], d.pts[sel, 1]))) if sel.any() else 0.0
    span = float(spans[k])
    if room < span / 6.0 + float(np.min(d.depth)):
        d.structure = TIED_ARCH
        d.super_height = float(np.clip(span / 6.5, 6.0, 30.0))
        d.material = STEEL if d.material == CONCRETE else d.material
        return
    _arch_soffit(d, ground)


def _pylons(d: Deck, ground, at, across, nl, blocked=None, others: Sequence[Deck] = ()) -> None:
    """Cable-stayed: one pylon (at the pier nearest mid-span), suspension: two (nearest a quarter
    from each end); it replaces the pier there, else one is added. super_height = pylon height
    above the deck. A pylon is an H across the deck: its legs (PYLON_LEG wide across, the
    support width along the deck) stand beside the deck, farther out where another deck or a
    way below (`blocked`) is there, so no leg stands in a lane; its y_top is the lowest
    underside of the decks between the legs (`_pylon_tops`, once all decks have their depth)."""
    L = d.length
    s = arclength(d.pts)
    targets = [L / 2] if d.structure == CABLE_STAYED else [L / 4, 3 * L / 4]
    d.super_height = float(np.clip(L * 0.15, 15.0, 80.0))
    near_geom = LineString(d.pts).buffer(PYLON_REACH + float(max(d.w_left.max(), d.w_right.max())))
    other = [o for o in others if LineString(o.pts).intersects(near_geom)]
    shapes = []
    for o in other:
        onl = left_normals(o.pts)
        shapes.append(Polygon(np.vstack([o.pts + onl * o.w_left[:, None],
                                         (o.pts - onl * o.w_right[:, None])[::-1]])).buffer(0))
    if blocked is not None:
        shapes.append(blocked)
    obstacles = shapely.union_all(shapes) if shapes else None
    def legs(t: float):
        """Outer faces of the left and right leg (m from the centreline) at station t, and
        whether both stand clear of the obstacles within PYLON_REACH."""
        i, p, _, _ = at(t)
        tangent = np.array([-nl[i][1], nl[i][0]])
        reach, free = [], True
        for side, w in ((1.0, float(d.w_left[i])), (-1.0, float(d.w_right[i]))):
            a = w + PYLON_GAP
            while True:
                c = p + nl[i] * side * (a + PYLON_LEG / 2)
                leg = Polygon([c + nl[i] * u_ + tangent * v_ for u_, v_ in
                               ((PYLON_LEG / 2, PYLON_WIDTH / 2), (-PYLON_LEG / 2, PYLON_WIDTH / 2),
                                (-PYLON_LEG / 2, -PYLON_WIDTH / 2), (PYLON_LEG / 2, -PYLON_WIDTH / 2))])
                if obstacles is None or not obstacles.intersects(leg):
                    break
                a += 1.0
                if a >= w + PYLON_REACH:  # something runs across here: not this station
                    a, free = w + PYLON_GAP, False
                    break
            reach.append(a + PYLON_LEG)
        return reach, free

    for t in targets:
        piers = [u for u in d.supports if u.kind in (COLUMN, WALL_PIER)]
        near = min(piers, key=lambda u: abs(u.station - t), default=None)
        if near is not None and abs(near.station - t) <= 0.25 * L:
            d.supports.remove(near)
            t = near.station
        # Where a way below or another deck crosses at the station, the nearest station whose
        # legs stand clear (else the legs right beside the deck at t).
        reach, free = legs(t)
        for off in np.arange(PYLON_SHIFT_STEP, 0.1 * L + 1e-9, PYLON_SHIFT_STEP):
            if free:
                break
            for st_ in (t - off, t + off):
                if 5.0 <= st_ <= L - 5.0:
                    r, f = legs(float(st_))
                    if f:
                        reach, free, t = r, f, float(st_)
                        break
        i, p, y, dep = at(t)
        h = across(i)
        c = p + nl[i] * (reach[0] - reach[1]) / 2
        length = reach[0] + reach[1]
        top = y - dep  # lowered under the other decks between the legs by `_pylon_tops`
        fp = _footprint(c[0], c[1], h, length, PYLON_WIDTH)
        g = _ground_min(ground, fp, c[0], c[1])
        d.supports.append(Support(PYLON, CONCRETE, float(c[0]), float(top), float(c[1]),
                                  float(min(g - 0.5, top - 0.2)), h, float(length), PYLON_WIDTH, float(t)))
    d.supports.sort(key=lambda u: u.station)


def _pylon_tops(decks: list[Deck]) -> None:
    """A pylon's y_top (where the game hangs its cross girder) is the lowest underside of the
    decks between its legs, so the girder passes under all of them; super_height grows by as
    much, so the pylon top (y_top + the game's max(super_height, GAME_MIN_PYLON)) stays where it
    was above the main deck. super_height is one per deck: of two pylons (suspension) with
    different drops, the one that dropped less ends up taller by the difference; and the game's
    cable fan (reaching 2.2 x that height along the deck) gets longer by 2.2 x the drop, within
    the deck."""
    lines = [LineString(o.pts) for o in decks]
    for d in decks:
        drop = 0.0
        for u in d.supports:
            if u.kind != PYLON:
                continue
            ax = np.array([-math.sin(u.heading), -math.cos(u.heading)]) * (u.length / 2 - PYLON_LEG)
            span = LineString([(u.x + ax[0], u.z + ax[1]), (u.x - ax[0], u.z - ax[1])])
            top = u.y_top
            for o, ol in zip(decks, lines):
                if ol.distance(span) > float(max(o.w_left.max(), o.w_right.max())):
                    continue
                at_o = ol.project(nearest_points(ol, span)[0])  # where o passes the cross line
                u.y_top = min(u.y_top, float(np.interp(at_o, arclength(o.pts), o.y - o.depth)))
            u.y_bottom = min(u.y_bottom, u.y_top - 0.2)
            drop = max(drop, top - u.y_top)
        if drop > 0.0:
            d.super_height = max(d.super_height, GAME_MIN_PYLON) + drop


def _arch_soffit(d: Deck, ground) -> None:
    """Arch bridges: deep at the supports, thin at the crown of every span (soffit kept above
    the ground)."""
    s = arclength(d.pts)
    stations = [0.0] + [u.station for u in d.supports if u.kind != ABUTMENT] + [float(s[-1])]
    crown = float(np.min(d.depth))
    g = ground(d.pts[:, 0], d.pts[:, 1])
    depth = d.depth.copy()
    for a, b in zip(stations[:-1], stations[1:]):
        span = b - a
        if span <= 1.0:
            continue
        sel = (s >= a) & (s <= b)
        u = (s[sel] - a) / span
        rise = min(span / 6.0, 15.0)
        depth[sel] = crown + rise * (2 * u - 1) ** 2
    depth = np.minimum(depth, d.y - g - 0.3)
    d.depth = np.clip(depth, 0.2, 30.0)


# ---------------------------------------------------------------------------------------------
# Tunnels


@dataclass
class _Bore:
    """A tunnel chain on its way to tubes (dense points, working frame). Where a narrower tube
    runs inside this one (a ramp branching off underground) this one is widened over it (`left`,
    `right`, `lo`, `hi`) and the narrower one loses those stations (`keep`)."""
    osm_id: int
    shape: int
    carries: int
    flags: int
    p: np.ndarray  # (n, 2)
    floor: np.ndarray  # road surface / rail formation
    half: float  # clear half width
    height: float  # clear height
    portal_start: bool
    portal_end: bool
    keep: np.ndarray = None
    left: np.ndarray = None  # clear space to the left / right of the centreline
    right: np.ndarray = None
    lo: np.ndarray = None  # lowest floor and highest ceiling of what this tube holds
    hi: np.ndarray = None
    top: np.ndarray = None  # what its ceiling may reach at most (a low mouth; inf elsewhere) ...
    need: np.ndarray = None  # ... and must reach at least
    cover: float = FILL_COVER  # of its tubes

    def __post_init__(self):
        n = len(self.p)
        self.s = arclength(self.p)
        self.keep = np.ones(n, bool)
        self.left, self.right = np.full(n, self.half), np.full(n, self.half)
        self.lo, self.hi = self.floor.copy(), self.floor + self.height
        self.top = np.full(n, np.inf)
        self.need = self.floor + min(mouth_room(self.carries, self.height), self.height)


def mouth_room(carries: int, height: float) -> float:
    """Lowest clear height of the mouth of a tunnel `height` high further in. A road tunnel with its
    full height keeps a mouth a lorry gets through (UNDERPASS_ROOM); the lower the tunnel, the lower
    its mouth may be, down to MIN_ROOM."""
    least = MIN_ROOM.get(carries, MIN_ROOM[ROAD])
    return max(least, min(height - MOUTH_LOWER, UNDERPASS_ROOM)) if carries == ROAD else least


def _widen(h: _Bore, g: _Bore) -> None:
    """Where the clear space of `g` (the narrower tube, with whatever it has taken in already)
    comes within SHARED_GAP of `h`'s (side by side, at heights that meet, floors within
    MERGE_STEP), `h` is widened over it and `g` gives those stations up."""
    line = LineString(h.p)
    t = shapely.line_locate_point(line, shapely.points(g.p))
    foot = shapely.get_coordinates(shapely.line_interpolate_point(line, t))
    i = np.clip(np.searchsorted(h.s, t), 1, len(h.s) - 1)
    tang = h.p[i] - h.p[i - 1]
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
    off = ((g.p - foot) * np.stack([tang[:, 1], -tang[:, 0]], axis=1)).sum(axis=1)  # left of h positive
    j = np.where(t - h.s[i - 1] < h.s[i] - t, i - 1, i)  # nearest station of h
    # Beside h, not beyond its ends (a tube continuing it), and not the node they share.
    # (a point beside a bend of h sees its foot on a vertex, a little off the perpendicular)
    along = ((g.p - foot) * tang).sum(axis=1)
    dist = np.linalg.norm(g.p - foot, axis=1)
    at_end = (t < 1e-6) | (t > h.s[-1] - 1e-6)
    within = (np.abs(along) < 0.5 + 0.1 * dist) & ~(at_end & (dist < 0.01))
    # g's clear space in h's terms: [off - to_right, off + to_left] across h.
    tg = np.gradient(g.p, axis=0)
    same = (tg * tang).sum(axis=1) >= 0.0
    to_left = np.where(same, g.left, g.right)
    to_right = np.where(same, g.right, g.left)
    over = within & g.keep & (off - to_right < h.left[j] + SHARED_GAP) & (off + to_left > -h.right[j] - SHARED_GAP) & \
        (g.lo < h.hi[j] + TUBE_SHELL) & (h.lo[j] < g.hi + TUBE_SHELL) & (np.abs(g.lo - h.lo[j]) <= MERGE_STEP)
    if not over.any():
        return
    # h reaches one station beyond each overlap: up to where g's own tube starts again.
    reach = over.copy()
    reach[1:] |= over[:-1]
    reach[:-1] |= over[1:]
    reach &= within
    for k in np.nonzero(reach)[0]:
        jk = j[k]
        h.left[jk] = max(h.left[jk], off[k] + to_left[k])
        h.right[jk] = max(h.right[jk], to_right[k] - off[k])
        h.lo[jk] = min(h.lo[jk], g.lo[k])
        h.hi[jk] = max(h.hi[jk], g.hi[k])
        h.top[jk] = min(h.top[jk], g.top[k])
        # (a piece is as wide as its wider end: the roof is over g's road from one station before)
        beside = slice(max(jk - 1, 0), jk + 2)
        h.need[beside] = np.maximum(h.need[beside], g.need[k])
    g.keep &= ~over


def _merge_overlaps(bores: list[_Bore]) -> None:
    """Tubes whose clear spaces overlap or come within SHARED_GAP (both carriageways in one bore,
    a ramp leaving or joining a carriageway underground, roads side by side under one cover): the
    wider one takes the other in, so no wall stands in a lane or in a gap too narrow for two walls
    and rock. Carriageways clearly apart keep their own tubes."""
    if len(bores) < 2:
        return
    lines = [LineString(b.p) for b in bores]
    tree = shapely.STRtree(lines)
    widest = max(b.half for b in bores)
    rank = sorted(range(len(bores)), key=lambda k: (bores[k].half, float(bores[k].s[-1]), -bores[k].osm_id))
    order = {k: r for r, k in enumerate(rank)}
    for gi in rank:  # narrowest first: a tube taken in is gone before it could take others in
        # (with the extents tubes have already been widened to)
        g_ext = max(float(bores[gi].left.max()), float(bores[gi].right.max()))
        widest = max(widest, max(max(float(b.left.max()), float(b.right.max())) for b in bores))
        for hi in tree.query(lines[gi].buffer(g_ext + widest + SHARED_GAP)):
            if order[hi] > order[gi]:  # (a footway or a tram beside a road in one bore, too)
                _widen(bores[hi], bores[gi])


def _mouth_ceiling(room: np.ndarray, height: float, a: int, b: int) -> np.ndarray:
    """Highest clear height at every station of a tube with a low mouth before station `a` and / or
    behind station `b` (between them the ground covers the full `height`): one ceiling along each
    mouth, what the ground covers all along it, up to the first covered station. From there it
    rises by MOUTH_RISE per station up to `height`; no limit further in (inf)."""
    i = np.arange(len(room))
    out = np.full(len(room), np.inf)
    if a > 0:
        out = np.minimum(out, float(room[:a].min()) + MOUTH_RISE * np.maximum(i - a, 0))
    if b < len(room) - 1:
        out = np.minimum(out, float(room[b + 1:].min()) + MOUTH_RISE * np.maximum(b - i, 0))
    return np.where(out < height, out, np.inf)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Index ranges [i, j] (inclusive) of consecutive True values."""
    out, i, n = [], 0, len(mask)
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and mask[j + 1]:
            j += 1
        out.append((i, j))
        i = j + 1
    return out


def _bore_tubes(b: _Bore) -> list[tuple[Tube, np.ndarray, np.ndarray]]:
    """The tubes of a bore: (tube, dense points, dense floor) per piece. Stations it gave up are
    left out (OPEN ends there). The rest is cut into pieces wherever its width changes by more
    than MERGE_TOLERANCE (a widening over a ramp) or its room (ceiling - floor of what it holds)
    by more than ROOM_TOLERANCE; each piece is wide and high enough for everything in it, its
    centre shifted towards the wider side. Pieces share their cut stations."""
    n = len(b.p)
    nl = left_normals(b.p)
    # A tube taken in maps onto every other station of a host running at an angle or with
    # other spacing: spread what each station holds over its neighbours (no sawtooth floor
    # standing above the lower road between them).
    # (only between widened stations: the widening does not grow beyond the stretch it covers)
    from scipy.ndimage import binary_closing, maximum_filter1d, minimum_filter1d
    k = 2 * MERGE_SPREAD + 1
    widened = (b.left > b.half + 1e-6) | (b.right > b.half + 1e-6) | (b.lo < b.floor - 1e-6) | \
        (b.hi > b.floor + b.height + 1e-6)
    if widened.any():
        gaps = binary_closing(np.pad(widened, k), np.ones(k, bool))[k:-k]
        b.left = np.where(gaps, np.maximum(b.left, maximum_filter1d(np.where(widened, b.left, 0.0), k)), b.left)
        b.right = np.where(gaps, np.maximum(b.right, maximum_filter1d(np.where(widened, b.right, 0.0), k)), b.right)
        b.lo = np.where(gaps, np.minimum(b.lo, minimum_filter1d(np.where(widened, b.lo, np.inf), k)), b.lo)
        b.hi = np.where(gaps, np.maximum(b.hi, maximum_filter1d(np.where(widened, b.hi, -np.inf), k)), b.hi)
        b.top = np.where(gaps, np.minimum(b.top, minimum_filter1d(np.where(widened, b.top, np.inf), k)), b.top)
        b.need = np.where(gaps, np.maximum(b.need, maximum_filter1d(np.where(widened, b.need, -np.inf), k)), b.need)
    b.hi = np.minimum(b.hi, np.maximum(b.top, b.need))  # a low mouth stays low, whatever the tube takes in
    room = b.hi - b.lo
    out = []
    for i, j in _runs(b.keep):
        k = i
        while k < j:
            c = k + 1
            while c < j and all(float(np.ptp(v[k:c + 2])) <= MERGE_TOLERANCE for v in (b.left, b.right)) and \
                    float(np.ptp(room[k:c + 2])) <= ROOM_TOLERANCE:
                c += 1
            sl = slice(k, c + 1)
            L, R = float(b.left[sl].max()), float(b.right[sl].max())
            pts = b.p[sl] + nl[sl] * ((L - R) / 2)
            height = float(min(room[sl].max(), MAX_TUBE_HEIGHT))
            # One height per piece: its roof (floor + height) follows the highest ceiling it holds
            # (within ROOF_SLACK), its floor at most FLOOR_SLACK below the lowest floor (hidden under
            # the road or the track bed). A piece of one step whose room changes more (where a
            # wider tube takes a lower or higher one in) keeps the ceiling and lowers the floor:
            # no roof standing up to MERGE_STEP above what it holds (out of the ground).
            # (Where one-step pieces meet the next piece, the floor steps by up to MERGE_STEP: an
            # open slot beside the roads like the wall slots between pieces of different widths.)
            floor = b.hi[sl] - height
            if float(np.ptp(room[sl])) <= ROOM_TOLERANCE:
                floor = np.maximum(b.lo[sl] - FLOOR_SLACK, floor)
            # At a real portal the opening shows the floor: no pit under the road or track there
            # (the roof gives instead; the portal facade covers it).
            if b.portal_start and k == 0:
                floor[0] = max(floor[0], b.lo[k] - FLOOR_SLACK)
            if b.portal_end and c == n - 1:
                floor[-1] = max(floor[-1], b.lo[c] - FLOOR_SLACK)
            floor = np.minimum(b.lo[sl], floor)  # (a room over MAX_TUBE_HEIGHT: the floor, not the roof)
            tb = Tube(b.osm_id, b.shape, b.carries, b.flags, pts, floor, float(min(L + R, MAX_TUBE_WIDTH)),
                      height, b.portal_start and k == 0, b.portal_end and c == n - 1, b.cover)
            out.append((tb, tb.pts, tb.y))
            k = c
    return out


class _Over:
    """What crosses the tunnels (`Crossing`), found by place (one tree: a cell has tens of thousands of ways)."""

    def __init__(self, over: Sequence[Crossing]):
        self.over = [o for o in over if len(o.pts) > 1]
        self.reach = max((o.half for o in self.over), default=0.0) + ROAD_SHOULDER
        self.tree = shapely.STRtree([LineString(o.pts) for o in self.over])

    def near(self, area) -> list[Crossing]:
        return [self.over[k] for k in sorted(self.tree.query(area.buffer(self.reach), predicate="intersects"))]


def _span(c: dict, room: np.ndarray, i0: int, i1: int, portals: tuple[bool, bool], over: _Over, spacing: float,
          ) -> tuple[int, int, np.ndarray, float, list[str]]:
    """First and last station of the tube of the chain `c` (covered from `i0` to `i1`) taken on under everything
    that crosses it in front of that, with the lowest clear height a bus fits through (MIN_ROOM); the clear height
    the tube may have at each station (`room`: what the ground covers) and the one it must have: that of a mouth
    (mouth_room), less where its roof would cut what crosses it; what to tell about it. Where even the lowest roof
    would cut a road or a track there, the tunnel stays as it is. A path goes over the roof with the ground."""
    p, s, floor = c["p"], c["s"], c["floor"]
    line = LineString(p)
    lane = line.buffer(c["width"] / 2 + TUBE_SHELL, cap_style="flat")

    def along(shape):
        at = shapely.line_locate_point(line, shapely.points(shapely.get_coordinates(shape.intersection(lane))))
        return (float(at.min()), float(at.max())) if len(at) else None
    lead = 1.5 * spacing + SPAN_LEAD  # the cover rises over this length behind the mouth (see fill)
    hits = []  # (from, to) along the tunnel with the ground beside it, (from, to) of its surface, clear height under it, name
    decks = []  # (from, to) of a bridge over the tunnel, clear height under it
    level = []  # (from, to) of the middle of a road at the tunnel's own level, name
    for o in over.near(lane):
        ln = LineString(o.pts)
        ground = along(ln.buffer(o.half + (0.0 if o.y is None else ROAD_SHOULDER), cap_style="flat"))
        middle = along(ln)
        inside = middle is not None and middle[1] > AT_END and middle[0] < s[-1] - AT_END
        if ground is None or (o.y is None and not (inside and _passes(ln, line))):  # a path in front of or beside it
            continue
        surface = along(ln.buffer(o.half, cap_style="flat"))
        clear = np.inf
        if o.y is not None:
            at = np.arange((surface or ground)[0], (surface or ground)[1] + 0.5, 0.5)
            t = shapely.line_locate_point(ln, shapely.line_interpolate_point(line, at))
            clear = float(np.min(np.interp(t, arclength(o.pts), o.y) - np.interp(at, s, floor))) - TUBE_SHELL
        if o.what == BRIDGE:
            if surface is not None and clear > -2.0:  # (one below carries the tunnel)
                decks.append((surface, clear))
            continue
        if clear < (1.0 if o.what != TRACK else -2.0):  # not over the tunnel: a road at its own level, a track below it
            if inside and o.what != TRACK and clear > -2.0:
                level.append((middle, o.what))
            continue
        hits.append(((max(ground[0] - lead, 0.0), min(ground[1] + lead, float(s[-1]))), surface or ground, clear, o.what))
    least = min(MIN_ROOM[ROAD], c["height"])
    outside = [(clear, what) for _, surface, clear, what in hits
               if (portals[0] and surface[0] < s[i0]) or (portals[1] and surface[1] > s[i1])]
    enough = least + ROOF_SLACK  # (the roof of a piece may stand that much above its ceiling)
    low = [f"under {what}: {clear:.1f} m clear of {enough:.1f} m" for clear, what in outside if clear < enough]
    ends = [float(s[i0]), float(s[i1])]
    for e, sign, outer in ((0, -1.0, 0.0), (1, 1.0, float(s[-1]))):
        if not portals[e]:
            continue
        want = sign * max([sign * ends[e]] + [sign * ground[e] for ground, *_ in hits])
        if want != ends[e] and abs(outer - want) < HOLE_OUTWARD:  # no cutting of a few metres before the portal
            want = outer
        ends[e] = want
    a = min(max(int(np.searchsorted(s, ends[0] + 1e-6, "right")) - 1, 0), i0)
    b = max(min(int(np.searchsorted(s, ends[1] - 1e-6)), len(s) - 1), i1)
    low += [f"at {what}, which joins it there" for (u, v), what in level if (u < s[i0] and v > s[a]) or (v > s[i1] and u < s[b])]
    under = [clear for (u, v), clear in decks if (u < s[i0] and v > s[a] + AT_END) or (v > s[i1] and u < s[b] - AT_END)]
    if (a, b) != (i0, i1):
        low += [f"under a bridge: {clear:.1f} m clear of {enough:.1f} m" for clear in under if clear < enough]
    if low or (a, b) == (i0, i1):  # a bus would not get through the rest of the cutting either
        return i0, i1, room, np.inf, [f"warning: tunnel {c['osm_id']} stays open {m}" for m in low]
    need = min([mouth_room(c["carries"], c["height"])] + [clear - ROOF_SLACK for clear in [c for c, _ in outside] + under])
    told = [f"tunnel {c['osm_id']} spans what crosses it: {s[a]:.0f}-{s[b]:.0f} m instead of {s[i0]:.0f}-{s[i1]:.0f} m of {s[-1]:.0f} m"]
    for _, (u, v), clear, what in hits:
        if u < s[b] and v > s[a] and not (u >= s[i0] and v <= s[i1]):
            lift = float(np.max(least - room[max(int(np.searchsorted(s, u)) - 1, 0):int(np.searchsorted(s, v)) + 1]))
            told.append(f"  tunnel {c['osm_id']} at {u:.0f}-{v:.0f} m under {what}: " +
                        (f"{clear:.1f} m clear" if np.isfinite(clear) else f"ground up to {max(lift, 0.0):.1f} m higher"))
    room = room.copy()
    room[a:i0] = np.maximum(room[a:i0], least)
    room[i1 + 1:b + 1] = np.maximum(room[i1 + 1:b + 1], least)
    return a, b, room, need, told


def _passes(path: LineString, line: LineString) -> bool:
    """Does the path go over to the other side of the line (not: end on it, run along beside it)?"""
    at = shapely.line_locate_point(path, shapely.points(shapely.get_coordinates(path.intersection(line))))
    return bool(np.any((at > PATH_BEYOND) & (at < path.length - PATH_BEYOND)))


def _beside_lanes(bored: list[dict], trims: dict, opened: set[int], over: _Over, spacing: float) -> dict[int, str]:
    """Tunnels that span what crosses them (see _span) so close beside the open cutting of another one or a road or
    track as low as they are that the ground over the added tube would rise onto its lane (`fill` raises it up to a
    sample outside the wall): what lies there. What goes on from their end is none: no ground is raised in front of a
    mouth."""
    def open_parts(k):
        p = bored[k]["p"]
        i0, i1 = (len(p) - 1, len(p) - 1) if k in opened else trims[k][:2]
        return [p[a:b + 1] for a, b in ((0, i0), (i1, len(p) - 1)) if b > a]
    out: dict[int, str] = {}
    spanned = [k for k, c in enumerate(bored) if k not in opened and c.get("spanned")]
    if not spanned:
        return out
    parts = [(o, LineString(q).buffer(bored[o]["width"] / 2, cap_style="flat")) for o in range(len(bored))
             if o in opened or o in trims for q in open_parts(o)]
    tree = shapely.STRtree([a for _, a in parts])
    for k in spanned:
        c = bored[k]
        a, b = trims[k][:2]
        i0, i1 = c["spanned"]
        inset = THIN_INSET * spacing  # where `fill` begins
        reach = c["width"] / 2 + TUBE_SHELL + spacing
        for u, v, lead, tail in ((a, i0, inset, 0.0), (i1, b, 0.0, inset)):
            if c["s"][v] - c["s"][u] <= inset:
                continue
            added = substring(LineString(c["p"][u:v + 1]), lead, c["s"][v] - c["s"][u] - tail)
            area = added.buffer(reach, cap_style="flat")
            for j in sorted(tree.query(area, predicate="intersects")):
                o = parts[j][0]
                if o != k and not set(c["ends"]) & set(bored[o]["ends"]):
                    out.setdefault(k, f"the cutting of tunnel {bored[o]['osm_id']}")
            for o in over.near(area):
                if o.y is None or o.what == BRIDGE:
                    continue
                ln = LineString(o.pts)
                at = np.append(np.arange(0.0, ln.length, 1.0), ln.length)
                pt, y = shapely.line_interpolate_point(ln, at), np.interp(at, arclength(o.pts), o.y)
                d = shapely.line_locate_point(added, pt)
                beside = (d > AT_END) & (d < added.length - AT_END) & (shapely.distance(pt, added) < o.half + reach)
                roof = np.interp(c["s"][u] + lead + d, c["s"], c["floor"]) + c["need"]
                if np.any(beside & (y - ROOF_SLACK < roof)):
                    out.setdefault(k, o.what)
    return out


def build_tubes(ways: list[StructureWay], ground: Callable[[np.ndarray, np.ndarray], np.ndarray],
                spacing: float = 1.6, over: Sequence[Crossing] = (), say: Callable[[str], None] = lambda m: None,
                ) -> tuple[list[Tube], list[np.ndarray], list]:
    """Tubes, portal holes (polygons (n, 2), working frame) and open cuttings (points, floor
    heights, half width) for the road, rail and water tunnel ways (profiles already decided;
    path tunnels get none of them).

    Every such tunnel way is in a tube from end to end (OSM maps the tunnel where it is; a carriageway
    of its own gets a tube of its own): bored tunnels under a hill as well as cut-and-cover
    tunnels and covered roads at ground level, whose roof the cover fill (`fill`) buries. Where
    tubes overlap (a ramp branching off underground) the wider one is widened over the other.
    Each portal gets a terrain hole from HOLE_OUTWARD outside to where the (filled) ground covers
    the crown by PORTAL_COVER, at least `portal_hole_in(spacing)` inside (over the edge of the
    fill, which starts 1.5 heightfield samples of `spacing` inside the portal). An end where
    another tunnel way continues, or one its profile keeps underground (`StructureWay.buried`), is
    no portal. From a portal the tube begins only where the ground covers its roof (within
    BURIED_TOLERANCE); the ramp in front of it is an open cutting (carved down to its floor by
    the structures pass). Where the ground covers at least a lower roof (MIN_ROOM) right from the
    portal, the tube begins with that for up to LOW_MOUTH: what runs over the mouth (the outer track
    on an embankment) cannot be cut open. A tunnel whose roof the ground covers nowhere is all cutting.
    A short tunnel of a bus route (`StructureWay.spans`) goes on over what crosses it in front of that
    (`over`, see _span): a cutting would leave the crossing way's ground in the lane."""
    tubes, holes, cuttings = [], [], []
    # Footway / path tunnels (passages under a station, a subway under a street) are no tube:
    # they stay underground, with nothing at the surface (their path is drawn at its level).
    tunnels = [w for w in ways if w.tunnel and w.carries != PATH]
    tunnel_nodes: dict[int, int] = {}
    for w in tunnels:
        for n in w.nodes:
            tunnel_nodes[n] = tunnel_nodes.get(n, 0) + 1
    # Tunnel systems (tunnel ways joined at nodes): one shape for all of a system's tubes.
    system = {w.osm_id: w.osm_id for w in tunnels}

    def root(k):
        while system[k] != k:
            system[k] = system[system[k]]
            k = system[k]
        return k
    by_node: dict[int, int] = {}
    for w in tunnels:
        for n in w.nodes:
            if n in by_node:
                system[root(w.osm_id)] = root(by_node[n])
            by_node[n] = w.osm_id
    system_length: dict[int, float] = {}
    system_room: dict[int, float] = {}  # highest ground over a system's floor (its embankment or hill)
    for w in tunnels:
        r = root(w.osm_id)
        system_length[r] = system_length.get(r, 0.0) + float(arclength(w.pts)[-1])
        if w.carries != WATER:
            floor = w.y - TRACK_HEIGHT if w.carries == RAIL else w.y
            system_room[r] = max(system_room.get(r, -np.inf), float(np.max(ground(w.pts[:, 0], w.pts[:, 1]) - floor)))
    bores, bored = [], []
    for ch in _chains(tunnels):
        p, y, nodes = _concat(ch)
        w0 = ch[0][0]
        if len(p) < 2:
            continue
        s = arclength(p)
        # An end where another tunnel way continues (a junction underground, a split way) is
        # inside the tunnel: no portal there.
        # So is an end that stays underground (standalone profiles: an underground track end).
        buried = frozenset().union(*(w.buried for w, _ in ch))
        inner = (tunnel_nodes.get(nodes[0], 0) > 1 or nodes[0] in buried,
                 tunnel_nodes.get(nodes[-1], 0) > 1 or nodes[-1] in buried)
        if w0.carries == WATER:
            width = max(min(max(w.half for w, _ in ch) * 2, 6.0), 0.3)
            height = max(min(width, 2.0), 0.3)
            tubes.append(Tube(w0.osm_id, PIPE, WATER, 0, p, y, width, height,  # contract v0.3: water <=> pipe
                              not inner[0], not inner[1]))
            continue
        floor = y - TRACK_HEIGHT if w0.carries == RAIL else y
        chain_half = float(np.clip(max(w.half for w, _ in ch), 0.5, 29.0))  # (a broken width tag)
        width = max(2.0 * chain_half + 1.0, 3.0)
        flags = UNLIT if w0.tags.get("lit") == "no" else 0
        at_grade = any(w.tunnel == "covered" for w, _ in ch)
        if at_grade and system_length[root(w0.osm_id)] < COVERED_MIN_LENGTH and \
                not any(w.tags.get("tunnel:name") or w.tags.get("tunnel") == "covered" for w, _ in ch):
            continue  # (tile_build demotes these to ground roads first: short_covered)
        boxed = at_grade or any(w.tags.get("tunnel") == "covered" for w, _ in ch)
        shape = BOX if boxed or system_length[root(w0.osm_id)] < 60.0 else ARCHED
        height = tube_height(w0.tags, w0.carries)
        if not at_grade:
            # An underpass the profile could not lower far enough (a short one under an
            # embankment): the tube keeps under what passes over it, down to MIN_ROOM. Judged on
            # the whole tunnel system (a short way at a portal is part of the long tunnel).
            room = system_room[root(w0.osm_id)] - TUBE_SHELL - ROOM_MARGIN
            least = MIN_ROOM.get(w0.carries, MIN_ROOM[ROAD])
            if w0.carries == ROAD:  # (the height its road went down for, as far as it got: the roof ends at the ground)
                least = max(min(least, road_clearance(w0.tags)), min(underpass_room(w0.tags), room + ROOM_MARGIN))
            height = min(height, max(least, room))
        bored.append(dict(osm_id=w0.osm_id, shape=shape, carries=w0.carries, flags=flags, p=p, floor=floor, s=s,
                          width=width, height=height, half=chain_half, at_grade=at_grade, inner=inner,
                          ends=(nodes[0], nodes[-1]), spans=any(w.spans for w, _ in ch), spanned=False))
    # From a portal a tube starts where the ground covers its roof: a ramp down from the street
    # (a tram descending in the middle of a road, a car park ramp) stays an open cutting in front
    # of it, with no roof standing on the street. A tunnel the ground covers nowhere (an
    # underground ramp mapped at street level, a car park helix) gets no tube at all, and where
    # an open chain ends, the chains continuing there get their portal (a short way mapped at the
    # mouth of a long tunnel).
    at_end: dict[int, list[int]] = {}
    for k, c in enumerate(bored):
        for n in c["ends"]:
            at_end.setdefault(n, []).append(k)
    opened: set[int] = set()

    def portal(k, e):
        n = bored[k]["ends"][e]
        if not bored[k]["inner"][e]:
            return True
        # An open chain ending there brings the surface to that end.
        return any(o in opened for o in at_end.get(n, []) if o != k)
    # first and last station of the tube, its portals, first and last station with the full clear height
    trims: dict[int, tuple[int, int, tuple[bool, bool], tuple[int, int]]] = {}
    # Cover judged on the centreline (a tunnel along a hillside is covered though the valley side
    # of its wall is not; the cover fill takes care of that side).
    room_at = {k: ground(c["p"][:, 0], c["p"][:, 1]) + BURIED_TOLERANCE - TUBE_SHELL - c["floor"]
               for k, c in enumerate(bored) if not c["at_grade"]}
    buried_at = {k: bored[k]["height"] <= room for k, room in room_at.items()}
    mouth = [mouth_room(c["carries"], c["height"]) for c in bored]
    rooms, told = dict(room_at), {}  # with the stretches of the short tunnels that span what crosses them
    crossing = None
    held: set[int] = set()  # short tunnels that stay as they are for another one beside them
    changed = True
    while changed:
        changed = False
        for k, c in enumerate(bored):
            if k in opened or c["at_grade"]:
                continue
            p, s = c["p"], c["s"]
            portals = (portal(k, 0), portal(k, 1))
            buried = buried_at[k]
            rooms[k], told[k], c["spanned"] = room_at[k], [], None
            i0 = int(np.argmax(buried)) if portals[0] else 0
            i1 = len(p) - 1 - int(np.argmax(buried[::-1])) if portals[1] else len(p) - 1
            full = (i0, i1)
            if buried.any():  # a lower mouth where the ground covers that (an underpass begins right at the tracks)
                low = room_at[k] >= min(mouth[k], c["height"])
                while i0 > 0 and low[i0 - 1]:
                    i0 -= 1
                while i1 < len(p) - 1 and low[i1 + 1]:
                    i1 += 1
                # Only where that brings the tube (nearly) to its portal: a ramp down stays open.
                if s[full[0]] - s[i0] > LOW_MOUTH or s[i0] > HOLE_OUTWARD:
                    i0 = full[0]
                if s[i1] - s[full[1]] > LOW_MOUTH or s[-1] - s[i1] > HOLE_OUTWARD:
                    i1 = full[1]
            if c["spans"] and k not in held and s[-1] <= SPAN_LENGTH and buried.any() and i1 > i0:
                crossing = crossing or _Over(over)
                a, b, rooms[k], c["need"], told[k] = _span(c, room_at[k], i0, i1, portals, crossing, spacing)
                c["spanned"] = (i0, i1) if (a, b) != (i0, i1) else None  # covered without what it spans
                i0, i1 = a, b
            trimmed = i0 > 0 or i1 < len(p) - 1
            if not buried.any() or i1 <= i0 or (trimmed and s[i1] - s[i0] < MIN_TUBE_LENGTH):
                if any(bored[o]["at_grade"] for e in (0, 1) for o in at_end.get(c["ends"][e], []) if o != k):
                    # A branch of a covered box (a ramp joining it at ground level) stays in a tube:
                    # the box has no portal there to open onto.
                    trims[k] = (0, len(p) - 1, (not c["inner"][0], not c["inner"][1]), (0, len(p) - 1))
                    continue
                opened.add(k)
                changed = True
                continue
            trims[k] = (i0, i1, portals, full)
        if not changed:
            beside = _beside_lanes(bored, trims, opened, crossing, spacing)
            held |= beside.keys()
            changed = bool(beside)
            for k, what in beside.items():
                say(f"warning: tunnel {bored[k]['osm_id']} stays open beside {what}")
    for m in (m for k in sorted(told) if k not in opened for m in told[k]):
        say(m)
    for k, c in enumerate(bored):
        p, floor = c["p"], c["floor"]
        if k in opened:
            cuttings.append((p, floor, c["half"]))
            continue
        i0, i1, portals, full = trims.get(k, (0, len(p) - 1, (not c["inner"][0], not c["inner"][1]), (0, len(p) - 1)))
        for a, b in ((0, i0), (i1, len(p) - 1)):
            if b > a:
                cuttings.append((p[a:b + 1], floor[a:b + 1], c["half"]))
        bores.append(_Bore(c["osm_id"], c["shape"], c["carries"], c["flags"], p[i0:i1 + 1], floor[i0:i1 + 1],
                           c["width"] / 2, c["height"], portals[0], portals[1]))
        bores[-1].top[:] = bores[-1].floor + _mouth_ceiling(rooms[k][i0:i1 + 1], c["height"], full[0] - i0, full[1] - i0) \
            if full != (i0, i1) else np.inf
        if c["spanned"]:  # its roof stays under what crosses it
            bores[-1].need = np.minimum(bores[-1].need, bores[-1].floor + c["need"])
        bores[-1].cover = SPAN_COVER if c["spanned"] else FILL_COVER
    _merge_overlaps(bores)
    for b in bores:  # a single station left between merges is no tube (its portal gets a hole below)
        for i, j in _runs(b.keep):
            if i == j:
                b.keep[i] = False
    for b in bores:
        for tb, pts, floor in _bore_tubes(b):
            s = arclength(pts)
            half = tb.width / 2
            nl = left_normals(pts)
            g = np.minimum.reduce([ground(q[:, 0], q[:, 1]) for q in (pts, pts + nl * half, pts - nl * half)])
            g = np.maximum(g, floor + tb.height + tb.cover)  # the cover fill buries the roof
            for k, inward, portal in ((0, 1, tb.portal_start), (len(pts) - 1, -1, tb.portal_end)):
                if portal:
                    if tb.cover < FILL_COVER:
                        # Within the walls and only up to where `fill` covers the roof: no gap beside the bare roof,
                        # none between it and the ground of a way that crosses high above it.
                        holes.append(_portal_hole(pts, s, floor, g, k, inward, half + TUBE_SHELL - 0.05, tb.height,
                                                  HOLE_OUTWARD, (THIN_INSET + 1.5) * spacing, True))
                        continue
                    holes.append(_portal_hole(pts, s, floor, g, k, inward, half + HOLE_MARGIN, tb.height, HOLE_OUTWARD,
                                              portal_hole_in(spacing)))
            tp = densify_with(pts, floor, TUNNEL_STEP, TUBE_TOLERANCE)
            tubes.append(replace(tb, pts=tp[0], y=tp[1]))
    # No vault spans several carriageways: it would be so flat that a bus beside the wall touches it.
    wide: dict[int, float] = {}
    for t in tubes:
        if t.shape == ARCHED and t.width > WIDEST_VAULT:
            wide[root(t.osm_id)] = wide.get(root(t.osm_id), 0.0) + float(arclength(t.pts)[-1])
    tubes = [replace(t, shape=BOX) if t.shape == ARCHED and wide.get(root(t.osm_id), 0.0) > WIDE_STRETCH else t
             for t in tubes]
    # A portal taken into a wider tube (a ramp starting beside a carriageway) whose opening no
    # hole covers yet: the wider tube's pieces are open there, so it gets its own.
    covered_by = [Polygon(h) for h in holes]
    for b in bores:
        for k, inward, portal in ((0, 1, b.portal_start), (len(b.p) - 1, -1, b.portal_end)):
            if portal and not b.keep[k] and not any(h.contains(shapely.points(b.p[k])) for h in covered_by):
                g = np.maximum(ground(b.p[:, 0], b.p[:, 1]), b.floor + b.height + FILL_COVER)
                holes.append(_portal_hole(b.p, b.s, b.floor, g, k, inward, b.half + HOLE_MARGIN, b.height,
                                          HOLE_OUTWARD, portal_hole_in(spacing)))
    return tubes, holes, cuttings


def faces_in_thin_tubes(tubes: list[Tube], verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Per face (working frame) of a road mesh: does it reach into a tube under thin ground (one that spans what
    crosses it)? Such a face (the cap at the node in the mouth) is the tunnel's road, not ground: the ground there
    is the cover over the tube, which begins right behind the mouth (THIN_INSET)."""
    out = np.zeros(len(faces), bool)
    if not len(faces):
        return out
    lo, hi = verts[:, [0, 2]].min(axis=0), verts[:, [0, 2]].max(axis=0)
    for t in tubes:
        reach = t.width / 2 + TUBE_SHELL
        a, b = t.pts.min(axis=0) - reach, t.pts.max(axis=0) + reach
        if t.cover >= FILL_COVER or (hi < a).any() or (lo > b).any():
            continue
        near = np.nonzero(((verts[:, [0, 2]] >= a) & (verts[:, [0, 2]] <= b)).all(axis=1))[0]
        if not len(near):
            continue
        line, s = LineString(t.pts), arclength(t.pts)
        q = shapely.points(verts[near][:, [0, 2]])
        u = shapely.line_locate_point(line, q)
        floor = np.interp(u, s, t.y)
        y = verts[near, 1]
        deep = (u > 0.5 * t.portal_start) & (u < s[-1] - 0.5 * t.portal_end) & \
            (shapely.distance(q, line) <= reach) & (y > floor - 1.0) & (y < floor + t.height)
        inside = np.zeros(len(verts), bool)
        inside[near[deep]] = True
        out |= inside[faces].any(axis=1)
    return out


def inner_road_holes(tubes: list[Tube], roads: list[tuple[np.ndarray, np.ndarray, float]],
                     spacing: float = 1.6) -> list[np.ndarray]:
    """Terrain holes over ground roads where they run inside a tube (the approach of a ramp
    reaching into the tube it joins, a road mapped beside a carriageway under one cover): the
    ground mesh keeps such a road at its level, and the terrain between it and the cover fill
    would rise inside the tube. Roads over a tube (above its crown) are not touched.

    roads: (points (n, 2) <= DECK_STEP apart, surface y (n,), half width), working frame."""
    dry = [t for t in tubes if t.carries != WATER]
    if not dry or not roads:
        return []
    lines = [LineString(t.pts) for t in dry]
    stations = [arclength(t.pts) for t in dry]
    tree = shapely.STRtree(lines)
    out = []
    for p, y, half in roads:
        if len(p) < 2:
            continue
        half = min(half, MAX_TUBE_WIDTH / 2)  # (a broken width tag)
        q = shapely.points(p)
        inside = np.zeros(len(p), bool)
        for i in tree.query(LineString(p).buffer(half + MAX_TUBE_WIDTH / 2)):
            t, ln = dry[i], lines[i]
            u = shapely.line_locate_point(ln, q)
            d = shapely.distance(q, ln)
            fy = np.interp(u, stations[i], t.y)
            inside |= (u > 0.0) & (u < ln.length) & (d < t.width / 2 + TUBE_SHELL + half) & \
                (y > fy - 1.0) & (y < fy + t.height - 1.0)
        for i, j in _runs(inside):
            strip = LineString(p[max(i - 1, 0):min(j + 2, len(p))])
            poly = strip.buffer(half + 2.0 * spacing, cap_style="flat").simplify(0.2)
            if isinstance(poly, Polygon) and not poly.is_empty:
                out.append(np.asarray(poly.exterior.coords)[:-1])
    return out


def densify_with(p: np.ndarray, y: np.ndarray, step: float, tol: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Keep points of a dense polyline so consecutive kept points are <= `step` apart; with
    `tol`, also so the dropped points lie within `tol` of the straight line between their kept
    neighbours (in plan and height: a tube floor never cuts a chord above the road in a sag)."""
    s = arclength(p)
    keep = [0]
    for i in range(1, len(p)):
        if s[i] - s[keep[-1]] > step:
            keep.append(i - 1 if i - 1 > keep[-1] else i)
    if keep[-1] != len(p) - 1:
        keep.append(len(p) - 1)
    keep = sorted(set(keep))
    if tol is not None:
        out, k = [keep[0]], 0
        while k < len(keep) - 1:
            a, b = keep[k], keep[k + 1]
            stack = [(a, b)]
            while stack:
                i, j = stack.pop()
                if j - i < 2:
                    out.append(j)
                    continue
                f = (s[i + 1:j] - s[i]) / max(s[j] - s[i], 1e-9)
                dev = np.maximum(np.abs(y[i + 1:j] - (y[i] + (y[j] - y[i]) * f)),
                                 np.linalg.norm(p[i + 1:j] - (p[i] + (p[j] - p[i]) * f[:, None]), axis=1))
                m = int(np.argmax(dev))
                if dev[m] > tol:
                    stack += [(i + 1 + m, j), (i, i + 1 + m)]  # left half first (LIFO)
                else:
                    out.append(j)
            k += 1
        keep = out
    return p[keep], y[keep]


def portal_hole_in(spacing: float) -> float:
    """How far a portal hole reaches into the tube at least: over the slope from the unfilled
    ground at the portal to the cover fill (`fill` starts 1.5 samples inside), plus a metre."""
    return max(PORTAL_HOLE_IN, 2.5 * spacing + 1.0)


def _portal_hole(p, s, floor, g, k, inward, half, height, outward, hole_in=PORTAL_HOLE_IN,
                 exact=False) -> np.ndarray:
    """Terrain hole at the portal at index k: from `outward` metres outside the portal to where
    the ground is PORTAL_COVER above the crown (at least a few metres; `exact`: just `hole_in`), across the tube + margin."""
    s0 = s[k]
    crown = floor + height + PORTAL_COVER
    deep = s0 + inward * hole_in
    idx = () if exact else range(k, len(s)) if inward > 0 else range(k, -1, -1)
    for i in idx:
        if g[i] >= crown[i] and abs(s[i] - s0) >= hole_in:
            deep = s[i]
            break
        deep = s[i]
        if abs(s[i] - s0) > max(40.0, hole_in):
            break
    a, b = sorted((s0 - inward * outward, deep))
    st = np.concatenate([[a], s[(s > a) & (s < b)], [b]])
    xs = np.interp(st, s, p[:, 0])
    zs = np.interp(st, s, p[:, 1])
    # Extend straight beyond the ends of the way where needed.
    q = np.column_stack([xs, zs])
    for end, sv in ((0, a), (-1, b)):
        if sv < 0 or sv > s[-1]:
            i0, i1 = (0, 1) if sv < 0 else (-2, -1)
            dvec = p[i1] - p[i0]
            dvec /= max(float(np.linalg.norm(dvec)), 1e-9)
            q[end] = (p[0] + dvec * sv) if sv < 0 else (p[-1] + dvec * (sv - s[-1]))
    nl = left_normals(q) if len(q) >= 2 else np.array([[1.0, 0.0]])
    ring = np.vstack([q + nl * half, (q - nl * half)[::-1]])
    poly = Polygon(ring)
    if not poly.is_valid:  # a sharp bend folds the outline over itself: its outer boundary
        fixed = shapely.make_valid(poly)
        parts = [g for g in getattr(fixed, "geoms", [fixed]) if isinstance(g, Polygon) and not g.is_empty]
        if parts:
            ring = np.asarray(max(parts, key=lambda g: g.area).exterior.coords)[:-1]
    return ring


# ---------------------------------------------------------------------------------------------
# Tile split and packing


@dataclass
class Piece:
    owner: int
    pts: np.ndarray  # (n, 3) working frame x, y, z
    attrs: np.ndarray  # (n, k) per-point attributes, interpolated at cut points
    s: np.ndarray  # stations of the points along the whole polyline
    open_start: bool
    open_end: bool


def split_by_owner(pts3: np.ndarray, attrs: np.ndarray, owners, tol: float = 1e-3) -> list[Piece]:
    """Cut a polyline (working frame, (n, 3)) where its owner tile changes. The cut point lies on
    the segment (bisection to `tol`) and ends one piece and starts the next, both flagged open
    there. Parts outside the region (owner -1) are dropped (their neighbours are open)."""
    pts3 = np.asarray(pts3, float)
    attrs = np.asarray(attrs, float).reshape(len(pts3), -1)
    s = arclength(pts3[:, [0, 2]])
    own = owners(pts3)
    pieces: list[list] = [[int(own[0]), [pts3[0]], [attrs[0]], [s[0]]]]
    for i in range(len(pts3) - 1):
        a, b = pts3[i], pts3[i + 1]
        ta = 0.0
        while int(own[i + 1]) != pieces[-1][0]:
            cur = pieces[-1][0]
            lo, hi = ta, 1.0
            while (hi - lo) * float(np.linalg.norm(b - a)) > tol:
                mid = (lo + hi) / 2
                if int(owners((a + (b - a) * mid)[None])[0]) == cur:
                    lo = mid
                else:
                    hi = mid
            t = (lo + hi) / 2
            p = a + (b - a) * t
            at = attrs[i] + (attrs[i + 1] - attrs[i]) * t
            st = s[i] + (s[i + 1] - s[i]) * t
            nxt = int(owners((a + (b - a) * hi)[None])[0])
            pieces[-1][1].append(p)
            pieces[-1][2].append(at)
            pieces[-1][3].append(st)
            pieces.append([nxt, [p], [at], [st]])
            ta = hi
            if ta >= 1.0:
                break
        pieces[-1][1].append(b)
        pieces[-1][2].append(attrs[i + 1])
        pieces[-1][3].append(s[i + 1])
    out = []
    for k, (o, p, at, st) in enumerate(pieces):
        if o < 0 or len(p) < 2 or st[-1] - st[0] < 1e-6:
            continue
        out.append(Piece(o, np.array(p), np.array(at), np.array(st), k > 0, k < len(pieces) - 1))
    return out


def _wrap(a: float) -> float:
    return math.pi - (math.pi - a) % (2.0 * math.pi)  # (-pi, pi]


def wire_heading(heading: float) -> float:
    """A support heading (long axis (-sin, -cos) in x, z, as in `_footprint`) as structures.bin
    stores it: the game's long axis is (cos, -sin), +x turned towards -z (contract/structures,
    game src/structures)."""
    return _wrap(heading + math.pi / 2)


def pack(decks: list[tuple], tunnels: list[tuple], holes: list[np.ndarray]) -> bytes:
    """structures.bin for one tile.

    decks: (structure, material, carries, flags, parapet_left, parapet_right, osm_type, osm_id,
            parapet_height_left, parapet_height_right, super_height, points (n, 6), supports (m, 9)
            as kind, material, x, y_top, z, y_bottom, heading, length, width; heading as in
            `_footprint`, stored as `wire_heading`)
    tunnels: (shape, carries, flags, osm_type, osm_id, width, height, points (n, 3))
    holes: (n, 2) x, z polygons."""
    _check_limits(decks, tunnels, holes)
    out = [struct.pack("<4sIIII", MAGIC, PART_VERSION, len(decks), len(tunnels), len(holes))]
    for (structure, material, carries, flags, pl, pr, osm_type, osm_id, phl, phr, sup_h, pts, sups) in decks:
        pts = np.asarray(pts, "<f4").reshape(-1, 6)
        out.append(struct.pack("<8BIQfff", structure, material, carries, flags, pl, pr, osm_type, 0, len(pts),
                               osm_id, phl, phr, sup_h))
        out.append(pts.tobytes())
        out.append(struct.pack("<I", len(sups)))
        for kind, mat, x, y_top, z, y_bottom, heading, length, width in sups:
            out.append(struct.pack("<BBH7f", int(kind), int(mat), 0, float(x), float(y_top), float(z), float(y_bottom),
                                   wire_heading(float(heading)), float(length), float(width)))
    for (shape, carries, flags, osm_type, osm_id, width, height, pts) in tunnels:
        pts = np.asarray(pts, "<f4").reshape(-1, 3)
        out.append(struct.pack("<4BIQffI", shape, carries, flags, osm_type, len(pts), osm_id, width, height, 0))
        out.append(pts.tobytes())
    for h in holes:
        h = np.asarray(h, "<f4").reshape(-1, 2)
        out.append(struct.pack("<I", len(h)))
        out.append(h.tobytes())
    return b"".join(out)


MAX_RECORDS = 65535  # decks, tunnels, holes per tile (contract limits)
MAX_TOTAL = 1_000_000  # deck points, supports, tunnel points per tile
MAX_ITEM_POINTS = 16384  # points per deck or tunnel (contract v0.3; longer ones are split, see split_points)
MAX_DECK_SUPPORTS = 1024  # per deck (v0.3)
MAX_HOLE_VERTICES = 4096  # per hole (v0.3)
MAX_TILE_HOLE_VERTICES = 65536  # per tile (v0.3)
MAX_COORD = 50_000.0  # m from the tile origin; heights within +-10 km


def _check_limits(decks, tunnels, holes) -> None:
    """The game refuses a whole tile whose structures break the contract limits: fail the build
    instead (a bug upstream, never data to ship)."""
    if max(len(decks), len(tunnels), len(holes)) > MAX_RECORDS:
        raise ValueError(f"structures.bin: more than {MAX_RECORDS} decks, tunnels or holes in one tile")
    totals = (sum(len(d[11]) for d in decks), sum(len(d[12]) for d in decks), sum(len(t[7]) for t in tunnels),
              sum(len(h) for h in holes))
    if max(totals[:3]) > MAX_TOTAL:
        raise ValueError(f"structures.bin: more than {MAX_TOTAL} points/supports in one tile")
    if totals[3] > MAX_TILE_HOLE_VERTICES:
        raise ValueError(f"structures.bin: more than {MAX_TILE_HOLE_VERTICES} hole vertices in one tile")
    for d in decks:
        structure, material, carries, flags, pl, pr, osm_type = d[:7]
        if len(d[11]) > MAX_ITEM_POINTS or len(d[12]) > MAX_DECK_SUPPORTS:
            raise ValueError("structures.bin: deck with too many points or supports")
        if structure > TIED_ARCH or material > WOOD or carries > MIXED or flags & ~7 or max(pl, pr) > P_WOOD \
                or osm_type > OSM_RELATION:
            raise ValueError("structures.bin: deck enum out of range")
        if any(int(u[0]) > PYLON or int(u[1]) > WOOD for u in d[12]):
            raise ValueError("structures.bin: support enum out of range")
    for t in tunnels:
        shape, carries, flags, osm_type = t[:4]
        if len(t[7]) > MAX_ITEM_POINTS:
            raise ValueError("structures.bin: tunnel with too many points")
        if shape > PIPE or carries > WATER or flags & ~15 or osm_type > OSM_RELATION or (shape == PIPE) != (carries == WATER):
            raise ValueError("structures.bin: tunnel enum out of range (pipe <=> water)")
    if any(len(h) > MAX_HOLE_VERTICES for h in holes):
        raise ValueError(f"structures.bin: a hole with more than {MAX_HOLE_VERTICES} vertices")
    arrays = [np.asarray(d[11], float) for d in decks] + [np.asarray(d[12], float).reshape(-1, 9) for d in decks] + \
        [np.asarray(t[7], float) for t in tunnels] + [np.asarray(h, float) for h in holes]
    arrays += [np.array([d[8], d[9], d[10]], float) for d in decks] + [np.array([t[5], t[6]], float) for t in tunnels]
    for a in arrays:
        if a.size and not np.isfinite(a).all():
            raise ValueError("structures.bin: non-finite value")
    for d in decks:
        p = np.asarray(d[11], float).reshape(-1, 6)
        if (np.abs(p[:, [0, 2]]) > MAX_COORD).any() or (np.abs(p[:, 1]) > 10_000).any():
            raise ValueError("structures.bin: deck point out of range")
        if (p[:, 3:5] <= 0).any() or (p[:, 3:5] > 100).any() or (p[:, 5] < 0.2).any() or (p[:, 5] > 30).any():
            raise ValueError("structures.bin: deck width/depth out of range")
        if len(p) < 2:
            raise ValueError("structures.bin: a deck needs at least two points")
    for t in tunnels:
        p = np.asarray(t[7], float).reshape(-1, 3)
        lo_w, lo_h = (0.3, 0.3) if t[1] == WATER else (3.0, 2.5)
        if len(p) < 2 or not (lo_w <= t[5] <= 60.0 and lo_h <= t[6] <= 15.0):
            raise ValueError("structures.bin: tunnel out of range")
        if (np.abs(p[:, [0, 2]]) > MAX_COORD).any() or (np.abs(p[:, 1]) > 10_000).any():
            raise ValueError("structures.bin: tunnel point out of range")
    for h in holes:
        if len(h) < 3 or (np.abs(np.asarray(h, float)) > MAX_COORD).any():
            raise ValueError("structures.bin: hole out of range")


def unpack(raw: bytes) -> dict:
    """Inverse of `pack` (for tests and tools): {'decks': [...], 'tunnels': [...], 'holes': [...]}."""
    magic, version, nd, nt, nh = struct.unpack_from("<4sIIII", raw, 0)
    if magic != MAGIC or version != PART_VERSION:
        raise ValueError("not an OBST v1 part")
    o = 20
    decks, tunnels, holes = [], [], []
    for _ in range(nd):
        (structure, material, carries, flags, pl, pr, osm_type, _r, n, osm_id, phl, phr,
         sup_h) = struct.unpack_from("<8BIQfff", raw, o)
        o += 32
        pts = np.frombuffer(raw, "<f4", n * 6, o).reshape(n, 6)
        o += n * 24
        (m,) = struct.unpack_from("<I", raw, o)
        o += 4
        sups = []
        for _ in range(m):
            kind, mat, _res, x, y_top, z, y_bottom, heading, length, width = struct.unpack_from("<BBH7f", raw, o)
            o += 32
            sups.append((kind, mat, x, y_top, z, y_bottom, _wrap(heading - math.pi / 2), length, width))
        decks.append({"structure": structure, "material": material, "carries": carries, "flags": flags,
                      "parapet_left": pl, "parapet_right": pr, "osm_type": osm_type, "osm_id": osm_id,
                      "parapet_height_left": phl, "parapet_height_right": phr, "super_height": sup_h,
                      "points": pts, "supports": sups})
    for _ in range(nt):
        shape, carries, flags, osm_type, n, osm_id, width, height, _r = struct.unpack_from("<4BIQffI", raw, o)
        o += 28
        pts = np.frombuffer(raw, "<f4", n * 3, o).reshape(n, 3)
        o += n * 12
        tunnels.append({"shape": shape, "carries": carries, "flags": flags, "osm_type": osm_type,
                        "osm_id": osm_id, "width": width, "height": height, "points": pts})
    for _ in range(nh):
        (n,) = struct.unpack_from("<I", raw, o)
        o += 4
        holes.append(np.frombuffer(raw, "<f4", n * 2, o).reshape(n, 2))
        o += n * 8
    if o != len(raw):
        raise ValueError(f"structures.bin has {len(raw) - o} trailing bytes")
    return {"decks": decks, "tunnels": tunnels, "holes": holes}


# ---------------------------------------------------------------------------------------------
# Terrain


def carve(terrain, decks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]) -> None:
    """Structures carve pass for bridges: ground higher than `below` under the deck top is cut
    down to it (Deck.carve_below: the underside plus a margin in the spans); ground lower than
    that stays as it is.

    decks: (points (n, 2), top y, w_left, w_right, below) in the tile frame."""
    h = terrain.h
    sp = terrain.spacing
    for pts, ys, wl, wr, below in decks:
        nl = left_normals(pts) if len(pts) >= 2 else np.zeros_like(pts)
        for k in range(len(pts)):
            x, z = pts[k]
            reach = max(wl[k], wr[k]) + sp
            c0 = max(int(np.floor((x - reach - terrain.min_x) / sp)), 0)
            c1 = min(int(np.ceil((x + reach - terrain.min_x) / sp)), h.shape[1] - 1)
            r0 = max(int(np.floor((z - reach - terrain.min_z) / sp)), 0)
            r1 = min(int(np.ceil((z + reach - terrain.min_z) / sp)), h.shape[0] - 1)
            if c0 > c1 or r0 > r1:
                continue
            cc, rr = np.meshgrid(np.arange(c0, c1 + 1), np.arange(r0, r1 + 1))
            dx = terrain.min_x + cc * sp - x
            dz = terrain.min_z + rr * sp - z
            lat = dx * nl[k, 0] + dz * nl[k, 1]  # left positive
            along = dx * -nl[k, 1] + dz * nl[k, 0]  # forward positive
            # Each point carves its own stretch of the deck (half way to its neighbours + half a
            # sample), never beyond the deck's ends.
            back = 0.5 * sp + (0.5 * float(np.linalg.norm(pts[k] - pts[k - 1])) if k > 0 else 0.0)
            ahead = 0.5 * sp + (0.5 * float(np.linalg.norm(pts[k + 1] - pts[k])) if k < len(pts) - 1 else 0.0)
            seg = (lat <= wl[k] + sp) & (lat >= -wr[k] - sp) & (along >= -back) & (along <= ahead)
            limit = ys[k] - below[k]
            sub = h[rr[seg], cc[seg]]
            h[rr[seg], cc[seg]] = np.minimum(sub, limit).astype(h.dtype)


def fill(terrain, tubes: Sequence[tuple],
         protect: np.ndarray | None = None, water: np.ndarray | None = None, lanes: np.ndarray | None = None) -> None:
    """Cover fill for tubes (structures pass, after the cuttings): ground over a tube lower than
    FILL_COVER above its crown is raised to that over the tube and its walls, and to the roof top
    one sample further out, so no terrain triangle dips into the tube and a cut-and-cover tunnel
    or a covered road at ground level carries the ground (park, grass) on its roof. Ground that is
    already higher stays; so do `protect`ed samples (roads, rails, water) above the crown (a street
    crossing over a shallow tunnel). `water` samples (beds carved by the water pass) are raised
    only to the roof top: a river over a shallow tunnel keeps its bed above the roof.

    At a portal the fill starts a sample and a half inside, so the ground in front of the portal
    (under the approach road) keeps its level; the portal hole (PORTAL_HOLE_IN) covers the slope.

    tubes: (points (n, 2) <= DECK_STEP apart, floor y (n,), clear half width, clear height,
    portal at the start, portal at the end[, cover]) in the tile frame. With less cover than FILL_COVER (a short
    tunnel that spans a path) the ground also falls off gently beside the tube (SPAN_SLOPE), so the path gets over;
    not on `protect`ed samples and `lanes` (the open cuttings of other tunnels) there, whatever their height."""
    h = terrain.h
    sp = terrain.spacing
    for pts, ys, half, height, portal_start, portal_end, *more in tubes:
        if len(pts) < 2:
            continue
        nl = left_normals(pts)
        sta = arclength(pts)
        wall = half + TUBE_SHELL
        cover = more[0] if more else FILL_COVER
        thin = cover < FILL_COVER
        inset = (THIN_INSET if thin else 1.5) * sp
        reach = wall + (SPAN_REACH if thin else sp)
        for k in range(len(pts)):
            x, z = pts[k]
            c0 = max(int(np.floor((x - reach - terrain.min_x) / sp)), 0)
            c1 = min(int(np.ceil((x + reach - terrain.min_x) / sp)), h.shape[1] - 1)
            r0 = max(int(np.floor((z - reach - terrain.min_z) / sp)), 0)
            r1 = min(int(np.ceil((z + reach - terrain.min_z) / sp)), h.shape[0] - 1)
            if c0 > c1 or r0 > r1:
                continue
            cc, rr = np.meshgrid(np.arange(c0, c1 + 1), np.arange(r0, r1 + 1))
            dx = terrain.min_x + cc * sp - x
            dz = terrain.min_z + rr * sp - z
            lat = np.abs(dx * nl[k, 0] + dz * nl[k, 1])
            along = dx * -nl[k, 1] + dz * nl[k, 0]
            back = 0.5 * sp + (0.5 * float(np.linalg.norm(pts[k] - pts[k - 1])) if k > 0 else 0.0)
            ahead = 0.5 * sp + (0.5 * float(np.linalg.norm(pts[k + 1] - pts[k])) if k < len(pts) - 1 else 0.0)
            seg = (lat <= reach) & (along >= -back) & (along <= ahead)
            if portal_start:
                seg &= sta[k] + along >= inset
            if portal_end:
                seg &= sta[k] + along <= sta[-1] - inset
            crown = ys[k] + height
            target = np.where(lat[seg] <= wall, crown + cover, crown + TUBE_SHELL)
            if thin:
                target = crown + cover - np.maximum(lat[seg] - wall - sp, 0.0) * SPAN_SLOPE
            sub = h[rr[seg], cc[seg]]
            beside = thin & (lat[seg] > wall + sp)
            keep = np.zeros(len(sub), bool)
            if protect is not None:
                keep |= protect[rr[seg], cc[seg]] & ((sub >= crown) | beside)
            if water is not None:  # a water bed only up to the roof top (never inside the roof slab)
                wet = water[rr[seg], cc[seg]]
                target = np.where(wet, np.minimum(target, crown + TUBE_SHELL), target)
                keep &= ~wet | beside
            if lanes is not None:
                keep |= lanes[rr[seg], cc[seg]] & beside
            raise_ = (sub < target) & ~keep
            h[rr[seg], cc[seg]] = np.where(raise_, target, sub).astype(h.dtype)


# ---------------------------------------------------------------------------------------------
# OSM input besides the roads, and profiles of ways outside the road network


@dataclass
class RawWay:
    osm_id: int
    nodes: list[int]
    xz: np.ndarray  # (n, 2) working frame
    tags: dict
    carries: int
    half: float
    layer: int
    bridge: bool
    tunnel: str | None
    raised: bool = False  # path: separately mapped sidewalk (kerb height)


@dataclass
class OsmExtras:
    rails: list[RawWay] = field(default_factory=list)  # every railway line (ground and structures)
    waterways: list[RawWay] = field(default_factory=list)  # waterway lines (ground and culverts)
    outlines: list[Outline] = field(default_factory=list)  # man_made=bridge areas (closed ways)
    piers: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # bridge:support=pier nodes (x, z)
    daylight: set[int] = field(default_factory=set)  # OSM nodes of tracks at the surface (also outside the box)


RAIL_HALF = 2.25  # m, half width of a single-track bed on a structure


def rail_half(tags) -> float:
    """Half width of a rail structure: one bed, plus the track spacing per extra track
    (tracks=N ways are laid as N parallel tracks by rail.py)."""
    from .rail import TRACK_SPACING, track_tags  # here, not at the top: rail imports this module
    tt = track_tags(tags)
    if tt is None or tt.tracks <= 1:
        return RAIL_HALF
    return RAIL_HALF + (tt.tracks - 1) * TRACK_SPACING[tt.kind] / 2


def scan_osm(pbf: str, to_w, region_box) -> OsmExtras:
    """Railway lines, waterway lines and bridge outlines inside the region box."""
    import osmium

    out = OsmExtras()
    piers = []
    for w in osmium.FileProcessor(pbf, osmium.osm.NODE | osmium.osm.WAY).with_locations():
        if not w.is_way():
            if w.tags.get("bridge:support") == "pier" and w.location.valid():
                x, z = to_w(np.array([w.location.lon]), np.array([w.location.lat]))
                if region_box.contains(shapely.Point(float(x[0]), float(z[0]))):
                    piers.append((float(x[0]), float(z[0])))
            continue
        tags = w.tags
        rw, ww, mm = tags.get("railway"), tags.get("waterway"), tags.get("man_made")
        if rw not in RAILWAYS and ww not in WATERWAY_WIDTH and mm != "bridge":
            continue
        nodes = [(n.ref, n.lon, n.lat) for n in w.nodes if n.location.valid()]
        if len(nodes) < 2:
            continue
        ids, lo, la = zip(*nodes)
        x, z = to_w(np.array(lo), np.array(la))
        xz = np.column_stack([x, z])
        if mm == "bridge":
            if len(nodes) >= 4 and ids[0] == ids[-1]:
                poly = Polygon(xz)
                if poly.is_valid and poly.area > 1.0 and poly.intersects(region_box):
                    out.outlines.append(Outline(w.id, poly, dict(tags)))
            continue
        tk = tunnel_kind(tags)
        if rw in RAILWAYS and (tk is None or tags.get("tunnel") in ("building_passage", "passage")):
            # (before the box test: a portal at the region's edge meets a track outside it)
            out.daylight.update(ids)
        if not LineString(xz).intersects(region_box):
            continue
        br = is_bridge(tags)
        t = dict(tags)
        if rw in RAILWAYS:
            if tags.get("tunnel") in ("building_passage", "passage"):
                tk = None
            out.rails.append(RawWay(w.id, list(ids), xz, t, RAIL, rail_half(tags),
                                    layer_of(tags, 1 if br else (-1 if tk else 0)), br, "tunnel" if tk else None))
        else:
            out.waterways.append(RawWay(w.id, list(ids), xz, t, WATER, waterway_width(tags) / 2,
                                        layer_of(tags, -1 if tk else 0), False, "culvert" if tk else None))
    out.outlines.sort(key=lambda o: o.osm_id)
    out.piers = np.array(sorted(piers), float).reshape(-1, 2)
    return out


def _raw_chains(ways: list[RawWay]) -> list[list[tuple[RawWay, bool]]]:
    proxy = [StructureWay(w.osm_id, w.carries, w.nodes, w.xz, np.zeros(len(w.xz)), w.half, w.layer, w.tags,
                          w.bridge, w.tunnel) for w in ways]
    back = {id(p): w for p, w in zip(proxy, ways)}
    return [[(back[id(p)], r) for p, r in ch] for ch in _chains(proxy)]


def rail_bridges(rails: list[RawWay]) -> list[tuple[np.ndarray, float, int, np.ndarray]]:
    """(points, half width, layer, abutments (n, 2)) of every railway bridge, bridge ways end to end
    as one. The abutments are those of all bridges joined to it (at switches): an end where another
    bridge way goes on lies over the opening, not on the embankment, unless track on the ground
    begins there too (a switch right at the abutment)."""
    bridges = [w for w in rails if w.bridge]
    land = {n for w in rails if not w.bridge for n in w.nodes}
    touch: dict[int, int] = {}
    for w in bridges:
        for n in set(w.nodes):
            touch[n] = touch.get(n, 0) + 1
    group = {n: n for n in touch}

    def root(n):
        while group[n] != n:
            group[n] = group[group[n]]
            n = group[n]
        return n
    free: dict[int, np.ndarray] = {}
    for w in bridges:
        for n in w.nodes[1:]:
            group[root(n)] = root(w.nodes[0])
        free.update({w.nodes[e]: w.xz[e] for e in (0, -1)
                     if touch[w.nodes[e]] == 1 or w.nodes[e] in land})
    abutments: dict[int, list[np.ndarray]] = {}
    for n in sorted(free):
        abutments.setdefault(root(n), []).append(free[n])
    out = []
    for ch in _raw_chains(bridges):
        parts = [w.xz[::-1] if rev else w.xz for w, rev in ch]
        pts = np.vstack([parts[0], *(p[1:] for p in parts[1:])])
        ends = abutments.get(root(ch[0][0].nodes[0]), [pts[0], pts[-1]])
        out.append((pts, max(w.half for w, _ in ch), max(w.layer for w, _ in ch), np.array(ends, float)))
    return out


def _chain_nodes(ch) -> tuple[int, int]:
    (wa, ra), (wb, rb) = ch[0], ch[-1]
    return (wa.nodes[-1] if ra else wa.nodes[0]), (wb.nodes[0] if rb else wb.nodes[-1])


def _buried_levels(chains, ground, lift, end_level, daylight) -> dict[int, dict[int, float]]:
    """Levels of the tunnel chain ends that are no portal, per chain (id(chain) -> {end node:
    level}). An end is a portal where no other tunnel way continues and (with `daylight`) a way at
    the surface joins it. The others are solved per tunnel system like road tunnel networks: the
    smooth (harmonic) interpolation between the system's portals over its chains (straight by
    length), lowered to stay under the ground (clear height + PROFILE_COVER at the node) and never
    lower than the grade allows from the portals. A system without a portal (all underground)
    lies at that cover everywhere."""
    import heapq

    import scipy.sparse as sparse
    from scipy.sparse.linalg import spsolve

    count: dict[int, int] = {}
    for ch in chains:
        for w, _ in ch:
            for n in w.nodes:
                count[n] = count.get(n, 0) + 1
    ends = []
    for ch in chains:
        a, b = _chain_nodes(ch)
        xa = ch[0][0].xz[-1] if ch[0][1] else ch[0][0].xz[0]
        xb = ch[-1][0].xz[0] if ch[-1][1] else ch[-1][0].xz[-1]
        length = float(sum(arclength(w.xz)[-1] for w, _ in ch))
        ends.append((ch, a, b, np.asarray(xa, float), np.asarray(xb, float), max(length, 1e-3)))

    def is_portal(n):
        return count.get(n, 0) <= 1 and (daylight is None or n in daylight)
    anchor: dict[int, float] = {}
    pos: dict[int, np.ndarray] = {}
    lowest: dict[int, float] = {}  # node -> ceiling: ground - clear height - cover (lowest of its chains)
    grade_of: dict[int, float] = {}
    for ch, a, b, xa, xb, _ in ends:
        w0 = ch[0][0]
        rail = w0.carries == RAIL
        need = (tube_height(w0.tags, RAIL) - TRACK_HEIGHT if rail else TUBE_HEIGHT.get(w0.carries, TUBE_HEIGHT[PATH])) \
            + PROFILE_COVER
        for n, x, w in ((a, xa, ch[0][0]), (b, xb, ch[-1][0])):
            pos[n] = x
            g = float(ground(x[0], x[1]))
            lowest[n] = min(lowest.get(n, np.inf), g - need)
            grade_of[n] = min(grade_of.get(n, np.inf), tunnel_grade(w0.tags, w0.carries))
            if is_portal(n):
                e = end_level(w, x) if end_level is not None else None
                anchor[n] = g + lift(w0) if e is None else float(e)
    free = sorted({n for _, a, b, *_ in ends for n in (a, b) if n not in anchor})
    if not free:
        return {}
    idx = {n: k for k, n in enumerate(free)}
    rows, cols, vals = [], [], []
    rhs = np.zeros(len(free))
    adj: dict[int, list[tuple[int, float]]] = {}
    for _, a, b, _, _, length in ends:
        if a == b:
            continue
        adj.setdefault(a, []).append((b, length))
        adj.setdefault(b, []).append((a, length))
        for u, v in ((a, b), (b, a)):
            if u not in idx:
                continue
            rows.append(idx[u])
            cols.append(idx[u])
            vals.append(1.0 / length)
            if v in idx:
                rows.append(idx[u])
                cols.append(idx[v])
                vals.append(-1.0 / length)
            else:
                rhs[idx[u]] += anchor[v] / length
    # A system without a portal: every node pinned weakly to its ceiling (no singular matrix).
    reached = set(anchor)
    stack = list(anchor)
    while stack:
        u = stack.pop()
        for v, _ in adj.get(u, []):
            if v not in reached:
                reached.add(v)
                stack.append(v)
    for n in free:
        k = idx[n]
        if n not in reached or not adj.get(n):
            rows.append(k)
            cols.append(k)
            vals.append(1.0)
            rhs[k] += lowest[n]
    y = spsolve(sparse.csr_matrix((vals, (rows, cols)), shape=(len(free), len(free))), rhs)
    y = np.atleast_1d(y)
    level = {n: min(float(y[idx[n]]), lowest[n]) for n in free}
    # Never lower than the grade allows from the portals (the chain profile keeps the grade).
    low: dict[int, float] = dict(anchor)
    heap = [(-v, n) for n, v in anchor.items()]
    heapq.heapify(heap)
    while heap:
        v, u = heapq.heappop(heap)
        if -v < low.get(u, -np.inf) - 1e-9:
            continue
        for n, d in adj.get(u, []):
            if n in idx and -v - grade_of[n] * d > low.get(n, -np.inf) + 1e-9:
                low[n] = -v - grade_of[n] * d
                heapq.heappush(heap, (-low[n], n))
    level = {n: max(v, low.get(n, -np.inf)) for n, v in level.items()}
    out: dict[int, dict[int, float]] = {}
    for ch, a, b, *_ in ends:
        mine = {n: level[n] for n in (a, b) if n in level}
        if mine:
            out[id(ch)] = mine
    return out


def _bridge_levels(chains, end_level, track_ends: set[int]) -> dict[int, dict[int, float]]:
    """Track levels along the rail bridge chains that meet others or ground track on their way, per chain
    (id(chain) -> {node: level}, both ends included).

    A bridge may begin at a switch on another bridge: what lies below that node is no measure for it.
    Ends where no other bridge goes on and nodes where ground track begins (`track_ends`) have the
    level of the arriving track (`end_level`); the switches between them get the smooth (harmonic)
    interpolation over the joined bridges: straight along a single one."""
    at: dict[int, list[int]] = {}  # node -> chains through it
    lines = []
    for k, ch in enumerate(chains):
        nodes, pts = [], []
        for w, rev in ch:
            skip = 1 if nodes else 0
            nodes += (w.nodes[::-1] if rev else w.nodes)[skip:]
            pts.append((w.xz[::-1] if rev else w.xz)[skip:])
        lines.append((nodes, np.vstack(pts)))
        for n in set(nodes):
            at.setdefault(n, []).append(k)
    level: dict[int, float] = {}
    links: dict[int, list[tuple[int, float]]] = {}  # switch -> its neighbours and the distances
    stops = []
    for ch, (nodes, p) in zip(chains, lines):
        s = arclength(p)
        stop = [i for i, n in enumerate(nodes) if i in (0, len(nodes) - 1) or n in track_ends or len(at[n]) > 1]
        stops.append([nodes[i] for i in stop])
        for i in stop:
            n = nodes[i]
            if n in track_ends or len(at[n]) == 1:
                own = ch[0][0] if i == 0 else ch[-1][0]
                e = end_level(own, p[i])
                if e is not None:
                    level[n] = float(e)
        for i, j in zip(stop, stop[1:]):
            d = max(float(s[j] - s[i]), 1e-3)
            links.setdefault(nodes[i], []).append((nodes[j], d))
            links.setdefault(nodes[j], []).append((nodes[i], d))
    reached, stack = set(level), list(level)
    while stack:
        for n, _ in links.get(stack.pop(), []):
            if n not in reached:
                reached.add(n)
                stack.append(n)
    free = sorted(n for n in reached if n not in level)
    if free:
        at_row = {n: i for i, n in enumerate(free)}
        a, b = np.zeros((len(free), len(free))), np.zeros(len(free))
        for n, i in at_row.items():
            for m, d in links[n]:
                a[i, i] += 1.0 / d
                if m in at_row:
                    a[i, at_row[m]] -= 1.0 / d
                else:
                    b[i] += level[m] / d
        level.update(zip(free, np.linalg.solve(a, b).tolist()))
    return {id(ch): {n: level[n] for n in stop} for ch, stop in zip(chains, stops)
            if all(n in level for n in stop) and (len(stop) > 2 or any(len(at[n]) > 1 for n in stop))}


def standalone(ways: list[RawWay], ground, lift: Callable[[RawWay], float], clearance: Clearance | None,
               end_level: Callable[[RawWay, np.ndarray], float | None] | None = None,
               daylight: set[int] | None = None, track_ends: set[int] | None = None) -> list[StructureWay]:
    """Profiles of bridge/tunnel ways outside the road network (paths, rail, culverts): ways
    chained end to end, then

    - rail: straight between the track levels at the chain ends (ground + TRACK_HEIGHT); bridges joined
      at switches meet there (`_bridge_levels`, with `track_ends`: OSM nodes where ground track ends),
    - culverts: straight between the ground (stream bed) at the ends,
    - path bridges: vertical curve clearing what passes underneath,
    - path tunnels: straight, lowered to stay covered.

    The ends stand on the ground (`ground(x, z)` + `lift(way)`), unless `end_level(way, end
    point)` gives the level there (rail: the height of the approaching track). A tunnel chain end
    that is no portal stays underground (`_buried_levels`): where tunnel ways meet (a junction
    under a station) and, with `daylight` (OSM nodes of the ways at the surface), an end that
    meets none of them (an underground track end, a passage into a basement). Bridges are added
    to `clearance` layer by layer. Returns one StructureWay per chain (dense points)."""
    out: list[StructureWay] = []
    chains = []
    for group in ([w for w in ways if w.bridge], [w for w in ways if w.tunnel and not w.bridge]):
        chains += _raw_chains(group)
    chains.sort(key=lambda ch: (max(w.layer for w, _ in ch), ch[0][0].osm_id))
    buried = _buried_levels([ch for ch in chains if ch[0][0].tunnel and not ch[0][0].bridge and
                             ch[0][0].carries != WATER], ground, lift, end_level, daylight)
    joined = {}
    if end_level is not None and track_ends is not None:
        joined = _bridge_levels([ch for ch in chains if ch[0][0].bridge and ch[0][0].carries == RAIL], end_level, track_ends)
    for ch in chains:
        w0 = ch[0][0]
        pts, nodes = [], []
        for k, (w, rev) in enumerate(ch):
            p, n = (w.xz[::-1], w.nodes[::-1]) if rev else (w.xz, w.nodes)
            pts.append(p if k == 0 else p[1:])
            nodes.extend(n if k == 0 else n[1:])
        p = densify(np.vstack(pts), DECK_STEP)
        if len(p) < 2 or arclength(p)[-1] <= 0:
            continue
        s = arclength(p)
        y0 = float(ground(p[0, 0], p[0, 1])) + lift(w0)
        y1 = float(ground(p[-1, 0], p[-1, 1])) + lift(w0)
        if end_level is not None:
            e0, e1 = end_level(ch[0][0], p[0]), end_level(ch[-1][0], p[-1])
            y0 = y0 if e0 is None else float(e0)
            y1 = y1 if e1 is None else float(e1)
        under = buried.get(id(ch), {})
        y0, y1 = under.get(nodes[0], y0), under.get(nodes[-1], y1)
        half = max(w.half for w, _ in ch)
        layer = max(w.layer for w, _ in ch)
        if w0.carries == WATER:
            y = culvert_bed(p, ground, max(min(half * 2, 6.0), 0.3))
        elif w0.carries == RAIL and w0.tunnel:
            # Formation under the ground (coordinator rule 13:30, constants 14:15), judged on the
            # ground at the track centre like RAIL's tunnel_profile; track = formation + TRACK_HEIGHT.
            g = ground(p[:, 0], p[:, 1])
            floor = tunnel_profile(s, y0 - TRACK_HEIGHT, y1 - TRACK_HEIGHT,
                                   g - tube_height(w0.tags, RAIL) - PROFILE_COVER, tunnel_grade(w0.tags, RAIL))
            y = floor + TRACK_HEIGHT
        elif w0.carries == RAIL:
            y = straight_level(p, y0, y1)
            if id(ch) in joined:
                at = {n: x for w, _ in ch for n, x in zip(w.nodes, w.xz)}
                on = [(int(np.argmin(np.linalg.norm(p - at[n], axis=1))), v) for n, v in joined[id(ch)].items()]
                y = np.interp(s, [s[i] for i, _ in on], [v for _, v in on])
        elif w0.bridge:
            req = hard = None
            if clearance is not None:
                depth = deck_depth(BEAM, PATH, float(s[-1]), s)
                req = clearance.required(p, half, layer, nodes) + depth
                # Roads and railways below are cleared in full: stairs or steep ramps at the ends,
                # and where even they cannot reach it the deck end stands raised on its abutment
                # (the stairs or lift beside it are not part of the bridge way).
                hard = clearance.required(p, half, layer, nodes, ramps_only=True) + depth
                if np.isfinite(hard).any():
                    ok = np.isfinite(hard)
                    y0 = max(y0, float(np.max(hard[ok] - STAIR_GRADE * s[ok])))
                    y1 = max(y1, float(np.max(hard[ok] - STAIR_GRADE * (s[-1] - s[ok]))))
            y = deck_profile(s, y0, y1, req, MAX_GRADE[PATH], hard=hard)
        else:
            nl = left_normals(p)
            g = np.minimum.reduce([ground(q[:, 0], q[:, 1]) for q in (p, p + nl * (half + 0.5), p - nl * (half + 0.5))])
            y = tunnel_profile(s, y0, y1, g - TUBE_HEIGHT[PATH] - PROFILE_COVER, TUNNEL_GRADE[PATH])
        sw = StructureWay(w0.osm_id, w0.carries, nodes, p, y, half, layer, w0.tags, w0.bridge, w0.tunnel,
                          way_ids=[w.osm_id for w, _ in ch], buried=frozenset(under))
        out.append(sw)
        if w0.bridge and clearance is not None:
            kind = "rail" if w0.carries == RAIL else "path"
            clearance.add(p, y, half, CLEARANCE[kind], layer, nodes, ramp=kind == "rail")
    return out


def navigable(tags) -> bool:
    return bool(tags.get("CEMT")) or tags.get("boat") == "yes" or tags.get("ship") == "yes"


def own_rail_structures(rails: list[RawWay], road_structures: list[tuple[np.ndarray, float]]) -> list[RawWay]:
    """Rail bridge/tunnel ways that are structures of their own: trams running on a road bridge
    or through a road tunnel (at least 60 % of their length within the road's width) ride on the
    road's deck and are left to the road (cross-pair rule: tram on a road bridge = road deck)."""
    roads = [LineString(xz).buffer(half + 1.0) for xz, half in road_structures if len(xz) >= 2]
    area = shapely.union_all(roads) if roads else None
    out = []
    for w in rails:
        if not (w.bridge or w.tunnel):
            continue
        if w.tags.get("railway") == "tram" and area is not None:
            ls = LineString(w.xz)
            if ls.length > 0 and ls.intersection(area).length >= 0.6 * ls.length:
                continue
        out.append(w)
    return out


def culvert_bed(p: np.ndarray, ground, diameter: float) -> np.ndarray:
    """Stream bed through a culvert: at each end the lowest ground within 12 m (the open channel, not
    the embankment the OSM end may lie on), straight in between, and never higher than the
    ground above minus the pipe diameter minus 0.5 m (the road or embankment over it)."""
    ends = []
    for q in (p[0], p[-1]):
        ang = np.linspace(0.0, 2 * np.pi, 12, endpoint=False)
        ring = np.vstack([q] + [q + r * np.column_stack([np.cos(ang), np.sin(ang)]) for r in (4.0, 8.0, 12.0)])
        ends.append(float(np.min(ground(ring[:, 0], ring[:, 1]))))
    y = straight_level(p, ends[0], ends[1])
    return np.minimum(y, ground(p[:, 0], p[:, 1]) - diameter - 0.5)


LIGHT_RAILWAYS = ("tram", "light_rail", "funicular")


def tube_height(tags, carries: int) -> float:
    """Clear height of a tube above the road / formation."""
    if carries == RAIL and tags.get("railway") in LIGHT_RAILWAYS:
        return TRAM_TUBE_HEIGHT
    return TUBE_HEIGHT.get(carries, TUBE_HEIGHT[ROAD])


def tunnel_grade(tags, carries: int) -> float:
    """Steepest grade of a tunnel profile: road 7 %, path 8 %, tram/light rail 6 %, rail 2.5 %."""
    if carries == RAIL:
        return 0.06 if tags.get("railway") in LIGHT_RAILWAYS else 0.025
    return TUNNEL_GRADE.get(carries, TUNNEL_GRADE[ROAD])


def structure_profiles(ways: list[StructureWay]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """OSM way id -> (points (n, 2), level (n,)) of every bridge/tunnel way outside the road
    network, working frame. Rail: the TRACK level (formation + TRACK_HEIGHT), which RAIL lays
    its track at on bridges and in tunnels (cross-pair rule). A chain of ways shares one profile;
    each way id maps to it."""
    out = {}
    for w in ways:
        for wid in (w.way_ids or [w.osm_id]):
            out[wid] = (w.pts, w.y)
    return out


def split_points(n: int, limit: int = MAX_ITEM_POINTS) -> list[tuple[int, int]]:
    """Index ranges [a, b] (inclusive) splitting n points into pieces of at most `limit` points;
    consecutive pieces share their cut point (it ends one and starts the next, both OPEN there)."""
    if n <= limit:
        return [(0, n - 1)]
    out, a = [], 0
    while a < n - 1:
        b = min(a + limit - 1, n - 1)
        out.append((a, b))
        a = b
    return out
