"""Railway and tram tracks, switches, level crossings and overhead lines (part rail.bin).

The importer decides everything once for the whole region in the working frame:
1. OSM railway ways (rail, light_rail, tram, narrow_gauge, subway, funicular; never disused or
   abandoned ones) are densified to <= 2 m. A way with tracks=N becomes N parallel tracks.
2. Every point is classified: on a road carriageway (bed 1, "embedded": trams in streets and
   level crossings; the rail top is flush with the road mesh), on a bridge or in a tunnel
   (bed 4, the structure carries it), else on its own bed (0 ballast, 2 grass, 3 paved).
3. Heights: embedded points take the road surface; ground points follow the terrain, smoothed
   over the track graph (ways sharing an OSM node stay continuous); bridges and tunnels run
   straight between the ground-track heights at their ends (`structure_heights`).
4. Ballast beds are carved into the terrain (`carve`), after roads, never on road surfaces.
5. Overhead line supports are generated along electrified tracks (spans shortened in curves,
   poles clear of other tracks, roads and buildings; wall anchors for trams between houses),
   and the contact wire runs from support to support.

Each tile gets the tracks cut at its edges (the cut point is in both tiles), the switches,
level crossings and supports it owns by position, and the wire spans starting at its supports.
Binary layout: contract rail v0.1 (omniabus docs/formats/tile-v0.md, section rail.bin).
"""

from __future__ import annotations

import math
import struct
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import osmium
import shapely
from scipy import sparse
from shapely.geometry import LineString

from . import structures

PART_VERSION = 1
MAX_RAW_SIZE = 32 * 1024 * 1024  # bytes; the game skips bigger rail parts (contract rail)
MAGIC = b"OBRL"

KINDS = {"rail": 0, "light_rail": 1, "tram": 2, "narrow_gauge": 3, "subway": 4, "funicular": 5}
RAIL, LIGHT_RAIL, TRAM, NARROW_GAUGE, SUBWAY, FUNICULAR = range(6)
BALLAST, EMBEDDED, GRASS, PAVED, DECK = range(5)
F_ELECTRIFIED, F_TUNNEL, F_BRIDGE, F_SERVICE, F_WOOD = 1, 2, 4, 8, 16
SERVICES = {"yard", "siding", "spur", "crossover"}
PAVED_SURFACES = {"paved", "asphalt", "concrete", "concrete:plates", "sett", "paving_stones", "cobblestone",
                  "unhewn_cobblestone"}
GRASS_SURFACES = {"grass", "grass_paver"}
DEFAULT_GAUGE = 1435
MIN_GAUGE, MAX_GAUGE = 300, 2000

DENSIFY = 2.0  # m between track points
MAX_BLEND = 12.0  # m, longest slope of a carved bed (tile_build widens its search by this)
SMOOTH_ITERATIONS = 100  # Laplacian steps over the track graph (~20 m smoothing at 2 m spacing)
LIFT = {BALLAST: 0.35, GRASS: 0.05, PAVED: 0.05}  # m, rail top above the bare-earth model
FORMATION_DEPTH = 0.65  # m, ballast formation below the rail top (contract)
MOUTH_APPROACH = (2.0, 4.0, 6.0)  # m before a tunnel mouth where the ground tells how high the track arrives
# The same before a bridge: the end slope of an embankment is much wider than a wall (up to 30 m in Linz).
ABUTMENT_APPROACH = (2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 20.0, 25.0, 30.0)
FLAT_BED_DEPTH = 0.05  # m, ground below the rail top on grass/paved beds
TRACK_SPACING = {RAIL: 4.0, LIGHT_RAIL: 3.2, TRAM: 3.0, NARROW_GAUGE: 3.0, SUBWAY: 3.6, FUNICULAR: 3.0}
EMBED_TOLERANCE = 1.0  # m beyond the carriageway edge that still counts as in the road (mapping offsets)
STREET_MARGIN = 2.5  # m beyond a road's sidewalks: a tram there runs in the street (paved, not ballast)
PATH_MARGIN = 1.0  # m beyond a footway/pedestrian street: a tram on it is paved
GROUND_ROAD_TOLERANCE = 1.5  # m, a ground track only rides on road surfaces this close to the terrain
BRIDGE_ROAD_CLEARANCE = 1.5  # m, a bridge track only rides on road decks this high above the terrain

# Overhead line (contract rail: supports + wires).
CATENARY, TROLLEY = 1, 0  # wire kinds
MAST, SPAN_POLE, WALL_ANCHOR = 0, 1, 2  # support kinds
CONTACT_HEIGHT = {"rail": 5.5, "tram": 5.6}  # m above the rail top
SYSTEM_HEIGHT = 1.4  # m, messenger above the contact wire at rail supports
SPAN = {"rail": 55.0, "tram": 32.0}  # m between supports on straight track
MIN_SPAN = 10.0
STAGGER = {"rail": 0.3, "tram": 0.2}  # m, zigzag of the contact wire at the supports
MAX_WIRE_OFFSET = {"rail": 0.4, "tram": 0.3}  # m, wire to track centre anywhere along a span
POLE_OFFSET = {"rail": (3.0, 3.5), "tram": (2.0, 3.5)}  # m from the track: cantilever masts
TRACK_CLEARANCE = {"rail": 2.2, "tram": 1.6}  # m, pole to any track centreline
MAX_SPAN_REACH = 25.0  # m, span poles stand at most this far from their track
WALL_REACH = 12.0  # m, trams hang their wire from house walls this close (style rule)
POLE_TOP = {"rail": 2.0, "tram": 0.8}  # m, pole top above the contact wire
DECK_REACH = 6.0  # m, farthest pole position from the track on a bridge deck (else a free wire point)
WALL_ANCHOR_ABOVE = 0.5  # m, wall rosette above the contact wire
END_GAP = 5.0  # m, no support closer than this to the end of a wire

HEADER = struct.Struct("<4sIIIIII")
TRACK = struct.Struct("<BBBBHHIQQf")
SWITCH = struct.Struct("<BBHIQffff")
CROSSING = struct.Struct("<BBHIQfffffff")
SUPPORT = struct.Struct("<BBHQfffffff")
WIRE = struct.Struct("<BBHIQff")
SWITCH_KINDS = {"default": 0, "double_slip": 1, "single_slip": 2, "three_way": 3}
DIAMOND = 4
CROSSING_KINDS = {"level_crossing": 0, "tram_level_crossing": 0, "crossing": 1, "tram_crossing": 1}
NODE_TAGS = {"switch", "railway_crossing", *CROSSING_KINDS}


# --- OSM tags ---------------------------------------------------------------------------------

def parse_gauge(value: str | None) -> int:
    """First gauge of an OSM gauge tag in mm ("1435", "1435;1000"); DEFAULT_GAUGE if unusable."""
    if value:
        try:
            g = int(float(value.split(";")[0].strip()))
        except (ValueError, OverflowError):  # "abc", "inf", "1e400"
            return DEFAULT_GAUGE
        if MIN_GAUGE <= g <= MAX_GAUGE:
            return g
    return DEFAULT_GAUGE


@dataclass
class TrackTags:
    kind: int
    gauge: int
    electrified: bool  # overhead contact line
    service: bool
    wood: bool
    bridge: bool
    tunnel: bool
    bed: int  # BALLAST, GRASS or PAVED when not on a road or structure
    tracks: int


def track_tags(tags) -> TrackTags | None:
    """What a railway way is, from its tags; None if it carries no track to draw."""
    kind = KINDS.get(tags.get("railway"))
    if kind is None:
        return None
    service = tags.get("service") in SERVICES
    sleeper = tags.get("railway:sleeper") or tags.get("sleeper")
    if sleeper in ("wood", "wooden", "timber"):
        wood = True
    elif sleeper in ("concrete", "steel", "plastic"):
        wood = False
    else:
        wood = kind in (NARROW_GAUGE, FUNICULAR) or service
    surface = tags.get("surface")
    if surface in GRASS_SURFACES:
        bed = GRASS
    elif tags.get("embedded") in ("yes", "partially") or surface in PAVED_SURFACES:
        bed = PAVED
    else:
        bed = BALLAST
    try:
        tracks = min(max(int(tags.get("tracks", "1")), 1), 8)
    except ValueError:
        tracks = 1
    return TrackTags(kind=kind, gauge=parse_gauge(tags.get("gauge")),
                     electrified=tags.get("electrified") == "contact_line", service=service, wood=wood,
                     bridge=tags.get("bridge") not in (None, "no"),
                     tunnel=tags.get("tunnel") not in (None, "no", "building_passage"),
                     bed=bed, tracks=tracks)


def crossing_flags(tags, kind: int) -> int:
    barrier = tags.get("crossing:barrier")
    f = 0
    if barrier == "full":
        f |= 1
    elif barrier in ("half", "double_half"):
        f |= 2
    if tags.get("crossing:light") == "yes":
        f |= 4
    if tags.get("crossing:saltire") == "yes" or tags.get("crossing:cross_buck") == "yes" or (
            kind == 0 and tags.get("railway") == "level_crossing"
            and tags.get("crossing:saltire") != "no"):
        f |= 8
    if tags.get("crossing:bell") == "yes":
        f |= 16
    return f


def system(kind: int) -> str:
    """Overhead/track rule set: "tram" for trams and funiculars, else "rail"."""
    return "tram" if kind in (TRAM, FUNICULAR) else "rail"


# --- reading ----------------------------------------------------------------------------------

@dataclass
class RailWay:
    osm_id: int
    nodes: list[int]
    xz: np.ndarray  # (n, 2) working frame
    tags: TrackTags


@dataclass
class RailNode:
    osm_id: int
    railway: str
    tags: dict
    xz: np.ndarray


@dataclass
class CrossingRoad:
    way_id: int
    drivable: bool
    direction: np.ndarray  # unit (x, z) along the road at the node
    width: float


@dataclass
class RailData:
    ways: list[RailWay] = field(default_factory=list)
    squares: list = field(default_factory=list)  # pedestrian areas and squares (polygons, working frame)
    nodes: dict[int, RailNode] = field(default_factory=dict)
    roads_at: dict[int, list[CrossingRoad]] = field(default_factory=dict)


def read(pbf: str, to_w, region_box, road_width) -> RailData:
    """Railway ways near the region, their special nodes, and the roads through level crossings.

    `road_width(tags)` -> (carriageway width or None for non-drivable, path width or None)."""
    data = RailData()
    for o in osmium.FileProcessor(pbf, osmium.osm.NODE | osmium.osm.WAY).with_locations():
        if o.is_node():
            r = o.tags.get("railway")
            if r in NODE_TAGS and o.location.valid():
                x, z = to_w(o.location.lon, o.location.lat)
                data.nodes[o.id] = RailNode(o.id, r, dict(o.tags), np.array([float(x), float(z)]))
            continue
        if "highway" in o.tags:
            refs = [n.ref for n in o.nodes]
            hits = [k for k, ref in enumerate(refs) if ref in data.nodes and data.nodes[ref].railway in CROSSING_KINDS]
            if hits:
                cw, pw = road_width(o.tags)
                if cw is None and pw is None:
                    continue
                locs = [(n.lon, n.lat) if n.location.valid() else None for n in o.nodes]
                for k in hits:
                    a, b = locs[max(k - 1, 0)], locs[min(k + 1, len(locs) - 1)]
                    if a is None or b is None or a == b:
                        continue
                    pa = np.array(to_w(*a), float)
                    pb = np.array(to_w(*b), float)
                    d = pb - pa
                    n = float(np.hypot(*d))
                    if n > 1e-6:
                        data.roads_at.setdefault(refs[k], []).append(
                            CrossingRoad(o.id, cw is not None, d / n, float(cw if cw is not None else pw)))
        if _is_square(o.tags) and o.is_closed():
            ring = [(n.lon, n.lat) for n in o.nodes if n.location.valid()]
            if len(ring) >= 4:
                x, z = to_w(*np.array(ring).T)
                poly = shapely.Polygon(np.column_stack([x, z]))
                if poly.is_valid and poly.intersects(region_box):
                    data.squares.append(poly)
        tt = track_tags(o.tags) if "railway" in o.tags else None
        if tt is None:
            continue
        nodes = [(n.ref, n.lon, n.lat) for n in o.nodes if n.location.valid()]
        if len(nodes) < 2:
            continue
        ids, lo, la = zip(*nodes)
        x, z = to_w(np.array(lo), np.array(la))
        xz = np.column_stack([x, z])
        if not LineString(xz).intersects(region_box):
            continue
        data.ways.append(RailWay(o.id, list(ids), xz, tt))
    data.ways.sort(key=lambda w: w.osm_id)
    return data


def _is_square(tags) -> bool:
    """A pedestrian area or town square (a tram crossing it runs on a paved bed)."""
    return (tags.get("place") == "square" or tags.get("area:highway") in ("pedestrian", "footway", "living_street")
            or (tags.get("area") == "yes" and tags.get("highway") in ("pedestrian", "footway", "living_street")))


# --- planning ---------------------------------------------------------------------------------

@dataclass
class RoadRef:
    """A drivable road as the importer built it: centre line, surface heights, carriageway."""
    osm_id: int
    pts: np.ndarray  # (m, 2)
    ys: np.ndarray  # (m,)
    half_width: float  # carriageway
    bridge: bool
    corridor: float = 0.0  # half width with sidewalks (0: same as the carriageway)
    tunnel: bool = False


@dataclass
class Track:
    way: RailWay
    copy: int  # 0.. tracks-1 (parallel tracks of one way)
    pts: np.ndarray  # (m, 2)
    keys: np.ndarray  # (m,) graph node ids: OSM node ids at OSM vertices of copy 0, else unique negative
    osm_vertex: np.ndarray  # (m,) bool: point is an OSM vertex
    bed: np.ndarray  # (m,) bed per point
    road: np.ndarray  # (m,) carrying road osm id (embedded points), else 0
    y: np.ndarray | None = None  # (m,) rail top; before solving: pinned heights, else nan
    links: list[tuple[int, int]] = field(default_factory=list)  # (point index, graph key) extra edges

    @property
    def tags(self) -> TrackTags:
        return self.way.tags


@dataclass
class Piece:
    """A run of one track with constant bed (one record before tile clipping)."""
    track: Track
    i0: int
    i1: int  # inclusive; consecutive pieces share their boundary point
    bed: int
    road: int

    @property
    def pts3(self) -> np.ndarray:
        t = self.track
        s = slice(self.i0, self.i1 + 1)
        return np.column_stack([t.pts[s, 0], t.y[s], t.pts[s, 1]])

    def flags(self) -> int:
        tt = self.track.tags
        return ((F_ELECTRIFIED if tt.electrified else 0) | (F_TUNNEL if tt.tunnel else 0) |
                (F_BRIDGE if tt.bridge else 0) | (F_SERVICE if tt.service else 0) | (F_WOOD if tt.wood else 0))


@dataclass
class Switch:
    kind: int
    flags: int
    gauge: int
    osm_id: int
    pos: np.ndarray  # (3,) working frame
    heading: float  # working frame


@dataclass
class LevelCrossing:
    kind: int
    flags: int
    gauge: int
    osm_id: int
    pos: np.ndarray
    track_heading: float
    road_heading: float
    road_width: float


@dataclass
class Support:
    kind: int
    foot: np.ndarray  # (3,) working frame (y: region surface; re-grounded per tile)
    attach: np.ndarray  # (3,)
    top_above_attach: float  # pole/anchor top above the attach point
    on_deck: bool = False  # stands on a bridge deck: foot height is final (not re-grounded per tile)


@dataclass
class Wire:
    kind: int
    osm_id: int
    system_height: float
    points: np.ndarray  # (k, 3) contact wire
    support: list[int]  # per point: index into supports, or -1 for a free point


@dataclass
class RailPlan:
    tracks: list[Track] = field(default_factory=list)
    pieces: list[Piece] = field(default_factory=list)
    switches: list[Switch] = field(default_factory=list)
    crossings: list[LevelCrossing] = field(default_factory=list)
    supports: list[Support] = field(default_factory=list)
    wires: list[Wire] = field(default_factory=list)
    start_m: dict[int, np.ndarray] = field(default_factory=dict)  # id(track) -> distance per point

    def carve_lines(self) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """(points (m, 2), ground height (m,), flat half width) for every piece on its own bed."""
        out = []
        for p in self.pieces:
            if p.bed in (EMBEDDED, DECK):
                continue
            t = p.track
            depth = FORMATION_DEPTH if p.bed == BALLAST else FLAT_BED_DEPTH
            out.append((t.pts[p.i0:p.i1 + 1], t.y[p.i0:p.i1 + 1] - depth, toe_half_width(t.tags.gauge)))
        return out

    def footprint(self, margin: float = 1.0):
        """Union of the track beds (+ margin) for keeping trees off the tracks."""
        geoms = [LineString(p.track.pts[p.i0:p.i1 + 1]).buffer(toe_half_width(p.track.tags.gauge) + margin)
                 for p in self.pieces if p.bed != DECK and p.i1 > p.i0]
        return shapely.union_all(geoms) if geoms else None


def toe_half_width(gauge_mm: int) -> float:
    """Half width of the ballast bed at its toe (contract: gauge/2 + 1.25 m, at least 1.3 m)."""
    return max(1.3, gauge_mm / 2000.0 + 1.25)


def _densify(xz: np.ndarray, step: float = DENSIFY) -> tuple[np.ndarray, np.ndarray]:
    """Points <= step apart; mask of the original vertices."""
    pts, orig = [xz[0]], [True]
    for a, b in zip(xz[:-1], xz[1:]):
        n = max(1, int(math.ceil(float(np.linalg.norm(b - a)) / step)))
        for k in range(1, n + 1):
            pts.append(a + (b - a) * k / n)
            orig.append(k == n)
    return np.array(pts), np.array(orig)


def _left(pts: np.ndarray) -> np.ndarray:
    """Unit vectors to the left of a polyline (x, z) at each point (Godot: left of forward)."""
    tang = np.zeros_like(pts)
    tang[1:-1] = pts[2:] - pts[:-2]
    tang[0] = pts[1] - pts[0]
    tang[-1] = pts[-1] - pts[-2]
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
    return np.stack([tang[:, 1], -tang[:, 0]], axis=1)


def heading(d) -> float:
    """Heading (rad about +y, 0 = -z) of the direction (dx, dz)."""
    return float(math.atan2(-d[0], -d[1]))


class _RoadIndex:
    """Which road carriageway (if any) a point lies on, and the road surface height there."""

    def __init__(self, roads: list[RoadRef], carriageway: tuple[np.ndarray, np.ndarray] | None):
        self.roads = [r for r in roads if len(r.pts) >= 2]
        self.lines = [LineString(r.pts) for r in self.roads]
        self.polys = [ln.buffer(r.half_width + EMBED_TOLERANCE, cap_style="flat") for ln, r in zip(self.lines, self.roads)]
        self.tree = shapely.STRtree(self.polys) if self.polys else None
        streets = [ln.buffer(max(r.corridor, r.half_width) + STREET_MARGIN) for ln, r in zip(self.lines, self.roads)
                   if not (r.bridge or r.tunnel)]
        self.street_tree = shapely.STRtree(streets) if streets else None
        self.cum = [np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(r.pts, axis=0), axis=1))])
                    for r in self.roads]
        self.tris = None
        if carriageway is not None and len(carriageway[1]):
            v, f = carriageway
            self.tris = v[f]  # (n, 3, 3)
            self.tri_tree = shapely.STRtree(shapely.polygons(self.tris[:, :, [0, 2]]))

    def classify(self, pts: np.ndarray, terrain: np.ndarray, bridge: bool, tunnel: bool = False
                 ) -> tuple[np.ndarray, np.ndarray]:
        """(road osm id or 0, surface height or nan) per point. Bridge tracks ride only on road
        bridges, tunnel tracks only on road tunnels (trams in a road tunnel), ground tracks only
        on ground roads."""
        road = np.zeros(len(pts), np.int64)
        ys = np.full(len(pts), np.nan)
        if self.tree is None or len(pts) == 0:
            return road, ys
        geoms = shapely.points(pts)
        pi, ri = self.tree.query(geoms, predicate="intersects")
        best = np.full(len(pts), np.inf)
        for p, r in zip(pi.tolist(), ri.tolist()):
            rr = self.roads[r]
            if rr.bridge != bridge or rr.tunnel != tunnel:
                continue
            d = float(self.lines[r].project(geoms[p]))
            y = float(np.interp(d, self.cum[r], rr.ys))
            above = y - terrain[p]
            if bridge and above < BRIDGE_ROAD_CLEARANCE:
                continue
            if not bridge and not tunnel and abs(above) > GROUND_ROAD_TOLERANCE:
                continue
            dist = float(self.lines[r].distance(geoms[p]))
            if dist < best[p] or (dist == best[p] and rr.osm_id < road[p]):
                best[p], road[p], ys[p] = dist, rr.osm_id, y
        if self.tris is not None:
            # Snap onto the actual road mesh (junction polygons differ slightly from the centre lines).
            on = np.nonzero(road)[0]
            if len(on):
                qi, ti = self.tri_tree.query(geoms[on], predicate="intersects")
                snapped = ys.copy()
                gap = np.full(len(pts), np.inf)
                for q, t in zip(qi.tolist(), ti.tolist()):
                    p = on[q]
                    y = _tri_height(self.tris[t], pts[p])
                    if y is not None and abs(y - ys[p]) < 0.3 and abs(y - ys[p]) < gap[p]:
                        gap[p], snapped[p] = abs(y - ys[p]), y
                ys = snapped
        return road, ys


def _in_any(tree, pts: np.ndarray) -> np.ndarray:
    """Per point: inside any geometry of the STRtree."""
    out = np.zeros(len(pts), bool)
    if tree is not None and len(pts):
        hit, _ = tree.query(shapely.points(pts), predicate="intersects")
        out[hit] = True
    return out


def _tri_height(tri: np.ndarray, p: np.ndarray) -> float | None:
    (x1, y1, z1), (x2, y2, z2), (x3, y3, z3) = tri
    det = (z2 - z3) * (x1 - x3) + (x3 - x2) * (z1 - z3)
    if abs(det) < 1e-12:
        return None
    a = ((z2 - z3) * (p[0] - x3) + (x3 - x2) * (p[1] - z3)) / det
    b = ((z3 - z1) * (p[0] - x3) + (x1 - x3) * (p[1] - z3)) / det
    c = 1.0 - a - b
    if min(a, b, c) < -1e-6:
        return None
    return float(a * y1 + b * y2 + c * y3)


class BedIndex:
    """Bed of a track point (and the road it rides on), shared by `build_tracks` and
    `approach_level` so the structures module starts its rail bridges/tunnels at the height the
    approaching track has."""

    def __init__(self, roads: list[RoadRef], paths: list[tuple[np.ndarray, float]] = (), squares=(),
                 carriageway: tuple[np.ndarray, np.ndarray] | None = None, ways: list[RailWay] = ()):
        self.roads = _RoadIndex(roads, carriageway)
        geoms = [LineString(p).buffer(w / 2 + PATH_MARGIN) for p, w in paths if len(p) >= 2] + list(squares)
        self.paved = shapely.STRtree(geoms) if geoms else None
        # Ends of the ground (non-structure) ways: the tracks that approach a bridge or tunnel.
        ground_ends = [(line, w.tags) for w in ways if not (w.tags.bridge or w.tags.tunnel)
                       for line in (w.xz, w.xz[::-1])]
        self.ends = ground_ends  # (the way's points from that end on, its tags)
        self.end_tree = shapely.STRtree(shapely.points(np.array([p[0] for p, _ in ground_ends]))) if ground_ends else None
        self.mouths = shapely.MultiPoint([p for w in ways if w.tags.tunnel for p in (w.xz[0], w.xz[-1])])

    def classify(self, tt: TrackTags, pts: np.ndarray, terrain: np.ndarray):
        """(bed, road osm id or 0, road surface height or nan) per point."""
        road, ys = self.roads.classify(pts, terrain, tt.bridge, tt.tunnel)
        bed = np.full(len(pts), DECK if (tt.bridge or tt.tunnel) else tt.bed)
        if tt.kind in (TRAM, LIGHT_RAIL) and not (tt.bridge or tt.tunnel) and tt.bed == BALLAST:
            bed[_in_any(self.roads.street_tree, pts) | _in_any(self.paved, pts)] = PAVED
        return np.where(road != 0, EMBEDDED, bed), road, ys


def _track_before(beds: BedIndex, line: np.ndarray, length: float) -> np.ndarray:
    """The ground track `line` from its first point on, at least `length` metres long where the track is: it
    goes on along the ground way that joins at its far end (the straightest). OSM splits a way anywhere."""
    while LineString(line).length < length:
        ahead = line[-1] - line[-2]
        near = beds.end_tree.query(shapely.points(line[-1]), predicate="dwithin", distance=0.01)
        on = [(float(ahead @ (n[1] - n[0]) / max(np.linalg.norm(ahead) * np.linalg.norm(n[1] - n[0]), 1e-9)), -i)
              for i in near.tolist() for n in [beds.ends[i][0]]]
        straight, i = max(on, default=(0.0, 0))
        if straight < 0.7:  # only itself, or a sharp bend: no track goes on
            break
        line = np.vstack([line, beds.ends[-i][0][1:]])
    return line


def approach_level(beds: BedIndex, tags, p: np.ndarray, ground) -> float | None:
    """Rail top of the ground track arriving at a bridge/tunnel end `p` (x, z) of the OSM rail
    way with `tags`: the road surface if the approach rides on a road, else the terrain plus the
    lift of its bed (the unsmoothed start of `build_tracks`, which then pins the structure end).
    The approach is judged with the tags of the ground ways ending there (several: the lowest
    level); without one, with the structure way's own tags. None for ways that are not tracks.

    A tunnel mouth is at the foot of a wall, and a terrain model shows the wall as a slope some
    metres wide: the ground at the mouth may be metres above the track. The track arrives no
    higher than it can climb (`structures.tunnel_grade`) from the ground MOUTH_APPROACH before it.

    A bridge end is the mirror image: at the top of the embankment's end slope, which the node may
    lie well down on. The track arrives no lower than it can descend from the ground ABUTMENT_APPROACH
    before it (the bare-earth model has no bridge in it: nothing but the embankment is up there). Only
    the wall over a tunnel mouth is, where the track comes out of one just before: not from there.

    Neither for a funicular or a rack railway: they may climb at any grade. At a node where a bridge ends in
    a tunnel mouth the two may get different levels."""
    tt = track_tags(tags)
    if tt is None:
        return None
    q = np.asarray(p, float).reshape(1, 2)
    g = ground(q[:, 0], q[:, 1])
    candidates = []
    if beds.end_tree is not None:
        near = beds.end_tree.query(shapely.points(q)[0], predicate="dwithin", distance=0.01)
        candidates = [beds.ends[i] for i in sorted(near.tolist())]
    if not candidates:
        candidates = [(q, TrackTags(**{**tt.__dict__, "bridge": False, "tunnel": False}))]
    any_grade = tt.kind == FUNICULAR or tags.get("rack") not in (None, "no")
    levels = []
    for line, approach in candidates:
        bed, road, ys = beds.classify(approach, q, g)
        if road[0] != 0:
            levels.append(float(ys[0]))
            continue
        terrain = float(g[0])
        if not any_grade and len(line) > 1:
            reach = MOUTH_APPROACH if tt.tunnel else ABUTMENT_APPROACH
            track = LineString(_track_before(beds, line, max(reach)))
            d = np.unique(np.minimum(reach, track.length))
            if not tt.tunnel and beds.mouths.distance(shapely.Point(track.coords[-1])) < 0.01:
                d = d[d <= track.length - max(MOUTH_APPROACH)]
            at = shapely.get_coordinates(shapely.line_interpolate_point(track, d))
            before, change = ground(at[:, 0], at[:, 1]), structures.tunnel_grade(tags, structures.RAIL) * d
            terrain = min(terrain, float(np.min(before + change))) if tt.tunnel \
                else max(terrain, float(np.max(before - change, initial=-np.inf)))
        levels.append(terrain + LIFT[int(bed[0])])
    return min(levels)


def build_tracks(data: RailData, ground, roads: list[RoadRef],
                 carriageway: tuple[np.ndarray, np.ndarray] | None = None,
                 paths: list[tuple[np.ndarray, float]] = (),
                 structure_levels: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
                 deck_surface: Callable[[np.ndarray, list[int]], np.ndarray] | None = None) -> RailPlan:
    """Tracks with beds and heights, switches and level crossings (no overhead line yet).

    `ground(x, z)` -> bare-earth height (working frame). `paths`: footways and pedestrian
    streets (centre line (m, 2), width). Trams in streets (beside a road, on a footway or
    pedestrian street, on a square) get a paved bed instead of ballast. `structure_levels`:
    OSM way id -> (points (n, 2), track level (n,)) of rail bridges and tunnels from the
    structures module (`structures.structure_profiles`). `deck_surface(points, osm nodes)`: the
    surface of the road deck carrying the way under each point (nan elsewhere): a tram on a road
    bridge that runs beside the carriageways (between them, on the outline) rides on that deck (cross-pair
    rule: trams on road bridges sit on the road deck)."""
    plan = RailPlan()
    beds = BedIndex(roads, paths, data.squares, carriageway)
    levels = {}
    for wid, (lp, ly) in (structure_levels or {}).items():
        lp = np.asarray(lp, float)
        if len(lp) >= 2:
            levels[wid] = (LineString(lp), np.asarray(ly, float),
                           np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(lp, axis=0), axis=1))]))
    next_key = -1
    for w in data.ways:
        dense, orig = _densify(w.xz)
        n_tr = w.tags.tracks
        spacing = TRACK_SPACING[w.tags.kind]
        left = _left(dense)
        osm_keys = np.zeros(len(dense), np.int64)
        osm_keys[orig] = w.nodes
        for c in range(n_tr):
            off = (c - (n_tr - 1) / 2) * spacing
            pts = dense + left * off
            keys = np.empty(len(pts), np.int64)
            for i in range(len(pts)):
                if orig[i] and n_tr == 1:
                    keys[i] = osm_keys[i]
                else:
                    keys[i] = next_key
                    next_key -= 1
            tt = w.tags
            bed, road, rys = beds.classify(tt, pts, ground(pts[:, 0], pts[:, 1]))
            if (tt.bridge or tt.tunnel) and w.osm_id in levels:
                # The structures module owns bridge and tunnel profiles (cross-pair rule): the
                # track lies at its level (formation = level - FORMATION_DEPTH).
                lp, ly, lcum = levels[w.osm_id]
                d = shapely.line_locate_point(lp, shapely.points(pts))
                own = road == 0
                rys = np.where(own, np.interp(d, lcum, ly), rys)
            if tt.bridge and tt.kind in (TRAM, LIGHT_RAIL) and deck_surface is not None:
                # A tram beside the carriageways of a road bridge rides on the road deck, flush.
                dy = deck_surface(pts, w.nodes)
                on = (road == 0) & np.isfinite(dy)
                rys = np.where(on, dy, rys)
                bed = np.where(on, EMBEDDED, bed)
            t = Track(w, c, pts, keys, orig if n_tr == 1 else np.zeros(len(pts), bool), bed, road)
            t.y = rys  # embedded heights now (pinned), the rest after solving
            if n_tr > 1:  # parallel copies hang on the OSM end nodes (heights, tunnel portals)
                t.links = [(0, int(osm_keys[0])), (len(pts) - 1, int(osm_keys[-1]))]
            plan.tracks.append(t)
    _link_parallel_ends(plan.tracks)
    _pin_path_crossings(plan.tracks, data, ground)
    _solve_heights(plan.tracks, ground)
    for t in plan.tracks:
        cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(
            np.column_stack([t.pts[:, 0], t.y, t.pts[:, 1]]), axis=0), axis=1))])
        plan.start_m[id(t)] = cum
        plan.pieces.extend(_pieces(t))
    plan.switches = _switches(plan.tracks, data)
    plan.crossings = _crossings(plan.tracks, data)
    return plan


def _pieces(t: Track) -> list[Piece]:
    """Runs of segments with the same bed and road. A segment between an embedded and a
    non-embedded point belongs to the non-embedded run, so embedded runs lie on the road
    entirely; consecutive pieces share their boundary point."""
    seg = []
    for i in range(len(t.pts) - 1):
        a, b = (int(t.bed[i]), int(t.road[i])), (int(t.bed[i + 1]), int(t.road[i + 1]))
        if a == b:
            seg.append(a)
        elif a[0] == EMBEDDED and b[0] != EMBEDDED:
            seg.append(b)
        elif b[0] == EMBEDDED and a[0] != EMBEDDED:
            seg.append(a)
        else:  # two different roads (or beds) meet: the segment continues the run before it
            seg.append(seg[-1] if seg else a)
    out = []
    start = 0
    for i in range(1, len(seg) + 1):
        if i == len(seg) or seg[i] != seg[start]:
            out.append(Piece(t, start, i, seg[start][0], seg[start][1]))
            start = i
    return out


PATH_SURFACE_LIFT = 0.08  # m, footways are draped this far above the ground (tile_build: ROAD_LIFT - 0.02)


def _link_parallel_ends(tracks: list[Track]) -> None:
    """Consecutive tracks=N ways meet copy by copy: at each OSM end node, every copy end is
    joined to the nearest copy end of each other way there if that lies within half the track
    spacing (the matching copy; the other copies are a full spacing or more away, also at
    sharp joints)."""
    ends: dict[int, list[tuple[Track, int]]] = {}
    for t in tracks:
        if t.way.tags.tracks > 1:
            for i, k in t.links:
                ends.setdefault(k, []).append((t, i))
    for _node, group in sorted(ends.items()):
        for a, (t, i) in enumerate(group):
            best: dict[int, tuple[float, Track, int]] = {}
            for u, j in group[:a]:
                if u.way.osm_id == t.way.osm_id:
                    continue
                d = float(np.hypot(*(u.pts[j] - t.pts[i])))
                if d < TRACK_SPACING[t.tags.kind] / 2 and d < best.get(u.way.osm_id, (np.inf,))[0]:
                    best[u.way.osm_id] = (d, u, j)
            for _d, u, j in best.values():
                t.links.append((i, int(u.keys[j])))
                u.links.append((j, int(t.keys[i])))  # both ways: either side may be the tunnel


def _pin_path_crossings(tracks: list[Track], data: RailData, ground) -> None:
    """Rails on a grass/paved bed at a footway crossing (railway=crossing|tram_crossing) lie
    flush with the path, which is draped on the (uncarved) ground: pin their height there.
    Ballasted lines keep their smooth profile (the footway ramps up to the rail top; pinning
    would sag the line by ~0.3 m over +-25 m)."""
    nodes = {k for k, nd in data.nodes.items() if CROSSING_KINDS.get(nd.railway) == 1}
    if not nodes:
        return
    for t in tracks:
        for i in np.nonzero(np.isin(t.keys, list(nodes)) & np.isnan(t.y) & np.isin(t.bed, [GRASS, PAVED]))[0].tolist():
            t.y[i] = float(ground(t.pts[i:i + 1, 0], t.pts[i:i + 1, 1])[0]) + PATH_SURFACE_LIFT


def _solve_heights(tracks: list[Track], ground) -> None:
    """Rail top per point: embedded points keep their road height (pinned); ground points are
    smoothed over the track graph; bridge/tunnel-only points follow `structure_heights`."""
    keys = np.unique(np.concatenate([t.keys for t in tracks])) if tracks else np.zeros(0, np.int64)
    if len(keys) == 0:
        return
    idx = {int(k): i for i, k in enumerate(keys.tolist())}
    n = len(keys)
    pos = np.zeros((n, 2))
    pinned = np.full(n, np.nan)
    on_ground = np.zeros(n, bool)
    lift = np.zeros(n)
    rows, cols = [], []
    for t in tracks:
        ii = np.array([idx[int(k)] for k in t.keys.tolist()])
        pos[ii] = t.pts
        emb = ~np.isnan(t.y)  # embedded points, path crossings, bridge/tunnel profiles
        pinned[ii[emb]] = t.y[emb]
        g = (t.bed != DECK) & ~emb
        on_ground[ii[g]] = True
        lift[ii[g]] = np.maximum(lift[ii[g]], [LIFT[b] for b in t.bed[g]])
        rows += ii[:-1].tolist() + ii[1:].tolist()
        cols += ii[1:].tolist() + ii[:-1].tolist()
        for i, k in t.links:
            if k in idx:
                rows += [int(ii[i]), idx[k]]
                cols += [idx[k], int(ii[i])]
    adj = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    adj.data[:] = 1.0  # duplicate edges count once
    known = ~np.isnan(pinned)
    free = on_ground & ~known
    y = np.full(n, np.nan)
    if free.any():
        y[free] = ground(pos[free, 0], pos[free, 1]) + lift[free]
    y[known] = pinned[known]
    graph = known | free  # structure-only points do not pull on the ground
    if free.any():
        a = adj[graph][:, graph]
        d = np.asarray(a.sum(axis=1)).ravel()
        yg, fg = y[graph], free[graph]
        for _ in range(SMOOTH_ITERATIONS):
            nb = np.where(d > 0, (a @ yg) / np.maximum(d, 1), yg)
            yg = np.where(fg, 0.5 * yg + 0.5 * nb, yg)
        y[graph] = yg
    structure_heights(y, ~graph, adj, pos, ground)
    for t in tracks:
        t.y = y[[idx[int(k)] for k in t.keys.tolist()]]


def structure_heights(y: np.ndarray, todo: np.ndarray, adj, pos: np.ndarray, ground) -> None:
    """Fallback for bridge and tunnel points without a structures profile (normally every rail
    bridge/tunnel has one, see `build_tracks`): a straight line between the ground-track
    heights at the structure's ends (its two nearest anchors).
    A structure without any ground neighbour is anchored on the terrain at its two most distant
    points. `y` is filled in place for the `todo` points."""
    if not todo.any():
        return
    adj = adj.tocsr()
    seen = np.zeros(len(y), bool)
    for start in np.nonzero(todo)[0].tolist():
        if seen[start]:
            continue
        comp, stack, anchors = [], [start], set()
        while stack:
            s = stack.pop()
            if seen[s]:
                continue
            seen[s] = True
            comp.append(s)
            for nb in adj.indices[adj.indptr[s]:adj.indptr[s + 1]].tolist():
                if todo[nb]:
                    stack.append(nb)
                elif not np.isnan(y[nb]):
                    anchors.add(nb)
        comp = sorted(comp)
        if not anchors:
            # The two extremes along the structure's main axis (linear, not pairwise).
            p = pos[comp] - pos[comp].mean(axis=0)
            axis = np.linalg.svd(p, full_matrices=False)[2][0] if len(comp) > 1 else np.array([1.0, 0.0])
            proj = p @ axis
            i, j = int(np.argmin(proj)), int(np.argmax(proj))
            for k in sorted({int(i), int(j)}):
                s = comp[k]
                y[s] = float(ground(pos[s:s + 1, 0], pos[s:s + 1, 1])[0]) + LIFT[BALLAST]
                anchors.add(s)
            comp = [s for s in comp if s not in anchors]
        anc = sorted(anchors)
        apos, ah = pos[anc], y[anc]
        for s in comp:
            d = np.linalg.norm(apos - pos[s], axis=1)
            if len(anc) == 1:
                y[s] = ah[0]
                continue
            i, j = np.argsort(d, kind="stable")[:2]
            f = d[i] / max(d[i] + d[j], 1e-9)
            y[s] = ah[i] + (ah[j] - ah[i]) * f


def _branches(tracks: list[Track]) -> dict[int, list[tuple[Track, int, np.ndarray]]]:
    """OSM node -> (track, point index, unit direction away from the node) per track branch."""
    out: dict[int, list] = {}
    for t in tracks:
        if t.copy != 0 or t.way.tags.tracks != 1:
            continue
        for i in np.nonzero(t.osm_vertex)[0].tolist():
            k = int(t.keys[i])
            for j in (i - 1, i + 1):
                if 0 <= j < len(t.pts):
                    d = t.pts[j] - t.pts[i]
                    n = float(np.hypot(*d))
                    if n > 1e-6:
                        out.setdefault(k, []).append((t, i, d / n))
    return out


def _switches(tracks: list[Track], data: RailData) -> list[Switch]:
    out = []
    for k, br in sorted(_branches(tracks).items()):
        node = data.nodes.get(k)
        tagged = node is not None and node.railway in ("switch", "railway_crossing")
        if len(br) < 3:
            continue
        dirs = np.array([d for _, _, d in br])
        best, pair = -2.0, (0, 1)
        for a in range(len(br)):
            for b in range(a + 1, len(br)):
                c = float(dirs[a] @ dirs[b])
                if c > best:
                    best, pair = c, (a, b)
        t0, i0, _ = br[0]
        if tagged and node.railway == "railway_crossing":
            kind = DIAMOND
        elif not tagged and len(br) == 4 and best < math.cos(math.radians(25)):
            kind = DIAMOND  # an untagged X of two tracks
        else:
            kind = SWITCH_KINDS.get((node.tags.get("railway:switch") if tagged else None) or "default", 0)
        bis = dirs[pair[0]] + dirs[pair[1]]
        if np.hypot(*bis) < 1e-6:
            bis = dirs[pair[0]]
        flags = (1 if any(t.bed[i] == EMBEDDED or t.tags.kind == TRAM for t, i, _ in br) else 0) | (
            2 if tagged and node.tags.get("railway:switch:electric") == "yes" else 0)
        out.append(Switch(kind, flags, t0.tags.gauge, k, np.array([t0.pts[i0, 0], t0.y[i0], t0.pts[i0, 1]]),
                          heading(bis)))
    return out


def _crossings(tracks: list[Track], data: RailData) -> list[LevelCrossing]:
    out = []
    br_by_node = _branches(tracks)
    for k in sorted(data.nodes):
        node = data.nodes[k]
        kind = CROSSING_KINDS.get(node.railway)
        if kind is None or k not in br_by_node:
            continue
        roads = sorted(data.roads_at.get(k, []), key=lambda r: (not r.drivable, r.way_id))
        if not roads:
            continue
        road = roads[0]
        br = br_by_node[k]
        used = [False] * len(br)
        for a in range(len(br)):
            if used[a]:
                continue
            used[a] = True
            t, i, d = br[a]
            # Pair with the branch going the opposite way (the same track through the node).
            for b in range(a + 1, len(br)):
                if not used[b] and float(br[b][2] @ d) < -0.8:
                    used[b] = True
                    d = (d - br[b][2]) / 2
                    break
            out.append(LevelCrossing(kind, crossing_flags(node.tags, kind), t.tags.gauge, k,
                                     np.array([t.pts[i, 0], t.y[i], t.pts[i, 1]]), heading(d),
                                     heading(road.direction), road.width))
    return out


# --- overhead line ----------------------------------------------------------------------------

class _Clearance:
    """Where a pole may stand: off every track, road carriageway and building."""

    def __init__(self, tracks: list[Track], roads: list[RoadRef], buildings):
        def trees(keep_track, keep_road):
            lines = [LineString(t.pts) for t in tracks if keep_track(t)]
            polys = [LineString(r.pts).buffer(r.half_width, cap_style="flat") for r in roads
                     if len(r.pts) >= 2 and keep_road(r)]
            return (shapely.STRtree(lines) if lines else None), (shapely.STRtree(polys) if polys else None)

        # Tunnels run below the ground: they do not keep surface poles away.
        self.track_tree, self.road_tree = trees(lambda t: not t.tags.tunnel, lambda r: not r.tunnel)
        self.road_lines = {r.osm_id: (LineString(r.pts), max(r.corridor, r.half_width)) for r in roads
                           if len(r.pts) >= 2}
        # On a bridge deck only what runs on bridges is in the way (not the roads/tracks below).
        self.deck_track_tree, self.deck_road_tree = trees(lambda t: t.tags.bridge, lambda r: r.bridge)
        self.buildings = list(buildings or [])
        self.building_tree = shapely.STRtree(self.buildings) if self.buildings else None

    def free(self, p: np.ndarray, sys_: str, deck: bool = False) -> bool:
        pt = shapely.Point(p)
        track_tree, road_tree = (self.deck_track_tree, self.deck_road_tree) if deck else (self.track_tree, self.road_tree)
        if track_tree is not None and len(track_tree.query(pt, predicate="dwithin", distance=TRACK_CLEARANCE[sys_])):
            return False
        if road_tree is not None and len(road_tree.query(pt, predicate="intersects")):
            return False
        if self.building_tree is not None and len(self.building_tree.query(pt, predicate="dwithin", distance=0.3)):
            return False
        return True

    def wall(self, p: np.ndarray, side: np.ndarray, reach: float) -> np.ndarray | None:
        """First building wall along the ray p + side * s, 0 < s <= reach."""
        if self.building_tree is None:
            return None
        ray = LineString([p, p + side * reach])
        best = None
        for i in self.building_tree.query(ray, predicate="intersects").tolist():
            hit = ray.intersection(self.buildings[i].exterior)
            for g in getattr(hit, "geoms", [hit]):
                if g.is_empty:
                    continue
                for c in np.asarray(g.coords if hasattr(g, "coords") else [], float).reshape(-1, 2):
                    s = float((c - p) @ side)
                    if s > 0.5 and (best is None or s < best[0]):
                        best = (s, c)
        return None if best is None else best[1]


def _span_end(pts3: np.ndarray, cum: np.ndarray, left: np.ndarray, d0: float, lat0: float, lat1: float,
              base: float, max_off: float) -> float:
    """Distance of the next support after the one at d0: the base span, shortened until the
    wire chord (lateral stagger lat0 -> lat1) stays within max_off of the track centre."""
    span = base
    while span > MIN_SPAN:
        d1 = d0 + span
        a = _at(pts3, cum, left, d0, lat0)[[0, 2]]
        b = _at(pts3, cum, left, d1, lat1)[[0, 2]]
        p = pts3[(cum > d0) & (cum < d1)][:, [0, 2]]
        if len(p) == 0:
            return d1
        ab = b - a
        tt = np.clip(((p - a) @ ab) / max(float(ab @ ab), 1e-9), 0, 1)
        if np.linalg.norm(p - (a + tt[:, None] * ab), axis=1).max() <= max_off:
            return d1
        span *= 0.8
    return d0 + MIN_SPAN


def _at(pts3: np.ndarray, cum: np.ndarray, left: np.ndarray, d: float, lateral: float = 0.0) -> np.ndarray:
    """Point at distance d along the polyline (x, y, z), moved `lateral` m to the left."""
    i = int(np.clip(np.searchsorted(cum, d, side="right") - 1, 0, len(cum) - 2))
    f = float(np.clip((d - cum[i]) / max(cum[i + 1] - cum[i], 1e-9), 0, 1))
    p = pts3[i] + (pts3[i + 1] - pts3[i]) * f
    lv = left[i] + (left[i + 1] - left[i]) * f
    lv = lv / max(float(np.hypot(*lv)), 1e-9)
    return p + np.array([lv[0], 0.0, lv[1]]) * lateral


def place_overhead(plan: RailPlan, roads: list[RoadRef], buildings, ground) -> None:
    """Supports and contact wires for every electrified track (fills plan.supports/wires)."""
    clear = _Clearance(plan.tracks, roads, buildings)
    for t in plan.tracks:
        if not t.tags.electrified or len(t.pts) < 2:
            continue
        sys_ = system(t.tags.kind)
        pts3 = np.column_stack([t.pts[:, 0], t.y, t.pts[:, 1]])
        cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(t.pts, axis=0), axis=1))])
        length = float(cum[-1])
        left = _left(t.pts)
        h = CONTACT_HEIGHT[sys_]
        up = np.array([0.0, h, 0.0])
        points, sup = [_at(pts3, cum, left, 0.0) + up], [-1]
        d, lat = 0.0, 0.0
        while True:
            nxt_lat = -lat if lat else STAGGER[sys_]
            nxt = _span_end(pts3, cum, left, d, lat, nxt_lat, SPAN[sys_], MAX_WIRE_OFFSET[sys_])
            if nxt > length - END_GAP:
                break
            d, lat = nxt, nxt_lat
            attach = _at(pts3, cum, left, d, lat) + up
            i = int(np.clip(np.searchsorted(cum, d), 0, len(cum) - 1))
            deck = None
            if t.tags.bridge:  # the pole stands on the deck beside the track, not on the ground below
                deck = FORMATION_DEPTH if t.bed[i] == DECK else 0.0
            reach = DECK_REACH
            if t.tags.bridge and t.bed[i] == EMBEDDED and int(t.road[i]) in clear.road_lines:
                # A tram on a road bridge: the poles stand at the edge of the carrying road's deck.
                line, corridor = clear.road_lines[int(t.road[i])]
                off = float(line.distance(shapely.Point(pts3[i, [0, 2]])))
                reach = max(DECK_REACH, off + corridor + 1.0)
            si = -1 if t.tags.tunnel else _support(plan, clear, pts3, cum, left, d, attach, sys_, ground,
                                                   deck, toe_half_width(t.tags.gauge), reach)
            points.append(attach)
            sup.append(si)
        points.append(_at(pts3, cum, left, length) + up)
        sup.append(-1)
        plan.wires.append(Wire(TROLLEY if sys_ == "tram" else CATENARY, t.way.osm_id,
                               0.0 if sys_ == "tram" else SYSTEM_HEIGHT, np.array(points), sup))


def _support(plan: RailPlan, clear: _Clearance, pts3, cum, left, d, attach, sys_: str, ground,
             deck: float | None = None, bed_half: float = 2.0, deck_reach: float = DECK_REACH) -> int:
    """Place one support for the wire point `attach` (track distance d). On a bridge (`deck` =
    depth of the deck top below the rail top) a mast stands on the deck edge; elsewhere the
    first free spot wins: a cantilever mast beside the track, a tram wall anchor, a span pole.
    Spots whose ground lies less than 1 m below the wire (cutting slopes) are skipped."""
    centre = _at(pts3, cum, left, d)
    c2 = centre[[0, 2]]
    lv = (_at(pts3, cum, left, d, 1.0) - centre)[[0, 2]]
    sides = (-lv, lv)  # right of the track first
    top = POLE_TOP[sys_]
    lo, hi = POLE_OFFSET[sys_]
    def gy(p) -> float:
        return float(ground(np.array([p[0]]), np.array([p[1]]))[0])

    if deck is not None:
        # On the deck: the same clearance rules (other tracks, carriageways), no ground check;
        # nothing farther out than `deck_reach` (beyond that the pole would hang off the deck).
        for o in np.arange(max(lo, bed_half + 0.3), deck_reach + 1e-9, 0.25):
            for side in sides:
                f = c2 + side * o
                if clear.free(f, sys_, deck=True):
                    plan.supports.append(Support(MAST if o <= hi else SPAN_POLE, np.array([f[0], centre[1] - deck, f[1]]),
                                                 attach, top, on_deck=True))
                    return len(plan.supports) - 1
        return -1

    def ok(p) -> bool:
        return clear.free(p, sys_) and gy(p) < attach[1] - 1.0

    found = None
    for side in sides:
        for o in np.arange(lo, hi + 1e-9, 0.25):
            if ok(c2 + side * o):
                found = (MAST, c2 + side * o)
                break
        if found:
            break
    if found is None and sys_ == "tram":
        walls = [w for w in (clear.wall(c2, s, WALL_REACH) for s in sides) if w is not None and gy(w) < attach[1] - 1.0]
        if walls:
            w = min(walls, key=lambda q: float(np.hypot(*(q - c2))))
            found = (WALL_ANCHOR, w)
            top = WALL_ANCHOR_ABOVE
    if found is None:
        for o in np.arange(hi + 0.5, MAX_SPAN_REACH + 1e-9, 0.5):
            for side in sides:
                if ok(c2 + side * o):
                    found = (SPAN_POLE, c2 + side * o)
                    break
            if found:
                break
    if found is None:
        return -1
    kind, f = found
    plan.supports.append(Support(kind, np.array([f[0], gy(f), f[1]]), attach, top))
    return len(plan.supports) - 1


# --- tiles ------------------------------------------------------------------------------------

def split_by_owner(pts: np.ndarray, owner_fn, tol: float = 1e-3, min_len: float = 0.05
                   ) -> list[tuple[int, np.ndarray, float]]:
    """Cut a polyline (n, 3) where its owner changes: (owner, points, distance of point 0 along
    the input). The cut point (bisected to `tol`) ends one piece and starts the next; pieces
    outside the region have owner -1 (callers drop them). A piece shorter than `min_len` joins
    the previous one. Owners are checked at the points: the polyline must be dense compared to
    the tiles (tracks are densified to DENSIFY)."""
    own = owner_fn(pts)
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    pieces = [[int(own[0]), [pts[0]], 0.0]]
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        while int(own[i + 1]) != pieces[-1][0]:
            cur = pieces[-1][0]
            lo, hi = a, b
            while np.linalg.norm(hi - lo) > tol:
                mid = (lo + hi) / 2
                if int(owner_fn(mid[None])[0]) == cur:
                    lo = mid
                else:
                    hi = mid
            p = (lo + hi) / 2
            pieces[-1][1].append(p)
            pieces.append([int(owner_fn(hi[None])[0]), [p], float(cum[i] + np.linalg.norm(p - pts[i]))])
            a = hi
        pieces[-1][1].append(b)
    merged: list[list] = []
    for o, p, s in pieces:
        if len(p) < 2:
            continue
        length = float(np.linalg.norm(np.diff(np.array(p), axis=0), axis=1).sum())
        if merged and (length < min_len or o == merged[-1][0]):
            merged[-1][1].extend(p[1:])
        else:
            merged.append([o, list(p), s])
    return [(o, np.array(p), s) for o, p, s in merged]


def _heading_in(m: np.ndarray, h: float) -> float:
    d = np.array([-math.sin(h), 0.0, -math.cos(h)]) @ m[:3, :3].T
    return float(math.atan2(-d[0], -d[2]))


def _apply(m: np.ndarray, pts) -> np.ndarray:
    p = np.asarray(pts, float).reshape(-1, 3)
    return p @ m[:3, :3].T + m[:3, 3]


class TileParts:
    """The plan cut into tiles: per tile index, the records (still in the working frame)."""

    def __init__(self, plan: RailPlan, owners):
        self.plan = plan
        self.tracks: dict[int, list[tuple[Piece, np.ndarray, float]]] = {}
        for p in plan.pieces:
            start = plan.start_m[id(p.track)][p.i0]
            for o, pts, s in split_by_owner(p.pts3, owners):
                if o >= 0:
                    self.tracks.setdefault(o, []).append((p, pts, start + s))
        self.switches: dict[int, list[Switch]] = {}
        for s, o in zip(plan.switches, owners(np.array([s.pos for s in plan.switches]).reshape(-1, 3))):
            if o >= 0:
                self.switches.setdefault(int(o), []).append(s)
        self.crossings: dict[int, list[LevelCrossing]] = {}
        for c, o in zip(plan.crossings, owners(np.array([c.pos for c in plan.crossings]).reshape(-1, 3))):
            if o >= 0:
                self.crossings.setdefault(int(o), []).append(c)
        sup_owner = owners(np.array([s.foot for s in plan.supports]).reshape(-1, 3))
        self.supports: dict[int, list[Support]] = {}
        for s, o in zip(plan.supports, sup_owner):
            if o >= 0:
                self.supports.setdefault(int(o), []).append(s)
        self.wires: dict[int, list[tuple[Wire, np.ndarray]]] = {}
        for w in plan.wires:
            # Span i -> i+1 belongs to the owner of support i (its foot), or of point i if free.
            free_own = owners(w.points[:-1])
            span_own = [int(sup_owner[s]) if s >= 0 else int(free_own[i]) for i, s in enumerate(w.support[:-1])]
            i = 0
            while i < len(span_own):
                j = i
                while j + 1 < len(span_own) and span_own[j + 1] == span_own[i]:
                    j += 1
                if span_own[i] >= 0:
                    self.wires.setdefault(span_own[i], []).append((w, w.points[i:j + 2]))
                i = j + 1

    def counts(self, ti: int) -> dict:
        return {"tracks": len(self.tracks.get(ti, [])), "switches": len(self.switches.get(ti, [])),
                "crossings": len(self.crossings.get(ti, [])), "supports": len(self.supports.get(ti, [])),
                "wires": len(self.wires.get(ti, []))}

    def pack(self, ti: int, from_w: np.ndarray, ground) -> bytes | None:
        """rail.bin of tile `ti` (None if the tile has no rail). `from_w`: working -> tile frame;
        `ground(points tile frame (n, 3))` -> the tile's terrain height under them."""
        tracks = self.tracks.get(ti, [])
        switches = self.switches.get(ti, [])
        crossings = self.crossings.get(ti, [])
        supports = self.supports.get(ti, [])
        wires = self.wires.get(ti, [])
        if not (tracks or switches or crossings or supports or wires):
            return None
        out = [HEADER.pack(MAGIC, PART_VERSION, len(tracks), len(switches), len(crossings), len(supports), len(wires))]
        for p, pts, start in tracks:
            q = _apply(from_w, pts)
            out.append(TRACK.pack(p.track.tags.kind, p.bed, p.flags(), 0, p.track.tags.gauge, 0, len(q),
                                  p.track.way.osm_id, p.road if p.bed == EMBEDDED else 0, start))
            out.append(q.astype("<f4").tobytes())
        for s in switches:
            q = _apply(from_w, s.pos)[0]
            out.append(SWITCH.pack(s.kind, s.flags, s.gauge, 0, s.osm_id, *q, _heading_in(from_w, s.heading)))
        for c in crossings:
            q = _apply(from_w, c.pos)[0]
            out.append(CROSSING.pack(c.kind, c.flags, c.gauge, 0, c.osm_id, *q, _heading_in(from_w, c.track_heading),
                                     _heading_in(from_w, c.road_heading), c.road_width, 0.0))
        for s in supports:
            foot = _apply(from_w, s.foot)
            if not s.on_deck:
                foot[:, 1] = ground(foot)
            att = _apply(from_w, s.attach)[0]
            height = float(np.clip(att[1] - foot[0, 1] + s.top_above_attach, 0.0, 20.0))
            out.append(SUPPORT.pack(s.kind, 0, 0, 0, *foot[0], height, *att))
        for w, pts in wires:
            q = _apply(from_w, pts)
            out.append(WIRE.pack(w.kind, 0, 0, len(q), w.osm_id, w.system_height, 0.0))
            out.append(q.astype("<f4").tobytes())
        return b"".join(out)


def unpack(raw: bytes) -> dict:
    """Parse rail.bin (for tests and tools): lists of records as dicts."""
    magic, version, nt, ns, nc, nm, nw = HEADER.unpack_from(raw, 0)
    if magic != MAGIC or version != PART_VERSION:
        raise ValueError(f"not a rail.bin v{PART_VERSION}: {magic!r} v{version}")
    off = HEADER.size
    res: dict = {"tracks": [], "switches": [], "crossings": [], "supports": [], "wires": []}
    for _ in range(nt):
        kind, bed, flags, _r, gauge, _r2, n, osm, road, start = TRACK.unpack_from(raw, off)
        off += TRACK.size
        pts = np.frombuffer(raw, "<f4", n * 3, off).reshape(n, 3)
        off += n * 12
        res["tracks"].append({"kind": kind, "bed": bed, "flags": flags, "gauge": gauge, "osm_id": osm,
                              "road_osm_id": road, "start_m": start, "points": pts})
    for _ in range(ns):
        kind, flags, gauge, _r, osm, x, y, z, h = SWITCH.unpack_from(raw, off)
        off += SWITCH.size
        res["switches"].append({"kind": kind, "flags": flags, "gauge": gauge, "osm_id": osm,
                                "position": (x, y, z), "heading": h})
    for _ in range(nc):
        kind, flags, gauge, _r, osm, x, y, z, th, rh, rw, _r3 = CROSSING.unpack_from(raw, off)
        off += CROSSING.size
        res["crossings"].append({"kind": kind, "flags": flags, "gauge": gauge, "osm_id": osm, "position": (x, y, z),
                                 "track_heading": th, "road_heading": rh, "road_width": rw})
    for _ in range(nm):
        kind, flags, _r, osm, fx, fy, fz, h, ax, ay, az = SUPPORT.unpack_from(raw, off)
        off += SUPPORT.size
        res["supports"].append({"kind": kind, "flags": flags, "osm_id": osm, "foot": (fx, fy, fz), "height": h,
                                "attach": (ax, ay, az)})
    for _ in range(nw):
        kind, flags, _r, n, osm, sh, _r2 = WIRE.unpack_from(raw, off)
        off += WIRE.size
        pts = np.frombuffer(raw, "<f4", n * 3, off).reshape(n, 3)
        off += n * 12
        res["wires"].append({"kind": kind, "flags": flags, "track_osm_id": osm, "system_height": sh, "points": pts})
    if off != len(raw):
        raise ValueError(f"rail.bin has {len(raw) - off} trailing bytes")
    return res


# --- terrain ----------------------------------------------------------------------------------

def carve(terrain, lines: list[tuple[np.ndarray, np.ndarray, float]], protect: np.ndarray | None = None,
          keep: list[tuple[np.ndarray, float]] = ()) -> None:
    """Shape the terrain to the track beds: inside the flat half width the ground is set to the
    given level (ballast formation, or just below a grass/paved track); outside it blends back
    to the original ground with slopes of about 1:1.5 (at least over two samples). Cells in
    `protect` (road surfaces) and within the half width of a `keep` line (footways: centre
    line (m, 2), half width) are never changed."""
    h = terrain.h
    orig = h.astype(np.float64)
    s = terrain.spacing
    target = np.full(h.shape, np.nan)
    weight = np.zeros(h.shape)
    for pts, ys, half in lines:
        # The same reach in every tile (the per-cell blend limits the slope), so neighbours
        # shape their shared overlap samples identically.
        reach = half + max(MAX_BLEND, 2 * s) + s
        for (x, z), y in zip(pts, ys):
            c0 = max(int(np.floor((x - reach - terrain.min_x) / s)), 0)
            c1 = min(int(np.ceil((x + reach - terrain.min_x) / s)), h.shape[1] - 1)
            r0 = max(int(np.floor((z - reach - terrain.min_z) / s)), 0)
            r1 = min(int(np.ceil((z + reach - terrain.min_z) / s)), h.shape[0] - 1)
            if c0 > c1 or r0 > r1:
                continue
            cc, rr = np.meshgrid(np.arange(c0, c1 + 1), np.arange(r0, r1 + 1))
            d = np.hypot(terrain.min_x + cc * s - x, terrain.min_z + rr * s - z)
            blend = np.minimum(np.maximum(2 * s, 1.5 * np.abs(orig[rr, cc] - y)), MAX_BLEND)
            wgt = np.clip(1.0 - (d - half) / blend, 0.0, 1.0)
            sel = wgt > weight[rr, cc]
            weight[rr[sel], cc[sel]] = wgt[sel]
            target[rr[sel], cc[sel]] = y
    m = weight > 0
    if protect is not None:
        m &= ~protect
    if m.any():
        for pts, half in keep:
            for x, z in _densify(np.asarray(pts, float), s)[0]:
                c0 = max(int(np.floor((x - half - terrain.min_x) / s)), 0)
                c1 = min(int(np.ceil((x + half - terrain.min_x) / s)), h.shape[1] - 1)
                r0 = max(int(np.floor((z - half - terrain.min_z) / s)), 0)
                r1 = min(int(np.ceil((z + half - terrain.min_z) / s)), h.shape[0] - 1)
                if c0 > c1 or r0 > r1:
                    continue
                cc, rr = np.meshgrid(np.arange(c0, c1 + 1), np.arange(r0, r1 + 1))
                d = np.hypot(terrain.min_x + cc * s - x, terrain.min_z + rr * s - z)
                m[rr[d <= half + s / 2], cc[d <= half + s / 2]] = False
    h[m] = (orig[m] * (1 - weight[m]) + target[m] * weight[m]).astype(h.dtype)
