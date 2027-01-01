"""Bus/tram stops and street furniture: collected from OSM in one pass, placed beside the roads.

Stops: every `highway=bus_stop`, `public_transport=platform` (node or way) and tram platform
gets a pole (`bus_stop.pole`, or a regional variant such as `bus_stop.pole.linz_ag`, see
styles.py) on the kerb, facing the road; elements of one stop (same name within MERGE_DIST,
or anything within MERGE_NEAR, never across the road) merge; a stop position on the carriageway
(`public_transport=stop_position`, often also tagged `highway=bus_stop`) joins the platform of the
same name within POSITION_DIST and gets no pole of its own. A stop mapped on the carriageway is
moved to the kerb.
Its tags add furniture where nothing is mapped nearby: a shelter (`shelter=yes`), else a bench
(`bench=yes`), and a bin (`bin=yes`). Route stops of the built lines link their pole by OSM id.

Furniture mapped on its own (benches, bins, bollards, post boxes, bicycle parking, public
transport shelters) is placed where it is mapped, facing the nearest road (or its `direction`).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np
import osmium
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon

from .junctions import RoadLine, signal_direction
from .objects import GROUND, I64, Placed, heading_of
from .road_profile import int_tag
from .roadside import POLE_INSET, LineIndex, kerb_surface, roadside, travel_sign

MERGE_DIST = 30.0  # m: elements of a stop with the same name this close are one stop
MERGE_NEAR = 8.0  # m: any two stop elements this close are one stop
ROAD_REACH = 25.0  # m: a stop further from any road keeps its mapped orientation
LINK_DIST = 40.0  # m: a route stop links to a mapped pole of the same name this close
SAME_SIDE_ANGLE = math.radians(45)  # platforms facing their road more differently are at different roads
SHARE_DIST = 20.0  # m: route stops of one name without a platform share a pole this close (same side)
POSITION_DIST = 40.0  # m: a stop position joins a platform of the same name this close
POSITION_RANK = 4  # rank of stop positions (on the carriageway): only a pole if nothing else is mapped
FURNITURE_NEAR = 12.0  # m: mapped furniture this close to a stop replaces the generated one
FACE_REACH = 15.0  # m: furniture this close to a road faces it
BOLLARD_SPACING = 1.5  # m along a barrier=bollard way
MAX_BOLLARDS_PER_WAY = 200
ROUTE_TYPES = ("bus", "trolleybus", "tram", "minibus", "share_taxi")
SHELTER_LENGTH, SHELTER_DEPTH = 3.0, 1.4


@dataclass
class StopElement:
    kind: str  # "n" or "w"
    osm_id: int
    xz: np.ndarray
    tags: dict
    # Preference for the merged stop's position and tags: 0 bus_stop node, 1 platform node, 2 platform
    # way, POSITION_RANK stop position on the road.
    rank: int


@dataclass
class OsmFurniture:
    """What the object placers need from OSM (positions in the working frame)."""

    stops: list[StopElement] = field(default_factory=list)
    route_refs: dict[tuple[str, int], set[str]] = field(default_factory=dict)  # stop element -> line refs
    # Stop member (node id) of a route relation -> the platform member next to it in the relation.
    platform_of: dict[int, tuple[str, int]] = field(default_factory=dict)
    signs: list[tuple[int, np.ndarray, dict]] = field(default_factory=list)
    signal_directions: dict[int, str] = field(default_factory=dict)
    ped_signals: set[int] = field(default_factory=set)
    benches: list[tuple[np.ndarray, dict, np.ndarray | None]] = field(default_factory=list)  # pos, tags, axis
    bins: list[np.ndarray] = field(default_factory=list)
    bollards: list[np.ndarray] = field(default_factory=list)
    post_boxes: list[np.ndarray] = field(default_factory=list)
    bicycle_parking: list[tuple[np.ndarray, dict]] = field(default_factory=list)
    shelters: list[tuple[np.ndarray, float, float, np.ndarray | None]] = field(default_factory=list)  # pos, len, depth, axis
    places: dict[str, list[np.ndarray]] = field(default_factory=dict)  # named place nodes (city-limit signs)


_KEEP = ("name", "highway", "public_transport", "bus", "tram", "trolleybus", "train", "railway", "shelter", "bench", "bin",
         "departures_board", "kerb", "bus_bay", "tactile_paving", "operator", "network", "route_ref",
         "traffic_sign", "traffic_sign:direction", "direction", "maxspeed", "capacity")


def _tags(t) -> dict:
    return {k: t.get(k) for k in _KEEP if t.get(k) is not None}


def _underground(tags) -> bool:
    """Below street level or indoors: no street-level pole for it."""
    if tags.get("location") == "underground" or tags.get("indoor") == "yes" or tags.get("tunnel") == "yes":
        return True
    for key in ("level", "layer"):
        v = str(tags.get(key) or "").split(";")[0].strip()
        try:
            if float(v) < 0:
                return True
        except ValueError:
            pass
    return False


def is_stop(tags) -> bool:
    """A bus, trolleybus or tram stop at street level (not a railway platform, not underground)."""
    if _underground(tags):
        return False
    if tags.get("highway") == "bus_stop":
        return True
    road = any(tags.get(k) == "yes" for k in ("bus", "tram", "trolleybus"))
    if tags.get("railway") == "platform" or any(tags.get(k) == "yes" for k in ("train", "subway", "light_rail")):
        return road
    return tags.get("public_transport") == "platform"


def is_ped_signal(tags) -> bool:
    return tags.get("crossing") == "traffic_signals" or tags.get("crossing:signals") == "yes"


def is_stop_shelter(t) -> bool:
    """A way that is a stop's shelter: placed as a `bus_stop.shelter` object (unless it is the stop itself)."""
    return t.get("amenity") == "shelter" and t.get("shelter_type") == "public_transport" and not is_stop(t)


_AMENITIES = ("bench", "waste_basket", "post_box", "bicycle_parking", "shelter")
# Places a city-limit sign may name (anywhere in the extract: the town may lie outside the region).
PLACES = ("city", "town", "village", "hamlet", "suburb", "quarter", "neighbourhood", "isolated_dwelling")


def _relevant_node(t) -> bool:
    """Whether a node can contribute anything to the placers (cheap tag test)."""
    return (t.get("highway") in ("traffic_signals", "crossing", "stop", "give_way", "bus_stop")
            or t.get("place") in PLACES and "name" in t
            or "traffic_sign" in t or t.get("amenity") in _AMENITIES or t.get("barrier") == "bollard"
            or is_stop(t))


def collect(pbf: str, to_w, region_box) -> OsmFurniture:
    """One pass over the extract: everything the sign, signal and furniture placers read."""
    out = OsmFurniture()
    members: dict[tuple[str, int], set[str]] = {}

    def inside(xz) -> bool:
        return region_box.contains(Point(float(xz[0]), float(xz[1])))

    for o in osmium.FileProcessor(pbf, osmium.osm.NODE | osmium.osm.WAY | osmium.osm.RELATION).with_locations():
        t = o.tags
        if o.is_relation():
            if t.get("type") == "route" and t.get("route") in ROUTE_TYPES and t.get("ref"):
                ms = [(m.type, m.ref, m.role) for m in o.members]
                for i, (typ, ref, role) in enumerate(ms):
                    if typ in ("n", "w") and (role.startswith("platform") or role.startswith("stop")):
                        members.setdefault((typ, ref), set()).add(t.get("ref"))
                    if typ == "n" and role.startswith("stop") and ref not in out.platform_of:
                        for j in (i + 1, i - 1):  # the platform listed right after (or before) the stop
                            if 0 <= j < len(ms) and ms[j][2].startswith("platform") and ms[j][0] in ("n", "w"):
                                out.platform_of[ref] = (ms[j][0], ms[j][1])
                                break
            continue
        if o.is_node():
            if not o.location.valid() or len(t) == 0 or not _relevant_node(t):
                continue  # classify by tags first: projecting every tagged node is the slow part
            x, z = to_w(o.location.lon, o.location.lat)
            xz = np.array([float(x), float(z)])
            if t.get("highway") == "traffic_signals" and signal_direction(t):
                out.signal_directions[o.id] = signal_direction(t)
            if is_ped_signal(t) and t.get("highway") in ("crossing", "traffic_signals"):
                out.ped_signals.add(o.id)
            if t.get("place") in PLACES and t.get("name"):
                out.places.setdefault(t.get("name"), []).append(xz)
            if not inside(xz):
                continue
            if "traffic_sign" in t or t.get("highway") in ("stop", "give_way"):
                out.signs.append((o.id, xz, _tags(t)))
            if is_stop(t):
                rank = POSITION_RANK if t.get("public_transport") == "stop_position" else \
                    0 if t.get("highway") == "bus_stop" else 1
                out.stops.append(StopElement("n", o.id, xz, _tags(t), rank))
            a = t.get("amenity")
            if a == "bench":
                out.benches.append((xz, _tags(t), None))
            elif a == "waste_basket":
                out.bins.append(xz)
            elif a == "post_box":
                out.post_boxes.append(xz)
            elif a == "bicycle_parking":
                out.bicycle_parking.append((xz, _tags(t)))
            elif a == "shelter" and t.get("shelter_type") == "public_transport":
                out.shelters.append((xz, SHELTER_LENGTH, SHELTER_DEPTH, None))
            if t.get("barrier") == "bollard":
                out.bollards.append(xz)
            continue
        # Ways.
        relevant = is_stop(t) or t.get("amenity") in ("bench", "bicycle_parking") or t.get("barrier") == "bollard" or \
            is_stop_shelter(t)
        if not relevant:
            continue
        locs = [(n.lon, n.lat) for n in o.nodes if n.location.valid()]
        if len(locs) < 2:
            continue
        lo, la = np.array(locs).T
        x, z = to_w(lo, la)
        pts = np.column_stack([x, z]).astype(float)
        line = LineString(pts)
        closed = len(pts) >= 4 and np.allclose(pts[0], pts[-1])
        if not line.intersects(region_box):
            continue
        if is_stop(t):
            # A platform line: its middle; a platform area: its centre (halfway round the ring is a corner).
            poly = Polygon(pts) if closed else None
            mid = poly.centroid if poly is not None and poly.is_valid and poly.area > 0 else \
                line.interpolate(0.5, normalized=True)
            out.stops.append(StopElement("w", o.id, np.array([mid.x, mid.y]), _tags(t), 2))
        elif t.get("barrier") == "bollard":
            n = min(MAX_BOLLARDS_PER_WAY, int(line.length // BOLLARD_SPACING) + 1)
            for s in np.linspace(0.0, line.length, n):
                p = line.interpolate(float(s))
                out.bollards.append(np.array([p.x, p.y]))
        else:
            if closed:
                poly = Polygon(pts)
                if not poly.is_valid or poly.area <= 0:
                    continue
                c = poly.centroid
                rect = np.array(poly.minimum_rotated_rectangle.exterior.coords)[:4]
                e1, e2 = rect[1] - rect[0], rect[2] - rect[1]
                long_, short = (e1, e2) if np.linalg.norm(e1) >= np.linalg.norm(e2) else (e2, e1)
                axis = long_ / max(float(np.linalg.norm(long_)), 1e-9)
                pos, length, depth = np.array([c.x, c.y]), float(np.linalg.norm(long_)), float(np.linalg.norm(short))
            else:
                mid = line.interpolate(0.5, normalized=True)
                a, b = pts[0], pts[-1]
                axis = (b - a) / max(float(np.linalg.norm(b - a)), 1e-9)
                pos, length, depth = np.array([mid.x, mid.y]), float(line.length), SHELTER_DEPTH
            if not inside(pos):
                continue
            a = t.get("amenity")
            if a == "bench":
                out.benches.append((pos, _tags(t), axis))
            elif a == "bicycle_parking":
                out.bicycle_parking.append((pos, _tags(t)))
            else:
                out.shelters.append((pos, max(length, 1.0), max(depth, 0.8), axis))
    out.route_refs = members
    return out


def _natural(ref: str):
    return [(0, int(p), "") if p.isascii() and p.isdigit() else (1, 0, p) for p in re.split(r"([0-9]+)", ref)]


def _mode(tags: dict) -> str:
    tram = tags.get("tram") == "yes" or tags.get("railway") in ("platform", "tram_stop")
    bus = tags.get("bus") == "yes" or tags.get("highway") == "bus_stop"
    if tram and bus:
        return "bus;tram"
    return "tram" if tram else "bus"


@dataclass
class _Stop:
    elements: list[StopElement]
    route_stops: list[int] = field(default_factory=list)  # linked route stops (osm node ids), the first links
    own: tuple[float, float] | None = None
    travel: np.ndarray | None = None  # direction of the line's buses here (for a stop with no platform)

    @property
    def best(self) -> StopElement:
        return min(self.elements, key=lambda e: (e.rank, e.kind, e.osm_id))

    def tag(self, key):
        for e in sorted(self.elements, key=lambda e: (e.rank, e.kind, e.osm_id)):
            if key in e.tags:
                return e.tags[key]
        return None


def merge_stops(elements: list[StopElement], side_of=None, same_side=None,
                paired: dict[int, tuple[str, int]] | None = None) -> list[_Stop]:
    """Group the elements of one stop: the same name close together on the same side of the road,
    anything very close, and stop positions (on the road) with the nearest platform of their name.

    `side_of(xz) -> (road line, side) | None` tells the side of the road an element stands on;
    `same_side(a, b) -> bool | None` whether two elements stand on the same side of the same road
    (None: unknown); it also covers a road mapped as several ways. Without either, same-named
    elements further apart than MERGE_NEAR join only if the stop has no element of their rank yet
    (the platforms of both directions stay apart). `paired`: stop position (node id) -> the
    platform a route relation lists with it; the stop position joins that platform's stop
    within POSITION_DIST, whatever their names (OSM often leaves one of them unnamed)."""
    side_of = side_of or (lambda xz: None)
    paired = paired or {}
    stop_of: dict[tuple[str, int], int] = {}  # element -> index of its stop
    stops: list[_Stop] = []
    sides: list[list] = []
    cell = 2 * POSITION_DIST  # grid of the stops' elements, to skip far stops quickly
    grid: dict[tuple[int, int], list[int]] = {}  # cell -> stops with an element in it
    for e in sorted(elements, key=lambda e: (e.rank, e.kind, e.osm_id)):
        name = e.tags.get("name")
        es = side_of(e.xz) if e.rank != POSITION_RANK else None
        best, best_i, best_d = None, -1, math.inf
        cx, cz = int(math.floor(e.xz[0] / cell)), int(math.floor(e.xz[1] / cell))
        close = sorted({i for dx in (-1, 0, 1) for dz in (-1, 0, 1) for i in grid.get((cx + dx, cz + dz), ())})
        pi = stop_of.get(paired.get(e.osm_id)) if e.rank == POSITION_RANK and e.kind == "n" else None
        if pi is not None and min(float(np.linalg.norm(o.xz - e.xz)) for o in stops[pi].elements) <= POSITION_DIST:
            close = []  # its own platform, by the route relation
            best, best_i = stops[pi], pi
        for i in close:
            s = stops[i]
            d = min(float(np.linalg.norm(o.xz - e.xz)) for o in s.elements)
            if d >= best_d:
                continue
            same = bool(name) and name == s.tag("name")
            known = [x for x in sides[i] if x is not None and es is not None and x[0] == es[0]]
            if any(x[1] != es[1] for x in known):
                continue  # across the road
            plats = [o for o in s.elements if o.rank != POSITION_RANK]
            # Only the same-named merge beyond MERGE_NEAR asks which side (it is the costly test).
            if same_side is not None and e.rank != POSITION_RANK and plats and same and MERGE_NEAR < d <= MERGE_DIST:
                o = min(plats, key=lambda o: (float(np.linalg.norm(o.xz - e.xz)), o.osm_id))
                side = same_side(e.xz, o.xz)
                if side is False:  # (very close at a corner it is one stop whatever the roads)
                    continue
                if side:
                    known = known or [side]
            if e.rank == POSITION_RANK:
                ok = d <= MERGE_NEAR or same and d <= POSITION_DIST
            elif d <= MERGE_NEAR:
                ok = True
            else:
                ok = same and d <= MERGE_DIST and (bool(known) or all(o.rank != e.rank for o in s.elements))
            if ok:
                best, best_i, best_d = s, i, d
        if best is None:
            grid.setdefault((cx, cz), []).append(len(stops))
            stop_of[(e.kind, e.osm_id)] = len(stops)
            stops.append(_Stop([e]))
            sides.append([es])
        else:
            best.elements.append(e)
            stop_of[(e.kind, e.osm_id)] = best_i
            sides[best_i].append(es)
            cells = grid.setdefault((cx, cz), [])
            if best_i not in cells:  # a long stop stays findable from all its elements
                cells.append(best_i)
    return stops


def _facing_road(index: LineIndex, lines: list[RoadLine], xz, reach: float = FACE_REACH):
    """Facing towards the nearest road and the surface there, or None if no road is near."""
    near = index.nearest(xz, reach)
    if near is None:
        return None
    li, d, off = near
    ln = lines[li]
    _, _, left = ln.at(d)
    side = 1 if off >= 0 else -1
    return -side * left, kerb_surface(ln, side, abs(off) - ln.prof.width / 2)


def _compass(tags: dict):
    d = tags.get("direction")
    try:
        deg = float(d)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(deg):  # float() accepts "nan" and "inf"
        return None
    r = math.radians(deg)
    return np.array([math.sin(r), -math.cos(r)])  # compass bearing -> x east, z south


def _free(cls: str, xz, index, lines, params=None, tags=None, axis=None, scale: float = 1.0) -> Placed:
    facing = _compass(tags or {})
    surface = GROUND
    road = _facing_road(index, lines, xz)
    if road is not None:
        f, surface = road
        if facing is None:
            facing = f
            if axis is not None:  # long side along the axis, front towards the road
                n = np.array([axis[1], -axis[0]])
                facing = n if n @ f >= 0 else -n
    if facing is None:
        facing = np.array([0.0, -1.0]) if axis is None else np.array([axis[1], -axis[0]])
    return Placed(cls, float(xz[0]), float(xz[1]), heading_of(facing), surface, params or {}, scale)


def _same_side(index: LineIndex, lines: list[RoadLine], a, b) -> bool | None:
    """Whether two stop elements stand on the same side of one road: both face their nearest road
    the same way (within SAME_SIDE_ANGLE) and no road runs between them along it (a side street
    joining between them does not count). None if either is far from any road."""
    ta, tb = _facing_road(index, lines, a, ROAD_REACH), _facing_road(index, lines, b, ROAD_REACH)
    if ta is None or tb is None:
        return None
    if float(ta[0] @ tb[0]) < math.cos(SAME_SIDE_ANGLE):
        return False
    towards = ta[0] + tb[0]
    towards = towards / max(float(np.linalg.norm(towards)), 1e-9)
    return all(abs(float(t @ towards)) >= math.sin(SAME_SIDE_ANGLE) for _, t in index.crossings(a, b))


def _road_side(index: LineIndex, xz) -> tuple[int, int] | None:
    near = index.nearest(xz, ROAD_REACH)
    if near is None:
        return None
    li, _, off = near
    return (li, 1 if off > 0 else -1) if abs(off) > 1e-6 else None


def place_furniture(lines: list[RoadLine], osm: OsmFurniture,
                    route_stops: dict[int, tuple[str, np.ndarray, np.ndarray | None]],
                    pole_class, index: LineIndex | None = None) -> list[Placed]:
    """Stops (poles + generated furniture) and mapped street furniture, working frame.

    `route_stops`: osm id -> (name, x z, travel direction of the line there or None) of the stops of
    the built lines (tile.json stops); each links the pole of its platform (the platform member next
    to it in the route relation, else the stop it belongs to, else a same-named stop nearby on the
    right of the travel direction), or gets a pole of its own on the right-hand kerb.
    `pole_class(tags) -> class name` applies the regional pole style."""
    index = index or LineIndex(lines)
    stops = merge_stops(osm.stops, lambda xz: _road_side(index, xz), lambda a, b: _same_side(index, lines, a, b),
                        osm.platform_of)
    by_element = {(e.kind, e.osm_id): s for s in stops for e in s.elements}
    by_name: dict[str, list[_Stop]] = {}
    for s in stops:
        if s.tag("name"):
            by_name.setdefault(s.tag("name"), []).append(s)

    def on_right(c: _Stop, xz, travel) -> bool:
        if travel is None:
            return True
        v = c.best.xz - xz
        return float(v @ np.array([-travel[1], travel[0]])) >= 0.0  # right of (dx, dz) is (-dz, dx)

    served: list[_Stop] = []  # poles of route stops without a platform of their own

    for sid in sorted(route_stops):
        name, xz, travel = route_stops[sid]
        # Several lines (route relations, each with its own stop position) share one physical stop:
        # they all link the one pole of their platform.
        s = None
        for key in (osm.platform_of.get(sid), ("n", sid)):
            c = by_element.get(key) if key else None
            # A relation's platform far away is a mis-pairing (e.g. the previous stop's platform).
            if c is not None and c.best.rank != POSITION_RANK and \
                    float(np.linalg.norm(c.best.xz - xz)) <= LINK_DIST:
                s = c
                break
        if s is None:
            cands = [c for c in by_name.get(name, []) if c.best.rank != POSITION_RANK and
                     float(np.linalg.norm(c.best.xz - xz)) <= LINK_DIST and on_right(c, xz, travel)]
            s = min(cands, key=lambda c: (float(np.linalg.norm(c.best.xz - xz)), c.best.osm_id)) if cands else None
        if s is None:  # no platform mapped: the pole of another such stop of that name, same side, close by
            t = None if travel is None else np.asarray(travel, float)
            cands = [c for c in served if c.tag("name") == name and
                     float(np.linalg.norm(np.asarray(c.own) - xz)) <= SHARE_DIST and
                     (t is None or c.travel is None or float(t @ c.travel) > 0.0)]
            s = min(cands, key=lambda c: (float(np.linalg.norm(np.asarray(c.own) - xz)), c.route_stops[0])) \
                if cands else None
        if s is None:  # a pole at the stop position itself
            s = by_element.get(("n", sid))
            if s is None or s.route_stops:
                s = _Stop([StopElement("n", sid, np.asarray(xz, float), {"name": name} if name else {},
                                       POSITION_RANK)])
                stops.append(s)
            s.travel = None if travel is None else np.asarray(travel, float)
            served.append(s)
        if not s.route_stops:
            s.own = (float(xz[0]), float(xz[1]))
        s.route_stops.append(sid)

    mapped_benches = [p for p, _, _ in osm.benches]
    mapped_bins = list(osm.bins)
    mapped_shelters = [p for p, _, _, _ in osm.shelters]

    trees = {id(pts): cKDTree(np.array(pts)) for pts in (mapped_benches, mapped_bins, mapped_shelters) if pts}

    def near(pts, xz, r=FURNITURE_NEAR):
        tree = trees.get(id(pts))
        return tree is not None and bool(tree.query_ball_point(np.asarray(xz, float), r))

    out: list[Placed] = []
    for s in sorted(stops, key=lambda s: (s.best.kind, s.best.osm_id)):
        e = s.best
        xz = e.xz.copy()
        road = index.nearest(xz, ROAD_REACH)
        if road is not None:
            li, d, off = road
            ln = lines[li]
            half = ln.prof.width / 2
            side = 1 if off > 1e-6 else -1  # on the centre line: the right of the way direction
            if s.travel is not None:  # a route stop without a platform: right of the buses' travel
                _, _, left = ln.at(d)
                side = 1 if float(np.array([-s.travel[1], s.travel[0]]) @ left) > 0 else -1
            if abs(off) < half + 0.3:  # mapped on the carriageway: move to the kerb
                sp = roadside(ln, d, side, POLE_INSET)
                xz, surface = sp.xz, sp.surface
            else:
                surface = kerb_surface(ln, side, abs(off) - half)
            _, _, left = ln.at(d)
            towards_road = -side * left
            along = travel_sign(ln, side) * np.array([-left[1], left[0]])  # buses at this stop
        else:
            surface = GROUND
            towards_road = np.array([0.0, -1.0])
            along = np.array([1.0, 0.0])
        away = -towards_road
        tags = {}
        for k in ("name", "departures_board", "kerb", "bus_bay", "tactile_paving", "operator", "network",
                  "shelter", "bench", "bin", "route_ref", "highway", "public_transport", "bus", "tram", "railway"):
            v = s.tag(k)
            if v is not None:
                tags[k] = v
        refs = set()
        for el in s.elements:
            refs |= osm.route_refs.get((el.kind, el.osm_id), set())
        if tags.get("route_ref"):
            refs |= {r.strip() for r in re.split(r"[;,]", tags["route_ref"]) if r.strip()}
        params: dict = {"mode": _mode(tags), "timetable": 1}
        if tags.get("name"):
            params["name"] = tags["name"]
        if refs:
            params["lines"] = ";".join(sorted(refs, key=_natural))
        if tags.get("departures_board") not in (None, "no"):
            params["departures_board"] = tags["departures_board"]
        if tags.get("kerb"):
            params["kerb"] = tags["kerb"]
        if tags.get("bus_bay") in ("yes", "both", "left", "right"):
            params["bay"] = 1
        if tags.get("tactile_paving") in ("yes", "no"):
            params["tactile_paving"] = int(tags["tactile_paving"] == "yes")
        if s.route_stops:
            params["stop"] = I64(s.route_stops[0])
            if len(s.route_stops) > 1:  # every tile.json stop this pole serves (the game draws no other)
                params["stops"] = ";".join(str(r) for r in s.route_stops)
        own = s.own
        out.append(Placed(pole_class(tags), float(xz[0]), float(xz[1]), heading_of(towards_road), surface, params,
                          own=own))
        has_shelter = near(mapped_shelters, xz)
        if tags.get("shelter") == "yes" and not has_shelter:
            p = xz - along * 4.0 + away * (0.4 + SHELTER_DEPTH / 2)
            out.append(Placed("bus_stop.shelter", float(p[0]), float(p[1]), heading_of(towards_road), surface,
                              {"length": SHELTER_LENGTH, "depth": SHELTER_DEPTH}, own=own))
            has_shelter = True
        if tags.get("bench") == "yes" and not has_shelter and not near(mapped_benches, xz):
            p = xz - along * 3.0 + away * 0.9
            out.append(Placed("bench", float(p[0]), float(p[1]), heading_of(towards_road), surface,
                              {"length": 1.8}, own=own))
        if tags.get("bin") == "yes" and not near(mapped_bins, xz, 6.0):
            p = xz - along * 0.8 + away * 0.2
            out.append(Placed("waste_basket", float(p[0]), float(p[1]), heading_of(towards_road), surface, own=own))

    for p, tags, axis in osm.benches:
        out.append(_free("bench", p, index, lines, {"length": 1.8}, tags, axis))
    for p in osm.bins:
        out.append(_free("waste_basket", p, index, lines))
    for p in osm.post_boxes:
        out.append(_free("post_box", p, index, lines))
    for p, tags in osm.bicycle_parking:
        cap = int_tag(tags.get("capacity"), 1, 9999)
        out.append(_free("bicycle_parking", p, index, lines, {"capacity": cap} if cap else {}, tags))
    for p, length, depth, axis in osm.shelters:
        out.append(_free("bus_stop.shelter", p, index, lines, {"length": round(length, 2), "depth": round(depth, 2)},
                         axis=axis))
    for p in osm.bollards:
        out.append(_free("bollard", p, index, lines))
    return out
