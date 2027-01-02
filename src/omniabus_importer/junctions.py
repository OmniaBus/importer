"""Junction polygons: where roads meet, trim them back and fill the junction with one surface.

Roads are ribbons swept along their centre lines. Left alone, the ribbons of a junction
overlap (z-fighting) or leave wedge-shaped gaps, and kerbs, sidewalks and markings run
across the other roads. Instead, every road at a junction node is cut back by a setback
(from the road widths, the angles between them and the kerb radius) and the junction area
gets its own polygon: the trimmed road ends joined by rounded kerb corners. Kerbs and
sidewalks follow those corners; markings stop at the junction edge unless they belong to
the priority road. Marked pedestrian crossings and stop lines are returned as paint strips.

Coordinates are tile x, z (Godot: z points south). The left of a direction (dx, dz) is
(dz, -dx), as in tile_build; angles are counted counter-clockwise seen from above.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.geometry import Polygon

from .road_profile import SIDEWALK_WIDTH, RoadProfile

MIN_SETBACK = 1.5  # m, road ends stay at least this far from the junction node
MAX_SETBACK = 30.0  # m, acute junctions would otherwise eat whole roads
MAX_TANGENT = 12.0  # m, longest straight-to-arc distance of a kerb corner
STRAIGHT_TOL = math.radians(10)  # corners within 180 deg - this get no kerb arc
OUTER_EPS = math.radians(0.5)  # corners wider than 180 deg + this follow the outer bend
JOIN_ANGLE = math.radians(30)  # two ways meeting at a sharper bend form a junction
JOIN_WIDTH = 1.0  # m of carriageway width change that makes a two-way node a junction
ARC_STEP = math.radians(15)
PRIORITY_ANGLE = math.radians(35)  # max bend of a priority road through a junction

# Pedestrian crossings (Austrian "Schutzweg"): stripes parallel to the traffic.
ZEBRA_LENGTH = 3.0  # m along the road
ZEBRA_BAR = 0.5  # m stripe width
ZEBRA_PITCH = 1.0  # m stripe + gap
STOP_LINE_WIDTH = 0.5
SIGNAL_REACH = 40.0  # m, traffic lights this far up an arm belong to the junction
EDGE_INSET = 0.25  # m, paint keeps off the kerb


def kerb_radius(rank: int) -> float:
    """Kerb corner radius (m) from the class (draw rank) of the smaller road at the corner."""
    if rank >= 6:  # primary and above
        return 8.0
    if rank == 5:  # tertiary
        return 6.0
    if rank >= 3:  # links, unclassified, residential, busways
        return 5.0
    return 3.0  # living streets, service roads


def crossing_marking(tags, way: bool = False) -> bool | None:
    """Road paint of a pedestrian crossing: True (marked), False (explicitly unmarked) or None
    (not a crossing, or not said). Nodes need highway=crossing, ways (`way=True`)
    footway=crossing or cycleway=crossing. A node with None defers to its crossing way."""
    if way:
        if tags.get("footway") != "crossing" and tags.get("cycleway") != "crossing":
            return None
    elif tags.get("highway") != "crossing":
        return None
    if tags.get("crossing:markings") is not None:
        return tags.get("crossing:markings") != "no"
    if tags.get("crossing") in ("unmarked", "no", "informal"):
        return False
    # In Austria signalled crossings are painted as well.
    if tags.get("crossing") in ("zebra", "marked", "uncontrolled", "traffic_signals") or \
            tags.get("crossing_ref") == "zebra":
        return True
    return None


def is_marked_crossing(tags, way: bool = False) -> bool:
    return crossing_marking(tags, way) is True


# traffic_signals=* values that stop no general traffic: dark emergency-vehicle signals, flashing
# amber, tram-only signals and railway level-crossing lights.
NOT_FOR_TRAFFIC = ("emergency", "blinker", "tram_priority", "level_crossing")


def is_vehicle_signal(tags) -> bool:
    """A highway=traffic_signals node that stops road traffic."""
    return tags.get("highway") == "traffic_signals" and tags.get("traffic_signals") not in NOT_FOR_TRAFFIC


def signal_direction(tags) -> str | None:
    """The direction of travel along the way a traffic signal applies to: "forward",
    "backward", or None (both, or not tagged)."""
    d = tags.get("traffic_signals:direction") or tags.get("direction")
    return d if d in ("forward", "backward") else None


def applies_to(direction: str | None, travel: int) -> bool:
    """Whether a signal tagged `direction` stops traffic travelling `travel` (+1 along the way)."""
    return direction is None or (1 if direction == "forward" else -1) == travel


def _left(d: np.ndarray) -> np.ndarray:
    return np.array([d[1], -d[0]])


def _angle(d: np.ndarray) -> float:
    return math.atan2(-d[1], d[0]) % (2 * math.pi)


@dataclass
class RoadLine:
    """A drivable way: its OSM nodes (`xz` positions) and densified centre line with heights."""

    nodes: list[int]
    xz: np.ndarray
    pts: np.ndarray
    ys: np.ndarray
    prof: RoadProfile
    bridge: bool = False  # not draped on the ground: a bridge or a tunnel
    tunnel: bool = False  # of those, a tunnel (underground over its whole length)

    def __post_init__(self):
        keep = np.concatenate([[True], np.linalg.norm(np.diff(self.pts, axis=0), axis=1) > 1e-6])
        self.pts, self.ys = self.pts[keep], self.ys[keep]
        self.dist = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(self.pts, axis=0), axis=1))])
        self.node_dist = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(self.xz, axis=0), axis=1))])

    @property
    def length(self) -> float:
        return float(self.dist[-1])

    def at(self, d: float, side: int = 1) -> tuple[np.ndarray, float, np.ndarray]:
        """Position, height and unit left vector at distance `d`. The direction is the one of
        the segment just after (`side` 1) or before (`side` -1) the point, so it matches the
        first/last segment of a ribbon piece starting/ending there."""
        d = float(np.clip(d, 0.0, self.length))
        p = np.array([np.interp(d, self.dist, self.pts[:, 0]), np.interp(d, self.dist, self.pts[:, 1])])
        y = float(np.interp(d, self.dist, self.ys))
        i = int(np.searchsorted(self.dist, d, side="right" if side > 0 else "left")) - 1
        i = int(np.clip(i, 0, len(self.pts) - 2))
        t = self.pts[i + 1] - self.pts[i]
        return p, y, _left(t / np.linalg.norm(t))


@dataclass
class Piece:
    """Part of a road line left between junction cuts."""

    d0: float
    d1: float
    pts: np.ndarray
    ys: np.ndarray


def split_line(line: RoadLine, cuts: list[tuple[float, float]]) -> list[Piece]:
    """The parts of `line` outside the (sorted, non-overlapping) `cuts` intervals."""
    keep, start = [], 0.0
    for a, b in cuts:
        if a > start:
            keep.append((start, a))
        start = max(start, b)
    if start < line.length:
        keep.append((start, line.length))
    pieces = []
    for d0, d1 in keep:
        if d1 - d0 < 0.05:
            continue
        inner = (line.dist > d0 + 1e-3) & (line.dist < d1 - 1e-3)
        dd = np.concatenate([[d0], line.dist[inner], [d1]])
        pts = np.column_stack([np.interp(dd, line.dist, line.pts[:, 0]), np.interp(dd, line.dist, line.pts[:, 1])])
        pieces.append(Piece(d0, d1, pts, np.interp(dd, line.dist, line.ys)))
    return pieces


def offset_normals(pts: np.ndarray) -> np.ndarray:
    """Left vectors of a polyline, mitred at the vertices so a band offset along them keeps its width."""
    seg = np.diff(pts, axis=0)
    seg /= np.maximum(np.linalg.norm(seg, axis=1, keepdims=True), 1e-9)
    lefts = np.column_stack([seg[:, 1], -seg[:, 0]])
    out = np.empty((len(pts), 2))
    out[0], out[-1] = lefts[0], lefts[-1]
    for k in range(1, len(pts) - 1):
        m = lefts[k - 1] + lefts[k]
        n = np.linalg.norm(m)
        if n < 1e-6:  # folds back on itself
            out[k] = lefts[k]
            continue
        m /= n
        out[k] = m / max(float(m @ lefts[k]), 1 / 3)  # mitre, at most 3x long
    return out


@dataclass
class Arm:
    """One road leaving a junction node."""

    line: int
    forward: bool  # runs along the line direction (away from the node)
    d0: float  # node position along the line
    direction: np.ndarray  # unit vector away from the node
    half: float  # carriageway half width
    sidewalk_left: bool  # seen looking away from the node
    sidewalk_right: bool
    rank: int
    limit: float = 0.0  # longest setback before meeting the next junction or the line end
    setback: float = 0.0
    signal: float | None = None  # distance out to a traffic signal on the approach
    stop: float | None = None  # distance out to where inbound traffic stops (signal or give-way), if it must

    def along(self, t: float) -> float:
        """Line distance of the point `t` metres out along the arm."""
        return self.d0 + t if self.forward else self.d0 - t


@dataclass
class Strip:
    """A paint band on a road line: between distances d0 < d1 and lateral offsets o1 < o2
    (left of the line direction positive)."""

    line: int
    d0: float
    d1: float
    o1: float
    o2: float


@dataclass
class Junction:
    node: int
    centre: np.ndarray
    height: float
    arms: list[Arm]
    signals: bool = False
    bridge: bool = False  # a bridge arrives here: the ground below is not shaped
    outline: np.ndarray | None = None  # (n, 2), counter-clockwise seen from above
    outline_y: np.ndarray | None = None
    # Kerb lines (points, heights), carriageway on their left; the sidewalk lies on the right.
    kerbs: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)
    kerb_banks: list[np.ndarray] = field(default_factory=list)  # per kerb point, set on a plane junction
    polygon: Polygon | None = None
    # Cut edges (right end, left end, road height): where the trimmed roads meet the junction.
    cut_edges: list[tuple[np.ndarray, np.ndarray, float]] = field(default_factory=list)

    def surface(self) -> tuple[np.ndarray, np.ndarray]:
        """Triangles of the junction area: vertices (n, 3) as x, y, z and faces facing up."""
        ring = self.outline
        # Fan from the node (keeps the node height in the middle) when every triangle is
        # proper; otherwise a constrained Delaunay triangulation of the outline.
        a = ring - self.centre
        b = np.roll(ring, -1, axis=0) - self.centre
        if np.all(a[:, 1] * b[:, 0] - a[:, 0] * b[:, 1] > 1e-9) and self.polygon.equals(Polygon(ring)):
            verts = np.vstack([[self.centre[0], self.height, self.centre[1]],
                               np.column_stack([ring[:, 0], self.outline_y, ring[:, 1]])])
            n = len(ring)
            k = np.arange(n)
            faces = np.column_stack([np.zeros(n, int), 1 + (k + 1) % n, 1 + k])
            return verts, _faces_up(verts, faces)
        known = {(round(x, 6), round(z, 6)): y for (x, z), y in zip(ring, self.outline_y)}
        tris = shapely.constrained_delaunay_triangles(self.polygon)
        verts, faces, index = [], [], {}
        for tri in tris.geoms:
            f = []
            for x, z in list(tri.exterior.coords)[:3]:
                key = (round(x, 6), round(z, 6))
                if key not in index:
                    index[key] = len(verts)
                    y = known.get(key)
                    if y is None:  # vertex created while repairing the outline
                        w = 1.0 / np.maximum(np.linalg.norm(ring - [x, z], axis=1), 1e-6) ** 2
                        y = float(w @ self.outline_y / w.sum())
                    verts.append([x, y, z])
                f.append(index[key])
            faces.append(f)
        verts = np.array(verts)
        return verts, _faces_up(verts, np.array(faces))


def _faces_up(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    ny = (b[:, 2] - a[:, 2]) * (c[:, 0] - a[:, 0]) - (b[:, 0] - a[:, 0]) * (c[:, 2] - a[:, 2])
    faces = faces.copy()
    flip = ny < 0
    faces[flip] = faces[flip][:, [0, 2, 1]]
    return faces[np.abs(ny) > 1e-12]


@dataclass
class Layout:
    junctions: list[Junction] = field(default_factory=list)
    cuts: dict[int, list[tuple[float, float]]] = field(default_factory=dict)  # per line: no ribbon here
    joins: set[int] = field(default_factory=set)  # nodes where ways simply continue
    mark_gaps: dict[int, list[tuple[float, float]]] = field(default_factory=dict)  # no lane/centre lines
    edge_gaps: dict[int, list[tuple[float, float]]] = field(default_factory=dict)  # no edge lines
    zebras: list[Strip] = field(default_factory=list)
    stop_lines: list[Strip] = field(default_factory=list)

    def carve_lines(self) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """(points, heights, half width) for road_network.carve: the outline of every junction
        (wide enough for its corner sidewalks) and its centre. Junctions at bridges are left out."""
        out = []
        for j in self.junctions:
            if j.bridge:
                continue
            ring = np.vstack([j.outline, j.outline[:1]])
            ry = np.concatenate([j.outline_y, j.outline_y[:1]])
            pts, ys = [ring[0]], [ry[0]]
            for k in range(len(ring) - 1):
                n = max(1, int(math.ceil(np.linalg.norm(ring[k + 1] - ring[k]) / 1.0)))
                t = np.arange(1, n + 1) / n
                pts.extend(ring[k] + (ring[k + 1] - ring[k]) * t[:, None])
                ys.extend(ry[k] + (ry[k + 1] - ry[k]) * t)
            out.append((np.array(pts), np.array(ys), SIDEWALK_WIDTH + 0.5 if j.kerbs else 0.5))
            out.append((j.centre[None, :], np.array([j.height]), max(a.half for a in j.arms)))
        return out


def _merge(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def _arms_at(lines: list[RoadLine], occ: list[tuple[int, int]], centre: np.ndarray) -> list[Arm]:
    arms = []
    for li, k in occ:
        ln = lines[li]
        d0 = float(ln.node_dist[k])
        for forward in (True, False):
            avail = ln.length - d0 if forward else d0
            if avail < 0.1:
                continue
            p, _, _ = ln.at(d0 + min(3.0, avail) * (1 if forward else -1))
            d = p - centre
            n = np.linalg.norm(d)
            if n < 1e-6:
                continue
            pr = ln.prof
            arms.append(Arm(li, forward, d0, d / n, pr.width / 2,
                            pr.sidewalk_left if forward else pr.sidewalk_right,
                            pr.sidewalk_right if forward else pr.sidewalk_left, pr.rank))
    return arms


def _is_junction(arms: list[Arm], occ: list[tuple[int, int]]) -> bool:
    if len(arms) >= 3:
        return True
    if len(arms) < 2 or len(occ) < 2:  # end of a way, or a bend inside one way
        return False
    a, b = arms
    bend = math.acos(float(np.clip(-(a.direction @ b.direction), -1.0, 1.0)))
    return bend > JOIN_ANGLE or abs(a.half - b.half) * 2 > JOIN_WIDTH


def _limit(lines: list[RoadLine], arm: Arm, node: int, k: int, is_junction) -> float:
    """Longest setback: half the way to the next junction on the line, else up to its end."""
    ln = lines[arm.line]
    ks = range(k + 1, len(ln.nodes)) if arm.forward else range(k - 1, -1, -1)
    for k2 in ks:
        if is_junction(ln.nodes[k2]):
            return 0.5 * abs(float(ln.node_dist[k2]) - arm.d0)
    end = ln.length - arm.d0 if arm.forward else arm.d0
    return max(end - 0.5, 0.0)


def walk_out(lines: list[RoadLine], occ: dict[int, list[tuple[int, int]]], li: int, k: int, forward: bool,
             reach: float, is_junction):
    """The nodes out along a road from node `k` of line `li` (`forward`: in the line direction),
    up to `reach` metres and before the next junction, continuing through way joins (a node
    where exactly one other way starts or ends): (distance, node id, travel sign along the
    node's way of the traffic driving back in towards the start, (line index, distance along
    that line) of the node)."""
    total, seen = 0.0, {li}
    while True:
        ln = lines[li]
        base = float(ln.node_dist[k])
        ks = range(k + 1, len(ln.nodes)) if forward else range(k - 1, -1, -1)
        inbound = -1 if forward else 1
        d = total
        for k2 in ks:
            d = total + abs(float(ln.node_dist[k2]) - base)
            nid = ln.nodes[k2]
            if d > reach or is_junction(nid):
                return
            yield d, nid, inbound, (li, float(ln.node_dist[k2]))
        end = ln.nodes[-1] if forward else ln.nodes[0]
        here = occ.get(end, [])
        nxt = [(l2, k2) for l2, k2 in here if l2 not in seen and k2 in (0, len(lines[l2].nodes) - 1)]
        if len(here) != 2 or len(nxt) != 1 or lines[nxt[0][0]].bridge != ln.bridge:
            return
        li, k = nxt[0]
        forward, total = k == 0, d
        seen.add(li)


def _signal(lines: list[RoadLine], occ, arm: Arm, k: int, signals, is_junction, directions) -> float | None:
    """Distance out along the arm to the first traffic-signal node before the next junction
    that stops the traffic driving in towards the junction (OSM often maps the lights on the
    approach, not on the junction node, and often on the next way; a light tagged for the
    other direction stops the traffic leaving the junction)."""
    for d, nid, inbound, _ in walk_out(lines, occ, arm.line, k, arm.forward, SIGNAL_REACH, is_junction):
        if nid in signals and applies_to(directions.get(nid), inbound):
            return d
    return None


def _corner(a: Arm, b: Arm) -> tuple[float, float] | None:
    """Where the left edge of `a` meets the right edge of `b`: distances (t along a, s along b)."""
    la, lb = _left(a.direction), _left(b.direction)
    m = np.column_stack([a.direction, -b.direction])
    if abs(np.linalg.det(m)) < 1e-6:
        return None
    t, s = np.linalg.solve(m, -b.half * lb - a.half * la)
    return float(t), float(s)


def _arc(c: np.ndarray, da: np.ndarray, db: np.ndarray, theta: float, tl: float) -> np.ndarray:
    """Kerb arc tangent to the edge through corner `c` along `da` and the one along `db`,
    `tl` metres from the corner: points from the tangent point on `da` to the one on `db`."""
    r = tl * math.tan(theta / 2)
    bis = (da + db) / np.linalg.norm(da + db)
    o = c + bis * (r / math.sin(theta / 2))
    p0, p1 = c + da * tl - o, c + db * tl - o
    a0, a1 = math.atan2(p0[1], p0[0]), math.atan2(p1[1], p1[0])
    sweep = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi  # short way round
    n = max(2, int(math.ceil(abs(sweep) / ARC_STEP)))
    ang = a0 + sweep * np.arange(n + 1) / n
    return o + r * np.column_stack([np.cos(ang), np.sin(ang)])


def _layout(j: Junction, lines: list[RoadLine]) -> None:
    arms = sorted(j.arms, key=lambda a: _angle(a.direction))
    j.arms = arms
    n = len(arms)
    pairs = []
    for i in range(n):
        a, b = arms[i], arms[(i + 1) % n]
        theta = (_angle(b.direction) - _angle(a.direction)) % (2 * math.pi)
        pairs.append((a, b, theta, _corner(a, b)))

    def demands(tls):
        need = {id(a): [MIN_SETBACK] for a in arms}
        if n == 2 and abs(arms[0].half - arms[1].half) * 2 > JOIN_WIDTH:  # taper between widths
            taper = MIN_SETBACK + 2 * abs(arms[0].half - arms[1].half)
            need[id(arms[0])].append(taper)
            need[id(arms[1])].append(taper)
        for (a, b, theta, c), tl in zip(pairs, tls):
            if tl is not None:
                need[id(a)].append(c[0] + tl)
                need[id(b)].append(c[1] + tl)
        for a in arms:
            a.setback = float(np.clip(max(need[id(a)]), 0.0, min(a.limit, MAX_SETBACK)))

    # Pass 1 with the full kerb radius, pass 2 with the tangent lengths that fit the setbacks.
    tls = []
    for a, b, theta, c in pairs:
        if c is None or theta >= math.pi - STRAIGHT_TOL or theta < 1e-3:
            tls.append(None)
        else:
            tls.append(min(kerb_radius(min(a.rank, b.rank)) / math.tan(theta / 2), MAX_TANGENT))
    demands(tls)
    tls = [None if tl is None else min(tl, a.setback - c[0], b.setback - c[1])
           for (a, b, _, c), tl in zip(pairs, tls)]
    demands([None if tl is None else max(tl, 0.0) for tl in tls])

    outline, heights = [], []
    for (a, b, theta, c), tl in zip(pairs, tls):
        ln = lines[a.line]
        p, y, left = ln.at(a.along(a.setback), 1 if a.forward else -1)
        side = left if a.forward else -left
        la, ra = p + side * a.half, p - side * a.half
        j.cut_edges.append((ra, la, y))
        lnb = lines[b.line]
        pb, yb, leftb = lnb.at(b.along(b.setback), 1 if b.forward else -1)
        rb = pb - (leftb if b.forward else -leftb) * b.half
        kerb = True
        if tl is not None and tl >= 0.25:  # rounded corner
            corner = j.centre + a.half * _left(a.direction) + c[0] * a.direction
            between = _arc(corner, a.direction, b.direction, theta, tl)
        elif tl is not None and c[0] <= a.setback + 1e-6 and c[1] <= b.setback + 1e-6:  # sharp corner
            between = [j.centre + a.half * _left(a.direction) + c[0] * a.direction]
        elif tl is not None or (c is None and theta < math.pi / 2):  # roads overlap: plain edge, no kerb
            between, kerb = [], False
        elif theta > math.pi + OUTER_EPS:  # outer corner: mitre if close enough, else the edges at the node
            m = None if c is None else j.centre + a.half * _left(a.direction) + c[0] * a.direction
            if m is not None and np.linalg.norm(m - j.centre) <= 3 * max(a.half, b.half):
                between = [m]
            else:  # nearly straight: a chord between the cut ends would cut off the outer bend
                between = [j.centre + a.half * _left(a.direction), j.centre - b.half * _left(b.direction)]
        else:  # straight on (a chord also tapers between different widths)
            between = []
        path = [la, *between, rb]
        clean = [path[0]]
        for q in path[1:]:
            if np.linalg.norm(q - clean[-1]) > 0.05:
                clean.append(q)
        if np.linalg.norm(clean[-1] - rb) > 1e-9:
            clean[-1] = rb
        path = np.array(clean)
        seg = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
        py = y + (yb - y) * seg / max(seg[-1], 1e-9)
        if kerb and len(path) >= 2 and (a.sidewalk_left or b.sidewalk_right):
            j.kerbs.append((path, py))
        outline += [ra, *path[:-1]]
        heights += [y, *py[:-1]]
    outline, heights = np.array(outline), np.array(heights)
    # The corners above assume straight arms; the real (possibly curved) roads between the
    # node and their cut ends are added as strips, so no gap opens beside a curved arm.
    known = [(outline, heights)]
    parts = [shapely.make_valid(Polygon(outline))]
    for a in arms:
        strip = _arm_strip(lines[a.line], a, j.centre)
        if strip is not None:
            known.append(strip)
            parts.append(shapely.make_valid(Polygon(strip[0])))
    merged = shapely.union_all(parts)
    polys = [g for g in getattr(merged, "geoms", [merged]) if isinstance(g, Polygon) and not g.is_empty]
    if not polys:
        j.outline, j.outline_y, j.polygon = outline, heights, Polygon()
        return
    _adopt(j, Polygon(max(polys, key=lambda g: g.area).exterior), known)


def _adopt(j: Junction, poly: Polygon, known: list[tuple[np.ndarray, np.ndarray]], seam=None) -> None:
    """Make `poly` the junction outline (counter-clockwise from above); vertex heights come
    from the `known` (points, heights) where they match, else from the `seam` surfaces
    (neighbours it was cut against), else blend the nearby ones."""
    ring = np.array(poly.exterior.coords)[:-1]
    a, b = ring, np.roll(ring, -1, axis=0)
    if np.sum(a[:, 1] * b[:, 0] - a[:, 0] * b[:, 1]) < 0:  # keep counter-clockwise from above
        ring = ring[::-1]
    kp = np.vstack([p for p, _ in known])
    ky = np.concatenate([y for _, y in known])
    ys = np.empty(len(ring))
    on_seam = seam.height(ring) if seam is not None else np.full(len(ring), np.nan)
    for i, q in enumerate(ring):
        d = np.linalg.norm(kp - q, axis=1)
        k = int(np.argmin(d))
        if d[k] < 1e-6:
            ys[i] = ky[k]
        elif not np.isnan(on_seam[i]):  # on the neighbour's edge: match its surface
            ys[i] = on_seam[i]
        elif (y := _on_edges(q, known)) is not None:  # where a strip meets the corners
            ys[i] = y
        else:  # last resort: blend the nearby heights
            w = 1.0 / np.maximum(d, 1e-6) ** 2
            ys[i] = float(w @ ky / w.sum())
    for a, b, y in j.cut_edges:  # the trimmed road ends there, flat across: match it exactly
        ab = b - a
        t = (ring - a) @ ab / max(float(ab @ ab), 1e-12)
        on = np.linalg.norm(a + np.outer(np.clip(t, 0.0, 1.0), ab) - ring, axis=1) < 1e-4
        ys[on] = y
    in_nb = ~np.isnan(on_seam)  # inside a neighbour the road is cut away too: its surface wins
    ys[in_nb] = on_seam[in_nb]
    j.outline, j.outline_y, j.polygon = ring, ys, Polygon(ring)


def _on_edges(q: np.ndarray, known: list[tuple[np.ndarray, np.ndarray]], tol: float = 1e-4) -> float | None:
    """Height at `q` interpolated along an edge of a known closed ring it lies on, or None.

    `known[0]` is the corner outline, the rest are curved-arm strips. A vertex created by the
    union lies on two edges at once; road-derived edges win: strip edges first, then edges
    that are flat across (cut edges carry the road height), then the closest."""
    best = None
    for ring, (pts, ys) in enumerate(known):
        a, b = pts, np.roll(pts, -1, axis=0)
        ab = b - a
        t = np.clip(np.einsum("ij,ij->i", q - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12), 0.0, 1.0)
        d = np.linalg.norm(a + ab * t[:, None] - q, axis=1)
        yb = np.roll(ys, -1)
        for k in np.nonzero(d <= tol)[0]:
            rank = (0 if ring > 0 else 1 if abs(yb[k] - ys[k]) < 1e-9 else 2, d[k])
            if best is None or rank < best[0]:
                best = (rank, float(ys[k] + (yb[k] - ys[k]) * t[k]))
    return None if best is None else best[1]


def _arm_strip(ln: RoadLine, arm: Arm, centre: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Outline (points, heights) of a curved road between the node and the arm's cut end,
    built like a ribbon piece so its edges meet the trimmed road exactly. None for arms that
    run straight (the corners already follow them; tapers between widths stay)."""
    d0, d1 = sorted((arm.d0, arm.along(arm.setback)))
    pieces = split_line(ln, [(-1.0, d0), (d1, ln.length + 1.0)])
    if not pieces:
        return None
    p, y = pieces[0].pts, pieces[0].ys
    rel = p - centre
    if np.max(np.abs(rel[:, 0] * arm.direction[1] - rel[:, 1] * arm.direction[0])) < 0.05:
        return None
    tang = np.zeros_like(p)
    tang[1:-1] = p[2:] - p[:-2]
    tang[0] = p[1] - p[0]
    tang[-1] = p[-1] - p[-2]
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
    left = np.column_stack([tang[:, 1], -tang[:, 0]]) * arm.half
    return np.vstack([p + left, (p - left)[::-1]]), np.concatenate([y, y[::-1]])


def _separate(junctions: list[Junction]) -> None:
    """Junctions close together may reach into each other (corners, curved arms): cut the
    shared area out of the later one so no two surfaces are stacked."""
    if len(junctions) < 2:
        return
    tree = shapely.STRtree([j.polygon for j in junctions])
    a_idx, b_idx = tree.query([j.polygon for j in junctions], predicate="intersects")
    for i in np.unique(a_idx):
        earlier = [int(k) for k in b_idx[a_idx == i] if k < i]
        if not earlier:
            continue
        j = junctions[i]
        others = shapely.union_all([junctions[k].polygon for k in earlier])
        if j.polygon.intersection(others).area < 0.01:
            continue
        rest = shapely.make_valid(j.polygon.difference(others))
        parts = [g for g in getattr(rest, "geoms", [rest]) if isinstance(g, Polygon) and not g.is_empty]
        if not parts:
            continue
        _adopt(j, Polygon(max(parts, key=lambda g: g.area).exterior), [(j.outline, j.outline_y)],
               Surfaces([junctions[k] for k in earlier]))


def _priority(j: Junction) -> set[int]:
    """Arms (by id) of a road running through the junction that ranks above all the others."""
    top = max(a.rank for a in j.arms)
    best = [a for a in j.arms if a.rank == top]
    if len(best) != 2 or len(j.arms) < 3:
        return set()
    a, b = best
    if math.acos(float(np.clip(-(a.direction @ b.direction), -1.0, 1.0))) > PRIORITY_ANGLE:
        return set()
    return {id(a), id(b)}


def _inbound(line: RoadLine, forward: bool) -> tuple[float, float] | None:
    """Lateral range (line-left offsets) of the lanes heading towards a node from an arm."""
    pr = line.prof
    half = pr.width / 2 - EDGE_INSET
    if pr.oneway:  # traffic runs along the line (against it for oneway=-1)
        return None if forward != pr.oneway_reverse else (-half, half)
    centre = pr.centre_offset
    # Arm along the line: traffic towards the node drives against the line, on its left.
    return (centre, half) if forward else (-half, centre)


def build_junctions(lines: list[RoadLine], crossings: set[int] = frozenset(),
                    signals: set[int] = frozenset(), signal_directions: dict[int, str] | None = None) -> Layout:
    """Junction polygons, road cuts and paint for a road network.

    `crossings`: node ids of marked pedestrian crossings; `signals`: node ids with traffic lights;
    `signal_directions`: "forward"/"backward" (along its way) of the signals tagged with one.
    """
    signal_directions = signal_directions or {}
    occ: dict[int, list[tuple[int, int]]] = {}
    for li, ln in enumerate(lines):
        for k, nid in enumerate(ln.nodes):
            occ.setdefault(nid, []).append((li, k))
    layout = Layout()
    node_arms: dict[int, list[Arm]] = {}
    for nid, o in occ.items():
        if len(o) < 2 and 0 < o[0][1] < len(lines[o[0][0]].nodes) - 1:
            continue  # inner node of one way only
        li, k = o[0]
        centre = lines[li].xz[k]
        arms = _arms_at(lines, o, centre)
        if _is_junction(arms, o):
            node_arms[nid] = arms
        elif len(o) >= 2 and len(arms) >= 2:
            layout.joins.add(nid)
    cuts: dict[int, list] = {}
    mark_gaps: dict[int, list] = {}
    edge_gaps: dict[int, list] = {}
    crossing_at: dict[int, list[float]] = {}
    for nid in crossings:
        if nid in node_arms:  # on the junction itself the stripes would have no single direction
            continue
        for li, k in occ.get(nid, []):
            d = float(lines[li].node_dist[k])
            crossing_at.setdefault(li, []).append(d)
    for nid, arms in node_arms.items():
        li, k = occ[nid][0]
        ln = lines[li]
        for arm in arms:
            kk = next(k2 for l2, k2 in occ[nid] if l2 == arm.line and abs(lines[l2].node_dist[k2] - arm.d0) < 1e-9)
            arm.limit = _limit(lines, arm, nid, kk, node_arms.__contains__)
            arm.signal = _signal(lines, occ, arm, kk, signals, node_arms.__contains__, signal_directions)
        _, y, _ = ln.at(float(ln.node_dist[k]))
        j = Junction(nid, ln.xz[k].astype(float), y, arms,
                     nid in signals or any(a.signal is not None for a in arms),
                     any(lines[a.line].bridge for a in arms))
        _layout(j, lines)
        if j.polygon.is_empty:
            continue
        layout.junctions.append(j)
        prio = _priority(j)
        top = max(a.rank for a in j.arms)
        for arm in j.arms:
            span = sorted((arm.d0, arm.along(arm.setback)))
            cuts.setdefault(arm.line, []).append(span)
            gap = (span[0] - 0.3, span[1] + 0.3)
            edge_gaps.setdefault(arm.line, []).append(gap)
            if id(arm) not in prio:
                mark_gaps.setdefault(arm.line, []).append(gap)
            ln_arm = lines[arm.line]
            lanes = _inbound(ln_arm, arm.forward)
            if lanes is None or not (j.signals or arm.rank < top):
                continue
            t = arm.setback + 0.3
            if arm.signal is not None:  # stop at the traffic light
                t = max(t, arm.signal)
            out = sorted((d - arm.d0) * (1 if arm.forward else -1) for d in crossing_at.get(arm.line, []))
            for c in (c for c in out if c > 0):  # stop before the zebras, never on one
                if c - ZEBRA_LENGTH / 2 - 0.5 < t + STOP_LINE_WIDTH and c + ZEBRA_LENGTH / 2 + 0.5 > t:
                    t = c + ZEBRA_LENGTH / 2 + 0.5
            arm.stop = t
            if not ln_arm.prof.markings:
                continue
            d0, d1 = sorted((arm.along(t), arm.along(t + STOP_LINE_WIDTH)))
            reach = SIGNAL_REACH if arm.signal is not None else 15.0
            if t <= arm.setback + reach and d0 >= 0.0 and d1 <= ln_arm.length:
                layout.stop_lines.append(Strip(arm.line, d0, d1, *lanes))
    for li, ds in crossing_at.items():
        ln = lines[li]
        width = ln.prof.width
        n = int((width - ZEBRA_BAR) // ZEBRA_PITCH)
        o = -(n * ZEBRA_PITCH - (ZEBRA_PITCH - ZEBRA_BAR)) / 2
        for d in ds:
            d0, d1 = max(d - ZEBRA_LENGTH / 2, 0.0), min(d + ZEBRA_LENGTH / 2, ln.length)
            if d1 - d0 < 0.1:
                continue
            for b in range(n):
                layout.zebras.append(Strip(li, d0, d1, o + b * ZEBRA_PITCH, o + b * ZEBRA_PITCH + ZEBRA_BAR))
            gap = (d - ZEBRA_LENGTH / 2 - 0.5, d + ZEBRA_LENGTH / 2 + 0.5)
            mark_gaps.setdefault(li, []).append(gap)
            edge_gaps.setdefault(li, []).append(gap)
    _separate(layout.junctions)
    layout.cuts = {li: _merge([tuple(s) for s in v]) for li, v in cuts.items()}
    layout.mark_gaps = {li: _merge(v) for li, v in mark_gaps.items()}
    layout.edge_gaps = {li: _merge(v) for li, v in edge_gaps.items()}
    return layout


class Surfaces:
    """The triangulated junction surfaces, with a height lookup to drape paint onto them."""

    def __init__(self, junctions: list[Junction]):
        self.meshes = [j.surface() for j in junctions]
        self.polys = [j.polygon for j in junctions]
        self.tree = shapely.STRtree(self.polys) if self.polys else None

    def height(self, xz: np.ndarray) -> np.ndarray:
        """Surface height at points (n, 2); NaN outside every junction."""
        out = np.full(len(xz), np.nan)
        if self.tree is None or not len(xz):
            return out
        ip, ij = self.tree.query(shapely.points(xz[:, 0], xz[:, 1]), predicate="intersects")
        for k in np.unique(ij):
            sel = ip[ij == k]
            y = self.height_on(k, xz[sel])
            hit = ~np.isnan(y)
            out[sel[hit]] = y[hit]
        return out

    def height_on(self, k: int, xz: np.ndarray) -> np.ndarray:
        """Height of junction `k`'s surface at points (n, 2); NaN outside it."""
        v, f = self.meshes[k]
        a, b, c = v[f[:, 0]][:, [0, 2]], v[f[:, 1]][:, [0, 2]], v[f[:, 2]][:, [0, 2]]
        q = np.asarray(xz, float)[:, None, :]  # (m, 1, 2) against (t, 2) triangles
        v0, v1, v2 = b - a, c - a, q - a
        den = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
        den = np.where(np.abs(den) < 1e-12, np.nan, den)
        wb = (v2[..., 0] * v1[:, 1] - v2[..., 1] * v1[:, 0]) / den
        wc = (v0[:, 0] * v2[..., 1] - v0[:, 1] * v2[..., 0]) / den
        wa = 1.0 - wb - wc
        inside = (wa >= -1e-6) & (wb >= -1e-6) & (wc >= -1e-6)
        t = np.argmax(inside, axis=1)
        r = np.arange(len(q))
        h = wa[r, t] * v[f[t, 0], 1] + wb[r, t] * v[f[t, 1], 1] + wc[r, t] * v[f[t, 2], 1]
        return np.where(inside.any(axis=1), h, np.nan)

    def drape(self, verts: np.ndarray, dy: float, reach: float = 1.0) -> np.ndarray | None:
        """`verts` (n, 3) with every vertex inside a junction set `dy` above its surface, or None
        if none moved. Only vertices within `reach` m of the surface move (paint of the
        junction's own roads; a bridge passing over keeps its height)."""
        y = self.height(verts[:, [0, 2]])
        on = ~np.isnan(y) & (np.abs(y + dy - verts[:, 1]) < reach)
        if not on.any():
            return None
        out = verts.copy()
        out[on, 1] = y[on] + dy
        return out
