"""Positions beside a road, from its centre line and cross-section (shared by the object placers).

Coordinates are the region's working frame x, z (Godot: z points south). The left of a
direction (dx, dz) is (dz, -dx), as in junctions.py; a `side` of +1 is the left of the line
direction, -1 its right. Right-hand traffic: on a two-way road the traffic on the left side of
the line drives against it.
"""

from __future__ import annotations

import math
from collections.abc import Collection
from dataclasses import dataclass

import numpy as np

from .junctions import RoadLine
from .objects import GROUND, ROAD, SIDEWALK
from .road_profile import SIDEWALK_WIDTH

POLE_INSET = 0.7  # m from the carriageway edge to a pole beside it (clear of KERB_CLEARANCE + MESH_SLACK)


@dataclass
class Spot:
    xz: np.ndarray  # position
    travel: np.ndarray  # unit direction of the traffic on that side of the road
    surface: int  # GROUND / ROAD / SIDEWALK


def travel_sign(line: RoadLine, side: int) -> int:
    """+1 if the traffic on `side` of the line drives along it, -1 if against it."""
    pr = line.prof
    if pr.oneway:
        return -1 if pr.oneway_reverse else 1
    return -1 if side > 0 else 1


def right_side(line: RoadLine, travel: int) -> int:
    """The side of the line on the right of traffic driving along (+1) or against (-1) it."""
    return -travel


def tangent(line: RoadLine, d: float) -> np.ndarray:
    _, _, left = line.at(d)
    return np.array([-left[1], left[0]])


def kerb_surface(line: RoadLine, side: int, beyond: float) -> int:
    """What stands `beyond` metres outside the carriageway edge on `side`: the attached sidewalk
    (raised), the road verge level, or plain ground further out."""
    has_walk = line.prof.sidewalk_left if side > 0 else line.prof.sidewalk_right
    if has_walk and beyond <= SIDEWALK_WIDTH:
        return SIDEWALK
    return ROAD if beyond <= 3.0 else GROUND


def roadside(line: RoadLine, d: float, side: int, inset: float = POLE_INSET) -> Spot:
    """The spot `inset` metres outside the carriageway edge on `side` at distance `d`."""
    p, _, left = line.at(d)
    xz = p + left * side * (line.prof.width / 2 + inset)
    return Spot(xz, tangent(line, d) * travel_sign(line, side), kerb_surface(line, side, inset))


def project(line: RoadLine, xz: np.ndarray) -> tuple[float, float]:
    """Distance along the centre line of the point nearest to `xz`, and the signed lateral
    offset of `xz` (left positive)."""
    a, b = line.pts[:-1], line.pts[1:]
    ab = b - a
    t = np.clip(np.einsum("ij,ij->i", xz - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12), 0.0, 1.0)
    q = a + ab * t[:, None]
    k = int(np.argmin(np.einsum("ij,ij->i", xz - q, xz - q)))
    d = float(line.dist[k] + t[k] * np.linalg.norm(ab[k]))
    left = np.array([ab[k][1], -ab[k][0]]) / max(float(np.linalg.norm(ab[k])), 1e-12)
    return d, float((xz - q[k]) @ left)


class LineIndex:
    """Nearest non-bridge road line to a point (an STRtree over the centre lines)."""

    def __init__(self, lines: list[RoadLine]):
        import shapely
        from shapely.geometry import LineString
        self.ids = [i for i, ln in enumerate(lines) if not ln.bridge and len(ln.pts) >= 2]
        self.lines = lines
        self.geoms = [LineString(lines[i].pts) for i in self.ids]
        self.tree = shapely.STRtree(self.geoms) if self.geoms else None

    def nearest(self, xz, max_dist: float) -> tuple[int, float, float] | None:
        """(line index, distance along it, signed offset) of the nearest road within `max_dist`."""
        if self.tree is None:
            return None
        from shapely.geometry import Point
        p = Point(float(xz[0]), float(xz[1]))
        hits = self.tree.query(p, predicate="dwithin", distance=max_dist)
        if len(hits) == 0:
            return None
        best = min(hits, key=lambda h: (self.geoms[h].distance(p), self.ids[h]))
        li = self.ids[best]
        d, off = project(self.lines[li], np.asarray(xz, float))
        return li, d, off

    def crossings(self, a, b) -> list[tuple[int, np.ndarray]]:
        """The road centre lines the straight line from `a` to `b` crosses: (line index, unit
        tangent of the road there)."""
        if self.tree is None:
            return []
        from shapely.geometry import LineString
        seg = LineString([(float(a[0]), float(a[1])), (float(b[0]), float(b[1]))])
        out = []
        for h in sorted(self.tree.query(seg, predicate="intersects")):
            hit = seg.intersection(self.geoms[h])
            p = hit.representative_point() if not hit.is_empty else None
            if p is None:
                continue
            li = self.ids[h]
            d, _ = project(self.lines[li], np.array([p.x, p.y]))
            out.append((li, tangent(self.lines[li], d)))
        return out


KERB_CLEARANCE = 0.5  # m: placed objects stay at least this far outside every carriageway
MESH_SLACK = 0.15  # m: the road meshes are mitred at bends, a little wider than a plain buffer
BRIDGE_END = 25.0  # m at each end of a bridge where its deck is still (near) ground level
FOOTPRINT_CLEARANCE = 0.3  # m between an object's outline and a carriageway (the game rounds shelters to 0.5 m)
MAX_SHIFT = 12.0  # m: an object that would have to move further has no room here
# Outline (along the front, front to back) of the classes too big to be treated as a point, as the
# game draws them; shelters and benches carry their own size in their parameters.
FOOTPRINTS = {"bus_stop.shelter": (3.0, 1.4), "bench": (1.8, 0.45), "waste_basket": (0.4, 0.8),
              "bicycle_parking": (2.1, 0.8)}
UNCLAMPED = ("bollard",)  # classes that may stand on the road edge (mapped bollards block lanes on purpose)
BOLLARD_SHIFT = 1.5  # m a bollard moves off the road of a bus route; one further in is left out (a bus gate is open)


class Carriageways:
    """All carriageway areas (road ribbons, junction polygons and the round caps where ways join;
    of bridges only their ends, BRIDGE_END metres, where the deck meets the ground — under the
    deck objects may stand), to keep roadside objects off the road: a pole placed beside one road
    can land on another one (junction corners, parallel carriageways, links). With `only` (indices
    into `lines`), those of these roads and of the junctions they meet at."""

    def __init__(self, lines: list[RoadLine], junctions=(), only: Collection[int] | None = None):
        import shapely
        from shapely.geometry import LineString
        # Round ends cover the join caps (discs of the road's half width, tile_build._add_junction_caps).
        import shapely.ops
        polys = []
        for li, ln in enumerate(lines):
            if len(ln.pts) < 2 or (only is not None and li not in only):
                continue
            if ln.tunnel:  # underground: objects may stand on the ground above it
                continue
            geom = LineString(ln.pts)
            parts = [geom]
            if ln.bridge:
                n = min(BRIDGE_END, geom.length / 2)
                parts = [shapely.ops.substring(geom, 0.0, n), shapely.ops.substring(geom, geom.length - n, geom.length)]
            polys += [g.buffer(ln.prof.width / 2 + MESH_SLACK, join_style="mitre", mitre_limit=3.0)
                      for g in parts if g.length > 0]
        # A junction surface is meshed at ground level unless every road meeting there is a bridge
        # (or tunnel) line; one elevated arm does not lift the whole junction.
        polys += [j.polygon.buffer(MESH_SLACK, join_style="mitre") for j in junctions
                  if j.polygon is not None and not j.polygon.is_empty
                  and not all(lines[a.line].bridge for a in j.arms)
                  and (only is None or any(a.line in only for a in j.arms))]
        self.polys = [p for p in polys if p.is_valid and not p.is_empty]
        self.tree = shapely.STRtree(self.polys) if self.polys else None

    def near(self, xz, reach: float):
        """Union of the carriageway areas within `reach` of `xz` (None if there are none)."""
        import shapely
        from shapely.geometry import Point
        if self.tree is None:
            return None
        hits = self.tree.query(Point(float(xz[0]), float(xz[1])), predicate="dwithin", distance=reach)
        if len(hits) == 0:
            return None
        return shapely.union_all([self.polys[i] for i in sorted(hits)])

    def on_road(self, xz) -> bool:
        """Whether the point lies on a carriageway."""
        from shapely.geometry import Point
        return self.tree is not None and len(self.tree.query(Point(float(xz[0]), float(xz[1])), predicate="intersects")) > 0

    def clear(self, xz, clearance: float = KERB_CLEARANCE, steps: int = 4) -> np.ndarray | None:
        """`xz` moved the shortest way out until it is `clearance` metres outside every carriageway;
        None if no such spot is found within `steps` moves (an object boxed in by roads)."""
        import shapely.ops
        from shapely.geometry import Point
        p = np.asarray(xz, float).copy()
        if self.tree is None or not len(self.tree.query(Point(float(p[0]), float(p[1])), predicate="dwithin",
                                                        distance=clearance)):
            return p  # the common case: already clear, no union needed
        for _ in range(steps):
            area = self.near(p, clearance + 30.0)
            if area is None:
                return p
            pt = Point(float(p[0]), float(p[1]))
            inside = area.contains(pt)
            d = area.distance(pt)
            if not inside and d >= clearance - 1e-6:
                return p
            q = shapely.ops.nearest_points(area.boundary, pt)[0]
            q = np.array([q.x, q.y])
            out = q - p if inside else p - q
            if float(np.linalg.norm(out)) < 1e-9:  # exactly on the edge: away from the area's centroid
                c = area.centroid
                out = p - np.array([c.x, c.y])
            n = float(np.linalg.norm(out))
            if n < 1e-9:
                return None
            p = q + out / n * (clearance + 1e-3)
        return None

    def clear_box(self, xz, heading: float, length: float, depth: float,
                  clearance: float = FOOTPRINT_CLEARANCE, steps: int = 4) -> np.ndarray | None:
        """As `clear`, for a box of `length` (along its front) x `depth` around `xz` with that
        heading: the nearest position where its whole outline is `clearance` outside every
        carriageway, None if that is more than MAX_SHIFT away."""
        import shapely
        import shapely.affinity
        import shapely.ops
        from shapely.geometry import Point
        p = start = np.asarray(xz, float)
        if self.tree is None:
            return p
        c, s = float(np.cos(heading)), float(np.sin(heading))
        # Half axes of the box; the front of heading 0 faces -z (objects.heading_of).
        u = np.array([c, -s]) * (length / 2 + clearance)
        v = np.array([s, c]) * (depth / 2 + clearance)
        # 1 cm smaller than the space it is given below, so that rounding cannot keep it from settling.
        a, b = u * (1 - 0.01 / float(np.linalg.norm(u))), v * (1 - 0.01 / float(np.linalg.norm(v)))
        box = shapely.polygons([p + a + b, p + a - b, p - a - b, p - a + b])
        for _ in range(steps):
            if not len(self.tree.query(box, predicate="intersects")):
                return p
            # Where the box may not be centred: the carriageways swept along both of its axes.
            blocked = _sweep(_sweep(self.near(p, 2 * MAX_SHIFT + length + depth), u), v)
            q = shapely.ops.nearest_points(blocked.boundary, Point(*p))[0]
            step = np.array([q.x, q.y]) - p
            n = float(np.linalg.norm(step))
            moved = p + step * (1 + 1e-3 / n) if n > 1e-9 else p
            if float(np.linalg.norm(moved - start)) > MAX_SHIFT:
                return None
            box = shapely.affinity.translate(box, *(moved - p))
            p = moved
        return None


def _sweep(area, half: np.ndarray):
    """The area covered by `area` moved from -half to +half."""
    import shapely
    from shapely.affinity import translate
    parts = [translate(area, *half), translate(area, *-half)]
    for poly in shapely.get_parts(area):
        for ring in (poly.exterior, *poly.interiors):
            pts = shapely.get_coordinates(ring)
            a, b = pts[:-1], pts[1:]
            quads = shapely.polygons(np.stack([a - half, b - half, b + half, a + half], axis=1))
            parts += [q for q in quads if q.area > 0]
    swept = shapely.union_all(parts, grid_size=1e-6)  # exact coordinates can break the overlay (GEOS)
    # Where parts only just meet, rounding leaves pinholes: no free spots, but the nearest boundary.
    return shapely.multipolygons([shapely.Polygon(p.exterior, [r for r in p.interiors if shapely.Polygon(r).area > 1e-4])
                                  for p in shapely.get_parts(swept)])


def on_deck(line: RoadLine, d: float) -> bool:
    """Whether distance `d` along a line is off the ground: anywhere in a tunnel, or on the
    elevated span of a bridge (not within BRIDGE_END of an end, where the deck is still near the
    ground)."""
    return line.tunnel or line.bridge and BRIDGE_END < d < line.length - BRIDGE_END


def footprint(o) -> tuple[float, float] | None:
    """Length and depth of a placed object, None for poles and the like (as good as a point)."""
    size = FOOTPRINTS.get(o.cls)
    if size is None:
        return None
    # No larger than the game draws them (object_layer.gd): a station roof mapped as one big shelter.
    return min(float(o.params.get("length", size[0])), 12.0), min(float(o.params.get("depth", size[1])), 4.0)


def keep_off_carriageways(placed, carriageways: Carriageways, clearance: float = KERB_CLEARANCE,
                          bus_roads: Carriageways | None = None) -> list:
    """The placed objects, each (but UNCLAMPED classes) moved at least `clearance` outside the
    carriageways, and those with a footprint until no part of them reaches onto one. An object that
    cannot be cleared (boxed in by roads) is dropped, except a stop pole linked to a route stop
    (tile.json stops need their pole): it takes the nearest free spot, or stays where it is if there
    is none. UNCLAMPED classes stay where they are mapped, but off the `bus_roads` (those of bus
    routes): a carriageway drawn wider than it is reaches over the bollards of the island beside it."""
    out = []
    for o in placed:
        if o.cls in UNCLAMPED:
            p = (o.x, o.z) if bus_roads is None else bus_roads.clear((o.x, o.z), clearance)
            if p is not None and math.hypot(p[0] - o.x, p[1] - o.z) <= BOLLARD_SHIFT:
                o.x, o.z = float(p[0]), float(p[1])
                out.append(o)
            elif not bus_roads.on_road((o.x, o.z)):  # on an island too narrow for the clearance
                out.append(o)
            continue
        size = footprint(o)
        if size is None:
            p = carriageways.clear((o.x, o.z), clearance)
        else:  # (this keeps the centre `clearance` outside, too)
            p = carriageways.clear_box((o.x, o.z), o.heading, *size)
        if p is None and "stop" in o.params:
            p = carriageways.clear_box((o.x, o.z), o.heading, 0.0, 0.0, clearance)
            if p is None:
                out.append(o)
                continue
        if p is None:
            continue
        o.x, o.z = float(p[0]), float(p[1])
        out.append(o)
    return out
