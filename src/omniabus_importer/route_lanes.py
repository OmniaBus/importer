"""The lane a bus drives in along its route: `lane_offsets` of a route piece (docs/routes.md).

A route runs along the OSM lines of its roads; a bus drives in the rightmost lane, `lane_offset` to
the right of the line. Where a lane ends, the bus is out of it before it does (`in_lane`)."""

from __future__ import annotations

import math
from bisect import bisect_left
from dataclasses import replace

import numpy as np

from .osm_routes import Route
from .road_profile import RoadProfile

STRAIGHT_ON = math.cos(math.radians(45.0))  # a route that bends less at a node stays on its road there
TAPER = 10.0  # m along the road per metre a bus moves sideways out of a lane that ends
CORNER = 8.0  # m behind a turn into a narrower road where the bus is in its lane there
MIN_PIECE = 1.0  # m: no point is put in closer to a node than this


def lane_offset(prof: RoadProfile | None) -> float:
    """Centre of the rightmost lane, metres right of the OSM centre line.
    One lane (one-way or narrow two-way road): the centre line itself."""
    if prof is None or prof.lanes <= 1:
        return 0.0
    return prof.width / 2 - prof.width / prof.lanes / 2


class RoadEnds:
    """Where one can drive on from a node: the directions of the roads there (no service roads)."""

    def __init__(self) -> None:
        self._from: dict[int, list[tuple[int, np.ndarray]]] = {}  # node -> [(way, unit vector east/north)]
        self._ways = 0

    def __len__(self) -> int:
        return self._ways

    def add(self, way: int, nodes: list[int], xz: np.ndarray, prof: RoadProfile) -> None:
        """A road with its node ids and their positions (x east, z south)."""
        self._ways += 1
        if prof.highway == "service":
            return
        en = np.asarray(xz, float) * [1.0, -1.0]
        for k, n in enumerate(nodes):
            for to, against in ((k + 1, prof.oneway_reverse), (k - 1, prof.oneway and not prof.oneway_reverse)):
                if against or not 0 <= to < len(nodes):
                    continue
                d = en[to] - en[k]
                if np.hypot(*d) > 1e-6:
                    self._from.setdefault(n, []).append((way, d / np.hypot(*d)))

    def goes_on(self, node: int, ahead: np.ndarray, but: set[int]) -> bool:
        """Whether a road other than the ways `but` leads on from the node, about straight `ahead` (unit vector)."""
        return any(w not in but and d @ ahead > STRAIGHT_ON for w, d in self._from.get(node, ()))


def in_lane(route: Route, profile_by_way: dict[int, RoadProfile], struct_ways: set[int],
            ends: RoadEnds) -> tuple[Route, list[float]]:
    """The route with the points its changes of lane need, and the bus's offset at every point: the
    `lane_offset` of the way that leads there.

    Where the road goes straight on with a smaller offset, its outer lane ends: kerb, wall, house or
    parapet stand in its line. The bus has the smaller offset at that node already and moves over
    before it, `TAPER` metres per metre. Not at an exit or fork, where another road goes on beside it
    (the lane leads there), unless the way ahead is a tunnel or bridge: its walls and parapets follow its
    own line from the node on, whatever lies beside. Not between a two-way and a one-way road either:
    their lines lie differently in the carriageway.

    Where the route turns into a road with a smaller offset the bus keeps its lane up to the node, and
    has the smaller offset `CORNER` behind it, not only at the next point of the line."""
    pts, ways, nodes = [list(route.points), list(route.point_ways), list(route.point_nodes)]
    nodes += [0] * (len(pts) - len(nodes))
    offsets = [lane_offset(profile_by_way.get(w)) for w in ways]
    breaks = list(route.breaks)

    def step(i: int) -> np.ndarray:
        """Metres east and north from point i - 1 to point i."""
        k = math.radians(1.0) * 6_371_000.0
        return np.array([(pts[i][0] - pts[i - 1][0]) * k * math.cos(math.radians(pts[i][1])), (pts[i][1] - pts[i - 1][1]) * k])

    def straight(i: int) -> bool:
        a, b = step(i), step(i + 1)
        return bool(a @ b > STRAIGHT_ON * np.hypot(*a) * np.hypot(*b))

    def lane_ends(i: int) -> bool:
        a, b = profile_by_way.get(ways[i]), profile_by_way.get(ways[i + 1])  # a point belongs to the way that leads to it
        if ways[i] == ways[i + 1] or a is None or b is None or a.oneway != b.oneway or lane_offset(b) >= lane_offset(a):
            return False
        if not straight(i):
            return False
        if ways[i + 1] in struct_ways:
            return True
        d = step(i)
        return not ends.goes_on(nodes[i], d / np.hypot(*d), {ways[i], ways[i + 1]})

    def turns_into_narrower(i: int) -> bool:
        b = profile_by_way.get(ways[i + 1])
        return ways[i] != ways[i + 1] and b is not None and lane_offset(b) < offsets[i] and not straight(i)

    for chain in reversed(route.chains()):
        i = chain.stop - 2
        while i > chain.start:
            if lane_ends(i):
                i += _move_over(chain.start, i, lane_offset(profile_by_way[ways[i + 1]]), pts, ways, nodes, offsets, breaks,
                                step, straight)
            elif turns_into_narrower(i) and (d := float(np.hypot(*step(i + 1)))) > CORNER + MIN_PIECE:
                _put_in(i + 1, CORNER / d, offsets[i + 1], pts, ways, nodes, offsets, breaks)
            i -= 1
    return replace(route, points=pts, point_ways=ways, point_nodes=nodes, breaks=breaks), offsets


def _put_in(k: int, f: float, offset: float, pts, ways, nodes, offsets, breaks) -> None:
    """A new point before point k, at the fraction `f` of the segment that leads there."""
    pts.insert(k, tuple(b + (a - b) * f for a, b in zip(pts[k], pts[k - 1])))
    offsets.insert(k, offset)
    ways.insert(k, ways[k])
    nodes.insert(k, 0)
    for b in range(bisect_left(breaks, k), len(breaks)):
        breaks[b] += 1


def _move_over(start: int, i: int, to: float, pts, ways, nodes, offsets, breaks, step, straight) -> int:
    """Brings the offsets before point i down to `to` there. Number of points put in (0 or 1)."""
    reach = (offsets[i] - to) * TAPER
    offsets[i], was = min(offsets[i], to), offsets[i]
    s, k = 0.0, i
    while k > start:
        d = float(np.hypot(*step(k)))
        if s + d > reach:  # the change begins on this segment
            if reach - s > MIN_PIECE and s + d - reach > MIN_PIECE:
                f = (reach - s) / d
                _put_in(k, 1.0 - f, was + (offsets[k - 1] - was) * f, pts, ways, nodes, offsets, breaks)
                return 1
            return 0
        s, k = s + d, k - 1
        if k > start and not straight(k):  # not back around a corner
            return 0
        was = offsets[k]
        offsets[k] = min(was, to + s / TAPER)
    return 0


def offsets_at(lonlat, src: list[int], route: Route, offsets: list[float]) -> list[float]:
    """The offsets at the points of a route piece. `src[k]` is the route point of `lonlat[k]`, or the one
    before it where a tile edge cuts the segment to the next: the change of lane goes on across the edge."""
    out = []
    for (lo, la), i in zip(lonlat, src):
        o, (a, b) = offsets[i], route.points[i]
        if (lo, la) != (a, b) and i + 1 < len(route.points):
            c, d = route.points[i + 1]
            n = (c - a) ** 2 + (d - b) ** 2
            f = min(max(((lo - a) * (c - a) + (la - b) * (d - b)) / n, 0.0), 1.0) if n > 0.0 else 0.0
            o += (offsets[i + 1] - o) * f
        out.append(o)
    return out
