"""Road surface heights for the whole network, and terrain shaped to fit the roads.

Real roads do not follow every bump of the ground: they have smooth longitudinal profiles,
are cut into slopes or built up on embankments. The importer therefore
1. inserts support points every few metres along every way,
2. decides the ground heights of all points together (`profile_solve`): close to the terrain,
   smooth along every way (bridge decks and tunnels join their approaches smoothly), major
   roads first, one plane per junction,
3. lets bridge decks follow a vertical curve between their anchors (clearing what passes
   underneath) and runs tunnels straight between their portals, lowered where the ground would
   not cover the tube (see structures.py), and
4. reshapes the terrain under and beside each road to meet the road surface (`carve`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.geometry import LineString

from . import structures as st
from .profile_solve import SUPPORT_SPACING, JunctionSpec, Plane, solve_profiles

FLAT_MARGIN = 2.0  # m of flat ground beside the road edge
LEVELS = 2.5  # m: a road this far above another one passes over it (a path's clear height + a deck)
GROUND_BELOW_ROAD = 0.15  # m, shaped ground under the road surface
MAX_RAMP_RAISE = 8.0  # m an overpass may lift its approaches to clear what passes underneath
MIN_RAMP_RAISE = 0.3  # m, smaller shortfalls are left to the deck's vertical curve
TUNNEL_KEY = -(10 ** 6)  # layer key of tunnel points: they join any component they touch
BURIED_ROOM = 3.0  # m: terrain less than this below the tracks of a railway bridge is no road under it
BURIED_MARGIN = 12.0  # m beside the track bed that the slope of such an embankment reaches
AT_ABUTMENT = 1.0  # m: a road this close to the end of a bridge crosses the tracks, not under them
BURIED_SKEW = 2.0  # times (half the track bed + BURIED_MARGIN) along the road from the crossing: one at 30 degrees
DIP_CORE = 0.5  # m: under ground this close to the highest over a tunnel the road has its full clear height
DIP_EARTH = 1.0  # m above the road: less ground over a tunnel is no embankment (only a bridge the model leaves out)
DIP_RADIUS = 100.0  # m, tightest vertical curve of a dip (a long bus must not ground at its overhangs)
DIP_SLACK = 0.05  # m of clear height that may be missing before a road goes lower
OVER_COVERED_JOINT = 40.0  # m around a node shared with a covered road: no lifting onto its roof


def _dip_side(d: np.ndarray, drop: float, reach: float) -> np.ndarray:
    """How much lower a road is `d` metres beside the bottom of a dip `drop` metres deep: back at its old
    height from `reach` on, over a straight ramp rounded with DIP_RADIUS at both ends."""
    grade = (reach - np.sqrt(max(reach * reach - 4.0 * drop * DIP_RADIUS, 0.0))) / (2.0 * DIP_RADIUS)
    up = np.minimum(d, reach / 2)  # the foot of the ramp; its top is the same, turned round
    down = np.clip(reach - np.maximum(d, reach / 2), 0.0, None)
    bend = grade * DIP_RADIUS  # m, length of a rounding

    def rise(x):
        return np.where(x < bend, x * x / (2.0 * DIP_RADIUS), grade * (x - bend / 2.0))
    return np.where(d <= reach / 2, drop - rise(up), rise(down))


def _dip_reach(d: np.ndarray, y: np.ndarray, drop: float) -> float | None:
    """Shortest length over which a road with the heights `y` at `d` metres gets back up from `drop` metres
    lower: no steeper than TUNNEL_GRADE, or than it is anyway. None: no room."""
    x = np.maximum(np.diff(d), 1e-6)
    steepest = np.maximum(np.abs(np.diff(y)) / x, st.TUNNEL_GRADE[st.ROAD]) + 1e-6
    for reach in np.arange(max(2.0 * np.sqrt(drop * DIP_RADIUS), SUPPORT_SPACING), d[-1] + 1e-6, 0.5):
        if (np.abs(np.diff(y - _dip_side(d, drop, reach))) / x <= steepest).all():
            return float(reach)
    return None


@dataclass
class NetWay:
    way_id: int
    nodes: list[int]
    xz: np.ndarray  # (n, 2) node positions in the tile frame
    half_width: float  # carriageway + attached sidewalks
    bridge: bool
    tunnel: bool = False  # runs in a tube (tunnel=yes|covered)
    layer: int = 0
    rank: int = 0  # road class (road_profile.DRAW_RANK): higher classes win at junctions
    clearance: float = st.CLEARANCE["road"]  # clear height a structure over it leaves (structures.road_clearance)
    # A covered road (structures.tunnel_kind "covered", a cut-and-cover box at ground level):
    # solved like a tunnel, but not lowered under the ground (the terrain model may show the
    # ground beside a raised road, or not the road under the roof).
    covered: bool = False
    room: float = 0.0  # m, clear height a tunnel must have under what passes over it (0: as the ground gives it)

    @property
    def tube(self) -> bool:
        """Runs in a tube: a tunnel or a covered road."""
        return self.tunnel or self.covered
    # Filled by RoadNetwork: support point ids/positions along the way.
    sid: list[int] = field(default_factory=list)
    sxz: np.ndarray | None = None


class RoadNetwork:
    """Heights of every support point of the drivable network.

    `clearance` (structures.Clearance, optional): ways a bridge must clear. The network adds its
    own ground roads and, layer by layer, its bridges to it. Tunnel components with fewer than
    two connections to ground roads (underground garages) are listed in `dropped` (way ids).
    `junctions`: junction specs with `JunctionArm.way` indexing `ways`; each gets a plane
    (`self.planes`, by junction node). `rail_bridges`: (points, half width, layer, abutments)
    of the railway bridges (`structures.rail_bridges`), see `_buried`."""

    def __init__(self, ways: list[NetWay], terrain, lift: float, clearance: st.Clearance | None = None,
                 junctions: list[JunctionSpec] = (), rail_bridges: list[tuple[np.ndarray, float, int, np.ndarray]] = ()):
        self.ways = ways
        self.terrain = terrain
        self.lift = lift
        self.clearance = clearance
        self.dropped: set[int] = set()
        self.junctions = list(junctions)
        self.planes: dict[int, Plane] = {}
        # Underpasses with too little room in the terrain model: way id -> (m the road goes lower, m still missing)
        self.dips: dict[int, tuple[float, float]] = {}
        self.lowered: list[np.ndarray] = []  # where their approaches go lower: (x, z) of each ground point
        self.deviation = np.zeros(0)  # m each ground support point moved from the terrain + lift
        self.pos: dict[int, np.ndarray] = {}
        self.neighbours: dict[int, set[int]] = {}
        self.ground: set[int] = set()
        self.point_ways: dict[int, set[int]] = {}
        next_virtual = -1
        for wi, w in enumerate(ways):
            sid = [w.nodes[0]]
            sxz = [w.xz[0]]
            for k in range(len(w.nodes) - 1):
                a, b = w.xz[k], w.xz[k + 1]
                n = max(1, int(np.ceil(np.linalg.norm(b - a) / SUPPORT_SPACING)))
                for j in range(1, n):
                    sid.append(next_virtual)
                    sxz.append(a + (b - a) * j / n)
                    next_virtual -= 1
                sid.append(w.nodes[k + 1])
                sxz.append(b)
            w.sid = sid
            w.sxz = np.array(sxz)
            for i, (s, p) in enumerate(zip(sid, w.sxz)):
                self.pos[s] = p
                nb = self.neighbours.setdefault(s, set())
                if i > 0:
                    nb.add(sid[i - 1])
                if i < len(sid) - 1:
                    nb.add(sid[i + 1])
                self.point_ways.setdefault(s, set()).add(wi)
                if not (w.bridge or w.tube):
                    self.ground.add(s)
        self.buried = self._buried(rail_bridges)
        self.height = self._solve()

    def _buried(self, rail_bridges) -> set[int]:
        """Support points of ground roads where the terrain model has no opening under a railway
        bridge: it shows the embankment running through, metres above the road, and the road would
        climb over it to the level of the tracks. Where a road crosses below such a bridge and the
        terrain at the crossing is nearer to the tracks than a road can be, its points there are
        buried: under the bridge and as far beside it as the embankment's slope reaches. Each
        crossing counts for itself (a road may go on beside the viaduct, on good terrain).

        The level of the tracks is the terrain at the bridge's end nodes. Where those are mapped
        inside the opening it reads too low, and an open underpass is taken for a buried one: the
        road then runs level through it instead of dipping (a few decimetres; Aigengutstraße and
        Treppelweg in Linz)."""
        out: set[int] = set()
        if not rail_bridges:
            return out
        lines = [LineString(b[0]) for b in rail_bridges]
        grounds = [self.terrain.sample(b[3][:, 0], b[3][:, 1]) for b in rail_bridges]
        tree = shapely.STRtree(lines)
        for w in self.ways:
            if w.bridge or w.tube:
                continue
            road = LineString(w.sxz)
            points = shapely.points(w.sxz)
            for k in sorted(tree.query(road, predicate="intersects")):
                line, (_, half, layer, abutments) = lines[k], rail_bridges[k]
                if layer <= w.layer:
                    continue
                reach = half + BURIED_MARGIN
                for c in shapely.get_parts(road.intersection(line)):
                    c = c.centroid
                    d = np.hypot(abutments[:, 0] - c.x, abutments[:, 1] - c.y)
                    if d.min() < AT_ABUTMENT:
                        continue  # on the level of the tracks
                    level = float((grounds[k] / d).sum() / (1.0 / d).sum())  # (two: straight between them)
                    if level - float(self.terrain.sample(c.x, c.y)) >= BURIED_ROOM:
                        continue
                    inside = (shapely.distance(points, line) <= reach) & (shapely.distance(points, c) <= BURIED_SKEW * reach)
                    out.update(s for s, i in zip(w.sid, inside) if i)
        return out

    def _solve(self) -> dict[int, float]:
        if not self.ways:
            return {}
        # The ground is solved with decks and tubes as smooth links between their approaches
        # (no terrain on them); their own heights are decided below (`_structures`).
        solved, self.planes, self.deviation = solve_profiles(
            self.ways, [w.rank for w in self.ways], self.terrain, self.lift, self.junctions,
            [w.bridge or w.tube for w in self.ways], tube=[w.tube for w in self.ways], buried=self.buried)
        h = {s: y for s, y in solved.items() if s in self.ground}
        first = dict(h)
        self._link = solved  # decks as smooth links between their approaches
        self._clear_item: dict[int, int] = {}  # ground way index -> its Clearance item
        self._deck_item: dict[int, int] = {}  # bridge way index -> its Clearance item
        if self.clearance is not None:
            for wi, w in enumerate(self.ways):
                if not (w.bridge or w.tube):
                    self._clear_item[wi] = len(self.clearance.items)
                    self.clearance.add(w.sxz, [h[i] for i in w.sid], w.half_width, w.clearance, w.layer,
                                       w.nodes, ramp=True)
        self._floor: dict[int, float] = {}  # lowest heights: deck points, ramps raised for them
        self._free: set[int] = set()  # deck points solved again with the ground (above floors)
        self._structures(h)
        self._over_covered(h)
        # Second pass: tubes are fixed now; decks (chains and junction decks) and the approaches
        # raised for them are solved again together with the ground, above their floors, so
        # every deck meets its approaches with a continuous grade.
        fixed = {s: y for s, y in h.items() if s not in self._floor and s not in self._free
                 and (s not in self.ground or abs(y - first[s]) > 1e-6)}
        # Tunnel portals stay where their tube starts (the tube profile was run from them).
        fixed.update({s: h[s] for s in self.ground if s in h and self._at_portal(s) and s not in self._floor})
        if fixed or self._floor:
            solved, self.planes, self.deviation = solve_profiles(
                self.ways, [w.rank for w in self.ways], self.terrain, self.lift, self.junctions,
                [w.bridge or w.tube for w in self.ways], fixed, self._floor, [w.tube for w in self.ways],
                self.buried)
            h = {s: solved[s] for s in h}
            # What passes under the decks (ground roads and lower decks), as built.
            for wi, item in list(self._clear_item.items()) + list(self._deck_item.items()):
                self.clearance.items[item].ys = np.array([h[i] for i in self.ways[wi].sid])
        return h

    def _structures(self, h: dict[int, float]) -> None:
        """Heights for points used only by bridges or tunnels, component by component (lowest
        layer first, so a bridge over a bridge clears it)."""
        todo = {s for w in self.ways if w.bridge or w.tube for s in w.sid if s not in h}
        # A bridge point belongs to the lowest layer of its bridge ways. Where bridge points of
        # different layers meet at a junction (not where one bridge just continues), the
        # component is split: in an interchange a flyover (layer
        # 2) joined to the decks below it (layer 1) is solved after them, anchored where it meets
        # them, and clears them where it crosses. Tunnel points join whatever they touch (a tube
        # starting at a bridge stays one component with it, as do tunnels of several layers).
        point_layer = {}
        for s in todo:
            decks = [self.ways[wi].layer for wi in self.point_ways[s] if self.ways[wi].bridge]
            point_layer[s] = min(decks) if decks else TUNNEL_KEY
        comps = []
        seen: set[int] = set()
        for start in sorted(todo):
            if start in seen:
                continue
            # A bridge whose layer tag changes along it (no junction there) stays one, if it
            # then is a simple chain; any other mix of layers is split at the layer changes.
            comp, anchors = self._component(start, todo, h, point_layer, through=True)
            if len({point_layer[x] for x in comp} - {TUNNEL_KEY}) > 1 and self._chain(comp, anchors) is None:
                comp, anchors = self._component(start, todo, h, point_layer, through=False)
            seen.update(comp)
            layers = [point_layer[x] for x in comp if point_layer[x] != TUNNEL_KEY]
            wis = sorted({wi for x in comp for wi in self.point_ways[x]})
            # A kept chain whose layer changes along it goes with its highest layer (it clears the
            # decks below its upper part), ahead of that layer's other decks (they clear its
            # lower part).
            mixed = len(set(layers)) > 1
            comps.append((max(layers) if layers else TUNNEL_KEY, comp, anchors, wis, not mixed))
        # (a point left out of a strict split is the start of its own component later)
        comps.sort(key=lambda c: (c[0], c[4], min(c[1])))
        registered: set[int] = set()
        for layer, comp, anchors, wis, _ in comps:
            # (a lower deck reached only through a tunnel in a mixed component may come later:
            # only anchors with heights count)
            anchors = {a for a in anchors if a in h}
            tunnel = all(self.ways[wi].tube for wi in wis)
            if tunnel and len(anchors) < 2:
                # Underground dead end (garage ramp, tunnel of a car park): left out as before. A
                # covered road at a dead end stays, on the ground (it was a ground road before).
                self.dropped.update(self.ways[wi].way_id for wi in wis if not self.ways[wi].covered)
                for s in comp:
                    h[s] = float(self.terrain.sample(*self.pos[s])) + self.lift
                self._register_covered(wis, h, registered)
                continue
            chain = self._chain(comp, anchors)
            if chain is None and tunnel:
                self._tunnel_network(comp, anchors, wis, h)
            elif chain is None:
                self._junction_deck(comp, anchors, wis, layer, h)
            else:
                pts = np.array([self.pos[s] for s in chain])
                sta = st.arclength(pts)
                half = max(self.ways[wi].half_width for wi in wis)
                if tunnel:
                    nl = st.left_normals(pts)
                    g = np.minimum.reduce([self.terrain.sample(q[:, 0], q[:, 1])
                                           for q in (pts, pts + nl * (half + 0.5), pts - nl * (half + 0.5))])
                    ceiling = g - st.TUBE_HEIGHT[st.ROAD] - st.PROFILE_COVER
                    ceiling[[self._covered(x) for x in chain]] = np.inf
                    ys = st.tunnel_profile(sta, h[chain[0]], h[chain[-1]], ceiling, st.TUNNEL_GRADE[st.ROAD])
                    room = min(self.ways[wi].room for wi in wis)
                    if room > 0.0:
                        ys = self._dip(chain, sta, pts, ys, room, wis, h)
                else:
                    nodes = [n for wi in wis for n in self.ways[wi].nodes]
                    req = None
                    if self.clearance is not None:
                        depth = st.deck_depth(st.BEAM, st.ROAD, float(sta[-1]), sta)
                        # (a kept chain whose layer changes along it clears, at its highest
                        # layer, every deck built before it: those can no longer clear it)
                        req = self.clearance.required(pts, half, layer, nodes) + depth
                        self._ramp_up(chain, sta, self.clearance.required(pts, half, layer, nodes, True) + depth, h)
                    # Heights until the second pass (bridges solved later clear these): the
                    # smooth line on the floor the second pass starts from.
                    ys = st.deck_profile(sta, h[chain[0]], h[chain[-1]], req, camber=0.0)
                    floor = st.deck_floor(sta, h[chain[0]], h[chain[-1]], req, camber=0.0)
                    # The anchors too: the deck's floor rises from their heights.
                    for s, y in zip(chain, floor):
                        self._floor[s] = max(self._floor.get(s, -np.inf), float(y))
                for s, y in zip(chain[1:-1], ys[1:-1]):
                    h[s] = float(y)
            self._register_covered(wis, h, registered)
            if not tunnel and self.clearance is not None:
                # A way may continue in another component (a ground node in its middle): add it
                # once all its points have heights.
                for wi in wis:
                    w = self.ways[wi]
                    if wi in registered or any(i not in h for i in w.sid):
                        continue
                    registered.add(wi)
                    self._deck_item[wi] = len(self.clearance.items)
                    self.clearance.add(w.sxz, [h[i] for i in w.sid], w.half_width, w.clearance, w.layer,
                                       w.nodes, ramp=True)

    def _dip(self, chain: list[int], sta: np.ndarray, pts: np.ndarray, ys: np.ndarray, room: float,
             wis: list[int], h: dict[int, float]) -> np.ndarray:
        """The heights `ys` of a tunnel, or lower ones where they leave less than `room` under the roof.

        A short underpass cannot get down between its mouths. The road then goes lower as a whole: level
        with its own line under the highest ground (DIP_CORE), and back up to its old height on both
        sides, through the mouths and out on the approaches (`h` is changed there), no steeper than
        TUNNEL_GRADE or the road is anyway and no tighter than DIP_RADIUS. The approaches end at the
        next junction surface or structure: where that is too near, the road goes as low as it can,
        and keeps the heights `ys` wherever those are lower (with their bend at the lowest point)."""
        g = self.terrain.sample(pts[:, 0], pts[:, 1])
        core = np.zeros(len(pts), bool)
        core[1:-1] = g[1:-1] >= g[1:-1].max(initial=-np.inf) - DIP_CORE
        need = g - room - st.TUBE_SHELL
        if not core.any() or (ys[core] <= need[core] + DIP_SLACK).all():
            return ys
        line = np.interp(sta, [0.0, sta[-1]], [h[chain[0]], h[chain[-1]]])
        if (g - line)[core].max() < DIP_EARTH:
            return ys
        drop = float((line - need)[core].max())
        a, b = np.flatnonzero(core)[[0, -1]]
        sides = []  # (points, metres from the core, heights) of both sides, the core's edge first
        for inner, end, before in ((list(range(a, -1, -1)), chain[0], chain[1]),
                                   (list(range(b, len(chain))), chain[-1], chain[-2])):
            out = self._approach(end, before, h)
            d = np.abs(sta[inner] - sta[inner[0]])
            sides.append(([chain[k] for k in inner] + [s for s, _ in out], np.concatenate([d, d[-1] + np.array([m for _, m in out])]),
                          np.concatenate([line[inner], [h[s] for s, _ in out]])))
        reach = [_dip_reach(d, y, drop) for _, d, y in sides]
        if None in reach:  # less deep: what the shorter side allows
            lo, hi = 0.0, drop
            for _ in range(12):
                mid = (lo + hi) / 2
                lo, hi = (lo, mid) if None in [_dip_reach(d, y, mid) for _, d, y in sides] else (mid, hi)
            drop, reach = lo, [_dip_reach(d, y, lo) or float(d[-1]) for _, d, y in sides]  # (none fits: no dip)
        lowered = dict(zip(chain, line - np.where(core, drop, 0.0)))
        lowered.update({chain[k]: line[k] - drop for k in range(a, b + 1)})
        for (sids, d, y), r in zip(sides, reach):
            lowered.update(zip(sids, y - _dip_side(d, drop, r)))
        new = np.array([lowered[s] for s in chain])
        new = np.minimum(new, ys)  # no higher anywhere than without the dip (beside the core, or less deep than wanted)
        if (new[core] - need[core]).max() > (ys[core] - need[core]).max() - DIP_SLACK:
            # No room for a dip, or the grade between the mouths already does as well.
            self.dips.update({self.ways[wi].way_id: (0.0, round(float((ys - need)[core].max()), 2)) for wi in wis})
            return ys
        changed = {s for s, y in lowered.items() if s in self.ground and abs(y - h[s]) > 1e-3}
        for s in changed:
            h[s] = float(lowered[s])
            self.lowered.append(self.pos[s])
        self._refresh(changed, h)
        missing = max(0.0, float((new - need)[core].max()))
        self.dips.update({self.ways[wi].way_id: (round(float((ys - new)[core].max()), 2), round(missing, 2)) for wi in wis})
        return new

    def _approach(self, end: int, before: int, h: dict[int, float]) -> list[tuple[int, float]]:
        """Ground points from a tunnel's end on along its road, with their distance from it: up to the next
        junction surface, structure or end of the road (that point excluded)."""
        if not hasattr(self, "_on_junction"):
            self._on_junction = set()
            for j in self.junctions:
                for arm in j.arms:
                    w = self.ways[arm.way]
                    d = (st.arclength(w.sxz) - arm.d0) * (1.0 if arm.forward else -1.0)
                    self._on_junction.update(s for s, x in zip(w.sid, d) if -1e-6 <= x <= arm.setback + SUPPORT_SPACING)
        out, m, prev, cur = [], 0.0, before, end
        while True:
            on = [n for n in self.neighbours[cur] if n != prev]
            if len(on) != 1:
                return out
            m += float(np.linalg.norm(self.pos[on[0]] - self.pos[cur]))
            prev, cur = cur, on[0]
            if cur not in self.ground or self._at_portal(cur) or cur in self._on_junction or cur == end:
                return out
            out.append((cur, m))

    def _component(self, start: int, todo: set[int], h: dict[int, float], point_layer: dict[int, int],
                   through: bool) -> tuple[list[int], set[int]]:
        """Structure points connected to `start` and the points they hang on (`anchors`: ground
        points, and lower decks where a higher one meets them). Bridge points of different
        layers join only through tunnel points or, with `through`, where one bridge just
        continues (both points have two neighbours)."""
        comp, stack, anchors, seen = [], [start], set(), set()
        while stack:
            s = stack.pop()
            if s in seen:
                continue
            seen.add(s)
            comp.append(s)
            for n in self.neighbours[s]:
                if n in h:
                    anchors.add(n)
                elif n in todo:
                    ls, ln = point_layer[s], point_layer[n]
                    cont = through and len(self.neighbours[s]) == 2 and len(self.neighbours[n]) == 2
                    if TUNNEL_KEY in (ls, ln) or ls == ln or cont:
                        stack.append(n)
                    elif ln < ls:
                        anchors.add(n)  # a lower deck: solved first (n > s: it anchors on s)
        return comp, anchors - seen

    def _junction_deck(self, comp: list[int], anchors: set[int], wis: list[int], layer: int,
                       h: dict[int, float]) -> None:
        """Decks that are not a simple chain (ramps joining on a bridge, interchanges): solved
        again with the ground as smooth links between their approaches, raised where they must
        clear what passes underneath (each requirement capped by the grade from the nearest
        approach). Their approaches are not raised: lifting the ramps of an interchange
        against its other arms made 40-50 % grades (A7 Mühlkreis Autobahn).
        Their heights here (for bridges solved later) are the smooth link, raised."""
        cset = set(comp)
        for s in comp:
            h[s] = float(self._link[s])
        # Ends no other way reaches (the road continues outside the region) stand on the
        # terrain in the solve: requirements are capped by the grade from them too.
        ends = [s for s in comp if len(self.neighbours[s]) == 1]
        held = sorted(anchors) + ends
        apos = np.array([self.pos[a] for a in held]) if held else None
        ah = np.array([h[a] for a in sorted(anchors)] +
                      [float(self.terrain.sample(*self.pos[s])) + self.lift for s in ends]) if held else None
        if self.clearance is None or apos is None:
            self._free.update(comp)
            return
        nodes = [n for wi in wis for n in self.ways[wi].nodes]
        g = st.MAX_GRADE[st.ROAD]
        for wi, length in self._arm_lengths(wis).items():
            w = self.ways[wi]
            # The girder depth build_decks gives this arm: deck pieces end at junction nodes.
            depth = st.deck_depth(st.BEAM, st.ROAD, length)
            req = self.clearance.required(w.sxz, w.half_width, layer, nodes) + depth
            for k, s in enumerate(w.sid):
                if s not in cset or not np.isfinite(req[k]):
                    continue
                d = np.linalg.norm(apos - self.pos[s], axis=1)
                y = float(min(req[k], np.min(ah + g * d)))
                self._floor[s] = max(self._floor.get(s, -np.inf), y)
                h[s] = max(h[s], y)
        self._free.update(comp)

    def _ramp_up(self, chain: list[int], sta: np.ndarray, req: np.ndarray, h: dict[int, float]) -> None:
        """Raise the approaches where the deck cannot reach what it must clear within the grade
        from its ends (an overpass whose approaches sit too low in the terrain model): each end
        goes up as far as needed (at most MAX_RAMP_RAISE), the ground roads behind it follow
        down at the grade, so the carve builds the embankment ramps."""
        if not np.isfinite(req).any():
            return
        g = st.MAX_GRADE[st.ROAD]
        L = float(sta[-1])
        ok = np.isfinite(req)
        for end, dist in ((chain[0], sta), (chain[-1], L - sta)):
            need = float(np.max(req[ok] - g * dist[ok]))
            rise = min(need - h[end], MAX_RAMP_RAISE)
            if rise > MIN_RAMP_RAISE:
                changed = self._raise(end, h[end] + rise, h, g)
                for n in changed:  # the ramp may round off above this, never dip below it
                    self._floor[n] = max(self._floor.get(n, -np.inf), h[n])
                self._refresh(changed, h)

    def _refresh(self, changed: set[int], h: dict[int, float]) -> None:
        """Bridges solved later must clear the raised ramps, not the old ground."""
        for wi in sorted({wi for n in changed for wi in self.point_ways[n]}):
            k = self._clear_item.get(wi)
            if k is not None:
                self.clearance.items[k].ys = np.array([h[i] for i in self.ways[wi].sid], float)

    def _raise(self, start: int, y: float, h: dict[int, float], grade: float) -> set[int]:
        """Lift ground point `start` to `y` and its ground neighbourhood to y - grade * distance;
        returns the points that changed. A tunnel portal is never lifted (its tube is fixed in the
        ground), nor anything behind it, and neither is a start that is one."""
        if self._at_portal(start):
            return set()
        h[start] = max(h[start], y)
        changed = {start}
        todo = [start]
        while todo:
            cur = todo.pop()
            for n in self.neighbours[cur]:
                if n not in self.ground or n not in h or self._at_portal(n):
                    continue
                t = h[cur] - grade * float(np.linalg.norm(self.pos[n] - self.pos[cur]))
                if t > h[n] + 1e-6:
                    h[n] = t
                    changed.add(n)
                    todo.append(n)
        return changed

    def _arm_lengths(self, wis: list[int]) -> dict[int, float]:
        """Way index -> length of the run of ways it belongs to, joined end to end where exactly
        two of them meet (as structures._chains cuts decks at junction nodes). Only drivable
        ways are seen here: where a path or track also meets at a node, _chains cuts the deck
        there and this run is longer, so the depth (and the floor) errs on the high side."""
        ends: dict[int, list[int]] = {}
        for wi in wis:
            for n in (self.ways[wi].nodes[0], self.ways[wi].nodes[-1]):
                ends.setdefault(n, []).append(wi)
        own = {wi: float(st.arclength(self.ways[wi].sxz)[-1]) for wi in wis}
        out: dict[int, float] = {}
        for wi in wis:
            if wi in out:
                continue
            run, todo = {wi}, [wi]
            while todo:
                cur = todo.pop()
                for n in (self.ways[cur].nodes[0], self.ways[cur].nodes[-1]):
                    if len(ends[n]) == 2:
                        for nb in ends[n]:
                            if nb not in run:
                                run.add(nb)
                                todo.append(nb)
            total = sum(own[k] for k in run)
            for k in run:
                out[k] = total
        return out

    def _at_portal(self, s: int) -> bool:
        return any(self.ways[wi].tube for wi in self.point_ways[s])

    def _chain(self, comp: list[int], anchors: set[int]) -> list[int] | None:
        """The component as one ordered path anchor -> points -> anchor, if it is one."""
        if len(anchors) != 2:
            return None
        cset = set(comp)
        a, b = sorted(anchors)
        chain, prev, cur = [a], None, a
        while cur != b:
            nxt = [n for n in self.neighbours[cur] if n != prev and (n in cset or (n == b and cur != a))]
            if len(nxt) != 1 or len(chain) > len(comp) + 1:
                return None
            prev, cur = cur, nxt[0]
            chain.append(cur)
        return chain if len(chain) == len(comp) + 2 and set(chain[1:-1]) == cset else None

    def _register_covered(self, wis: list[int], h: dict[int, float], registered: set[int]) -> None:
        """A bridge over a covered road clears its box (NetWay.clearance): register the covered
        ways of a solved component as Clearance items."""
        if self.clearance is None:
            return
        for wi in wis:
            w = self.ways[wi]
            if w.covered and wi not in registered and all(i in h for i in w.sid):
                registered.add(wi)
                self._deck_item[wi] = len(self.clearance.items)
                self.clearance.add(w.sxz, [h[i] for i in w.sid], w.half_width, w.clearance, w.layer,
                                   w.nodes, ramp=True)

    def _over_covered(self, h: dict[int, float]) -> None:
        """Ground roads mapped over a covered road's box (a street on the roof of an
        "Einhausung", tagged without a layer) are lifted onto it: a floor (lower bound for the
        second pass) on the soil the cover fill puts over the roof. Roads joining the covered
        network (approaches at the portals, junctions) and roads clearly below it keep their
        level."""
        import shapely
        from scipy.spatial import cKDTree

        cov = [wi for wi, w in enumerate(self.ways) if w.covered and all(i in h for i in w.sid)]
        if not cov:
            return
        joined = {n for wi in cov for n in self.ways[wi].nodes}
        lines = [shapely.LineString(self.ways[wi].sxz) for wi in cov]
        # over the box: the road's own surface reaches onto the box (its walls), not beside it
        reach = np.array([min(self.ways[wi].half_width, st.MAX_TUBE_WIDTH / 2) + 0.5 + st.TUBE_SHELL for wi in cov])
        tree = shapely.STRtree(lines)
        top = st.TUBE_HEIGHT[st.ROAD] + st.FILL_COVER
        sids, pos, halves = [], [], []
        for w in self.ways:
            if w.bridge or w.tube:
                continue
            own = np.array([w.xz[k] for k, n in enumerate(w.nodes) if n in joined]).reshape(-1, 2)
            keep = np.ones(len(w.sid), bool)
            if len(own):  # a road joining the covered network keeps its level near its own joints
                keep = cKDTree(own).query(w.sxz)[0] >= OVER_COVERED_JOINT
            sids += [s for s, k in zip(w.sid, keep) if k]
            pos.append(w.sxz[keep])
            halves += [min(w.half_width, st.MAX_TUBE_WIDTH / 2)] * int(keep.sum())  # (a broken width tag)
        if not sids:
            return
        sids, pos, halves = np.array(sids), np.vstack(pos), np.array(halves)
        pts = shapely.points(pos)
        pi, li = tree.query(pts, predicate="dwithin", distance=float(reach.max() + halves.max()))
        for c in np.unique(li):
            sel = pi[li == c]
            cw = self.ways[cov[c]]
            t = shapely.line_locate_point(lines[c], pts[sel])
            d = shapely.distance(pts[sel], lines[c])
            yc = np.interp(t, st.arclength(cw.sxz), [h[j] for j in cw.sid])
            ok = (t > 0.0) & (t < lines[c].length) & (d - halves[sel] < reach[c])
            for s, y, good in zip(sids[sel], yc, ok):
                if good and h[int(s)] >= y - 2.0:  # (not passing under a raised stretch of it)
                    self._floor[int(s)] = max(self._floor.get(int(s), -np.inf), float(y) + top)

    def _covered(self, s: int) -> bool:
        """A point of a covered road (not lowered under the ground)."""
        return any(self.ways[wi].covered for wi in self.point_ways[s])

    def _tunnel_network(self, comp: list[int], anchors: set[int], wis: list[int], h: dict[int, float]) -> None:
        """Heights of a tunnel component that is not a simple chain (ramps joining and leaving
        underground): the smooth (harmonic) interpolation between its portals over the network
        (straight by distance along any one way), lowered to stay under the ground like a chain
        (st.tunnel_profile: clear height + cover), with the grade limited along every link and
        never lower than the grade allows from the portals."""
        import heapq

        import scipy.sparse as sparse
        from scipy.sparse.linalg import spsolve

        idx = {s: k for k, s in enumerate(comp)}
        anchors = {a for a in anchors if a in h}
        rows, cols, vals = [], [], []
        rhs = np.zeros(len(comp))
        edges: dict[int, list[tuple[int, float]]] = {}
        for s in comp:
            k = idx[s]
            for n in self.neighbours[s]:
                if n not in idx and n not in anchors:
                    continue
                d = max(float(np.linalg.norm(self.pos[s] - self.pos[n])), 1e-3)
                rows.append(k)
                cols.append(k)
                vals.append(1.0 / d)
                if n in idx:
                    rows.append(k)
                    cols.append(idx[n])
                    vals.append(-1.0 / d)
                else:
                    rhs[k] += h[n] / d
                edges.setdefault(s, []).append((n, d))
        y = spsolve(sparse.csr_matrix((vals, (rows, cols)), shape=(len(comp), len(comp))), rhs)
        half = max(self.ways[wi].half_width for wi in wis) + 0.5
        pts = np.array([self.pos[s] for s in comp])
        g = np.minimum.reduce([self.terrain.sample(pts[:, 0] + dx, pts[:, 1] + dz)
                               for dx, dz in ((0, 0), (half, 0), (-half, 0), (0, half), (0, -half))])
        ceiling = g - st.TUBE_HEIGHT[st.ROAD] - st.PROFILE_COVER
        ceiling[[self._covered(x) for x in comp]] = np.inf
        grade = st.TUNNEL_GRADE[st.ROAD]
        # Lowest level the grade allows from the portals (multi-source search, highest bound first).
        low = {a: h[a] for a in anchors}
        heap = [(-h[a], a) for a in anchors]
        while heap:
            v, s = heapq.heappop(heap)
            if -v < low.get(s, -np.inf) - 1e-9:
                continue
            for n, d in edges.get(s, []) if s in idx else [(n, float(np.linalg.norm(self.pos[s] - self.pos[n])))
                                                            for n in self.neighbours[s] if n in idx]:
                if n in idx and -v - grade * d > low.get(n, -np.inf) + 1e-9:
                    low[n] = -v - grade * d
                    heapq.heappush(heap, (-low[n], n))
        # (the bound is kept by the grade pass below: it only lowers to within the grade of a
        # neighbour, and the bound itself keeps the grade)
        y = np.maximum(np.minimum(y, ceiling), [low.get(s, -np.inf) for s in comp])
        # Grade along every link (descending from the lowest points, portals included, fixed).
        level = {**{a: h[a] for a in anchors}, **{s: float(y[idx[s]]) for s in comp}}
        heap = [(v, s) for s, v in level.items()]
        heapq.heapify(heap)
        while heap:
            v, s = heapq.heappop(heap)
            if v > level[s] + 1e-9:
                continue
            for n in self.neighbours[s]:
                if n in idx:
                    lim = v + grade * float(np.linalg.norm(self.pos[s] - self.pos[n]))
                    if lim < level[n] - 1e-9:
                        level[n] = lim
                        heapq.heappush(heap, (lim, n))
        for s in comp:
            h[s] = level[s]

    def profile(self, w: NetWay, step: float = 2.0):
        """Densified centre line (points (m, 2), heights (m,)), linear between support points."""
        pts = [w.sxz[0]]
        ys = [self.height[w.sid[0]]]
        for k in range(len(w.sid) - 1):
            a, b = w.sxz[k], w.sxz[k + 1]
            ha, hb = self.height[w.sid[k]], self.height[w.sid[k + 1]]
            n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
            t = np.arange(1, n + 1) / n
            pts.extend(a + (b - a) * t[:, None])
            ys.extend(ha + (hb - ha) * t)
        return np.array(pts), np.array(ys)


def carve_under_bridges(terrain, bridges: list[tuple[np.ndarray, np.ndarray, float]], clearance: float = 0.5) -> None:
    """Cut away ground that would poke through a bridge deck (e.g. abutment slopes near its
    ends). Ground below the deck (the gap the bridge spans) is left untouched."""
    h = terrain.h
    s = terrain.spacing
    for pts, ys, half in bridges:
        for (x, z), y in zip(pts, ys):
            c0 = max(int(np.floor((x - half - terrain.min_x) / s)), 0)
            c1 = min(int(np.ceil((x + half - terrain.min_x) / s)), h.shape[1] - 1)
            r0 = max(int(np.floor((z - half - terrain.min_z) / s)), 0)
            r1 = min(int(np.ceil((z + half - terrain.min_z) / s)), h.shape[0] - 1)
            if c0 > c1 or r0 > r1:
                continue
            cc, rr = np.meshgrid(np.arange(c0, c1 + 1), np.arange(r0, r1 + 1))
            d = np.hypot(terrain.min_x + cc * s - x, terrain.min_z + rr * s - z)
            inside = d <= half + s
            limit = y - clearance
            sub = h[rr[inside], cc[inside]]
            h[rr[inside], cc[inside]] = np.minimum(sub, limit).astype(h.dtype)


def carve(terrain, roads: list[tuple[np.ndarray, np.ndarray, float]], lift: float, shoulder: float = 4.0,
          nearest=None) -> np.ndarray:
    """Reshape terrain so it meets each road surface.

    `roads`: (points (m, 2), surface heights (m,), half width). Inside the half width the
    ground is set just below the road (the lowest road where several reach a cell); across
    the shoulder it blends back to the original.
    Bridges must not be passed in (they span over the ground, see `carve_under_bridges`).
    `nearest`: a second terrain on the same grid, shaped likewise except that a cell takes the road
    it lies deepest in, at the point beside it. The lowest road within reach is up to
    slope x (half width + FLAT_MARGIN) below a steep road's own surface, about a metre at 17 %.
    Where the lowest road in reach lies LEVELS below that one, it passes under it (at a bridge end):
    the cell stays that lowest road's, as in `terrain`.
    Returns the weight per cell (1 = set to the road, 0 = untouched), for later passes.
    """
    h = terrain.h
    orig = h.copy()
    target = np.full(h.shape, np.nan, dtype=np.float64)
    weight = np.zeros(h.shape, dtype=np.float64)
    if nearest is not None:
        beside, outside = target.copy(), np.full(h.shape, np.inf)  # its road's ground, m outside that road
    s = terrain.spacing
    for pts, ys, half in roads:
        # Flat zone a bit wider than the road: render LODs sample the ground every few
        # metres, so the ground right next to the road must already be at road level.
        half = half + FLAT_MARGIN
        reach = half + shoulder
        for (x, z), y in zip(pts, ys):
            c0 = int(np.floor((x - reach - terrain.min_x) / s))
            c1 = int(np.ceil((x + reach - terrain.min_x) / s))
            r0 = int(np.floor((z - reach - terrain.min_z) / s))
            r1 = int(np.ceil((z + reach - terrain.min_z) / s))
            c0, r0 = max(c0, 0), max(r0, 0)
            c1, r1 = min(c1, h.shape[1] - 1), min(r1, h.shape[0] - 1)
            if c0 > c1 or r0 > r1:
                continue
            cc, rr = np.meshgrid(np.arange(c0, c1 + 1), np.arange(r0, r1 + 1))
            d = np.hypot(terrain.min_x + cc * s - x, terrain.min_z + rr * s - z)
            wgt = np.clip(1.0 - (d - half) / shoulder, 0.0, 1.0)
            ground = y - lift - GROUND_BELOW_ROAD
            # A higher weight wins; at equal weight the lower road (order-independent): the
            # ground never stays above any road surface whose flat zone reaches the cell.
            w0 = weight[rr, cc]
            sel = (wgt > w0) | ((wgt > 0) & (wgt >= w0) & (ground < target[rr, cc]))
            weight[rr[sel], cc[sel]] = wgt[sel]
            target[rr[sel], cc[sel]] = ground
            if nearest is not None:
                out, best = d - half, outside[rr, cc]
                sel = (wgt > 0) & ((out < best) | ((out == best) & (ground < beside[rr, cc])))
                outside[rr[sel], cc[sel]] = out[sel]
                beside[rr[sel], cc[sel]] = ground
    m = weight > 0
    if nearest is not None:
        under = m & (beside - target >= LEVELS)
        beside[under] = target[under]
        nearest.h[m] = (nearest.h[m] * (1 - weight[m]) + beside[m] * weight[m]).astype(nearest.h.dtype)
    h[m] = (orig[m] * (1 - weight[m]) + target[m] * weight[m]).astype(h.dtype)
    return weight
