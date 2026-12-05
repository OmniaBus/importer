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

from . import structures as st
from .profile_solve import SUPPORT_SPACING, JunctionSpec, Plane, solve_profiles

FLAT_MARGIN = 2.0  # m of flat ground beside the road edge
GROUND_BELOW_ROAD = 0.15  # m, shaped ground under the road surface
MAX_RAMP_RAISE = 8.0  # m an overpass may lift its approaches to clear what passes underneath
MIN_RAMP_RAISE = 0.3  # m, smaller shortfalls are left to the deck's vertical curve
TUNNEL_KEY = -(10 ** 6)  # layer key of tunnel points: they join any component they touch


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
    # Filled by RoadNetwork: support point ids/positions along the way.
    sid: list[int] = field(default_factory=list)
    sxz: np.ndarray | None = None


class RoadNetwork:
    """Heights of every support point of the drivable network.

    `clearance` (structures.Clearance, optional): ways a bridge must clear. The network adds its
    own ground roads and, layer by layer, its bridges to it. Tunnel components with fewer than
    two connections to ground roads (underground garages) are listed in `dropped` (way ids).
    `junctions`: junction specs with `JunctionArm.way` indexing `ways`; each gets a plane
    (`self.planes`, by junction node)."""

    def __init__(self, ways: list[NetWay], terrain, lift: float, clearance: st.Clearance | None = None,
                 junctions: list[JunctionSpec] = ()):
        self.ways = ways
        self.terrain = terrain
        self.lift = lift
        self.clearance = clearance
        self.dropped: set[int] = set()
        self.junctions = list(junctions)
        self.planes: dict[int, Plane] = {}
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
                if not w.bridge and not w.tunnel:
                    self.ground.add(s)
        self.height = self._solve()

    def _solve(self) -> dict[int, float]:
        if not self.ways:
            return {}
        # The ground is solved with decks and tubes as smooth links between their approaches
        # (no terrain on them); their own heights are decided below (`_structures`).
        solved, self.planes, self.deviation = solve_profiles(
            self.ways, [w.rank for w in self.ways], self.terrain, self.lift, self.junctions,
            [w.bridge or w.tunnel for w in self.ways], tube=[w.tunnel for w in self.ways])
        h = {s: y for s, y in solved.items() if s in self.ground}
        first = dict(h)
        self._link = solved  # decks as smooth links between their approaches
        self._clear_item: dict[int, int] = {}  # ground way index -> its Clearance item
        self._deck_item: dict[int, int] = {}  # bridge way index -> its Clearance item
        if self.clearance is not None:
            for wi, w in enumerate(self.ways):
                if not w.bridge and not w.tunnel:
                    self._clear_item[wi] = len(self.clearance.items)
                    self.clearance.add(w.sxz, [h[i] for i in w.sid], w.half_width, w.clearance, w.layer,
                                       w.nodes, ramp=True)
        self._floor: dict[int, float] = {}  # lowest heights: deck points, ramps raised for them
        self._free: set[int] = set()  # deck points solved again with the ground (above floors)
        self._structures(h)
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
                [w.bridge or w.tunnel for w in self.ways], fixed, self._floor, [w.tunnel for w in self.ways])
            h = {s: solved[s] for s in h}
            # What passes under the decks (ground roads and lower decks), as built.
            for wi, item in list(self._clear_item.items()) + list(self._deck_item.items()):
                self.clearance.items[item].ys = np.array([h[i] for i in self.ways[wi].sid])
        return h

    def _structures(self, h: dict[int, float]) -> None:
        """Heights for points used only by bridges or tunnels, component by component (lowest
        layer first, so a bridge over a bridge clears it)."""
        todo = {s for w in self.ways if w.bridge or w.tunnel for s in w.sid if s not in h}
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
            tunnel = all(self.ways[wi].tunnel for wi in wis)
            if tunnel and len(anchors) < 2:
                # Underground dead end (garage ramp, tunnel of a car park): left out as before.
                self.dropped.update(self.ways[wi].way_id for wi in wis)
                for s in comp:
                    h[s] = float(self.terrain.sample(*self.pos[s])) + self.lift
                continue
            chain = self._chain(comp, anchors)
            if chain is None and tunnel:
                self._interpolate(comp, anchors, h)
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
                    ys = st.tunnel_profile(sta, h[chain[0]], h[chain[-1]], ceiling, st.TUNNEL_GRADE[st.ROAD])
                else:
                    nodes = [n for wi in wis for n in self.ways[wi].nodes]
                    req = None
                    if self.clearance is not None:
                        depth = st.deck_depth(st.BEAM, st.ROAD, float(sta[-1]), sta)
                        at = np.array([point_layer.get(x, layer) for x in chain])
                        at[at == TUNNEL_KEY] = layer
                        req = self._required(pts, half, at, nodes) + depth
                        self._ramp_up(chain, sta, self._required(pts, half, at, nodes, True) + depth, h)
                    # Heights until the second pass (bridges solved later clear these): the
                    # smooth line on the floor the second pass starts from.
                    ys = st.deck_profile(sta, h[chain[0]], h[chain[-1]], req, camber=0.0)
                    floor = st.deck_floor(sta, h[chain[0]], h[chain[-1]], req, camber=0.0)
                    # The anchors too: the deck's floor rises from their heights.
                    for s, y in zip(chain, floor):
                        self._floor[s] = max(self._floor.get(s, -np.inf), float(y))
                for s, y in zip(chain[1:-1], ys[1:-1]):
                    h[s] = float(y)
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

    def _required(self, pts: np.ndarray, half: float, layers: np.ndarray, nodes, ramps_only: bool = False):
        """Clearance.required per point at that point's own layer (a chain whose layer changes
        along it clears below each part what lies below that part's layer)."""
        req = np.full(len(pts), -np.inf)
        for lay in np.unique(layers):
            r = self.clearance.required(pts, half, int(lay), nodes, ramps_only)
            req = np.where(layers == lay, r, req)
        return req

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
        return any(self.ways[wi].tunnel for wi in self.point_ways[s])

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

    def _interpolate(self, comp: list[int], anchors: set[int], h: dict[int, float]) -> None:
        """Fallback for components that are not a simple chain: interpolate between the two
        nearest anchors."""
        if not anchors:
            # Isolated bridge: anchor its two most distant points on the terrain.
            pts = np.array([self.pos[s] for s in comp])
            d = np.linalg.norm(pts[:, None] - pts[None], axis=2)
            i, j = np.unravel_index(np.argmax(d), d.shape)
            for k in (i, j):
                s = comp[k]
                h[s] = float(self.terrain.sample(*self.pos[s])) + self.lift
                anchors.add(s)
            comp = [s for s in comp if s not in anchors]
        anchors = sorted(anchors)
        apos = np.array([self.pos[a] for a in anchors])
        ah = np.array([h[a] for a in anchors])
        for s in comp:
            d = np.linalg.norm(apos - self.pos[s], axis=1)
            if len(anchors) == 1:
                h[s] = float(ah[0])
                continue
            i, j = np.argsort(d)[:2]
            t = d[i] / max(d[i] + d[j], 1e-9)
            h[s] = float(ah[i] + (ah[j] - ah[i]) * t)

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


def carve(terrain, roads: list[tuple[np.ndarray, np.ndarray, float]], lift: float, shoulder: float = 4.0) -> np.ndarray:
    """Reshape terrain so it meets each road surface.

    `roads`: (points (m, 2), surface heights (m,), half width). Inside the half width the
    ground is set just below the road (the lowest road where several reach a cell); across
    the shoulder it blends back to the original.
    Bridges must not be passed in (they span over the ground, see `carve_under_bridges`).
    Returns the weight per cell (1 = set to the road, 0 = untouched), for later passes.
    """
    h = terrain.h
    orig = h.copy()
    target = np.full(h.shape, np.nan, dtype=np.float64)
    weight = np.zeros(h.shape, dtype=np.float64)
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
    m = weight > 0
    h[m] = (orig[m] * (1 - weight[m]) + target[m] * weight[m]).astype(h.dtype)
    return weight
