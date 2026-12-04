"""Road surface heights for the whole network, and terrain shaped to fit the roads.

Real roads do not follow every bump of the ground: they have smooth longitudinal profiles,
are cut into slopes or built up on embankments. The importer therefore
1. inserts support points every few metres along every way,
2. decides one height per point from the terrain under the centre line,
3. smooths those heights over the network graph (shared OSM nodes keep ways continuous),
4. lets bridge decks follow a vertical curve between their anchors (clearing what passes
   underneath) and runs tunnels straight between their portals, lowered where the ground would
   not cover the tube (see structures.py), and
5. reshapes the terrain under and beside each road to meet the road surface (`carve`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import structures as st

SUPPORT_SPACING = 10.0  # m between support points along a way
FLAT_MARGIN = 2.0  # m of flat ground beside the road edge
GROUND_BELOW_ROAD = 0.15  # m, shaped ground under the road surface
SMOOTH_ITERATIONS = 12
MAX_RAMP_RAISE = 8.0  # m an overpass may lift its approaches to clear what passes underneath
MIN_RAMP_RAISE = 0.3  # m, smaller shortfalls are left to the deck's vertical curve


@dataclass
class NetWay:
    way_id: int
    nodes: list[int]
    xz: np.ndarray  # (n, 2) node positions in the tile frame
    half_width: float  # carriageway + attached sidewalks
    bridge: bool
    tunnel: bool = False  # runs in a tube (tunnel=yes|covered)
    layer: int = 0
    # Filled by RoadNetwork: support point ids/positions along the way.
    sid: list[int] = field(default_factory=list)
    sxz: np.ndarray | None = None


class RoadNetwork:
    """Heights of every support point of the drivable network.

    `clearance` (structures.Clearance, optional): ways a bridge must clear. The network adds its
    own ground roads and, layer by layer, its bridges to it. Tunnel components with fewer than
    two connections to ground roads (underground garages) are listed in `dropped` (way ids)."""

    def __init__(self, ways: list[NetWay], terrain, lift: float, clearance: st.Clearance | None = None):
        self.ways = ways
        self.terrain = terrain
        self.lift = lift
        self.clearance = clearance
        self.dropped: set[int] = set()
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
        ids = list(self.ground)
        if not ids:
            return {}
        p = np.array([self.pos[i] for i in ids])
        h = dict(zip(ids, (self.terrain.sample(p[:, 0], p[:, 1]) + self.lift).tolist()))
        # Laplacian smoothing over ground points (bridge points do not pull on the ground).
        for _ in range(SMOOTH_ITERATIONS):
            new = {}
            for i in ids:
                nb = [n for n in self.neighbours[i] if n in h]
                if nb:
                    new[i] = 0.5 * h[i] + 0.5 * sum(h[n] for n in nb) / len(nb)
                else:
                    new[i] = h[i]
            h = new
        self._clear_item: dict[int, int] = {}  # ground way index -> its Clearance item
        if self.clearance is not None:
            for wi, w in enumerate(self.ways):
                if not w.bridge and not w.tunnel:
                    self._clear_item[wi] = len(self.clearance.items)
                    self.clearance.add(w.sxz, [h[i] for i in w.sid], w.half_width, st.CLEARANCE["road"], w.layer,
                                       w.nodes, ramp=True)
        self._structures(h)
        return h

    def _structures(self, h: dict[int, float]) -> None:
        """Heights for points used only by bridges or tunnels, component by component (lowest
        layer first, so a bridge over a bridge clears it)."""
        todo = {s for w in self.ways if w.bridge or w.tunnel for s in w.sid if s not in h}
        comps = []
        seen: set[int] = set()
        for start in sorted(todo):
            if start in seen:
                continue
            comp, stack, anchors = [], [start], set()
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
                        stack.append(n)
            wis = sorted({wi for s in comp for wi in self.point_ways[s]})
            layer = max(self.ways[wi].layer for wi in wis)
            comps.append((layer, comp, anchors, wis))
        comps.sort(key=lambda c: (c[0], min(c[1])))
        registered: set[int] = set()
        for layer, comp, anchors, wis in comps:
            tunnel = all(self.ways[wi].tunnel for wi in wis)
            if tunnel and len(anchors) < 2:
                # Underground dead end (garage ramp, tunnel of a car park): left out as before.
                self.dropped.update(self.ways[wi].way_id for wi in wis)
                for s in comp:
                    h[s] = float(self.terrain.sample(*self.pos[s])) + self.lift
                continue
            chain = self._chain(comp, anchors)
            if chain is None:
                self._interpolate(comp, anchors, h)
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
                        depth = st.deck_depth(st.BEAM, st.ROAD, float(sta[-1]))
                        req = self.clearance.required(pts, half, layer, nodes) + depth
                        self._ramp_up(chain, sta, self.clearance.required(pts, half, layer, nodes, True) + depth, h)
                    ys = st.deck_profile(sta, h[chain[0]], h[chain[-1]], req)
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
                    self.clearance.add(w.sxz, [h[i] for i in w.sid], w.half_width, st.CLEARANCE["road"], w.layer,
                                       w.nodes, ramp=True)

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
                # Bridges solved later must clear the raised ramps, not the old ground.
                for wi in sorted({wi for n in changed for wi in self.point_ways[n]}):
                    k = self._clear_item.get(wi)
                    if k is not None:
                        self.clearance.items[k].ys = np.array([h[i] for i in self.ways[wi].sid], float)

    def _raise(self, start: int, y: float, h: dict[int, float], grade: float) -> set[int]:
        """Lift ground point `start` to `y` and its ground neighbourhood to y - grade * distance;
        returns the points that changed."""
        h[start] = max(h[start], y)
        changed = {start}
        todo = [start]
        while todo:
            cur = todo.pop()
            for n in self.neighbours[cur]:
                if n not in self.ground or n not in h:
                    continue
                t = h[cur] - grade * float(np.linalg.norm(self.pos[n] - self.pos[cur]))
                if t > h[n] + 1e-6:
                    h[n] = t
                    changed.add(n)
                    todo.append(n)
        return changed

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
    ground is set just below the road; across the shoulder it blends back to the original.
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
            sel = wgt > weight[rr, cc]
            weight[rr[sel], cc[sel]] = wgt[sel]
            target[rr[sel], cc[sel]] = ground
    m = weight > 0
    h[m] = (orig[m] * (1 - weight[m]) + target[m] * weight[m]).astype(h.dtype)
    return weight


MAX_CAP_SLOPE = 0.15


def junction_cap(centre: np.ndarray, height: float, arms: list[tuple[np.ndarray, float]], radius: float,
                 segments: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Disc that closes the wedge-shaped gaps where road ribbons meet at a node.

    `arms`: (unit direction away from the node, slope along it) for every way at the node.
    Each rim point takes the height of the road heading its way (slopes clamped); where
    several roads qualify the lowest wins, and directions without a road stay at the node
    height. The cap therefore never rises above the roads around it.
    Returns (vertices (n, 3) as x, y, z; faces).
    """
    ang = np.linspace(0.0, 2 * np.pi, segments, endpoint=False)
    dirs = np.column_stack([np.cos(ang), np.sin(ang)])
    ring = centre + radius * dirs
    ys = np.full(segments, height)
    for k, u in enumerate(dirs):
        candidates = []
        for d, slope in arms:
            c = float(u @ d)
            if c > 0.3:
                candidates.append(height + float(np.clip(slope, -MAX_CAP_SLOPE, MAX_CAP_SLOPE)) * radius * c)
        if candidates:
            ys[k] = min(min(candidates), height + MAX_CAP_SLOPE * radius)
    verts = np.vstack([[centre[0], height, centre[1]], np.column_stack([ring[:, 0], ys, ring[:, 1]])])
    faces = []
    for i in range(segments):
        a, b2 = 1 + i, 1 + (i + 1) % segments
        faces.append([0, b2, a])  # counter-clockwise seen from above (+y)
    return verts, np.array(faces)
