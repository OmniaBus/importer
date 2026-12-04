"""Road surface heights for the whole network, and terrain shaped to fit the roads.

Real roads do not follow every bump of the ground: they have smooth longitudinal profiles,
are cut into slopes or built up on embankments. The importer therefore
1. inserts support points every few metres along every way,
2. decides one height per point from the terrain under the centre line,
3. smooths those heights over the network graph (shared OSM nodes keep ways continuous),
4. lets bridge decks span straight between their anchors, and
5. reshapes the terrain under and beside each road to meet the road surface (`carve`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SUPPORT_SPACING = 10.0  # m between support points along a way
FLAT_MARGIN = 2.0  # m of flat ground beside the road edge
GROUND_BELOW_ROAD = 0.15  # m, shaped ground under the road surface
SMOOTH_ITERATIONS = 12


@dataclass
class NetWay:
    way_id: int
    nodes: list[int]
    xz: np.ndarray  # (n, 2) node positions in the tile frame
    half_width: float  # carriageway + attached sidewalks
    bridge: bool
    # Filled by RoadNetwork: support point ids/positions along the way.
    sid: list[int] = field(default_factory=list)
    sxz: np.ndarray | None = None


class RoadNetwork:
    def __init__(self, ways: list[NetWay], terrain, lift: float):
        self.ways = ways
        self.terrain = terrain
        self.lift = lift
        self.pos: dict[int, np.ndarray] = {}
        self.neighbours: dict[int, set[int]] = {}
        self.ground: set[int] = set()
        next_virtual = -1
        for w in ways:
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
                if not w.bridge:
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
        self._bridges(h)
        return h

    def _bridges(self, h: dict[int, float]) -> None:
        """Heights for points used only by bridges: interpolate between the two nearest anchors."""
        bridge_points = {s for w in self.ways if w.bridge for s in w.sid if s not in h}
        if not bridge_points:
            return
        # Components of connected bridge points.
        seen: set[int] = set()
        for start in bridge_points:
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
                    elif n in bridge_points:
                        stack.append(n)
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
            anchors = list(anchors)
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
