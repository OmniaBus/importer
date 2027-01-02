"""Road surface heights by a hierarchical least-squares profile solve (ADR 0018, stage 1).

The bus feels every kink in the road profile, and most kinks sit at junctions: when every way
pulls equally on a junction node, a side street drags the main road down or up. Here the
heights of all ground support points of the drivable network are decided together:

- **Data term:** each support point stays close to the terrain under the road (the median of
  the heights at the centre and both edges, plus the lift).
- **Smoothness:** squared curvature (second derivative of the height along the way) per
  support point, stiffer on higher road classes. Ways that continue into each other at a node
  (bend under 30 degrees) get the same term across the node, so joins are smooth too.
- **Hierarchy:** the road classes are solved one rank at a time, highest first (motorway,
  trunk, primary, ...). A lower class sees every point it shares with a higher one as fixed,
  so minor roads adapt to major ones and never pull them.
- **Junction planes:** every junction (or a compact cluster of junctions whose planes would
  overlap) is one plane. The support points of its arms up to the junction edge lie on it
  (at most `PLANE_REACH` out), so the junction polygon, the trimmed road ends, kerbs and paint
  share the same heights. The plane is solved with its highest road class (side streets count
  less); if that road runs straight through, tilting across it is penalised, so the main road
  keeps its cross-section unless the side streets really need it.
- **Limits:** the 1 m ALS terrain is the real road surface, so it has the last word: where
  the road leaves it by more than `DEVIATION_TARGET` (and the terrain is no steeper than a
  road can be, `MAX_TERRAIN_GRADE`), or overshoots the terrain around it (a
  smoothed step must not dip before it rises), the terrain's weight is raised and that point
  is pinned. Elsewhere, where the curvature still exceeds the grade-change limit of its class
  (per 5 m), its weight is raised. Each rank is re-solved until both hold. So the limit holds
  where the terrain allows it.

Deterministic: the same ways in the same order give the same matrices and the same heights.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

SUPPORT_SPACING = 4.0  # m between support points along a way
PLANE_MARGIN = SUPPORT_SPACING + 0.5  # m past an arm's setback that still lies on the junction plane
PLANE_REACH = 20.0  # m, no arm lies on its junction plane further out than this
CLUSTER_SPAN = 25.0  # m, largest distance between junction nodes sharing one plane
MINOR_DATA = 0.5  # weight of side-street points (relative) when a plane is fitted
CROSS_TILT = 25.0  # weight of a plane's tilt across its main road, per metre of road on the plane
THROUGH_ANGLE = math.radians(35)  # top-class arms within this of one axis: plane tilts only along it
JOIN_COS = -math.cos(math.radians(30))  # arms at a node this close to straight form a smooth join
DEVIATION_TARGET = 0.25  # m; the 1 m ALS terrain is the real road surface: stay close to it
GAP_HOPS = 2  # support points (about 8 m) each way: narrower dips in the terrain are filled
MAX_TERRAIN_GRADE = 0.2  # steeper terrain along a way is a wall or an artefact, not a road: smooth it
WALL_DATA = 1e-4  # weight of the terrain within one smoothing length of such a wall (an outlier)
OVERSHOOT = 0.03  # m the road may leave the range of the terrain heights around it
GRADE_WINDOW = 5.0  # m, grade-change limits are per this distance
MIN_SEGMENT = 0.25  # m, shorter steps are treated as this long in the curvature (conditioning)
ITERATIONS = 12
MAX_MULT = 1e4  # cap on the reweighting (keeps the normal equations well conditioned)
MINOR_MAX_MULT = 10.0  # the cap for side-street points on a junction plane
MAX_PLANE_SLOPE = 0.25  # a junction plane never tilts more than this
RISE_GRADE = 0.15  # beyond one smoothing length from a bridge end the road may rise off the terrain range
RISE_REACH = 6.0  # ... by RISE_GRADE per metre short of this many smoothing lengths
FLOOR_TOLERANCE = 0.005  # m a point may sit below its floor before the floor takes hold
FLOOR_START_MULT = 100.0  # first weight of a floor that takes hold (relative to a data row)
FLOOR_MAX_MULT = 1e8  # floors beat the terrain and any curvature limit
FLOOR_ITERATIONS = 8  # extra rounds for floors to take hold (x10 per round)
LEVEL_COS = math.cos(math.radians(30))  # decks leaving a node closer than this run side by side
LEVEL_REACH = 80.0  # m from the node over which converging decks are held level across
LEVEL_WEIGHT = 100.0  # weight per metre of a point held level with the deck beside it


def smoothing_length(rank: int) -> float:
    """m; the profile ignores terrain bumps shorter than about 2 pi times this."""
    if rank >= 7:  # trunk, motorway, primary
        return 9.0
    if rank >= 5:  # secondary, tertiary
        return 8.0
    if rank >= 3:  # links, unclassified, residential, busway
        return 7.0
    return 5.0  # living streets, service roads


def grade_change_limit(rank: int) -> float:
    """Largest grade change per `GRADE_WINDOW` (fraction): 2 % on streets, 4 % on service roads."""
    return 0.02 if rank >= 3 else 0.04


@dataclass
class JunctionArm:
    way: int  # index into the solved ways
    d0: float  # junction node, metres along the way from its first node
    forward: bool  # the arm runs along the way direction
    setback: float  # m, the junction surface reaches this far along the arm
    rank: int
    direction: np.ndarray  # unit (x, z) away from the node


@dataclass
class JunctionSpec:
    node: int
    centre: np.ndarray
    arms: list[JunctionArm]


@dataclass
class Plane:
    """y = h0 + g . (xz - centre)."""

    centre: np.ndarray
    h0: float
    g: np.ndarray
    nodes: list[int] = field(default_factory=list)

    def height(self, xz) -> np.ndarray:
        xz = np.asarray(xz, float)
        return self.h0 + (xz - self.centre) @ self.g


@dataclass
class _Cluster:
    nodes: list[int]
    centre: np.ndarray
    top: int  # highest rank of its arms
    axis: np.ndarray | None  # gradient direction when the plane only tilts along the main road
    cols: list[int] = field(default_factory=list)


class _Rows:
    """Sparse least-squares rows over support slots: coefficients, rhs, weight, limit."""

    def __init__(self):
        self.r: list[int] = []
        self.s: list[int] = []
        self.c: list[float] = []
        self.rhs: list[float] = []
        self.w: list[float] = []
        self.lim: list[float] = []  # curvature limit (1/m) for smoothness rows, nan for data rows
        self.n = 0

    def add(self, slots, coefs, rhs: float, w: float, lim: float = math.nan) -> None:
        self.r.extend([self.n] * len(slots))
        self.s.extend(slots)
        self.c.extend(coefs)
        self.rhs.append(rhs)
        self.w.append(w)
        self.lim.append(lim)
        self.n += 1


def _uf_find(parent: list[int], i: int) -> int:
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def solve_profiles(ways, rank: list[int], terrain, lift: float, junctions: list[JunctionSpec] = (),
                   deck: list[bool] | None = None, fixed: dict[int, float] | None = None,
                   floor: dict[int, float] | None = None, tube: list[bool] | None = None,
                   buried: frozenset[int] | set[int] = frozenset()
                   ) -> tuple[dict[int, float], dict[int, Plane], np.ndarray]:
    """Heights of every support point of `ways` (NetWay with `sid`/`sxz` filled), `rank[i]`
    the road class of `ways[i]` (DRAW_RANK). `deck[i]`: the way is a bridge deck; its points
    only follow the smoothness (the terrain under a deck says nothing about it), except the
    ends of a deck no ground road reaches. Returns (height per support id, plane per junction
    node, how far each support point moved from the terrain + lift (m; NaN on decks and near
    terrain walls, where the terrain is not a road surface)). `fixed`: heights decided elsewhere
    (support id -> height), e.g. tunnels; the rest of the network meets them. `floor`: lowest
    heights (support id -> height), e.g. what a bridge deck must clear and the ramps an overpass
    needs; such points stay free above it, so decks and their approaches form one smooth line
    (no kink at an abutment). `tube[i]`: the deck way is a tunnel tube (its ends hold the road
    to the terrain range like the ground; a bridge end lets it rise to the deck). `buried`:
    support ids where the terrain model shows an embankment over the road (a railway bridge it
    takes for solid ground): no terrain there, the road runs through smoothly."""
    deck = list(deck) if deck is not None else [False] * len(ways)
    # --- support points -------------------------------------------------------------------
    index: dict[int, int] = {}
    for w in ways:
        for s in w.sid:
            if s not in index:
                index[s] = len(index)
    n = len(index)
    if n == 0:
        return {}, {}, np.zeros(0)
    pos = np.zeros((n, 2))
    srank = np.full(n, -1)
    share = np.zeros(n)  # metres of road each point stands for
    half = np.zeros(n)
    dirs = np.zeros((n, 2))
    along: list[np.ndarray] = []
    slots: list[np.ndarray] = []
    for wi, w in enumerate(ways):
        sl = np.array([index[s] for s in w.sid])
        slots.append(sl)
        seg = np.linalg.norm(np.diff(w.sxz, axis=0), axis=1)
        along.append(np.concatenate([[0.0], np.cumsum(seg)]))
        pos[sl] = w.sxz
        l = np.concatenate([[0.0], seg]) / 2 + np.concatenate([seg, [0.0]]) / 2
        np.add.at(share, sl, l)
        tang = np.zeros_like(w.sxz)
        if len(w.sxz) > 1:
            tang[1:-1] = w.sxz[2:] - w.sxz[:-2]
            tang[0] = w.sxz[1] - w.sxz[0]
            tang[-1] = w.sxz[-1] - w.sxz[-2]
        tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
        better = rank[wi] > srank[sl]  # width/direction of the highest class through a point
        half[sl[better]] = w.half_width
        dirs[sl[better]] = tang[better]
        srank[sl] = np.maximum(srank[sl], rank[wi])
    share = np.maximum(share, 0.5)
    has_data = np.zeros(n, bool)  # points the terrain speaks for
    for wi in range(len(ways)):
        if not deck[wi]:
            has_data[slots[wi]] = True
    uses = np.zeros(n, int)
    for sl in slots:
        np.add.at(uses, np.unique(sl), 1)
    for wi in range(len(ways)):
        if deck[wi]:
            for k in (slots[wi][0], slots[wi][-1]):
                if uses[k] == 1:
                    has_data[k] = True  # a deck end no other way reaches: its abutment
    left = np.column_stack([dirs[:, 1], -dirs[:, 0]])
    samples = [terrain.sample(q[:, 0], q[:, 1]) for q in (pos, pos + left * half[:, None], pos - left * half[:, None])]
    with np.errstate(all="ignore"):
        z = np.nanmedian(np.vstack(samples), axis=0) + lift  # (all-NaN columns warn: handled below)
    edges = np.vstack([np.column_stack([sl[:-1], sl[1:]]) for wi, sl in enumerate(slots) if len(sl) > 1 and not deck[wi]]
                      or [np.zeros((0, 2), int)])
    hidden = np.zeros(n, bool)
    hidden[[index[s] for s in buried if s in index]] = True
    if hidden.any():  # a road buried from end to end has nothing else to go by: it keeps its terrain
        part = connected_components(sp.coo_matrix((np.ones(len(edges)), edges.T), (n, n)), directed=False)[1]
        open_parts = np.unique(part[~hidden & np.isfinite(z)])
        z[hidden & np.isin(part, open_parts)] = np.nan
    bad = ~np.isfinite(z)  # no terrain there: such points follow the smoothness only
    has_data &= ~bad
    # A bare-earth model has no bridge decks: under every unmapped culvert or underpass the road
    # would dive into the gap. A morphological closing over the road graph (dilate, then erode,
    # `GAP_HOPS` support points each way) fills such narrow dips and keeps everything wider.
    if bad.any():  # placeholder heights from the nearest points with terrain (for ranges and walls)
        z[bad] = np.nan
        for _ in range(len(z)):
            todo = np.isnan(z)
            if not todo.any():
                break
            vals = np.full(n, np.nan)
            for a, b in ((edges[:, 0], edges[:, 1]), (edges[:, 1], edges[:, 0])):
                ok = todo[a] & ~np.isnan(z[b])
                vals[a[ok]] = z[b[ok]]
            if np.isnan(vals[todo]).all():
                break
            z[todo] = vals[todo]
        z[np.isnan(z)] = np.nanmedian(z) if np.isfinite(z).any() else lift
    both = np.vstack([edges, edges[:, ::-1]])
    for op in (np.maximum, np.minimum):
        for _ in range(GAP_HOPS):
            nxt = z.copy()
            op.at(nxt, both[:, 0], z[both[:, 1]])
            z = nxt
    # Range of the terrain along each way within two smoothing lengths of a point, and whether
    # the terrain there is steeper than any road (a wall or an artefact the road must not follow).
    z_lo, z_hi = z.copy(), z.copy()
    steep = np.zeros(n, bool)
    for wi in range(len(ways)):
        if deck[wi]:
            continue
        sl, d = slots[wi], along[wi]
        reach = 2 * smoothing_length(rank[wi])
        lo = np.searchsorted(d, d - reach, side="left")
        hi = np.searchsorted(d, d + reach, side="right")
        zw = z[sl]
        wall = np.zeros(len(sl), bool)
        if len(sl) > 1:
            g = np.abs(np.diff(zw)) / np.maximum(np.diff(d), MIN_SEGMENT) > MAX_TERRAIN_GRADE
            wall[:-1] |= g
            wall[1:] |= g
        wlo = np.searchsorted(d, d - reach / 2, side="left")
        whi = np.searchsorted(d, d + reach / 2, side="right")
        for k in range(len(sl)):
            seg = zw[lo[k]:hi[k]]
            z_lo[sl[k]] = min(z_lo[sl[k]], seg.min())
            z_hi[sl[k]] = max(z_hi[sl[k]], seg.max())
            if wall[wlo[k]:whi[k]].any():  # within one smoothing length of a wall
                steep[sl[k]] = True
    z_lo[~has_data], z_hi[~has_data] = -np.inf, np.inf  # decks span gaps (or no terrain): no range
    # Next to a deck end the terrain drops away under the abutment: no road surface either.
    tube = list(tube) if tube is not None else [False] * len(ways)
    on_deck = np.zeros(n, bool)
    on_bridge = np.zeros(n, bool)
    for wi in range(len(ways)):
        if deck[wi]:
            on_deck[slots[wi]] = True
            if not tube[wi]:
                on_bridge[slots[wi]] = True
    for wi in range(len(ways)):
        sl, d = slots[wi], along[wi]
        ends = d[on_deck[sl]]
        if deck[wi] or not len(ends):
            continue
        near = np.min(np.abs(d[:, None] - ends[None]), axis=1) <= smoothing_length(rank[wi])
        steep[sl[near]] = True
        bridge_ends, tube_ends = d[on_bridge[sl]], d[on_deck[sl] & ~on_bridge[sl]]
        if len(bridge_ends):
            # The road may rise off the terrain range to meet a bridge deck (the model has a gap
            # at the bridgehead), less so further out: no cliff where the range takes hold again.
            reach = smoothing_length(rank[wi])
            dist = np.min(np.abs(d[:, None] - bridge_ends[None]), axis=1)
            room = np.where(dist <= reach, np.inf, RISE_GRADE * np.maximum(RISE_REACH * reach - dist, 0.0))
            if len(tube_ends):  # (not at a tunnel portal: the tube stays in the ground)
                room[np.min(np.abs(d[:, None] - tube_ends[None]), axis=1) <= reach] = 0.0
            z_hi[sl] = z_hi[sl] + room

    # --- junction planes ------------------------------------------------------------------
    claims: list[list[tuple[int, float]]] = [[] for _ in range(n)]  # (junction, distance to its node)
    for ji, j in enumerate(junctions):
        for a in j.arms:
            d = along[a.way] - a.d0
            if not a.forward:
                d = -d
            # Arms reach past the cut so the road ends there on the plane (apply_planes moves
            # the rest, where junctions crowd).
            reach = min(a.setback + PLANE_MARGIN, PLANE_REACH)
            inside = (d >= -1e-6) & (d <= max(reach, 1e-3))
            for k in np.nonzero(inside)[0]:
                claims[slots[a.way][k]].append((ji, float(d[k])))
    # Junctions whose planes would overlap share one, as long as the group stays compact.
    parent = list(range(len(junctions)))
    members_of = {ji: [ji] for ji in range(len(junctions))}
    for c in claims:
        for (ja, _), (jb, _) in zip(c[:-1], c[1:]):
            ra, rb = _uf_find(parent, ja), _uf_find(parent, jb)
            if ra == rb:
                continue
            ca = np.array([junctions[k].centre for k in members_of[ra]])
            cb = np.array([junctions[k].centre for k in members_of[rb]])
            if np.linalg.norm(ca[:, None] - cb[None], axis=2).max() > CLUSTER_SPAN:
                continue
            lo, hi = min(ra, rb), max(ra, rb)
            parent[hi] = lo
            members_of[lo] += members_of.pop(hi)
    groups: dict[int, list[int]] = {}
    for ji in range(len(junctions)):
        groups.setdefault(_uf_find(parent, ji), []).append(ji)
    clusters: list[_Cluster] = []
    cluster_of = {}
    for root in sorted(groups):
        members = groups[root]
        arms = [a for ji in members for a in junctions[ji].arms]
        if not arms:
            continue
        top = max(rank[a.way] for a in arms)  # the ways' own classes decide the solve order
        tops = np.array([a.direction for a in arms if rank[a.way] == top])
        m = tops.T @ tops
        evals, evecs = np.linalg.eigh(m)
        axis = evecs[:, 1]
        cross = np.abs(tops[:, 0] * axis[1] - tops[:, 1] * axis[0])
        axis = axis if np.all(cross <= math.sin(THROUGH_ANGLE)) else None
        centre = np.mean([junctions[ji].centre for ji in members], axis=0)
        for ji in members:
            cluster_of[ji] = len(clusters)
        clusters.append(_Cluster([junctions[ji].node for ji in members], centre, top, axis))
    bound = np.full(n, -1)  # cluster whose plane a point lies on
    for i, c in enumerate(claims):
        if not c:
            continue
        ji = min(c, key=lambda t: (t[1], t[0]))[0]
        cl = cluster_of.get(ji)
        if cl is not None and srank[i] <= clusters[cl].top:
            bound[i] = cl
    pinned_at = {index[s]: float(y) for s, y in (fixed or {}).items() if s in index}
    for i in pinned_at:
        bound[i] = -1  # a fixed height wins over a junction plane
    floor_at = {index[s]: float(y) for s, y in (floor or {}).items() if s in index and index[s] not in pinned_at}
    lowest = np.full(n, -np.inf)
    for i, y in floor_at.items():
        lowest[i] = y
    # A road climbing to a fixed height off the terrain (a raised deck) needs the length of a
    # vertical curve to get there; the terrain must not hold it back on that stretch.
    for wi in range(len(ways)):
        if deck[wi]:
            continue
        sl, d = slots[wi], along[wi]
        for k in range(len(sl)):
            y = pinned_at.get(int(sl[k]))
            if y is None:
                y = floor_at.get(int(sl[k]))
                if y is not None and y <= z[sl[k]]:
                    continue  # a floor below the terrain does not lift the road off it
            if y is None or abs(y - z[sl[k]]) <= DEVIATION_TARGET:
                continue
            reach = 2 * math.sqrt(abs(y - z[sl[k]]) * GRADE_WINDOW / grade_change_limit(rank[wi]))
            near = sl[np.abs(d - d[k]) <= reach]
            steep[near] = True
            z_lo[near] = np.minimum(z_lo[near], y)  # and may leave the terrain's range to get there
            z_hi[near] = np.maximum(z_hi[near], y)

    # --- smoothness terms (triples), grouped by the rank that solves them -----------------
    triples: dict[int, list[tuple[int, int, int, float, float]]] = {}
    for wi, w in enumerate(ways):
        sl = slots[wi]
        if len(sl) < 3:
            continue
        seg = np.diff(along[wi])
        for k in range(1, len(sl) - 1):
            triples.setdefault(rank[wi], []).append((sl[k - 1], sl[k], sl[k + 1], seg[k - 1], seg[k]))
    # Smooth joins across nodes where ways continue into each other.
    ends: dict[int, list[tuple[int, int, int, int, int]]] = {}  # point -> (neighbour, rank, way, k, side)
    for wi, w in enumerate(ways):
        sl = slots[wi]
        for k in range(len(sl)):
            if k > 0:
                ends.setdefault(sl[k], []).append((sl[k - 1], rank[wi], wi, k, -1))
            if k < len(sl) - 1:
                ends.setdefault(sl[k], []).append((sl[k + 1], rank[wi], wi, k, 1))
    for i in range(n):
        e = ends.get(i, [])
        if len(e) < 2 or bound[i] >= 0:
            continue
        for x in range(len(e)):
            for y in range(x + 1, len(e)):
                (pa, ra, wa, ka, _), (pb, rb, wb, kb, _) = e[x], e[y]
                if wa == wb and ka == kb:
                    continue  # the way's own triple
                da, db = pos[pa] - pos[i], pos[pb] - pos[i]
                la, lb = float(np.linalg.norm(da)), float(np.linalg.norm(db))
                if la < 1e-6 or lb < 1e-6 or (da @ db) / (la * lb) > JOIN_COS:
                    continue
                triples.setdefault(min(ra, rb), []).append((pa, i, pb, la, lb))

    levels = _level_ties(ways, deck, tube, slots, along, pos, rank, share, srank)

    # --- rank by rank ---------------------------------------------------------------------
    known = np.full(n, np.nan)
    for i, y in pinned_at.items():
        known[i] = y
    planes_solved: dict[int, Plane] = {}
    for r in sorted({int(x) for x in srank if x >= 0} | set(triples), reverse=True):
        free = np.nonzero((srank == r) & (bound < 0) & np.isnan(known))[0]
        col = np.full(n, -1)
        col[free] = np.arange(len(free))
        ncol = len(free)
        my = [ci for ci, c in enumerate(clusters) if c.top == r]
        for ci in my:
            c = clusters[ci]
            c.cols = [ncol, ncol + 1, ncol + 2]  # h0, gx, gz
            ncol += 3
        if ncol == 0:
            continue

        def expand(i: int):
            """Point i as (columns, coefficients, constant) in this rank's unknowns."""
            if col[i] >= 0:
                return [col[i]], [1.0], 0.0
            b = bound[i]
            if b >= 0 and clusters[b].top == r:
                c = clusters[b]
                dx = pos[i] - c.centre
                return c.cols, [1.0, float(dx[0]), float(dx[1])], 0.0
            v = known[i]
            if np.isnan(v):
                if b >= 0:  # on a plane solved with a higher rank
                    v = planes_solved[b].height(pos[i])
                    known[i] = v
                else:
                    raise RuntimeError(f"support point {i} has no height before rank {r}")
            return [], [], float(v)

        rows = _Rows()
        data_rows: list[int] = []
        mine = np.isin(bound, my)
        data_pts = np.nonzero(has_data & np.isnan(known) & (((srank == r) & (bound < 0)) | mine))[0]
        for i in data_pts:
            cs, cf, k0 = expand(i)
            wd = (1.0 if srank[i] == r else MINOR_DATA) * (WALL_DATA if steep[i] else 1.0)
            rows.add(cs, cf, z[i] - k0, float(share[i]) * wd)
            data_rows.append(i)
        # Points without terrain (decks, gaps) that no smoothness row reaches would leave the
        # system singular: a negligible pull towards the terrain under them keeps it defined.
        for i in np.nonzero(~has_data & np.isnan(known) & (srank == r) & (bound < 0))[0]:
            rows.add([col[i]], [1.0], z[i], 1e-9)
        lam = smoothing_length(r) ** 4
        lim = grade_change_limit(r) / GRADE_WINDOW
        curv_pts: list[int] = []  # middle point of each curvature row
        for a, b, c, l1, l2 in triples.get(r, []):
            l1, l2 = max(l1, MIN_SEGMENT), max(l2, MIN_SEGMENT)
            coef = (2 / (l1 * (l1 + l2)), -2 / (l1 * l2), 2 / (l2 * (l1 + l2)))
            cs, cf, k0 = [], [], 0.0
            for p, q in zip((a, b, c), coef):
                pc, pf, pk = expand(p)
                cs += pc
                cf += [q * f for f in pf]
                k0 += q * pk
            if not cs:
                continue
            rows.add(cs, cf, -k0, lam * (l1 + l2) / 2, lim)
            curv_pts.append(b)
        # Decks merging or diverging on a bridge: level across where their surfaces touch.
        for i, ja, jb, t, wgt in levels.get(r, []):
            cs, cf, k0 = expand(i)
            for q, f in ((ja, -(1.0 - t)), (jb, -t)):
                pc, pf, pk = expand(q)
                cs += pc
                cf += [f * x for x in pf]
                k0 += f * pk
            if cs:
                rows.add(cs, cf, -k0, wgt)
        for ci in my:
            c = clusters[ci]
            on = bound == ci
            # Keep every plane defined even when its arms are too short to fix it.
            rows.add([c.cols[0]], [1.0], float(np.mean(z[on])) if on.any() else 0.0, 1e-6)
            for cc in c.cols[1:]:
                rows.add([cc], [1.0], 0.0, 1e-6)
            if c.axis is not None:  # a main road through keeps its cross-section where it can
                perp = (-c.axis[1], c.axis[0])
                rows.add(c.cols[1:], list(perp), 0.0, CROSS_TILT * float(share[on & (srank == r)].sum()))
        # Floors: one row per point, silent while the point is above its floor; a point below
        # it gets a growing weight, a held point the curve passes above again is let go.
        fpts = np.array([i for i in floor_at if np.isnan(known[i]) and (col[i] >= 0 or bound[i] in my)], int)
        frow = np.arange(rows.n, rows.n + len(fpts))
        for i in fpts:
            cs, cf, k0 = expand(int(i))
            rows.add(cs, cf, float(lowest[i]) - k0, float(share[i]))
        a_mat = sp.csr_matrix((rows.c, (rows.r, rows.s)), shape=(rows.n, ncol))
        rhs = np.array(rows.rhs)
        w0 = np.array(rows.w)
        lims = np.array(rows.lim)
        is_curv = ~np.isnan(lims)
        mult = np.ones(rows.n)
        mult[frow] = 0.0
        dr = np.asarray(data_rows, int)
        cap = np.full(rows.n, MAX_MULT)
        cap[:len(dr)][srank[dr] != r] = MINOR_MAX_MULT  # side streets on a plane: never the main say
        cap[frow] = FLOOR_MAX_MULT
        nd = len(dr)
        cmid = np.asarray(curv_pts, int)
        crow = np.nonzero(is_curv)[0]
        pinned = np.zeros(n, bool)  # points the terrain holds: no further smoothing push there
        u = np.zeros(ncol)
        used = mult[frow].copy()
        for _ in range(ITERATIONS + (FLOOR_ITERATIONS if len(fpts) else 0)):
            wt = w0 * mult
            normal = (a_mat.T @ sp.diags(wt) @ a_mat).tocsc()
            u = np.atleast_1d(spsolve(normal, a_mat.T @ (wt * rhs)))
            val = a_mat @ u - rhs  # data rows: height - terrain; curvature rows: curvature
            hd = val[:nd] + z[dr]
            out = (hd > z_hi[dr] + OVERSHOOT) | (hd < z_lo[dr] - OVERSHOOT)
            far = (np.abs(val[:nd]) > DEVIATION_TARGET) & ~steep[dr]
            pinned[dr[far]] = True
            room = mult[:nd] < cap[:nd]  # rows at their cap have had their say
            out &= room
            far &= room
            below = (val[frow] < -FLOOR_TOLERANCE) & (mult[frow] < cap[frow])
            lifted = (val[frow] > FLOOR_TOLERANCE) & (mult[frow] > 0)  # the curve passes above it now
            over = np.abs(val[crow]) > lims[crow] * 1.02
            over &= ~pinned[cmid]
            if not over.any() and not out.any() and not far.any() and not below.any() and not lifted.any():
                break
            used = mult[frow].copy()  # the floor weights the last solve had
            mult[frow[below]] = np.maximum(mult[frow[below]] * 10.0, FLOOR_START_MULT)
            mult[frow[lifted]] = 0.0
            rc = crow[over]
            mult[rc] *= np.clip((np.abs(val[rc]) / lims[rc]) ** 2, 2.0, 50.0)
            grow = far | out
            mult[:nd][grow] *= np.clip((np.abs(val[:nd][grow]) / DEVIATION_TARGET) ** 2, 4.0, 50.0)
            np.minimum(mult, cap, out=mult)
        else:
            # Out of rounds with floors still not held: one more solve with them at full weight,
            # so the final lift onto them below is millimetres, not a kink.
            short = (val[frow] < -FLOOR_TOLERANCE) & (used < FLOOR_MAX_MULT) if len(frow) else np.zeros(0, bool)
            if short.any():
                mult[frow[short]] = FLOOR_MAX_MULT
                wt = w0 * mult
                normal = (a_mat.T @ sp.diags(wt) @ a_mat).tocsc()
                u = np.atleast_1d(spsolve(normal, a_mat.T @ (wt * rhs)))
        # Safety net for cliffs the reweighting cannot resolve: never leave the local range.
        if not np.all(np.isfinite(u)):
            raise RuntimeError(f"road profile solve failed for rank {r} (singular system)")
        known[free] = np.clip(u[col[free]], z_lo[free] - OVERSHOOT, z_hi[free] + OVERSHOOT)
        for ci in my:
            c = clusters[ci]
            p = u[c.cols]
            g = np.array(p[1:3], float)
            tilt = float(np.linalg.norm(g))
            if tilt > MAX_PLANE_SLOPE:  # only on cliffs the solve cannot resolve
                g *= MAX_PLANE_SLOPE / tilt
            planes_solved[ci] = Plane(c.centre, float(p[0]), np.array(g, float), list(c.nodes))
        for i in np.nonzero(np.isin(bound, my))[0]:  # (the clip only bites on cliffs, like above)
            known[i] = np.clip(planes_solved[bound[i]].height(pos[i]), z_lo[i] - OVERSHOOT, z_hi[i] + OVERSHOOT)
        # What the penalty left below a floor (millimetres) is lifted onto it.
        mine_pts = np.concatenate([free, np.nonzero(np.isin(bound, my))[0]])
        known[mine_pts] = np.maximum(known[mine_pts], lowest[mine_pts])
    heights = {s: float(known[i]) for s, i in index.items()}
    planes = {node: pl for pl in planes_solved.values() for node in pl.nodes}
    return heights, planes, np.where(steep | ~has_data, np.nan, known - z)


def _level_ties(ways, deck, tube, slots, along, pos, rank, share, srank) -> dict[int, list]:
    """Rows holding two bridge decks level across where they run side by side near the node
    they share (a ramp merging onto or diverging from a deck): (point, a, b, t, weight) with
    the point's height = the other deck's between its support points a and b (at t), grouped by
    the lowest point rank (srank) of the three (solved last, when the others are known)."""
    at_node: dict[int, list[tuple[int, int]]] = {}  # support slot -> (way, end index)
    for wi, w in enumerate(ways):
        if deck[wi] and not tube[wi] and len(slots[wi]) > 1:
            at_node.setdefault(int(slots[wi][0]), []).append((wi, 0))
            at_node.setdefault(int(slots[wi][-1]), []).append((wi, len(slots[wi]) - 1))
    # Inner points of a deck that another deck starts or ends at count too.
    for wi, w in enumerate(ways):
        if deck[wi] and not tube[wi]:
            for k in range(1, len(slots[wi]) - 1):
                if int(slots[wi][k]) in at_node:
                    at_node[int(slots[wi][k])].append((wi, k))
    # Deck ways meeting end to end (a deck split into several OSM ways) continue each other.
    ends: dict[int, list[tuple[int, int]]] = {}
    for wi in range(len(ways)):
        if deck[wi] and not tube[wi] and len(slots[wi]) > 1:
            for k in (0, len(slots[wi]) - 1):
                ends.setdefault(int(slots[wi][k]), []).append((wi, k))
    out: dict[int, list] = {}
    for node, arms in at_node.items():
        if len(arms) < 2:
            continue
        for x in range(len(arms)):
            for y in range(len(arms)):
                (wa, ka), (wb, kb) = arms[x], arms[y]
                if wa == wb or (rank[wb], -wb) > (rank[wa], -wa):
                    continue  # points of the lower class (b) are tied to the higher (a)
                for sb in (-1, 1):
                    for sa in (-1, 1):
                        a = _deck_arm(slots, along, ends, wa, ka, sa, LEVEL_REACH + 10.0)
                        b = _deck_arm(slots, along, ends, wb, kb, sb, LEVEL_REACH)
                        if a is not None and b is not None:
                            touch = ways[wa].half_width + ways[wb].half_width + 0.5
                            _tie_arm(out, pos, share, srank, a, b, touch)
    return out


def _deck_arm(slots, along, ends, wi, k, step, reach):
    """Support slots from point k of deck way wi in direction `step`, on into the next deck way
    where exactly two deck ways meet end to end, up to `reach` metres: (slots, ways) or None."""
    if not 0 <= k + step < len(slots[wi]):
        return None
    out, used, total = [int(slots[wi][k])], [wi], 0.0
    while total <= reach:
        nk = k + step
        if 0 <= nk < len(slots[wi]):
            total += abs(float(along[wi][nk] - along[wi][k]))
            out.append(int(slots[wi][nk]))
            k = nk
            continue
        nxt = [(w, e) for w, e in ends.get(int(slots[wi][k]), []) if w != wi]
        if len(ends.get(int(slots[wi][k]), [])) != 2 or len(nxt) != 1 or nxt[0][0] in used:
            break
        wi, k = nxt[0]
        step = 1 if k == 0 else -1
        used.append(wi)
    return out, used


def _tie_arm(out, pos, share, srank, a, b, touch) -> None:
    """Tie the points of arm b (after the node) to the line of arm a while the two run side by
    side (they must leave the node within LEVEL_COS of each other)."""
    (sa_, _), (sb_, _) = a, b
    da, db = pos[sa_[1]] - pos[sa_[0]], pos[sb_[1]] - pos[sb_[0]]
    la, lb = float(np.linalg.norm(da)), float(np.linalg.norm(db))
    if la < 1e-6 or lb < 1e-6 or (da @ db) / (la * lb) < LEVEL_COS:
        return
    line = pos[np.array(sa_)]
    seg = line[1:] - line[:-1]
    for slot in sb_[1:]:
        p = pos[slot]
        t = np.clip(np.einsum("ij,ij->i", p - line[:-1], seg) / np.maximum(np.einsum("ij,ij->i", seg, seg), 1e-12), 0, 1)
        d = np.linalg.norm(line[:-1] + seg * t[:, None] - p, axis=1)
        m = int(np.argmin(d))
        if d[m] > touch:
            break  # the arms have parted
        r = int(min(srank[slot], srank[sa_[m]], srank[sa_[m + 1]]))  # the others are known by then
        out.setdefault(r, []).append((slot, sa_[m], sa_[m + 1], float(t[m]), LEVEL_WEIGHT * float(share[slot])))


# --- junction layout <-> planes ---------------------------------------------------------------

BANK_RUN = 10.0  # m over which a road end fitted to a junction plane returns to its own profile
MAX_CAP_SLOPE = 0.15


def junction_specs(layout) -> list[JunctionSpec]:
    """Plane specs for the junctions of a `junctions.Layout` (line index = way index). Junctions
    where a bridge arrives keep their own heights."""
    out = []
    for j in layout.junctions:
        if j.bridge:
            continue
        arms = [JunctionArm(a.line, a.d0, a.forward, a.setback, a.rank, np.asarray(a.direction, float))
                for a in j.arms]
        out.append(JunctionSpec(j.node, np.asarray(j.centre, float), arms))
    return out


def apply_planes(layout, lines, planes: dict[int, Plane]) -> tuple[dict[int, list], dict[int, list]]:
    """Give every junction of `layout` the heights of its plane: outline, centre and corner kerbs.
    Where a junction was cut against an earlier one on another plane, the shared edge keeps the
    earlier surface. Returns (banks, shifts), each per line a list of road ends at a plane
    junction as (distance of the cut, value, +1/-1 outward along the line, distance of the
    junction node), for `fade_along`:
    - banks: height change per metre to the left of the line, so the road end tilts like the plane;
    - shifts: how far the road centre at the cut is off the plane (plane - road), so the road
      end can be moved onto it (usually a few millimetres; more where junctions crowd)."""
    import shapely

    from .junctions import offset_normals

    banks: dict[int, list[tuple[float, float, int, float]]] = {}
    shifts: dict[int, list[tuple[float, float, int, float]]] = {}
    polys = [j.polygon for j in layout.junctions]
    tree = shapely.STRtree(polys) if polys else None
    used: list[Plane | None] = []
    for ji, j in enumerate(layout.junctions):
        pl = None if j.bridge else planes.get(j.node)
        ring = j.outline
        ys = pl.height(ring) if pl is not None else np.array(j.outline_y, float)
        pts = shapely.points(ring[:, 0], ring[:, 1])
        for k in sorted(int(k) for k in tree.query(j.polygon, predicate="intersects") if k < ji):
            other = used[k]
            if other is None or other is pl or polys[k].is_empty:
                continue
            on = shapely.distance(polys[k], pts) <= 1e-4
            ys[on] = other.height(ring[on])
        if pl is not None:
            for a in j.arms:
                d = a.along(a.setback)
                p, y, left = lines[a.line].at(d, 1 if a.forward else -1)
                end = (1 if a.forward else -1, a.d0)
                banks.setdefault(a.line, []).append((d, float(pl.g @ left), *end))
                shifts.setdefault(a.line, []).append((d, float(pl.height(p)) - y, *end))
            j.height = float(pl.height(j.centre))
            kerbs = []
            # Corner sidewalks tilt with the plane like the road ends they continue.
            j.kerb_banks = [offset_normals(kp) @ pl.g for kp, _ in j.kerbs]
            for kp, _ in j.kerbs:  # on the plane, and on the outline where they touch it (seams)
                ky = pl.height(kp)
                dist = np.linalg.norm(kp[:, None] - ring[None], axis=2)
                k = np.argmin(dist, axis=1)
                at_ring = dist[np.arange(len(kp)), k] < 1e-6
                ky[at_ring] = ys[k[at_ring]]
                kerbs.append((kp, ky))
            j.kerbs = kerbs
        j.outline_y = ys
        used.append(pl)
    return banks, shifts


def fade_along(dist: np.ndarray, length: float, ends: list[tuple[float, float, int, float]],
               cuts: list[tuple[float, float]]) -> np.ndarray:
    """A per-road-end value (see `apply_planes`) at distances `dist` along a line: constant from
    the junction node to the cut, then back to zero over `BANK_RUN` (at most half the way to
    the next cut or the line end)."""
    out = np.zeros(len(dist))
    for d, b, sign, node in ends:
        if sign > 0:
            nxt = min([a for a, _ in cuts if a > d + 1e-6] + [length])
            run = max(min(BANK_RUN, (nxt - d) / 2), 1e-3)
            t = dist - d
        else:
            prv = max([e for _, e in cuts if e < d - 1e-6] + [0.0])
            run = max(min(BANK_RUN, (d - prv) / 2), 1e-3)
            t = d - dist
        lo, hi = min(d, node), max(d, node)
        inside = (dist >= lo - 1e-9) & (dist <= hi + 1e-9) & (t < 0)
        if sign < 0 and any(s2 > 0 and abs(n2 - node) < 1e-9 for _, _, s2, n2 in ends):
            inside &= np.abs(dist - node) > 1e-9  # a road through: its node counts once (forward arm)
        out += np.where(inside, b, b * np.clip(1.0 - t / run, 0.0, 1.0) * (t >= 0))
    return out


def planar_cap(centre: np.ndarray, height: float, arms: list[tuple[np.ndarray, float]], radius: float,
               segments: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Disc closing the wedge gaps where ways continue into each other at a node: one plane
    through the node, tilted like the roads (`arms`: unit direction away from the node, slope
    along it), so its rim meets the ribbons. Returns (vertices (n, 3) as x, y, z; faces)."""
    g = np.zeros(2)
    if arms:
        dmat = np.array([d for d, _ in arms])
        slopes = np.array([s for _, s in arms])
        axis = np.linalg.eigh(dmat.T @ dmat)[1][:, 1]
        if np.all(np.abs(dmat[:, 0] * axis[1] - dmat[:, 1] * axis[0]) <= math.sin(THROUGH_ANGLE)):
            # Ways running on along one line say nothing about the tilt across it.
            g = axis * float(np.linalg.lstsq((dmat @ axis)[:, None], slopes, rcond=None)[0][0])
        else:
            g = np.linalg.lstsq(dmat, slopes, rcond=None)[0]
        n = float(np.linalg.norm(g))
        if n > MAX_CAP_SLOPE:
            g *= MAX_CAP_SLOPE / n
    ang = np.linspace(0.0, 2 * np.pi, segments, endpoint=False)
    dirs = np.column_stack([np.cos(ang), np.sin(ang)])
    ring = centre + radius * dirs
    ys = height + radius * (dirs @ g)
    verts = np.vstack([[centre[0], height, centre[1]], np.column_stack([ring[:, 0], ys, ring[:, 1]])])
    faces = [[0, 1 + (i + 1) % segments, 1 + i] for i in range(segments)]  # counter-clockwise from above
    return verts, np.array(faces)
