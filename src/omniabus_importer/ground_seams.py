"""Shared tile edges of the constrained ground (ADR 0018 stage 3; docs/ground.md "Tile edges").

Every tile edge of a region is decided once, for both tiles along it: the same points with the
same explicit heights, so neighbouring `ground.bin` arrangements meet exactly in 3D.

An edge runs between two geodetic tile corners; its points are given geodetically (lon/lat on the
Web-Mercator edge, linear in lon/lat, and an ellipsoidal height), which no tile frame (and no
working frame) prefers: each tile transforms them into its own frame and snaps them to the
millimetre lattice. At terrain height the shared edge therefore leans a few centimetres off the
tile's quad (`tile.json` corners, at ellipsoidal height 0) — that is what makes the tiles meet.

- Points: the edge split evenly into pieces of at most SPLIT heightfield spacings, plus every
  crossing of a face outline (decided footprints, areas, holes) or chunk line of either tile with
  the edge (computed in that tile's frame), merged within MERGE (a crossing wins over a split
  point, a corner over everything).
- Heights (ellipsoidal, then each tile frame's y): the terrain height = the mean of both tiles'
  final heightfields there; per decided class touching the point (in either tile), that class's
  surface height (the mean over the tiles it touches). Every face carries one height at an edge
  point: the topmost decided one there, else the terrain (ground_mesh.TileBoundary.heights).
- Corners are shared by up to four tiles and decided once over all of them.
- Edges on the region border (one tile) follow the same rules with that tile alone; they are not
  decided with whatever tile lies beyond (`shared_edges`).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.geometry import LineString

from . import ground_mesh as gm
from .geo import EnuFrame, geodetic_to_ecef
from .grid import TileId, tile_lat, tile_lon

SPLIT = 3  # heightfield spacings per edge piece at most (the game's LOD 0 step)
MERGE = 0.005  # m: edge points closer than this are one
TOUCH = 0.005  # m: a decided class within this of an edge point touches it
FIXED_POINT_STEPS = 3  # the height along the geodetic vertical that meets a surface given in a tile frame
NEAR_EDGE = 12.0  # m: decided triangles this close to the tile quad shape its edge heights

Corner = tuple[int, int, int]  # (z, x, y) of the tile grid corner
EdgeKey = tuple[Corner, Corner]  # canonical: sorted


@dataclass
class TileSide:
    """What the edges need from one tile (its frame): the outlines that may cross an edge, the
    decided surfaces near its edges (class -> Soup) with their footprints, its final terrain."""

    tile: TileId
    frame: EnuFrame
    terrain: Callable[[np.ndarray, np.ndarray], np.ndarray]  # (x, z) -> y, tile frame
    spacing: float  # heightfield spacing (m)
    outlines: list = field(default_factory=list)  # shapely lines (tile frame)
    soups: dict = field(default_factory=dict)  # decided class -> ground_mesh.Soup
    footprints: dict = field(default_factory=dict)  # decided class -> polygon (tile frame)


@dataclass
class Edge:
    """The decided points of one edge, from corner key[0] to key[1]."""

    lon: np.ndarray
    lat: np.ndarray
    terrain: np.ndarray  # ellipsoidal heights (m)
    decided: dict[str, np.ndarray]  # class -> ellipsoidal heights, NaN where the class does not touch

    @property
    def top(self) -> np.ndarray:
        """The height the points are placed at: the topmost decided surface, else the terrain."""
        h = self.terrain.copy()
        stack = [v for v in self.decided.values()]
        if stack:
            d = np.fmax.reduce(stack)
            h = np.where(np.isnan(d), h, d)
        return h

    def __len__(self) -> int:
        return len(self.lon)


def corners(tile: TileId) -> list[Corner]:
    """Grid corners NW, NE, SE, SW (the order of TileId.corners)."""
    z, x, y = tile.z, tile.x, tile.y
    return [(z, x, y), (z, x + 1, y), (z, x + 1, y + 1), (z, x, y + 1)]


def corner_lonlat(c: Corner) -> tuple[float, float]:
    return tile_lon(c[1], c[0]), tile_lat(c[2], c[0])


def edges_of(tile: TileId) -> list[EdgeKey]:
    """The tile's four edges in ring order (NW-NE, NE-SE, SE-SW, SW-NW), canonical keys."""
    c = corners(tile)
    return [tuple(sorted((c[k], c[(k + 1) % 4]))) for k in range(4)]


def _meet(side: TileSide, lon: np.ndarray, lat: np.ndarray, h: np.ndarray, surface) -> np.ndarray:
    """Ellipsoidal heights where the geodetic verticals at (lon, lat) meet `surface` (tile frame
    (x, z) -> y; NaN = none), starting from `h`."""
    h = np.asarray(h, float).copy()
    for _ in range(FIXED_POINT_STEPS):
        p = side.frame.to_godot(lon, lat, h)
        h = h + (surface(p[:, 0], p[:, 2]) - p[:, 1])
    return h


def _heights(sides: list[TileSide], lon: np.ndarray, lat: np.ndarray, h0: np.ndarray):
    """Terrain and decided-class heights (ellipsoidal) at the points, averaged over the tiles."""
    terrain = np.mean([_meet(s, lon, lat, h0, s.terrain) for s in sides], axis=0)
    decided: dict[str, np.ndarray] = {}
    for cls in sorted(gm.DECIDED):
        acc, n = np.zeros(len(lon)), np.zeros(len(lon))
        for s in sides:
            if cls not in s.soups:
                continue
            p = s.frame.to_godot(lon, lat, terrain)
            touch = shapely.dwithin(s.footprints[cls], shapely.points(p[:, 0], p[:, 2]), TOUCH)
            if not touch.any():
                continue
            soup = s.soups[cls]
            hk = _meet(s, lon[touch], lat[touch], terrain[touch], lambda x, z: soup.heights(np.column_stack([x, z])))
            ok = np.isfinite(hk)
            idx = np.nonzero(touch)[0][ok]
            acc[idx] += hk[ok]
            n[idx] += 1
        if n.any():
            decided[cls] = np.where(n > 0, acc / np.maximum(n, 1), np.nan)
    return terrain, decided


def _crossings(side: TileSide, lon: np.ndarray, lat: np.ndarray, h: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Edge parameters where the tile's outlines and chunk lines cross the edge polyline (the
    points (lon, lat, h) at parameters `s`), in this tile's frame."""
    if not side.outlines:
        return np.zeros(0)
    p = side.frame.to_godot(lon, lat, h)[:, [0, 2]]
    line = LineString(p)
    tree = shapely.STRtree(side.outlines)
    cand = tree.query(line, predicate="intersects")
    if not len(cand):
        return np.zeros(0)
    hits = shapely.get_coordinates(shapely.intersection(line, np.asarray(side.outlines, dtype=object)[cand]))
    if not len(hits):
        return np.zeros(0)
    along = shapely.line_locate_point(line, shapely.points(hits))
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    return np.interp(along, cum, s)


def merge_points(s_split: np.ndarray, s_cross: np.ndarray, length: float, merge: float = MERGE) -> np.ndarray:
    """Sorted edge parameters: the corners (0, 1), the crossings and the split points, merged
    within `merge` metres (`length` = the edge's length): a corner wins over a crossing, a
    crossing over a split point; crossings within `merge` of each other become their mean."""
    tol = merge / max(length, 1e-9)
    cross = np.sort(np.asarray(s_cross, float))
    cross = cross[(cross > tol) & (cross < 1 - tol)]
    merged = []
    for c in cross:
        if merged and c - merged[-1][-1] < tol:
            merged[-1].append(c)
        else:
            merged.append([c])
    cross = np.array([np.mean(g) for g in merged])
    split = np.asarray(s_split, float)
    split = split[(split > tol) & (split < 1 - tol)]
    if len(cross) and len(split):
        near = np.abs(split[:, None] - cross[None, :]).min(axis=1) < tol
        split = split[~near]
    return np.unique(np.concatenate([[0.0, 1.0], cross, split]))


def _length(a: Corner, b: Corner, h: float) -> float:
    pa = np.array(geodetic_to_ecef(*corner_lonlat(a), h))
    pb = np.array(geodetic_to_ecef(*corner_lonlat(b), h))
    return float(np.linalg.norm(pa - pb))


def decide_edges(sides: dict[TileId, TileSide], h_ref: float) -> dict[EdgeKey, Edge]:
    """Every edge of the region's tiles, decided once for the tiles along it."""
    by_corner: dict[Corner, list[TileSide]] = {}
    by_edge: dict[EdgeKey, list[TileSide]] = {}
    for tid, side in sorted(sides.items()):
        for c in corners(tid):
            by_corner.setdefault(c, []).append(side)
        for e in edges_of(tid):
            by_edge.setdefault(e, []).append(side)
    # Corners: decided once over every tile touching them.
    corner_at: dict[Corner, tuple[float, dict[str, float]]] = {}
    for c, ss in sorted(by_corner.items()):
        lon, lat = (np.array([v]) for v in corner_lonlat(c))
        terrain, decided = _heights(ss, lon, lat, np.array([h_ref]))
        corner_at[c] = (float(terrain[0]), {k: float(v[0]) for k, v in decided.items()})
    out: dict[EdgeKey, Edge] = {}
    for key, ss in sorted(by_edge.items()):
        a, b = key
        (lon_a, lat_a), (lon_b, lat_b) = corner_lonlat(a), corner_lonlat(b)
        length = _length(a, b, h_ref)
        n = max(1, math.ceil(length / (SPLIT * min(s.spacing for s in ss)) - 1e-9))
        s_split = np.linspace(0.0, 1.0, n + 1)

        def at(s):
            return lon_a + (lon_b - lon_a) * s, lat_a + (lat_b - lat_a) * s

        # Provisional boundary at the terrain (the split points) to find the crossings on.
        lon, lat = at(s_split)
        provisional, _ = _heights(ss, lon, lat, np.full(len(lon), h_ref))
        s_cross = np.concatenate([_crossings(sd, lon, lat, provisional, s_split) for sd in ss])
        s = merge_points(s_split, s_cross, length)
        lon, lat = at(s)
        inner = slice(1, len(s) - 1)
        terrain = np.empty(len(s))
        terrain[inner], d_in = _heights(ss, lon[inner], lat[inner], np.interp(s, s_split, provisional)[inner])
        terrain[0], terrain[-1] = corner_at[a][0], corner_at[b][0]
        decided = {}
        for cls in sorted(set(d_in) | set(corner_at[a][1]) | set(corner_at[b][1])):
            d = np.full(len(s), np.nan)
            if cls in d_in:
                d[inner] = d_in[cls]
            d[0] = corner_at[a][1].get(cls, np.nan)
            d[-1] = corner_at[b][1].get(cls, np.nan)
            decided[cls] = d
        out[key] = Edge(lon, lat, terrain, decided)
    return out


def shared_edges(tile: TileId, tiles) -> list[bool]:
    """Which of the tile's edges (edges_of order) were decided with a neighbour tile of `tiles`."""
    others = {e for t in tiles if t != tile for e in edges_of(t)}
    return [e in others for e in edges_of(tile)]


def tile_boundary(tile: TileId, frame: EnuFrame, edges: dict[EdgeKey, Edge]) -> gm.TileBoundary:
    """The tile's boundary ring (tile frame, int mm) with its explicit heights, from the decided
    edges (in ring order NW-NE-SE-SW)."""
    c = corners(tile)
    lon, lat, top, terrain = [], [], [], []
    decided: dict[str, list[np.ndarray]] = {cls: [] for e in edges.values() for cls in e.decided}
    for k in range(4):
        key = tuple(sorted((c[k], c[(k + 1) % 4])))
        e = edges[key]
        sl = slice(None, -1) if key[0] == c[k] else slice(None, 0, -1)  # from c[k], without c[k+1]
        lon.append(e.lon[sl])
        lat.append(e.lat[sl])
        top.append(e.top[sl])
        terrain.append(e.terrain[sl])
        for cls in decided:
            decided[cls].append(e.decided[cls][sl] if cls in e.decided else np.full(len(e) - 1, np.nan))
    lon, lat, top, terrain = (np.concatenate(v) for v in (lon, lat, top, terrain))
    p = frame.to_godot(lon, lat, top)
    ring = np.round(p[:, [0, 2]] / gm.QUANT).astype(np.int64)

    def y_mm(h):
        y = frame.to_godot(lon, lat, np.where(np.isnan(h), 0.0, h))[:, 1]
        return np.where(np.isnan(h), gm.HEIGHTFIELD, np.round(y / gm.QUANT)).astype(np.int64)

    return gm.TileBoundary(ring, y_mm(terrain), {cls: y_mm(np.concatenate(v)) for cls, v in decided.items()})


# --- the seam check --------------------------------------------------------------------------


def edge_vertices(part: gm.GroundPart) -> dict[int, set[int]]:
    """Vertices on the part's tile edges (edges used by one face ring, holes excluded) -> the
    heights (mm) the faces carry there."""
    uses: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    hole = gm.CLASSES.index("hole")
    for f in part.faces:
        for r, h in zip(f.rings, f.heights):
            rn, hn = np.roll(r, -1), np.roll(h, -1)
            for a, b, ha, hb in zip(r.tolist(), rn.tolist(), h.tolist(), hn.tolist()):
                key = (min(a, b), max(a, b))
                uses.setdefault(key, []).append((f.cls, ha if a < b else hb, hb if a < b else ha))
    out: dict[int, set[int]] = {}
    for (a, b), u in uses.items():
        if len(u) == 1 and u[0][0] != hole:
            out.setdefault(a, set()).add(u[0][1])
            out.setdefault(b, set()).add(u[0][2])
    return out


EDGE_TOL = 0.05  # m: a tile-edge vertex lies on its geodetic edge to the millimetre lattice


def _edge_offsets(tile: TileId, lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance (m) of geodetic points to each of the tile's four Mercator edges (constant
    latitude north and south, constant longitude east and west; edges_of order) and their
    parameter along it (lon/lat linear, from the edge's first corner in ring order): (4, n) each.
    Height-independent: the decided edge points lie on these lines at any height, while in the
    tile frame they lean ~h·d/R off the corner lines at height 0 (half a metre at 2500 m)."""
    c = [corner_lonlat(k) for k in corners(tile)]
    m_lat = 111_320.0
    m_lon = m_lat * np.cos(np.radians(lat))
    off, along = [], []
    for k in range(4):
        (lo0, la0), (lo1, la1) = c[k], c[(k + 1) % 4]
        if k % 2 == 0:  # north / south: constant latitude
            off.append(np.abs(lat - la0) * m_lat)
            along.append((lon - lo0) / (lo1 - lo0))
        else:  # east / west: constant longitude
            off.append(np.abs(lon - lo0) * m_lon)
            along.append((lat - la0) / (la1 - la0))
    return np.array(off), np.array(along)


def _side_points(tile: TileId, part: gm.GroundPart, verts: dict[int, set[int]], key: EdgeKey,
                 tol: float = EDGE_TOL) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The part's edge vertices on edge `key`: within `tol` m of that geodetic edge (at the
    vertex's own height) and not nearer another edge (corners belong to both). ECEF points at
    their lowest and highest face height, sorted from key[0] to key[1]."""
    f = tile.frame()
    idx = np.array(sorted(verts), np.int64)
    if not len(idx):
        return np.zeros(0), np.zeros((0, 3)), np.zeros((0, 3))
    xz = part.xz[idx] * gm.QUANT
    lo = np.array([min(verts[i]) for i in idx.tolist()], float) * gm.QUANT
    hi = np.array([max(verts[i]) for i in idx.tolist()], float) * gm.QUANT
    lon, lat, _ = f.godot_to_geodetic(np.column_stack([xz[:, 0], hi, xz[:, 1]]))
    off, along = _edge_offsets(tile, lon, lat)
    k = edges_of(tile).index(key)
    sel = (off[k] <= tol) & (off[k] <= off.min(axis=0) + 1e-3) & (along[k] >= -1e-4) & (along[k] <= 1 + 1e-4)
    s = along[k][sel] if corners(tile)[k] == key[0] else 1 - along[k][sel]
    xz, lo, hi = xz[sel], lo[sel], hi[sel]
    order = np.argsort(s)

    def ecef(y):
        lon, lat, h = f.godot_to_geodetic(np.column_stack([xz[:, 0], y, xz[:, 1]]))
        return np.column_stack(geodetic_to_ecef(lon, lat, h))

    return s[order], ecef(lo)[order], ecef(hi)[order]


def seam_report(parts: dict[TileId, gm.GroundPart]) -> dict:
    """For every edge shared by two tiles with a ground part: equal vertex counts and the largest
    3D distance (m, frame-independent) between their matching vertices (at the lowest and the
    highest face height there)."""
    verts = {t: edge_vertices(p) for t, p in parts.items()}
    by_edge: dict[EdgeKey, list[TileId]] = {}
    for t in sorted(parts):
        for e in edges_of(t):
            by_edge.setdefault(e, []).append(t)
    edges = []
    for key, ts in sorted(by_edge.items()):
        if len(ts) != 2:
            continue
        (_, la, ha), (_, lb, hb) = (_side_points(t, parts[t], verts[t], key) for t in ts)
        row = {"edge": [list(key[0]), list(key[1])], "tiles": [str(t) for t in ts], "counts": [len(la), len(lb)]}
        if len(la) == len(lb) and len(la):
            row["max_delta"] = float(max(np.linalg.norm(la - lb, axis=1).max(), np.linalg.norm(ha - hb, axis=1).max()))
        edges.append(row)
    deltas = [e["max_delta"] for e in edges if "max_delta" in e]
    # Every edge has at least its two corners: fewer on a side means its vertices were not found.
    return {"shared_edges": len(edges),
            "count_mismatch": sum(e["counts"][0] != e["counts"][1] or min(e["counts"]) < 2 for e in edges),
            "max_delta": max(deltas) if deltas else 0.0, "edges": edges}
