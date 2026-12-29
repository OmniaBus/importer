"""One constrained ground surface per tile (ADR 0018 stage 2 pilot): the part `ground.bin` and a
reference mesher for it.

The importer decides the ground of a tile as a planar ARRANGEMENT of faces in the tile frame:
every point of the tile quad lies in exactly one face, and every face has a class.

- Decided classes (`road`, `sidewalk`, `path`) carry an explicit height on every ring vertex,
  taken from the stage-1 surfaces (the topmost road/sidewalk/path triangle there). Inside such a
  face the mesher interpolates linearly over a constrained Delaunay triangulation of its rings
  (no extra points), which reproduces the ribbons and junction planes.
- Terrain classes (`ground`, the hard-ground classes of `surface.bin`, `rail` beds and `water`
  beds) follow the heightfield: the mesher adds the heightfield samples (every `step`-th sample)
  inside them. Their ring vertices shared with a decided face are pinned to that face's height
  (so the ground meets the road edge exactly); the others carry HEIGHTFIELD.
- `hole` faces (tunnel portals) are not meshed.

Two faces that meet with different heights at a shared vertex (a kerb between road and
sidewalk) get a vertical wall along the shared edge. Faces never cross a chunk line (multiples
of CHUNK in the tile frame), so the game can mesh chunk by chunk.

Only layer-0 ground enters: bridge decks and tunnel tubes stay with STRUCTURES.

`mesh` is the reference for the game's C++ mesher. GEOS's constrained Delaunay triangulation
takes no extra points, so it nodes every face outline together with the heightfield grid lines
(one snap-rounded union on the millimetre lattice), triangulates the terrain pieces cell by
cell and the decided faces (merged back from their pieces) by their rings. The game is free to
use a CDT with the samples as points (ADR 0018 names artem-ogre/CDT) as long as it honours the
same constraints and heights. Format and rules: docs/ground.md.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon

PART_VERSION = 1
MAGIC = b"OBGD"
QUANT = 1e-3  # m: vertex coordinates and heights are integer millimetres
HEIGHTFIELD = -(2 ** 31)  # height sentinel: this vertex follows the heightfield
CHUNK = 256.0  # m, faces are split at multiples of this in the tile frame
CLASSES = ("ground", "road", "sidewalk", "path", "paved", "paving", "gravel", "sand", "rail", "water", "hole")
DECIDED = frozenset({"road", "sidewalk", "path"})
# Who wins where footprints overlap; area classes (surface.bin's) follow in their paint order.
# Decided (layer-0) faces beat holes: a road entering a tunnel is not layer-0 ground there, so a
# decided face over a portal or culvert hole lies above it (a headwall beside the road).
PRIORITY = ("road", "sidewalk", "path", "hole", "rail", "water")
ENCODING = "ground-v1"
MAX_RAW_SIZE = 64 * 1024 * 1024
WALL = len(CLASSES)  # class index of the vertical walls in a mesh (not a face class)
EPS_Y = 1e-3  # m, heights closer than this meet without a wall
# Outline simplification: decided outlines keep their shape to 2 cm and a vertex at least every
# 5 m (their heights are linear in between); terrain area outlines only change the material.
SIMPLIFY_DECIDED = 0.02  # m
MAX_EDGE_DECIDED = 5.0  # m
SIMPLIFY_AREA = 0.25  # m
# Hairline gaps inside a decided footprint are rounding or ribbons that just miss each other,
# never ground: narrower than SLIT and longer than SLIT_LENGTH they are closed.
SLIT = 0.06  # m
SLIT_LENGTH = 0.1  # m
SLIT_BORDER = 0.9  # of its outline: a hairline face with this much on one decided class lies inside it
BOUNDARY_TOL = 3.0  # mm: snap rounding moves points on the quad or a hole ring by up to ~1.4 mm


@dataclass
class Face:
    cls: int  # index into CLASSES
    rings: list[np.ndarray]  # vertex indices; outer ring first (positive shoelace area in x, z = clockwise
    #                          seen from +y, since z points south), then holes (negative area)
    heights: list[np.ndarray]  # int64 mm per ring vertex, or HEIGHTFIELD


@dataclass
class GroundPart:
    """The decided arrangement of one tile (what `ground.bin` carries)."""

    xz: np.ndarray  # (n, 2) int64 mm, tile frame
    faces: list[Face] = field(default_factory=list)

    def encode(self) -> bytes:
        out = [MAGIC, struct.pack("<III", PART_VERSION, len(self.xz), len(self.faces)),
               np.asarray(self.xz, "<i4").tobytes()]
        for f in self.faces:
            out.append(struct.pack("<BBH", f.cls, 0, len(f.rings)))
            out.append(np.array([len(r) for r in f.rings], "<u4").tobytes())
            for r, h in zip(f.rings, f.heights):
                out.append(np.asarray(r, "<u4").tobytes())
                out.append(np.asarray(h, "<i4").tobytes())
        return b"".join(out)

    @staticmethod
    def decode(blob: bytes) -> GroundPart:
        if len(blob) < 16:
            raise ValueError("truncated ground part")
        if blob[:4] != MAGIC:
            raise ValueError("not a ground part")
        version, nv, nf = struct.unpack_from("<III", blob, 4)
        if version != PART_VERSION:
            raise ValueError(f"ground part version {version} is not supported")
        off = 16

        def need(n: int) -> None:  # every count is checked against the bytes left before use
            if off + n > len(blob):
                raise ValueError("truncated ground part")

        need(8 * nv)
        xz = np.frombuffer(blob, "<i4", 2 * nv, off).reshape(-1, 2).astype(np.int64)
        off += 8 * nv
        faces = []
        for _ in range(nf):
            need(4)
            cls, _, nr = struct.unpack_from("<BBH", blob, off)
            off += 4
            if cls >= len(CLASSES) or nr == 0:
                raise ValueError(f"bad ground face (class {cls}, {nr} rings)")
            need(4 * nr)
            sizes = np.frombuffer(blob, "<u4", nr, off)
            off += 4 * nr
            rings, heights = [], []
            for n in sizes.tolist():
                need(8 * n)
                r = np.frombuffer(blob, "<u4", n, off).astype(np.int64)
                if n < 3 or r.max() >= nv:
                    raise ValueError("bad ground ring (fewer than 3 vertices or an index out of range)")
                rings.append(r)
                off += 4 * n
                heights.append(np.frombuffer(blob, "<i4", n, off).astype(np.int64))
                off += 4 * n
            if CLASSES[cls] in DECIDED and any(np.any(h == HEIGHTFIELD) for h in heights):
                raise ValueError(f"ground face of class {CLASSES[cls]} with a heightfield height")
            faces.append(Face(cls, rings, heights))
        if off != len(blob):
            raise ValueError("trailing bytes after the ground part")
        return GroundPart(xz, faces)

    def polygon(self, f: Face) -> Polygon:
        c = self.xz * QUANT
        return Polygon(c[f.rings[0]], [c[r] for r in f.rings[1:]])


# --- the decided surfaces --------------------------------------------------------------------


class Soup:
    """Triangles (tile frame) of one decided class; height = the topmost triangle at a point."""

    def __init__(self, verts: np.ndarray, faces: np.ndarray):
        tri = np.asarray(verts, float)[np.asarray(faces, np.int64).reshape(-1, 3)]
        e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        area = e1[:, 0] * e2[:, 2] - e1[:, 2] * e2[:, 0]
        self.tri = tri[np.abs(area) > 1e-6]  # vertical faces (kerbs) and slivers carry no surface
        self.polys = shapely.polygons(self.tri[:, :, [0, 2]])
        self.tree = shapely.STRtree(self.polys)

    def footprint(self, grid_size: float = QUANT):
        """The union of the triangles on the `grid_size` lattice."""
        if not len(self.polys):
            return Polygon()
        # Every triangle is rounded on its own first: the union of unrounded ones may round the
        # two sides of a shared edge apart where another vertex lies on it, which leaves a slit.
        return shapely.union_all(shapely.set_precision(self.polys, grid_size), grid_size=grid_size)

    def heights(self, pts: np.ndarray, nearest: bool = True) -> np.ndarray:
        """Topmost surface height at the (n, 2) points; a point just outside every triangle
        (rounding at the outline) takes the plane of the nearest one (`nearest`) or NaN."""
        pts = np.asarray(pts, float).reshape(-1, 2)
        out = np.full(len(pts), -np.inf)
        if not len(pts) or not len(self.tri):
            return np.full(len(pts), np.nan)
        geoms = shapely.points(pts)
        pi, ti = self.tree.query(geoms, predicate="intersects")
        np.maximum.at(out, pi, _plane_at(self.tri[ti], pts[pi]))
        miss = np.nonzero(~np.isfinite(out))[0]
        if not nearest:
            out[miss] = np.nan
        elif len(miss):
            mi, mt = self.tree.query_nearest(geoms[miss], all_matches=True)
            np.maximum.at(out, miss[mi], _plane_at(self.tri[mt], pts[miss[mi]]))
        return out


def slits(fp, width: float) -> np.ndarray:
    """The gaps in `fp` narrower than `width`: what a closing (buffer out and in again) fills.
    Computed at full precision: a union with `grid_size` leaves its grid on the geometry, and GEOS
    then buffers on that grid too, which can lose a hole of any size (a courtyard of 2021 m2).
    Only parts whose mean width is that of a slit count, whatever the closing does."""
    half = width / 2
    fp = shapely.set_precision(fp, 0)
    closed = shapely.buffer(shapely.buffer(fp, half, join_style="mitre"), -half, join_style="mitre")
    gaps = shapely.get_parts(shapely.difference(closed, fp))
    gaps = gaps[shapely.area(gaps) > QUANT**2 / 4]  # not the zero-width noise along straight edges
    return gaps[shapely.area(gaps) < 1.05 * width * shapely.length(gaps) / 2]


def _close_slits(fp, grid_size: float = QUANT):
    """The decided footprint `fp` with its gaps narrower than SLIT filled (rounding, ribbons of one
    class meeting a few millimetres apart). A slit in a road would be a sliver of terrain pinned to
    the kerb or wall beside it, i.e. a wall across the lane (docs/ground.md). Only the gaps are
    added; the outline elsewhere stays within a lattice step. The tip of an island counts as a gap
    where it is narrower than SLIT for more than SLIT_LENGTH (from about 30 degrees down: up to 17 cm at 20)."""
    gaps = slits(fp, SLIT)
    # The closing also fills the tips of sharp concave corners: those are no slits.
    gaps = gaps[shapely.length(gaps) / 2 > SLIT_LENGTH]
    if not len(gaps):
        return fp
    # A lattice step wider than the gap, so the union overlaps both its sides.
    return shapely.union_all([fp, *shapely.buffer(gaps, grid_size, join_style="mitre")], grid_size=grid_size)


def _plane_at(tri: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Height of each triangle's plane (k, 3, 3) at its point (k, 2) (barycentric, unclamped)."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    v0x, v0z = b[:, 0] - a[:, 0], b[:, 2] - a[:, 2]
    v1x, v1z = c[:, 0] - a[:, 0], c[:, 2] - a[:, 2]
    v2x, v2z = p[:, 0] - a[:, 0], p[:, 1] - a[:, 2]
    den = v0x * v1z - v1x * v0z
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)
    u = (v2x * v1z - v1x * v2z) / den
    v = (v0x * v2z - v2x * v0z) / den
    return a[:, 1] + u * (b[:, 1] - a[:, 1]) + v * (c[:, 1] - a[:, 1])


# --- the arrangement -------------------------------------------------------------------------

ON_BOUNDARY = 3  # mm: a ring vertex this close to a tile boundary lies on it
SNAP_BOUNDARY = 50  # mm: such a vertex moves onto the nearest boundary vertex within this


class TileBoundary:
    """A tile's outline decided together with its neighbours (stage 3, `ground_seams`): the ring
    of its only vertices on the tile edges (int mm, tile frame, in order) and their explicit
    heights (int mm): the terrain height and, per decided class touching the vertex, that
    class's height (HEIGHTFIELD where the class does not touch it). Every face takes the topmost
    decided height there, else the terrain height (`heights`)."""

    def __init__(self, ring: np.ndarray, terrain: np.ndarray, decided: dict[str, np.ndarray]):
        self.ring = np.asarray(ring, np.int64)
        self.terrain = np.asarray(terrain, np.int64)
        self.decided = {c: np.asarray(h, np.int64) for c, h in decided.items()}
        self.index = {k: i for i, k in enumerate(_pack(self.ring).tolist())}
        self.line = shapely.LinearRing(self.ring.astype(float))
        self.inner = shapely.buffer(Polygon(self.ring.astype(float)), -10.0 * ON_BOUNDARY)
        self.tree = shapely.STRtree(shapely.points(self.ring.astype(float)))
        self.stats = {"boundary_vertices": len(self.ring), "snapped": 0, "unmatched": 0, "inserted": 0}
        self.unmatched: list[list[int]] = []  # where (mm), for the build log
        top = np.full(len(self.ring), HEIGHTFIELD, np.int64)
        for h in self.decided.values():
            top = np.maximum(top, h)
        self.top = np.where(top != HEIGHTFIELD, top, self.terrain)

    def heights(self, name: str) -> np.ndarray:
        """The height every face carries at the boundary vertices (whatever its class `name`): one
        explicit height per vertex, the same for both tiles, so the faces along a tile edge meet
        the neighbour's whichever classes the two tiles put there."""
        return self.top

    def _on(self, q: np.ndarray) -> np.ndarray:
        on = ~shapely.contains_xy(self.inner, q[:, 0].astype(float), q[:, 1].astype(float))
        if on.any():
            on[on] = shapely.distance(self.line, shapely.points(q[on].astype(float))) <= ON_BOUNDARY
        return on

    def fit(self, q: np.ndarray) -> np.ndarray:
        """Ring `q` ((n, 2) int mm) with its vertices on the boundary moved onto the boundary's
        vertices (snap rounding may node an outline a millimetre off its decided crossing), and
        the boundary vertices it passes along the boundary inserted."""
        on = self._on(q)
        if not on.any():
            return q
        q = q.copy()
        keys = _pack(q).tolist()
        for j in np.nonzero(on)[0]:
            if keys[j] in self.index:
                continue
            i, d = self.tree.query_nearest(shapely.points(q[j].astype(float)), return_distance=True)
            if d[0] <= SNAP_BOUNDARY:
                q[j] = self.ring[i[0]]
                self.stats["snapped"] += 1
                continue
            mids = (q[j] + q[[(j - 1) % len(q), (j + 1) % len(q)]]) / 2
            if (shapely.distance(self.line, shapely.points(mids)) > ON_BOUNDARY).all():
                continue  # a vertex just inside, not on the tile edge (no edge of the ring runs along it)
            # On the tile edge with no decided point near (an outline running along the edge):
            # it must not stay a vertex the neighbour tile lacks.
            q[j] = self.ring[i[0]]
            self.stats["unmatched"] += 1
            if len(self.unmatched) < 4:
                self.unmatched.append([*q[j].tolist(), round(float(d[0]))])
        q = q[np.any(q != np.roll(q, 1, axis=0), axis=1)]
        if len(q) < 3:
            return q  # collapsed onto the boundary (the caller drops it)
        idx = np.array([self.index.get(k, -1) for k in _pack(q).tolist()])
        m = len(self.ring)
        out = []
        for j in range(len(q)):
            out.append(q[j:j + 1])
            ia, ib = idx[j], idx[(j + 1) % len(q)]
            if ia < 0 or ib < 0:
                continue
            fwd, bwd = (ib - ia) % m, (ia - ib) % m
            if min(fwd, bwd) < 2:
                continue
            mid = (q[j] + q[(j + 1) % len(q)]) / 2
            if shapely.distance(self.line, shapely.Point(mid)) > ON_BOUNDARY:
                continue  # a chord between two boundary vertices, not along the boundary
            # The way round whose vertices lie on this edge (not the fewer: an edge along one
            # tile edge may skip more than half of the ring's vertices).
            seg = LineString([q[j].astype(float), q[(j + 1) % len(q)].astype(float)])
            between = (ia + np.arange(1, fwd)) % m
            if shapely.distance(seg, shapely.Point(self.ring[between[len(between) // 2]].astype(float))) > ON_BOUNDARY:
                between = (ia - np.arange(1, bwd)) % m
            out.append(self.ring[between])
            self.stats["inserted"] += len(between)
        return np.vstack(out)




def _axis_lines(lo: float, hi: float, step: float) -> np.ndarray:
    k0, k1 = math.floor(lo / step) + 1, math.ceil(hi / step) - 1
    return np.arange(k0, k1 + 1) * step


def ranked_outlines(soups: dict[str, Soup], areas: list[tuple[str, Polygon]],
                    holes: list[Polygon]) -> list[tuple[str, object]]:
    """The outlines of `build` in priority order (class, geometry; tile frame, not clipped to the
    quad): the decided footprints (simplified, re-split), holes, rail, water, then the surface
    areas (the last painted first)."""
    simple = [(c, shapely.simplify(p, SIMPLIFY_AREA)) for c, p in areas]
    ranked: list[tuple[str, object]] = []
    for cls in PRIORITY:
        if cls == "hole":
            ranked.append(("hole", shapely.union_all(holes, grid_size=QUANT) if holes else Polygon()))
        elif cls in DECIDED:
            if cls in soups:
                fp = _close_slits(shapely.simplify(soups[cls].footprint(), SIMPLIFY_DECIDED))
                ranked.append((cls, shapely.segmentize(fp, MAX_EDGE_DECIDED)))
        else:
            ranked += [(c, p) for c, p in simple if c == cls]
    ranked += list(reversed([(c, p) for c, p in simple if c not in PRIORITY]))
    return ranked


def build(quad: np.ndarray, soups: dict[str, Soup], areas: list[tuple[str, Polygon]],
          holes: list[Polygon], chunk: float = CHUNK, boundary: TileBoundary | None = None,
          ranked: list[tuple[str, object]] | None = None) -> GroundPart:
    """The arrangement of the tile `quad` ((4, 2) corners, tile frame) from the decided `soups`
    (class -> Soup), the terrain `areas` ((class, polygon); later ones win among themselves) and
    the `holes`.

    All outlines are noded together once (snap-rounded to the millimetre lattice), the faces
    between them take the class of the highest-priority outline around them, and neighbouring
    faces of one class (within one chunk) are merged again.

    `boundary` (stage 3, ground_seams): the tile's outline as decided with its neighbours; it
    replaces the quad, its vertices are the only ones on it and carry its explicit heights.
    `ranked`: ranked_outlines(soups, areas, holes) if already computed."""
    quad_poly = shapely.set_precision(Polygon(quad if boundary is None else boundary.ring * QUANT), QUANT)
    if ranked is None:
        ranked = ranked_outlines(soups, areas, holes)
    polys, rank = [], []
    for k, (cls, geom) in enumerate(ranked):
        for p in shapely.get_parts(shapely.intersection(geom, quad_poly, grid_size=QUANT)):
            if shapely.get_type_id(p) == 3 and p.area > 1e-6:
                polys.append(p)
                rank.append((k, CLASSES.index(cls)))
    x0, z0, x1, z1 = quad_poly.bounds
    lines = [quad_poly.exterior] + [g for p in polys for g in [p.exterior, *p.interiors]]
    lines += [LineString([(x, z0 - 1), (x, z1 + 1)]) for x in _axis_lines(x0, x1, chunk)]
    lines += [LineString([(x0 - 1, z), (x1 + 1, z)]) for z in _axis_lines(z0, z1, chunk)]
    noded = shapely.union_all(lines, grid_size=QUANT)  # nodes every crossing, snap-rounded
    faces = shapely.get_parts(shapely.polygonize(shapely.get_parts(noded)))
    rep = shapely.point_on_surface(faces)
    faces, rep = faces[shapely.within(rep, quad_poly)], rep[shapely.within(rep, quad_poly)]
    best = np.full(len(faces), len(ranked))
    cls_of = np.zeros(len(faces), np.int64)  # ground unless an outline holds the face
    if polys:
        fi, pi = shapely.STRtree(polys).query(rep, predicate="within")
        for f, p in zip(fi, pi):
            if rank[p][0] < best[f]:
                best[f] = rank[p][0]
                cls_of[f] = rank[p][1]
    _absorb_slits(faces, cls_of)
    # Merge the faces of one class within one chunk (outlines of lower-ranked areas inside a
    # road, for example, need not split it). Coverage union keeps every shared vertex.
    cx = np.floor(shapely.get_x(rep) / chunk).astype(np.int64)
    cz = np.floor(shapely.get_y(rep) / chunk).astype(np.int64)
    merged, merged_cls = [], []
    for key in sorted(set(zip(cls_of.tolist(), cx.tolist(), cz.tolist()))):
        sel = (cls_of == key[0]) & (cx == key[1]) & (cz == key[2])
        u = shapely.coverage_union_all(faces[sel]) if sel.sum() > 1 else faces[sel][0]
        for p in shapely.get_parts(u):
            if shapely.get_type_id(p) == 3:
                merged.append(p)
                merged_cls.append(key[0])
    return _quantise(merged, np.array(merged_cls, np.int64), soups, boundary)


def _absorb_slits(faces: np.ndarray, cls_of: np.ndarray) -> None:
    """Give hairline faces (SLIT, SLIT_LENGTH) that lie inside a road, sidewalk or path its class
    (`cls_of`, in place). The outlines have their slits closed, but every later snap-rounding
    (that closing's own, the noding) can open one again; the faces here are final, so none is left."""
    decided = np.isin(cls_of, [CLASSES.index(c) for c in DECIDED])
    half = shapely.length(faces) / 2
    thin = np.nonzero((half > SLIT_LENGTH) & (shapely.area(faces) < SLIT * half))[0]
    if not len(thin) or not decided.any():
        return
    ti, fi = shapely.STRtree(faces).query(faces[thin], predicate="touches")
    # The slits of one road may lie side by side: only the faces that are no slits decide.
    use = decided[fi] & ~np.isin(fi, thin) & (cls_of[thin[ti]] != cls_of[fi])
    ti, fi = ti[use], fi[use]
    shared = shapely.length(shapely.intersection(shapely.boundary(faces[thin[ti]]), shapely.boundary(faces[fi])))
    border = np.zeros((len(thin), len(CLASSES)))
    np.add.at(border, (ti, cls_of[fi]), shared)
    best = border.argmax(axis=1)
    inside = border.max(axis=1) > SLIT_BORDER * 2 * half[thin]
    cls_of[thin[inside]] = best[inside]


def _quantise(faces, cls_of: np.ndarray, soups: dict[str, Soup], boundary: TileBoundary | None = None) -> GroundPart:
    """Faces with integer-mm vertices in canonical order, and their heights (on the `boundary`,
    its explicit ones)."""
    rings_xy: list[tuple[int, list[np.ndarray]]] = []
    for poly, c in zip(faces, cls_of):
        rs = []
        for k, ring in enumerate([poly.exterior, *poly.interiors]):
            q = np.round(np.asarray(ring.coords)[:-1] / QUANT).astype(np.int64)
            q = q[np.any(q != np.roll(q, 1, axis=0), axis=1)]  # points merged by the rounding
            if boundary is not None and len(q) >= 3:
                q = boundary.fit(q)
            if len(q) < 3:
                if k == 0:
                    break
                continue
            area = _ring_area(q)
            if area == 0:
                if k == 0:
                    break
                continue
            if (area > 0) != (k == 0):
                q = q[::-1]
            rs.append(q)
        else:
            rings_xy.append((int(c), rs))
    if boundary is not None:
        rings_xy = _drop_spikes(rings_xy, boundary)
    along = None
    if boundary is not None:  # the edges along the tile edge: consecutive points of its ring
        r = [tuple(v) for v in boundary.ring.tolist()]
        along = {frozenset((r[k], r[(k + 1) % len(r)])) for k in range(len(r))}
    rings_xy = _untwist(rings_xy, boundary.stats if boundary is not None else None, along)
    allq = np.vstack([q for _, rs in rings_xy for q in rs]) if rings_xy else np.zeros((0, 2), np.int64)
    xz, inverse = np.unique(allq, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    # Heights: decided classes from their surfaces, terrain classes pinned where they touch one.
    pos = 0
    face_rings: list[tuple[int, list[np.ndarray]]] = []
    for c, rs in rings_xy:
        idx = []
        for q in rs:
            idx.append(inverse[pos:pos + len(q)])
            pos += len(q)
        face_rings.append((c, idx))
    decided_h: dict[str, np.ndarray] = {}
    pinned = np.full(len(xz), -np.inf)
    for name in DECIDED:
        users = sorted({int(v) for c, idx in face_rings if CLASSES[c] == name for r in idx for v in r})
        if not users or name not in soups:
            continue
        h = np.full(len(xz), np.nan)
        h[users] = soups[name].heights(xz[users] * QUANT)
        decided_h[name] = h
        np.fmax.at(pinned, users, h[users])
    on_b = np.full(len(xz), -1)
    if boundary is not None:
        on_b = np.array([boundary.index.get(k, -1) for k in _pack(xz).tolist()], np.int64)
        boundary.stats["missing"] = len(boundary.ring) - int((on_b >= 0).sum())
    b_heights = {}
    out = []
    for c, idx in face_rings:
        name = CLASSES[c]
        rings, heights = [], []
        for r in idx:
            k = int(np.argmin(r))  # canonical start: the smallest vertex index
            r = np.roll(r, -k)
            if name in decided_h:
                hm = np.round(decided_h[name][r] / QUANT).astype(np.int64)
            else:
                p = pinned[r]
                hm = np.where(np.isfinite(p), np.round(np.where(np.isfinite(p), p, 0.0) / QUANT), HEIGHTFIELD)
                hm = hm.astype(np.int64)
            b = on_b[r]
            if (b >= 0).any():  # the explicit heights decided with the neighbour tiles
                if name not in b_heights:
                    b_heights[name] = boundary.heights(name)
                hm = np.where(b >= 0, b_heights[name][np.maximum(b, 0)], hm)
            rings.append(r)
            heights.append(hm)
        hole_order = sorted(range(1, len(rings)), key=lambda i: int(rings[i][0]))
        rings = [rings[0]] + [rings[i] for i in hole_order]
        heights = [heights[0]] + [heights[i] for i in hole_order]
        out.append(Face(c, rings, heights))
    out.sort(key=lambda f: (int(f.rings[0][0]), f.cls))
    return GroundPart(xz, out)


def _drop_spikes(rings_xy: list, boundary: TileBoundary) -> list:
    """Zero-width spikes (a, b, a) that snapping onto the tile edge leaves where two crossings of a
    thin sliver merged into one edge point: the tip b goes when no other ring uses it (the sliver
    collapsed with it), so the face is valid again. Rings left with fewer than 3 vertices go."""
    uses: dict[int, int] = {}
    for _, rs in rings_xy:
        for q in rs:
            for k in set(_pack(q).tolist()):
                uses[k] = uses.get(k, 0) + 1
    out = []
    for c, rs in rings_xy:
        kept = []
        for k, q in enumerate(rs):
            q = [tuple(v) for v in q.tolist()]
            changed = True
            while changed and len(q) >= 3:
                changed = False
                for j in range(len(q)):
                    a, b, n = q[j - 1], q[j], q[(j + 1) % len(q)]
                    if a == n and uses[int(_pack(np.array(b)))] == 1:
                        del q[j]  # the tip, then the repeated base
                        del q[j % len(q)]
                        boundary.stats["spikes"] = boundary.stats.get("spikes", 0) + 1
                        changed = True
                        break
            if len(q) >= 3:
                kept.append(np.array(q, np.int64))
            elif k == 0:
                kept = []
                break
        if kept:
            out.append((c, kept))
    return out


SNAP_EDGE = 5  # mm: a ring vertex this close to an edge it crosses or touches is put into that edge


def _bad_pair(a0, a1, b0, b1) -> bool:
    """Whether segments a0-a1 and b0-b1 (int mm) are constraints the game's triangulation may not
    take together: they cross, overlap along a stretch, or one ends on the other's interior (a T:
    the game scales the millimetres to metres, which can put the point a hair off the edge, and
    its triangulation has no tolerance). Meeting at an end point both have is fine, and so is the
    same edge twice (a spur out and back)."""
    if {tuple(a0), tuple(a1)} == {tuple(b0), tuple(b1)}:
        return False
    la = shapely.LineString([a0, a1])
    lb = shapely.LineString([b0, b1])
    if not la.intersects(lb):
        return False
    x = la.intersection(lb)
    if shapely.get_type_id(x) != 0:
        return True  # a stretch in common (or more than one point)
    p = np.asarray(x.coords[0])
    return not (any(np.array_equal(p, e) for e in (a0, a1)) and any(np.array_equal(p, e) for e in (b0, b1)))


def _candidate_pairs(a: np.ndarray, b: np.ndarray, i: np.ndarray, j: np.ndarray) -> list[tuple[int, int]]:
    """Of the edge pairs (i, j), i < j, whose boxes meet (edges a[k]-b[k], int mm), those _bad_pair
    must look at: two edges sharing an end point and not collinear meet only there (most pairs:
    neighbours along a ring), the rest go on."""
    m = i < j
    i, j = i[m], j[m]
    share = (np.all(a[i] == a[j], axis=1) | np.all(a[i] == b[j], axis=1) |
             np.all(b[i] == a[j], axis=1) | np.all(b[i] == b[j], axis=1))
    di, dj = b[i] - a[i], b[j] - a[j]
    cross = di[:, 0] * dj[:, 1] - di[:, 1] * dj[:, 0]
    keep = ~share | (cross == 0)
    return sorted(zip(i[keep].tolist(), j[keep].tolist()))


def _face_edges(rings: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """(starts, ends) (n, 2) of every edge of a face's rings."""
    a = np.vstack(rings)
    b = np.vstack([np.roll(q, -1, axis=0) for q in rings])
    return a, b


def _face_bad_pair(rings: list[np.ndarray]) -> tuple[int, int] | None:
    """The first pair of edges (indices into _face_edges) of a face that _bad_pair rejects, None if
    there is none."""
    a, b = _face_edges(rings)
    if len(a) < 2:
        return None
    segs = shapely.linestrings(np.stack([a, b], axis=1).astype(float))
    i, j = shapely.STRtree(segs).query(segs, predicate="intersects")
    for u, v in _candidate_pairs(a, b, i, j):
        if _bad_pair(a[u], b[u], a[v], b[v]):
            return u, v
    return None


def _needs_check(rings: list[np.ndarray]) -> bool:
    """Whether a face may hold a pair _bad_pair rejects: a ring that is not simple, or rings that
    meet (the cheap test; most faces have neither)."""
    lr = [shapely.LinearRing(q.astype(float)) for q in rings if len(q) >= 3]
    if len(lr) != len(rings) or not all(shapely.is_simple(r) for r in lr):
        return True
    return any(lr[i].intersects(lr[j]) for i in range(len(lr)) for j in range(i + 1, len(lr)))


def _drop_spurs(q: np.ndarray) -> np.ndarray:
    """Ring `q` without spurs a, b, a (out to b and back along the same edge): an edge twice in one
    terrain face makes the game's mesher add its heightfield split points twice (it fails)."""
    q = [tuple(v) for v in q.tolist()]
    changed = True
    while changed and len(q) >= 3:
        changed = False
        for j in range(len(q)):
            if q[j - 1] == q[(j + 1) % len(q)]:
                del q[j]  # the tip, then the repeated base
                del q[j % len(q)]
                changed = True
                break
    return np.array(q, np.int64).reshape(-1, 2)


def _untwist(rings_xy: list, stats: dict | None = None, boundary: set[frozenset] | None = None) -> list:
    """Repair faces whose edges cross or touch where a vertex lies on, or a few millimetres on the
    wrong side of, an edge (a needle a fraction of a millimetre wide between two nearly collinear
    outlines, folded over itself once the snap rounding or the fit onto the tile edge moved its
    tip; a vertex of one ring on an edge of another): the vertex is put into that edge, in every
    ring that has the edge, so the faces on both sides keep sharing it (no edge with one face
    only, which the game's chunk outlines would trip over); a spur that leaves (out and back
    along one edge) is dropped, and every face changed is looked at again. Within SNAP_EDGE, and
    never into an edge along the tile edge decided with the neighbour (`boundary`: frozensets of
    two consecutive points of its ring, (x, z) mm tuples; the neighbour has no vertex there;
    `untwist_skipped`; a chord between two of its points inside the tile is repaired); what is
    left is for check_faces to report. Rings are oriented again afterwards (outer ring positive,
    holes negative) and rings left without area dropped. The game's mesher rejects a face with
    crossing or touching edges, and a ring with the wrong orientation, and with it the tile's
    whole ground part."""
    faces = [[np.asarray(q, np.int64) for q in rs] for _, rs in rings_xy]
    todo = [fi for fi, rs in enumerate(faces) if _needs_check(rs)]
    if not todo:
        return rings_xy
    where: dict[tuple, set[tuple[int, int]]] = {}  # undirected edge -> (face, ring) that have it

    def index(fi, ri):
        q = faces[fi][ri]
        for p, n in zip(q.tolist(), np.roll(q, -1, axis=0).tolist()):
            where.setdefault((min(tuple(p), tuple(n)), max(tuple(p), tuple(n))), set()).add((fi, ri))
    for fi, rs in enumerate(faces):
        for ri in range(len(rs)):
            index(fi, ri)
    changed = set()
    # A spur already in a terrain face (a sliver whose feet snapped onto one point): the game
    # splits its edge at the grid lines once per use and fails; dropped first (decided faces may
    # keep theirs, the game takes those).
    decided = {CLASSES.index(n) for n in DECIDED}
    for fi in todo:
        if rings_xy[fi][0] in decided:
            continue
        for ri, q in enumerate(faces[fi]):
            d = _drop_spurs(q)
            if len(d) != len(q):
                faces[fi][ri] = d
                index(fi, ri)
                changed.add(fi)
                if stats is not None:
                    stats["spurs"] = stats.get("spurs", 0) + 1
    queue = list(todo)
    budget = 4 * sum(len(q) for fi in todo for q in faces[fi]) + 100  # insertions in all (each adds a vertex)
    while queue and budget > 0:
        fi = queue.pop(0)
        pair = _face_bad_pair(faces[fi])
        if pair is None:
            continue
        a, b = _face_edges(faces[fi])
        best, skipped = None, False
        for e, o in (pair, pair[::-1]):  # a vertex of edge o onto edge e
            if boundary is not None and frozenset((tuple(a[e].tolist()), tuple(b[e].tolist()))) in boundary:
                skipped = True
                continue
            seg = shapely.LineString([a[e], b[e]])
            for p in (a[o], b[o]):
                if np.array_equal(p, a[e]) or np.array_equal(p, b[e]):
                    continue
                d = seg.distance(shapely.Point(p))
                if best is None or d < best[0]:
                    best = (d, a[e], b[e], p)
        if best is None or best[0] > SNAP_EDGE:
            if stats is not None and skipped:
                stats["untwist_skipped"] = stats.get("untwist_skipped", 0) + 1
            continue
        budget -= 1
        _, ea, eb, p = best
        key = (min(tuple(ea.tolist()), tuple(eb.tolist())), max(tuple(ea.tolist()), tuple(eb.tolist())))
        for gi, ri in sorted(where.pop(key, set())):  # into the edge (either way round) wherever it is
            r = faces[gi][ri]
            nxt = np.roll(r, -1, axis=0)
            hits = np.nonzero((np.all(r == ea, axis=1) & np.all(nxt == eb, axis=1)) |
                              (np.all(r == eb, axis=1) & np.all(nxt == ea, axis=1)))[0]
            for j in sorted(hits.tolist(), reverse=True):
                r = np.insert(r, j + 1, p, axis=0)
            faces[gi][ri] = _drop_spurs(r)
            index(gi, ri)
            changed.add(gi)
            if gi not in queue:
                queue.append(gi)  # the insertion may fold that face, too
        if stats is not None:
            stats["untwisted"] = stats.get("untwisted", 0) + 1
    out = []
    for fi, ((c, _), rs) in enumerate(zip(rings_xy, faces)):
        if fi in changed:
            kept = []
            for k, q in enumerate(rs):
                area = _ring_area(q) if len(q) >= 3 else 0
                if area == 0:
                    if k == 0:
                        break  # no area left: the face goes
                    continue
                kept.append(q if (area > 0) == (k == 0) else q[::-1])
            if not kept:
                continue
            rs = kept
        out.append((c, rs))
    return out


def check_faces(part: GroundPart, chunk: float = CHUNK) -> list[tuple[int, str, list[int]]]:
    """Faces the game cannot take: a ring with the wrong orientation or no area (its decoder refuses
    the part), or, for its constrained Delaunay triangulation without tolerance, two edges of the
    face's rings or of the outline of the face's chunk (what the coarse LOD meshes: edges with no
    other face of the chunk beside them) that cross, overlap or touch in a T (_bad_pair), or an edge
    twice in one terrain face with no decided face beside it (a spur: split twice at the grid lines).
    (face index, class, [x, z] mm where) per face; empty for a part the game takes whole."""
    xz = part.xz
    bad: dict[int, tuple[int, str, list[int]]] = {}
    c = xz.astype(float)  # mm (GroundPart.polygon would scale the whole array per face)
    polys = [Polygon(c[f.rings[0]], [c[r] for r in f.rings[1:]]) for f in part.faces]

    def report(fi, a0, a1, b0, b1):
        p = shapely.LineString([a0, a1]).intersection(shapely.LineString([b0, b1]))
        bad.setdefault(fi, (fi, CLASSES[part.faces[fi].cls],
                            [int(round(float(c))) for c in shapely.get_coordinates(p)[0]]))

    def crossings(edges):  # (face, a, b) vertex indices -> reported pairs
        if len(edges) < 2:
            return
        e = np.array([(a, b) for _, a, b in edges])
        ea, eb = xz[e[:, 0]], xz[e[:, 1]]
        lines = shapely.linestrings(np.stack([ea, eb], axis=1).astype(float))
        i, j = shapely.STRtree(lines).query(lines, predicate="intersects")
        for u, v in _candidate_pairs(ea, eb, i, j):
            if _bad_pair(ea[u], eb[u], ea[v], eb[v]):
                report(edges[u][0], ea[u], eb[u], ea[v], eb[v])
    uses: dict[tuple[int, int], list[int]] = {}
    for fi, f in enumerate(part.faces):
        edges = []
        for r in f.rings:
            for k in range(len(r)):
                a, b = int(r[k]), int(r[(k + 1) % len(r)])
                edges.append((fi, a, b))
                uses.setdefault((min(a, b), max(a, b)), []).append(fi)
        rings = [xz[r] for r in f.rings]
        for k, q in enumerate(rings):  # the game's decoder takes outer rings positive, holes negative
            area = _ring_area(q)
            if area == 0 or (area > 0) != (k == 0):
                bad.setdefault(fi, (fi, CLASSES[f.cls], [int(v) for v in q[0]]))
        if _needs_check(rings):
            crossings(edges)
    # An edge twice in one terrain face (a spur out and back): the game splits it at the
    # heightfield grid lines once per use, unless a decided face shares it, and fails on the
    # duplicate points.
    decided = {CLASSES.index(n) for n in DECIDED}
    hole_cls = CLASSES.index("hole")
    for (a, b), fs in uses.items():
        if any(part.faces[g].cls in decided for g in fs):
            continue
        for fi in set(fs):
            if fs.count(fi) > 1 and part.faces[fi].cls != hole_cls:
                bad.setdefault(fi, (fi, CLASSES[part.faces[fi].cls], [int(v) for v in xz[a]]))
    # The chunk outlines: edges of a chunk's faces with no face of the same chunk on the other
    # side (the tile edge, holes, chunk lines; and an edge one face lost, which must not cross).
    hole = CLASSES.index("hole")
    rep = shapely.point_on_surface(np.array(polys, dtype=object)) if polys else []
    key = [(int(np.floor(shapely.get_x(p) * QUANT / chunk)), int(np.floor(shapely.get_y(p) * QUANT / chunk)))
           for p in rep]
    outline: dict[tuple[int, int], list] = {}
    for (a, b), fs in uses.items():
        for fi in fs:
            if part.faces[fi].cls == hole:
                continue
            others = [g for g in fs if g != fi]
            if not others or any(part.faces[g].cls == hole or key[g] != key[fi] for g in others):
                outline.setdefault(key[fi], []).append((fi, a, b))
    for edges in outline.values():
        crossings(edges)
    return [bad[k] for k in sorted(bad)]


def _ring_area(q: np.ndarray) -> int:
    x, z = q[:, 0], q[:, 1]
    return int(np.sum(x * np.roll(z, -1) - np.roll(x, -1) * z))


# --- the reference mesher --------------------------------------------------------------------


@dataclass
class GroundMesh:
    verts: np.ndarray  # (n, 3) tile frame
    tris: np.ndarray  # (m, 3) facing +y (glTF winding, like tile_build's meshes); walls face the lower side
    cls: np.ndarray  # (m,) class index; WALL for the vertical walls
    stats: dict = field(default_factory=dict)


def _pack(q) -> np.ndarray:
    """One int64 key per integer-mm (x, z) point."""
    q = np.asarray(q, np.int64)
    return (q[..., 0] + 2 ** 30) * 2 ** 31 + (q[..., 1] + 2 ** 30)


def mesh(part: GroundPart, terrain: Callable[[np.ndarray, np.ndarray], np.ndarray], grid_x: np.ndarray,
         grid_z: np.ndarray) -> GroundMesh:
    """Triangulate the arrangement: terrain faces cut along the heightfield grid lines `grid_x` /
    `grid_z` (tile frame) with heights from `terrain(x, z)` except where the part pins them;
    decided faces by their rings alone (plus the points where grid lines meet their outline, so
    neighbours share every vertex). Vertical walls where neighbouring faces differ in height."""
    stats = {"pieces": 0, "grid_cells": 0, "repaired_t_junctions": 0, "unmatched_vertices": 0}
    if not part.faces:
        return GroundMesh(np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros(0, np.int64),
                          {**stats, "cracks": 0, "nonmanifold_edges": 0, "walls": 0})
    polys = np.array([part.polygon(f) for f in part.faces], dtype=object)
    cls = np.array([f.cls for f in part.faces], np.int64)
    decided = np.isin(cls, [CLASSES.index(c) for c in DECIDED])
    hole = cls == CLASSES.index("hole")
    # One noding of every face outline and the grid lines (the same snap rounding for all).
    c = part.xz * QUANT
    x0, z0 = c.min(axis=0)
    x1, z1 = c.max(axis=0)
    gx = np.asarray(grid_x, float)
    gz = np.asarray(grid_z, float)
    gx, gz = gx[(gx > x0) & (gx < x1)], gz[(gz > z0) & (gz < z1)]
    lines = [LineString(np.vstack([c[r], c[r[:1]]])) for f in part.faces for r in f.rings]
    lines += [LineString([(x, z0), (x, z1)]) for x in gx] + [LineString([(x0, z), (x1, z)]) for z in gz]
    noded = shapely.union_all(lines, grid_size=QUANT)
    pieces = shapely.get_parts(shapely.polygonize(shapely.get_parts(noded)))
    rep = shapely.point_on_surface(pieces)
    pi, fi = shapely.STRtree(polys).query(rep, predicate="within")
    parent = np.full(len(pieces), -1)
    parent[pi[::-1]] = fi[::-1]  # the first match wins (faces do not overlap)
    ok = (parent >= 0)
    ok[ok] &= ~hole[parent[ok]]
    pieces, parent = pieces[ok], parent[ok]
    stats["pieces"] = len(pieces)
    # Decided faces: their pieces merged again (the outline keeps the grid crossings).
    on_decided = decided[parent]
    cdt_polys, cdt_face = [], []
    for fidx in np.unique(parent[on_decided]):
        sel = parent == fidx
        u = shapely.coverage_union_all(pieces[sel]) if sel.sum() > 1 else pieces[sel][0]
        for p in shapely.get_parts(u):
            if shapely.get_type_id(p) == 3:
                cdt_polys.append(p)
                cdt_face.append(fidx)
    # Terrain pieces: whole grid cells as two triangles, the rest by CDT.
    tp, tf = pieces[~on_decided], parent[~on_decided]
    n_coords = shapely.get_num_coordinates(tp)
    b = shapely.bounds(tp)
    rect = (n_coords == 5) & np.isclose(shapely.area(tp), (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]), rtol=0, atol=1e-9)
    stats["grid_cells"] = int(rect.sum())
    cdt_polys += list(tp[~rect])
    cdt_face += list(tf[~rect])
    tris, faces_of = [], []
    if rect.any():
        q = np.round(shapely.get_coordinates(tp[rect]).reshape(-1, 5, 2)[:, :4] / QUANT).astype(np.int64)
        tris += [q[:, [0, 1, 2]], q[:, [0, 2, 3]]]
        faces_of += [tf[rect], tf[rect]]
    if cdt_polys:
        coll = shapely.constrained_delaunay_triangles(np.array(cdt_polys, dtype=object))
        parts, idx = shapely.get_parts(coll, return_index=True)
        if len(parts):
            tris.append(np.round(shapely.get_coordinates(parts).reshape(-1, 4, 2)[:, :3] / QUANT).astype(np.int64))
            faces_of.append(np.asarray(cdt_face)[idx])
    t = np.vstack(tris) if tris else np.zeros((0, 3, 2), np.int64)
    f = np.concatenate(faces_of) if faces_of else np.zeros(0, np.int64)
    area = (t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (t[:, 2, 0] - t[:, 0, 0]) * (t[:, 1, 1] - t[:, 0, 1])
    t, f, area = t[area != 0], f[area != 0], area[area != 0]
    t[area > 0] = t[area > 0][:, [0, 2, 1]]  # negative x/z area = facing +y (like tile_build's meshes)
    h = _heights(part, t, f, decided, terrain, stats)
    return _assemble(t, h, cls[f], part, stats)


def _heights(part: GroundPart, t: np.ndarray, f: np.ndarray, decided: np.ndarray, terrain, stats: dict) -> np.ndarray:
    """Height of every triangle corner: the face's own ring height; else linear along the face
    edge it lies on, if that edge belongs to a decided face or is a tile edge (an edge of one
    face) with explicit heights at both ends (a terrain edge elsewhere, e.g. a chunk line between
    two roads, follows the terrain even with pinned ends); else the heightfield."""
    ring: dict[tuple[int, int], float] = {}
    ea, eb, eha, ehb, ef = [], [], [], [], []
    decided_edges = set()
    uses: dict[tuple[int, int], int] = {}
    explicit = set()
    for k, face in enumerate(part.faces):
        for r, hh in zip(face.rings, face.heights):
            pa, pb = _pack(part.xz[r]), _pack(part.xz[np.roll(r, -1)])
            pairs = list(zip(np.minimum(pa, pb).tolist(), np.maximum(pa, pb).tolist()))
            for e in pairs:
                uses[e] = uses.get(e, 0) + 1
            if decided[k]:
                decided_edges.update(pairs)
            ends = (hh != HEIGHTFIELD) & (np.roll(hh, -1) != HEIGHTFIELD)
            explicit.update(e for e, ok in zip(pairs, ends.tolist()) if ok)
    # Game rule (stage 3): a tile edge (an edge of one face) with explicit heights at both ends is
    # linear between them, not split at the grid lines, so neighbour tiles meet exactly.
    decided_edges.update(e for e in explicit if uses[e] == 1)
    for k, face in enumerate(part.faces):
        for r, hh in zip(face.rings, face.heights):
            hm = np.where(hh == HEIGHTFIELD, np.nan, hh * QUANT)
            for key, v in zip(_pack(part.xz[r]).tolist(), hm.tolist()):
                ring[(k, key)] = v
            ea.append(part.xz[r])
            eb.append(part.xz[np.roll(r, -1)])
            eha.append(hm)
            ehb.append(np.roll(hm, -1))
            ef.append(np.full(len(r), k))
    keys = _pack(t).ravel()
    ff = np.repeat(f, 3)
    # Look up each distinct (face, point) once.
    pairs = np.unique(np.column_stack([ff, keys]), axis=0, return_inverse=True)
    uniq, inverse = pairs[0], pairs[1].ravel()
    hu = np.full(len(uniq), np.nan)
    in_ring = np.zeros(len(uniq), bool)
    for i, (fk, key) in enumerate(uniq.tolist()):
        v = ring.get((fk, key))
        if v is not None:  # NaN = a ring vertex that follows the heightfield
            in_ring[i] = True
            hu[i] = v
    rest = np.nonzero(~in_ring)[0]
    if len(rest):
        ea_, eb_ = np.vstack(ea).astype(float), np.vstack(eb).astype(float)
        eha_, ehb_, ef_ = np.concatenate(eha), np.concatenate(ehb), np.concatenate(ef)
        tree = shapely.STRtree(shapely.linestrings(np.stack([ea_, eb_], axis=1)))
        pts = np.column_stack([(uniq[rest, 1] // 2 ** 31) - 2 ** 30, (uniq[rest, 1] % 2 ** 31) - 2 ** 30]).astype(float)
        qi, ei = tree.query(shapely.points(pts), predicate="dwithin", distance=1.0)
        same = ef_[ei] == uniq[rest[qi], 0]
        qi, ei = qi[same], ei[same]
        d = eb_[ei] - ea_[ei]
        tt = np.clip(np.einsum("ij,ij->i", pts[qi] - ea_[ei], d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-18), 0, 1)
        val = eha_[ei] + tt * (ehb_[ei] - eha_[ei])
        ka, kb = _pack(ea_[ei].astype(np.int64)), _pack(eb_[ei].astype(np.int64))
        linear = np.array([(min(x, y), max(x, y)) in decided_edges for x, y in zip(ka.tolist(), kb.tolist())], bool)
        val = np.where(linear, val, np.nan)  # NaN: the heightfield
        matched = np.zeros(len(rest), bool)
        order = np.argsort(qi, kind="stable")[::-1]  # the first edge found wins
        hu[rest[qi[order]]] = val[order]
        matched[qi] = True
        lost = rest[~matched & decided[uniq[rest, 0]]]
        stats["unmatched_vertices"] = int(len(lost))
    h = hu[inverse].reshape(-1, 3)
    need = np.isnan(h)
    if need.any():
        p = t[need] * QUANT
        h[need] = np.asarray(terrain(p[:, 0], p[:, 1]), float)
    return h


def _assemble(t: np.ndarray, h: np.ndarray, tcls: np.ndarray, part: GroundPart, stats: dict) -> GroundMesh:
    """Shared vertices, T-junction repair, vertical walls where neighbours differ in height, and
    the crack count (edges with one triangle that are not on the quad or a hole)."""
    boundary = _Boundary(part)
    t, h, tcls = _repair_t_junctions(t, h, tcls, boundary, stats)
    p = _pack(t)
    a, b = p, np.roll(p, -1, axis=1)
    ha, hb = h, np.roll(h, -1, axis=1)
    swap = a > b
    lo, hi = np.where(swap, b, a).ravel(), np.where(swap, a, b).ravel()
    hlo, hhi = np.where(swap, hb, ha).ravel(), np.where(swap, ha, hb).ravel()
    tri_of = np.repeat(np.arange(len(t)), 3)
    _, inverse, counts = np.unique(np.column_stack([lo, hi]), axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    order = np.argsort(inverse, kind="stable")
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    lonely = order[starts[counts == 1]]
    mids = (_unpack(lo[lonely]) + _unpack(hi[lonely])) / 2
    stats["cracks"] = int((~boundary.contains(mids)).sum()) if len(lonely) else 0
    stats["nonmanifold_edges"] = int((counts > 2).sum())
    two = starts[counts == 2]
    e0, e1 = order[two], order[two + 1]
    differ = (np.abs(hlo[e0] - hlo[e1]) > EPS_Y) | (np.abs(hhi[e0] - hhi[e1]) > EPS_Y)
    e0, e1 = e0[differ], e1[differ]
    stats["walls"] = int(len(e0))
    # Vertices: (x, z, y in mm) rows; the walls add their top and bottom corners.
    rows = np.column_stack([t.reshape(-1, 2), np.round(h.ravel() / QUANT).astype(np.int64)])
    wall_rows = []
    wall_faces = []
    if len(e0):
        la, lb = _unpack(lo[e0]), _unpack(hi[e0])
        top_a, bot_a = np.maximum(hlo[e0], hlo[e1]), np.minimum(hlo[e0], hlo[e1])
        top_b, bot_b = np.maximum(hhi[e0], hhi[e1]), np.minimum(hhi[e0], hhi[e1])
        low_tri = np.where(hlo[e0] + hhi[e0] < hlo[e1] + hhi[e1], tri_of[e0], tri_of[e1])
        cen = t[low_tri].mean(axis=1)
        d = (lb - la).astype(float)
        side = d[:, 0] * (cen[:, 1] - la[:, 1]) - d[:, 1] * (cen[:, 0] - la[:, 0])
        n = len(e0)
        corners = np.stack([np.column_stack([la, np.round(bot_a / QUANT)]), np.column_stack([lb, np.round(bot_b / QUANT)]),
                            np.column_stack([lb, np.round(top_b / QUANT)]), np.column_stack([la, np.round(top_a / QUANT)])],
                           axis=1).astype(np.int64)  # bottom a, bottom b, top b, top a
        # Seen from the low side the quad must run counter-clockwise.
        corners[side < 0] = corners[side < 0][:, [1, 0, 3, 2]]
        wall_rows.append(corners.reshape(-1, 3))
        base = len(rows) + np.arange(n)[:, None] * 4
        wall_faces = np.vstack([np.hstack([base, base + 1, base + 2]), np.hstack([base, base + 2, base + 3])])
    allrows = np.vstack([rows] + wall_rows)
    uniq, inv = np.unique(allrows, axis=0, return_inverse=True)
    inv = inv.ravel()
    faces = inv[np.arange(len(rows)).reshape(-1, 3)]
    fcls = tcls
    if len(e0):
        wf = inv[wall_faces]
        good = (wf[:, 0] != wf[:, 1]) & (wf[:, 1] != wf[:, 2]) & (wf[:, 0] != wf[:, 2])
        faces = np.vstack([faces, wf[good]])
        fcls = np.concatenate([tcls, np.full(int(good.sum()), WALL)])
    verts = np.column_stack([uniq[:, 0] * QUANT, uniq[:, 2] * QUANT, uniq[:, 1] * QUANT])
    return GroundMesh(verts, faces.astype(np.int64), fcls.astype(np.int64), stats)


def _unpack(k: np.ndarray) -> np.ndarray:
    k = np.asarray(k, np.int64)
    return np.column_stack([k // 2 ** 31 - 2 ** 30, k % 2 ** 31 - 2 ** 30])


class _Boundary:
    """Where an edge may have a triangle on one side only: on the tile's outline (the outer ring
    of the arrangement; stage-3 tile edges need not be straight) or on a hole's ring (within
    BOUNDARY_TOL; coordinates in mm)."""

    def __init__(self, part: GroundPart):
        lines = []
        if part.faces:
            polys = [Polygon(part.xz[f.rings[0]].astype(float), [part.xz[r].astype(float) for r in f.rings[1:]])
                     for f in part.faces]
            u = shapely.coverage_union_all(polys)
            lines += [p.exterior for p in shapely.get_parts(u) if shapely.get_type_id(p) == 3]
        for f in part.faces:
            if CLASSES[f.cls] == "hole":
                lines += [LineString(np.vstack([part.xz[r], part.xz[r[:1]]]).astype(float)) for r in f.rings]
        self.lines = shapely.union_all(lines) if lines else None

    def contains(self, mids: np.ndarray) -> np.ndarray:
        if self.lines is None or not len(mids):
            return np.zeros(len(mids), bool)
        return shapely.distance(self.lines, shapely.points(np.asarray(mids, float))) <= BOUNDARY_TOL


def _repair_t_junctions(t: np.ndarray, h: np.ndarray, c: np.ndarray, boundary: _Boundary, stats: dict):
    """Split triangles whose edge passes through another triangle's vertex (a T-junction left by
    rounding): the vertex gets this triangle's interpolated height."""
    p = _pack(t)
    a, b = p, np.roll(p, -1, axis=1)
    lo, hi = np.minimum(a, b).ravel(), np.maximum(a, b).ravel()
    _, inverse, counts = np.unique(np.column_stack([lo, hi]), axis=0, return_inverse=True, return_counts=True)
    lone = counts[inverse.ravel()] == 1
    if lone.any():
        mids = (_unpack(lo[lone]) + _unpack(hi[lone])) / 2
        idx = np.nonzero(lone)[0]
        lone[idx[boundary.contains(mids)]] = False
    if not lone.any():
        return t, h, c
    lone = lone.reshape(-1, 3)
    pts = np.unique(np.vstack([_unpack(lo.reshape(-1, 3)[lone]), _unpack(hi.reshape(-1, 3)[lone])]), axis=0)
    tree = shapely.STRtree(shapely.points(pts.astype(float)))
    keep = ~lone.any(axis=1)
    out_t, out_h, out_c = [t[keep]], [h[keep]], [c[keep]]
    for k in np.nonzero(~keep)[0]:
        for tt, hh in _split(t[k], h[k], tuple(lone[k]), pts, tree, stats, 0):
            out_t.append(tt[None])
            out_h.append(hh[None])
            out_c.append(c[k:k + 1])
    return np.vstack(out_t), np.vstack(out_h), np.concatenate(out_c)


def _split(t: np.ndarray, h: np.ndarray, check, pts: np.ndarray, tree, stats: dict, depth: int) -> list:
    """Split `t` at every lattice point in `pts` that lies on one of its edges flagged in `check`
    (the edges with one triangle; after a split, the parts of those edges)."""
    if depth > 16:
        return [(t, h)]
    for i in range(3):
        if not check[i]:
            continue
        a, b = t[i], t[(i + 1) % 3]
        d = (b - a).astype(float)
        dd = float(np.dot(d, d))
        if dd == 0:
            continue
        for q in pts[tree.query(LineString([a.astype(float), b.astype(float)]), predicate="dwithin", distance=0.75)]:
            s = float(np.dot(q - a, d) / dd)
            if 1e-9 < s < 1 - 1e-9 and abs(d[0] * (q[1] - a[1]) - d[1] * (q[0] - a[0])) <= 0.75 * math.sqrt(dd):
                j, k = (i + 1) % 3, (i + 2) % 3
                hq = h[i] + s * (h[j] - h[i])
                stats["repaired_t_junctions"] += 1
                # Halves (t[i], q, t[k]) and (q, t[j], t[k]): the split edge's parts stay checked,
                # the new inner edge q-t[k] is not, the other edges keep their flags.
                return (_split(np.array([t[i], q, t[k]]), np.array([h[i], hq, h[k]]), (True, False, check[k]), pts,
                               tree, stats, depth + 1) +
                        _split(np.array([q, t[j], t[k]]), np.array([hq, h[j], h[k]]), (True, check[j], False), pts,
                               tree, stats, depth + 1))
    return [(t, h)]
