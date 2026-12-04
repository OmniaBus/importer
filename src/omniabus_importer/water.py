"""Water: OSM water areas and waterways, the sea, their surface heights, terrain carving and the
per-tile `water.bin` part (tile format 0.8, contract "water"; spec: omniabus/docs/formats/tile-v0.md).

Everything is decided once for the whole region in the working frame (like the roads):
- Areas: natural=water, waterway=riverbank, landuse=reservoir/basin (multipolygons with their
  islands) and the sea (coastline water polygons, see `read_water_polygons`). Overlaps are
  removed (the sea first, then larger areas), so no two areas cover the same ground.
- Lines: waterway=river/stream/canal/ditch/drain in their OSM direction (= flow direction),
  without culverts and other underground parts. A line is split where it enters or leaves an
  area: the part inside only gives the area its flow direction (FLAG_IN_AREA), the part outside
  is drawn as a strip of its width.
- Surface heights come from the DEM. A bare-earth model shows a water body as its (flat)
  surface, so the samples are taken a few metres inside the shore and a low percentile wins.
  Standing water is level; rivers (areas that hold a river or canal, plus everything connected
  to them, e.g. harbour basins) and strips follow a profile along their centreline that never
  rises downstream. Each area vertex takes the level of the nearest shore point, so vertices
  shared by two tiles (or two touching areas) get the same height.
- The terrain is lowered below the surface inside areas and along strips (deeper away from the
  shore), the ground right outside the shore is kept above the surface, and strip banks are
  sloped so the carved channel has no walls.
- Per tile, areas are clipped to the tile's geodetic boundary (the same densified edge points
  for both neighbours, so surfaces meet exactly) and lines are cut where they cross it.
"""

from __future__ import annotations

import math
import re
import struct
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import osmium
import shapely
from scipy.ndimage import median_filter
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiPolygon, Point, Polygon

# Area kinds, line kinds, flags and OSM types as in contract "water".
LAKE, POND, RIVER, CANAL, SEA = range(5)
LINE_RIVER, LINE_STREAM, LINE_CANAL, LINE_DITCH = range(4)
FLAG_INTERMITTENT = 1
FLAG_IN_AREA = 2
OSM_NONE, OSM_WAY, OSM_RELATION = 0, 1, 2

MAGIC = b"OBWT"
VERSION = 1
ENCODING = "omniabus-water-v1"

POND_MAX_AREA = 5000.0  # m²: standing water smaller than 0.5 ha is a pond
LINE_WIDTH = {LINE_RIVER: 10.0, LINE_STREAM: 2.0, LINE_CANAL: 8.0, LINE_DITCH: 1.0}  # m, without a width tag
MIN_WIDTH, MAX_WIDTH = 0.3, 500.0  # m
AREA_MAX_DEPTH = {LAKE: 2.0, POND: 1.0, RIVER: 3.0, CANAL: 2.0, SEA: 5.0}  # m below the surface
LINE_MAX_DEPTH = {LINE_RIVER: 1.5, LINE_STREAM: 0.6, LINE_CANAL: 1.5, LINE_DITCH: 0.4}
SHORE_DEPTH = 0.3  # m: ground below the surface right at the shore
DEPTH_SLOPE = 0.1  # m deeper per metre away from the shore
SHORE_RISE = 0.05  # m: ground right outside the shore stays at least this far above the surface
SHORE_FALL = 0.5  # m per m: ... fading with this slope away from the shore
BANK_WIDTH = 3.0  # m: strip banks are sloped over this width beside the carved channel
BANK_SLOPE = 1.0  # m per m: steepest strip bank
LEVEL_INSET = (3.0, 1.0, 0.3)  # m: DEM samples this far inside the shore (the first that fits)
LEVEL_SAMPLE_STEP = 5.0  # m between level samples along the shore
LEVEL_PERCENTILE = 25.0
PROFILE_BIN = 20.0  # m of centreline per profile value
LINE_STEP = 2.0  # m: centreline sampling for profiles
SHORE_STEP = 1.0  # m: shore points for levels and distances
STRIP_STEP = 0.5  # m: strip centreline points for carving
OUT_STEP = 10.0  # m: longest segment of an output line (so linear interpolation follows the profile)
STRIP_SMOOTH = 9  # samples (x LINE_STEP) of the median filter along a strip before the profile is fitted
MAX_CUT = 2.0  # m: a strip's surface never lies further below the (smoothed) ground along it
EDGE_POINTS = 32  # points per tile edge of the clipping polygon
MIN_AREA = 0.5  # m²: smaller area pieces are dropped
MIN_LINE = 0.05  # m: shorter line pieces are dropped
MAX_VERTICES = 1_000_000  # per tile, area vertices and line points each (contract limit)
MAX_RINGS = 65535

BASIN_DRY = {"retention", "detention", "infiltration"}  # usually dry: no water
STANDING_AREA = {"pond": POND, "basin": POND, "wastewater": POND, "stream_pool": POND, "reflecting_pool": POND,
                 "river": RIVER, "canal": CANAL, "lock": CANAL}


@dataclass
class Area:
    osm_type: int
    osm_id: int
    kind: int
    flags: int
    poly: Polygon  # working frame (x, z)


@dataclass
class Line:
    osm_id: int
    kind: int
    flags: int
    width: float
    xz: np.ndarray  # (n, 2) working frame, in flow direction


@dataclass
class _Strips:
    """Strip centreline samples of one line kind for nearest-point queries."""

    tree: cKDTree
    level: np.ndarray  # surface (working y) per sample
    half: np.ndarray  # half width per sample
    depth: np.ndarray  # deepest bed below the surface per sample
    bounds: tuple  # x0, z0, x1, z1


@dataclass
class TileWater:
    """One tile's water.bin and its counts."""

    data: bytes
    areas: int
    lines: int


def _underground(tags) -> bool:
    return (tags.get("tunnel") not in (None, "no") or tags.get("covered") == "yes"
            or tags.get("location") in ("underground", "underwater"))


def _flags(tags) -> int:
    return FLAG_INTERMITTENT if tags.get("intermittent") == "yes" or tags.get("seasonal") == "yes" else 0


def area_kind(tags) -> int | None:
    """Contract area kind of an OSM area (None = no water). A small LAKE becomes POND later."""
    if _underground(tags) or tags.get("basin") in BASIN_DRY:
        return None
    if tags.get("natural") == "water":
        return STANDING_AREA.get(tags.get("water"), LAKE)
    if tags.get("waterway") == "riverbank":
        return RIVER
    landuse = tags.get("landuse")
    if landuse == "reservoir":
        return LAKE
    if landuse == "basin":
        return POND
    return None


def line_kind(tags) -> int | None:
    if _underground(tags):
        return None
    return {"river": LINE_RIVER, "stream": LINE_STREAM, "canal": LINE_CANAL, "ditch": LINE_DITCH,
            "drain": LINE_DITCH}.get(tags.get("waterway"))


def line_width(tags, kind: int) -> float:
    """Full width in metres: the OSM width tag ("3", "3 m", "3.5m") if usable, else the default."""
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(?:m)?\s*", tags.get("width") or "")
    w = float(m.group(1)) if m else 0.0
    if not w > 0.0:
        w = LINE_WIDTH[kind]
    return min(max(w, MIN_WIDTH), MAX_WIDTH)


def monotone_decreasing(y: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """Least-squares non-increasing fit (pool adjacent violators)."""
    y = np.asarray(y, float)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    blocks: list[list[float]] = []  # mean, weight, count
    for yi, wi in zip(y.tolist(), w.tolist()):
        blocks.append([yi, wi, 1])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            m2, w2, n2 = blocks.pop()
            m1, w1, n1 = blocks[-1]
            blocks[-1] = [(m1 * w1 + m2 * w2) / (w1 + w2), w1 + w2, n1 + n2]
    return np.concatenate([np.full(n, m) for m, _, n in blocks]) if blocks else np.zeros(0)


def _polygons(geom) -> list[Polygon]:
    """The polygons of any shapely geometry (collections from overlays included)."""
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return list(geom.geoms)
    if hasattr(geom, "geoms"):
        return [p for g in geom.geoms for p in _polygons(g)]
    return []


def _lines(geom) -> list[LineString]:
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, LineString):
        return [geom]
    if hasattr(geom, "geoms"):
        return [p for g in geom.geoms for p in _lines(g)]
    return []


def _densify(xz: np.ndarray, step: float) -> np.ndarray:
    if len(xz) < 2:
        return xz
    return np.asarray(shapely.segmentize(LineString(xz), step).coords)


def _chainage(xz: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xz, axis=0), axis=1))])


# --- input ----------------------------------------------------------------------------------


def read_osm(pbf: str, to_w: Callable, region_box: Polygon) -> tuple[list[Area], list[Line]]:
    """Water areas and waterway lines of an OSM extract in the working frame, clipped to the region."""

    def xz(coords):
        lo, la = np.array(coords, float).T
        x, z = to_w(lo, la)
        return np.column_stack([x, z])

    areas: list[Area] = []
    for a in osmium.FileProcessor(pbf).with_areas().with_filter(osmium.filter.EntityFilter(osmium.osm.AREA)):
        kind = area_kind(a.tags)
        if kind is None:
            continue
        polys = []
        for outer in a.outer_rings():
            coords = [(n.lon, n.lat) for n in outer if n.location.valid()]
            if len(coords) < 4:
                continue
            holes = [xz(h) for h in ([(n.lon, n.lat) for n in inner if n.location.valid()]
                                     for inner in a.inner_rings(outer)) if len(h) >= 4]
            polys += _polygons(Polygon(xz(coords), holes).buffer(0))
        whole = shapely.union_all(polys) if polys else None
        if whole is None or whole.is_empty or not whole.intersects(region_box):
            continue
        if kind == LAKE and whole.area < POND_MAX_AREA:
            kind = POND
        osm_type = OSM_WAY if a.from_way() else OSM_RELATION
        for p in _polygons(whole.intersection(region_box)):
            if p.area >= MIN_AREA:
                areas.append(Area(osm_type, a.orig_id(), kind, _flags(a.tags), p))

    lines: list[Line] = []
    for w in osmium.FileProcessor(pbf, osmium.osm.NODE | osmium.osm.WAY).with_locations():
        if not w.is_way():
            continue
        kind = line_kind(w.tags)
        if kind is None:
            continue
        coords = [(n.lon, n.lat) for n in w.nodes if n.location.valid()]
        if len(coords) < 2:
            continue
        p = xz(coords)
        keep = np.ones(len(p), bool)
        keep[1:] = np.any(np.diff(p, axis=0) != 0.0, axis=1)  # drop repeated points
        p = p[keep]
        if len(p) < 2:
            continue
        src = LineString(p)
        if not src.intersects(region_box):
            continue
        for piece in _lines(src.intersection(region_box)):
            q = np.asarray(_oriented(piece, src).coords)
            if piece.length < MIN_LINE:
                continue
            # A closed way (moat, ring canal) would project ambiguously onto itself: split it in two.
            halves = [q[:len(q) // 2 + 1], q[len(q) // 2:]] if np.array_equal(q[0], q[-1]) and len(q) > 3 else [q]
            lines += [Line(w.id, kind, _flags(w.tags), line_width(w.tags, kind), h) for h in halves]
    return areas, lines


def read_water_polygons(path: str, bbox: tuple[float, float, float, float]) -> list[Polygon]:
    """Polygons (lon/lat) of an ESRI shapefile of water polygons that meet `bbox` (west, south,
    east, north), e.g. the split WGS84 water polygons of osmdata.openstreetmap.de (ODbL).
    Only the .shp file is read; shapes outside the box are skipped via their record bounds."""
    w0, s0, e0, n0 = bbox
    prj = Path(path).with_suffix(".prj")
    if prj.exists() and not prj.read_text(errors="replace").lstrip().upper().startswith(("GEOGCS", "GEOGCRS")):
        raise ValueError(f"{path}: water polygons must be in WGS84 lon/lat (EPSG:4326), see {prj.name}")
    out: list[Polygon] = []
    file_size = Path(path).stat().st_size
    with open(path, "rb") as f:
        head = f.read(100)
        if len(head) < 100 or struct.unpack(">i", head[:4])[0] != 9994:
            raise ValueError(f"{path} is not an ESRI shapefile (.shp)")
        length = struct.unpack(">i", head[24:28])[0] * 2
        if not 100 <= length <= file_size:
            raise ValueError(f"{path}: bad file length in the header")
        shape_type = struct.unpack("<i", head[32:36])[0]
        if shape_type not in (5, 15, 25):
            raise ValueError(f"{path}: shape type {shape_type} is not a polygon type")
        xmin, ymin, xmax, ymax = struct.unpack("<4d", head[36:68])
        if xmin < -180.5 or xmax > 180.5 or ymin < -90.5 or ymax > 90.5:
            raise ValueError(f"{path}: coordinates are not lon/lat degrees")
        if xmax < w0 or xmin > e0 or ymax < s0 or ymin > n0:
            return out
        pos = 100
        while pos + 8 <= length:
            f.seek(pos)
            rec = f.read(8)
            if len(rec) < 8:
                break
            _, words = struct.unpack(">ii", rec)
            size = words * 2
            if size < 4 or pos + 8 + size > length:
                raise ValueError(f"{path}: bad record length at byte {pos}")
            pos += 8 + size
            body = f.read(min(size, 44))
            if len(body) < 4 or struct.unpack("<i", body[:4])[0] == 0:
                continue  # null shape
            if len(body) < 44:
                raise ValueError(f"{path}: truncated record")
            bx0, by0, bx1, by1 = struct.unpack("<4d", body[4:36])
            if bx1 < w0 or bx0 > e0 or by1 < s0 or by0 > n0:
                continue
            n_parts, n_points = struct.unpack("<2i", body[36:44])
            rest = f.read(size - 44)
            if n_parts < 1 or n_points < 3 or 44 + 4 * n_parts + 16 * n_points > size or len(rest) < 4 * n_parts + 16 * n_points:
                raise ValueError(f"{path}: bad polygon record")
            parts = list(struct.unpack(f"<{n_parts}i", rest[:4 * n_parts])) + [n_points]
            if parts[0] != 0 or any(a > b for a, b in zip(parts, parts[1:])):
                raise ValueError(f"{path}: bad polygon parts")
            pts = np.frombuffer(rest, "<f8", 2 * n_points, 4 * n_parts).reshape(-1, 2)
            if not np.isfinite(pts).all():
                raise ValueError(f"{path}: non-finite coordinates")
            out += _rings_to_polygons([pts[parts[k]:parts[k + 1]] for k in range(n_parts)])
    return out


def _rings_to_polygons(rings: list[np.ndarray]) -> list[Polygon]:
    """Shapefile rings -> polygons: clockwise rings are outer rings, counter-clockwise ones holes."""
    outers, holes = [], []
    for r in rings:
        if len(r) < 4:
            continue
        ring = shapely.LinearRing(r)
        (holes if ring.is_ccw else outers).append(r)
    polys = [[o, []] for o in outers]
    shells = [Polygon(o) for o in outers]
    for h in holes:
        for k, s in enumerate(shells):
            if s.contains(Point(h[0])) or s.intersects(Point(h[0])):
                polys[k][1].append(h)
                break
    return [p for o, hs in polys for p in _polygons(Polygon(o, hs).buffer(0))]


# --- the region-wide model ------------------------------------------------------------------


class Water:
    """Water of a region in the working frame: surfaces, carving and per-tile parts.

    `ground(x, z)` = DEM ground height (working-frame y), `sea_level(x, z)` = working-frame y of
    orthometric height 0 (the geoid); `region_box` = the region's working-frame box (areas are
    clipped to it, its edges are no shore)."""

    def __init__(self, areas: list[Area], lines: list[Line], ground: Callable, sea_level: Callable,
                 region_box: Polygon):
        # De-overlap: the sea first, then larger areas; ties by OSM id (deterministic).
        order = sorted(areas, key=lambda a: (a.kind != SEA, -round(a.poly.area, 3), a.osm_type, a.osm_id,
                                             a.poly.bounds))
        self.areas: list[Area] = []
        tree = shapely.STRtree([a.poly for a in order])
        for k, a in enumerate(order):
            earlier = [order[j].poly for j in sorted(tree.query(a.poly)) if j < k]  # bounding boxes meet
            rest = a.poly.difference(shapely.union_all(earlier)) if earlier else a.poly
            for p in _polygons(rest):
                if p.area >= MIN_AREA:
                    self.areas.append(Area(a.osm_type, a.osm_id, a.kind, a.flags, shapely.normalize(p)))
        self.union = shapely.union_all([a.poly for a in self.areas]) if self.areas else Polygon()
        shapely.prepare(self.union)
        self.lines = sorted(lines, key=lambda l: l.osm_id)
        self._line_levels(ground)
        self._area_levels(ground, sea_level, region_box)
        self._split_lines()

    # Strips: a profile per line from the DEM along it.
    def _line_levels(self, ground: Callable) -> None:
        self.dense: list[np.ndarray] = []
        self.chain: list[np.ndarray] = []
        self.level: list[np.ndarray] = []
        self.dense_box: list[tuple[np.ndarray, np.ndarray]] = []
        self.src = [LineString(ln.xz) for ln in self.lines]
        for ln in self.lines:
            d = _densify(ln.xz, LINE_STEP)
            g = ground(d[:, 0], d[:, 1])
            smooth = median_filter(g, size=min(STRIP_SMOOTH, len(g)), mode="nearest")
            lvl = np.maximum(monotone_decreasing(smooth), smooth - MAX_CUT)
            self.dense.append(d)
            self.dense_box.append((d.min(axis=0), d.max(axis=0)))
            self.chain.append(_chainage(d))
            self.level.append(lvl)

    def line_level(self, k: int, xz: np.ndarray) -> np.ndarray:
        """Strip surface (working y) of line k at points on it."""
        s = shapely.line_locate_point(self.src[k], shapely.points(xz))
        return np.interp(s, self.chain[k], self.level[k])

    def _along(self, k: int, piece: LineString, step: float) -> tuple[np.ndarray, np.ndarray]:
        """Points every `step` metres along `piece` (a part of line k, ends included) and their levels."""
        s0, s1 = shapely.line_locate_point(self.src[k], shapely.points(np.asarray(piece.coords)[[0, -1]]))
        if not s1 > s0:  # a self-touching line: step along the piece itself
            xz = np.asarray(shapely.segmentize(piece, step).coords)
            return xz, self.line_level(k, xz)
        s = np.append(np.arange(s0, s1, step), s1)
        d, c = self.dense[k], self.chain[k]
        return np.column_stack([np.interp(s, c, d[:, 0]), np.interp(s, c, d[:, 1])]), np.interp(s, c, self.level[k])

    # Areas: components of touching areas; rivers follow their centrelines, other water is level.
    def _area_levels(self, ground: Callable, sea_level: Callable, region_box: Polygon) -> None:
        self.shore = np.zeros((0, 2))
        self.shore_level = np.zeros(0)
        self.shore_depth = np.zeros(0)
        if not self.areas:
            self._shore_tree = None
            return
        box_edge = region_box.exterior
        shore, levels, depths = [], [], []
        for sea in (True, False):
            members = [a for a in self.areas if (a.kind == SEA) == sea]
            if not members:
                continue
            comps = _polygons(shapely.union_all([a.poly for a in members]))
            reps = shapely.STRtree([a.poly.representative_point() for a in members])
            for comp in sorted(comps, key=lambda c: c.bounds):
                kinds = {members[j].kind for j in reps.query(comp, predicate="intersects")}
                pts = np.asarray(shapely.segmentize(comp.boundary, SHORE_STEP).coords
                                 if isinstance(comp.boundary, LineString) else
                                 np.vstack([np.asarray(shapely.segmentize(g, SHORE_STEP).coords)
                                            for g in comp.boundary.geoms]))
                real = shapely.distance(box_edge, shapely.points(pts)) > 0.01
                if real.any():
                    pts = pts[real]
                if sea:
                    lv = np.asarray(sea_level(pts[:, 0], pts[:, 1]), float)
                else:
                    lv = self._component_level(comp, kinds, pts, ground)
                shore.append(pts)
                levels.append(lv)
                depths.append(np.full(len(pts), max(AREA_MAX_DEPTH[k] for k in kinds) if kinds else 1.0))
        self.shore = np.vstack(shore)
        self.shore_level = np.concatenate(levels)
        self.shore_depth = np.concatenate(depths)
        self._shore_tree = cKDTree(self.shore)

    def _component_level(self, comp: Polygon, kinds: set[int], shore_pts: np.ndarray, ground: Callable) -> np.ndarray:
        samples = None
        for inset in LEVEL_INSET:
            ring = comp.buffer(-inset).boundary
            if not ring.is_empty and ring.length > 0:
                samples = np.vstack([np.asarray(shapely.segmentize(g, LEVEL_SAMPLE_STEP).coords) for g in _lines(ring)])
                break
        if samples is None:
            rp = comp.representative_point()
            samples = np.array([[rp.x, rp.y]])
        # Centreline points inside the component (also level samples: the DEM shows the surface there).
        cl_pts, cl_line, cl_chain = [], [], []
        x0, z0, x1, z1 = comp.bounds
        for k, d in enumerate(self.dense):
            lo, hi = self.dense_box[k]
            if not kinds & {RIVER, CANAL} or lo[0] > x1 or hi[0] < x0 or lo[1] > z1 or hi[1] < z0:
                continue
            inside = shapely.contains_xy(comp, d[:, 0], d[:, 1])
            if inside.any():
                cl_pts.append(d[inside])
                cl_line.append(np.full(int(inside.sum()), k))
                cl_chain.append(self.chain[k][inside])
        if cl_pts:
            samples = np.vstack([samples, *cl_pts])
        ys = np.asarray(ground(samples[:, 0], samples[:, 1]), float)
        const = float(np.percentile(ys, LEVEL_PERCENTILE))
        if not cl_pts:
            return np.full(len(shore_pts), const)
        cp, cline, cchain = np.vstack(cl_pts), np.concatenate(cl_line), np.concatenate(cl_chain)
        tree = cKDTree(cp)
        _, near = tree.query(samples)
        cl_level = np.full(len(cp), const)
        for k in np.unique(cline):
            mine = cline == k
            s_mine = cline[near] == k
            if not s_mine.any():
                continue
            bins = np.floor(cchain[near[s_mine]] / PROFILE_BIN).astype(np.int64)
            ub, inv, cnt = np.unique(bins, return_inverse=True, return_counts=True)
            vals = np.array([np.percentile(ys[s_mine][inv == i], LEVEL_PERCENTILE) for i in range(len(ub))])
            prof = monotone_decreasing(vals, cnt)
            cl_level[mine] = np.interp(cchain[mine], (ub + 0.5) * PROFILE_BIN, prof)
        _, near = tree.query(shore_pts)
        return cl_level[near]

    def area_level(self, xz: np.ndarray) -> np.ndarray:
        """Surface (working y) of the area water at points: the level of the nearest shore point."""
        if self._shore_tree is None or len(xz) == 0:
            return np.zeros(len(xz))
        _, i = self._shore_tree.query(xz)
        return self.shore_level[i]

    # Lines inside areas only carry the flow; the rest are strips.
    def _split_lines(self) -> None:
        self.pieces: list[tuple[int, int, LineString]] = []  # line index, flags, piece (flow direction)
        area_tree = shapely.STRtree([a.poly for a in self.areas])
        for k, src in enumerate(self.src):
            near = [self.areas[j].poly for j in sorted(area_tree.query(src, predicate="intersects"))]
            if not near:
                parts = [(0, src)]
            else:  # only the areas the line meets, not the whole (possibly sea-sized) union
                local = shapely.union_all(near)
                parts = [(FLAG_IN_AREA, p) for p in _lines(src.intersection(local))] + \
                        [(0, p) for p in _lines(src.difference(local))]
            for flag, p in parts:
                if p.length >= MIN_LINE:
                    self.pieces.append((k, flag, _oriented(p, src)))
        self.pieces.sort(key=lambda kp: (kp[0], shapely.line_locate_point(self.src[kp[0]], Point(kp[2].coords[0]))))
        groups: dict[int, list] = {}  # line kind -> [points, levels, half widths, depths]
        strips = []
        for k, flag, p in self.pieces:
            if flag & FLAG_IN_AREA:
                continue
            ln = self.lines[k]
            d, lvl = self._along(k, p, STRIP_STEP)
            g = groups.setdefault(ln.kind, [[], [], [], []])
            g[0].append(d)
            g[1].append(lvl)
            g[2].append(np.full(len(d), ln.width / 2))
            g[3].append(np.full(len(d), LINE_MAX_DEPTH[ln.kind]))
            strips.append(p.buffer(ln.width / 2, cap_style="flat"))
        self.strip_polys = [s for s in strips if not s.is_empty]
        # One nearest-point search per line kind, so a narrow stream next to (or flowing into) a
        # wider strip cannot hide that strip's channel; the carving only lowers, so the deepest wins.
        self._strips: list[_Strips] = []
        for kind in sorted(groups):
            pts, lvl, half, depth = (np.concatenate(v) if k else np.vstack(v) for k, v in enumerate(groups[kind]))
            self._strips.append(_Strips(cKDTree(pts), lvl, half, depth, (*pts.min(axis=0), *pts.max(axis=0))))

    # --- outputs -------------------------------------------------------------------------------

    def cover_polygons(self) -> list[Polygon]:
        """Ground covered by water (areas and strips): ground-cover class "water", no trees."""
        return [a.poly for a in self.areas] + self.strip_polys

    def surface_at(self, xz) -> np.ndarray:
        """Water surface (working-frame y) at points (n, 2) of the working frame; NaN where there
        is no water. For other passes that meet the water (e.g. bridge piers)."""
        xz = np.asarray(xz, float).reshape(-1, 2)
        out = np.full(len(xz), np.nan)
        if self._shore_tree is not None and len(xz):
            inside = shapely.contains_xy(self.union, xz[:, 0], xz[:, 1])
            out[inside] = self.area_level(xz[inside])
        for g in self._strips if len(xz) else []:
            d, i = g.tree.query(xz, distance_upper_bound=float(g.half.max()))
            hit = np.isfinite(d)
            hit[hit] = d[hit] <= g.half[i[hit]]
            lvl = np.full(len(xz), np.inf)
            lvl[hit] = g.level[i[hit]]
            out = np.where(hit & ~(out <= lvl), lvl, out)  # no water yet (NaN) or a lower strip surface
        return out

    def carve(self, terrain, to_w: np.ndarray, from_w: np.ndarray) -> None:
        """Shape a tile heightfield (`terrain`: h, spacing, min_x, min_z in the tile frame; `to_w`/
        `from_w`: 4x4 tile <-> working frame) to the water: below the surface inside, at least at
        the surface right outside the shore, sloped strip banks."""
        if self._shore_tree is None and not self._strips:
            return
        h = terrain.h
        s = terrain.spacing
        rows, cols = h.shape
        gx, gz = np.meshgrid(terrain.min_x + np.arange(cols) * s, terrain.min_z + np.arange(rows) * s)
        p = np.stack([gx, h, gz], axis=-1).reshape(-1, 3) @ to_w[:3, :3].T + to_w[:3, 3]
        wx, wz = p[:, 0], p[:, 2]
        flat = h.reshape(-1)  # a view: edits go into the heightfield
        tile_box = (wx.min(), wz.min(), wx.max(), wz.max())

        def tile_y(x, lvl, z):  # working-frame surface points -> tile-frame heights
            return from_w[1, 0] * x + from_w[1, 1] * lvl + from_w[1, 2] * z + from_w[1, 3]

        def near(bounds, margin):
            x0, z0, x1, z1 = bounds
            if x0 - margin > tile_box[2] or x1 + margin < tile_box[0] or z0 - margin > tile_box[3] or z1 + margin < tile_box[1]:
                return np.zeros(0, np.int64)
            return np.nonzero((wx >= x0 - margin) & (wx <= x1 + margin) & (wz >= z0 - margin) & (wz <= z1 + margin))[0]

        if self._shore_tree is not None:
            reach = s + SHORE_RISE / SHORE_FALL
            idx = near(self.union.bounds, reach)
            if len(idx):
                inside = shapely.contains_xy(self.union, wx[idx], wz[idx])
                d = np.empty(len(idx))
                i = np.empty(len(idx), np.int64)
                d[inside], i[inside] = self._shore_tree.query(np.column_stack([wx[idx[inside]], wz[idx[inside]]]))
                d[~inside], i[~inside] = self._shore_tree.query(np.column_stack([wx[idx[~inside]], wz[idx[~inside]]]),
                                                                distance_upper_bound=reach)
                keep = np.isfinite(d)  # outside: only right at the shore
                idx, d, i, inside = idx[keep], d[keep], i[keep], inside[keep]
                lvl = tile_y(wx[idx], self.shore_level[i], wz[idx])
                # Outside: keep the ground right at the shore above the surface.
                out = ~inside
                flat[idx[out]] = np.maximum(flat[idx[out]], lvl[out] + SHORE_RISE - SHORE_FALL * d[out])
                deep = lvl[inside] - np.minimum(self.shore_depth[i[inside]], SHORE_DEPTH + DEPTH_SLOPE * d[inside])
                flat[idx[inside]] = np.minimum(flat[idx[inside]], deep)
        for g in self._strips:
            reach = float(g.half.max()) + s + BANK_WIDTH
            idx = near(g.bounds, reach)
            if len(idx):
                d, i = g.tree.query(np.column_stack([wx[idx], wz[idx]]), distance_upper_bound=reach)
                ok = np.isfinite(d)
                idx, d, i = idx[ok], d[ok], i[ok]
                lvl = tile_y(wx[idx], g.level[i], wz[idx])
                edge = g.half[i] + s  # the channel reaches one sample beyond the strip
                bed = lvl - np.minimum(g.depth[i], SHORE_DEPTH + DEPTH_SLOPE * np.maximum(g.half[i] - d, 0))
                bank = lvl + SHORE_RISE + BANK_SLOPE * (d - edge)
                wgt = np.clip(1.0 - (d - edge) / BANK_WIDTH, 0.0, 1.0)
                cur = flat[idx]
                new = np.where(d <= edge, np.minimum(cur, bed), cur - wgt * np.maximum(cur - bank, 0.0))
                flat[idx] = new.astype(h.dtype)

    def tile(self, cell: Polygon, from_w: np.ndarray) -> TileWater | None:
        """The water of one tile (`cell` = its working-frame boundary, `from_w` = working -> tile
        frame), or None if it has none."""
        def move(xz, y):
            q = np.column_stack([xz[:, 0], y, xz[:, 1]])
            return q @ from_w[:3, :3].T + from_w[:3, 3]

        cx0, cz0, cx1, cz1 = cell.bounds

        def touches(g):
            x0, z0, x1, z1 = g.bounds
            return x0 <= cx1 and x1 >= cx0 and z0 <= cz1 and z1 >= cz0 and shapely.intersects(g, cell)

        shapely.prepare(cell)
        areas_out = []
        for a in self.areas:
            if not touches(a.poly):
                continue
            for piece in _polygons(a.poly.intersection(cell)):
                if piece.area < MIN_AREA:
                    continue
                rings = []
                for r in (piece.exterior, *piece.interiors):
                    xz = _ring(r)
                    if len(xz) >= 3:
                        rings.append(move(xz, self.area_level(xz)))
                if rings and len(_ring(piece.exterior)) >= 3:
                    areas_out.append((a.kind, a.flags, a.osm_type, a.osm_id, rings))
        lines_out = []
        for k, flag, p in self.pieces:
            if not touches(p):
                continue
            ln = self.lines[k]
            for q in _lines(p.intersection(cell)):
                if q.length < MIN_LINE:
                    continue
                xz = np.asarray(shapely.segmentize(_oriented(q, p), OUT_STEP).coords)
                y = self.area_level(xz) if flag & FLAG_IN_AREA else self.line_level(k, xz)
                lines_out.append((ln.kind, ln.flags | flag, OSM_WAY, ln.osm_id, ln.width, move(xz, y)))
        if not areas_out and not lines_out:
            return None
        return TileWater(encode(areas_out, lines_out), len(areas_out), len(lines_out))


def _oriented(piece: LineString, src: LineString) -> LineString:
    """`piece` (a part of `src`) running in the direction of `src`."""
    a, b = shapely.line_locate_point(src, shapely.points(np.asarray(piece.coords)[[0, -1]]))
    return piece if a <= b else piece.reverse()


def _ring(r) -> np.ndarray:
    """Ring coordinates without the closing vertex and without repeated points."""
    xz = np.asarray(r.coords)[:-1]
    if len(xz) < 2:
        return xz
    keep = np.ones(len(xz), bool)
    keep[1:] = np.any(np.diff(xz, axis=0) != 0.0, axis=1)
    return xz[keep]


def cell_polygons(tiles, to_w: Callable) -> dict:
    """Working-frame boundary polygon of every tile (TileId): its geodetic edges with EDGE_POINTS
    points per edge at equal Mercator steps. Every grid point is projected once for the whole
    region, so two tiles that share an edge get bit-identical edge vertices."""
    from .grid import tile_lat, tile_lon
    n = EDGE_POINTS
    z = tiles[0].z
    x0, x1 = min(t.x for t in tiles), max(t.x for t in tiles) + 1
    y0, y1 = min(t.y for t in tiles), max(t.y for t in tiles) + 1
    # Vertical grid lines (constant lon, corners included) and horizontal ones (inner points only).
    v_lat = np.array([tile_lat(y0 + v / n, z) for v in range((y1 - y0) * n + 1)])
    h_lon = np.array([tile_lon(x0 + u / n, z) for u in range((x1 - x0) * n + 1)])
    vert = {}
    for gx in range(x0, x1 + 1):
        wx, wz = to_w(np.full(len(v_lat), tile_lon(gx, z)), v_lat)
        vert[gx] = np.column_stack([wx, wz])
    horiz = {}
    for gy in range(y0, y1 + 1):
        wx, wz = to_w(h_lon, np.full(len(h_lon), tile_lat(gy, z)))
        horiz[gy] = np.column_stack([wx, wz])
    out = {}
    for t in tiles:
        r0, r1 = (t.y - y0) * n, (t.y - y0 + 1) * n  # rows of the vertical lines
        c0, c1 = (t.x - x0) * n, (t.x - x0 + 1) * n  # columns of the horizontal lines
        west, east = vert[t.x], vert[t.x + 1]
        north, south = horiz[t.y], horiz[t.y + 1]
        ring = np.vstack([west[r0:r0 + 1], north[c0 + 1:c1], east[r0:r1 + 1],  # NW, north edge, east edge
                          south[c0 + 1:c1][::-1], west[r1:r0:-1]])  # south edge, west edge up to NW
        out[t] = Polygon(ring)
    return out


# --- water.bin --------------------------------------------------------------------------------


def encode(areas, lines) -> bytes:
    """water.bin (contract water v1). `areas`: (kind, flags, osm_type, osm_id, rings [(n, 3)]),
    ring 0 outer; `lines`: (kind, flags, osm_type, osm_id, width, points (n, 3))."""
    if sum(len(r) for a in areas for r in a[4]) > MAX_VERTICES or sum(len(l[5]) for l in lines) > MAX_VERTICES:
        raise ValueError(f"a tile has more than {MAX_VERTICES} water vertices")
    out = [MAGIC, struct.pack("<3I", VERSION, len(areas), len(lines))]
    for kind, flags, osm_type, osm_id, rings in areas:
        if len(rings) > MAX_RINGS:
            raise ValueError(f"water area {osm_id} has more than {MAX_RINGS} rings in one tile")
        out.append(struct.pack("<4BIQ", kind, flags, osm_type, 0, len(rings), osm_id))
        for r in rings:
            out.append(struct.pack("<I", len(r)))
            out.append(np.asarray(r, "<f4").tobytes())
    for kind, flags, osm_type, osm_id, width, pts in lines:
        out.append(struct.pack("<4BIQf", kind, flags, osm_type, 0, len(pts), osm_id, width))
        out.append(np.asarray(pts, "<f4").tobytes())
    return b"".join(out)


def decode(data: bytes) -> tuple[list[dict], list[dict]]:
    """Read water.bin back (for tests and tools)."""
    if data[:4] != MAGIC:
        raise ValueError("not a water.bin")
    version, n_areas, n_lines = struct.unpack_from("<3I", data, 4)
    if version != VERSION:
        raise ValueError(f"water.bin version {version}")
    pos = 16
    areas, lines = [], []
    for _ in range(n_areas):
        kind, flags, osm_type, _, n_rings, osm_id = struct.unpack_from("<4BIQ", data, pos)
        pos += 16
        rings = []
        for _ in range(n_rings):
            (n,) = struct.unpack_from("<I", data, pos)
            pos += 4
            rings.append(np.frombuffer(data, "<f4", 3 * n, pos).reshape(n, 3).astype(float))
            pos += 12 * n
        areas.append({"kind": kind, "flags": flags, "osm_type": osm_type, "osm_id": osm_id, "rings": rings})
    for _ in range(n_lines):
        kind, flags, osm_type, _, n, osm_id, width = struct.unpack_from("<4BIQf", data, pos)
        pos += 20
        pts = np.frombuffer(data, "<f4", 3 * n, pos).reshape(n, 3).astype(float)
        pos += 12 * n
        lines.append({"kind": kind, "flags": flags, "osm_type": osm_type, "osm_id": osm_id, "width": width,
                      "points": pts})
    if pos != len(data):
        raise ValueError("water.bin has trailing bytes")
    return areas, lines
