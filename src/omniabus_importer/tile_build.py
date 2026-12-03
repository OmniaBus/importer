"""Build one OmniaBus world tile (format v0, see omniabus/docs/formats/tile-v0.md).

v0 simplifications (documented in the format spec):
- One ad-hoc tile around an area of interest; no global tile grid yet.
- Flat local frame: horizontal positions are exact ENU metres (ADR 0007); vertical is
  orthometric height minus the tile's base height. Earth curvature is ignored inside the
  tile (< 0.5 m within 2.5 km of the origin).
- Roads are ribbons draped over the terrain, cut back at junctions, which get their own
  polygons (see junctions.py); bridges are straight decks, tunnels are left out.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import osmium
import trimesh
from scipy.ndimage import distance_transform_edt
import shapely
import shapely.ops
import random
from shapely.geometry import LineString, Polygon, box

from .buildings import (SHOP_BUILDING_TYPES, building_mesh, building_spec, colours, facade_uv, is_shop_poi,
                        shopfront_faces)
from .elevation import ElevationModel
from .lighting import bake as bake_light
from .street_lights import MAST, Lamp, drop_near_mapped, is_lit, lamps_along, suspended_along
from .styles import DEFAULT as STYLE
from .vegetation import Tree, clear_of, fill_wood, ground_class, rasterize_ground, tree_height, tree_kind, tree_row
from .geo import EnuFrame
from .osm_routes import Route
from .junctions import RoadLine, Surfaces, build_junctions, crossing_marking, offset_normals, split_line
from .road_network import NetWay, RoadNetwork, carve, carve_under_bridges, junction_cap
from .road_profile import KERB_HEIGHT, MARKING_WIDTH, SIDEWALK_WIDTH, RoadProfile, path_width, road_profile

FORMAT_VERSION = "0.3"
ROAD_LIFT = 0.10  # m, road surface above the terrain under it

Progress = Callable[[str], None]


class DemCoverageError(ValueError):
    """The elevation model does not cover enough of the tile area."""


@dataclass
class TileConfig:
    tile_id: str
    pbf: str
    dem: str
    bounds: tuple[float, float, float, float]  # min_lon, min_lat, max_lon, max_lat
    terrain_spacing: float = 2.0  # m, collision heightmap
    chunk_size: float = 256.0  # m, render mesh chunks (for culling)
    name: str = ""  # human-readable region name shown in the game's place search
    # Required fraction of the tile area with real DEM data (inside the raster, not nodata).
    # 1.0 = fail unless fully covered; lower values fill the rest with the nearest valid height.
    # A tile with no coverage at all is always rejected.
    min_dem_coverage: float = 1.0

    def __post_init__(self):
        if not 0.0 <= self.min_dem_coverage <= 1.0:  # also rejects NaN
            raise ValueError(f"min_dem_coverage must be within 0..1, got {self.min_dem_coverage}")


class Terrain:
    """Regular height grid in the tile frame. Row 0 is the northern edge (Godot -z)."""

    def __init__(self, heights: np.ndarray, spacing: float, min_x: float, min_z: float):
        self.h = heights  # shape (depth, width), index [row(z), col(x)]
        self.spacing = spacing
        self.min_x = min_x
        self.min_z = min_z

    def sample(self, x, z) -> np.ndarray:
        fx = (np.asarray(x, float) - self.min_x) / self.spacing
        fz = (np.asarray(z, float) - self.min_z) / self.spacing
        c0 = np.clip(np.floor(fx).astype(int), 0, self.h.shape[1] - 2)
        r0 = np.clip(np.floor(fz).astype(int), 0, self.h.shape[0] - 2)
        tx = np.clip(fx - c0, 0, 1)
        tz = np.clip(fz - r0, 0, 1)
        h = self.h
        top = h[r0, c0] * (1 - tx) + h[r0, c0 + 1] * tx
        bot = h[r0 + 1, c0] * (1 - tx) + h[r0 + 1, c0 + 1] * tx
        return top * (1 - tz) + bot * tz


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass
class Centreline:
    p: np.ndarray  # (n, 2) x, z
    left: np.ndarray  # (n, 2) unit vectors to the left
    y: np.ndarray  # (n,) surface height
    dist: np.ndarray  # (n,) distance along the line


def _centreline(points: np.ndarray, half_width: float, terrain: Terrain, lift: float,
                bridge_ends: tuple[np.ndarray, np.ndarray] | None = None) -> Centreline | None:
    """Densify a 2D polyline (x, z) to <= 2 m steps and compute a surface height per point.

    Roads are draped over the terrain (flat across: the highest of centre and edges, so the
    terrain never pokes through). Bridges (`bridge_ends` = the bridge's two end points) run
    straight between the terrain heights at their ends, because a bare-earth model has no decks.
    """
    dense = [points[0]]
    for a, b in zip(points[:-1], points[1:]):
        n = max(1, int(math.ceil(np.linalg.norm(b - a) / 2.0)))
        for k in range(1, n + 1):
            dense.append(a + (b - a) * k / n)
    p = np.array(dense)
    if len(p) < 2:
        return None
    tang = np.zeros_like(p)
    tang[1:-1] = p[2:] - p[:-2]
    tang[0] = p[1] - p[0]
    tang[-1] = p[-1] - p[-2]
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
    left = np.stack([tang[:, 1], -tang[:, 0]], axis=1)
    if bridge_ends is not None:
        a, b = bridge_ends
        ha = float(terrain.sample(a[0], a[1]))
        hb = float(terrain.sample(b[0], b[1]))
        ab = b - a
        t = np.clip(((p - a) @ ab) / max(float(ab @ ab), 1e-9), 0.0, 1.0)
        y = ha + (hb - ha) * t + lift
    else:
        l2 = p + left * half_width
        r2 = p - left * half_width
        y = np.maximum.reduce([terrain.sample(p[:, 0], p[:, 1]), terrain.sample(l2[:, 0], l2[:, 1]),
                               terrain.sample(r2[:, 0], r2[:, 1])]) + lift
    dist = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    return Centreline(p, left, y, dist)


def _centreline_from(p: np.ndarray, y: np.ndarray) -> Centreline | None:
    if len(p) < 2:
        return None
    tang = np.zeros_like(p)
    tang[1:-1] = p[2:] - p[:-2]
    tang[0] = p[1] - p[0]
    tang[-1] = p[-1] - p[-2]
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
    left = np.stack([tang[:, 1], -tang[:, 0]], axis=1)
    dist = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    return Centreline(p, left, y, dist)


def _strip(c: Centreline, o1: float, o2: float, dy: float = 0.0, mask: np.ndarray | None = None):
    """Horizontal band between lateral offsets o1 < o2 (left positive), facing up.

    `mask` (n-1 booleans) selects which segments to emit (for dashed lines).
    """
    a = np.column_stack([(c.p + c.left * o2)[:, 0], c.y + dy, (c.p + c.left * o2)[:, 1]])  # left edge
    b = np.column_stack([(c.p + c.left * o1)[:, 0], c.y + dy, (c.p + c.left * o1)[:, 1]])  # right edge
    n = len(c.p)
    verts = np.empty((2 * n, 3))
    verts[0::2] = a
    verts[1::2] = b
    faces = []
    for i in range(n - 1):
        if mask is not None and not mask[i]:
            continue
        i0, i1, i2, i3 = 2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3
        faces += [[i0, i1, i2], [i1, i3, i2]]  # counter-clockwise seen from above (+y)
    if not faces:
        return None
    return verts, np.array(faces)


def _wall(c: Centreline, offset: float, y0: float, y1: float, facing_left: bool,
          mask: np.ndarray | None = None):
    """Vertical band along the line at `offset`, from y+y0 to y+y1 (e.g. a kerb face)."""
    q = c.p + c.left * offset
    n = len(q)
    verts = np.empty((2 * n, 3))
    verts[0::2] = np.column_stack([q[:, 0], c.y + y1, q[:, 1]])
    verts[1::2] = np.column_stack([q[:, 0], c.y + y0, q[:, 1]])
    faces = []
    for i in range(n - 1):
        if mask is not None and not mask[i]:
            continue
        i0, i1, i2, i3 = 2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3
        faces += [[i0, i2, i1], [i1, i2, i3]] if facing_left else [[i0, i1, i2], [i1, i3, i2]]
    if not faces:
        return None
    return verts, np.array(faces)


def _dash_mask(c: Centreline, dash: float = 3.0, gap: float = 6.0) -> np.ndarray:
    """Segments that carry paint in a dash pattern."""
    mid = (c.dist[:-1] + c.dist[1:]) / 2
    return (mid % (dash + gap)) < dash


def _gap_mask(c: Centreline, gaps: list[tuple[float, float]]) -> np.ndarray:
    """Segments outside the `gaps` distance intervals (junctions, crossings)."""
    mid = (c.dist[:-1] + c.dist[1:]) / 2
    keep = np.ones(len(mid), bool)
    for a, b in gaps:
        keep &= (mid < a) | (mid > b)
    return keep


def _ribbon(points: np.ndarray, width: float, terrain: Terrain, lift: float,
            bridge_ends: tuple[np.ndarray, np.ndarray] | None = None):
    """Plain road band (kept for tests and simple callers)."""
    c = _centreline(points, width / 2, terrain, lift, bridge_ends)
    return _strip(c, -width / 2, width / 2) if c else None


class _MeshBucket:
    def __init__(self):
        self.parts: list[trimesh.Trimesh] = []

    def add(self, geom):
        if geom:
            self.parts.append(trimesh.Trimesh(*geom, process=False))

    def chunks(self, rgba, size: float, light=None):
        """Split into square chunks (by triangle centre) so the game can cull and fade them.
        `light(vertices) -> 0..1` bakes street-light illumination into the vertex colour alpha.
        Yields (chunk key, mesh relative to its centre, centre)."""
        if not self.parts:
            return
        m = trimesh.util.concatenate(self.parts)
        centres = m.triangles_center
        keys = np.floor(centres[:, [0, 2]] / size).astype(int)
        for key in np.unique(keys, axis=0):
            sel = np.all(keys == key, axis=1)
            sub = m.submesh([np.nonzero(sel)[0]], append=True)
            centre = np.array([(key[0] + 0.5) * size, 0.0, (key[1] + 0.5) * size])
            colours = np.tile(np.array(rgba, float), (len(sub.vertices), 1))
            colours[:, 3] = light(sub.vertices) if light is not None else 0.0
            sub.apply_translation(-centre)
            sub.visual = trimesh.visual.ColorVisuals(sub, vertex_colors=(colours * 255).astype(np.uint8))
            yield f"{key[0]}_{key[1]}", sub, centre


TERRAIN_LOD_SPACING = (4.0, 16.0, 64.0)  # m between render vertices per LOD
SKIRT_DEPTH = (2.0, 6.0, 15.0)  # m, hides cracks between chunks of different LODs


def _terrain_chunk(terrain: Terrain, r0: int, r1: int, c0: int, c1: int, step: int, skirt: float):
    """Grid mesh for rows r0..r1, cols c0..c1 (inclusive) of the height grid, every `step`
    samples, with a skirt around the border. Vertices are relative to the chunk centre."""
    s = terrain.spacing
    rr = np.arange(r0, r1 + 1, step)
    cc = np.arange(c0, c1 + 1, step)
    if rr[-1] != r1:
        rr = np.append(rr, r1)
    if cc[-1] != c1:
        cc = np.append(cc, c1)
    R, C = np.meshgrid(rr, cc, indexing="ij")
    v = np.column_stack([terrain.min_x + C.ravel() * s, terrain.h[R, C].ravel(), terrain.min_z + R.ravel() * s])
    nr, nc = R.shape
    idx = np.arange(nr * nc).reshape(nr, nc)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    faces = [np.column_stack([a, c, b]), np.column_stack([b, c, d])]
    # Skirt: a copy of the border ring lowered by the skirt depth, walls facing outwards.
    ring = np.concatenate([idx[0, :], idx[1:, -1], idx[-1, -2::-1], idx[-2:0:-1, 0]])
    low = len(v) + np.arange(len(ring))
    v = np.vstack([v, v[ring] - [0.0, skirt, 0.0]])
    nxt = np.roll(np.arange(len(ring)), -1)
    faces.append(np.column_stack([ring, ring[nxt], low]))
    faces.append(np.column_stack([ring[nxt], low[nxt], low]))
    f = np.concatenate(faces)
    centre = np.array([v[:, 0].mean(), 0.0, v[:, 2].mean()])
    return trimesh.Trimesh(v - centre, f, process=False), centre


def _material(rgba):
    return trimesh.visual.material.PBRMaterial(baseColorFactor=rgba, metallicFactor=0.0, roughnessFactor=0.9)


def _add_junction_caps(profiles, joins: set[int], carriageway: _MeshBucket) -> None:
    """A tilted disc where ways simply continue into each other (closes the wedge gaps)."""
    arms: dict[int, list] = {}
    info: dict[int, tuple[np.ndarray, float, float]] = {}
    for nw, prof, pts, ys in profiles:
        if nw.bridge:
            continue
        dist = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        for k, nid in enumerate(nw.nodes):
            if nid not in joins:
                continue
            p = nw.xz[k]
            i = int(np.argmin(np.linalg.norm(pts - p, axis=1)))
            h = float(ys[i])
            centre, _, rad = info.get(nid, (p, h, 0.0))
            info[nid] = (p, h, max(rad, prof.width / 2))
            for sign in (-1, 1):  # both directions along the way from this node
                target = dist[i] + sign * 4.0
                if target < 0 or target > dist[-1]:
                    continue
                j = int(np.argmin(np.abs(dist - target)))
                d = pts[j] - p
                n = np.linalg.norm(d)
                if n > 0.5:
                    arms.setdefault(nid, []).append((d / n, (float(ys[j]) - h) / n))
    for nid, (p, h, rad) in info.items():
        v, f = junction_cap(p, h - 0.008, arms.get(nid, []), rad)
        carriageway.parts.append(trimesh.Trimesh(v, f, process=False))


def lane_offset(prof: RoadProfile | None) -> float:
    """Centre of the rightmost lane, metres right of the OSM centre line.
    One lane (one-way or narrow two-way road): the centre line itself."""
    if prof is None or prof.lanes <= 1:
        return 0.0
    return prof.width / 2 - prof.width / prof.lanes / 2


def _add_road(prof: RoadProfile, c: Centreline, pieces: list[Centreline], mark_gaps, edge_gaps,
              carriageway: _MeshBucket, sidewalks: _MeshBucket, kerbs: _MeshBucket, markings: _MeshBucket) -> None:
    """Carriageway, sidewalks and kerbs on the `pieces` left between junctions; markings along
    the whole centre line `c` except in the gaps (edge lines have their own gaps)."""
    half = prof.width / 2
    for pc in pieces:
        carriageway.add(_strip(pc, -half, half))
        if prof.sidewalk_left:
            sidewalks.add(_strip(pc, half, half + SIDEWALK_WIDTH, KERB_HEIGHT))
            kerbs.add(_wall(pc, half, 0.0, KERB_HEIGHT, facing_left=False))
        if prof.sidewalk_right:
            sidewalks.add(_strip(pc, -half - SIDEWALK_WIDTH, -half, KERB_HEIGHT))
            kerbs.add(_wall(pc, -half, 0.0, KERB_HEIGHT, facing_left=True))
    for mk in prof.markings:
        edge = abs(mk.offset) > half - 0.5
        mask = _gap_mask(c, edge_gaps if edge else mark_gaps)
        if mk.dashed:
            mask &= _dash_mask(c)
        markings.add(_strip(c, mk.offset - MARKING_WIDTH / 2, mk.offset + MARKING_WIDTH / 2, 0.012, mask))


def _sub_centreline(line: RoadLine, d0: float, d1: float) -> Centreline | None:
    pieces = split_line(line, [(-1.0, d0), (d1, line.length + 1.0)])
    return _centreline_from(pieces[0].pts, pieces[0].ys) if pieces else None


def _add_junctions(layout, lines: list[RoadLine], carriageway: _MeshBucket, sidewalks: _MeshBucket,
                   kerbs: _MeshBucket, markings: _MeshBucket) -> None:
    """Junction surfaces, corner kerbs with their sidewalks, zebra crossings and stop lines.
    All paint inside a junction (zebras, priority lines, stop lines) is draped onto its surface,
    which blends the roads there."""
    surfaces = Surfaces(layout.junctions)
    for mesh in surfaces.meshes:
        carriageway.add(mesh)
    for j in layout.junctions:
        for pts, ys in j.kerbs:
            dist = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
            c = Centreline(pts, offset_normals(pts), ys, dist)  # carriageway on the left
            sidewalks.add(_strip(c, -SIDEWALK_WIDTH, 0.0, KERB_HEIGHT))
            kerbs.add(_wall(c, 0.0, 0.0, KERB_HEIGHT, facing_left=True))
    for s in layout.zebras + layout.stop_lines:
        c = _sub_centreline(lines[s.line], s.d0, s.d1)
        if c is not None:
            markings.add(_strip(c, s.o1, s.o2, 0.012))
    for part in markings.parts:
        v = np.array(part.vertices)
        y = surfaces.height(v[:, [0, 2]])
        on = ~np.isnan(y)
        if on.any():
            v[on, 1] = y[on] + 0.012
            part.vertices = v


def _add_buildings(cfg: TileConfig, terrain: Terrain, to_tile, tile_box, scene: trimesh.Scene, roads=None):
    """Extrude OSM building footprints (closed ways) onto the shaped terrain, chunked.

    Buildings with a shop or restaurant inside (or tagged as retail/commercial) get shop
    fronts on the ground floor of their road-facing walls (vertex alpha 0 on those faces).
    """
    shop_points = []
    for o in osmium.FileProcessor(cfg.pbf, osmium.osm.NODE | osmium.osm.WAY).with_locations():
        if not is_shop_poi(o.tags):
            continue
        if o.is_node() and o.location.valid():
            shop_points.append(to_tile(o.location.lon, o.location.lat))
        elif o.is_way():
            n = [x for x in o.nodes if x.location.valid()]
            if n:
                lo = np.mean([x.lon for x in n])
                la = np.mean([x.lat for x in n])
                shop_points.append(to_tile(lo, la))
    shop_tree = shapely.STRtree(shapely.points(np.array(shop_points, float).reshape(-1, 2))) if shop_points else None
    per_chunk: dict[tuple[int, int], list[trimesh.Trimesh]] = {}
    polys: list[Polygon] = []
    count = 0
    n_shopfronts = 0
    for w in osmium.FileProcessor(cfg.pbf, osmium.osm.NODE | osmium.osm.WAY).with_locations():
        if not w.is_way() or "building" not in w.tags or not w.is_closed():
            continue
        coords = [(n.lon, n.lat) for n in w.nodes if n.location.valid()]
        if len(coords) < 4:
            continue
        lo, la = np.array(coords).T
        x, z = to_tile(lo, la)
        poly = Polygon(np.column_stack([x, z]))
        if not poly.is_valid or not tile_box.contains(poly.centroid):
            continue
        spec = building_spec(w.id, w.tags, poly)
        if spec is None:
            continue
        base = float(np.min(terrain.sample(x, z)))
        walls, roof = building_mesh(spec, base)
        # Flat shading: no shared vertices between faces, so exported normals are face normals
        # (the game's facade shader lays windows out along them).
        walls.unmerge_vertices()
        if roof is not None:
            roof.unmerge_vertices()
        wall_rgb, roof_rgb = colours(w.id, spec.gabled)
        eave = base + spec.height
        has_shop = w.tags.get("building") in SHOP_BUILDING_TYPES or is_shop_poi(w.tags) or (
            shop_tree is not None and len(shop_tree.query(poly, predicate="intersects")) > 0)
        parts = [walls] if roof is None else [walls, roof]
        for part in parts:
            # Per-vertex colour (flat roofs: top faces in roof colour) plus facade data as UV.
            # Alpha 0 marks shop-front faces (vertices are unshared, so per face).
            is_roof = part is roof
            vc = np.tile([*(roof_rgb if is_roof else wall_rgb), 1.0], (len(part.vertices), 1))
            if not is_roof and roof is None:
                top = part.vertex_normals[:, 1] > 0.9
                vc[top, :3] = roof_rgb
            if has_shop and not is_roof:
                fronts = shopfront_faces(part, roads)
                vc[part.faces[fronts].ravel(), 3] = 0.0
                n_shopfronts += int(fronts.any())
            part.visual = trimesh.visual.TextureVisuals(
                uv=facade_uv(len(part.vertices), base, spec.levels, eave),
                material=trimesh.visual.material.PBRMaterial(baseColorFactor=[1, 1, 1, 1]))
            part.visual.vertex_attributes["color"] = (vc * 255).astype(np.uint8)
        key = (int(np.floor(poly.centroid.x / cfg.chunk_size)), int(np.floor(poly.centroid.y / cfg.chunk_size)))
        per_chunk.setdefault(key, []).extend(parts)
        polys.append(poly)
        count += 1
    for (i, j), parts in per_chunk.items():
        # trimesh drops custom vertex attributes when concatenating: rebuild colour + UV
        # from the parts (concatenation keeps vertex order).
        uv = np.vstack([p.visual.uv for p in parts])
        vertex_rgba = np.vstack([p.visual.vertex_attributes["color"] for p in parts])
        m = trimesh.Trimesh(np.vstack([p.vertices for p in parts]),
                            np.vstack([p.faces + off for p, off in zip(parts, np.cumsum([0] + [len(p.vertices) for p in parts[:-1]]))]),
                            process=False)
        m.visual = trimesh.visual.TextureVisuals(
            uv=uv, material=trimesh.visual.material.PBRMaterial(baseColorFactor=[1, 1, 1, 1]))
        m.visual.vertex_attributes["color"] = vertex_rgba
        centre = np.array([(i + 0.5) * cfg.chunk_size, 0.0, (j + 0.5) * cfg.chunk_size])
        m.apply_translation(-centre)
        scene.add_geometry(m, geom_name=f"buildings_{i}_{j}", transform=trimesh.transformations.translation_matrix(centre))
    return count, polys, n_shopfronts


def _vegetation(cfg: TileConfig, to_tile, tile_box, blocked):
    """Trees (single, rows, woods) and land-use polygons for ground colours."""
    trees = []
    ground: list[tuple[str, Polygon]] = []

    def to_poly(ring_lonlat):
        lo, la = np.array(ring_lonlat).T
        x, z = to_tile(lo, la)
        return np.column_stack([x, z])

    # Areas (closed ways and multipolygons) for land use and woods.
    for a in osmium.FileProcessor(cfg.pbf).with_areas().with_filter(osmium.filter.EntityFilter(osmium.osm.AREA)):
        cls = ground_class(a.tags)
        if cls is None:
            continue
        for outer in a.outer_rings():
            coords = [(n.lon, n.lat) for n in outer if n.location.valid()]
            if len(coords) < 4:
                continue
            holes = []
            for inner in a.inner_rings(outer):
                hc = [(n.lon, n.lat) for n in inner if n.location.valid()]
                if len(hc) >= 4:
                    holes.append(to_poly(hc))
            poly = Polygon(to_poly(coords), holes).buffer(0)
            if poly.is_empty or not poly.intersects(tile_box):
                continue
            poly = poly.intersection(tile_box)
            ground.append((cls, poly))
            if cls in ("forest", "wood"):
                trees += fill_wood(a.orig_id(), poly, a.tags, blocked)

    # Single trees and tree rows (mapped positions, moved off roads and out of buildings).
    mapped = []
    for obj in osmium.FileProcessor(cfg.pbf, osmium.osm.NODE | osmium.osm.WAY).with_locations():
        if obj.is_node() and obj.tags.get("natural") == "tree" and obj.location.valid():
            x, z = to_tile(obj.location.lon, obj.location.lat)
            if tile_box.contains(shapely.Point(float(x), float(z))):
                rng = random.Random(obj.id)
                kind = max(tree_kind(obj.tags), 0)
                mapped.append(Tree(float(x), float(z), tree_height(obj.tags, rng, kind), kind))
        elif obj.is_way() and obj.tags.get("natural") == "tree_row":
            coords = [(n.lon, n.lat) for n in obj.nodes if n.location.valid()]
            if len(coords) >= 2:
                line = to_poly(coords)
                mapped += [t for t in tree_row(obj.id, line, obj.tags)
                           if tile_box.contains(shapely.Point(t.x, t.z))]
    return trees + clear_of(mapped, blocked), ground


LAMP_RECORD = 13  # floats per lamp in lamps.bin


def _street_lights(cfg: TileConfig, to_tile, tile_box, terrain: Terrain, profiles, lit_by_way, buildings):
    """Lamp records: head x,y,z, heading, kind, anchor A x,y,z,is_pole, anchor B x,y,z,is_pole.

    Mapped lamps (highway=street_lamp) are masts at their real position; lit roads get
    generated lamps: cable-suspended over the road where the regional style says so and
    house walls are close on both sides, masts on the right-hand edge otherwise.
    """
    style = STYLE.lighting
    mapped: list[Lamp] = []
    road_lines = [LineString(pts) for nw, _, pts, _ in profiles if not nw.bridge]
    roads_union = shapely.union_all(road_lines) if road_lines else None
    for n in osmium.FileProcessor(cfg.pbf, osmium.osm.NODE):
        if n.tags.get("highway") != "street_lamp" or not n.location.valid():
            continue
        x, z = to_tile(n.location.lon, n.location.lat)
        p = shapely.Point(float(x), float(z))
        if not tile_box.contains(p):
            continue
        heading = 0.0
        if roads_union is not None:
            q = shapely.ops.nearest_points(p, roads_union)[1]
            d = np.array([q.x - p.x, q.y - p.y])
            if np.linalg.norm(d) > 0.1:
                heading = float(np.arctan2(-d[0], -d[1]))  # arm towards the road
        mapped.append(Lamp(float(x), float(z), heading, style.mast_height))

    generated: list[Lamp] = []
    for nw, prof, pts, _ in profiles:
        if nw.bridge or not lit_by_way.get(nw.way_id, False):
            continue
        half = prof.width / 2
        hanging = []
        if prof.highway in style.suspended_classes:
            hanging, _ = suspended_along(pts, half, buildings, style)
        masts = lamps_along(pts, half, prof.highway, prof.oneway)
        if hanging:
            hx = np.array([[l.x, l.z] for l in hanging])
            masts = [m for m in masts if np.min(np.hypot(hx[:, 0] - m.x, hx[:, 1] - m.z)) > style.suspended_spacing * 0.7]
        generated += hanging + masts
    lamps = mapped + drop_near_mapped(generated, mapped)

    records = []
    for l in lamps:
        if not tile_box.contains(shapely.Point(l.x, l.z)):
            continue
        ground = float(terrain.sample(l.x, l.z)) + ROAD_LIFT
        if l.kind == MAST:
            arm = np.array([-np.sin(l.heading), -np.cos(l.heading)]) * 1.6
            head = (l.x + arm[0], ground + l.height - 0.15, l.z + arm[1])
            records.append([*head, l.heading, MAST, l.x, ground, l.z, 1.0, *head, 0.0])
        else:
            head = (l.x, ground + l.height, l.z)
            (ax, az, apole), (bx, bz, bpole) = l.anchors
            records.append([*head, l.heading, l.kind, ax, head[1] + 0.4, az, float(apole),
                            bx, head[1] + 0.4, bz, float(bpole)])
    return records


def build_tile(cfg: TileConfig, routes: list[Route], out_dir: str, progress: Progress | None = None) -> dict:
    say = progress or (lambda _m: None)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    min_lon, min_lat, max_lon, max_lat = cfg.bounds
    c_lon, c_lat = (min_lon + max_lon) / 2, (min_lat + max_lat) / 2
    frame = EnuFrame(c_lon, c_lat)
    dem = ElevationModel(cfg.dem)

    def to_tile(lon, lat):
        enu = frame.to_enu(lon, lat)
        return enu[..., 0], -enu[..., 1]  # Godot x, z

    # Tile rectangle in the local frame, snapped to the terrain spacing.
    corners_x, corners_z = to_tile([min_lon, max_lon, min_lon, max_lon], [min_lat, min_lat, max_lat, max_lat])
    s = cfg.terrain_spacing
    min_x = math.ceil(max(corners_x[0], corners_x[2]) / s) * s
    max_x = math.floor(min(corners_x[1], corners_x[3]) / s) * s
    min_z = math.ceil(max(corners_z[2], corners_z[3]) / s) * s
    max_z = math.floor(min(corners_z[0], corners_z[1]) / s) * s

    say("terrain: sampling elevation model")
    xs = np.arange(min_x, max_x + s / 2, s)
    zs = np.arange(min_z, max_z + s / 2, s)
    gx, gz = np.meshgrid(xs, zs)
    lon, lat, _ = frame.to_geodetic(np.stack([gx, -gz, np.zeros_like(gx)], axis=-1))
    lon_f, lat_f = lon.ravel(), lat.ravel()
    heights = dem.sample(lon_f, lat_f).reshape(gx.shape)  # absolute (orthometric) for now
    covered = dem.covered(lon_f, lat_f).reshape(gx.shape)
    covered_fraction = float(covered.mean())
    uncovered_fraction = 1.0 - covered_fraction
    if not covered.any() or covered_fraction < cfg.min_dem_coverage:
        dem.close()
        raise DemCoverageError(
            f"elevation model has no data for part of the tile (DEM covers only {covered_fraction * 100:.1f}% "
            f"of it; the rest lies outside the raster or is nodata). Use a larger DEM or lower min_dem_coverage "
            f"to fill the gap with the nearest valid height")
    if uncovered_fraction > 0.0:
        # Documented fallback: copy the height of the nearest covered terrain cell.
        _, (ri, ci) = distance_transform_edt(~covered, return_indices=True)
        heights = heights[ri, ci]
        say(f"warning: {uncovered_fraction * 100:.1f}% of the tile lies outside the elevation model "
            f"(or on nodata); filled with the nearest valid height")
    if dem.covered(c_lon, c_lat)[0]:
        base_height = float(dem.sample(c_lon, c_lat)[0])
    else:  # centre in a gap: use the (filled) height of the grid cell nearest to it
        base_height = float(heights[np.abs(zs).argmin(), np.abs(xs).argmin()])
    heights = heights - base_height
    terrain = Terrain(heights.astype(np.float32), s, min_x, min_z)
    scene = trimesh.Scene()

    say("roads")
    near = box(min_x - 50, min_z - 50, max_x + 50, max_z + 50)
    road_meta = []
    carriageway, sidewalks, kerbs, markings = _MeshBucket(), _MeshBucket(), _MeshBucket(), _MeshBucket()
    drivable: list[tuple[NetWay, RoadProfile]] = []
    lit_by_way: dict[int, bool] = {}
    paths: list[tuple[np.ndarray, float, bool, bool]] = []
    crossings: set[int] = set()
    unmarked: set[int] = set()
    signals: set[int] = set()
    for w in osmium.FileProcessor(cfg.pbf, osmium.osm.NODE | osmium.osm.WAY).with_locations():
        if w.is_node():
            if w.tags.get("highway") == "traffic_signals":
                signals.add(w.id)
            else:
                marked = crossing_marking(w.tags)
                if marked is not None:  # unknown nodes defer to their crossing way
                    (crossings if marked else unmarked).add(w.id)
            continue
        if "highway" not in w.tags:
            continue
        tags = w.tags
        if crossing_marking(tags, way=True):
            crossings.update(n.ref for n in w.nodes)
        if tags.get("tunnel") in ("yes", "building_passage") or tags.get("area") == "yes":
            continue
        prof = road_profile(tags)
        pw = None if prof else path_width(tags)
        if prof is None and pw is None:
            continue
        nodes = [(n.ref, n.lon, n.lat) for n in w.nodes if n.location.valid()]
        if len(nodes) < 2:
            continue
        ids, lo, la = zip(*nodes)
        x, z = to_tile(np.array(lo), np.array(la))
        xz = np.column_stack([x, z])
        if not LineString(xz).intersects(near):
            continue
        is_bridge = tags.get("bridge") not in (None, "no")
        if prof is not None:
            drivable.append((NetWay(w.id, list(ids), xz, prof.total_half_width, is_bridge), prof))
            lit_by_way[w.id] = is_lit(tags)
            road_meta.append({"osm_id": w.id, "highway": prof.highway, "name": tags.get("name", ""),
                              "width": round(prof.width, 2), "lanes": prof.lanes, "oneway": prof.oneway,
                              "bridge": is_bridge})
        else:
            paths.append((xz, pw, tags.get("footway") == "sidewalk", is_bridge))

    profile_by_way = {nw.way_id: prof for nw, prof in drivable}
    say("road network: profiles and terrain shaping")
    net = RoadNetwork([nw for nw, _ in drivable], terrain, ROAD_LIFT)
    profiles = [(nw, prof, *net.profile(nw)) for nw, prof in drivable]
    lines = [RoadLine(nw.nodes, nw.xz, pts, ys, prof, nw.bridge) for nw, prof, pts, ys in profiles]
    layout = build_junctions(lines, crossings - unmarked, signals)
    carve(terrain, [(pts, ys, nw.half_width) for nw, _, pts, ys in profiles if not nw.bridge] +
          layout.carve_lines(), ROAD_LIFT)
    carve_under_bridges(terrain, [(pts, ys, nw.half_width) for nw, _, pts, ys in profiles if nw.bridge])
    for li, ln in enumerate(lines):
        c = _centreline_from(ln.pts, ln.ys)
        if c is None:
            continue
        pieces = [_centreline_from(p.pts, p.ys) for p in split_line(ln, layout.cuts.get(li, []))]
        _add_road(ln.prof, c, [p for p in pieces if p is not None], layout.mark_gaps.get(li, []),
                  layout.edge_gaps.get(li, []), carriageway, sidewalks, kerbs, markings)
    say(f"junctions: {len(layout.junctions)} polygons, {len(layout.zebras)} zebra stripes, "
        f"{len(layout.stop_lines)} stop lines")
    _add_junctions(layout, lines, carriageway, sidewalks, kerbs, markings)
    _add_junction_caps(profiles, layout.joins, carriageway)
    for xz, pw, raised, is_bridge in paths:
        # Separately mapped sidewalks are raised like a kerb; other paths sit on the ground.
        c = _centreline(xz, pw / 2, terrain, ROAD_LIFT - 0.02, (xz[0], xz[-1]) if is_bridge else None)
        if c:
            sidewalks.add(_strip(c, -pw / 2, pw / 2, KERB_HEIGHT if raised else 0.0))

    terrain_path = out / "terrain.bin"
    terrain.h.astype("<f4").tofile(terrain_path)

    say("buildings")
    road_lines = shapely.union_all([LineString(pts) for nw, _, pts, _ in profiles if not nw.bridge]) if profiles else None
    n_buildings, building_polys, n_shopfronts = _add_buildings(cfg, terrain, to_tile, box(min_x, min_z, max_x, max_z),
                                                               scene, road_lines)

    say("vegetation and ground cover")
    blocked = shapely.union_all([LineString(nw.xz).buffer(nw.half_width + 1.0) for nw, _ in drivable] +
                                building_polys)
    trees, ground_areas = _vegetation(cfg, to_tile, box(min_x, min_z, max_x, max_z), blocked)
    gx, gz = np.meshgrid(min_x + np.arange(terrain.h.shape[1]) * s, min_z + np.arange(terrain.h.shape[0]) * s)
    ground_rgb = rasterize_ground(ground_areas, gx, gz)
    tree_arr = np.array([[t.x, float(terrain.sample(t.x, t.z)), t.z, t.height, t.kind] for t in trees],
                        dtype="<f4").reshape(-1, 5)
    trees_path = out / "trees.bin"
    tree_arr.tofile(trees_path)

    say("street lights")
    lamps = _street_lights(cfg, to_tile, box(min_x, min_z, max_x, max_z), terrain, profiles, lit_by_way,
                           shapely.union_all(building_polys) if building_polys else None)
    heads = np.array([[l[0], l[1], l[2]] for l in lamps], dtype=float).reshape(-1, 3)
    light = (lambda verts: bake_light(np.asarray(verts), heads)) if len(heads) else None
    lamps_path = out / "lamps.bin"
    np.array(lamps, dtype="<f4").reshape(-1, LAMP_RECORD).tofile(lamps_path)

    say("road meshes (with baked street light)")
    for name, bucket, rgba in (("roads", carriageway, [0.27, 0.27, 0.29, 1.0]),
                               ("sidewalks", sidewalks, [0.62, 0.62, 0.60, 1.0]),
                               ("kerbs", kerbs, [0.70, 0.70, 0.68, 1.0]),
                               ("markings", markings, [0.95, 0.95, 0.95, 1.0])):
        for key, m, centre in bucket.chunks(rgba, cfg.chunk_size, light):
            scene.add_geometry(m, geom_name=f"{name}_{key}",
                               transform=trimesh.transformations.translation_matrix(centre))

    say("terrain: render mesh (LODs)")
    chunk = int(round(cfg.chunk_size / s))
    rows, cols = terrain.h.shape
    for r0 in range(0, rows - 1, chunk):
        for c0 in range(0, cols - 1, chunk):
            r1, c1 = min(r0 + chunk, rows - 1), min(c0 + chunk, cols - 1)
            for lod, spacing in enumerate(TERRAIN_LOD_SPACING):
                mesh, centre = _terrain_chunk(terrain, r0, r1, c0, c1, max(1, int(round(spacing / s))),
                                              SKIRT_DEPTH[lod])
                # Ground colour per vertex from land use (vertices map back onto the 2 m grid).
                vx = mesh.vertices + centre
                cc = np.clip(np.round((vx[:, 0] - min_x) / s).astype(int), 0, cols - 1)
                rr = np.clip(np.round((vx[:, 2] - min_z) / s).astype(int), 0, rows - 1)
                glow = light(vx) if (light is not None and lod < 2) else np.zeros(len(vx))
                rgba = np.column_stack([ground_rgb[rr, cc], glow])
                mesh.visual = trimesh.visual.ColorVisuals(mesh, vertex_colors=(rgba * 255).astype(np.uint8))
                scene.add_geometry(mesh, geom_name=f"terrain_{r0 // chunk}_{c0 // chunk}_lod{lod}",
                                   transform=trimesh.transformations.translation_matrix(centre))

    say("stops and routes")
    stops = {}
    for r in routes:
        for st in r.stops:
            if st.osm_id not in stops:
                x, z = to_tile(st.lon, st.lat)
                stops[st.osm_id] = {"osm_id": st.osm_id, "name": st.name,
                                    "position": [round(float(x), 2), round(float(terrain.sample(x, z)) + ROAD_LIFT, 2),
                                                 round(float(z), 2)]}
    stop_ids = list(stops)
    route_meta = []
    for r in routes:
        lo, la = np.array(r.points).T
        x, z = to_tile(lo, la)
        y = terrain.sample(x, z) + ROAD_LIFT
        # Lateral position of the driving lane centre, right of the OSM centre line (m):
        # buses use the rightmost lane, whatever the road type.
        offsets = [round(lane_offset(profile_by_way.get(wid)), 2) for wid in r.point_ways]
        route_meta.append({
            "osm_relation": r.relation_id, "ref": r.ref, "name": r.name,
            "points": np.round(np.column_stack([x, y, z]), 2).tolist(),
            "lane_offsets": offsets,
            "stops": [stop_ids.index(st.osm_id) for st in r.stops],
        })

    # Spawn at the first stop of the first route, facing along the route.
    first = route_meta[0]
    pts = np.array(first["points"])
    start = np.array(stops[stop_ids[first["stops"][0]]]["position"])
    i = int(np.argmin(np.linalg.norm(pts[:, [0, 2]] - start[[0, 2]], axis=1)))
    j = min(i + 5, len(pts) - 1)
    d = pts[j] - pts[i]
    heading = math.degrees(math.atan2(-d[0], -d[2]))  # rotation about +y from -z (Godot forward)
    # Start in the driving lane, not on the centre line.
    right = np.array([-d[2], 0.0, d[0]]) / max(float(np.hypot(d[0], d[2])), 1e-9)
    spawn = pts[i] + right * first["lane_offsets"][i]

    say("writing files")
    glb_path = out / "meshes.glb"
    scene.export(glb_path)
    meta = {
        "format": "omniabus-tile",
        "format_version": FORMAT_VERSION,
        "id": cfg.tile_id,
        "name": cfg.name or cfg.tile_id,
        "origin": {"lon": c_lon, "lat": c_lat, "orthometric_height": round(base_height, 3)},
        "frame": "flat-enu-v0",
        "bounds": {"min_x": min_x, "max_x": max_x, "min_z": min_z, "max_z": max_z},
        "terrain": {"file": "terrain.bin", "encoding": "float32-le", "width": int(cols), "depth": int(rows),
                    "spacing": s, "min_x": min_x, "min_z": min_z, "sha256": _sha256(terrain_path)},
        "meshes": {"file": "meshes.glb", "sha256": _sha256(glb_path)},
        "lamps": {"file": "lamps.bin", "count": int(len(lamps)), "record_floats": LAMP_RECORD,
                  "encoding": "float32-le head x,y,z, heading, kind (0 mast, 1 suspended), anchor A x,y,z,"
                              " is_pole, anchor B x,y,z, is_pole", "sha256": _sha256(lamps_path)},
        "trees": {"file": "trees.bin", "encoding": "float32-le x,y,z,height,kind (0 broadleaf, 1 conifer)",
                  "count": int(len(tree_arr)), "sha256": _sha256(trees_path)},
        "roads": road_meta,
        "stops": [stops[k] for k in stop_ids],
        "routes": route_meta,
        "spawn": {"position": [float(spawn[0]), float(spawn[1]) + 0.3, float(spawn[2])],
                  "heading_deg": round(heading, 2)},
        "attribution": [
            "Map data © OpenStreetMap contributors, ODbL 1.0 (https://www.openstreetmap.org/copyright)",
            "Datenquelle: BEV – Bundesamt für Eich- und Vermessungswesen, ALS DTM Höhenraster 1m, CC BY 4.0",
        ],
    }
    (out / "tile.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    dem.close()
    return {"size_m": (max_x - min_x, max_z - min_z), "terrain": terrain.h.shape, "roads": len(road_meta),
            "buildings": n_buildings, "shop_buildings": n_shopfronts, "trees": int(len(tree_arr)), "lamps": len(lamps),
            "stops": len(stops), "dem_uncovered_fraction": uncovered_fraction, "triangles": sum(len(g.faces) for g in scene.geometry.values())}
