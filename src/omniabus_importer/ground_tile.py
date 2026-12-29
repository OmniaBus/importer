"""Per-tile glue for the constrained ground (ADR 0018): gathers the decided surfaces, areas and
holes of one tile in its frame and builds its `ground.bin` (see `ground_mesh`; the tile edges are
decided with the neighbour tiles in `ground_seams`).

On by default for every tile (RegionConfig.ground; ground_tiles = only these).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon

from . import ground_mesh as gm
from . import ground_seams as seams
from .grid import apply

PREVIEW_DROP = 3.0  # m, the preview lowers the tile's heightfield by this, under the ground mesh
NEAR = 4.0  # m around the tile quad: surfaces there still shape the tile's outline
LAYER0 = 1.0  # m: road/sidewalk triangles farther than this from the carved terrain are not ground
# Conform pass (docs/ground.md "The heightfield on a ground tile"): beside the decided surfaces the
# ground blends from the edge height to the elevation model over the shoulder, never steeper than
# the bank slope (embankment / cutting), which may reach beyond the shoulder up to REACH.
SHOULDER = 4.0  # m
BANK_SLOPE = 1 / 1.5  # rise over run
REACH = 13.0  # m: banks up to ~8.7 m high (MAX_RAMP_RAISE is 8 m)
# Preview chunk names (prefix -> the game's material and collision for that prefix).
PREVIEW_NAME = {"road": "roads_ground", "sidewalk": "sidewalks_ground", "path": "sidewalks_ground",
                "paving": "sidewalks_ground"}
PREVIEW_RGBA = {"roads_ground": [0.27, 0.27, 0.29, 1.0], "sidewalks_ground": [0.62, 0.62, 0.60, 1.0],
                "kerbs_ground": [0.70, 0.70, 0.68, 1.0], "terrain_ground": [1.0, 1.0, 1.0, 1.0]}


# The game's ground-cover tints (omniabus game/world/ground_cover.gd), for the preview only.
PREVIEW_COVER = {
    "default": (0.36, 0.48, 0.27), "forest": (0.20, 0.32, 0.16), "wood": (0.20, 0.32, 0.16), "scrub": (0.33, 0.40, 0.22),
    "meadow": (0.42, 0.55, 0.28), "grass": (0.40, 0.54, 0.29), "village_green": (0.40, 0.54, 0.29),
    "park": (0.38, 0.52, 0.28), "garden": (0.37, 0.50, 0.27), "orchard": (0.38, 0.49, 0.25),
    "farmland": (0.52, 0.47, 0.30), "farmyard": (0.47, 0.44, 0.36), "residential": (0.43, 0.46, 0.36),
    "commercial": (0.47, 0.47, 0.44), "retail": (0.47, 0.47, 0.44), "industrial": (0.46, 0.45, 0.42),
    "railway": (0.42, 0.39, 0.35), "cemetery": (0.36, 0.45, 0.28), "allotments": (0.40, 0.48, 0.28),
    "construction": (0.50, 0.45, 0.38), "parking": (0.40, 0.40, 0.40), "water": (0.22, 0.33, 0.40),
    "wetland": (0.32, 0.40, 0.30),
}


@dataclass
class TileGround:
    part: gm.GroundPart
    mesh: gm.GroundMesh | None  # the reference mesh (None when not asked for)
    stats: dict


def _to_tile(from_w: np.ndarray, xz_w: np.ndarray, y: float) -> np.ndarray:
    p = apply(from_w, np.column_stack([xz_w[:, 0], np.full(len(xz_w), y), xz_w[:, 1]]))
    return p[:, [0, 2]]


def _polygon_to_tile(from_w: np.ndarray, poly: Polygon, y: float) -> Polygon:
    return Polygon(_to_tile(from_w, np.asarray(poly.exterior.coords), y),
                   [_to_tile(from_w, np.asarray(r.coords), y) for r in poly.interiors])


def _valid(p: Polygon) -> list[Polygon]:
    """The polygon parts of `p` made valid (no lines or points from collapsed spikes: the overlay
    in ground_mesh.build refuses mixed-dimension input)."""
    if p.is_valid:
        return [p]
    v = shapely.make_valid(p, method="structure", keep_collapsed=False)
    return [q for q in shapely.get_parts(v) if q.geom_type == "Polygon" and not q.is_empty]


def _near(verts_w: np.ndarray, faces: np.ndarray, quad_w: Polygon) -> np.ndarray:
    """Faces whose bounds reach within NEAR of the tile quad's bounds (working frame); a big
    triangle (junction plane, cap) with its centre outside can still cover part of the tile."""
    if not len(faces):
        return np.zeros(0, bool)
    tri = verts_w[faces]
    lo, hi = tri.min(axis=1), tri.max(axis=1)
    x0, z0, x1, z1 = quad_w.buffer(NEAR).bounds
    return (hi[:, 0] >= x0) & (lo[:, 0] <= x1) & (hi[:, 2] >= z0) & (lo[:, 2] <= z1)


def seam_faces(tile, verts_w: np.ndarray, faces: np.ndarray) -> int:
    """How many of these faces (working frame) reach past the tile quad. Next to a tile without
    the part, the ground stops at the quad and these overhangs are not drawn (pilot limitation)."""
    if not len(faces):
        return 0
    q = Polygon(tile.corners).buffer(0.01)
    p = apply(tile.from_w, verts_w[np.unique(faces.ravel())])
    outside = ~shapely.contains_xy(q, p[:, 0], p[:, 2])
    bad = np.zeros(len(verts_w), bool)
    bad[np.unique(faces.ravel())[outside]] = True
    return int(bad[faces].any(axis=1).sum())


def not_ground(tile, verts_w: np.ndarray, faces: np.ndarray, elevated: np.ndarray, quad_w: Polygon,
               terrain=None) -> np.ndarray:
    """Faces (of a road/sidewalk/kerb bucket, working frame) that are not layer-0 ground near the
    tile: the bridge/tunnel parts (`elevated`), and near the tile everything farther than LAYER0
    from the carved terrain (junction surfaces and caps at bridge and tunnel nodes are not marked
    as elevated; the carve keeps every ground road within a few decimetres of the terrain).
    `terrain`: the terrain as carved by the roads (default the tile's). A ground tile passes the
    one carved by the roads and under the decks only (not by water, rail, cuttings; nor the
    conform pass), so the pass and
    the output classify alike, and a road over a culvert or beside a portal (where the structures
    carve deepens the terrain under it) stays ground: a hole never cuts it (docs/ground.md)."""
    terrain = tile.terrain if terrain is None else terrain
    out = np.asarray(elevated, bool).copy()
    near = _near(verts_w, faces, quad_w) & ~out
    if near.any():
        c = apply(tile.from_w, verts_w[faces[near]].mean(axis=1))
        out[np.nonzero(near)[0]] = np.abs(c[:, 1] - terrain.sample(c[:, 0], c[:, 2])) >= LAYER0
    return out


def drape_paths(terrain, from_w: np.ndarray, verts_w: np.ndarray, lift: np.ndarray) -> np.ndarray:
    """Tile-frame heights of path vertices (working frame; cross-section vertex pairs 2k, 2k+1)
    draped flat onto `terrain`, the way the regular path meshes are: each cross-section at the
    highest terrain under its two ends and its middle, plus its lift."""
    if not len(verts_w):
        return np.zeros(0)
    a = apply(from_w, verts_w)
    b = a[np.arange(len(a)) ^ 1]
    mid = (a + b) / 2
    return np.maximum.reduce([terrain.sample(q[:, 0], q[:, 2]) for q in (a, b, mid)]) + lift


def decided_soups(tile, quad_w: Polygon, surfaces: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
                  paths: tuple[np.ndarray, np.ndarray, np.ndarray], path_y: np.ndarray | None = None) -> dict[str, gm.Soup]:
    """The decided surfaces near `tile` in its frame (class -> Soup); see build_tile_ground.
    `path_y`: tile-frame heights of the path vertices (drape_paths); None drapes them onto the
    tile's terrain here."""
    soups = {}
    for name, (v, f, keep) in surfaces.items():
        sel = _near(v, f, quad_w) & keep
        if sel.any():
            soups[name] = gm.Soup(apply(tile.from_w, v), f[sel])
    pv, pf, lift = paths
    sel = _near(pv, pf, quad_w)
    if sel.any():
        used = np.unique(pf[sel].ravel())
        both = np.unique(np.concatenate([used, used ^ 1]))
        y = np.full(len(pv), np.nan)
        y[both] = drape_paths(tile.terrain, tile.from_w, pv[both], lift[both]) if path_y is None else path_y[both]
        a = apply(tile.from_w, pv[used])
        a[:, 1] = y[used]
        remap = np.full(len(pv), -1, np.int64)
        remap[used] = np.arange(len(used))
        soups["path"] = gm.Soup(a, remap[pf[sel]])
    return soups


def _smoothstep(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def conform(terrain, base: np.ndarray, keep: np.ndarray, soups: dict[str, gm.Soup],
            open_sides: tuple[bool, bool, bool, bool] = (False, False, False, False)) -> dict:
    """Shape `terrain.h` (in place) to meet the decided surfaces at their outlines.

    Outside the footprints, within REACH of an outline: the sample takes the edge height E (the
    topmost decided surface at the nearest outline point, i.e. the pinned height there) blended
    to `base` over SHOULDER (smoothstep), limited to E ± BANK_SLOPE · distance. Inside, within
    one cell diagonal of an outline: the decided surface height at the sample, so bilinear
    sampling right at the outline (pinned vertices, grid crossings of terrain edges ending there)
    gives the edge height (also where a later carve changed it: the game draws the decided face
    there). Deeper inside the carve stays; so do `keep`ed samples outside (a later carve: water,
    rail, structures) and the outermost rows and columns (shared with the neighbour tiles), except
    on the `open_sides` (north, east, south, west: the tile edges decided with a neighbour ground
    tile of the same build, which conforms too; stage 3)."""
    tris = [s.tri for s in soups.values() if len(s.tri)]
    if not tris:
        return {"conformed": 0, "edge_samples": 0}
    allsoup = gm.Soup(np.vstack(tris).reshape(-1, 3), np.arange(sum(len(t) for t in tris) * 3).reshape(-1, 3))
    fp = allsoup.footprint(0.01)
    rings = [np.asarray(r.coords) for p in shapely.get_parts(fp) if not p.is_empty
             for r in [p.exterior, *p.interiors]]
    if not rings:
        return {"conformed": 0, "edge_samples": 0}
    seg_a = np.vstack([r[:-1] for r in rings])
    seg_b = np.vstack([r[1:] for r in rings])
    h = terrain.h
    sp = terrain.spacing
    x0, z0, x1, z1 = fp.bounds
    n, e, s, w = (0 if o else 1 for o in open_sides)  # row 0 = min z = north (z points south)
    c0 = max(int(np.floor((x0 - REACH - terrain.min_x) / sp)), w)
    c1 = min(int(np.ceil((x1 + REACH - terrain.min_x) / sp)), h.shape[1] - 1 - e)
    r0 = max(int(np.floor((z0 - REACH - terrain.min_z) / sp)), n)
    r1 = min(int(np.ceil((z1 + REACH - terrain.min_z) / sp)), h.shape[0] - 1 - s)
    if c0 > c1 or r0 > r1:
        return {"conformed": 0, "edge_samples": 0}
    cc, rr = np.meshgrid(np.arange(c0, c1 + 1), np.arange(r0, r1 + 1))
    cc, rr = cc.ravel(), rr.ravel()
    px, pz = terrain.min_x + cc * sp, terrain.min_z + rr * sp
    tree = shapely.STRtree(shapely.linestrings(np.stack([seg_a, seg_b], axis=1)))
    pi, si = tree.query_nearest(shapely.points(px, pz), max_distance=REACH, all_matches=False)
    p = np.column_stack([px[pi], pz[pi]])
    a, d = seg_a[si], seg_b[si] - seg_a[si]
    t = np.clip(np.einsum("ij,ij->i", p - a, d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-18), 0, 1)
    q = a + t[:, None] * d  # the nearest outline point
    dist = np.linalg.norm(p - q, axis=1)
    inside = shapely.contains_xy(fp, p[:, 0], p[:, 1])
    rc = (rr[pi], cc[pi])
    edge = inside & (dist <= sp * np.sqrt(2) + 1e-6)
    if edge.any():
        h[rc[0][edge], rc[1][edge]] = allsoup.heights(p[edge]).astype(h.dtype)
    out = ~inside & ~keep[rc]
    if out.any():
        po, qo, do = p[out], q[out], dist[out]
        # A hair inside the footprint (from the sample through its nearest outline point), so the
        # outline point finds the triangle it lies on rather than missing it by a rounding error.
        qin = qo + (qo - po) / np.maximum(do, 1e-9)[:, None] * 1e-3
        e = allsoup.heights(qin)
        b = base[rr[pi][out], cc[pi][out]]
        v = e + (b - e) * _smoothstep(do / SHOULDER)
        v = np.clip(v, e - BANK_SLOPE * do, e + BANK_SLOPE * do)
        h[rr[pi][out], cc[pi][out]] = v.astype(h.dtype)
    return {"conformed": int(out.sum()), "edge_samples": int(edge.sum())}


@dataclass
class Prepared:
    """A tile's arrangement inputs in its frame (see build_tile_ground) and its ranked outlines."""

    areas: list
    holes: list
    ranked: list


def _areas_holes(tile, quad_w: Polygon, h_ref: float, areas_w, holes_w) -> tuple[list, list]:
    areas = []
    for cls, geom in areas_w:
        if not geom.intersects(quad_w):
            continue
        for poly in shapely.get_parts(geom):
            if poly.geom_type != "Polygon":
                continue
            p = _polygon_to_tile(tile.from_w, poly, h_ref)
            areas += [(cls, q) for q in _valid(p)]
    holes = []
    for ring in holes_w:
        ring = np.asarray(ring, float)
        if Polygon(ring[:, [0, 2]]).intersects(quad_w):
            # At their real heights, exactly as structures.bin maps its portal holes.
            holes += _valid(Polygon(apply(tile.from_w, ring)[:, [0, 2]]))
    return areas, holes


def prepare(tile, quad_w: Polygon, h_ref: float, surfaces, paths, areas_w, holes_w,
            path_y: np.ndarray | None = None) -> tuple[Prepared, seams.TileSide]:
    """Stage 3, before the edges are decided: the tile's areas, holes and ranked outlines, and
    what `ground_seams` needs from it (arguments as build_tile_ground)."""
    soups = decided_soups(tile, quad_w, surfaces, paths, path_y)
    areas, holes = _areas_holes(tile, quad_w, h_ref, areas_w, holes_w)
    ranked = gm.ranked_outlines(soups, areas, holes)
    edge = shapely.LinearRing(np.asarray(tile.corners, float))
    zone = edge.buffer(seams.NEAR_EDGE)
    lines = [g for _, geom in ranked for p in shapely.get_parts(geom) if shapely.get_type_id(p) == 3
             for g in [p.exterior, *p.interiors]]
    x0, z0, x1, z1 = zone.bounds
    lines += [LineString([(x, z0), (x, z1)]) for x in gm._axis_lines(x0, x1, gm.CHUNK)]
    lines += [LineString([(x0, z), (x1, z)]) for z in gm._axis_lines(z0, z1, gm.CHUNK)]
    lines = [g for g in lines if g.intersects(zone)]
    near_soups, footprints = {}, {}
    for cls, geom in ranked:
        if cls not in soups:
            continue
        tri = soups[cls].tri
        sel = shapely.intersects(zone, soups[cls].polys)
        if sel.any():
            near_soups[cls] = gm.Soup(tri[sel].reshape(-1, 3), np.arange(int(sel.sum()) * 3).reshape(-1, 3))
            footprints[cls] = geom
            shapely.prepare(geom)
    terrain = tile.terrain
    side = seams.TileSide(tile.id, tile.frame, terrain.sample, terrain.spacing, lines, near_soups, footprints)
    return Prepared(areas, holes, ranked), side


def build_tile_ground(tile, quad_w: Polygon, h_ref: float,
                      surfaces: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
                      paths: tuple[np.ndarray, np.ndarray, np.ndarray], areas_w: list[tuple[str, Polygon]],
                      holes_w: list[np.ndarray], step: int = 3, path_y: np.ndarray | None = None,
                      boundary: gm.TileBoundary | None = None, prepared: Prepared | None = None,
                      reference: bool = True) -> TileGround:
    """The ground part and its reference mesh for `tile` (a tile_build._Tile with its final,
    quantised terrain).

    surfaces: class -> (vertices, faces, ground) in the working frame; `ground` selects the
    layer-0 ground faces (see not_ground);
    paths: (vertices, faces, lift) in the working frame, draped onto the tile's terrain the way
    the regular path meshes are (drape_paths), or at `path_y` (tile-frame heights per vertex, as
    decided before the conform pass);
    areas_w: (class, polygon) in the working frame, later ones win; holes_w: (n, 3) rings
    (x, y, z, with their ground heights; as for structures.bin).
    boundary: the tile's edges decided with its neighbours (stage 3, ground_seams); None = the
    quad (pilot). prepared: `prepare`'s result for this tile, if already computed.
    reference: also run the reference mesher (`mesh` is None otherwise)."""
    t0 = time.perf_counter()
    terrain = tile.terrain
    soups = decided_soups(tile, quad_w, surfaces, paths, path_y)
    if prepared is None:
        areas, holes = _areas_holes(tile, quad_w, h_ref, areas_w, holes_w)
        prepared = Prepared(areas, holes, gm.ranked_outlines(soups, areas, holes))
    part = gm.build(np.asarray(tile.corners, float), soups, prepared.areas, prepared.holes, boundary=boundary,
                    ranked=prepared.ranked)
    t1 = time.perf_counter()
    stats = {"arrangement_s": round(t1 - t0, 2), "vertices": len(part.xz), "faces": len(part.faces),
             "tile_area_m2": round(Polygon(tile.corners).area, 1)}
    if boundary is not None:
        stats.update(boundary.stats)
        if boundary.unmatched:
            stats["unmatched_at_mm"] = boundary.unmatched  # x, z of the decided point, distance moved
        stats["invalid_faces"] = int(sum(not part.polygon(f).is_valid for f in part.faces))
    # Faces the game's mesher cannot triangulate: one makes the game drop the tile's whole part.
    rejected = gm.check_faces(part)
    stats["rejected_faces"] = len(rejected)
    if rejected:
        stats["rejected_at_mm"] = [[i, c, *xz] for i, c, xz in rejected[:4]]  # face, class, x, z
    m = None
    if reference:
        axis = terrain.min_x + np.arange(0, terrain.h.shape[1], step) * terrain.spacing  # h is [z, x]
        axis_z = terrain.min_z + np.arange(0, terrain.h.shape[0], step) * terrain.spacing
        m = gm.mesh(part, terrain.sample, axis, axis_z)
        stats = {**m.stats, **stats, "mesh_s": round(time.perf_counter() - t1, 2), "triangles": len(m.tris)}
    return TileGround(part, m, stats)


def preview_nodes(m: gm.GroundMesh, chunk_size: float, chunk, cover=None) -> dict:
    """The reference mesh as meshes.glb nodes the current game draws and collides with:
    decided surfaces under the road/sidewalk names, walls as kerbs, the rest as terrain.
    `chunk` is tile_build._chunk (name, verts, faces, rgba, alpha, size, out); `cover(verts)`
    gives the ground-cover class names at tile-frame vertices: the game's terrain material
    takes its tint from the vertex colour (preview only; the real game colours its own mesh)."""
    import trimesh
    out: dict = {}
    names = np.array([PREVIEW_NAME.get(c, "terrain_ground") for c in gm.CLASSES] + ["kerbs_ground"])
    tri_names = names[m.cls]
    for name in sorted(set(tri_names)):
        sel = tri_names == name
        used, inverse = np.unique(m.tris[sel].ravel(), return_inverse=True)
        chunk(name, m.verts[used], inverse.reshape(-1, 3), PREVIEW_RGBA[name], np.zeros(len(used)), chunk_size, out)
    if cover is not None:
        for key, (sub, centre) in out.items():
            if not key.startswith("terrain_ground"):
                continue
            rgb = np.array([PREVIEW_COVER.get(c, PREVIEW_COVER["default"]) for c in cover(sub.vertices + centre)])
            colours = np.column_stack([rgb, np.zeros(len(rgb))])
            sub.visual = trimesh.visual.ColorVisuals(sub, vertex_colors=np.round(colours * 255).astype(np.uint8))
    return out
