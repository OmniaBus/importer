"""Per-tile glue for the constrained ground pilot (ADR 0018 stage 2): gathers the decided surfaces,
areas and holes of one tile in its frame and builds its `ground.bin` (see `ground_mesh`).

Off by default (RegionConfig.ground_tiles); the regular tile output is unchanged.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import Polygon

from . import ground_mesh as gm
from .grid import apply

PREVIEW_DROP = 3.0  # m, the preview lowers the tile's heightfield by this, under the ground mesh
NEAR = 4.0  # m around the tile quad: surfaces there still shape the tile's outline
LAYER0 = 1.0  # m: road/sidewalk triangles farther than this from the carved terrain are not ground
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
    mesh: gm.GroundMesh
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


def not_ground(tile, verts_w: np.ndarray, faces: np.ndarray, elevated: np.ndarray, quad_w: Polygon) -> np.ndarray:
    """Faces (of a road/sidewalk/kerb bucket, working frame) that are not layer-0 ground near the
    tile: the bridge/tunnel parts (`elevated`), and near the tile everything farther than LAYER0
    from the carved terrain (junction surfaces and caps at bridge and tunnel nodes are not marked
    as elevated; the carve keeps every ground road within a few decimetres of the terrain)."""
    out = np.asarray(elevated, bool).copy()
    near = _near(verts_w, faces, quad_w) & ~out
    if near.any():
        c = apply(tile.from_w, verts_w[faces[near]].mean(axis=1))
        out[np.nonzero(near)[0]] = np.abs(c[:, 1] - tile.terrain.sample(c[:, 0], c[:, 2])) >= LAYER0
    return out


def build_tile_ground(tile, quad_w: Polygon, h_ref: float,
                      surfaces: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
                      paths: tuple[np.ndarray, np.ndarray, np.ndarray], areas_w: list[tuple[str, Polygon]],
                      holes_w: list[np.ndarray], step: int = 3) -> TileGround:
    """The ground part and its reference mesh for `tile` (a tile_build._Tile with its final,
    quantised terrain).

    surfaces: class -> (vertices, faces, ground) in the working frame; `ground` selects the
    layer-0 ground faces (see not_ground);
    paths: (vertices, faces, lift) in the working frame, draped here onto the tile's terrain the
    way the regular path meshes are (cross-section vertex pairs 2k, 2k+1);
    areas_w: (class, polygon) in the working frame, later ones win; holes_w: (n, 3) rings
    (x, y, z, with their ground heights; as for structures.bin)."""
    t0 = time.perf_counter()
    terrain = tile.terrain
    soups = {}
    for name, (v, f, keep) in surfaces.items():
        sel = _near(v, f, quad_w) & keep
        if sel.any():
            soups[name] = gm.Soup(apply(tile.from_w, v), f[sel])
    pv, pf, lift = paths
    sel = _near(pv, pf, quad_w)
    if sel.any():
        used = np.unique(pf[sel].ravel())
        a = apply(tile.from_w, pv[used])
        b = apply(tile.from_w, pv[used ^ 1])
        mid = (a + b) / 2
        a[:, 1] = np.maximum.reduce([terrain.sample(q[:, 0], q[:, 2]) for q in (a, b, mid)]) + lift[used]
        remap = np.full(len(pv), -1, np.int64)
        remap[used] = np.arange(len(used))
        soups["path"] = gm.Soup(a, remap[pf[sel]])
    quad_t = Polygon(tile.corners)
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
    part = gm.build(np.asarray(tile.corners, float), soups, areas, holes)
    t1 = time.perf_counter()
    axis = terrain.min_x + np.arange(0, terrain.h.shape[1], step) * terrain.spacing  # h is [z, x]
    axis_z = terrain.min_z + np.arange(0, terrain.h.shape[0], step) * terrain.spacing
    m = gm.mesh(part, terrain.sample, axis, axis_z)
    t2 = time.perf_counter()
    stats = {**m.stats, "arrangement_s": round(t1 - t0, 2), "mesh_s": round(t2 - t1, 2),
             "vertices": len(part.xz), "faces": len(part.faces), "triangles": len(m.tris),
             "tile_area_m2": round(quad_t.area, 1)}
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
