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


def _near(verts_w: np.ndarray, faces: np.ndarray, quad_w: Polygon) -> np.ndarray:
    """Faces with their centre within NEAR of the tile quad (working frame)."""
    if not len(faces):
        return np.zeros(0, bool)
    c = verts_w[faces].mean(axis=1)
    x0, z0, x1, z1 = quad_w.buffer(NEAR).bounds
    return (c[:, 0] >= x0) & (c[:, 0] <= x1) & (c[:, 2] >= z0) & (c[:, 2] <= z1)


def build_tile_ground(tile, quad_w: Polygon, h_ref: float, surfaces: dict[str, tuple[np.ndarray, np.ndarray]],
                      paths: tuple[np.ndarray, np.ndarray, np.ndarray], areas_w: list[tuple[str, Polygon]],
                      holes_w: list[np.ndarray], step: int = 3) -> TileGround:
    """The ground part and its reference mesh for `tile` (a tile_build._Tile with its final,
    quantised terrain).

    surfaces: class -> (vertices, faces) in the working frame (layer-0 ground only);
    paths: (vertices, faces, lift) in the working frame, draped here onto the tile's terrain the
    way the regular path meshes are (cross-section vertex pairs 2k, 2k+1);
    areas_w: (class, polygon) in the working frame, later ones win; holes_w: (n, 2) rings."""
    t0 = time.perf_counter()
    terrain = tile.terrain
    soups = {}
    for name, (v, f) in surfaces.items():
        sel = _near(v, f, quad_w)
        if not sel.any():
            continue
        vt = apply(tile.from_w, v)
        # Layer 0 only: junction surfaces and caps at bridge and tunnel nodes are not marked as
        # elevated; the carve keeps every ground road within a few decimetres of the terrain.
        c = vt[f[sel]].mean(axis=1)
        sel[sel] = np.abs(c[:, 1] - terrain.sample(c[:, 0], c[:, 2])) < LAYER0
        if sel.any():
            soups[name] = gm.Soup(vt, f[sel])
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
            areas.append((cls, p if p.is_valid else shapely.make_valid(p)))
    holes = []
    for ring in holes_w:
        if Polygon(ring).intersects(quad_w):
            p = Polygon(_to_tile(tile.from_w, np.asarray(ring, float), h_ref))
            holes.append(p if p.is_valid else shapely.make_valid(p))
    part = gm.build(np.asarray(tile.corners, float), soups, areas, holes)
    t1 = time.perf_counter()
    n = terrain.h.shape[0]
    axis = terrain.min_x + np.arange(0, n, step) * terrain.spacing
    axis_z = terrain.min_z + np.arange(0, terrain.h.shape[0], step) * terrain.spacing
    m = gm.mesh(part, terrain.sample, axis, axis_z)
    t2 = time.perf_counter()
    stats = {**m.stats, "arrangement_s": round(t1 - t0, 2), "mesh_s": round(t2 - t1, 2),
             "vertices": len(part.xz), "faces": len(part.faces), "triangles": len(m.tris),
             "tile_area_m2": round(quad_t.area, 1)}
    return TileGround(part, m, stats)


def preview_nodes(m: gm.GroundMesh, chunk_size: float, chunk) -> dict:
    """The reference mesh as meshes.glb nodes the current game draws and collides with:
    decided surfaces under the road/sidewalk names, walls as kerbs, the rest as terrain.
    `chunk` is tile_build._chunk (name, verts, faces, rgba, alpha, size, out)."""
    out: dict = {}
    names = np.array([PREVIEW_NAME.get(c, "terrain_ground") for c in gm.CLASSES] + ["kerbs_ground"])
    tri_names = names[m.cls]
    for name in sorted(set(tri_names)):
        sel = tri_names == name
        used, inverse = np.unique(m.tris[sel].ravel(), return_inverse=True)
        chunk(name, m.verts[used], inverse.reshape(-1, 3), PREVIEW_RGBA[name], np.zeros(len(used)), chunk_size, out)
    return out
