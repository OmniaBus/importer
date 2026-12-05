"""Compare a tile's constrained ground (ground.bin, ADR 0018 stage 2 pilot) with today's output
(heightfield terrain + road/sidewalk meshes on top of it).

Usage: python tools/ground_pilot_metrics.py <region dir> <z/x/y> [--json out.json] [--plot out.png]

Today's terrain is judged as the game draws it: LOD 0 = every 3rd heightfield sample (4.8 m at
z14), LOD 1 = every 10th (16 m), bilinear between them. Surfaces = the road + sidewalk/path
triangles of meshes.glb (kerb faces excluded). The pilot mesh is rebuilt here from ground.bin and
the decoded heightfield, the way the game's mesher would.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import shapely
import trimesh
import zstandard

from omniabus_importer import ground_mesh as gm
from omniabus_importer import heightfield
from omniabus_importer.ground_tile import LAYER0
from omniabus_importer.tile_build import Terrain


def part(region: Path, key: str, name: str) -> bytes:
    return zstandard.ZstdDecompressor().decompress((region / key / f"{name}.zst").read_bytes())


def surfaces(glb: bytes, prefixes: tuple[str, ...]):
    scene = trimesh.load(trimesh.util.wrap_as_stream(glb), file_type="glb")
    verts, faces, off = [], [], 0
    for node in scene.graph.nodes_geometry:
        tf, geom = scene.graph[node]
        if not node.startswith(prefixes) or "_ground_" in node:
            continue
        m = scene.geometry[geom].copy()
        m.apply_transform(tf)
        verts.append(np.asarray(m.vertices))
        faces.append(np.asarray(m.faces) + off)
        off += len(m.vertices)
    if not verts:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    return np.vstack(verts), np.vstack(faces)


def lod(terrain: Terrain, step: int) -> Terrain:
    h = terrain.h[::step, ::step]
    return Terrain(h, terrain.spacing * step, terrain.min_x, terrain.min_z)


def pct(a, q) -> float:
    return round(float(np.percentile(a, q)), 3) if len(a) else float("nan")


EDGE_STEPS = (0.5, 1.0, 2.0)  # m outward from a decided outline


def edge_conformance(g: gm.GroundPart, terrain: Terrain) -> dict:
    """How the heightfield meets the decided outlines (what the game's terrain faces follow).

    pinned: heightfield (bilinear) at every pinned terrain ring vertex minus its pinned height
    (by the decided class it is shared with; 'all' counts each vertex once, at its pinned height).
    outward: for every terrain edge shared with a decided face (midpoint m, its linear height),
    the heightfield at m + d·n (n = unit normal into the terrain face, d in EDGE_STEPS) minus the
    edge height; points that land in another decided face or off the tile are skipped."""
    xz = g.xz * gm.QUANT
    decided = {gm.CLASSES.index(c): c for c in gm.DECIDED}
    owner: dict[int, set[str]] = {}
    edges = set()
    for f in g.faces:
        if f.cls in decided:
            for r in f.rings:
                for v in r.tolist():
                    owner.setdefault(v, set()).add(decided[f.cls])
                edges.update(zip(np.minimum(r, np.roll(r, -1)).tolist(), np.maximum(r, np.roll(r, -1)).tolist()))
    pin_v, pin_h = [], []
    mids, normals, mid_h, faces = [], [], [], []
    for f in g.faces:
        if f.cls in decided or gm.CLASSES[f.cls] == "hole":
            continue
        poly = g.polygon(f)
        for r, hh in zip(f.rings, f.heights):
            ok = hh != gm.HEIGHTFIELD
            pin_v.append(r[ok])
            pin_h.append(hh[ok] * gm.QUANT)
            rb, hb = np.roll(r, -1), np.roll(hh, -1)
            shared = np.array([(min(a, b), max(a, b)) in edges for a, b in zip(r.tolist(), rb.tolist())], bool)
            shared &= ok & (hb != gm.HEIGHTFIELD)
            if not shared.any():
                continue
            a, b = xz[r[shared]], xz[rb[shared]]
            d = b - a
            n = np.column_stack([-d[:, 1], d[:, 0]]) / np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
            m = (a + b) / 2
            probe = m + 0.05 * n
            flip = ~shapely.contains_xy(poly, probe[:, 0], probe[:, 1])
            n[flip] *= -1
            mids.append(m)
            normals.append(n)
            mid_h.append((hh[shared] + hb[shared]) * gm.QUANT / 2)
    out: dict = {}
    v = np.concatenate(pin_v) if pin_v else np.zeros(0, np.int64)
    h = np.concatenate(pin_h) if pin_h else np.zeros(0)
    v, first = np.unique(v, return_index=True)
    h = h[first]
    diff = terrain.sample(xz[v, 0], xz[v, 1]) - h
    groups = {"all": np.ones(len(v), bool)}
    groups.update({c: np.array([c in owner.get(int(k), ()) for k in v], bool) for c in sorted(gm.DECIDED)})
    out["pinned"] = {name: {"vertices": int(sel.sum()), "p5_m": pct(diff[sel], 5), "median_m": pct(diff[sel], 50),
                            "p95_m": pct(diff[sel], 95), "below_10cm_share": round(float((diff[sel] < -0.10).mean()), 3)
                            if sel.any() else 0.0}
                     for name, sel in groups.items()}
    if mids:
        m, n, mh = np.vstack(mids), np.vstack(normals), np.concatenate(mid_h)
        dec = shapely.union_all([g.polygon(f) for f in g.faces if f.cls in decided])
        quad = shapely.box(*xz.min(axis=0), *xz.max(axis=0))
        out["outward"] = {}
        for d in EDGE_STEPS:
            p = m + d * n
            ok = shapely.contains_xy(quad, p[:, 0], p[:, 1]) & ~shapely.contains_xy(dec, p[:, 0], p[:, 1])
            dh = terrain.sample(p[ok, 0], p[ok, 1]) - mh[ok]
            out["outward"][f"{d:g}m"] = {"edges": int(ok.sum()), "median_m": pct(dh, 50), "p5_m": pct(dh, 5),
                                         "p95_m": pct(dh, 95), "p95_abs_m": pct(np.abs(dh), 95),
                                         "p95_abs_slope": pct(np.abs(dh) / d, 95)}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("region", type=Path)
    ap.add_argument("tile")
    ap.add_argument("--json")
    ap.add_argument("--plot")
    a = ap.parse_args(argv)
    man = json.loads((a.region / "manifest.json").read_text())
    entry = man["tiles"][a.tile]["parts"]
    meta = json.loads(part(a.region, a.tile, "tile.json"))
    if meta.get("ground", {}).get("preview"):
        sys.exit(f"{a.tile} was built with --ground-preview (sunk terrain, no road meshes): measure a build without it")
    tm = meta["terrain"]
    q = heightfield.unpack((a.region / a.tile / "terrain.bin.zst").read_bytes(), tm["width"], tm["depth"])
    terrain = Terrain(heightfield.decode(q, tm["offset"], tm["step"]), tm["spacing"], tm["min_x"], tm["min_z"])
    quad = shapely.Polygon(meta["corners"])
    glb = part(a.region, a.tile, "meshes.glb")
    out: dict = {"tile": a.tile}

    # --- today -------------------------------------------------------------------------------
    sv, sf = surfaces(glb, ("roads_", "sidewalks_"))
    # Layer-0 ground only (the pilot leaves bridge decks and tunnel roads to STRUCTURES): drop
    # triangles more than LAYER0 above or below the terrain.
    cen = sv[sf].mean(axis=1)
    sf = sf[np.abs(cen[:, 1] - terrain.sample(cen[:, 0], cen[:, 2])) < LAYER0]
    soup = gm.Soup(sv, sf)
    kv, kf = surfaces(glb, ("kerbs_",))
    fp = soup.footprint(0.01)
    # 1 m sample points inside the surfaces (and inside the tile).
    x0, z0, x1, z1 = quad.bounds
    gx, gz = np.meshgrid(np.arange(x0 + 0.5, x1, 1.0), np.arange(z0 + 0.5, z1, 1.0))
    pts = np.column_stack([gx.ravel(), gz.ravel()])
    inside = shapely.contains_xy(shapely.intersection(fp, quad), pts[:, 0], pts[:, 1])
    pts = pts[inside]
    top = soup.heights(pts)
    n_lod0 = 2 * ((terrain.h.shape[0] - 1) // 3) * ((terrain.h.shape[1] - 1) // 3)  # h is [z, x]
    today = {"surface_triangles": int(len(soup.tri)), "kerb_triangles": int(len(kf)),
             "terrain_lod0_triangles_approx": n_lod0, "surface_samples_1m": int(len(pts))}
    for name, step in (("lod0", 3), ("lod1", 10)):
        t = lod(terrain, step)
        over = t.sample(pts[:, 0], pts[:, 1]) - top
        today[f"terrain_{name}_above_surface_gt5cm"] = int((over > 0.05).sum())
        today[f"terrain_{name}_above_surface_gt30cm"] = int((over > 0.30).sum())
        today[f"terrain_{name}_above_surface_max_m"] = round(float(over.max()), 3) if len(over) else 0.0
    # Edge gap: outline vertices of the surfaces vs the LOD 0 terrain right there.
    ring = np.vstack([np.asarray(r.coords) for p in shapely.get_parts(shapely.intersection(fp, quad))
                      for r in [p.exterior, *p.interiors]])
    ring_h = soup.heights(ring)
    gap = ring_h - lod(terrain, 3).sample(ring[:, 0], ring[:, 1])
    today.update(edge_vertices=int(len(ring)), edge_gap_median_m=pct(gap, 50), edge_gap_p95_m=pct(gap, 95),
                 edge_gap_max_m=round(float(np.abs(gap).max()), 3),
                 edge_gap_gt20cm_share=round(float((gap > 0.20).mean()), 3))
    today["bytes_terrain_zst"] = entry["terrain.bin"]["size"]
    out["today"] = today

    # --- pilot -------------------------------------------------------------------------------
    if "ground.bin" not in entry:
        print(json.dumps(out, indent=1))
        return 0
    t0 = time.perf_counter()
    g = gm.GroundPart.decode(part(a.region, a.tile, "ground.bin"))
    t1 = time.perf_counter()
    axis_x = terrain.min_x + np.arange(0, terrain.h.shape[1], 3) * terrain.spacing
    axis_z = terrain.min_z + np.arange(0, terrain.h.shape[0], 3) * terrain.spacing
    m = gm.mesh(g, terrain.sample, axis_x, axis_z)
    t2 = time.perf_counter()
    flat = m.cls != gm.WALL
    pilot_soup = gm.Soup(m.verts, m.tris[flat])
    cls_at = np.full(len(pts), -1)
    tree = shapely.STRtree(shapely.polygons(m.verts[m.tris[flat]][:, :, [0, 2]]))
    pi, ti = tree.query(shapely.points(pts), predicate="intersects")
    cls_at[pi] = m.cls[flat][ti]
    ph = pilot_soup.heights(pts, nearest=False)
    # Fidelity: the pilot surface against today's surface of the same kind at the same point
    # (road faces vs the road meshes, sidewalk/path faces vs the sidewalk meshes).
    rv, rf = surfaces(glb, ("roads_",))
    wv, wf = surfaces(glb, ("sidewalks_",))
    same = np.full(len(pts), np.nan)
    for name, (v, f) in (("road", (rv, rf)), ("sidewalk", (wv, wf)), ("path", (wv, wf))):
        sel = cls_at == gm.CLASSES.index(name)
        if sel.any() and len(f):
            c = v[f].mean(axis=1)
            f = f[np.abs(c[:, 1] - terrain.sample(c[:, 0], c[:, 2])) < LAYER0]
            same[sel] = gm.Soup(v, f).heights(pts[sel], nearest=False)
    dev = (ph - same)[np.isfinite(ph - same)]
    in_hole = cls_at == -1
    terrain_cls = np.isin(cls_at, [gm.CLASSES.index(c) for c in gm.CLASSES if c not in gm.DECIDED and c != "hole"])
    dev_top = ph - top  # against today's topmost surface (includes the priority decisions)
    walls = m.verts[m.tris[~flat]]
    wall_h = walls[:, :, 1].max(axis=1) - walls[:, :, 1].min(axis=1) if len(walls) else np.zeros(0)
    counts = {gm.CLASSES[c] if c < len(gm.CLASSES) else "wall": int(k)
              for c, k in zip(*np.unique(m.cls, return_counts=True))}
    out["pilot"] = {
        "triangles": int(len(m.tris)), "triangles_by_class": counts, "vertices_mesh": int(len(m.verts)),
        "arrangement_vertices": int(len(g.xz)), "faces": int(len(g.faces)),
        "decode_s": round(t1 - t0, 3), "mesh_s": round(t2 - t1, 2), "mesh_stats": m.stats,
        "same_class_samples": int(len(dev)),
        "same_class_dev_p50_m": pct(np.abs(dev), 50), "same_class_dev_p99_m": pct(np.abs(dev), 99),
        "same_class_dev_max_m": round(float(np.abs(dev).max()), 3) if len(dev) else 0.0,
        "same_class_off_by_gt5cm": int((np.abs(dev) > 0.05).sum()),
        "same_class_by_class": {name: {"samples": int(ok.sum()), "p99_m": pct(np.abs(d[ok]), 99),
                                       "off_by_gt5cm": int((np.abs(d[ok]) > 0.05).sum())}
                                for name in sorted(gm.DECIDED)
                                for d in [ph - same] for ok in [np.isfinite(d) & (cls_at == gm.CLASSES.index(name))]},
        "vs_topmost_above_by_gt5cm": int((dev_top[~in_hole] > 0.05).sum()),
        "vs_topmost_below_by_gt5cm": int((dev_top[~in_hole] < -0.05).sum()),
        "surface_samples_in_portal_holes": int(in_hole.sum()),
        "surface_samples_meshed_as_terrain": int(terrain_cls.sum()),
        "wall_height_p50_m": pct(wall_h, 50), "wall_height_max_m": round(float(wall_h.max()), 3) if len(wall_h) else 0,
        "bytes_ground_zst": entry["ground.bin"]["size"], "bytes_ground_raw": entry["ground.bin"]["raw_size"],
        "worst": [{"x": round(float(pts[i, 0]), 1), "z": round(float(pts[i, 1]), 1),
                   "dev_m": round(float(ph[i] - same[i]), 3), "class": gm.CLASSES[cls_at[i]]}
                  for i in np.argsort(-np.nan_to_num(np.abs(ph - same)))[:12]],
    }
    out["edge"] = edge_conformance(g, terrain)
    print(json.dumps(out, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))
    if a.plot:
        ok = np.isfinite(ph - same)
        plot(a.plot, pts[ok], (ph - same)[ok], gap, ring, quad)
    return 0


def plot(path: str, pts, dev, gap, ring, quad) -> None:
    """Two maps side by side (2 m pixels): today's surface edge minus LOD 0 terrain (+-0.5 m),
    the pilot ground minus the decided surface (+-0.1 m); blue below, red above."""
    from PIL import Image
    x0, z0, x1, z1 = quad.bounds
    w, hgt = int((x1 - x0) / 2) + 1, int((z1 - z0) / 2) + 1

    def panel(p, v, lim):
        img = np.full((hgt, w, 3), 255, np.uint8)
        c = np.clip(v / lim, -1, 1)
        rgb = np.stack([np.where(c > 0, 255, 255 * (1 + c)), 255 * (1 - np.abs(c)), np.where(c < 0, 255, 255 * (1 - c))], -1)
        ix = np.clip(((p[:, 0] - x0) / 2).astype(int), 0, w - 1)
        iz = np.clip(((p[:, 1] - z0) / 2).astype(int), 0, hgt - 1)
        order = np.argsort(np.abs(c))  # the largest deviations on top
        img[iz[order], ix[order]] = rgb[order].astype(np.uint8)
        return img

    Image.fromarray(np.hstack([panel(ring, gap, 0.5), np.zeros((hgt, 8, 3), np.uint8),
                               panel(pts, dev, 0.1)])).save(path)


if __name__ == "__main__":
    sys.exit(main())
