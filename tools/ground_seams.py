"""Check the tile edges of a region's ground parts (ADR 0018 stage 3, docs/ground.md "Tile edges").

Usage: python tools/ground_seams.py <region dir> [--json out.json] [--no-mesh] [--jobs N]

Per edge shared by two tiles with ground.bin: the vertex counts on both sides (equal) and the
largest 3D distance between matching vertices, at their lowest and highest face height (expect
<= 1.5 mm: both are the same decided points, snapped to each tile's millimetre lattice). Per tile
(unless --no-mesh): the reference mesh's cracks and non-manifold edges (expect 0).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import zstandard

from omniabus_importer import ground_mesh as gm
from omniabus_importer import ground_seams, heightfield
from omniabus_importer.grid import TileId
from omniabus_importer.tile_build import Terrain

LIMIT = 1.5e-3  # m


def part(region: Path, key: str, name: str) -> bytes:
    return zstandard.ZstdDecompressor().decompress((region / key / f"{name}.zst").read_bytes())


def mesh_stats(region: Path, key: str) -> dict:
    t0 = time.perf_counter()
    meta = json.loads(part(region, key, "tile.json"))
    tm = meta["terrain"]
    q = heightfield.unpack((region / key / "terrain.bin.zst").read_bytes(), tm["width"], tm["depth"])
    terrain = Terrain(heightfield.decode(q, tm["offset"], tm["step"]), tm["spacing"], tm["min_x"], tm["min_z"])
    g = gm.GroundPart.decode(part(region, key, "ground.bin"))
    axis = terrain.min_x + np.arange(0, terrain.h.shape[1], 3) * terrain.spacing
    axis_z = terrain.min_z + np.arange(0, terrain.h.shape[0], 3) * terrain.spacing
    m = gm.mesh(g, terrain.sample, axis, axis_z)
    explicit = all(gm.HEIGHTFIELD not in h for h in ground_seams.edge_vertices(g).values())
    return {"tile": key, "cracks": m.stats["cracks"], "nonmanifold_edges": m.stats["nonmanifold_edges"],
            "edge_heights_explicit": explicit, "triangles": len(m.tris), "s": round(time.perf_counter() - t0, 1)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("region", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--no-mesh", action="store_true", help="skip the per-tile reference mesh")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    man = json.loads((a.region / "manifest.json").read_text())
    keys = [k for k, t in man["tiles"].items() if "ground.bin" in t["parts"]]
    if not keys:
        sys.exit(f"{a.region}: no tile has ground.bin")
    parts = {TileId.parse(k): gm.GroundPart.decode(part(a.region, k, "ground.bin")) for k in keys}
    report = ground_seams.seam_report(parts)
    out = {"region": str(a.region), "tiles": len(keys), "shared_edges": report["shared_edges"],
           "count_mismatch": report["count_mismatch"], "max_delta_mm": round(report["max_delta"] * 1e3, 3),
           "edge_vertices": sum(sum(e["counts"]) for e in report["edges"]) // 2,
           "edges": report["edges"]}
    ok = report["count_mismatch"] == 0 and report["max_delta"] <= LIMIT
    if not a.no_mesh:
        with ProcessPoolExecutor(a.jobs) as ex:
            tiles = list(ex.map(mesh_stats, [a.region] * len(keys), keys))
        out["mesh"] = tiles
        out["cracks"] = sum(t["cracks"] for t in tiles)
        out["nonmanifold_edges"] = sum(t["nonmanifold_edges"] for t in tiles)
        ok = ok and out["cracks"] == 0 and out["nonmanifold_edges"] == 0 and all(t["edge_heights_explicit"] for t in tiles)
    out["ok"] = ok
    if a.json:
        a.json.write_text(json.dumps(out, indent=1))
    summary = {k: v for k, v in out.items() if k not in ("edges", "mesh")}
    print(json.dumps(summary, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
