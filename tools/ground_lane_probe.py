"""Probe the ground under a region's bus routes (ADR 0018): every metre along each route, on the
route line and LANE m to either side, which ground.bin face lies there.

Usage: python tools/ground_lane_probe.py <region dir> [--lane 1.2] [--step 1.0] [--json out.json]

The route pieces of tile.json are joined in piece order per route; each sample (a 3D point in the
owning tile's frame) is looked up in every tile's ground faces (via ECEF, so a sample a little past
its tile's quad still finds the neighbour's face). A sample on no face, or only on a `hole` at the
ground, is a gap (the bus would fall through). A sample on a hole more than 2 m under the tile's
heightfield is in a tunnel (`in_tube`, the portal hole lies above it); samples on bridges find the
ground below and count as `off_ground` (> 2 m from the face's explicit heights).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import shapely
import zstandard

from omniabus_importer import ground_mesh as gm
from omniabus_importer import heightfield
from omniabus_importer.geo import geodetic_to_ecef, ecef_to_geodetic
from omniabus_importer.grid import TileId
from omniabus_importer.tile_build import Terrain

SEAM = 0.005  # m
OFF_GROUND = 2.0  # m: a sample this far above (or below) the face it finds is on a deck or in a tube


def part(region: Path, key: str, name: str) -> bytes:
    return zstandard.ZstdDecompressor().decompress((region / key / f"{name}.zst").read_bytes())


class TileFaces:
    def __init__(self, tile: TileId, g: gm.GroundPart, terrain: Terrain):
        self.tile, self.frame, self.terrain = tile, tile.frame(), terrain
        self.polys = np.array([g.polygon(f) for f in g.faces], dtype=object)
        self.cls = np.array([f.cls for f in g.faces])
        self.tree = shapely.STRtree(self.polys)
        # A rough face height (its explicit ring heights, else none) for the on-ground test.
        self.h = np.array([np.median(np.concatenate(f.heights)[np.concatenate(f.heights) != gm.HEIGHTFIELD]) * gm.QUANT
                           if (np.concatenate(f.heights) != gm.HEIGHTFIELD).any() else np.nan for f in g.faces])

    def lookup(self, ecef: np.ndarray):
        lon, lat, h = ecef_to_geodetic(ecef[:, 0], ecef[:, 1], ecef[:, 2])
        p = self.frame.to_godot(lon, lat, h)
        # Within 5 mm: a sample right on a tile edge may fall in the millimetre between the two
        # tiles' snapped vertices.
        pi, fi = self.tree.query(shapely.points(p[:, 0], p[:, 2]), predicate="dwithin", distance=SEAM)
        return pi, fi, p


def load_terrain(region: Path, key: str) -> Terrain:
    tm = json.loads(part(region, key, "tile.json"))["terrain"]
    q = heightfield.unpack((region / key / "terrain.bin.zst").read_bytes(), tm["width"], tm["depth"])
    return Terrain(heightfield.decode(q, tm["offset"], tm["step"]), tm["spacing"], tm["min_x"], tm["min_z"])


def resample(points: np.ndarray, step: float):
    d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points[:, [0, 2]], axis=0), axis=1))])
    if d[-1] <= 0:
        return np.zeros((0, 3)), np.zeros((0, 2)), d[-1]
    s = np.arange(0.0, d[-1], step)
    pts = np.column_stack([np.interp(s, d, points[:, k]) for k in range(3)])
    seg = np.clip(np.searchsorted(d, s, side="right") - 1, 0, len(points) - 2)
    t = points[seg + 1][:, [0, 2]] - points[seg][:, [0, 2]]
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    return pts, np.column_stack([-t[:, 1], t[:, 0]]), d[-1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("region", type=Path)
    ap.add_argument("--lane", type=float, default=1.2)
    ap.add_argument("--step", type=float, default=1.0)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    man = json.loads((a.region / "manifest.json").read_text())
    tiles, pieces = {}, {}
    for key, entry in man["tiles"].items():
        if "ground.bin" in entry["parts"]:
            tiles[key] = TileFaces(TileId.parse(key), gm.GroundPart.decode(part(a.region, key, "ground.bin")),
                                   load_terrain(a.region, key))
        for r in json.loads(part(a.region, key, "tile.json"))["routes"]:
            pieces.setdefault((r["osm_relation"], r.get("name", "")), []).append((r["piece"], key, np.asarray(r["points"], float)))
    if not tiles:
        sys.exit(f"{a.region}: no tile has ground.bin")
    hole = gm.CLASSES.index("hole")
    out = {"region": str(a.region), "lane": a.lane, "step": a.step, "routes": []}
    ok = True
    for (rel, name), ps in sorted(pieces.items()):
        start, rows = 0.0, {"relation": rel, "name": name, "samples": 0, "gaps": [], "off_ground": 0, "in_tube": 0, "classes": {}}
        for _, key, pts in sorted(ps):
            s_pts, normal, length = resample(pts, a.step)
            if not len(s_pts):
                continue
            f = TileId.parse(key).frame()
            for off in (-a.lane, 0.0, a.lane):
                q = s_pts.copy()
                q[:, 0] += normal[:, 0] * off
                q[:, 2] += normal[:, 1] * off
                lon, lat, h = f.godot_to_geodetic(q)
                ecef = np.column_stack(geodetic_to_ecef(lon, lat, h))
                best = np.full(len(q), -1)
                dy = np.full(len(q), np.inf)
                below = np.zeros(len(q), bool)  # far under the heightfield where a hole was found: in a tube
                for tf in tiles.values():
                    pi, fi, p = tf.lookup(ecef)
                    if len(pi):
                        under = tf.terrain.sample(p[pi, 0], p[pi, 2]) - p[pi, 1] > OFF_GROUND
                        below[pi[(tf.cls[fi] == hole) & under]] = True
                    for i, k in zip(pi.tolist(), fi.tolist()):
                        d = abs(p[i, 1] - tf.h[k]) if np.isfinite(tf.h[k]) else 0.0
                        if best[i] < 0 or best[i] == hole or (tf.cls[k] != hole and d < dy[i]):
                            best[i], dy[i] = tf.cls[k], d
                rows["samples"] += len(q)
                for c, n in zip(*np.unique(best, return_counts=True)):
                    nm = gm.CLASSES[c] if c >= 0 else "none"
                    rows["classes"][nm] = rows["classes"].get(nm, 0) + int(n)
                tube = (best == hole) & below
                rows["in_tube"] += int(tube.sum())
                bad = (best < 0) | ((best == hole) & ~tube)
                on = dy <= OFF_GROUND
                rows["off_ground"] += int((~on & ~bad).sum())
                for i in np.nonzero(bad)[0].tolist():
                    rows["gaps"].append({"at_m": round(start + i * a.step, 1), "offset": off, "tile": key,
                                         "tile_xyz": [round(float(v), 2) for v in q[i]],
                                         "class": "hole" if best[i] == hole else "none"})
            start += length
        rows["length_m"] = round(start, 1)
        rows["gap_count"] = len(rows["gaps"])
        ok = ok and not rows["gaps"]
        out["routes"].append(rows)
    out["ok"] = ok
    if a.json:
        a.json.write_text(json.dumps(out, indent=1))
    for r in out["routes"]:
        print(json.dumps({k: v for k, v in r.items() if k != "gaps"} | {"first_gaps": r["gaps"][:5]}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
