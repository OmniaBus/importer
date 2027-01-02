"""Tunnel tube scan: decide one z11 cell up to its tunnel tubes and list the tube pieces that look
wrong, as JSON (one cell per process; `run` starts several cells side by side).

    python tools/tunnel_scan.py scan --cell 11/1105/709 --pbf cell.osm.pbf --dem cell.tif \\
        --geoid at_bev_GEOID_GRS80_Oesterreich.tif --json scan-1105-709.json
    python tools/tunnel_scan.py run --data DIR --out DIR --jobs 2 11/1104/708 11/1105/709 ...
        (DIR holds cell-<x>-<y>.osm.pbf and dem-<x>-<y>.tif per cell, plus --geoid)
    python tools/tunnel_scan.py report scan-*.json [--worst 30]
    python tools/tunnel_scan.py compare --before b-*.json --after a-*.json

Run it with the importer to test on the path (`PYTHONPATH=<checkout>/src`): the scan uses whatever
`omniabus_importer` it imports, so the same tool scans main and a branch. It runs `build-tiles`
for one tile of the cell (every build decides the whole cell, docs/routes.md) and stops right
after `structures.build_tubes`, so a cell takes minutes, not the full build.

Per tube piece (culverts left out) the issues are:
- `roof_above_surface`: the roof (crown + shell) stands above the natural ground (DEM, lowest of
  the centreline and both walls) further than PORTAL_ZONE from any portal; covered roads at grade
  (boxes the cover fill buries on purpose) are left out. Value = most metres above.
- `steep`: the floor climbs more than STEEP between two points.
- `step` (informational): the same in a piece of one step between two cuts, where a merged tube
  changes what it holds (a lower or higher carriageway comes in) and its floor and roof step.
- `deep`: more than DEEP of ground over the roof (informational: a deep motorway tunnel is fine).
- `twisted`: the centreline crosses itself or turns back.
- `bloated`: a rail or path tube much wider/higher than what it carries (merged too far).
- `tiny`: shorter than 0.5 m.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

MATCH = 50.0  # m between one way's defect pieces in two runs that are taken as the same (compare)
PORTAL_ZONE = 40.0  # m around a portal where the tube rises out of the ground by design
STEEP = 0.10  # floor grade
DEEP = 60.0  # m of ground over the roof
SHELL = 0.5  # m, structures.TUBE_SHELL
NOMINAL_H = {0: 5.5, 1: 6.5, 2: 2.7}  # structures.TUBE_HEIGHT by carries
CARRIES = {0: "road", 1: "rail", 2: "path", 3: "mixed", 4: "water"}
INFO_ONLY = {"deep", "step"}  # issues that do not count as a defect
STEP_PIECE = 2.5  # m: the longest piece of one step (stations of a bore are <= 2 m apart)


class _Done(Exception):
    pass


def _issues(t, ground, portals: np.ndarray, at_grade: bool) -> tuple[dict, dict]:
    """(issues, measures) of one tube piece."""
    from shapely.geometry import LineString
    p = np.asarray(t.pts, float)
    y = np.asarray(t.y, float)
    seg = np.diff(p, axis=0)
    ds = np.linalg.norm(seg, axis=1)
    length = float(ds.sum())
    issues, m = {}, {"length": round(length, 1)}
    if len(p) >= 2 and not LineString(p).is_simple:
        issues["twisted"] = 1.0
    if len(seg) >= 2:
        u = seg / np.maximum(ds[:, None], 1e-9)
        dots = (u[1:] * u[:-1]).sum(axis=1)
        ok = (ds[1:] > 0.05) & (ds[:-1] > 0.05)
        if ok.any() and dots[ok].min() < -0.5:
            issues["twisted"] = round(float(-dots[ok].min()), 3)
    good = ds > 0.5
    if good.any():
        slope = float(np.max(np.abs(np.diff(y)[good] / ds[good])))
        m["max_grade"] = round(slope, 3)
        if slope > STEEP:
            # A piece of one step at a cut (not a short tube of its own) is where a merged tube changes what it
            # holds (a lower or higher carriageway comes in): its floor and roof step there by design.
            # (Short: a straight piece of a tube up to TUNNEL_STEP long has two points, too.)
            one_step = len(p) == 2 and length <= STEP_PIECE and not (t.portal_start and t.portal_end)
            issues["step" if one_step else "steep"] = round(slope, 3)
    if t.carries != 0 and (t.height > max(NOMINAL_H.get(t.carries, 6.5) * 1.5, 9.0) or t.width > 30.0):
        issues["bloated"] = round(float(max(t.height, t.width)), 1)
    if length < 0.5:
        issues["tiny"] = round(length, 2)
    tg = np.gradient(p, axis=0) if len(p) >= 2 else np.zeros_like(p)
    tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-9)
    nl = np.column_stack([-tg[:, 1], tg[:, 0]])
    half = t.width / 2 + SHELL
    g = np.minimum.reduce([ground(q[:, 0], q[:, 1]) for q in (p, p + nl * half, p - nl * half)])
    crown = y + t.height + SHELL
    far = np.ones(len(p), bool)
    if len(portals):
        d = np.min(np.linalg.norm(p[:, None, :] - portals[None, :, :], axis=2), axis=1)
        far = d > PORTAL_ZONE
    m["profile"] = dict(floor=np.round(y, 2).tolist(), crown=np.round(crown, 2).tolist(), ground=np.round(g, 2).tolist(),
                        s=np.round(np.concatenate([[0.0], np.cumsum(ds)]), 1).tolist())
    if far.any():
        above = crown - g
        k = int(np.argmax(np.where(far, above, -np.inf)))
        m["roof_above_max"] = round(float(above[k]), 2)
        m["roof_above_at"] = k
        if not at_grade and above[k] > 0.0:
            issues["roof_above_surface"] = round(float(above[k]), 2)
            # the stretch (m) over which it stands above
            run = far & (above > 0.0)
            m["above_length"] = round(float(ds[(run[1:] & run[:-1])].sum()), 1)
        cover = float(np.min((g - crown)[far]))
        if cover > DEEP:
            issues["deep"] = round(cover, 1)
    return issues, m


def scan_tubes(ways, tubes, ground, frame) -> dict:
    """The scan result of one build: every tube piece with its issues."""
    covered = {i for w in ways if w.tunnel == "covered" for i in [w.osm_id, *(w.way_ids or [])]}
    kinds = {}
    for w in ways:
        if w.tunnel:
            for i in [w.osm_id, *(w.way_ids or [])]:
                kinds[i] = dict(carries=CARRIES.get(w.carries, w.carries),
                                kind=w.tags.get("highway") or w.tags.get("railway") or w.tags.get("waterway"),
                                service=w.tags.get("service"), layer=w.layer, level=w.tags.get("level"),
                                name=w.tags.get("name") or w.tags.get("tunnel:name"),
                                chain=[int(v) for v in (w.way_ids or [w.osm_id])])
    portals = np.array([q for t in tubes if t.carries != 4
                        for q, on in ((t.pts[0], t.portal_start), (t.pts[-1], t.portal_end)) if on])
    portals = portals.reshape(-1, 2)
    pieces = []
    for t in tubes:
        if t.carries == 4:  # culverts
            continue
        issues, m = _issues(t, ground, portals, t.osm_id in covered)
        p, y = np.asarray(t.pts, float), np.asarray(t.y, float)
        k = m.pop("roof_above_at", len(p) // 2) if "roof_above_surface" in issues else len(p) // 2
        lon, lat, _ = frame.godot_to_geodetic(np.array([p[k, 0], float(y[k]), p[k, 1]]))
        km = len(p) // 2
        lonm, latm, _ = frame.godot_to_geodetic(np.array([p[km, 0], float(y[km]), p[km, 1]]))
        lon0, lat0, _ = frame.godot_to_geodetic(np.array([p[0, 0], float(y[0]), p[0, 1]]))
        lon1, lat1, _ = frame.godot_to_geodetic(np.array([p[-1, 0], float(y[-1]), p[-1, 1]]))
        pieces.append(dict(osm_id=int(t.osm_id), carries=CARRIES.get(t.carries, t.carries),
                           way=kinds.get(t.osm_id), width=round(float(t.width), 1), height=round(float(t.height), 1),
                           portals=[bool(t.portal_start), bool(t.portal_end)],
                           at=[round(float(lat), 5), round(float(lon), 5)],
                           mid=[round(float(latm), 6), round(float(lonm), 6)],
                           ends=[[round(float(lat0), 5), round(float(lon0), 5)],
                                 [round(float(lat1), 5), round(float(lon1), 5)]],
                           floor=[round(float(y.min()), 2), round(float(y.max()), 2)],
                           issues=issues, **{k: v for k, v in m.items() if k != "profile"}))
        if issues:
            pieces[-1]["profile"] = m["profile"]
    return dict(pieces=pieces, ways=len(kinds))


CHUNK = 32  # m, ground chunks of a dump (1 m samples)
DUMP_REACH = 80.0  # m around every tunnel way where a dump keeps the ground


def _ground_chunks(ways, ground) -> dict:
    """The ground at 1 m around the tunnel ways, in CHUNK x CHUNK m chunks ((i, j) -> (CHUNK+1)^2)."""
    keys = set()
    for w in ways:
        if not w.tunnel:
            continue
        lo = np.floor((w.pts.min(axis=0) - DUMP_REACH) / CHUNK).astype(int)
        hi = np.floor((w.pts.max(axis=0) + DUMP_REACH) / CHUNK).astype(int)
        for i in range(lo[0], hi[0] + 1):
            for j in range(lo[1], hi[1] + 1):
                c = (np.array([i, j]) + 0.5) * CHUNK
                d = np.min(np.linalg.norm(w.pts - c, axis=1))
                if d <= DUMP_REACH + CHUNK:
                    keys.add((i, j))
    g = np.arange(CHUNK + 1, dtype=float)
    out = {}
    for i, j in sorted(keys):
        xx, zz = np.meshgrid(i * CHUNK + g, j * CHUNK + g)  # rows: z
        out[(i, j)] = np.asarray(ground(xx.ravel(), zz.ravel()), np.float32).reshape(xx.shape)
    return out


class ChunkGround:
    """Bilinear ground from a dump's chunks (nan outside them)."""

    def __init__(self, chunks):
        self.chunks = chunks

    def __call__(self, x, z):
        x, z = np.asarray(x, float), np.asarray(z, float)
        shape = np.broadcast(x, z).shape
        x, z = np.broadcast_to(x, shape).ravel(), np.broadcast_to(z, shape).ravel()
        i, j = np.floor(x / CHUNK).astype(int), np.floor(z / CHUNK).astype(int)
        out = np.full(x.shape, np.nan)
        for key in set(zip(i.tolist(), j.tolist())):
            c = self.chunks.get(key)
            if c is None:
                continue
            m = (i == key[0]) & (j == key[1])
            fx, fz = x[m] - key[0] * CHUNK, z[m] - key[1] * CHUNK
            c0, r0 = np.clip(np.floor(fx).astype(int), 0, CHUNK - 1), np.clip(np.floor(fz).astype(int), 0, CHUNK - 1)
            tx, tz = fx - c0, fz - r0
            top = c[r0, c0] * (1 - tx) + c[r0, c0 + 1] * tx
            bot = c[r0 + 1, c0] * (1 - tx) + c[r0 + 1, c0 + 1] * tx
            out[m] = top * (1 - tz) + bot * tz
        if np.isnan(out).any():
            raise ValueError(f"{int(np.isnan(out).sum())} ground samples outside the dump")
        return out.reshape(shape) if shape else float(out[0])


def _write(a, cell, tile, frame, result, holes, cuttings, t0) -> None:
    w, so, e, n = cell.bounds()
    for p in result["pieces"]:
        # a piece in the cell's margin belongs to the neighbour cell (decided there for its tiles)
        mid = p["mid"]
        p["in_cell"] = bool(w <= mid[1] < e and so <= mid[0] < n)
    out = dict(cell=str(cell), tile=tile, code=os.environ.get("TUNNEL_SCAN_CODE", ""),
               seconds=round(time.time() - t0), holes=holes, cuttings=cuttings, **result)
    Path(a.json).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"{cell}: {len(out['pieces'])} tube pieces, "
          f"{sum(1 for p in out['pieces'] if defect(p) and p['in_cell'])} with defects in the cell "
          f"({out['seconds']} s) -> {a.json}")


def cmd_scan(a) -> int:
    from omniabus_importer import cli, structures, tile_build
    from omniabus_importer.grid import TileId
    z, x, y = (int(v) for v in a.cell.split("/"))
    cell = TileId(z, x, y)
    k = 14 - z
    tile = f"14/{(x << k) + (1 << k) // 2}/{(y << k) + (1 << k) // 2}"
    seen = {}
    orig_surface, orig_tubes = tile_build.Surface, structures.build_tubes

    class Surface(orig_surface):
        def __init__(self, work, *args, **kw):
            super().__init__(work, *args, **kw)
            seen["frame"] = work

    def build_tubes(ways, ground, spacing=1.6, *more):
        res = orig_tubes(ways, ground, spacing, *more)
        seen["result"] = scan_tubes(ways, res[0], ground, seen["frame"])
        seen["holes"] = len(res[1])
        seen["cuttings"] = len(res[2])
        if a.dump:
            import pickle
            tunnels = [w for w in ways if w.tunnel]
            with open(a.dump, "wb") as f:
                pickle.dump(dict(cell=a.cell, tile=tile, frame=seen["frame"], spacing=spacing, ways=tunnels, over=more[0] if more else (),
                                 chunks=_ground_chunks(tunnels, ground)), f)
        raise _Done

    tile_build.Surface, structures.build_tubes = Surface, build_tubes
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="tunnel-scan-") as tmp:
        try:
            cli.main(["build-tiles", "--pbf", a.pbf, "--dem", a.dem, "--geoid", a.geoid, "--min-dem-coverage", "0",
                      "--tile", tile, "--out", str(Path(tmp) / "out")])
        except _Done:
            pass
    if "result" not in seen:
        print(f"error: the build of {a.cell} ended before its tubes", file=sys.stderr)
        return 1
    _write(a, cell, tile, seen["frame"], seen["result"], seen["holes"], seen["cuttings"], t0)
    return 0


def cmd_replay(a) -> int:
    """Run `structures.build_tubes` (of the importer on the path) on a dump's decided tunnel ways:
    seconds instead of a cell build; profile changes upstream of build_tubes need a real scan."""
    import pickle

    from omniabus_importer import structures
    from omniabus_importer.grid import TileId
    with open(a.dump, "rb") as f:
        d = pickle.load(f)
    ground = ChunkGround(d["chunks"])
    t0 = time.time()
    tubes, holes, cuttings = structures.build_tubes(d["ways"], ground, d["spacing"], d.get("over", ()), print)
    result = scan_tubes(d["ways"], tubes, ground, d["frame"])
    z, x, y = (int(v) for v in d["cell"].split("/"))
    _write(a, TileId(z, x, y), d["tile"], d["frame"], result, len(holes), len(cuttings), t0)
    return 0


def cmd_run(a) -> int:
    """Scan several cells, `--jobs` at a time (each process holds one cell: a few GB)."""
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = list(a.cells)
    running: list[tuple[str, subprocess.Popen]] = []
    failed = 0
    while todo or running:
        while todo and len(running) < a.jobs:
            c = todo.pop(0)
            _, x, y = c.split("/")
            log = open(out / f"{a.tag}-{x}-{y}.log", "w")
            cmd = [sys.executable, __file__, "scan", "--cell", c, "--pbf", str(data / f"cell-{x}-{y}.osm.pbf"),
                   "--dem", str(data / f"dem-{x}-{y}.tif"), "--geoid", a.geoid,
                   "--json", str(out / f"{a.tag}-{x}-{y}.json")] + \
                (["--dump", str(out / f"{a.tag}-{x}-{y}.pkl")] if a.dump else [])
            running.append((c, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)))
        time.sleep(2)
        for c, pr in list(running):
            if pr.poll() is not None:
                running.remove((c, pr))
                failed += pr.returncode != 0
                print(f"{c}: exit {pr.returncode}", flush=True)
    return 1 if failed else 0


def defect(p) -> bool:
    return any(k not in INFO_ONLY for k in p["issues"])


def load(files, all_cells: bool = False) -> list[dict]:
    """The pieces of scans (only those each cell owns, unless `all_cells`)."""
    out = []
    for f in files:
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        for p in d["pieces"]:
            if p.get("in_cell", True) or all_cells:
                p["cell"] = d["cell"]
                out.append(p)
    return out


def counts(pieces) -> dict:
    c = collections.Counter()
    for p in pieces:
        for k in p["issues"]:
            c[k] += 1
    return dict(pieces=len(pieces), defects=sum(1 for p in pieces if defect(p)), **dict(sorted(c.items())))


def _score(p) -> float:
    i = p["issues"]
    return max(i.get("roof_above_surface", 0.0), 20 * i.get("steep", 0.0), 10 * bool(i.get("twisted")),
               i.get("bloated", 0.0) / 3)


def line(p) -> str:
    w = p.get("way") or {}
    iss = ", ".join(f"{k} {v}" for k, v in p["issues"].items())
    extra = f" over {p['above_length']} m" if "above_length" in p else ""
    return (f"{p['at'][0]:.5f},{p['at'][1]:.5f}  way {p['osm_id']} {p['carries']}/{w.get('kind')}"
            f"{'/' + w['service'] if w.get('service') else ''} L{p['length']} w{p['width']} h{p['height']} "
            f"portals {''.join('P' if v else '-' for v in p['portals'])}: {iss}{extra}"
            f"{'  (' + w['name'] + ')' if w.get('name') else ''}")


def cmd_report(a) -> int:
    pieces = load(a.files)
    print(json.dumps(counts(pieces)))
    for p in sorted((p for p in pieces if p["issues"]), key=lambda p: -_score(p))[:a.worst]:
        print("  " + line(p))
    return 0


def cmd_compare(a) -> int:
    b, f = load(a.before), load(a.after)
    print("before", json.dumps(counts(b)))
    print("after ", json.dumps(counts(f)))

    # A defect of one way in both runs is the same when the two pieces overlap or lie within MATCH
    # of each other (a piece may be cut differently, or its worst point move along it).
    def seg(p):
        pts = [p["ends"][0], p["mid"], p["ends"][1]]
        return [((q[1] - pts[0][1]) * 74_000, (q[0] - pts[0][0]) * 111_000) for q in pts], pts[0]

    def near(p, q):
        if p["osm_id"] != q["osm_id"]:
            return False
        from shapely.geometry import LineString
        a, o = seg(p)
        bq = [((x[1] - o[1]) * 74_000, (x[0] - o[0]) * 111_000) for x in [q["ends"][0], q["mid"], q["ends"][1]]]
        return LineString(a).distance(LineString(bq)) <= MATCH
    bd, fd = [p for p in b if defect(p)], [p for p in f if defect(p)]
    # gone / new: no defect of the other run near it at all (a piece cut in two, or two merged,
    # is neither); pairs (nearest) for the changed values
    gone = [q for q in bd if not any(near(p, q) for p in fd)]
    new = [p for p in fd if not any(near(p, q) for q in bd)]
    pairs = []
    for p in fd:
        cand = [q for q in bd if near(p, q)]
        if cand:
            q = min(cand, key=lambda q: abs(q["mid"][0] - p["mid"][0]) + abs(q["mid"][1] - p["mid"][1]))
            pairs.append((q, p))
    print(f"defects gone: {len(gone)}, new: {len(new)}, in both: {len(fd) - len(new)}")
    for p in new:
        print("  NEW " + line(p))
    for q, p in pairs:
        if q["issues"] != p["issues"]:
            print(f"  CHANGED {q['issues']} -> " + line(p))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("scan")
    p.add_argument("--cell", required=True, help="z11 cell, e.g. 11/1105/709")
    p.add_argument("--pbf", required=True)
    p.add_argument("--dem", required=True)
    p.add_argument("--geoid", required=True)
    p.add_argument("--json", required=True)
    p.add_argument("--dump", help="also pickle the decided tunnel ways + the ground around them (for replay)")
    p.set_defaults(func=cmd_scan)
    p = sub.add_parser("replay")
    p.add_argument("--dump", required=True)
    p.add_argument("--json", required=True)
    p.set_defaults(func=cmd_replay)
    p = sub.add_parser("run")
    p.add_argument("cells", nargs="+")
    p.add_argument("--data", required=True, help="dir with cell-<x>-<y>.osm.pbf and dem-<x>-<y>.tif")
    p.add_argument("--geoid", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tag", default="scan")
    p.add_argument("--jobs", type=lambda v: max(1, int(v)), default=2, help="cells at a time (at least 1)")
    p.add_argument("--dump", action="store_true", help="write <tag>-<x>-<y>.pkl dumps for replay")
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("report")
    p.add_argument("files", nargs="+")
    p.add_argument("--worst", type=int, default=40)
    p.set_defaults(func=cmd_report)
    p = sub.add_parser("compare")
    p.add_argument("--before", nargs="+", required=True)
    p.add_argument("--after", nargs="+", required=True)
    p.set_defaults(func=cmd_compare)
    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
