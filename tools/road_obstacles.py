"""What stands in the carriageways of a built region: geometry above the road surface, away from the
road's own edges, as JSON with height and collision told apart.

    python tools/road_obstacles.py <region dir> [--json out.json] [--jobs 4] [--routes] [--worst 20]
                                   [--step 0.15] [tile ...]

Every finding says where it is: `route`: within ROUTE_REACH of a bus route's line (the middle of the
road); `lane`: inside the strip a bus on a route sweeps, LANE_HALF to either side of the middle of
the lane it drives in (`lane_offsets` of tile.json), at the height of the route there. Only a `lane`
finding stops a bus: on a wide road the lane is further out than ROUTE_REACH, and much of what is near
a route stands on a driveway beside it. Place and height are those of the highest part in the lane, if
any is higher than `--step`. Tram routes do not count (`bus_routes`; the command names them on stderr). Limit: a tile knows only
the routes inside it, so a lane that lies just across the tile edge from its line is not seen there.

`--routes` / `--lanes`: count and list only these. Exit code 1 if anything solid is higher than `--step`.

Kinds:
- `slit`: a gap narrower than SLIT in the road's ground faces, filled by a sliver of another face.
  Where that sliver reaches the kerb its vertices are pinned to the sidewalk or wall top and the
  game stands a wall across the lane. `height` = that wall's height, 0 = flush (invisible).
- `bare`: a non-road ground face under a road triangle that is drawn as a `roads_elevated_*` mesh
  at the same level: the ground shows through the road; one finding per connected patch.
  `height` = the face above the road. A `hole` face is not meshed: nothing there.
- `building`, `support`, `parapet`: these inside the carriageway, between `--step` and BUS_HEIGHT
  above a road surface there. `height` = the highest such point.

`collision`: whether the game collides with it. The ground's walls and faces are the collision mesh
themselves (LOD 0); buildings and structures collide too. A flush slit has none.

Not looked at: street furniture, trees, lamps and signs (points placed beside the road by their own
rules), tunnel walls (tunnel_scan.py), rails.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import shapely
import trimesh
import zstandard

from omniabus_importer import ground_mesh as gm
from omniabus_importer import heightfield, rail
from omniabus_importer import structures as st
from omniabus_importer.grid import TileId
from omniabus_importer.tile_build import Terrain

SLIT = 0.05  # m: a narrower gap in the road is a slit
SLIT_LENGTH = 0.3  # m inside the carriageway
EDGE = 0.3  # m along the road's outline that belongs to the kerb
BUS_HEIGHT = 3.2  # m
ROUTE_REACH = 5.0  # m
LANE_HALF = 1.5  # m: half a bus (2.55 m) and some room
LANE_LEVEL = 1.0  # m between the road surface and the route's height: else another road above or below
ON_TRACK = 0.5  # m between a tram route's points and the middle of a track
TRAM_SHARE = 0.9  # of a tram route's points lie on tracks (the rest: gaps in the mapping)
SAMPLE = 0.5  # m between the points tested on a building or structure
LEVEL = 0.5  # m: an elevated road triangle this close to the ground face is at its level
NEAR_HEIGHT = 5.0  # m: an explicit height of a ground face this near stands for the face there
BARE_AREA = 0.2  # m²: a smaller bare patch is not reported
PARAPET = 1.0  # m, where the part leaves the height to the game


def part(region: Path, key: str, name: str) -> bytes:
    return zstandard.ZstdDecompressor().decompress((region / key / f"{name}.zst").read_bytes())


def closed(poly, width: float):
    gaps = gm.slits(poly, width)
    # Overlapping both sides by a lattice step, so the union has no hairline left.
    return shapely.union_all([poly, *shapely.buffer(gaps, gm.QUANT, join_style="mitre")]) if len(gaps) else poly


def ground_findings(g: gm.GroundPart, terrain, elevated: gm.Soup | None = None, lanes: Lanes | None = None,
                    step: float = 0.15) -> list[dict]:
    """Slits and bare patches of one arrangement. `terrain(x, z)`: the heightfield."""
    lanes = lanes or Lanes([])
    road_cls = gm.CLASSES.index("road")
    polys = np.array([g.polygon(f) for f in g.faces], dtype=object)
    is_road = np.array([f.cls == road_cls for f in g.faces], bool)
    hole_cls = gm.CLASSES.index("hole")
    out: list[dict] = []
    if elevated is not None and len(elevated.tri):
        fi, ti = shapely.STRtree(elevated.polys).query(polys, predicate="intersects")
        # Per face: the parts under elevated triangles at its level (not those under a bridge above).
        level: dict[int, list[tuple]] = {}
        outline: dict[int, tuple] = {}

        def above(f: int, t: int, c) -> tuple[float, float]:
            """Face `f` above elevated triangle `t` at point `c`, and the triangle's height there."""
            xz = np.array([[c.x, c.y]])
            # The nearest explicit height of the face's outline, else the terrain.
            h, v = outline[f]
            d = np.hypot(*(v - xz[0]).T)
            near = int(np.argmin(d)) if len(d) else -1
            y = float(h[near]) if near >= 0 and d[near] < NEAR_HEIGHT else float(terrain(xz[:, 0], xz[:, 1])[0])
            road = float(gm._plane_at(elevated.tri[[t]], xz)[0])
            return y - road, road

        for f, t in zip(fi.tolist(), ti.tolist()):
            if is_road[f] or g.faces[f].cls == hole_cls:
                continue
            tri = elevated.polys[t]  # clipped first: a terrain face may have thousands of vertices
            piece = shapely.intersection(shapely.make_valid(shapely.clip_by_rect(polys[f], *tri.bounds)), tri)
            if piece.area < 1e-4:
                continue
            if f not in outline:
                h, v = np.concatenate(g.faces[f].heights), g.xz[np.concatenate(g.faces[f].rings)] * gm.QUANT
                outline[f] = h[h != gm.HEIGHTFIELD] * gm.QUANT, v[h != gm.HEIGHTFIELD]
            c = shapely.point_on_surface(piece)
            dy, road_at = above(f, t, c)
            if abs(dy) < LEVEL:
                level.setdefault(f, []).append((piece, c, dy, road_at, t))
        for f, found in level.items():
            for patch in shapely.get_parts(shapely.union_all([q for q, *_ in found], grid_size=gm.QUANT)):
                if patch.area < BARE_AREA:
                    continue
                here = [e for e in found if patch.distance(e[1]) < 0.01]
                if not here:
                    continue
                # Its highest place; of the part a bus passes over, if that is higher than `step` somewhere.
                places = [(dy, c.x, c.y, False) for _, c, dy, _, _ in here]
                for (*_, t), part_ in zip(here, lanes.cut(np.array([e[0] for e in here], dtype=object),
                                                          np.array([e[3] for e in here]))):
                    if part_ is not None:
                        c = shapely.point_on_surface(part_)
                        places.append((above(f, t, c)[0], c.x, c.y, True))
                dy, x, z, on = max(places, key=lambda p: (p[3] and p[0] > step, p[0]))
                out.append({"kind": "bare", "x": x, "z": z, "size": round(patch.area, 2), "height": round(max(dy, 0.0), 3),
                            "collision": True, "class": gm.CLASSES[g.faces[f].cls], "lane": on})
    if not is_road.any():
        return out
    road = shapely.union_all(polys[is_road])
    whole = closed(road, SLIT)
    # From the CLOSED road: eroding the road itself would eat the surroundings of every slit.
    core = shapely.buffer(whole, -EDGE)
    shapely.prepare(core)
    road_y: dict[int, float] = {}
    for f in np.nonzero(is_road)[0]:
        for r, h in zip(g.faces[f].rings, g.faces[f].heights):
            road_y.update(zip(r.tolist(), (h * gm.QUANT).tolist()))
    gaps = shapely.get_parts(shapely.difference(whole, road))
    gaps = gaps[shapely.intersects(core, gaps)] if len(gaps) else gaps
    if not len(gaps):
        return out
    inside = shapely.point_on_surface(gaps)
    gi, fi = shapely.STRtree(polys).query(inside, predicate="intersects")
    faces_of: dict[int, list[int]] = {}
    for i, f in zip(gi.tolist(), fi.tolist()):
        faces_of.setdefault(i, []).append(f)
    ids = np.array(sorted(road_y))
    near_road: dict[int, list[int]] = {i: [] for i in range(len(gaps))}  # road vertices at each gap
    for i, v in zip(*shapely.STRtree(shapely.points(g.xz[ids] * gm.QUANT)).query(gaps, predicate="dwithin", distance=0.01)):
        near_road[int(i)].append(int(ids[v]))
    for i, (q, c) in enumerate(zip(gaps, inside)):
        length = shapely.length(shapely.intersection(q, core)) / 2
        if length < SLIT_LENGTH:
            continue
        height, name = 0.0, "none"
        x0, z0, x1, z1 = q.bounds
        for f in faces_of.get(i, []):
            if is_road[f]:
                continue
            name = gm.CLASSES[g.faces[f].cls]
            for r, h in zip(g.faces[f].rings, g.faces[f].heights):
                p = g.xz[r] * gm.QUANT
                box = ((p[:, 0] > x0 - 0.01) & (p[:, 0] < x1 + 0.01) & (p[:, 1] > z0 - 0.01) & (p[:, 1] < z1 + 0.01))
                r, h, p = r[box], h[box], p[box]
                near = shapely.dwithin(q, shapely.points(p), 0.01)
                y = np.where(h == gm.HEIGHTFIELD, terrain(p[:, 0], p[:, 1]), h * gm.QUANT)
                for v, yy in zip(r[near].tolist(), y[near].tolist()):
                    height = max(height, abs(yy - road_y.get(v, yy)))
        ys = [road_y[v] for v in near_road[i]] or terrain(np.array([c.x]), np.array([c.y])).tolist()
        out.append({"kind": "slit", "lane": bool(lanes.over(np.array([q], dtype=object), np.array([min(ys)]), np.array([max(ys)]))[0]), "x": c.x, "z": c.y, "size": round(length, 2), "height": round(height, 3),
                    "collision": height > gm.EPS_Y, "class": name})
    return out


def _sampled(tri: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Points at most ~SAMPLE apart on the triangles (n, 3, 3), and each point's triangle."""
    pts, own = [], []
    side = np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2).max(axis=1)
    steps = np.clip(np.ceil(side / SAMPLE), 1, 80).astype(int)
    for n in np.unique(steps):
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1))
        keep = (i + j) <= n
        u, v = i[keep] / n, j[keep] / n
        w = np.stack([1 - u - v, u, v], axis=1)
        sel = np.nonzero(steps == n)[0]
        pts.append(np.einsum("kc,ncx->nkx", w, tri[sel]).reshape(-1, 3))
        own.append(np.repeat(sel, len(w)))
    return np.vstack(pts), np.concatenate(own)


class Lanes:
    """The lanes the bus routes of a tile drive in."""

    def __init__(self, routes: list[dict]):
        ends = [np.zeros((0, 2, 3))]  # the lanes' segments: (from, to) as x, y, z
        for r in routes:
            p = np.asarray(r["points"], float)
            keep = np.concatenate([[True], np.hypot(*np.diff(p[:, [0, 2]], axis=0).T) > 1e-3]) if len(p) else []
            p = p[keep] if len(p) else p
            if len(p) < 2:
                continue
            o = np.asarray(r.get("lane_offsets", np.zeros(len(keep))), float)[keep]
            nl, before = st.left_normals(p[:, [0, 2]]), np.concatenate([o[:1], o[:-1]])
            # Where the offset changes, it holds from that point on (docs/routes.md); the game's autopilot
            # moves over along the whole segment before it. A bus may be on either line.
            both = np.repeat(p, 2, axis=0), np.repeat(nl, 2, axis=0), np.column_stack([before, o]).ravel()
            for q, n, off in ((p, nl, o), both)[:2 if np.ptp(o) else 1]:
                xz = q[:, [0, 2]] - n * off[:, None]
                keep = np.concatenate([[True], np.hypot(*np.diff(xz, axis=0).T) > 1e-3])
                v = np.column_stack([xz, q[:, 1]])[keep][:, [0, 2, 1]]
                ends.append(np.stack([v[:-1], v[1:]], axis=1))
        # Many routes share a street: every segment once.
        self.ends = np.unique(np.round(np.concatenate(ends), 3), axis=0)
        self.lines = shapely.linestrings(self.ends[:, :, [0, 2]])
        self.tree = shapely.STRtree(self.lines)

    def on(self, xz: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Per point of a road surface at height `y`: a bus passes over it."""
        return self.over(shapely.points(xz), y, y)

    def _pairs(self, geoms: np.ndarray, low: np.ndarray, high: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(geometry, segment) for every part of a lane that runs over a geometry between the heights."""
        gi, si = self.tree.query(geoms, predicate="dwithin", distance=LANE_HALF)
        at = shapely.get_coordinates(shapely.get_point(shapely.shortest_line(self.lines[si], geoms[gi]), 0))
        a, b = self.ends[si, 0], self.ends[si, 1]
        t = np.hypot(*(at - a[:, [0, 2]]).T) / np.hypot(*(b - a)[:, [0, 2]].T)
        y = a[:, 1] + t * (b[:, 1] - a[:, 1])
        ok = (y >= low[gi] - LANE_LEVEL) & (y <= high[gi] + LANE_LEVEL)
        return gi[ok], si[ok]

    def over(self, geoms: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
        """`on` for any geometries whose road surface lies between the heights: a bus passes over some part."""
        out = np.zeros(len(geoms), bool)
        if len(self.ends) and len(geoms):
            out[self._pairs(geoms, low, high)[0]] = True
        return out

    def cut(self, geoms: np.ndarray, y: np.ndarray) -> list:
        """Per geometry at height `y`: the part of it a bus passes over (None: none)."""
        out: list = [None] * len(geoms)
        if len(self.ends) and len(geoms):
            gi, si = self._pairs(geoms, y, y)
            for i in np.unique(gi):
                strip = shapely.union_all(shapely.buffer(self.lines[si[gi == i]], LANE_HALF))
                part_ = shapely.intersection(geoms[i], strip)
                out[i] = part_ if part_.area > 0 else None
        return out


def solid_findings(kind: str, pts: np.ndarray, own: np.ndarray, roads: gm.Soup, core, step: float,
                   lanes: Lanes | None = None) -> list[dict]:
    """The items (`own` per point) with points above a road surface inside `core`."""
    if not len(pts):
        return []
    pi, ti = roads.tree.query(shapely.points(pts[:, [0, 2]]), predicate="intersects")
    dy = pts[pi, 1] - gm._plane_at(roads.tri[ti], pts[pi][:, [0, 2]])
    hit = (dy > step) & (dy < BUS_HEIGHT)
    hit[hit] = shapely.contains_xy(core, pts[pi[hit], 0], pts[pi[hit], 2])
    lane = np.zeros(len(pi), bool)
    if lanes is not None:
        lane[hit] = lanes.on(pts[pi[hit]][:, [0, 2]], pts[pi[hit], 1] - dy[hit])
    out = []
    for o in np.unique(own[pi[hit]]):
        k = np.nonzero(hit & (own[pi] == o))[0]
        b = k[np.argmax(dy[k])]
        on = k[lane[k]]
        if len(on):
            b = on[np.argmax(dy[on])]  # what the bus meets, not a higher part beside the lane
        out.append({"kind": kind, "x": float(pts[pi[b], 0]), "z": float(pts[pi[b], 2]), "size": len(np.unique(pi[k])),
                    "height": round(float(dy[b]), 3), "collision": True, "class": str(int(o)),
                    "lane": bool(len(on))})
    return out


def merged(found: list[dict], reach: float = 3.0) -> list[dict]:
    """The findings of one kind with those within `reach` of each other joined (the triangles of one
    building): the highest stands for all (of those in a lane, if any), `size` = the points of all."""
    if not found:
        return []
    pts = shapely.points([(f["x"], f["z"]) for f in found])
    group = shapely.get_parts(shapely.union_all(shapely.buffer(pts, reach / 2)))
    out: dict[int, dict] = {}
    for i, g in zip(*shapely.STRtree(group).query(pts, predicate="intersects")):
        f, old = found[i], out.get(g)
        size = f["size"] + (old["size"] if old else 0)
        first = old and (old.get("lane", False), old["height"]) >= (f.get("lane", False), f["height"])
        out[g] = {**(old if first else f), "size": size}
    return list(out.values())


def structure_points(part_: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Points on the supports' faces and the parapets of an unpacked structures.bin."""
    sup, sup_own, par, par_own = [], [], [], []
    k = 0
    for i, d in enumerate(part_["decks"]):
        for _, _, x, top, z, bottom, heading, length, width in d["supports"]:
            c, s = np.cos(heading), np.sin(heading)
            a, b = np.meshgrid(np.linspace(-length / 2, length / 2, max(2, int(length / SAMPLE) + 1)),
                               np.linspace(-width / 2, width / 2, max(2, int(width / SAMPLE) + 1)))
            y = np.arange(bottom, top + 1e-6, SAMPLE)
            u, v = a.ravel(), b.ravel()
            # `unpack` gives the heading as `carve` uses it: the long axis is (-sin, -cos).
            foot = np.column_stack([x - s * u + c * v, z - c * u - s * v])
            sup.append(np.column_stack([np.tile(foot[:, 0], len(y)), np.repeat(y, len(foot)), np.tile(foot[:, 1], len(y))]))
            sup_own.append(np.full(len(sup[-1]), k))
            k += 1
        p = np.asarray(d["points"], float)
        if len(p) < 2:
            continue
        n = st.left_normals(p[:, [0, 2]])
        for side, w, kind, h in ((1, 3, d["parapet_left"], d["parapet_height_left"]),
                                 (-1, 4, d["parapet_right"], d["parapet_height_right"])):
            if kind == 0:
                continue
            for up in (0.5, 1.0):  # the middle and the top edge
                e = np.column_stack([p[:, 0] + side * n[:, 0] * p[:, w], p[:, 1] + (h or PARAPET) * up,
                                     p[:, 2] + side * n[:, 1] * p[:, w]])
                par.append(_dense3(e))
                par_own.append(np.full(len(par[-1]), i))
    empty = (np.zeros((0, 3)), np.zeros(0, int))
    return {"support": (np.vstack(sup), np.concatenate(sup_own)) if sup else empty,
            "parapet": (np.vstack(par), np.concatenate(par_own)) if par else empty}


def _dense3(p: np.ndarray) -> np.ndarray:
    d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    s = np.arange(0.0, d[-1] + SAMPLE, SAMPLE)
    return np.column_stack([np.interp(s, d, p[:, k]) for k in range(3)])


def _triangles(scene, prefix: str) -> np.ndarray:
    out = [np.zeros((0, 3, 3))]
    for name in scene.graph.nodes_geometry:
        if name.startswith(prefix):
            m, geom = scene.graph[name]
            mesh = scene.geometry[geom]
            out.append(trimesh.transform_points(mesh.vertices, m)[mesh.faces])
    return np.concatenate(out)


def _soup(tri: np.ndarray) -> gm.Soup:
    return gm.Soup(tri.reshape(-1, 3), np.arange(3 * len(tri)))


def bus_routes(region: Path, keys: list[str]) -> tuple[set[int], set[str]]:
    """The route relations driven by buses, and the refs of the others (trams). tile.json does not name
    the mode: a route without a lane beside the middle of its way runs on tram tracks, or on roads of
    one lane; it is a tram if nearly all its points lie on tracks. Tiles not on disk are left out."""
    points: dict[int, list[int]] = {}  # relation -> [points, of these on tracks, any lane offset]
    refs: dict[int, str] = {}
    for key in keys:
        if not (region / key / "tile.json.zst").exists():
            continue
        routes = json.loads(part(region, key, "tile.json")).get("routes", [])
        tree = None
        if (region / key / "rail.bin.zst").exists() and not all(any(r.get("lane_offsets", [])) for r in routes):
            tree = shapely.STRtree([shapely.LineString(t["points"][:, [0, 2]])
                                    for t in rail.unpack(part(region, key, "rail.bin"))["tracks"] if len(t["points"]) > 1])
        for r in routes:
            n = points.setdefault(r["osm_relation"], [0, 0, 0])
            refs[r["osm_relation"]] = str(r.get("ref", r["osm_relation"]))
            n[2] |= any(r.get("lane_offsets", []))
            n[0] += len(r["points"])
            if tree is not None and len(r["points"]):
                on = tree.query(shapely.points(np.asarray(r["points"], float)[:, [0, 2]]), predicate="dwithin", distance=ON_TRACK)
                n[1] += len(np.unique(on[0]))
    trams = {k for k, (n, on, lanes) in points.items() if not lanes and n and on >= TRAM_SHARE * n}
    return set(points) - trams, {refs[k] for k in trams}


def scan_tile(job: tuple[str, str, list[str], float, set[int]]) -> list[dict]:
    root, key, parts, step, buses = job
    region = Path(root)
    meta = json.loads(part(region, key, "tile.json"))
    tm = meta["terrain"]
    q = heightfield.unpack((region / key / "terrain.bin.zst").read_bytes(), tm["width"], tm["depth"])
    terrain = Terrain(heightfield.decode(q, tm["offset"], tm["step"]), tm["spacing"], tm["min_x"], tm["min_z"])
    scene = trimesh.load(io.BytesIO(part(region, key, "meshes.glb")), file_type="glb", process=False)
    bus = [r for r in meta.get("routes", []) if r["osm_relation"] in buses]
    lanes = Lanes(bus)
    out = []
    if "ground.bin" in parts:
        elevated = _triangles(scene, "roads_elevated")
        out += ground_findings(gm.GroundPart.decode(part(region, key, "ground.bin")), terrain.sample,
                               _soup(elevated) if len(elevated) else None, lanes, step)
    roads = _soup(_triangles(scene, "roads"))
    if len(roads.tri):
        core = shapely.buffer(closed(roads.footprint(), SLIT), -EDGE)
        shapely.prepare(core)
        walls = _triangles(scene, "buildings")
        if len(walls):
            near = roads.tree.query(shapely.box(walls[:, :, 0].min(1), walls[:, :, 2].min(1), walls[:, :, 0].max(1),
                                                walls[:, :, 2].max(1)), predicate="intersects")[0]
            walls = walls[np.unique(near)]
        if len(walls):
            out += merged(solid_findings("building", *_sampled(walls), roads, core, step, lanes))
        if "structures.bin" in parts:
            for kind, (pts, own) in structure_points(st.unpack(part(region, key, "structures.bin"))).items():
                out += solid_findings(kind, pts, own, roads, core, step, lanes)
    lines = [shapely.LineString(np.asarray(r["points"], float)[:, [0, 2]]) for r in bus if len(r["points"]) > 1]
    routes = shapely.union_all(lines) if lines else None
    frame = TileId.parse(key).frame()
    for f in out:
        f["route"] = routes is not None and routes.distance(shapely.Point(f["x"], f["z"])) <= ROUTE_REACH
        lon, lat, _ = frame.godot_to_geodetic(np.array([[f["x"], 300.0, f["z"]]]))
        f |= {"tile": key, "x": round(f["x"], 2), "z": round(f["z"], 2), "lat": round(float(lat[0]), 6),
              "lon": round(float(lon[0]), 6)}
    return out


def summary(found: list[dict], step: float) -> dict:
    out: dict = {}
    for f in found:
        s = out.setdefault(f["kind"], {"all": 0, "higher": 0, "higher_solid": 0, "higher_solid_route": 0,
                                       "higher_solid_lane": 0, "max": 0.0})
        high = f["height"] > step
        s["all"] += 1
        s["higher"] += high
        s["higher_solid"] += high and f["collision"]
        s["higher_solid_route"] += high and f["collision"] and f["route"]
        s["higher_solid_lane"] += high and f["collision"] and f["lane"]
        s["max"] = max(s["max"], f["height"])
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("region", type=Path)
    ap.add_argument("tiles", nargs="*")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--routes", action="store_true")
    ap.add_argument("--lanes", action="store_true")
    ap.add_argument("--step", type=float, default=0.15)
    ap.add_argument("--worst", type=int, default=20)
    a = ap.parse_args(argv)
    entries = json.loads((a.region / "manifest.json").read_text())["tiles"]
    buses, trams = bus_routes(a.region, sorted(entries))
    if trams:
        print("not counted, tram routes: " + ", ".join(sorted(trams)), file=sys.stderr)
    jobs = [(str(a.region), k, list(entries[k]["parts"]), a.step, buses) for k in a.tiles or sorted(entries)]
    if a.jobs > 1 and len(jobs) > 1:
        with Pool(a.jobs) as pool:
            found = [f for r in pool.imap(scan_tile, jobs, 1) for f in r]
    else:
        found = [f for j in jobs for f in scan_tile(j)]
    if a.routes:
        found = [f for f in found if f["route"]]
    if a.lanes:
        found = [f for f in found if f["lane"]]
    found.sort(key=lambda f: (-f["height"], f["tile"], f["x"]))
    if a.json:
        a.json.write_text(json.dumps({"region": str(a.region), "step": a.step, "summary": summary(found, a.step),
                                      "found": found}, indent=1))
    print(json.dumps(summary(found, a.step), indent=1))
    for f in found[:a.worst]:
        print(json.dumps(f))
    return int(any(f["height"] > a.step and f["collision"] for f in found))


if __name__ == "__main__":
    sys.exit(main())
