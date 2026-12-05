"""Synthetic fixtures: a tiny OSM extract and a tiny DEM built on the fly (no real data in tests)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import osmium
import pytest
import rasterio
import zstandard
from osmium.osm.mutable import Node, Relation, Way
from rasterio.transform import from_origin

# A small town square near Linz. ~1 deg lon = 74 km, 1 deg lat = 111 km here.
LON0, LAT0 = 14.300, 48.300


def _lonlat(dx_m: float, dy_m: float) -> tuple[float, float]:
    """Offset in metres (east, north) from the fixture origin to lon/lat."""
    return LON0 + dx_m / 74_100.0, LAT0 + dy_m / 111_200.0


@dataclass
class OsmBuilder:
    """Collects nodes/ways/relations and writes them to a .osm.pbf (sorted by type then id, as OSM requires)."""

    nodes: list = field(default_factory=list)
    ways: list = field(default_factory=list)
    relations: list = field(default_factory=list)

    def node(self, nid: int, dx: float, dy: float, **tags) -> int:
        self.nodes.append(Node(id=nid, location=_lonlat(dx, dy), tags=tags))
        return nid

    def way(self, wid: int, refs: list[int], **tags) -> int:
        self.ways.append(Way(id=wid, nodes=refs, tags=tags))
        return wid

    def relation(self, rid: int, members: list[tuple[str, int, str]], **tags) -> int:
        self.relations.append(Relation(id=rid, members=members, tags=tags))
        return rid

    def write(self, path) -> str:
        with osmium.SimpleWriter(str(path), overwrite=True) as w:
            for n in sorted(self.nodes, key=lambda o: o.id):
                w.add_node(n)
            for way in sorted(self.ways, key=lambda o: o.id):
                w.add_way(way)
            for r in sorted(self.relations, key=lambda o: o.id):
                w.add_relation(r)
        return str(path)


def read_part(region_dir, key: str, part: str) -> bytes:
    """Decompressed part `part` of tile `key` ("z/x/y"): one zstd frame with the content size in its header."""
    blob = (Path(region_dir) / key / f"{part}.zst").read_bytes()
    assert zstandard.get_frame_parameters(blob).content_size == len(zstandard.ZstdDecompressor().decompress(blob))
    return zstandard.ZstdDecompressor().decompress(blob)


def read_meta(region_dir, key: str) -> dict:
    return json.loads(read_part(region_dir, key, "tile.json"))


def read_terrain(region_dir, key: str, meta: dict) -> np.ndarray:
    """Heights (depth, width) as the tile-0.7 contract describes them, decoded independently of the
    importer: int16-le residuals of W + N - NW (mod 2^16), undone row by row."""
    t = meta["terrain"]
    assert t["encoding"] == "int16-le-pred2d"
    res = np.frombuffer(read_part(region_dir, key, "terrain.bin"), "<i2").reshape(t["depth"], t["width"]).astype(np.int64)
    q = np.zeros_like(res)
    prev = np.zeros(res.shape[1], np.int64)
    for r in range(res.shape[0]):
        # q[r, c] - q[r-1, c] = res[r, c] + (q[r, c-1] - q[r-1, c-1]): a running sum along the row.
        q[r] = (prev + np.cumsum(res[r])) % 65536
        prev = q[r]
    q = np.where(q >= 32768, q - 65536, q)
    return t["offset"] + q * t["step"]


def read_groundcover(region_dir, key: str, meta: dict) -> np.ndarray:
    g = meta["groundcover"]
    assert g["encoding"] == "uint8"
    return np.frombuffer(read_part(region_dir, key, "groundcover.bin"), np.uint8).reshape(g["depth"], g["width"])


def bilinear(h: np.ndarray, grid: dict, x: float, z: float) -> float:
    fx, fz = (x - grid["min_x"]) / grid["spacing"], (z - grid["min_z"]) / grid["spacing"]
    c, r = min(int(np.floor(fx)), h.shape[1] - 2), min(int(np.floor(fz)), h.shape[0] - 2)
    assert c >= 0 and r >= 0 and fx <= h.shape[1] - 1 + 1e-6 and fz <= h.shape[0] - 1 + 1e-6, "outside the grid"
    tx, tz = fx - c, fz - r
    top = h[r, c] * (1 - tx) + h[r, c + 1] * tx
    bot = h[r + 1, c] * (1 - tx) + h[r + 1, c + 1] * tx
    return float(top * (1 - tz) + bot * tz)


class RegionView:
    """All tiles of a built region seen from one frame (default: the fixture town's ENU frame at
    LON0/LAT0, ellipsoidal height 0), so tests can check positions in town metres."""

    def __init__(self, region_dir, lon: float = LON0, lat: float = LAT0):
        from omniabus_importer.geo import EnuFrame
        from omniabus_importer.grid import TileId, godot_transform
        self.dir = Path(region_dir)
        self.manifest = json.loads((self.dir / "manifest.json").read_text())
        self.frame = EnuFrame(lon, lat, 0.0)
        self.metas = {k: read_meta(self.dir, k) for k in self.manifest["tiles"]}
        self.to_view = {k: godot_transform(TileId.parse(k).frame(), self.frame) for k in self.metas}
        self.from_view = {k: np.linalg.inv(m) for k, m in self.to_view.items()}
        self._terrain = {}

    def _move(self, key, pts):
        m = self.to_view[key]
        return np.asarray(pts, float).reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]

    def owner(self, x: float, z: float, y: float = 350.0) -> str:
        from omniabus_importer.grid import tile_xy
        lon, lat, _ = self.frame.godot_to_geodetic(np.array([x, y, z]))
        z_ = int(next(iter(self.metas)).split("/")[0])
        tx, ty = tile_xy(lon, lat, z_)
        return f"{z_}/{int(tx)}/{int(ty)}"

    def terrain(self, key):
        if key not in self._terrain:
            self._terrain[key] = read_terrain(self.dir, key, self.metas[key])
        return self._terrain[key]

    def height(self, x: float, z: float) -> float:
        """Ground height at view (x, z), from the terrain of the tile that owns the point."""
        key = self.owner(x, z)
        m = self.from_view[key]
        y = 350.0
        for _ in range(3):  # the tile's vertical differs from the view's by a tiny angle
            p = np.array([x, y, z]) @ m[:3, :3].T + m[:3, 3]
            ht = bilinear(self.terrain(key), self.metas[key]["terrain"], p[0], p[2])
            q = self._move(key, [p[0], ht, p[2]])[0]
            y += ht - p[1]
        return float(q[1])

    def trees(self) -> np.ndarray:
        out = []
        for k in self.metas:
            r = np.frombuffer(read_part(self.dir, k, "trees.bin"), "<f4").reshape(-1, 5).astype(float)
            if len(r):
                r[:, :3] = self._move(k, r[:, :3])
                out.append(r)
        return np.vstack(out) if out else np.zeros((0, 5))

    def lamps(self) -> np.ndarray:
        out = []
        for k in self.metas:
            r = np.frombuffer(read_part(self.dir, k, "lamps.bin"), "<f4").reshape(-1, 13).astype(float)
            for c in (0, 5, 9):
                if len(r):
                    r[:, c:c + 3] = self._move(k, r[:, c:c + 3])
            out.append(r)
        return np.vstack(out)

    def stops(self) -> list[dict]:
        out = []
        for k, m in self.metas.items():
            for s in m["stops"]:
                out.append({**s, "tile": k, "view": self._move(k, s["position"])[0]})
        return out

    def roads(self) -> dict[int, dict]:
        return {r["osm_id"]: r for m in self.metas.values() for r in m["roads"]}

    def scene(self, key):
        import io
        import trimesh
        return trimesh.load(io.BytesIO(read_part(self.dir, key, "meshes.glb")), file_type="glb")

    def vertices(self, prefix: str) -> np.ndarray:
        """View-space vertices of all meshes whose node name starts with `prefix`, over all tiles."""
        import trimesh
        out = []
        for k in self.metas:
            if not self.metas[k] or not read_part(self.dir, k, "meshes.glb"):
                continue
            sc = self.scene(k)
            for node in sc.graph.nodes_geometry:
                if node.startswith(prefix):
                    tf, geom = sc.graph[node]
                    out.append(self._move(k, trimesh.transform_points(sc.geometry[geom].vertices, tf)))
        return np.vstack(out) if out else np.zeros((0, 3))

    def triangles(self, prefix: str) -> np.ndarray:
        """View-space triangles (n, 3, 3) of all meshes whose node name starts with `prefix`."""
        import trimesh
        out = []
        for k in self.metas:
            sc = self.scene(k)
            for node in sc.graph.nodes_geometry:
                if node.startswith(prefix):
                    tf, geom = sc.graph[node]
                    g = sc.geometry[geom]
                    out.append(self._move(k, trimesh.transform_points(g.vertices, tf))[g.faces])
        return np.vstack(out) if out else np.zeros((0, 3, 3))

    def faces(self, prefix: str) -> int:
        n = 0
        for k in self.metas:
            sc = self.scene(k)
            for node in sc.graph.nodes_geometry:
                if node.startswith(prefix):
                    n += len(sc.geometry[sc.graph[node][1]].faces)
        return n

    def surface(self, x: float, z: float) -> str:
        """Hard-ground class (surface.bin) of the cell under (x, z); "grass" where the tile has no part."""
        key = self.owner(x, z)
        m, meta = self.from_view[key], self.metas[key]
        p = np.array([x, self.height(x, z), z]) @ m[:3, :3].T + m[:3, 3]
        raster = read_surface(self.dir, key, meta)
        if raster is None:
            return "grass"
        s = meta["surface"]
        return s["palette"][raster[int((p[2] - s["min_z"]) // s["spacing"]), int((p[0] - s["min_x"]) // s["spacing"])]]

    def cover(self, x: float, z: float) -> str:
        key = self.owner(x, z)
        m, meta = self.from_view[key], self.metas[key]
        p = np.array([x, self.height(x, z), z]) @ m[:3, :3].T + m[:3, 3]
        g = meta["groundcover"]
        cover = read_groundcover(self.dir, key, meta)
        return g["palette"][cover[int(round((p[2] - g["min_z"]) / g["spacing"])), int(round((p[0] - g["min_x"]) / g["spacing"]))]]


def read_surface(region_dir, key: str, meta: dict) -> np.ndarray | None:
    """Cell raster of the optional surface.bin (rows = z), None if the tile has no such part."""
    s = meta.get("surface")
    if s is None:
        return None
    return np.frombuffer(read_part(region_dir, key, "surface.bin"), np.uint8).reshape(s["depth"], s["width"])


def build_town_region(pbf: str, dem: str, out, zoom: int = 16, buffer: int = 1, samples: int = 65, geoid=48.0,
                      progress=None, **kw):
    """Build the tiles around the fixture line "99" (small heightfields by default, for speed)."""
    from omniabus_importer.osm_routes import find_routes
    from omniabus_importer.tile_build import RegionConfig, build_region, region_tiles_for_routes
    routes = find_routes(pbf, "99")
    cfg = RegionConfig("town", pbf, dem, region_tiles_for_routes(routes, zoom, buffer), geoid=geoid, samples=samples, **kw)
    return build_region(cfg, routes, str(out), progress=progress)


@pytest.fixture
def osm() -> OsmBuilder:
    return OsmBuilder()


def make_town(b: OsmBuilder, sidewalks: bool = True) -> OsmBuilder:
    """Two connected bus-line ways, a side road, a house, a lamp, a tree and two stops.

    Line "99" (operator "Test Linien"): way 100 (west -> east) then way 101 (continues east).
    Way 102 is a detached road far to the north-east (used for bbox tests).
    """
    for i, dx in enumerate((-300, -150, 0, 150, 300)):
        b.node(1 + i, dx, 0)  # nodes 1..5 along the main road (y = 0)
    b.way(100, [1, 2, 3], highway="secondary", name="Hauptstrasse", lit="yes", **({"sidewalk": "both"} if sidewalks else {}))
    b.way(101, [3, 4, 5], highway="secondary", name="Hauptstrasse", lit="yes")
    # A side road crossing at node 3.
    b.node(10, 0, -200)
    b.way(103, [10, 3], highway="residential", name="Nebenweg")
    # Stops.
    b.node(20, -150, 8, name="Alpha", highway="bus_stop", public_transport="platform")
    b.node(21, 150, 8, name="Beta", highway="bus_stop", public_transport="platform")
    # A house next to the road.
    for nid, (dx, dy) in zip((30, 31, 32, 33), ((20, 15), (50, 15), (50, 35), (20, 35))):
        b.node(nid, dx, dy)
    b.way(110, [30, 31, 32, 33, 30], building="yes", **{"building:levels": "3"})
    # Lamp and tree.
    b.node(40, -100, 6, highway="street_lamp")
    b.node(41, 100, -6, natural="tree", species="Picea abies")
    # Far away road (outside a small bbox).
    b.node(50, 5000, 5000)
    b.node(51, 5200, 5000)
    b.way(102, [50, 51], highway="residential")
    b.relation(500, [("n", 20, "stop"), ("w", 100, ""), ("n", 21, "stop"), ("w", 101, "")],
               type="route", route="bus", ref="99", name="Bus 99: Alpha => Beta", operator="Test Linien")
    return b


@pytest.fixture
def town(osm, tmp_path) -> str:
    return make_town(osm).write(tmp_path / "town.osm.pbf")


@pytest.fixture
def flat_dem(tmp_path) -> str:
    """Gently sloping DEM (EPSG:4326, ~11 m pixels) covering the fixture town generously."""
    path = tmp_path / "dem.tif"
    h = w = 400
    x0, y1, px = LON0 - 0.02, LAT0 + 0.02, 0.0001
    cols = np.arange(w, dtype=np.float32)
    data = 300.0 + np.tile(cols * 0.01, (h, 1))  # rises 1 cm per pixel to the east
    with rasterio.open(path, "w", driver="GTiff", width=w, height=h, count=1, dtype="float32",
                       crs="EPSG:4326", transform=from_origin(x0, y1, px, px), nodata=-9999.0) as ds:
        ds.write(data, 1)
    return str(path)


@pytest.fixture
def hill_dem(tmp_path) -> str:
    """The gentle slope of the town DEM plus a 30 m hill around (0, 200) m (town metres)."""
    path = tmp_path / "hill.tif"
    n, px = 400, 0.0001
    x0, y1 = LON0 - 0.02, LAT0 + 0.02
    lon = x0 + (np.arange(n) + 0.5) * px
    lat = y1 - (np.arange(n) + 0.5) * px
    dx = (lon[None, :] - LON0) * 74_100.0
    dy = (lat[:, None] - LAT0) * 111_200.0
    data = 300.0 + np.arange(n, dtype=np.float32)[None, :] * 0.01 + 30.0 * np.exp(-((dx / 90.0) ** 2 + ((dy - 200.0) / 60.0) ** 2))
    with rasterio.open(path, "w", driver="GTiff", width=n, height=n, count=1, dtype="float32", crs="EPSG:4326",
                       transform=from_origin(x0, y1, px, px), nodata=-9999.0) as ds:
        ds.write(data.astype(np.float32), 1)
    return str(path)
