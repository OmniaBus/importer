"""Synthetic fixtures: a tiny OSM extract and a tiny DEM built on the fly (no real data in tests)."""

from __future__ import annotations

from dataclasses import dataclass, field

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


def read_terrain(tile_dir, meta: dict) -> np.ndarray:
    """Heights (depth, width) from terrain.bin as the tile-0.4 contract describes it, decoded
    independently of the importer: one zstd frame of int16-le residuals of W + N - NW (mod 2^16)."""
    t = meta["terrain"] if "terrain" in meta else meta
    assert t["encoding"] == "int16-le-pred2d-zstd"
    raw = zstandard.ZstdDecompressor().decompress((tile_dir / t["file"]).read_bytes())
    res = np.frombuffer(raw, "<i2").reshape(t["depth"], t["width"]).astype(np.int64)
    q = np.zeros_like(res)
    for r in range(res.shape[0]):
        west = 0
        for c in range(res.shape[1]):
            north = int(q[r - 1, c]) if r else 0
            nw = int(q[r - 1, c - 1]) if r and c else 0
            q[r, c] = (int(res[r, c]) + west + north - nw) % 65536
            west = int(q[r, c])
    q = np.where(q >= 32768, q - 65536, q)
    return t["offset"] + q * t["step"]


def read_groundcover(tile_dir, meta: dict) -> np.ndarray:
    g = meta["groundcover"]
    assert g["encoding"] == "uint8"
    return np.fromfile(tile_dir / g["file"], np.uint8).reshape(g["depth"], g["width"])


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
