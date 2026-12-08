"""Mini CDN fixture for game tests and the developer source (ADR 0019 §4.1, §9).

`write_fixture(out)` builds a small synthetic town (OSM + DEM made on the fly, no real data)
with the real importer, and publishes it with the real publish code into three complete CDN
trees, one per state a client meets:

    <out>/g1/   generation 1, the bootstrap head: tiles only, no catalogue, no overview
    <out>/g2/   generation 2: + line catalogue (AT) + overview rasters, tiles unchanged
    <out>/g3/   generation 4 (a build at 3, then a retire at 4): tile A changed (v 2), tile B
                changed and needs game 99.0.0 (TOO_NEW when not installed), tile C retired,
                tile D new; catalogue and overview kept
    <out>/fixture.json   what is where (tile ids A/B/C/D, the line, its variants and stops)

Each tree is laid out exactly like https://cdn.omniabus.org/ (`latest/index-1.json`, `heads/1/`,
`index/1/`, `tiles/1/`, `catalogue/0/`, `overview/1/`, `attribution/`, `sources/`), so a game
reads it through `OMNIABUS_WORLD_SOURCE=file:///<out>/g2`. The bytes are deterministic for a
given importer version and library set (fixed timestamps and build ids).

The town lies near Linz: line "99" (route_master, two variants, four stops) runs west-east
across two z14 tiles, and every tile of its route + 1 ring is built (12 tiles).
"""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
import osmium
import rasterio
from osmium.osm.mutable import Node, Relation, Way
from rasterio.transform import from_origin

from . import overview, world_index as wi, world_publish as wp
from .catalogue import build_catalogue, write_catalogue
from .catalogue_scan import scan_extract
from .grid import TileId
from .osm_routes import find_routes
from .tile_build import ATTRIBUTION_OSM, RegionConfig, build_tiles, region_tiles_for_routes

Progress = Callable[[str], None]

# Origin of the synthetic town: inside z14 tile 14/8842/5674 (Linz), ~580 m east of its western
# edge, so the line runs from 14/8841/5674 across 14/8842/5674 into 14/8843/5674.
LON0, LAT0 = 14.2900, 48.3100
M_PER_DEG_LON, M_PER_DEG_LAT = 74_100.0, 111_200.0
SNAPSHOT = "20261201T000000Z"
TIMES = {1: "2026-12-01T03:00:00Z", 2: "2026-12-01T04:00:00Z", 3: "2026-12-08T03:00:00Z"}
SAMPLES = 33  # heightfield samples per tile edge: small and fast; the format is the real one
FIXTURE_FORMAT = "omniabus-cdn-fixture"
COMPAT = """format = 1
head_min_game = "0.2.0"
[fmt]
"0.8" = "0.1.0"
"0.9" = "0.2.0"
[parts."surface.bin"]
1 = "0.1.0"
[parts."objects.bin"]
1 = "0.1.0"
[parts."water.bin"]
1 = "0.1.0"
[parts."ground.bin"]
1 = "0.1.0"
[parts."structures.bin"]
1 = "0.1.0"
[parts."rail.bin"]
1 = "0.1.0"
"""
TOO_NEW = "99.0.0"


def _ll(dx: float, dy: float) -> tuple[float, float]:
    return LON0 + dx / M_PER_DEG_LON, LAT0 + dy / M_PER_DEG_LAT


class _Osm:
    def __init__(self):
        self.nodes, self.ways, self.rels = [], [], []

    def node(self, nid, dx, dy, **tags):
        self.nodes.append(Node(id=nid, location=_ll(dx, dy), tags=tags))
        return nid

    def way(self, wid, refs, **tags):
        self.ways.append(Way(id=wid, nodes=refs, tags=tags))

    def rel(self, rid, members, **tags):
        self.rels.append(Relation(id=rid, members=members, tags=tags))

    def box(self, wid, first_nid, x0, y0, x1, y1, **tags):
        ids = [self.node(first_nid + i, x, y) for i, (x, y) in enumerate(((x0, y0), (x1, y0), (x1, y1), (x0, y1)))]
        self.way(wid, ids + ids[:1], **tags)

    def write(self, path: Path) -> str:
        with osmium.SimpleWriter(str(path), overwrite=True) as w:
            for n in sorted(self.nodes, key=lambda o: o.id):
                w.add_node(n)
            for x in sorted(self.ways, key=lambda o: o.id):
                w.add_way(x)
            for r in sorted(self.rels, key=lambda o: o.id):
                w.add_relation(r)
        return str(path)


def town(changed: bool = False) -> _Osm:
    """The synthetic town. `changed` adds one building in tile A and one in tile B."""
    b = _Osm()
    xs = (-900, -450, 0, 450, 900, 1350, 1800)
    for i, dx in enumerate(xs):
        b.node(1 + i, dx, 0)
    b.way(100, [1, 2, 3, 4], highway="secondary", name="Hauptstrasse", lit="yes", sidewalk="both")
    b.way(101, [4, 5, 6, 7], highway="secondary", name="Hauptstrasse", lit="yes", sidewalk="both")
    b.node(10, 450, -400)
    b.way(102, [10, 4], highway="residential", name="Nebenweg")
    stops = [(20, -850, 8, "Westend"), (21, 0, 8, "Rathaus"), (22, 900, 8, "Markt"), (23, 1750, 8, "Ostbahnhof")]
    for nid, dx, dy, name in stops:
        b.node(nid, dx, dy, name=name, highway="bus_stop", public_transport="platform")
    for nid, dx, dy, name in stops:  # stop positions on the road
        b.node(nid + 10, dx, 0.5, name=name, public_transport="stop_position", bus="yes")
    b.box(110, 200, 40, 20, 80, 50, building="yes", **{"building:levels": "3"})
    b.box(111, 210, 1000, 20, 1060, 60, building="yes", **{"building:levels": "2"})
    b.box(112, 220, -500, -300, 100, -150, landuse="residential")
    b.box(113, 230, -700, 150, -300, 500, landuse="forest")
    b.box(114, 240, 1200, -350, 1500, -150, natural="water")
    b.node(40, -400, 6, highway="street_lamp")
    b.node(41, 300, -6, natural="tree")
    if changed:
        b.box(115, 250, -800, 40, -770, 70, building="yes")       # tile A (14/8841/5674; its east edge is at dx ≈ -578)
        b.box(116, 260, 500, 40, 540, 70, building="yes")         # tile B (14/8842/5674: dx -578 .. 1049)
    east = [("n", 30, "stop"), ("n", 20, "platform"), ("n", 31, "stop"), ("n", 21, "platform"),
            ("n", 32, "stop"), ("n", 22, "platform"), ("n", 33, "stop"), ("n", 23, "platform"),
            ("w", 100, ""), ("w", 101, "")]
    west = [("n", 33, "stop"), ("n", 23, "platform"), ("n", 32, "stop"), ("n", 22, "platform"),
            ("n", 31, "stop"), ("n", 21, "platform"), ("n", 30, "stop"), ("n", 20, "platform"),
            ("w", 101, ""), ("w", 100, "")]
    common = {"type": "route", "route": "bus", "ref": "99", "operator": "Test Linien", "network": "Testverbund",
              "public_transport:version": "2", "colour": "#0066CC"}
    b.rel(500, east, **common, name="Bus 99: Westend => Ostbahnhof", **{"from": "Westend", "to": "Ostbahnhof"})
    b.rel(501, west, **common, name="Bus 99: Ostbahnhof => Westend", **{"from": "Ostbahnhof", "to": "Westend"})
    b.rel(600, [("r", 500, ""), ("r", 501, "")], type="route_master", route_master="bus", ref="99",
          name="Bus 99", operator="Test Linien", network="Testverbund", colour="#0066CC")
    return b


def write_dem(path: Path, bbox: tuple[float, float, float, float]) -> str:
    """A gentle slope with a low hill, EPSG:4326, ~11 m pixels, covering `bbox` (w, s, e, n) —
    everything build-tiles decides for the fixture tiles."""
    px = 0.0001
    x0, y1 = round(bbox[0] - 0.005, 4), round(bbox[3] + 0.005, 4)
    w, h = int((bbox[2] + 0.005 - x0) / px) + 1, int((y1 - bbox[1] + 0.005) / px) + 1
    lon = x0 + (np.arange(w) + 0.5) * px
    lat = y1 - (np.arange(h) + 0.5) * px
    dx = (lon[None, :] - LON0) * M_PER_DEG_LON
    dy = (lat[:, None] - LAT0) * M_PER_DEG_LAT
    data = 300.0 + dx * 0.004 + 20.0 * np.exp(-(((dx + 500) / 400.0) ** 2 + ((dy - 600) / 300.0) ** 2))
    with rasterio.open(path, "w", driver="GTiff", width=w, height=h, count=1, dtype="float32", crs="EPSG:4326",
                       transform=from_origin(x0, y1, px, px), nodata=-9999.0) as ds:
        ds.write(data.astype(np.float32), 1)
    return str(path)


def _build(work: Path, name: str, osm: _Osm, dem: str, tiles: list[TileId], say: Progress) -> Path:
    src = work / name
    src.mkdir()
    pbf = osm.write(src / "town.osm.pbf")
    cfg = RegionConfig(region_id="fixture", name="Fixture", pbf=pbf, dem=dem, tiles=tiles, geoid=48.0,
                       samples=SAMPLES, region_keys=["at", "at.ooe", "at.ooe.linz"])
    out = work / f"{name}-region"
    build_tiles(cfg, str(out), progress=say)  # the production path (build-tiles, ADR 0019 §3)
    (out / "town.osm.pbf").write_bytes(Path(pbf).read_bytes())
    (out / wp.CHUNK_FILE).write_text(json.dumps({"chunk": name, "cc": ["AT"], "sources": ["town.osm.pbf"]}))
    return out


def write_fixture(out: str | Path, progress: Progress | None = None) -> dict:
    """Write the three fixture trees and fixture.json into `out` (must be missing or empty)."""
    say = progress or (lambda _m: None)
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)
    compat = wi.parse_compat(COMPAT)
    with tempfile.TemporaryDirectory(prefix="omniabus-fixture-") as tmp:
        work = Path(tmp)
        base = town()
        pbf0 = base.write(work / "town0.osm.pbf")
        ring = region_tiles_for_routes(find_routes(pbf0, ["99"]), 14, 1)
        ring_keys = wi.sort_tiles(str(t) for t in ring)
        tile_a, tile_b = "14/8841/5674", "14/8842/5674"
        if tile_a not in ring_keys or tile_b not in ring_keys:
            raise AssertionError(f"the fixture line does not cross {tile_a} and {tile_b}: {ring_keys}")
        tile_c = ring_keys[0]  # a ring corner, retired in g3
        xs = [wi.check_tile_key(k)[1] for k in ring_keys]
        tile_d = f"14/{max(xs) + 1}/5674"  # one tile east of the ring, new in g3
        say(f"fixture: {len(ring)} ring tiles, A {tile_a}, B {tile_b}, C {tile_c}, D {tile_d}")
        from .build_plan import decision_tiles
        bounds = [TileId.parse(k).bounds() for k in decision_tiles(ring_keys + [tile_d])]
        dem = write_dem(work / "dem.tif", (min(b[0] for b in bounds), min(b[1] for b in bounds),
                                           max(b[2] for b in bounds), max(b[3] for b in bounds)))

        r1 = _build(work, "g1", base, dem, ring, say)
        r3 = _build(work, "g3", town(changed=True), dem, ring + [TileId.parse(tile_d)], say)
        cat_dir = work / "catalogue"
        cat = build_catalogue([scan_extract(pbf0)], snapshot=SNAPSHOT, fallback_cc="AT")
        write_catalogue(cat, cat_dir)
        ov_dir = work / "overview"
        w, s = _ll(-6000, -6000)
        e, n = _ll(6000, 6000)
        overview.render(pbf0, (w, s, e, n), ov_dir, progress=say)

        cdn = work / "cdn"
        read = wi.make_reader(str(cdn))
        wp.apply_local(wp.prepare_build(read, [wp.load_region(r1)], build_id="b20261201-0001", compat=compat,
                                        generated=TIMES[1], first=True, importer="fixture",
                                        inputs={"fixture": {"osm": [{"url": "synthetic"}]}}), cdn)
        shutil.copytree(cdn, out / "g1")
        wp.apply_local(wp.prepare_catalogue(read, cat_dir, generated=TIMES[2], overview_dir=ov_dir, compat=compat,
                                            attribution=[ATTRIBUTION_OSM]), cdn)
        shutil.copytree(cdn, out / "g2")
        wp.apply_local(wp.prepare_build(read, [wp.load_region(r3)], build_id="b20261208-0002", compat=compat,
                                        generated=TIMES[3], importer="fixture",
                                        inputs={"fixture": {"osm": [{"url": "synthetic"}]}},
                                        min_game_overrides={tile_b: TOO_NEW}), cdn)
        wp.apply_local(wp.prepare_retire(read, [tile_c], generated=TIMES[3], compat=compat), cdn)
        shutil.copytree(cdn, out / "g3")

    summaries = {g: wi.verify(wi.make_reader(str(out / g))) for g in ("g1", "g2", "g3")}
    country = json.loads(wi.zstd_decompress((out / "g2" / wi.CATALOGUE_PREFIX / cat.countries[0]["file"]).read_bytes()))
    line = country["lines"][0]
    index3 = wi.read_index(wi.make_reader(str(out / "g3")), wi.read_head(wi.make_reader(str(out / "g3"))))
    changed = sorted(k for k, e in index3["tiles"].items() if e["v"] > 1)
    info = {
        "format": FIXTURE_FORMAT, "format_version": 1,
        "trees": {g: {"generation": s["generation"], "tiles": s["tiles"], "catalogue": s["catalogue"],
                      "overview": s["overview"]} for g, s in summaries.items()},
        "tiles": {"ring": ring_keys, "changed": tile_a, "too_new": tile_b, "too_new_min_game": TOO_NEW,
                  "retired": tile_c, "new": tile_d, "all_changed_in_g3": changed},
        "line": {"id": line["id"], "ref": line["ref"], "variants": [v["relation"] for v in line["variants"]]},
        "notes": "g3 is two publishes (build at generation 3, retire at generation 4); see cdn_fixture.py.",
    }
    (out / "fixture.json").write_text(json.dumps(info, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return info
