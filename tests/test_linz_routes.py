"""Per-tile routes on real Linz data (opt-in: needs the local extracts, ~30 min of builds).

    OMNIABUS_DATA=~/OmniaBus/data pytest tests/test_linz_routes.py

`OMNIABUS_DATA` holds osm/linz-261201.osm.pbf, dem/bev_als_dtm_1m_2025_linz38-region.tif and
dem/at_bev_GEOID_GRS80_Oesterreich.tif. `OMNIABUS_LINZ_BUILT` may name an existing
`build-tiles` output of ROUTE_TILES (same inputs) to skip the big build."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from omniabus_importer.grid import TileId
from omniabus_importer.osm_routes import routes_in_bbox
from omniabus_importer.grid import apply, godot_transform
from omniabus_importer.route_pieces import MATCH_TOLERANCE, golden, tile_metas, variant
from omniabus_importer.tile_build import RegionConfig, build_tiles

DATA = Path(os.environ.get("OMNIABUS_DATA", "/nonexistent")).expanduser()  # opt-in only: slow
PBF = DATA / "osm" / "linz-261201.osm.pbf"
DEM = DATA / "dem" / "bev_als_dtm_1m_2025_linz38-region.tif"
GEOID = DATA / "dem" / "at_bev_GEOID_GRS80_Oesterreich.tif"
LINE_38 = (32260, 1148636)  # Rudolfstraße -> Jäger im Tal, and back
LINE_33 = (32271, 1149345)  # Riesenhof <-> Pleschinger See (first way of 32271 stored reversed)
# Every tile lines 38 and 33 cross (the DEM ends at 14.338 E: 8844/5673 is filled in part).
ROUTE_TILES = ["14/8841/5673", "14/8841/5674", "14/8842/5671", "14/8842/5672", "14/8842/5673", "14/8842/5674",
               "14/8843/5672", "14/8844/5672", "14/8844/5673"]
IN_LINE = 0.15  # m, split point (exact profile) vs the line through its heightfield neighbours (docs/routes.md)
GOLDEN = Path(__file__).parent / "fixtures" / "routes" / "line38.json"

pytestmark = pytest.mark.skipif(not (PBF.is_file() and DEM.is_file() and GEOID.is_file()),
                                reason="opt-in: set OMNIABUS_DATA to the data directory")


def _cfg(tiles):
    return RegionConfig("linz", str(PBF), str(DEM), [TileId.parse(t) for t in tiles], geoid=str(GEOID),
                        name="Linz", min_dem_coverage=0.0)


@pytest.fixture(scope="module")
def built(tmp_path_factory) -> Path:
    if os.environ.get("OMNIABUS_LINZ_BUILT"):
        return Path(os.environ["OMNIABUS_LINZ_BUILT"])
    out = tmp_path_factory.mktemp("linz") / "routes"
    build_tiles(_cfg(ROUTE_TILES), str(out))
    return out


@pytest.fixture(scope="module")
def metas(built):
    return tile_metas(built)


@pytest.fixture(scope="module")
def relations():
    return {r.relation_id: r for r in routes_in_bbox(str(PBF), (14.26, 48.29, 14.35, 48.36))}


def _on_edge(key: str, point, tol: float = 0.01) -> list[str]:
    """Neighbour tiles across the tile edges this point (tile frame) lies on."""
    t = TileId.parse(key)
    lon, lat, _ = t.frame().godot_to_geodetic(np.asarray(point, float)[None])
    w, s, e, n = t.bounds()
    deg = tol / 111_000.0
    out = []
    if abs(lon[0] - w) < deg / 0.66:
        out.append(f"{t.z}/{t.x - 1}/{t.y}")
    if abs(lon[0] - e) < deg / 0.66:
        out.append(f"{t.z}/{t.x + 1}/{t.y}")
    if abs(lat[0] - n) < deg:
        out.append(f"{t.z}/{t.x}/{t.y - 1}")
    if abs(lat[0] - s) < deg:
        out.append(f"{t.z}/{t.x}/{t.y + 1}")
    return out


def test_every_relation_continues_across_every_built_edge(metas):
    """For every transit relation: a piece that ends on an edge to a built tile continues there."""
    checked = 0
    for key, meta in metas.items():
        for r in meta["routes"]:
            for nb in _on_edge(key, r["points"][-1]):
                if nb not in metas:
                    continue
                m = godot_transform(TileId.parse(key).frame(), TileId.parse(nb).frame())
                end = apply(m, np.asarray(r["points"][-1], float)[None])[0]
                gaps = [float(np.linalg.norm(np.asarray(q["points"][0], float) - end)) for q in metas[nb]["routes"]
                        if q["osm_relation"] == r["osm_relation"]]
                assert gaps and min(gaps) <= MATCH_TOLERANCE, (key, nb, r["osm_relation"], r["seq"], gaps)
                checked += 1
    assert checked > 100


@pytest.mark.parametrize("rid", LINE_38 + LINE_33)
def test_lines_38_and_33_stitch_end_to_end_with_their_stops(metas, relations, rid):
    r = relations[rid]
    v = variant(metas, rid, [s.key for s in r.stops])
    assert max(p["gap"] for p in v["pieces"]) <= MATCH_TOLERANCE
    # Every piece of the relation is used once, and the length is the relation's length.
    assert len(v["pieces"]) == sum(q["osm_relation"] == rid for m in metas.values() for q in m["routes"])
    assert v["length_m"] == pytest.approx(r.length_m(), rel=0.01)
    # Every stop position and platform of the relation is in the tiles, matched by id, beside the route.
    assert [s["osm_id"] for s in v["stops"]] == [s.key for s in r.stops]
    pts = np.asarray(v["points"])
    # Split points (exact decided profile) lie in line with the points around them (heightfield).
    ends = np.cumsum([p["points"] - (k > 0) for k, p in enumerate(v["pieces"])])[:-1] - 1
    for i in ends:
        a, q, b = pts[i - 1], pts[i], pts[i + 1]
        t = np.hypot(*(q - a)[[0, 2]]) / np.hypot(*(b - a)[[0, 2]])
        assert abs(q[1] - (a[1] + t * (b[1] - a[1]))) < IN_LINE, (rid, i, q, a, b)
    # The pieces carry the relation's stops in the catalogue's order, each with its platform on the right.
    assert [e[0] for e in v["served"]] == [st.key for st in r.served]
    assert all(e[1] and e[2] == "right" for e in v["served"]), v["served"]
    for s in v["stops"]:
        d = float(np.min(np.linalg.norm((pts - np.asarray(s["position"]))[:, [0, 2]], axis=1)))
        assert d < 40.0, (s, d)


def test_golden_line_38_matches_the_build(built):
    """tests/fixtures/routes/line38.json is what tools/routes_golden.py makes of these tiles."""
    fresh = golden(built, str(PBF), list(LINE_38))
    stored = json.loads(GOLDEN.read_text())
    assert stored["osm"]["sha256"] == fresh["osm"]["sha256"]
    for a, b in zip(stored["variants"], fresh["variants"]):
        assert [(p["tile"], p["seq"]) for p in a["pieces"]] == [(p["tile"], p["seq"]) for p in b["pieces"]]
        assert np.abs(np.asarray(a["points"]) - np.asarray(b["points"])).max() <= 0.002
        assert [s["osm_id"] for s in a["stops"]] == [s["osm_id"] for s in b["stops"]]
        assert a["served"] == b["served"]


def test_a_tile_built_alone_is_identical_to_the_chunk(built, tmp_path):
    """Chunk purity on real data: one tile on its own gives the same bytes as in the big build."""
    key = "14/8842/5672"
    build_tiles(_cfg([key]), str(tmp_path / "one"))
    one = json.loads((tmp_path / "one" / "manifest.json").read_text())["tiles"][key]
    ref = json.loads((built / "manifest.json").read_text())["tiles"][key]
    assert {p: e["sha256"] for p, e in one["parts"].items()} == {p: e["sha256"] for p, e in ref["parts"].items()}
