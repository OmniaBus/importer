"""build_tiles / `omniabus-import build-tiles`: region-free builds whose tiles do not depend on the
chunk they are built in, with the route pieces and stops of every transit relation (ADR 0019)."""

import json
from dataclasses import replace

import numpy as np
import pytest

from conftest import LAT0, LON0, make_town, read_meta
from omniabus_importer.cli import main
from omniabus_importer.grid import TileId, tiles_covering
from omniabus_importer.osm_routes import routes_in_bbox
from omniabus_importer.route_pieces import stitch
from omniabus_importer.tile_build import RegionConfig, build_tiles, decision_plan, frame_cell, margin_rings

Z = 16
BOX = (LON0 - 0.0045, LAT0 - 0.0005, LON0 + 0.0045, LAT0 + 0.0005)


def _transit_town(osm):
    """The fixture town plus a tram line (east -> west, its first way stored the other way round)
    with a platform way and a stop that is a platform in it, and a trolleybus line with a gap that
    runs on east, over the edge of a z14 frame cell (z17 tiles 70743 | 70744)."""
    make_town(osm)
    osm.node(60, -150, -8, name="Alpha", public_transport="platform")
    osm.node(61, -150, -10)
    osm.node(62, -140, -10)
    osm.node(63, -140, -8)
    osm.way(120, [60, 61, 62, 63, 60], public_transport="platform", name="Alpha Steig")
    osm.relation(600, [("n", 20, "platform"), ("w", 120, "platform"), ("w", 101, ""), ("w", 100, "")],
                 type="route", route="tram", ref="T", name="Tram T")
    osm.node(64, 450, 0)
    osm.way(104, [5, 64], highway="secondary", name="Hauptstrasse")  # on east, over a z14 cell edge
    osm.relation(601, [("w", 100, ""), ("w", 101, ""), ("w", 104, ""), ("w", 103, "")], type="route",
                 route="trolleybus", ref="O")
    osm.relation(602, [("w", 100, "")], type="route", route="hiking", ref="H")
    for i, dx in enumerate((-300, -100, 100, 300)):  # a tram on its own track 60 m south of the road
        osm.node(70 + i, dx, -60)
    osm.way(130, [70, 71, 72, 73], railway="tram")
    osm.relation(603, [("w", 130, "")], type="route", route="tram", ref="S")
    osm.way(131, [1, 2, 3, 4, 5], railway="tram")  # embedded in the main road
    osm.relation(604, [("w", 131, "")], type="route", route="tram", ref="E")
    return osm


@pytest.fixture
def transit_town(osm, tmp_path):
    return _transit_town(osm).write(tmp_path / "transit.osm.pbf")


def _build(pbf, dem, tiles, out):
    build_tiles(RegionConfig("x", pbf, dem, tiles, geoid=48.0, samples=33), str(out))
    return json.loads((out / "manifest.json").read_text())


def test_routes_in_bbox_reads_every_transit_relation(transit_town):
    routes = {r.relation_id: r for r in routes_in_bbox(transit_town, BOX)}
    assert sorted(routes) == [500, 600, 601, 604]  # not the hiking route, not tram S (60 m south of BOX)
    tram = routes[600]
    assert tram.gaps == 0 and tram.breaks == [] and tram.point_ways[0] == 101  # 101 first, reversed to meet 100
    assert [(s.osm_type, s.osm_id, s.role) for s in tram.stops] == [("n", 20, "platform"), ("w", 120, "platform")]
    assert tram.stops[1].key == -120 and tram.stops[1].lat == pytest.approx(LAT0 - 9 / 111_200, abs=1e-6)
    assert routes[601].gaps == 1 and len(routes[601].chains()) == 2  # way 103 does not continue 101
    assert routes_in_bbox(transit_town, (LON0 + 1, LAT0 + 1, LON0 + 2, LAT0 + 2)) == []


def test_decision_plan_groups_by_frame_cell_with_a_margin():
    a, b = TileId(14, 8847, 5671), TileId(14, 8848, 5671)  # either side of a z11 cell edge
    assert frame_cell(a) == TileId(11, 1105, 708) and frame_cell(b) == TileId(11, 1106, 708)
    assert margin_rings(14, 48.3) == 1 and margin_rings(17, 48.3) == 5
    (d1, c1, w1), (d2, c2, w2) = decision_plan([b, a])
    assert (c1, w1, c2, w2) == (frame_cell(a), {a}, frame_cell(b), {b})
    assert len(d1) == len(d2) == 100 and a in d1 and b in d1 and a in d2 and b in d2  # 8 x 8 + 1 ring


def test_tiles_do_not_depend_on_the_chunk(transit_town, flat_dem, tmp_path):
    """Every part of every tile is byte-identical whether the tile is built alone, in a chunk with
    some neighbours or with all of them (decision margin + fixed frame per cell)."""
    tiles = tiles_covering(BOX, Z)
    assert len(tiles) >= 3
    west = [t for t in tiles if t.x == tiles[0].x]
    builds = {"all": tiles, "west": west, "east": [t for t in tiles if t not in west]}
    builds.update({f"one{i}": [t] for i, t in enumerate(tiles)})
    manifests = {k: _build(transit_town, flat_dem, v, tmp_path / k) for k, v in builds.items()}
    ref = manifests["all"]["tiles"]
    for name, m in manifests.items():
        for key, entry in m["tiles"].items():
            assert entry == ref[key], (name, key)
        assert "spawn" not in m or m["spawn"]["tile"] in m["tiles"], name  # never in an unwritten tile
    # A tile built alone still shares all four ground edges with its (unwritten) neighbours.
    assert read_meta(tmp_path / "one0", str(tiles[0]))["ground"]["shared_edges"] == [True] * 4


def test_route_pieces_and_stops_of_every_relation(transit_town, flat_dem, tmp_path):
    tiles = tiles_covering(BOX, Z)
    m = _build(transit_town, flat_dem, tiles, tmp_path / "t")
    assert m["lines"] == [] and "spawn" in m and m["format_version"] == "0.9"
    metas = {k: read_meta(tmp_path / "t", k) for k in m["tiles"]}
    pieces = [r for meta in metas.values() for r in meta["routes"]]
    assert {r["osm_relation"] for r in pieces} == {500, 600, 601, 603, 604}
    for r in pieces:
        assert set(r) - {"stops"} == {"osm_relation", "ref", "name", "seq", "points", "lane_offsets"}
        assert len(r["points"]) == len(r["lane_offsets"]) >= 2
    for meta in metas.values():  # seq numbers the passes of a relation through the tile
        for rel in {r["osm_relation"] for r in meta["routes"]}:
            assert sorted(r["seq"] for r in meta["routes"] if r["osm_relation"] == rel) == \
                list(range(sum(r["osm_relation"] == rel for r in meta["routes"])))
    # The stops each relation serves, on the piece that passes them. The tram runs west: platform 20
    # north of the road is on its right, platform way 120 south of it on its left. Line 99 lists its
    # stops without a platform. Relations without stops: no key.
    served = {rel: [s for r in pieces if r["osm_relation"] == rel for s in r.get("stops", [])]
              for rel in (500, 600, 601, 603, 604)}
    assert served == {500: [[20, 0, "right"], [21, 0, "right"]], 600: [[20, 20, "right"], [-120, -120, "left"]],
                      601: [], 603: [], 604: []}
    assert all(r["stops"] for r in pieces if "stops" in r), "no empty list"
    # The tram runs east -> west; stitched from its first piece it covers the whole line.
    first = max((k for k, meta in metas.items() if any(r["osm_relation"] == 600 for r in meta["routes"])),
                key=lambda k: TileId.parse(k).x)
    chain = stitch(metas, 600, first)
    pts = np.vstack([c["points"] for c in chain])
    assert max(c["gap"] for c in chain) < 0.05 and len(chain) == sum(r["osm_relation"] == 600 for r in pieces)
    assert np.hypot(*(pts[0] - pts[-1])[[0, 2]]) == pytest.approx(600, abs=5)
    stops = {s["osm_id"]: s for meta in metas.values() for s in meta["stops"]}
    assert stops[20]["role"] == "stop" and stops[21]["role"] == "stop"  # a stop in line 99 wins
    assert stops[-120]["role"] == "platform" and stops[-120]["name"] == "Alpha Steig"


def test_a_stop_without_a_platform_gets_the_one_another_line_lists(osm, flat_dem, tmp_path):
    # Line 7 (eastbound) lists only its stop; the platform of that name is a member of tram T.
    _transit_town(osm)
    osm.node(65, -145, 0, name="Alpha Steig", public_transport="stop_position")
    osm.relation(605, [("n", 65, "stop"), ("w", 100, ""), ("w", 101, "")], type="route", route="bus", ref="7")
    pbf = osm.write(tmp_path / "platform.osm.pbf")
    tiles = tiles_covering((LON0 - 0.0021, LAT0 - 0.0002, LON0 - 0.0019, LAT0 + 0.0002), Z)
    m = _build(pbf, flat_dem, tiles, tmp_path / "x")
    served = [s for k in m["tiles"] for r in read_meta(tmp_path / "x", k)["routes"] if r["osm_relation"] == 605
              for s in r.get("stops", [])]
    assert served == [[65, -120, "right"]]


def test_cli_build_tiles(transit_town, flat_dem, tmp_path, capsys, monkeypatch):
    from omniabus_importer import cli
    monkeypatch.setattr(cli, "build_tiles", lambda cfg, out, progress: build_tiles(replace(cfg, samples=33), out))
    t = tiles_covering(BOX, Z)[0]
    out = tmp_path / "cli"
    argv = ["build-tiles", "--pbf", transit_town, "--dem", flat_dem, "--geoid-constant", "48", "--out", str(out)]
    assert main(argv) == 2 and "give --tile or --range" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(argv + ["--range", "16/5-4/1"])
    rng = f"{t.z}/{t.x}-{t.x}/{t.y}"
    with pytest.raises(SystemExit):  # refused before 268 million tile ids are made
        main(argv + ["--range", "14/0-16383/0-16383"])
    far = TileId(t.z, t.x + 64, t.y)  # another frame cell far away: too much to decide in one call
    assert main(argv + ["--tile", str(t), "--tile", str(far), "--max-tiles", "40"]) == 2
    assert "frame cells" in capsys.readouterr().err
    assert main(argv + ["--range", rng, "--tile", str(t), "--name", "Town"]) == 0
    m = json.loads((out / "manifest.json").read_text())
    assert list(m["tiles"]) == [str(t)] and read_meta(out, str(t))["name"] == "Town"


def test_cli_build_tiles_takes_several_tiles_per_flag(monkeypatch, capsys):
    """`--tile a b c` (as ci/build_chunk.py passes a chunk) and repeated `--tile`/`--range` mix."""
    from omniabus_importer import cli
    seen = []
    monkeypatch.setattr(cli, "build_tiles", lambda cfg, out, progress: seen.append(cfg.tiles) or {})
    argv = ["build-tiles", "--pbf", "p", "--dem", "d", "--geoid-constant", "48", "--out", "o"]
    assert main(argv + ["--tile", "14/8841/5671", "14/8842/5670", "14/8842/5671"]) == 0
    assert seen[-1] == [TileId(14, 8841, 5671), TileId(14, 8842, 5670), TileId(14, 8842, 5671)]
    assert main(argv + ["--tile", "14/1/2", "14/1/3", "--tile", "14/1/4",
                        "--range", "14/5-6/7", "14/9/9-10", "--range", "14/0/0"]) == 0
    assert seen[-1] == sorted({TileId(14, 1, y) for y in (2, 3, 4)} | {TileId(14, x, 7) for x in (5, 6)}
                              | {TileId(14, 9, 9), TileId(14, 9, 10), TileId(14, 0, 0)})
    with pytest.raises(SystemExit):  # a flag without a value is still refused
        main(argv + ["--tile"])
    assert "expected at least one argument" in capsys.readouterr().err


def test_a_frame_cell_edge_is_not_shared_but_the_route_continues(transit_town, flat_dem, tmp_path):
    """z17 tiles 70743 | 70744 lie in different z14 frame cells: each is decided in its own cell,
    so their common ground edge keeps a skirt, and the route pieces still meet."""
    from omniabus_importer.grid import apply, godot_transform
    a, b = TileId(17, 70743, 45398), TileId(17, 70744, 45398)
    assert frame_cell(a) != frame_cell(b)
    _build(transit_town, flat_dem, [a], tmp_path / "a")
    _build(transit_town, flat_dem, [b], tmp_path / "b")
    ma, mb = read_meta(tmp_path / "a", str(a)), read_meta(tmp_path / "b", str(b))
    assert ma["ground"]["shared_edges"] == [True, False, True, True]  # NE-SE faces the other cell
    assert mb["ground"]["shared_edges"] == [True, True, True, False]
    m = godot_transform(a.frame(), b.frame())
    ends = [(r["osm_relation"], apply(m, np.asarray(r["points"][-1], float)[None])[0]) for r in ma["routes"]]
    starts = {r["osm_relation"]: np.asarray(r["points"][0], float) for r in mb["routes"]}
    east = [(rel, e) for rel, e in ends if rel == 601]  # the trolleybus runs on east
    assert len(east) == 1
    for rel, e in east:
        d = starts[rel] - e
        assert np.hypot(d[0], d[2]) < 2e-3 and abs(d[1]) < 0.05, (rel, d)



@pytest.mark.parametrize("rel", [500, 603])  # a road line, and a tram on its own track (rail bed)
def test_split_points_lie_in_line_with_the_route(transit_town, flat_dem, tmp_path, rel):
    """A split point takes the decided line's height on the same reference as the other points:
    no bump at a tile edge, and the two pieces meet."""
    tiles = tiles_covering(BOX, Z)
    m = _build(transit_town, flat_dem, tiles, tmp_path / "t")
    metas = {k: read_meta(tmp_path / "t", k) for k in m["tiles"]}
    keys = sorted((k for k, meta in metas.items() if any(r["osm_relation"] == rel for r in meta["routes"])),
                  key=lambda k: TileId.parse(k).x)
    chain = stitch(metas, rel, keys[0])
    assert len(chain) == len(keys) >= 2 and max(c["gap"] for c in chain) < 2e-3
    for a, b in zip(chain, chain[1:]):
        p, q, r = a["points"][-2], a["points"][-1], b["points"][1]
        t = np.hypot(*(q - p)[[0, 2]]) / np.hypot(*(r - p)[[0, 2]])
        assert abs(q[1] - (p[1] + t * (r[1] - p[1]))) < 0.03, (a["tile"], b["tile"], q, p, r)


def test_routes_break_at_the_antimeridian(osm, tmp_path):
    osm.node(1, 0, 0)
    from osmium.osm.mutable import Node
    osm.nodes = [Node(id=1, location=(179.9995, 0.1)), Node(id=2, location=(-179.9995, 0.1)),
                 Node(id=3, location=(-179.999, 0.1))]
    osm.way(10, [1, 2, 3], highway="primary")
    osm.relation(1, [("w", 10, "")], type="route", route="bus", ref="X")
    (r,) = routes_in_bbox(osm.write(tmp_path / "am.osm.pbf"), (-180.0, -1.0, 180.0, 1.0))
    assert r.breaks == [1] and [len(c) for c in r.chains()] == [1, 2]


def test_a_street_tram_lies_at_the_buses_height(transit_town, flat_dem, tmp_path):
    """Tram track embedded in a road: its route lies where the bus route on that road lies."""
    tiles = tiles_covering(BOX, Z)
    m = _build(transit_town, flat_dem, tiles, tmp_path / "t")
    checked = 0
    for k in m["tiles"]:
        routes = read_meta(tmp_path / "t", k)["routes"]
        bus = [np.asarray(r["points"]) for r in routes if r["osm_relation"] == 500]
        tram = [np.asarray(r["points"]) for r in routes if r["osm_relation"] == 604]
        if not bus or not tram:
            continue
        for q in tram[0]:
            near = bus[0][np.argmin(np.linalg.norm((bus[0] - q)[:, [0, 2]], axis=1))]
            if np.hypot(*(near - q)[[0, 2]]) < 0.01:
                assert abs(near[1] - q[1]) < 0.03, (k, q, near)
                checked += 1
    assert checked >= 3


def test_tiles_do_not_depend_on_the_worker_count(transit_town, flat_dem, tmp_path, monkeypatch):
    """The per-tile passes run in forked workers (parallel.py): every file is byte-identical to a
    build in a single process."""
    from omniabus_importer import parallel
    monkeypatch.setattr(parallel, "available_memory", lambda: None)  # 3 workers whatever is free here
    tiles = tiles_covering(BOX, Z)
    for jobs in (1, 3):
        build_tiles(RegionConfig("x", transit_town, flat_dem, tiles, geoid=48.0, samples=33, jobs=jobs),
                    str(tmp_path / f"j{jobs}"))
    files = {p.relative_to(tmp_path / "j1"): p.read_bytes() for p in sorted((tmp_path / "j1").rglob("*")) if p.is_file()}
    assert len(files) > len(tiles)
    for rel, raw in files.items():
        assert (tmp_path / "j3" / rel).read_bytes() == raw, rel
    assert sorted(p.relative_to(tmp_path / "j3") for p in (tmp_path / "j3").rglob("*") if p.is_file()) == list(files)


def test_jobs_must_be_positive(transit_town, flat_dem, monkeypatch, capsys):
    from omniabus_importer import parallel
    from omniabus_importer.tile_build import RegionError
    with pytest.raises(RegionError, match="jobs"):
        RegionConfig("x", transit_town, flat_dem, [TileId(Z, 0, 0)], jobs=0)
    monkeypatch.setenv(parallel.ENV_JOBS, "2")
    assert RegionConfig("x", transit_town, flat_dem, [TileId(Z, 0, 0)]).jobs == 2
    monkeypatch.setenv(parallel.ENV_JOBS, "zero")
    with pytest.raises(ValueError, match=parallel.ENV_JOBS):
        parallel.default_jobs()
    # The CLI reports it as an error, not a traceback.
    t = tiles_covering(BOX, Z)[0]
    assert main(["build-tiles", "--pbf", transit_town, "--dem", flat_dem, "--geoid-constant", "48",
                 "--out", "unused", "--tile", str(t)]) == 2
    assert f"error: {parallel.ENV_JOBS} must be a whole number" in capsys.readouterr().err
    assert main(["build-region", "--pbf", transit_town, "--dem", flat_dem, "--geoid-constant", "48",
                 "--out", "unused", "--id", "x", "--ref", "99"]) == 2
    assert f"error: {parallel.ENV_JOBS} must be a whole number" in capsys.readouterr().err


def test_cli_build_tiles_reports_stage_times_and_peak_memory(transit_town, flat_dem, tmp_path, capsys, monkeypatch):
    from omniabus_importer import cli
    monkeypatch.setattr(cli, "build_tiles", lambda cfg, out, progress: build_tiles(replace(cfg, samples=33), out,
                                                                                    progress=progress))
    t = tiles_covering(BOX, Z)[0]
    assert main(["build-tiles", "--pbf", transit_town, "--dem", flat_dem, "--geoid-constant", "48",
                 "--out", str(tmp_path / "r"), "--tile", str(t)]) == 0
    err = capsys.readouterr().err
    assert "\nbuildings\n" in err
    assert "build-tiles: " in err and "slowest stages: " in err and " worker(s)" in err
    assert "peak RSS" in err
