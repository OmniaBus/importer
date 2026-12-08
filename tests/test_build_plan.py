"""Build planning: areas, ranges, lines -> chunks; weekly skip (ADR 0019 §3)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from omniabus_importer import build_plan as bp
from omniabus_importer import world_index as wi
from omniabus_importer.grid import TileId

GEOID = '[geoid.g]\nurl = "https://x/g.tif"\nsha256 = "' + "a" * 64 + '"\n'


def areas(*blocks: str) -> bp.AreaConfig:
    return bp.parse_areas("format = 1\n" + GEOID + "".join(blocks))


def area(aid="linz", bbox="[14.20, 48.24, 14.40, 48.37]", weekly="true", cc='["AT"]',
         osm='["https://x/ooe.osm.pbf"]') -> str:
    return (f'[[area]]\nid = "{aid}"\nbbox = {bbox}\nosm = {osm}\ndem = ["/vsicurl/https://x/d.tif"]\n'
            f'geoid = "g"\ncc = {cc}\nweekly = {weekly}\n')


def test_repository_build_areas():
    cfg = bp.load_areas(Path(__file__).parents[1] / "ci" / "build-areas.toml")
    linz = cfg.area("linz")
    assert len(linz.tiles()) == 90  # x8838-8847 y5670-5678 (ADR 0019 §1)
    assert linz.tiles()[0] == "14/8838/5670" and linz.cc == ("AT",) and linz.weekly
    p = bp.plan(cfg, areas=["linz"])
    assert [len(c.tiles) for c in p.chunks] == [90]


def test_area_validation():
    for block, msg in [(area(aid="Linz"), "area id"), (area(bbox="[14.4, 48, 14.2, 49]"), "bbox"),
                       (area(cc='["at"]'), "cc"), (area(osm='["http://x"]'), "https"),
                       (area().replace('geoid = "g"', 'geoid = "h"'), "geoid")]:
        with pytest.raises(bp.PlanError, match=msg):
            areas(block)
    with pytest.raises(bp.PlanError, match="unique"):
        areas(area(), area())
    with pytest.raises(bp.PlanError, match="no \\[\\[area\\]\\]"):
        areas()
    with pytest.raises(bp.PlanError, match="format"):
        bp.parse_areas("format = 2\n")
    with pytest.raises(bp.PlanError, match="geoid g"):
        bp.parse_areas('format = 1\n[geoid.g]\nurl = "http://x"\nsha256 = "x"\n')
    with pytest.raises(bp.PlanError, match="no build area"):
        areas(area()).area("wien")


def test_plan_union_and_assignment():
    cfg = areas(area(), area(aid="east", bbox="[14.38, 48.24, 14.50, 48.30]"))
    p = bp.plan(cfg, areas=["east"])
    # Overlapping tiles belong to the first area in file order.
    assert {p.assignment[t] for t in cfg.area("linz").tiles() if t in p.assignment} == {"linz"}
    assert any(a == "east" for a in p.assignment.values())
    r = bp.plan(cfg, tile_range="14/8838-8839/5670")
    assert r.tiles == ["14/8838/5670", "14/8839/5670"]
    with pytest.raises(bp.PlanError, match="no build area"):
        bp.plan(cfg, tile_range="14/100/100")
    # Line tiles outside every area take the line's area.
    lp = bp.plan(cfg, line=("linz", ["14/8838/5670", "14/8000/5000"]))
    assert lp.assignment == {"14/8838/5670": "linz", "14/8000/5000": "linz"}
    assert len(lp.chunks) == 2  # different z8 cells
    with pytest.raises(bp.PlanError, match="nothing to build"):
        bp.plan(cfg)


def test_chunks_are_compact_bounded_and_deterministic():
    cfg = areas(area(bbox="[14.0, 48.0, 14.9, 48.6]"))
    p = bp.plan(cfg, areas=["linz"])
    assert sum(len(c.tiles) for c in p.chunks) == len(cfg.area("linz").tiles())
    assert all(len(c.tiles) <= bp.CHUNK_TILES for c in p.chunks)
    for c in p.chunks:
        cells = {(wi.check_tile_key(t)[1] >> 6, wi.check_tile_key(t)[2] >> 6) for t in c.tiles}
        assert len(cells) == 1
    assert [c.tiles for c in p.chunks] == [c.tiles for c in bp.plan(cfg, areas=["linz"]).chunks]
    assert [c.id for c in p.chunks] == [f"c{i:03d}" for i in range(len(p.chunks))]
    w, s, e, n = p.chunks[0].bbox()
    tw, _ts, _te, tn = TileId.parse(p.chunks[0].tiles[0]).bounds()
    assert w < tw and n > tn  # 2 km buffer
    with pytest.raises(bp.PlanError, match="more than 1"):
        bp.plan(cfg, areas=["linz"], max_chunks=1)
    # A z11 decision cell is never split across chunks; a chunk can hold several.
    cells = [{bp.decision_cell(t) for t in c.tiles} for c in p.chunks]
    assert all(not (a & b) for i, a in enumerate(cells) for b in cells[i + 1:])
    assert any(len(c) > 1 for c in cells)
    with pytest.raises(bp.PlanError, match="smaller than one z11 cell"):
        bp.plan(cfg, areas=["linz"], chunk_tiles=7)


def test_weekly_skip_needs_same_importer_and_inputs():
    cfg = areas(area())
    inputs = {"osm": [{"url": "https://x/ooe.osm.pbf", "md5": "m1", "sha256": "s", "snapshot": "t"}],
              "dem": [{"url": "/vsicurl/https://x/d.tif"}], "geoid": {"name": "g", "sha256": "a" * 64}}
    live = {"tiles": {"14/8838/5670": {"b": "b1"}, "14/8839/5670": {"b": "b2"}},
            "builds": {"b1": {"importer": "0.1+abc", "inputs": {"linz": inputs}},
                       "b2": {"importer": "0.1+old", "inputs": {"linz": inputs}}}}
    now = {"linz": bp.area_inputs(cfg.area("linz"), {"https://x/ooe.osm.pbf": "m1"}, cfg.geoids)}
    p = bp.plan(cfg, tile_range="14/8838-8840/5670", live_index=live, importer="0.1+abc", inputs=now)
    assert p.skipped == ["14/8838/5670"] and p.tiles == ["14/8839/5670", "14/8840/5670"]
    assert bp.plan(cfg, tile_range="14/8838-8840/5670", live_index=live, importer="0.1+abc", inputs=now,
                   force=True).skipped == []
    now2 = {"linz": bp.area_inputs(cfg.area("linz"), {"https://x/ooe.osm.pbf": "m2"}, cfg.geoids)}
    assert bp.plan(cfg, tile_range="14/8838/5670-5671", live_index=live, importer="0.1+abc",
                   inputs=now2).skipped == []
    assert bp._inputs_key({"osm": [{"url": 1}]}) is None and bp._inputs_key(None) is None


def test_parse_line_and_matrix():
    assert bp.parse_line("linz:r32260") == ("linz", 32260)
    with pytest.raises(bp.PlanError, match="area id"):
        bp.parse_line("linz:32260")
    cfg = areas(area())
    p = bp.plan(cfg, tile_range="14/8838-8839/5670")
    assert bp.matrix(p) == [{"chunk": "c000", "area": "linz", "count": 2}]
    m = bp.chunk_entries(p, cfg)
    assert m == [{"chunk": "c000", "area": "linz", "tiles": "14/8838/5670 14/8839/5670", "count": 2,
                  "context": m[0]["context"], "bbox": m[0]["bbox"], "osm": "https://x/ooe.osm.pbf", "dem": "/vsicurl/https://x/d.tif",
                  "geoid": "g", "cc": "AT"}]
    assert len(m[0]["bbox"].split()) == 4


def test_line_tiles_from_a_scan(tmp_path):
    from conftest import OsmBuilder, make_town
    from omniabus_importer.catalogue_scan import scan_extract
    pbf = make_town(OsmBuilder()).write(tmp_path / "t.osm.pbf")
    scan = scan_extract(pbf)
    tiles = bp.line_tiles(scan, 500)
    assert len(tiles) >= 9  # route tiles + 1 ring
    with pytest.raises(bp.PlanError, match="no line"):
        bp.line_tiles(scan, 999)


def test_line_ids_resolve_like_the_catalogue(tmp_path):
    """A route_master id, the lowest variant id and any variant id name the same line; when the
    extract lacks the master (a bbox cut), the published catalogue resolves it."""
    from conftest import OsmBuilder, make_town
    from omniabus_importer.catalogue import build_catalogue
    from omniabus_importer.catalogue_scan import scan_extract
    b = make_town(OsmBuilder())
    b.relation(501, [("n", 21, "stop"), ("w", 101, ""), ("n", 20, "stop"), ("w", 100, "")],
               type="route", route="bus", ref="99", name="Bus 99: Beta => Alpha", operator="Test Linien")
    with_master = OsmBuilder(b.nodes, b.ways, b.relations + [])
    with_master.relation(600, [("r", 500, ""), ("r", 501, "")], type="route_master", route_master="bus", ref="99")
    full = scan_extract(with_master.write(tmp_path / "full.osm.pbf"))
    cut = scan_extract(b.write(tmp_path / "cut.osm.pbf"))
    want = bp.line_tiles(full, 600)
    assert bp.line_tiles(full, 500) == bp.line_tiles(full, 501) == want
    assert bp.line_tiles(cut, 500) == want  # master-less fallback line r500
    with pytest.raises(bp.PlanError, match="catalogue"):
        bp.line_tiles(cut, 600)
    cat = build_catalogue([full], snapshot="20261201T000000Z", fallback_cc="AT")
    doc = json.loads(wi.zstd_decompress(next(v for k, v in cat.files.items() if k.endswith(".AT.json.zst"))))
    assert [l["id"] for l in doc["lines"]] == ["r600"]
    assert bp.line_tiles(cut, 600, doc["lines"]) == want
    # Variants missing from the extract come from the catalogue's tile lists.
    empty = scan_extract(OsmBuilder(b.nodes[:1]).write(tmp_path / "empty.osm.pbf"))
    assert bp.line_tiles(empty, 600, doc["lines"]) == want


REAL = Path("/tmp/omnia-shared/data")


@pytest.mark.skipif(not (REAL / "osm/linz-261201.osm.pbf").is_file(), reason="needs the local Linz data")
def test_line_38_ids_resolve_to_the_same_22_tiles():
    from omniabus_importer.catalogue_scan import scan_extract
    scan = scan_extract(str(REAL / "osm/linz-261201.osm.pbf"))
    cat = next((REAL / "catalogue").glob("*.AT.json.zst"))
    lines = json.loads(wi.zstd_decompress(cat.read_bytes()))["lines"]
    got = [bp.line_tiles(scan, rel, lines) for rel in (1148642, 32260, 1148636)]
    assert len(got[0]) == 22 and got[0] == got[1] == got[2]


def test_plan_script_fetches_inputs_of_owner_areas(tmp_path, monkeypatch):
    """A requested area's tile owned by an earlier area takes that area's sources; the plan must
    carry that area's inputs and extracts."""
    import importlib.util
    import sys
    root = Path(__file__).resolve().parents[1]
    cfg = tmp_path / "areas.toml"
    cfg.write_text("format = 1\n" + GEOID + area(aid="first", bbox="[14.20, 48.24, 14.25, 48.30]",
                                                 osm='["https://x/a.osm.pbf"]') + area(osm='["https://x/b.osm.pbf"]'))
    sys.path.insert(0, str(root / "ci"))
    try:
        spec = importlib.util.spec_from_file_location("plan_build", root / "ci/plan_build.py")
        pb = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pb)
    finally:
        sys.path.remove(str(root / "ci"))

    def fake_fetch(url, dst, *a, **k):
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        Path(dst).write_text("m-" + url.rsplit("/", 1)[1] + "\n")
        return url, "", None
    monkeypatch.setattr(pb, "fetch", fake_fetch)
    assert pb.main(["--config", str(cfg), "--out", str(tmp_path / "p"), "--areas", "linz", "--live", ""]) == 0
    plan = json.loads((tmp_path / "p/plan.json").read_text())
    assert sorted(plan["inputs"]) == ["first", "linz"]
    assert plan["extracts"] == ["https://x/a.osm.pbf", "https://x/b.osm.pbf"]
    assert {c["area"] for c in plan["chunks"]} == {"first", "linz"}


def test_areas_do_not_revive_retired_tiles_and_runs_are_capped():
    cfg = areas(area())
    live = {"tiles": {}, "builds": {}, "retired": {"14/8838/5670": 3}}
    p = bp.plan(cfg, areas=["linz"], live_index=live)
    assert "14/8838/5670" in p.skipped and "14/8838/5670" not in p.tiles
    # An explicit range or line (or force) builds it again.
    assert "14/8838/5670" in bp.plan(cfg, areas=["linz"], tile_range="14/8838/5670", live_index=live).tiles
    assert "14/8838/5670" in bp.plan(cfg, line=("linz", ["14/8838/5670"]), live_index=live).tiles
    assert "14/8838/5670" in bp.plan(cfg, areas=["linz"], live_index=live, force=True).tiles
    with pytest.raises(bp.PlanError, match="per run"):
        bp.plan(cfg, areas=["linz"], max_tiles=10)


def test_decision_cells_and_context():
    # 14/8838..8839/5670 lie in z11 cell (1104, 708) [x 8832-8839, y 5664-5671] -> 10 x 10 context.
    ctx = bp.decision_tiles(["14/8838/5670", "14/8839/5670"])
    assert len(ctx) == 100 and ctx[0] == "14/8831/5663" and ctx[-1] == "14/8840/5672"
    assert len(bp.decision_tiles(["14/8838/5670", "14/8840/5670"])) == 180  # two neighbouring cells
    assert bp.decision_tiles(["14/0/0"])[0] == "14/0/0" and len(bp.decision_tiles(["14/0/0"])) == 81  # grid edge
    cfg = areas(area())
    p = bp.plan(cfg, areas=["linz"])  # Linz: 90 tiles in 4 z11 cells, 1 chunk (≤ 120)
    assert len(p.chunks) == 1 and len({bp.decision_cell(t) for t in p.chunks[0].tiles}) == 4


def test_chunks_only_join_touching_cells():
    cfg = areas(area(bbox="[13.60, 48.00, 14.60, 48.55]"))
    p = bp.plan(cfg, areas=["linz"])
    for c in p.chunks:
        cells = sorted({bp.decision_cell(t) for t in c.tiles})
        # every cell touches another cell of its chunk: the decided area stays compact
        assert len(cells) == 1 or all(any(abs(a[0] - b[0]) <= 1 and abs(a[1] - b[1]) <= 1 for b in cells if b != a)
                                      for a in cells)
        xs = [x for x, _ in cells]
        ys = [y for _, y in cells]
        assert max(xs) - min(xs) <= 2 and max(ys) - min(ys) <= 2


def test_a_z11_cell_has_one_area():
    cfg = areas(area(), area(aid="urfahr", bbox="[14.20, 48.37, 14.40, 48.45]", osm='["https://x/c.osm.pbf"]'))
    p = bp.plan(cfg, areas=["linz", "urfahr"])
    seen: dict = {}
    for c in p.chunks:
        for cell in {bp.decision_cell(t) for t in c.tiles}:
            assert cell not in seen, f"cell {cell} in {seen.get(cell)} and {c.id}"
            seen[cell] = c.id
    assert {p.assignment[t] for t in p.assignment if bp.decision_cell(t) == (1104, 708)} == {"linz"}


def test_diagonal_line_chunks_stay_small():
    cfg = areas(area(bbox="[13.60, 48.00, 14.60, 48.55]"))
    line = [f"14/{8800 + i}/{5650 + i + d}" for i in range(26) for d in (0, 1, 2)]  # ~40 km diagonal
    p = bp.plan(cfg, line=("linz", line))
    for c in p.chunks:
        cells = {bp.decision_cell(t) for t in c.tiles}
        assert max(x for x, _ in cells) - min(x for x, _ in cells) < bp.MAX_CHUNK_CELLS
        assert max(y for _, y in cells) - min(y for _, y in cells) < bp.MAX_CHUNK_CELLS
        w, s, e, n = c.bbox()
        assert (e - w) * 74 < 35 and (n - s) * 111 < 35  # km


def test_cell_area_does_not_depend_on_the_request():
    cfg = areas(area(), area(aid="urfahr", bbox="[14.20, 48.37, 14.40, 48.45]", osm='["https://x/c.osm.pbf"]'))
    by_area = bp.plan(cfg, areas=["linz", "urfahr"]).assignment
    by_range = bp.plan(cfg, tile_range="14/8838/5664-5666").assignment
    assert all(by_range[t] == by_area[t] for t in by_range)
