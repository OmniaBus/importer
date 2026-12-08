"""The mini CDN fixture, the overview render and the world CLI commands (ADR 0019)."""

from __future__ import annotations

import io
import json
import shutil
from pathlib import Path

import pytest
from PIL import Image

from omniabus_importer import cdn_fixture, overview
from omniabus_importer import world_index as wi
from omniabus_importer.cli import main as cli


@pytest.fixture(scope="module")
def fixture_dir(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("fixture") / "cdn"
    cdn_fixture.write_fixture(out)
    return out


def _state(root: Path):
    read = wi.make_reader(str(root))
    head = wi.read_head(read)
    return read, head, wi.read_index(read, head)


def test_fixture_trees(fixture_dir):
    info = json.loads((fixture_dir / "fixture.json").read_text())
    t = info["tiles"]
    _, h1, i1 = _state(fixture_dir / "g1")
    _, h2, i2 = _state(fixture_dir / "g2")
    r3, h3, i3 = _state(fixture_dir / "g3")
    assert (h1["generation"], h2["generation"], h3["generation"]) == (1, 2, 4)
    assert "catalogue" not in h1 and "overview" not in h1
    assert "catalogue" in h2 and "overview" in h2 and h3["catalogue"] == h2["catalogue"]
    assert i1["tiles"] == i2["tiles"] and sorted(i1["tiles"]) == sorted(t["ring"])
    assert i3["tiles"][t["changed"]]["v"] == 2 and i3["tiles"][t["changed"]]["min_game"] == "0.2.0"
    assert i3["tiles"][t["too_new"]]["v"] == 2 and i3["tiles"][t["too_new"]]["min_game"] == "99.0.0"
    assert i3["retired"] == {t["retired"]: 1} and t["retired"] not in i3["tiles"]
    assert i3["tiles"][t["new"]]["v"] == 1
    # build-tiles decides the cell from the same inputs: only the two tiles that changed change.
    assert t["all_changed_in_g3"] == sorted([t["changed"], t["too_new"]])
    assert info["line"]["id"] == "r600" and info["line"]["variants"] == [500, 501]
    cat = wi.read_catalogue_index(r3, h3)
    assert [c["cc"] for c in cat["countries"]] == ["AT"]
    country = json.loads(wi.zstd_decompress(r3(wi.CATALOGUE_PREFIX + cat["countries"][0]["file"])))
    line = country["lines"][0]
    assert line["ref"] == "99" and len(line["variants"]) == 2
    assert [country["stops"][i][0] for i in line["variants"][0]["stops"]] == ["Westend", "Rathaus", "Markt", "Ostbahnhof"]
    ov = wi.read_overview_index(r3, h3)
    assert set(ov["levels"]) == {"6", "10"}
    for g in ("g1", "g2", "g3"):
        wi.verify(wi.make_reader(str(fixture_dir / g)))


def test_fixture_tiles_are_real_tiles(fixture_dir):
    read, _h, idx = _state(fixture_dir / "g2")
    e = idx["tiles"]["14/8841/5674"]
    assert e["fmt"] == "0.9" and {"tile.json", "terrain.bin", "meshes.glb"} <= set(e["parts"])
    p = e["parts"]["tile.json"]
    meta = json.loads(wi.zstd_decompress(read(wi.part_key("14/8841/5674", p["sha256"], "tile.json"))))
    assert meta["terrain"]["width"] == cdn_fixture.SAMPLES


def test_fixture_refuses_a_full_directory(tmp_path):
    (tmp_path / "x").write_text("x")
    with pytest.raises(ValueError, match="not empty"):
        cdn_fixture.write_fixture(tmp_path)


def test_overview_render(tmp_path):
    from conftest import OsmBuilder
    b = OsmBuilder()
    ids = [b.node(i + 1, dx, dy) for i, (dx, dy) in enumerate(((-2000, -2000), (2000, -2000), (2000, 2000), (-2000, 2000)))]
    b.way(1, ids + ids[:1], natural="water")
    b.node(10, -3000, 0)
    b.node(11, 3000, 0)
    b.way(2, [10, 11], highway="motorway")
    b.way(3, [10, 11], waterway="river")
    pbf = b.write(tmp_path / "o.osm.pbf")
    from conftest import LAT0, LON0
    idx = overview.render(pbf, (LON0 - 0.1, LAT0 - 0.1, LON0 + 0.1, LAT0 + 0.1), tmp_path / "ov")
    assert idx["format"] == overview.FORMAT and set(idx["levels"]) == {"6", "10"}
    key, r = next(iter(idx["levels"]["10"].items()))
    data = (tmp_path / "ov" / key / f"{r['sha256']}.webp").read_bytes()
    assert wi.sha256(data) == r["sha256"] and len(data) == r["size"]
    img = Image.open(io.BytesIO(data)).convert("RGB")
    assert img.size == (256, 256)
    colours = {img.getpixel((x, y)) for x in range(0, 256, 8) for y in range(0, 256, 8)}
    assert len(colours) > 2  # land, water, road
    assert json.loads((tmp_path / "ov" / "index.json").read_text()) == idx
    with pytest.raises(overview.OverviewError, match="bbox"):
        overview.render(pbf, (10, 10, 9, 11), tmp_path / "x")
    with pytest.raises(overview.OverviewError, match="more than"):
        overview.render(pbf, (0, 0, 60, 60), tmp_path / "x", levels=(10,))


def test_cli_publish_local_plan_verify_objects(fixture_dir, tmp_path, capsys):
    g2 = fixture_dir / "g2"
    assert cli(["world-verify", f"file://{g2}"]) == 0
    assert "generation 2 OK" in capsys.readouterr().out
    assert cli(["world-verify", str(g2), "--generation", "3"]) == 2
    # Objects list of the live head (for the GC planner).
    head = g2 / wi.head_key(wi.sha256((g2 / wi.HEAD_KEY).read_bytes()))
    assert cli(["world-objects", str(g2), "--head", str(head)]) == 0
    keys = capsys.readouterr().out.split()
    assert wi.head_key(wi.sha256(head.read_bytes())) in keys
    assert any(k.startswith("sources/world/1/b/") and k.endswith("/") for k in keys)
    assert all((g2 / k).exists() for k in keys)

    # publish-local into a copy: retire, then rebuild nothing to retire.
    cdn = tmp_path / "cdn"
    shutil.copytree(g2, cdn)
    assert cli(["publish-local", str(cdn), "--retire", "14/8840/5673"]) == 0
    assert "generation 3" in capsys.readouterr().out
    assert cli(["publish-local", str(cdn), "--retire", "14/1/1"]) == 0
    assert "no listed tile" in capsys.readouterr().out
    assert cli(["publish-local", str(cdn)]) == 2
    assert "nothing to publish" in capsys.readouterr().err

    # Staged plans against a live tree.
    assert cli(["world-plan-retire", "--live", str(cdn), "--range", "14/8844/5675", "--out",
                str(tmp_path / "plan-r")]) == 0
    plan = json.loads((tmp_path / "plan-r" / "plan.json").read_text())
    assert plan["live_generation"] == 3 and plan["generation"] == 4
    assert cli(["world-plan-retire", "--live", str(cdn), "--range", "14/1/1", "--out", str(tmp_path / "p0")]) == 0
    assert not (tmp_path / "p0").exists()
    assert cli(["world-plan-build", "--live", str(cdn), "--region", str(tmp_path / "missing"), "--build-id", "b1",
                "--importer", "x", "--out", str(tmp_path / "p1")]) == 2


def test_cli_publish_local_regions_and_catalogue(tmp_path, capsys):
    from conftest import LAT0, LON0, OsmBuilder, build_town_region, make_town  # noqa: F401
    from test_world_index import _catalogue_dir, make_region
    region = make_region(tmp_path / "r", {"14/8842/5674": {"tile.json": b"{}", "terrain.bin": b"t"}})
    cdn = tmp_path / "cdn"
    assert cli(["publish-local", str(cdn), "--region", str(region), "--cc", "AT", "--generated",
                "2026-12-08T00:00:00Z"]) == 0
    out = capsys.readouterr().out
    assert "generation 1 (build b20261208-000000-local)" in out and "verified generation 1" in out
    cat = _catalogue_dir(tmp_path / "cat", "20261201T000000Z")
    assert cli(["publish-local", str(cdn), "--catalogue", str(cat)]) == 0
    assert cli(["publish-local", str(cdn), "--catalogue", str(cat)]) == 0
    assert "catalogue unchanged" in capsys.readouterr().out
    assert cli(["world-plan-catalogue", "--live", str(cdn), "--catalogue", str(cat), "--force",
                "--out", str(tmp_path / "pc")]) == 0
    assert json.loads((tmp_path / "pc" / "plan.json").read_text())["generation"] == 3
    assert cli(["world-plan-build", "--live", str(cdn), "--region", str(region), "--build-id", "b2",
                "--importer", "x", "--out", str(tmp_path / "pb")]) == 2  # no chunk.json, no --cc
    (region / "chunk.json").write_text(json.dumps({"cc": ["AT"]}))
    assert cli(["world-plan-build", "--live", str(cdn), "--region", str(region), "--build-id", "b2",
                "--importer", "x", "--out", str(tmp_path / "pb")]) == 0
    assert json.loads((tmp_path / "pb" / "plan.json").read_text())["summary"]["unchanged"] == 1
    assert cli(["world-plan-build", "--live", str(cdn), "--region", str(region), "--build-id", "b2", "--first",
                "--importer", "x", "--out", str(tmp_path / "pb2")]) == 2
    assert cli(["publish-local", str(cdn), "--region", str(region), "--compat", str(tmp_path / "none.toml")]) == 2


def test_cli_overview(tmp_path, capsys):
    from conftest import LAT0, LON0, OsmBuilder
    b = OsmBuilder()
    b.node(1, 0, 0)
    b.node(2, 100, 0)
    b.way(1, [1, 2], highway="primary")
    pbf = b.write(tmp_path / "o.osm.pbf")
    bbox = [str(v) for v in (LON0 - 0.01, LAT0 - 0.01, LON0 + 0.01, LAT0 + 0.01)]
    assert cli(["overview", "--pbf", pbf, "--bbox", *bbox, "--out", str(tmp_path / "ov")]) == 0
    assert "z6 1 tiles, z10 1 tiles" in capsys.readouterr().out
    assert cli(["overview", "--pbf", pbf, "--bbox", "1", "1", "0", "2", "--out", str(tmp_path / "x")]) == 2


def test_fixture_is_deterministic(fixture_dir, tmp_path):
    again = tmp_path / "again"
    cdn_fixture.write_fixture(again)
    a = {p.relative_to(fixture_dir): p.read_bytes() for p in fixture_dir.rglob("*") if p.is_file()}
    b = {p.relative_to(again): p.read_bytes() for p in again.rglob("*") if p.is_file()}
    assert a == b


def test_publish_local_refuses_a_foreign_directory(tmp_path, capsys):
    from test_world_index import make_region
    region = make_region(tmp_path / "r", {"14/8842/5674": {"t.bin": b"1"}})
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "notes.txt").write_text("x")
    assert cli(["publish-local", str(foreign), "--region", str(region), "--cc", "AT"]) == 2
    assert "Pass --first" in capsys.readouterr().err
    assert cli(["publish-local", str(foreign), "--region", str(region), "--cc", "AT", "--first"]) == 0


def test_catalogue_country_codes_are_checked():
    bad = {"format": wi.CATALOGUE_INDEX_FORMAT, "snapshot": "s", "countries": [
        {"cc": "../x", "file": f"{'a' * 64}.../x.json.zst", "sha256": "a" * 64, "size": 1}]}
    with pytest.raises(wi.WorldError, match="bad catalogue country"):
        wi.check_catalogue_index(bad)


def test_publish_local_twice_a_day(tmp_path, capsys):
    from test_world_index import make_region
    cdn = tmp_path / "cdn"
    for n, t in enumerate(("2026-12-08T10:00:00Z", "2026-12-08T11:30:00Z")):
        region = make_region(tmp_path / f"r{n}", {"14/8842/5674": {"t.bin": str(n).encode()}})
        assert cli(["publish-local", str(cdn), "--region", str(region), "--cc", "AT", "--generated", t]) == 0
    out = capsys.readouterr().out
    assert "b20261208-100000-local" in out and "b20261208-113000-local" in out


def test_cli_reports_bad_input_without_a_traceback(tmp_path, capsys):
    (tmp_path / "x").write_text("x")
    assert cli(["cdn-fixture", str(tmp_path)]) == 2
    assert "not empty" in capsys.readouterr().err
    bad = tmp_path / "inputs.json"
    bad.write_text("{nope")
    assert cli(["world-plan-build", "--live", str(tmp_path / "live"), "--region", str(tmp_path), "--build-id", "b1",
                "--importer", "x", "--inputs", str(bad), "--out", str(tmp_path / "o")]) == 2
