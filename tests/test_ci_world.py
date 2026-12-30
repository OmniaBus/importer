"""CI scripts of build-tiles.yml / publish-catalogue.yml / retire-tiles.yml without network: the
plan, the sources, the stdlib staging and the publish steps into a local rclone remote."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
import zstandard

from omniabus_importer import world_index as wi
from test_world_index import _catalogue_dir, _overview_dir, make_region

ROOT = Path(__file__).resolve().parents[1]
GEN = "2026-12-08T03:00:00Z"


def _load(name: str):
    sys.path.insert(0, str(ROOT / "ci"))
    try:
        spec = importlib.util.spec_from_file_location(name, ROOT / "ci" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path.remove(str(ROOT / "ci"))


def _stage(*args) -> subprocess.CompletedProcess:
    # -I: isolated, as in the publish job (no site-packages from the importer's environment).
    return subprocess.run([sys.executable, "-I", str(ROOT / "ci/world_stage.py"), *map(str, args)],
                          capture_output=True, text=True)


def _region(tmp_path: Path, name: str, tiles: dict) -> Path:
    r = make_region(tmp_path / name, tiles)
    (r / "cut.osm.pbf").write_bytes(name.encode())
    (r / "chunk.json").write_text(json.dumps({"chunk": "c000", "cc": ["AT"], "sources": ["cut.osm.pbf"]}))
    return r


def _publish(out: Path, bucket: Path) -> None:
    """The publish job's upload steps (tools/cdn) into a local rclone remote."""
    env = {**os.environ, "RCLONE_CONFIG_CDN_TYPE": "local"}
    remote = f"cdn:{bucket}"
    for cmd in (["upload.sh", "--apply", "content", out / "cdn", remote],
                ["upload.sh", "check", out / "head.objects", remote],
                ["switch_head.sh", out / "head", remote, "index"]):
        r = subprocess.run([str(ROOT / "tools/cdn" / cmd[0]), *map(str, cmd[1:])], env=env, capture_output=True,
                           text=True)
        assert r.returncode == 0, r.stderr


@pytest.mark.skipif(shutil.which("rclone") is None, reason="needs rclone")
def test_stage_upload_switch_verify(tmp_path):
    bucket = tmp_path / "bucket"
    bucket.mkdir()
    r1 = _region(tmp_path, "r1", {"14/8842/5674": {"tile.json": b"{}", "terrain.bin": b"t1"}})
    inputs = tmp_path / "inputs.json"
    inputs.write_text(json.dumps({"linz": {"osm": [{"url": "https://x/o.pbf", "md5": "m"}]}}))
    r = _stage("build", "--live", bucket, "--region", r1, "--build-id", "b20261208-0001", "--importer", "0+t",
               "--inputs", inputs, "--out", tmp_path / "o1", "--generated", GEN)
    assert r.returncode == 2 and "very first" in r.stderr
    r = _stage("build", "--live", bucket, "--region", r1, "--build-id", "b20261208-0001", "--importer", "0+t",
               "--inputs", inputs, "--first", "--out", tmp_path / "o1", "--generated", GEN)
    assert r.returncode == 0, r.stderr
    assert _stage("check-live", "--live", bucket, "--plan", tmp_path / "o1/plan.json").returncode == 0
    _publish(tmp_path / "o1", bucket)
    v = subprocess.run([sys.executable, str(ROOT / "ci/verify_world.py"), str(bucket), "--generation", "1"],
                       capture_output=True, text=True)
    assert v.returncode == 0, v.stderr
    assert "generation 1 OK" in v.stdout
    assert (bucket / "sources/world/1/b/b20261208-0001/cut.osm.pbf").read_bytes() == b"r1"
    # A plan is stale once its own or any other publish went live.
    assert _stage("check-live", "--live", bucket, "--plan", tmp_path / "o1/plan.json").returncode == 2
    r = _stage("catalogue", "--live", bucket, "--catalogue", _catalogue_dir(tmp_path / "cat", "20261207T000000Z"),
               "--overview", _overview_dir(tmp_path / "ov"), "--out", tmp_path / "o2", "--generated", GEN)
    assert r.returncode == 0, r.stderr
    _publish(tmp_path / "o2", bucket)
    r = _stage("check-live", "--live", bucket, "--plan", tmp_path / "o1/plan.json")
    assert r.returncode == 2 and "run this one again" in r.stderr
    r = _stage("catalogue", "--live", bucket, "--catalogue", tmp_path / "cat", "--out", tmp_path / "o3")
    assert r.returncode == 0 and "nothing to publish" in r.stdout and not (tmp_path / "o3").exists()
    r = _stage("retire", "--live", bucket, "--range", "14/8842/5674", "--out", tmp_path / "o4", "--generated", GEN)
    assert r.returncode == 0, r.stderr
    _publish(tmp_path / "o4", bucket)
    s = wi.verify(wi.make_reader(str(bucket)), generation=3)
    assert s["tiles"] == 0 and s["catalogue"] and s["overview"]
    r = _stage("retire", "--live", bucket, "--range", "14/1/1", "--out", tmp_path / "o5")
    assert r.returncode == 0 and "nothing to publish" in r.stdout


def test_stage_runs_without_third_party_packages(tmp_path):
    """The publish job has no importer installed: staging and the verifier import nothing else."""
    code = ("import sys; sys.path.insert(0, %r);"
            "import omniabus_importer.world_publish, omniabus_importer.world_index;"
            "bad = [m for m in sys.modules if m.split('.')[0] in ('zstandard','numpy','osmium','rasterio','shapely')];"
            "assert not bad, bad" % str(ROOT / "src"))
    r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_plan_build_script(tmp_path, monkeypatch, capsys):
    pb = _load("plan_build")
    md5 = {"https://download.openstreetmap.fr/extracts/europe/austria/oberosterreich.osm.pbf": "abc"}

    def fake_fetch(url, dst, algo=None, **kw):
        dst = Path(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        assert url.endswith(".md5")
        dst.write_text(md5[url[:-4]] + "  file\n")
        return url, "", None
    monkeypatch.setattr(pb, "fetch", fake_fetch)
    gh = tmp_path / "gh"
    assert pb.main(["--out", str(tmp_path / "p"), "--areas", "linz", "--live", str(tmp_path / "nolive"),
                    "--importer", "0+t", "--build-id", "b1", "--github-output", str(gh)]) == 0
    plan = json.loads((tmp_path / "p/plan.json").read_text())
    assert plan["first"] is True and len(plan["chunks"]) == 4 and sum(c["count"] for c in plan["chunks"]) == 90
    assert plan["inputs"]["linz"]["osm"][0]["md5"] == "abc" and plan["area_names"]["linz"] == "Linz"
    out = gh.read_text()
    assert "chunks=4\n" in out and "tiles=90\n" in out and "first=true\n" in out
    assert json.loads(out.split("matrix=", 1)[1].split("\n", 1)[0])[0]["chunk"] == "c000"
    assert pb.main(["--out", str(tmp_path / "q"), "--live", ""]) == 2  # nothing to build
    assert pb.main(["--out", str(tmp_path / "q"), "--live", "", "--range", "14/1/1"]) == 2
    assert "error:" in capsys.readouterr().err
    assert pb.main(["--out", str(tmp_path / "w"), "--live", "", "--weekly", "--range", "14/8838/5670"]) == 0


def test_plan_build_weekly_skips_unchanged_tiles(tmp_path, monkeypatch):
    pb = _load("plan_build")
    url = "https://download.openstreetmap.fr/extracts/europe/austria/oberosterreich.osm.pbf"
    monkeypatch.setattr(pb, "fetch", lambda u, dst, *a, **k: (Path(dst).parent.mkdir(parents=True, exist_ok=True),
                                                              Path(dst).write_text("abc\n"), (u, "", None))[2])
    from omniabus_importer import build_plan as bp
    from omniabus_importer import world_publish as wp
    cfg = bp.load_areas(ROOT / "ci/build-areas.toml")
    inputs = {"linz": bp.area_inputs(cfg.area("linz"), {url: "abc"}, cfg.geoids)}
    live = tmp_path / "live"
    region = make_region(tmp_path / "r", {"14/8838/5670": {"t.bin": b"1"}})
    wp.apply_local(wp.prepare_build(wi.make_reader(str(live)), [wp.load_region(region, ["AT"])], build_id="b1",
                                    compat=wi.load_compat(ROOT / "ci/compat.toml"), generated=GEN, first=True,
                                    importer="0+t", inputs=inputs), live)
    assert pb.main(["--out", str(tmp_path / "p"), "--range", "14/8838-8839/5670", "--live", str(live),
                    "--importer", "0+t"]) == 0
    plan = json.loads((tmp_path / "p/plan.json").read_text())
    assert plan["skipped"] == ["14/8838/5670"] and plan["chunks"][0]["tiles"] == "14/8839/5670"
    assert plan["live_generation"] == 1 and plan["first"] is False
    assert pb.main(["--out", str(tmp_path / "f"), "--range", "14/8838/5670", "--live", str(live),
                    "--importer", "0+t", "--force"]) == 0
    assert json.loads((tmp_path / "f/plan.json").read_text())["chunks"][0]["count"] == 1
    assert pb.main(["--out", str(tmp_path / "e"), "--range", "14/8838/5670", "--live", str(live),
                    "--importer", "0+t", "--github-output", str(tmp_path / "gh")]) == 0
    assert "chunks=0\n" in (tmp_path / "gh").read_text()


def test_sources_script(tmp_path, monkeypatch):
    sb = _load("sources_build")
    from conftest import OsmBuilder, make_town
    pbf = make_town(OsmBuilder()).write(tmp_path / "town.osm.pbf")
    data = Path(pbf).read_bytes()
    md5 = hashlib.md5(data).hexdigest()
    geoid = b"geoid"

    def fake_fetch(url, dst, algo=None, **kw):
        dst = Path(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        body = geoid if url.endswith(".tif") else data
        dst.write_bytes(body)
        return url, hashlib.new(algo, body).hexdigest() if algo else "", "Thu, 03 Dec 2026 01:49:20 GMT"
    monkeypatch.setattr(sb, "fetch", fake_fetch)
    plan = {"extracts": ["https://x/o.pbf"],
            "inputs": {"linz": {"osm": [{"url": "https://x/o.pbf", "md5": md5}], "dem": [{"url": "d"}],
                                "geoid": {"name": "g", "sha256": "s"}}},
            "geoids": {"g": {"url": "https://x/g.tif", "sha256": hashlib.sha256(geoid).hexdigest()}}}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    assert sb.main(["--plan", str(tmp_path / "plan.json"), "--out", str(tmp_path / "s")]) == 0
    inputs = json.loads((tmp_path / "s/inputs.json").read_text())
    o = inputs["linz"]["osm"][0]
    assert o["sha256"] == hashlib.sha256(data).hexdigest() and o["snapshot"] == "20261203T014920Z"
    assert json.loads((tmp_path / "s/extracts.json").read_text()) == {"https://x/o.pbf": "osm/0.osm.pbf",
                                                                      "g": "geoid/g.tif"}
    plan["inputs"]["linz"]["osm"][0]["md5"] = "other"
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    with pytest.raises(SystemExit, match="changed since the plan"):
        sb.main(["--plan", str(tmp_path / "plan.json"), "--out", str(tmp_path / "s2")])
    plan["inputs"]["linz"]["osm"][0]["md5"] = md5
    plan["geoids"]["g"]["sha256"] = "0" * 64
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    with pytest.raises(SystemExit, match="sha256 of geoid"):
        sb.main(["--plan", str(tmp_path / "plan.json"), "--out", str(tmp_path / "s3")])
    assert sb.snapshot(Path(pbf), None) == "unknown"
    assert sb.snapshot(Path(pbf), "garbage") == "unknown"


def test_merge_pbfs(tmp_path):
    bc = _load("build_chunk")
    import osmium
    from conftest import OsmBuilder
    a, b = OsmBuilder(), OsmBuilder()
    a.node(1, 0, 0)
    a.node(2, 10, 0)
    a.way(10, [1, 2], highway="residential")
    b.node(2, 10, 0)
    b.node(3, 20, 0)
    b.way(11, [2, 3], highway="residential")
    out = tmp_path / "m.osm.pbf"
    bc.merge_pbfs([Path(a.write(tmp_path / "a.osm.pbf")), Path(b.write(tmp_path / "b.osm.pbf"))], out)
    ids = [(o.type_str(), o.id) for o in osmium.FileProcessor(str(out))]
    assert ids == [("n", 1), ("n", 2), ("n", 3), ("w", 10), ("w", 11)]
    with pytest.raises(SystemExit, match="no chunk"):
        (tmp_path / "plan.json").write_text(json.dumps({"chunks": []}))
        bc.main(["--plan", str(tmp_path / "plan.json"), "--sources", str(tmp_path), "--chunk", "c9",
                 "--out", str(tmp_path / "r")])


def test_failed_chunks(tmp_path, capsys):
    fc = _load("failed_chunks")
    plan = {"chunks": [{"chunk": "c000", "area": "linz", "count": 2, "tiles": "14/1/1 14/1/2"},
                       {"chunk": "c001", "area": "linz", "count": 1, "tiles": "14/9/9"}]}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    (tmp_path / "r/c000").mkdir(parents=True)
    (tmp_path / "r/c000/manifest.json").write_text("{}")
    assert fc.main([str(tmp_path / "plan.json"), str(tmp_path / "r")]) == 0
    assert capsys.readouterr().out == "- FAILED chunk c001 (area linz, 1 tiles, not published): 14/9/9\n"
    (tmp_path / "r/c001").mkdir()
    (tmp_path / "r/c001/manifest.json").write_text("{}")
    fc.main([str(tmp_path / "plan.json"), str(tmp_path / "r")])
    assert "all 2 chunks built" in capsys.readouterr().out
    assert fc.main([]) == 2


def test_catalogue_build_script(tmp_path):
    cb = _load("catalogue_build")
    from conftest import OsmBuilder, make_town
    pbf = make_town(OsmBuilder()).write(tmp_path / "town.osm.pbf")
    url = "https://x/austria.osm.pbf"
    cfg = tmp_path / "catalogue.toml"
    cfg.write_text(f'format = 1\n[[country]]\ncc = "AT"\nosm = ["{url}"]\nbbox = [14.2, 48.2, 14.4, 48.4]\n')
    with pytest.raises(SystemExit):  # the town extract carries no snapshot id
        cb.main(["--config", str(cfg), "--out", str(tmp_path / "o"), "--osm", f"{url}={pbf}"])
    import osmium
    stamped = tmp_path / "stamped.osm.pbf"
    hdr = osmium.io.Header()
    hdr.set("osmosis_replication_timestamp", "2026-12-01T00:00:00Z")
    with osmium.SimpleWriter(str(stamped), header=hdr) as w:
        for o in osmium.FileProcessor(pbf):
            (w.add_node if o.is_node() else w.add_way if o.is_way() else w.add_relation)(o)
    assert cb.main(["--config", str(cfg), "--out", str(tmp_path / "o"), "--osm", f"{url}={stamped}"]) == 0
    idx = json.loads((tmp_path / "o/catalogue/index.json").read_text())
    assert [c["cc"] for c in idx["countries"]] == ["AT"]
    ov = json.loads((tmp_path / "o/overview/index.json").read_text())
    assert set(ov["levels"]) == {"6", "10"}

    def climbs(out):
        cat = out / "catalogue"
        doc = json.loads(zstandard.ZstdDecompressor().decompress(
            (cat / json.loads((cat / "index.json").read_text())["countries"][0]["file"]).read_bytes()))
        return [v.get("climb_m") for line in doc["lines"] for v in line["variants"]]

    assert set(climbs(tmp_path / "o")) == {None}, "no dem, no climb_m"
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    dem = tmp_path / "flat.tif"
    with rasterio.open(dem, "w", driver="GTiff", width=100, height=100, count=1, dtype="float32",
                       crs="EPSG:4326", transform=from_origin(14.2, 48.4, 0.002, 0.002)) as ds:
        ds.write(np.full((100, 100), 300.0, np.float32), 1)
    cfg.write_text(cfg.read_text() + f'dem = ["{dem}"]\n')
    assert cb.main(["--config", str(cfg), "--out", str(tmp_path / "d"), "--osm", f"{url}={stamped}"]) == 0
    assert set(climbs(tmp_path / "d")) == {0}, "the countries' dem rasters reach the catalogue"
    cfg.write_text("format = 1\n")
    with pytest.raises(SystemExit, match="country"):
        cb.main(["--config", str(cfg), "--out", str(tmp_path / "p")])


def test_build_chunk_main_keeps_scratch_out_of_the_artifact(tmp_path, monkeypatch):
    """The region's parent is uploaded as the artifact and globbed by the publish job: only
    chunk dirs may land there."""
    bc = _load("build_chunk")
    calls = []

    def fake_importer(argv):
        calls.append(argv)
        out = Path(argv[argv.index("--out") + 1])
        if argv[0] == "build-tiles":
            make_region(out, {"14/8838/5670": {"t.bin": b"1"}})
        else:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(argv[0].encode())
        return 0
    monkeypatch.setattr(bc, "importer", fake_importer)
    src = tmp_path / "sources"
    (src / "osm").mkdir(parents=True)
    (src / "osm/0.osm.pbf").write_bytes(b"x")
    (src / "extracts.json").write_text(json.dumps({"https://x/o.pbf": "osm/0.osm.pbf", "g": "geoid/g.tif"}))
    (src / "inputs.json").write_text(json.dumps({"linz": {"osm": [{"url": "https://x/o.pbf", "snapshot": "20261207T000000Z"}]}}))
    plan = {"area_names": {"linz": "Linz"}, "chunks": [{"chunk": "c000", "area": "linz", "tiles": "14/8838/5670",
                                                         "count": 1, "bbox": "1 2 3 4", "osm": "https://x/o.pbf",
                                                         "dem": "/vsicurl/https://x/d.tif", "geoid": "g", "cc": "AT"}]}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    assert bc.main(["--plan", str(tmp_path / "plan.json"), "--sources", str(src), "--chunk", "c000",
                    "--out", str(tmp_path / "region/c000")]) == 0
    assert sorted(p.name for p in (tmp_path / "region").iterdir()) == ["c000"]
    meta = json.loads((tmp_path / "region/c000/chunk.json").read_text())
    assert meta == {"area": "linz", "cc": ["AT"], "chunk": "c000", "sources": ["linz-c000-20261207T000000Z.osm.pbf"]}
    assert [c[0] for c in calls] == ["extract", "dem-window", "build-tiles"]
    assert calls[2][calls[2].index("--name") + 1] == "Linz"
    from omniabus_importer import world_publish as wp
    assert wp.load_region(tmp_path / "region/c000").cc == ["AT"]


def test_build_chunk_command_lines_parse(tmp_path, monkeypatch):
    """The exact command lines build_chunk.py runs for a multi-tile chunk go through the real
    importer argument parsers (only the heavy work behind them is faked). Production run
    47994218231 failed with `unrecognized arguments` after `build-tiles --tile a b c`."""
    bc = _load("build_chunk")
    from omniabus_importer import cli, cli_cdn
    from omniabus_importer.cli import main as real_importer
    seen = {}

    def fake_build_tiles(cfg, out, progress):
        seen["build-tiles"] = cfg
        make_region(Path(out), {str(t): {"t.bin": b"1"} for t in cfg.tiles})
        return {}

    def fake_extract(pbf, out, bbox, progress):
        seen["extract"] = bbox
        Path(out).write_bytes(b"x")
        return {"nodes": 0, "ways": 0, "relations": 0}

    def fake_dem_window(a):
        seen["dem-window"] = a
        Path(a.out).write_bytes(b"d")
        return 0
    monkeypatch.setattr(cli, "build_tiles", fake_build_tiles)
    monkeypatch.setattr(cli, "extract_bbox", fake_extract)
    monkeypatch.setattr(cli_cdn, "_cmd_dem_window", fake_dem_window)
    calls = []
    monkeypatch.setattr(bc, "importer", lambda argv: calls.append(argv) or real_importer(argv))
    src = tmp_path / "sources"
    (src / "osm").mkdir(parents=True)
    (src / "osm/0.osm.pbf").write_bytes(b"x")
    (src / "extracts.json").write_text(json.dumps({"https://x/o.pbf": "osm/0.osm.pbf", "g": "geoid/g.tif"}))
    (src / "inputs.json").write_text(json.dumps({"linz": {"osm": [{"url": "https://x/o.pbf", "snapshot": "20261207T000000Z"}]}}))
    tiles = "14/8841/5671 14/8842/5670 14/8842/5671"
    plan = {"area_names": {"linz": "Linz"}, "chunks": [{
        "chunk": "c000", "area": "linz", "tiles": tiles, "count": 3, "context": tiles + " 14/8840/5670",
        "bbox": "14.2 48.2 14.4 48.4", "osm": "https://x/o.pbf", "dem": "/vsicurl/https://x/a.tif /vsicurl/https://x/b.tif",
        "geoid": "g", "cc": "AT"}]}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    assert bc.main(["--plan", str(tmp_path / "plan.json"), "--sources", str(src), "--chunk", "c000",
                    "--out", str(tmp_path / "region/c000"), "--work", str(tmp_path / "work")]) == 0
    assert [c[0] for c in calls] == ["extract", "dem-window", "build-tiles"]
    assert [str(t) for t in seen["build-tiles"].tiles] == tiles.split()
    assert seen["build-tiles"].name == "Linz" and seen["build-tiles"].region_id == "linz"
    assert seen["dem-window"].tiles == (tiles + " 14/8840/5670").split()
    assert seen["dem-window"].src == ["/vsicurl/https://x/a.tif", "/vsicurl/https://x/b.tif"]
    assert seen["extract"] == (14.2, 48.2, 14.4, 48.4)


def test_restaging_the_same_build_is_idempotent(tmp_path):
    """A re-run after a partial publish stages the same build again (live generation may have
    moved): every object under sources/…/b/<build>/ must have the same bytes, or
    `rclone copy --immutable` refuses it."""
    from omniabus_importer import world_publish as wp
    live = tmp_path / "live"
    region = _region(tmp_path, "r1", {"14/8842/5674": {"t.bin": b"1"}})
    compat = wi.load_compat(ROOT / "ci/compat.toml")

    def stage(generated, first=False):
        return wp.prepare_build(wi.make_reader(str(live)), [wp.load_region(region)], build_id="b1", compat=compat,
                                generated=generated, first=first, importer="0+t", inputs={"linz": {}})
    p1 = stage("2026-12-08T03:00:00Z", first=True)
    wp.apply_local(p1, live)
    # Something else is published in between (another build with other attribution).
    other = make_region(tmp_path / "r2", {"14/8843/5674": {"t.bin": b"2"}}, attribution=("DEM: BEV",))
    wp.apply_local(wp.prepare_build(wi.make_reader(str(live)), [wp.load_region(other, ["AT"])], build_id="b2",
                                    compat=compat, generated="2026-12-08T04:00:00Z"), live)
    p2 = stage("2026-12-08T05:00:00Z")
    prefix = "sources/world/1/b/b1/"
    for key in (k for k in p1.files if k.startswith(prefix)):
        data = p2.files[key] if isinstance(p2.files[key], bytes) else Path(p2.files[key]).read_bytes()
        assert data == (live / key).read_bytes(), key
    wp.apply_local(p2, live)  # would raise "different bytes" otherwise
    assert wi.verify(wi.make_reader(str(live)))["generation"] == 3


def test_verify_only_new(tmp_path, capsys):
    from omniabus_importer import world_publish as wp
    live = tmp_path / "live"
    region = _region(tmp_path, "r1", {"14/8842/5674": {"t.bin": b"1"}, "14/8843/5674": {"t.bin": b"2"}})
    plan = wp.prepare_build(wi.make_reader(str(live)), [wp.load_region(region)], build_id="b1",
                            compat=wi.load_compat(ROOT / "ci/compat.toml"), generated=GEN, first=True)
    wp.write_plan(plan, tmp_path / "out")
    wp.apply_local(plan, live)
    other = next((live / "tiles/1/14/8843/5674").glob("*.zst"))
    other.write_bytes(b"damaged")

    def check():
        return subprocess.run([sys.executable, "-I", str(ROOT / "ci/verify_world.py"), str(live), "--generation", "1",
                               "--only-new", str(tmp_path / "out/cdn")], capture_output=True, text=True)
    assert check().returncode != 0  # the damaged part was new in this publish: found
    shutil.rmtree(tmp_path / "out/cdn/tiles/1/14/8843")
    v = check()  # not staged by this publish: only its presence counts (upload.sh check)
    assert v.returncode == 0, v.stderr



def test_workflow_timeouts():
    """The long timeout belongs to the publish job (upload + verify), not to sources."""
    import re
    text = (ROOT / ".github/workflows/build-tiles.yml").read_text()
    jobs = dict(re.findall(r"\n  ([a-z]+):\n(?:    .*\n)*?    timeout-minutes: (\d+)", text))
    assert jobs == {"plan": "30", "sources": "60", "build": "300", "simulate": "30", "publish": "180"}


def test_check_live_from_a_head_file(tmp_path):
    from omniabus_importer import world_publish as wp
    live = tmp_path / "live"
    region = _region(tmp_path, "r1", {"14/8842/5674": {"t.bin": b"1"}})
    plan = wp.prepare_build(wi.make_reader(str(live)), [wp.load_region(region)], build_id="b1",
                            compat=wi.load_compat(ROOT / "ci/compat.toml"), generated=GEN, first=True)
    wp.write_plan(plan, tmp_path / "out")
    head_file = tmp_path / "live-head.json"
    head_file.write_bytes(b"")  # no pointer in the bucket: matches a first publish
    args = ["check-live", "--live", tmp_path / "unused", "--plan", tmp_path / "out/plan.json", "--head-file", head_file]
    assert _stage(*args).returncode == 0
    wp.apply_local(plan, live)
    head_file.write_bytes((live / wi.HEAD_KEY).read_bytes())  # now generation 1 is live: the plan is stale
    r = _stage(*args)
    assert r.returncode == 2 and "run this one again" in r.stderr


# --- DEM mirror (docs/dem-mirror.md) --------------------------------------------------------------

def _chunk_plan(tmp_path):
    src = tmp_path / "sources"
    (src / "osm").mkdir(parents=True)
    (src / "osm/0.osm.pbf").write_bytes(b"x")
    (src / "extracts.json").write_text(json.dumps({"https://x/o.pbf": "osm/0.osm.pbf", "g": "geoid/g.tif"}))
    (src / "inputs.json").write_text(json.dumps({"linz": {"osm": [{"url": "https://x/o.pbf", "snapshot": "20261207T000000Z"}]}}))
    plan = {"area_names": {"linz": "Linz"}, "chunks": [{"chunk": "c000", "area": "linz", "tiles": "14/8842/5674",
                                                         "count": 1, "context": "14/8842/5674 14/8843/5674",
                                                         "bbox": "1 2 3 4", "osm": "https://x/o.pbf",
                                                         "dem": "/vsicurl/https://x/d.tif", "geoid": "g", "cc": "AT"}]}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    return src


@pytest.mark.parametrize("pr", [False, True])
def test_build_chunk_reads_the_dem_through_the_mirror(tmp_path, monkeypatch, pr):
    bc = _load("build_chunk")
    calls = []

    def fake_importer(argv):
        calls.append(argv)
        out = Path(argv[argv.index("--out") + 1])
        if argv[0] == "build-tiles":
            make_region(out, {"14/8842/5674": {"t.bin": b"1"}})
            return 0
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"x")
        return 0
    monkeypatch.setattr(bc, "importer", fake_importer)
    src = _chunk_plan(tmp_path)
    args = ["--plan", str(tmp_path / "plan.json"), "--sources", str(src), "--chunk", "c000",
            "--out", str(tmp_path / "region/c000"), "--work", str(tmp_path / "work")]
    assert bc.main(args + (["--pull-request"] if pr else [])) == 0
    dw = next(c for c in calls if c[0] == "dem-window")
    assert dw[dw.index("--mirror") + 1] == str(ROOT / "ci" / "dem-mirror.json")
    assert ("--synthetic-if-unmirrored" in dw) == pr
    calls.clear()
    shutil.rmtree(tmp_path / "region")
    assert bc.main(args + ["--pull-request", "--mirror", ""]) == 0
    dw = next(c for c in calls if c[0] == "dem-window")
    assert "--mirror" not in dw and "--synthetic-if-unmirrored" in dw


def test_dem_window_synthetic_if_unmirrored_never_reads_the_source(tmp_path, capsys):
    from omniabus_importer import dem_mirror as dm
    from omniabus_importer.cli import main
    import rasterio
    (tmp_path / "m.json").write_bytes(dm.dump_manifest(dm.empty_manifest()))
    gone = "/vsicurl/https://data.bev.gv.at.invalid/none.tif"  # would fail if it were opened
    for extra in ([], ["--mirror", str(tmp_path / "m.json"), "--mirror-cache", str(tmp_path / "c")]):
        out = tmp_path / f"w{len(extra)}.tif"
        assert main(["dem-window", "--tile", "14/8842/5674", "--src", gone, "--out", str(out),
                     "--synthetic-if-unmirrored", *extra]) == 0
        text = capsys.readouterr().out
        assert "::warning title=Synthetic terrain::" in text and "SYNTHETIC" in text
        with rasterio.open(out) as ds:
            assert ds.crs.to_epsg() == 3035 and 250 < float(ds.read(1).mean()) < 350
    assert main(["dem-window", "--tile", "14/8842/5674", "--src", gone, "--out", str(tmp_path / "x.tif"),
                 "--mirror-only"]) == 2, "--mirror-only without --mirror is an error, not a source read"
    assert main(["catalogue", "--scan", str(tmp_path / "none"), "--out", str(tmp_path / "cat"), "--dem", gone,
                 "--dem-mirror-only"]) == 2


@pytest.mark.parametrize("pr", [False, True])
def test_curated_build_passes_the_mirror_to_dem_window(tmp_path, monkeypatch, pr):
    bc = _load("build_curated")
    calls = []

    def fake_fetch(url, dst, algo=None, **kw):
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        Path(dst).write_bytes(b"g")
        return url, hashlib.sha256(b"g").hexdigest(), None

    def fake_run(*argv):
        calls.append(list(argv))
        if "--out" in argv:
            out = Path(argv[list(argv).index("--out") + 1])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"x") if argv[0] != "build-region" else out.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(bc, "fetch", fake_fetch)
    monkeypatch.setattr(bc, "run", fake_run)
    cfg = tmp_path / "curated.toml"
    cfg.write_text(f'[geoid.g]\nurl = "https://x/g.tif"\nsha256 = "{hashlib.sha256(b"g").hexdigest()}"\n'
                   '[[region]]\nid = "r"\nrefs = ["38"]\nbbox = [14.2, 48.2, 14.4, 48.4]\n'
                   'dem = ["/vsicurl/https://data.bev.gv.at/x.tif"]\ngeoid = "g"\n')
    (tmp_path / "town.osm.pbf").write_bytes(b"osm")
    monkeypatch.setattr(sys, "argv", ["build_curated.py", "--config", str(cfg), "--release", "1", "--work",
                                      str(tmp_path / "w"), "--out", str(tmp_path / "o"), "--osm",
                                      str(tmp_path / "town.osm.pbf"), *(["--pull-request"] if pr else [])])
    assert bc.main() == 0
    dw = next(c for c in calls if c[0] == "dem-window")
    assert dw[dw.index("--mirror") + 1] == str(ROOT / "ci" / "dem-mirror.json")
    assert ("--synthetic-if-unmirrored" in dw) == pr
    text = (ROOT / ".github/workflows/publish-world.yml").read_text()
    assert '[ "$EVENT" != pull_request ] || set -- --pull-request' in text


FR = "https://download.openstreetmap.fr/"


class FakeReplication:
    """Serves one diff that adds a node; `reach` = the last sequence the download gets to."""

    def __init__(self, sequence, reach=None):
        self.sequence, self.reach, self.urls = sequence, sequence if reach is None else reach, []

    def __call__(self, url):
        self.urls.append(url)
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def get_state_info(self):
        if self.sequence is None:
            return None
        return SimpleNamespace(sequence=self.sequence, timestamp=datetime(2026, 12, 30, 2, 36, tzinfo=timezone.utc))

    def apply_diffs_to_file(self, infile, outfile, start_id, max_size=None, end_id=None, extra_headers=None):
        self.start, self.end, self.headers = start_id, end_id, extra_headers
        if self.reach < start_id:
            return None
        assert not Path(outfile).exists(), "pyosmium does not overwrite"
        Path(outfile).write_bytes(Path(infile).read_bytes() + b"+diffs")
        return self.reach, self.sequence


def _pbf_with_sequence(path, seq):
    import osmium
    h = osmium.io.Header()
    if seq:
        h.set("osmosis_replication_sequence_number", str(seq))
    with osmium.SimpleWriter(str(path), header=h) as w:
        w.add_node(osmium.osm.mutable.Node(id=1, version=1, location=(14.3, 48.3)))
    return path


def test_osm_updates_bring_an_extract_up_to_date_or_fail(tmp_path):
    sb = _load("sources_build")
    url = sb.updates_url(FR + "extracts/europe/austria/oberosterreich.osm.pbf")
    assert url == FR + "replication/europe/austria/oberosterreich/minute"
    with pytest.raises(SystemExit, match="knows only extracts"):
        sb.updates_url("https://download.geofabrik.de/europe/austria-latest.osm.pbf")
    pbf = _pbf_with_sequence(tmp_path / "0.osm.pbf", 100)
    before = pbf.read_bytes()
    sb.apply_updates(pbf, url, FakeReplication(100))
    assert pbf.read_bytes() == before, "nothing new: unchanged"
    for server, why in ((FakeReplication(None), "no replication state"), (FakeReplication(105, reach=0), "incomplete"),
                        (FakeReplication(105, reach=103), "incomplete")):
        with pytest.raises(SystemExit, match=why):
            sb.apply_updates(pbf, url, server)
        assert pbf.read_bytes() == before
    assert (tmp_path / "updated-0.osm.pbf").exists(), "left by the incomplete download, no obstacle for the next run"
    server = FakeReplication(105)
    sb.apply_updates(pbf, url, server)
    assert pbf.read_bytes() == before + b"+diffs" and server.urls == [url]
    assert server.headers == {"osmosis_replication_timestamp": "2026-12-30T02:36:00Z"}
    assert (server.start, server.end) == (101, 105) and not (tmp_path / "updated-0.osm.pbf").exists()
    with pytest.raises(SystemExit, match="no replication sequence number"):
        sb.apply_updates(_pbf_with_sequence(tmp_path / "1.osm.pbf", None), url, FakeReplication(105))


def test_sources_script_records_the_updated_extract(tmp_path, monkeypatch):
    sb = _load("sources_build")
    url = FR + "extracts/europe/austria/oberosterreich.osm.pbf"

    def fake_fetch(_url, dst, algo=None, **kw):
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        Path(dst).write_bytes(b"old")
        return _url, hashlib.md5(b"old").hexdigest(), None
    seen = []

    def fake_updates(pbf, where):
        seen.append(where)
        pbf.write_bytes(b"new")
    monkeypatch.setattr(sb, "fetch", fake_fetch)
    monkeypatch.setattr(sb, "apply_updates", fake_updates)
    monkeypatch.setattr(sb, "snapshot", lambda pbf, modified: "S")
    md5 = hashlib.md5(b"old").hexdigest()
    plan = {"extracts": [url], "geoids": {}, "inputs": {"linz": {"osm": [{"url": url, "md5": md5}]}}}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    base = ["--plan", str(tmp_path / "plan.json"), "--mirror", ""]
    for flags, body in (([], b"old"), (["--osm-updates"], b"new")):
        out = tmp_path / body.decode()
        assert sb.main([*base, "--out", str(out), *flags]) == 0
        o = json.loads((out / "inputs.json").read_text())["linz"]["osm"][0]
        assert o == {"url": url, "md5": md5, "sha256": hashlib.sha256(body).hexdigest(), "snapshot": "S"}
    assert seen == [FR + "replication/europe/austria/oberosterreich/minute"]
    text = (ROOT / ".github/workflows/build-tiles.yml").read_text()
    assert '[ "$OSM_UPDATES" != true ] || set -- --osm-updates' in text


def test_sources_script_takes_the_geoid_from_the_mirror(tmp_path, monkeypatch):
    sb = _load("sources_build")
    from omniabus_importer import dem_mirror as dm
    geoid = b"geoid from the mirror"
    sha = hashlib.sha256(geoid).hexdigest()
    cdn = tmp_path / "cdn"
    key = f"{dm.FILE_PREFIX}{sha}.tif"
    (cdn / key).parent.mkdir(parents=True)
    (cdn / key).write_bytes(geoid)
    m = dm.empty_manifest()
    m["files"]["https://x/g.tif"] = {"sha256": sha, "size": len(geoid), "key": key}
    (tmp_path / "mirror.json").write_bytes(dm.dump_manifest(m))
    fetched = []

    def fake_fetch(url, dst, algo=None, **kw):
        fetched.append(url)
        raise OSError("source down")
    monkeypatch.setattr(sb, "fetch", fake_fetch)
    plan = {"extracts": [], "inputs": {}, "geoids": {"g": {"url": "https://x/g.tif", "sha256": sha}}}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    assert sb.main(["--plan", str(tmp_path / "plan.json"), "--out", str(tmp_path / "s"),
                    "--mirror", str(tmp_path / "mirror.json"), "--mirror-base", cdn.as_uri() + "/"]) == 0
    assert fetched == [] and (tmp_path / "s/geoid/g.tif").read_bytes() == geoid
    assert not (tmp_path / "s/.dem-mirror").exists()


def test_catalogue_build_pull_request_never_reads_unmirrored_rasters(tmp_path, monkeypatch):
    cb = _load("catalogue_build")
    seen = []
    monkeypatch.setattr(cb, "importer", lambda argv: seen.append(argv) or 0)
    url = "https://x/austria.osm.pbf"
    cfg = tmp_path / "catalogue.toml"
    cfg.write_text(f'format = 1\n[[country]]\ncc = "AT"\nosm = ["{url}"]\nbbox = [14.2, 48.2, 14.4, 48.4]\n'
                   'dem = ["/vsicurl/https://data.bev.gv.at/x.tif"]\n')
    base = ["--config", str(cfg), "--out", str(tmp_path / "o"), "--osm", f"{url}=town.pbf"]
    assert cb.main(base + ["--pull-request"]) == 0
    cat = seen[0]
    assert cat[cat.index("--dem-mirror") + 1] == str(ROOT / "ci" / "dem-mirror.json") and "--dem-mirror-only" in cat
    seen.clear()
    assert cb.main(base + ["--pull-request", "--mirror", ""]) == 0
    assert "--dem" not in seen[0], "no mirror: a dry run builds without climb_m"
    seen.clear()
    assert cb.main(base) == 0
    assert "--dem-mirror-only" not in seen[0] and "--dem-mirror" in seen[0]


def test_verify_mirror_script(tmp_path, capsys):
    vm = _load("verify_mirror")
    from omniabus_importer import dem_mirror as dm
    body = b"block"
    sha = hashlib.sha256(body).hexdigest()
    m = dm.empty_manifest()
    m["sources"]["https://data.bev.gv.at/download/ALS/DTM/x/a.tif"] = {
        "crs": "EPSG:3035", "transform": [1.0, 0.0, 0.0, 0.0, -1.0, 0.0], "width": 1, "height": 1, "dtype": "float32",
        "nodata": -9999.0, "block_px": 2500, "blocks": {"0/0": {"sha256": sha, "size": len(body)}, "1/0": {"empty": True}},
        "climb": {}}
    doc = dm.dump_manifest(m)
    (tmp_path / "m.json").write_bytes(doc)
    bucket = tmp_path / "bucket"
    for key, data in ((f"{dm.DEM_PREFIX}{sha}.tif", body), (f"{dm.DEM_PREFIX}{hashlib.sha256(doc).hexdigest()}.json", doc)):
        (bucket / key).parent.mkdir(parents=True, exist_ok=True)
        (bucket / key).write_bytes(data)
    assert sorted(vm.expected(m, doc)) == sorted(dm.object_keys(m) + [f"{dm.DEM_PREFIX}{hashlib.sha256(doc).hexdigest()}.json"])
    assert vm.main([str(tmp_path / "m.json"), str(bucket)]) == 0
    assert "2 of 2 objects OK" in capsys.readouterr().out
    (bucket / f"{dm.DEM_PREFIX}{sha}.tif").write_bytes(b"other")
    assert vm.main([str(tmp_path / "m.json"), str(bucket)]) == 1
    assert vm.main([str(tmp_path / "m.json"), str(bucket), "--only-new", str(tmp_path / "nothing")]) == 0
    (bucket / f"{dm.DEM_PREFIX}{sha}.tif").write_bytes(body)
    assert vm.main([str(tmp_path / "m.json"), str(bucket), "--exact", "--write-objects", str(tmp_path / "o")]) == 0
    assert (tmp_path / "o").read_text().split() == sorted(vm.expected(m, doc)), "the check list comes from the manifest"
    (bucket / "heads/1").mkdir(parents=True)
    (bucket / "heads/1/x.json").write_text("{}")
    assert vm.main([str(tmp_path / "m.json"), str(bucket), "--exact"]) == 1, "only mirror objects may be uploaded"
    assert "not a mirror object of the manifest: heads/1/x.json" in capsys.readouterr().err


def test_seed_workflow_is_manual_and_keeps_secrets_out_of_the_seed():
    text = (ROOT / ".github/workflows/seed-dem-mirror.yml").read_text()
    on = text[text.index("\non:\n"):text.index("\npermissions:")]
    assert "workflow_dispatch:" in on and "schedule:" not in on and "pull_request" not in on, "manual only"
    seed = text[text.index("\n  seed:\n"):text.index("\n  publish:\n")]
    publish = text[text.index("\n  publish:\n"):]
    assert "environment:" not in seed and "secrets." not in seed, "the job that reads BEV holds no secrets"
    assert "environment: publish" in publish and "pip install" not in publish
    assert "if: github.ref == 'refs/heads/main' && inputs.publish" in publish
