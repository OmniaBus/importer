"""World head, tile index, merge rules and local publishing (ADR 0019 §1)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import zstandard

from omniabus_importer import world_index as wi
from omniabus_importer import world_publish as wp

COMPAT = wi.parse_compat("""
format = 1
head_min_game = "0.1.0"
[fmt]
"0.8" = "0.1.0"
"0.9" = "0.3.0"
[parts."ground.bin"]
1 = "0.1.0"
2 = "0.2.0"
""")
GEN = "2026-12-08T03:00:00Z"


def make_region(root: Path, tiles: dict[str, dict[str, bytes]], fmt: str = "0.8", pv: dict | None = None,
                attribution=("Map data © OpenStreetMap contributors",)) -> Path:
    """A region dir like build-region writes: manifest + <key>/<part>.zst (zstd frames)."""
    root.mkdir(parents=True, exist_ok=True)
    mt = {}
    for key, parts in tiles.items():
        entry = {}
        for name, raw in parts.items():
            blob = wi.zstd_compress(raw)
            (root / key).mkdir(parents=True, exist_ok=True)
            (root / key / f"{name}.zst").write_bytes(blob)
            entry[name] = {"file": f"{name}.zst", **wi.ref(blob, raw)}
            if pv and name in pv:
                entry[name]["part_version"] = pv[name]
        mt[key] = {"format_version": fmt, "parts": entry}
    (root / "manifest.json").write_text(json.dumps({
        "format": "omniabus-tile-manifest", "format_version": fmt, "id": root.name, "tiles": mt,
        "attribution": list(attribution), "sources": []}))
    return root


def publish(cdn: Path, region: Path, build: str, first: bool = False, **kw) -> wp.Plan:
    read = wi.make_reader(str(cdn))
    plan = wp.prepare_build(read, [wp.load_region(region, ["AT"])], build_id=build, compat=COMPAT,
                            generated=GEN, first=first, importer="0.0.1+test", **kw)
    wp.apply_local(plan, cdn)
    return plan


def live_index(cdn: Path) -> dict:
    read = wi.make_reader(str(cdn))
    return wi.read_index(read, wi.read_head(read))


# --- formats ----------------------------------------------------------------------------------

def test_canonical_json_and_zstd_frame():
    assert wi.canonical({"b": 1, "a": [1, "ü"]}) == '{"a":[1,"ü"],"b":1}'.encode()
    raw = b"x" * 1000
    blob = wi.zstd_compress(raw)
    assert zstandard.get_frame_parameters(blob).content_size == 1000
    assert wi.zstd_decompress(blob) == raw
    with pytest.raises(wi.WorldError, match="content size"):
        wi.zstd_decompress(zstandard.ZstdCompressor(write_content_size=False).compressobj().compress(raw)
                           + zstandard.ZstdCompressor(write_content_size=False).compressobj().flush())
    with pytest.raises(wi.WorldError, match="not a zstd"):
        wi.zstd_decompress(b"nope nope")
    with pytest.raises(wi.WorldError, match="more than"):
        wi.zstd_decompress(blob, max_size=10)


@pytest.mark.parametrize("size", [0, 1, 255, 256, 300, 65791, 65792, 70000])
def test_frame_content_size_header_forms(size):
    raw = bytes(range(256)) * (size // 256) + bytes(size % 256)
    assert wi._frame_content_size(wi.zstd_compress(raw)) == size


def test_zstd_cli_fallback(monkeypatch):
    import builtins
    real = builtins.__import__

    def no_libs(name, *a, **k):
        if name in ("zstandard", "compression"):
            raise ImportError(name)
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", no_libs)
    blob = wi.zstd_compress(b"hello world" * 50)
    assert wi._frame_content_size(blob) == 550
    assert wi.zstd_decompress(blob) == b"hello world" * 50
    monkeypatch.setattr(wi.shutil, "which", lambda _n: None)
    with pytest.raises(wi.WorldError, match="no zstd"):
        wi.zstd_decompress(blob)


def test_compat_min_game():
    parts = {"terrain.bin": {}, "ground.bin": {"part_version": 2}}
    assert COMPAT.min_game("0.8", parts) == "0.2.0"
    assert COMPAT.min_game("0.9", {"ground.bin": {"part_version": 1}}) == "0.3.0"
    with pytest.raises(wi.WorldError, match="tile format 0.7"):
        COMPAT.min_game("0.7", {})
    with pytest.raises(wi.WorldError, match="ground.bin version 3"):
        COMPAT.min_game("0.8", {"ground.bin": {"part_version": 3}})
    with pytest.raises(wi.WorldError, match="format must be 1"):
        wi.parse_compat('format = 2\nhead_min_game = "0.1.0"\n[fmt]\n"0.8" = "0.1.0"\n')
    with pytest.raises(wi.WorldError, match="X.Y.Z"):
        wi.parse_compat('format = 1\nhead_min_game = "0.1"\n[fmt]\n"0.8" = "0.1.0"\n')
    with pytest.raises(wi.WorldError, match="not an integer"):
        wi.parse_compat('format = 1\nhead_min_game = "0.1.0"\n[fmt]\n"0.8" = "0.1.0"\n[parts."a.bin"]\nx = "0.1.0"\n')
    with pytest.raises(wi.WorldError, match=r"\[fmt\]"):
        wi.parse_compat('format = 1\nhead_min_game = "0.1.0"\n')
    with pytest.raises(wi.WorldError, match="compat.toml"):
        wi.parse_compat('format = = 1')


def test_repository_compat_covers_what_the_importer_writes():
    from omniabus_importer import ground_mesh, objects, rail, structures, surface, tile_build, water
    compat = wi.load_compat(Path(__file__).parents[1] / "ci" / "compat.toml")
    parts = {"surface.bin": {"part_version": surface.PART_VERSION},
             "objects.bin": {"part_version": objects.PART_VERSION},
             "water.bin": {"part_version": water.VERSION},
             "ground.bin": {"part_version": ground_mesh.PART_VERSION},
             "structures.bin": {"part_version": structures.PART_VERSION},
             "rail.bin": {"part_version": rail.PART_VERSION}}
    assert wi.semver(compat.min_game(tile_build.FORMAT_VERSION, parts))
    assert wi.semver(compat.head)


def test_parse_range():
    assert wi.parse_range("14/8838-8839/5670") == ["14/8838/5670", "14/8839/5670"]
    assert len(wi.parse_range("14/8838-8847/5670-5678")) == 90
    for bad, msg in (("14/8839-8838/1", "empty"), ("13/1/1", "z14"), ("x", "z/x0"), ("14/0-99/0-99", "more than")):
        with pytest.raises(wi.WorldError, match=msg):
            wi.parse_range(bad)
    with pytest.raises(wi.WorldError, match="outside"):
        wi.parse_range("14/16384/0")
    assert wi.sort_tiles(["14/10/2", "14/9/3", "14/10/2"]) == ["14/9/3", "14/10/2"]
    with pytest.raises(wi.WorldError, match="canonical"):
        wi.check_tile_key("14/08/1")


# --- merge rules ------------------------------------------------------------------------------

def entry(parts: dict[str, str], b="b1", **kw) -> dict:
    return {"fmt": "0.8", "min_game": "0.1.0", "cc": ["AT"], "b": b,
            "parts": {n: {"sha256": s * 64, "size": 1, "raw_size": 1} for n, s in parts.items()}, **kw}


def test_merge_v_rule_and_builds():
    idx, c = wi.merge_index(None, {"14/1/1": entry({"a.bin": "a"}), "14/1/2": entry({"a.bin": "b"})},
                            {"b1": {"importer": "x"}}, 1)
    assert c == {"new": 2, "changed": 0, "unchanged": 0, "revived": 0}
    assert idx["tiles"]["14/1/1"]["v"] == 1 and idx["builds"]["b1"]["sources"] == "sources/world/1/b/b1/"
    # Identical bytes keep v (and take the new build id); a changed/added/removed part bumps it.
    idx2, c = wi.merge_index(idx, {"14/1/1": entry({"a.bin": "a"}, b="b2"),
                                   "14/1/2": entry({"a.bin": "b", "c.bin": "c"}, b="b2")}, {"b2": {}}, 2)
    assert c["unchanged"] == 1 and c["changed"] == 1
    assert idx2["tiles"]["14/1/1"] == {**entry({"a.bin": "a"}, b="b2"), "v": 1}
    assert idx2["tiles"]["14/1/2"]["v"] == 2
    assert set(idx2["builds"]) == {"b2"}  # b1 is referenced by no tile any more
    idx3, _ = wi.merge_index(idx2, {"14/1/2": entry({"a.bin": "b"}, b="b3")}, {"b3": {}}, 3)
    assert idx3["tiles"]["14/1/2"]["v"] == 3 and set(idx3["builds"]) == {"b2", "b3"}
    assert idx["generation"] == 1 and idx3["generation"] == 3  # the live copy is untouched


def test_retire_and_revive():
    idx, _ = wi.merge_index(None, {"14/1/1": entry({"a.bin": "a"}), "14/1/2": entry({"a.bin": "b"}, b="b0")},
                            {"b1": {}, "b0": {}}, 1)
    idx, done = wi.retire_tiles(idx, ["14/1/2", "14/9/9"], 2)
    assert done == ["14/1/2"] and idx["retired"] == {"14/1/2": 1} and set(idx["builds"]) == {"b1"}
    # A retired tile built again continues at retired v + 1 and leaves `retired`.
    idx, c = wi.merge_index(idx, {"14/1/2": entry({"a.bin": "b"}, b="b2")}, {"b2": {}}, 3)
    assert c["revived"] == 1 and idx["tiles"]["14/1/2"]["v"] == 2 and idx["retired"] == {}


def test_index_validation():
    good, _ = wi.merge_index(None, {"14/1/1": entry({"a.bin": "a"})}, {"b1": {}}, 1)
    wi.check_index(good)
    cases = [
        (lambda i: i.update(format="x"), "format"),
        (lambda i: i["tiles"]["14/1/1"].update(v=0), "v must be"),
        (lambda i: i["tiles"]["14/1/1"].update(cc=["AT", "AT"]), "cc must"),
        (lambda i: i["tiles"]["14/1/1"].update(cc=["at"]), "cc must"),
        (lambda i: i["tiles"]["14/1/1"].update(b="b9"), "not in builds"),
        (lambda i: i["tiles"]["14/1/1"]["parts"].update({"BAD": {}}), "bad part name"),
        (lambda i: i["tiles"]["14/1/1"]["parts"]["a.bin"].update(file="x"), "unknown fields"),
        (lambda i: i["tiles"]["14/1/1"]["parts"]["a.bin"].update(part_version=-1), "part_version"),
        (lambda i: i["tiles"]["14/1/1"]["parts"]["a.bin"].pop("raw_size"), "raw_size"),
        (lambda i: i["retired"].update({"14/1/1": 1}), "both listed and retired"),
        (lambda i: i["retired"].update({"14/1/5": 0}), "last v"),
        (lambda i: i["builds"]["b1"].update(sources="x/"), "sources must"),
        (lambda i: i["tiles"]["14/1/1"].update(min_game="1"), "X.Y.Z"),
    ]
    for mutate, msg in cases:
        bad = json.loads(json.dumps(good))
        mutate(bad)
        with pytest.raises(wi.WorldError, match=msg):
            wi.check_index(bad)


def test_head_validation():
    r = {"sha256": "a" * 64, "size": 1}
    head = wi.make_head(generation=1, generated=GEN, min_game="0.1.0", tiles={**r, "raw_size": 2}, attribution=r)
    assert "catalogue" not in head and "overview" not in head
    for mutate, msg in [(lambda h: h.update(generation=0), "generation"), (lambda h: h.pop("tiles"), "tiles"),
                        (lambda h: h.update(major=2), "major"), (lambda h: h.update(catalogue={}), "catalogue"),
                        (lambda h: h["tiles"].pop("raw_size"), "raw_size"), (lambda h: h.pop("attribution"), "attr")]:
        bad = json.loads(json.dumps(head))
        mutate(bad)
        with pytest.raises(wi.WorldError, match=msg):
            wi.check_head(bad)


def test_entries_from_manifest(tmp_path):
    region = make_region(tmp_path / "r", {"14/8842/5674": {"terrain.bin": b"t", "ground.bin": b"g"}},
                         pv={"ground.bin": 2})
    m = json.loads((region / "manifest.json").read_text())
    e = wi.entries_from_manifest(m, COMPAT, ["at"], "b1")["14/8842/5674"]
    assert e["min_game"] == "0.2.0" and e["cc"] == ["AT"] and "file" not in e["parts"]["terrain.bin"]
    assert e["parts"]["ground.bin"]["part_version"] == 2
    m["tiles"]["14/8842/5674"]["parts"]["terrain.bin"]["file"] = "x.zst"
    with pytest.raises(wi.WorldError, match="file must be"):
        wi.entries_from_manifest(m, COMPAT, ["AT"], "b1")
    with pytest.raises(wi.WorldError, match="z14"):
        wi.entries_from_manifest({"format": "omniabus-tile-manifest", "tiles": {"16/1/1": {}}}, COMPAT, ["AT"], "b")
    with pytest.raises(wi.WorldError, match="country"):
        wi.entries_from_manifest(m, COMPAT, ["AUT"], "b1")
    with pytest.raises(wi.WorldError, match="build id"):
        wi.entries_from_manifest(m, COMPAT, ["AT"], "b 1")


# --- publishing into a local tree -------------------------------------------------------------

def test_publish_local_first_then_update_and_verify(tmp_path):
    cdn = tmp_path / "cdn"
    r1 = make_region(tmp_path / "r1", {"14/1/1": {"terrain.bin": b"t1", "tile.json": b"{}"},
                                       "14/1/2": {"terrain.bin": b"t2", "tile.json": b"{}"}})
    with pytest.raises(wp.PublishError, match="very first"):
        publish(cdn, r1, "b1")
    plan = publish(cdn, r1, "b1", first=True)
    assert plan.live_generation is None and plan.generation == 1
    assert plan.summary["new"] == 2
    head = json.loads((cdn / wi.HEAD_KEY).read_bytes())
    assert head["generation"] == 1 and "catalogue" not in head
    assert (cdn / wi.head_key(wi.sha256((cdn / wi.HEAD_KEY).read_bytes()))).is_file()
    assert (cdn / "sources/world/1/b/b1/release-note.json").is_file()
    s = wi.verify(wi.make_reader(str(cdn)), generation=1)
    assert s["tiles"] == 2 and s["parts"] == 4 and not s["catalogue"]
    with pytest.raises(wp.PublishError, match="a head is live"):
        publish(cdn, r1, "b2", first=True)

    # Generation 2: one tile changed, one unchanged, one new; the old build stays referenced.
    r2 = make_region(tmp_path / "r2", {"14/1/1": {"terrain.bin": b"t1", "tile.json": b"{}"},
                                       "14/1/2": {"terrain.bin": b"t2'", "tile.json": b"{}"},
                                       "14/1/3": {"terrain.bin": b"t3", "tile.json": b"{}"}},
                     attribution=("Map data © OpenStreetMap contributors", "DEM: BEV"))
    plan = publish(cdn, r2, "b2")
    assert (plan.summary["new"], plan.summary["changed"], plan.summary["unchanged"]) == (1, 1, 1)
    idx = live_index(cdn)
    assert {k: e["v"] for k, e in idx["tiles"].items()} == {"14/1/1": 1, "14/1/2": 2, "14/1/3": 1}
    # Unchanged parts are not staged again.
    assert not any(k.startswith("tiles/1/14/1/1/") for k in plan.files)
    att = json.loads((cdn / wi.attribution_key(plan.head["attribution"]["sha256"])).read_bytes())
    assert att["texts"] == ["Map data © OpenStreetMap contributors", "DEM: BEV"]
    assert wi.verify(wi.make_reader(str(cdn)))["generation"] == 2


def test_publish_refuses_a_moved_pointer_and_foreign_bytes(tmp_path):
    cdn = tmp_path / "cdn"
    r1 = make_region(tmp_path / "r1", {"14/1/1": {"terrain.bin": b"t1"}})
    publish(cdn, r1, "b1", first=True)
    read = wi.make_reader(str(cdn))
    stale = wp.prepare_build(read, [wp.load_region(r1, ["AT"])], build_id="b2", compat=COMPAT, generated=GEN)
    publish(cdn, r1, "b3")
    with pytest.raises(wp.PublishError, match="plan again"):
        wp.apply_local(stale, cdn)
    plan = wp.prepare_build(read, [wp.load_region(r1, ["AT"])], build_id="b4", compat=COMPAT, generated=GEN)
    key = next(k for k in plan.files if k.endswith("release-note.json"))
    (cdn / key).parent.mkdir(parents=True)
    (cdn / key).write_bytes(b"other")
    with pytest.raises(wp.PublishError, match="different bytes"):
        wp.apply_local(plan, cdn)


def test_publish_checks_region_parts(tmp_path):
    r = make_region(tmp_path / "r", {"14/1/1": {"terrain.bin": b"t1"}})
    (r / "14/1/1/terrain.bin.zst").write_bytes(wi.zstd_compress(b"t2"))
    with pytest.raises(wp.PublishError, match="does not match"):
        publish(tmp_path / "cdn", r, "b1", first=True)
    with pytest.raises(wp.PublishError, match="no regions"):
        wp.prepare_build(wi.make_reader(str(tmp_path / "cdn")), [], build_id="b", compat=COMPAT, generated=GEN)
    with pytest.raises(wp.PublishError, match="country codes"):
        wp.load_region(r)


def test_chunk_json_supplies_countries_and_sources(tmp_path):
    r = make_region(tmp_path / "r", {"14/1/1": {"terrain.bin": b"t1"}})
    (r / "cut.osm.pbf").write_bytes(b"pbf")
    (r / "chunk.json").write_text(json.dumps({"chunk": "c0", "cc": ["DE", "AT"], "sources": ["cut.osm.pbf"]}))
    region = wp.load_region(r)
    assert region.cc == ["DE", "AT"] and region.chunk == "c0"
    cdn = tmp_path / "cdn"
    plan = wp.prepare_build(wi.make_reader(str(cdn)), [region], build_id="b1", compat=COMPAT, generated=GEN,
                            first=True, inputs={"linz": {"osm": []}})
    wp.apply_local(plan, cdn)
    assert (cdn / "sources/world/1/b/b1/cut.osm.pbf").read_bytes() == b"pbf"
    idx = live_index(cdn)
    assert idx["tiles"]["14/1/1"]["cc"] == ["AT", "DE"] and idx["builds"]["b1"]["inputs"] == {"linz": {"osm": []}}
    (r / "chunk.json").write_text(json.dumps({"cc": ["AT"], "sources": ["../x"]}))
    with pytest.raises(wp.PublishError, match="bad source"):
        wp.load_region(r)
    (r / "chunk.json").write_text(json.dumps({"cc": ["AT"], "sources": ["gone.pbf"]}))
    with pytest.raises(wp.PublishError, match="missing"):
        wp.load_region(r)


def test_retire_publish(tmp_path):
    cdn = tmp_path / "cdn"
    publish(cdn, make_region(tmp_path / "r", {"14/1/1": {"t.bin": b"1"}, "14/1/2": {"t.bin": b"2"}}), "b1", first=True)
    read = wi.make_reader(str(cdn))
    assert wp.prepare_retire(read, ["14/5/5"], generated=GEN, compat=COMPAT) is None
    plan = wp.prepare_retire(read, wi.parse_range("14/1/2-3"), generated=GEN, compat=COMPAT)
    wp.apply_local(plan, cdn)
    idx = live_index(cdn)
    assert idx["retired"] == {"14/1/2": 1} and list(idx["tiles"]) == ["14/1/1"] and idx["generation"] == 2
    assert wi.verify(read)["tiles"] == 1
    with pytest.raises(wp.PublishError, match="no head yet"):
        wp.prepare_retire(wi.make_reader(str(tmp_path / "empty")), ["14/1/1"], generated=GEN, compat=COMPAT)


def _catalogue_dir(root: Path, snapshot: str) -> Path:
    root.mkdir(parents=True)
    raw = b'{"format":"omniabus-line-catalogue","lines":[]}'
    blob = wi.zstd_compress(raw)
    name = f"{wi.sha256(blob)}.AT.json.zst"
    (root / name).write_bytes(blob)
    (root / "index.json").write_bytes(wi.canonical({
        "format": "omniabus-line-catalogue-index", "format_version": "0.1", "snapshot": snapshot,
        "countries": [{"cc": "AT", "file": name, "lines": 0, "name": "Österreich", **wi.ref(blob, raw)}]}))
    return root


def _overview_dir(root: Path) -> Path:
    levels = {}
    for key in ("6/34/22", "10/550/355"):
        data = key.encode()
        sha = wi.sha256(data)
        (root / key).mkdir(parents=True)
        (root / key / f"{sha}.webp").write_bytes(data)
        levels.setdefault(key.split("/")[0], {})[key] = wi.ref(data)
    (root / "index.json").write_bytes(wi.canonical({"format": wi.OVERVIEW_FORMAT, "levels": levels}))
    return root


def test_catalogue_publish(tmp_path):
    cdn = tmp_path / "cdn"
    read = wi.make_reader(str(cdn))
    cat = _catalogue_dir(tmp_path / "cat", "20261207T000000Z")
    with pytest.raises(wp.PublishError, match="no head yet"):
        wp.prepare_catalogue(read, cat, generated=GEN, compat=COMPAT)
    publish(cdn, make_region(tmp_path / "r", {"14/1/1": {"t.bin": b"1"}}), "b1", first=True)
    plan = wp.prepare_catalogue(read, cat, generated=GEN, compat=COMPAT, overview_dir=_overview_dir(tmp_path / "ov"),
                                attribution=["OSM"])
    wp.apply_local(plan, cdn)
    s = wi.verify(read)
    assert s["generation"] == 2 and s["catalogue"] and s["overview"]
    assert plan.summary["countries"] == ["AT"]
    # The same snapshot again: nothing to publish.
    assert wp.prepare_catalogue(read, cat, generated=GEN, compat=COMPAT) is None
    # A later build keeps the catalogue and the overview in the head.
    publish(cdn, make_region(tmp_path / "r2", {"14/1/2": {"t.bin": b"2"}}), "b2")
    s = wi.verify(read)
    assert s["generation"] == 3 and s["catalogue"] and s["overview"] and s["tiles"] == 2
    # A new snapshot without an overview keeps the live overview.
    plan = wp.prepare_catalogue(read, _catalogue_dir(tmp_path / "cat2", "20261214T000000Z"), generated=GEN,
                                compat=COMPAT)
    assert plan.head["overview"] == wi.read_head(read)["overview"]


def test_write_plan_layout(tmp_path):
    cdn = tmp_path / "cdn"
    r = make_region(tmp_path / "r", {"14/1/1": {"t.bin": b"1"}})
    plan = wp.prepare_build(wi.make_reader(str(cdn)), [wp.load_region(r, ["AT"])], build_id="b1", compat=COMPAT,
                            generated=GEN, first=True)
    info = wp.write_plan(plan, tmp_path / "out")
    out = tmp_path / "out"
    assert info["live_generation"] is None and info["generation"] == 1
    assert (out / "head/head.json").read_bytes() == plan.head_bytes
    keys = (out / "head.objects").read_text().split()
    assert keys == plan.objects and all((out / "cdn" / k).is_file() for k in keys)
    assert sorted(p.name for p in (out / "cdn").iterdir()) == ["attribution", "index", "sources", "tiles"]
    with pytest.raises(wp.PublishError, match="not empty"):
        wp.write_plan(plan, out)


def test_verify_detects_damage(tmp_path):
    cdn = tmp_path / "cdn"
    publish(cdn, make_region(tmp_path / "r", {"14/1/1": {"t.bin": b"1"}}), "b1", first=True)
    read = wi.make_reader(str(cdn))
    with pytest.raises(wi.WorldError, match="expected 5"):
        wi.verify(read, generation=5)
    part = next((cdn / "tiles").rglob("*.zst"))
    part.write_bytes(b"broken")
    with pytest.raises(wi.WorldError, match="does not match"):
        wi.verify(read)
    part.unlink()
    with pytest.raises(wi.NotFound):
        wi.verify(read)
    with pytest.raises(wi.WorldError, match="no head"):
        wi.verify(wi.make_reader(f"file://{tmp_path}/none"))
    (cdn / "sources/world/1/b/b1/release-note.json").unlink()
    part.write_bytes(wi.zstd_compress(b"1"))
    with pytest.raises(wi.WorldError, match="release-note"):
        wi.verify(read)
