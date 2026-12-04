import hashlib
import json
import sys
from pathlib import Path

import pytest

from omniabus_importer.cdn_release import ReleaseError, package_release
from omniabus_importer.cli import main

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "cdn"))
import omnia_cdn  # noqa: E402  (tools/cdn, ADR 0016 reference implementation)


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def make_region(root: Path, rid: str = "linz38", tiles=("14/8842/5674", "14/8841/5673"),
                sources: dict[str, bytes] | None = None) -> Path:
    """A region directory as build-region writes it, with made-up part bytes."""
    region = root / rid
    sources = {"linz.osm.pbf": b"osm bytes", "dem.tif": b"dem bytes"} if sources is None else sources
    doc = {"format": "omniabus-tile-manifest", "format_version": "0.8", "id": rid, "name": rid.title(),
           "sources": [{"id": n.split(".")[0], "file": n, "sha256": _sha(b), "license": "ODbL-1.0"}
                       for n, b in sources.items()]
           + [{"id": "remote", "file": "x.tif", "location": "/vsicurl/https://example.org/x.tif"}],
           "attribution": ["Map data © OpenStreetMap contributors", f"DEM {rid}"], "tiles": {}}
    for key in tiles:
        parts = {}
        for part in ("tile.json", "terrain.bin"):
            blob = f"{rid} {key} {part}".encode()
            (region / key).mkdir(parents=True, exist_ok=True)
            (region / key / f"{part}.zst").write_bytes(blob)
            parts[part] = {"file": f"{part}.zst", "sha256": _sha(blob), "size": len(blob), "raw_size": 99}
        doc["tiles"][key] = {"parts": parts}
    (region / "manifest.json").write_text(json.dumps(doc, indent=1) + "\n")
    src = root / "inputs"
    src.mkdir(exist_ok=True)
    for n, b in sources.items():
        (src / n).write_bytes(b)
    return region


def test_release_layout_matches_adr_0016(tmp_path):
    region = make_region(tmp_path)
    out = tmp_path / "out"
    info = package_release([region], 7, out, source_dirs=[tmp_path / "inputs"], generated="2026-12-04T00:00:00Z",
                           commit="abc")
    cdn = out / "cdn"
    raw = (region / "manifest.json").read_bytes()
    index = json.loads((out / "release.json").read_bytes())
    assert index["format"] == "release-v0" and index["major"] == 1 and index["release"] == 7
    assert index["regions"] == {"8/138/88": {"sha256": _sha(raw), "size": len(raw)}}
    assert index["curated"] == [{"id": "linz38", "name": "Linz38", "region": "8/138/88"}]
    assert index["packs"] == {} and index["sources"] == "https://cdn.omniabus.org/sources/world/1/7/"
    # Region manifest = manifest.json verbatim, content-addressed.
    assert (cdn / f"manifests/1/8/138/88/{_sha(raw)}.json").read_bytes() == raw
    # Every part under tiles/<major>/<z>/<x>/<y>/<sha256>.<file>, bytes unchanged.
    doc = json.loads(raw)
    for key, tile in doc["tiles"].items():
        for p in tile["parts"].values():
            assert (cdn / f"tiles/1/{key}/{p['sha256']}.{p['file']}").read_bytes() == (region / key / p["file"]).read_bytes()
    src = cdn / "sources/world/1/7"
    assert (src / "linz.osm.pbf").read_bytes() == b"osm bytes" and (src / "dem.tif").is_file()
    assert not (src / "x.tif").exists()  # remote input: recorded by location only
    att = (src / "attribution.json").read_bytes()
    assert index["attribution"] == {"sha256": _sha(att), "size": len(att)}
    assert json.loads(att)["texts"] == doc["attribution"]
    assert "OpenStreetMap" in (src / "ATTRIBUTION.md").read_text()
    note = json.loads((src / "release-note.json").read_bytes())
    assert note["importer"]["commit"] == "abc" and note["regions"][0]["id"] == "linz38"
    # The objects list names every file of the tree plus the release index and itself.
    keys = (out / "release.objects").read_text().split()
    isha = _sha((out / "release.json").read_bytes())
    files = {p.relative_to(cdn).as_posix() for p in cdn.rglob("*") if p.is_file()}
    assert set(keys) == files | {f"releases/1/{isha}.json", f"releases/1/{isha}.objects"}
    assert info["release_index_sha256"] == isha and info["objects"] == len(keys)
    # The ADR 0016 tool agrees: every referenced sha256 is covered (GC keeps the release whole).
    missing, unchecked = omnia_cdn.check_objects(out / "release.json", keys, cdn)
    assert missing == [] and unchecked == []


def test_two_regions_in_different_cells(tmp_path):
    a = make_region(tmp_path, "linz38")
    b = make_region(tmp_path, "wels", tiles=("14/8800/5680",))
    out = tmp_path / "out"
    package_release([a, b], 1, out, source_dirs=[tmp_path / "inputs"])
    index = json.loads((out / "release.json").read_bytes())
    assert set(index["regions"]) == {"8/138/88", "8/137/88"}
    assert [c["id"] for c in index["curated"]] == ["linz38", "wels"]


def _corrupt_part(region: Path) -> None:
    (region / "14/8842/5674/terrain.bin.zst").write_bytes(b"tampered")


def _bad_manifest(region: Path, **change) -> None:
    doc = json.loads((region / "manifest.json").read_text())
    doc.update(change)
    (region / "manifest.json").write_text(json.dumps(doc))


@pytest.mark.parametrize("case, match", [
    ("tampered", "does not match"),
    ("missing-part", "does not match"),
    ("two-cells", "spans 2 z8 cells"),
    ("coarse", "coarser"),
    ("format", "not an OmniaBus region"),
    ("id", "not a plain name"),
    ("no-tiles", "no tiles"),
    ("bad-tile", "tile id"),
    ("bad-part", "bad file"),
    ("source-missing", "not found"),
    ("same-cell", "share z8 cell"),
    ("same-id", "given twice"),
    ("not-json", "manifest.json"),
    ("non-canonical", "not canonical"),
    ("entry-not-object", "not an object"),
    ("bool-size", "bad file"),
    ("reserved-source", "reserved"),
])
def test_refuses_bad_input(tmp_path, case, match):
    region = make_region(tmp_path)
    regions = [region]
    sources = [tmp_path / "inputs"]
    if case == "tampered":
        _corrupt_part(region)
    elif case == "missing-part":
        (region / "14/8842/5674/terrain.bin.zst").unlink()
    elif case == "two-cells":
        region = make_region(tmp_path / "b", tiles=("14/8842/5674", "14/8896/5674"))
        regions = [region]
    elif case == "coarse":
        region = make_region(tmp_path / "b", tiles=("7/69/44",))
        regions = [region]
    elif case == "format":
        _bad_manifest(region, format="something")
    elif case == "id":
        _bad_manifest(region, id="../evil")
    elif case == "no-tiles":
        _bad_manifest(region, tiles={})
    elif case == "bad-tile":
        _bad_manifest(region, tiles={"14/1": {"parts": {}}})
    elif case == "bad-part":
        doc = json.loads((region / "manifest.json").read_text())
        doc["tiles"]["14/8842/5674"]["parts"]["tile.json"]["file"] = "../../x"
        (region / "manifest.json").write_text(json.dumps(doc))
    elif case == "source-missing":
        sources = []
    elif case == "same-cell":
        regions = [region, make_region(tmp_path / "b", "other")]
    elif case == "same-id":
        regions = [region, make_region(tmp_path / "b", "linz38", tiles=("14/8800/5680",))]
    elif case == "not-json":
        (region / "manifest.json").write_text("{")
    elif case == "non-canonical":
        doc = json.loads((region / "manifest.json").read_text())
        doc["tiles"]["14/08842/5674"] = doc["tiles"].pop("14/8842/5674")
        (region / "manifest.json").write_text(json.dumps(doc))
    elif case in ("entry-not-object", "bool-size"):
        doc = json.loads((region / "manifest.json").read_text())
        parts = doc["tiles"]["14/8842/5674"]["parts"]
        if case == "entry-not-object":
            parts["tile.json"] = "x"
        else:
            parts["tile.json"]["size"] = True
        (region / "manifest.json").write_text(json.dumps(doc))
    elif case == "reserved-source":
        region = make_region(tmp_path / "b", sources={"attribution.json": b"x"})
        regions, sources = [region], [tmp_path / "b/inputs"]
    with pytest.raises(ReleaseError, match=match):
        package_release(regions, 1, tmp_path / "out", source_dirs=sources)


@pytest.mark.parametrize("kwargs, match", [
    ({"release": 0}, "release must be"),
    ({"base_url": "http://cdn.example/"}, "base URL"),
    ({"regions": []}, "no regions"),
])
def test_refuses_bad_arguments(tmp_path, kwargs, match):
    region = make_region(tmp_path)
    args = {"regions": [region], "release": 1}
    args.update(kwargs)
    regions, release = args.pop("regions"), args.pop("release")
    with pytest.raises(ReleaseError, match=match):
        package_release(regions, release, tmp_path / "out", source_dirs=[tmp_path / "inputs"], **args)


def test_refuses_non_empty_output_and_conflicting_inputs(tmp_path):
    region = make_region(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    (out / "x").write_text("x")
    with pytest.raises(ReleaseError, match="not empty"):
        package_release([region], 1, out, source_dirs=[tmp_path / "inputs"])
    # Two regions naming different inputs with the same file name.
    other = make_region(tmp_path / "b", "wels", tiles=("14/8800/5680",), sources={"linz.osm.pbf": b"other"})
    with pytest.raises(ReleaseError, match="two different inputs"):
        package_release([region, other], 1, tmp_path / "out2", source_dirs=[tmp_path / "inputs", tmp_path / "b/inputs"])


def test_cli_cdn_release(tmp_path, capsys):
    region = make_region(tmp_path)
    rc = main(["cdn-release", "--region", str(region), "--release", "3", "--out", str(tmp_path / "out"),
               "--sources", str(tmp_path / "inputs"), "--commit", "deadbeef"])
    assert rc == 0 and "release 3 (linz38)" in capsys.readouterr().out
    assert main(["cdn-release", "--region", str(region), "--release", "3", "--out", str(tmp_path / "out")]) == 2
    assert "error:" in capsys.readouterr().err
