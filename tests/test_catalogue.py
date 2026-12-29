import hashlib
import json

import pytest
import zstandard

from omniabus_importer import catalogue as cat
from omniabus_importer.catalogue import (CatalogueError, build_catalogue, chain_ways, delta_code, delta_decode,
                                         normalise_colour, route_tiles, tile_xy, write_catalogue)
from omniabus_importer.catalogue_scan import ScanError, read_scan, scan_extract, write_scan
from omniabus_importer.cli import main
from conftest import OsmBuilder

SNAP = "20261201T000000Z"


def square(b: OsmBuilder, first_node: int, way_id: int, x0, y0, x1, y1) -> int:
    ids = [b.node(first_node + i, x, y) for i, (x, y) in enumerate([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])]
    return b.way(way_id, ids + [ids[0]])


def admin(b: OsmBuilder, rid: int, way_id: int, level: int, name: str, **tags):
    b.relation(rid, [("w", way_id, "outer")], type="boundary", boundary="administrative",
               admin_level=str(level), name=name, **tags)


def town(b: OsmBuilder, cc="AT", country_rid=9000, x0=-5000, x1=5000, node_base=9000, way_base=9000,
         with_state=True):
    """Country (+ state + municipality) boundaries covering x0..x1, y -5000..5000."""
    square(b, node_base, way_base, x0, -5000, x1, 5000)
    admin(b, country_rid, way_base, 2, f"Land {cc}", **{"ISO3166-1:alpha2": cc, "name:en": f"Country {cc}"})
    if with_state:
        square(b, node_base + 10, way_base + 1, x0 + 10, -4000, x1 - 10, 4000)
        admin(b, country_rid + 1, way_base + 1, 4, f"State {cc}")
        square(b, node_base + 20, way_base + 2, x0 + 20, -3000, x1 - 20, 3000)
        admin(b, country_rid + 2, way_base + 2, 8, f"Town {cc}")


def line_osm(b: OsmBuilder, *, reverse_first=False, master=True):
    """Two-way road 0..600 m east with three stops (stop position + platform) and a route back."""
    for i, x in enumerate((0, 200, 400, 600)):
        b.node(1 + i, x, 0)
    b.node(5, 300, 0)
    b.way(100, [2, 1] if reverse_first else [1, 2], highway="primary")
    b.way(101, [2, 5, 3])
    b.way(102, [3, 4])
    for i, (x, name) in enumerate(((0, "Alpha"), (400, "Beta"), (600, "Gamma"))):
        b.node(20 + i, x, 0, public_transport="stop_position", name=name)
        b.node(30 + i, x, 8, public_transport="platform", name=name)
    # stops share nodes 1/3/4 positions but are separate nodes for simplicity
    stops = [("n", 20, "stop"), ("n", 30, "platform"), ("n", 21, "stop"), ("n", 31, "platform"),
             ("n", 22, "stop"), ("n", 32, "platform")]
    ways = [("w", 100, ""), ("w", 101, ""), ("w", 102, "")]
    common = dict(type="route", route="bus", ref="7", network="Net", operator="Op", **{"public_transport:version": "2"})
    b.relation(500, stops + ways, name="Bus 7: Alpha => Gamma", **{"from": "Alpha", "to": "Gamma"}, colour="#abc",
               **common)
    back = [stops[4], stops[5], stops[2], stops[3], stops[0], stops[1]]
    b.relation(501, back + ways[::-1], name="Bus 7: Gamma => Alpha", **{"from": "Gamma", "to": "Alpha"}, **common)
    if master:
        b.relation(600, [("r", 500, ""), ("r", 501, "")], type="route_master", route_master="bus", ref="7",
                   name="Bus 7", network="Net", operator="Op", colour="#AABBCC")


def decode(path):
    return json.loads(zstandard.ZstdDecompressor().decompress(path.read_bytes()))


@pytest.fixture
def simple(tmp_path):
    b = OsmBuilder()
    town(b)
    line_osm(b)
    return b.write(tmp_path / "town.osm.pbf")


def test_scan_and_catalogue_of_a_simple_line(simple, tmp_path):
    files = build_catalogue([scan_extract(simple)], snapshot=SNAP)
    write_catalogue(files, tmp_path / "out")
    out = tmp_path / "out"
    index = json.loads((out / "index.json").read_bytes())
    assert (out / f"{hashlib.sha256((out / 'index.json').read_bytes()).hexdigest()}.index.json").exists()
    assert index["format"] == "omniabus-line-catalogue-index" and index["snapshot"] == SNAP
    (c,) = index["countries"]
    assert (c["cc"], c["name"], c["names"], c["lines"]) == ("AT", "Land AT", {"en": "Country AT"}, 1)
    blob = (out / c["file"]).read_bytes()
    assert c["sha256"] == hashlib.sha256(blob).hexdigest() and c["size"] == len(blob)
    assert c["file"] == f"{c['sha256']}.AT.json.zst"
    assert zstandard.get_frame_parameters(blob).content_size == c["raw_size"]
    doc = decode(out / c["file"])
    assert doc["regions"] == [{"name": "State AT", "level": 4, "parent": -1, "osm": 9001},
                              {"name": "Town AT", "level": 8, "parent": 0, "osm": 9002}]
    (line,) = doc["lines"]
    assert (line["id"], line["ref"], line["name"], line["colour"], line["mode"]) == ("r600", "7", "Bus 7", "#AABBCC", "bus")
    assert (line["region"], line["also_in"], line["countries"]) == (1, [], ["AT"])
    assert line["stop_count"] == 3
    v0, v1 = line["variants"]
    assert (v0["relation"], v0["from"], v0["to"], v0["issues"]) == (500, "Alpha", "Gamma", [])
    assert 590 < v0["length_m"] < 610 and v1["issues"] == []
    assert [doc["stops"][i][0] for i in v0["stops"]] == ["Alpha", "Beta", "Gamma"]
    assert [doc["stops"][i][0] for i in v1["stops"]] == ["Gamma", "Beta", "Alpha"]
    assert doc["stops"][v0["stops"][0]][3] == 20  # the stop position node, positive = node
    tiles = delta_decode(v0["tiles"])
    assert len(tiles) == len(set(tiles)) >= 9
    s, w, n, e = line["bbox"]
    assert s <= doc["stops"][0][1] <= n and w <= doc["stops"][0][2] <= e
    lobj = json.loads((out / SNAP / "lines" / "r600.json").read_bytes())
    assert lobj["format"] == "omniabus-line" and lobj["countries"] == ["AT"]
    assert [s[0] for s in lobj["variants"][0]["stops"]] == ["Alpha", "Beta", "Gamma"]
    assert set(delta_decode(lobj["tiles"])) == set(tiles) | set(delta_decode(v1["tiles"]))


def test_output_is_deterministic(simple):
    a = build_catalogue([scan_extract(simple)], snapshot=SNAP).files
    b = build_catalogue([scan_extract(simple)], snapshot=SNAP).files
    assert a == b


def test_scan_round_trip_and_cli(simple, tmp_path, capsys):
    scan_path = tmp_path / "town.scan.json.zst"
    assert main(["catalogue-scan", "--pbf", simple, "--out", str(scan_path)]) == 0
    assert read_scan(str(scan_path)) == json.loads(json.dumps(scan_extract(simple)))
    assert main(["catalogue", "--scan", str(scan_path), "--out", str(tmp_path / "o"), "--snapshot", SNAP]) == 0
    assert "1 lines" in capsys.readouterr().out
    assert (tmp_path / "o" / SNAP / "lines" / "r600.json").exists()
    # no snapshot in a synthetic PBF header and none given
    assert main(["catalogue", "--pbf", simple, "--out", str(tmp_path / "x")]) == 2
    for bad in ("../evil", "..", ".", "a/b", "2026-12-01T00:00:00Z", "x\n", ""):
        assert main(["catalogue", "--pbf", simple, "--out", str(tmp_path / "x"), "--snapshot", bad]) == 2, bad
    assert not (tmp_path / "x").exists()


def test_snapshot_from_pbf_header(tmp_path):
    import osmium
    from osmium.osm.mutable import Node
    from omniabus_importer.catalogue_scan import snapshot_of
    h = osmium.io.Header()
    h.set("osmosis_replication_timestamp", "2026-12-01T21:21:00Z")
    p = str(tmp_path / "h.osm.pbf")
    with osmium.SimpleWriter(p, header=h) as w:
        w.add_node(Node(id=1, location=(14.3, 48.3)))
    assert snapshot_of(p) == "20261201T212100Z"


def test_read_scan_rejects_other_files(tmp_path):
    p = tmp_path / "x.zst"
    write_scan({"format": "something"}, str(p))
    with pytest.raises(ScanError):
        read_scan(str(p))


def test_write_catalogue_stays_in_out_dir(tmp_path):
    bad = cat.CatalogueFiles(snapshot="s", files={"../escape.json": b"x"}, countries=[], line_count=0)
    with pytest.raises(CatalogueError):
        write_catalogue(bad, tmp_path / "out")
    assert not (tmp_path / "escape.json").exists()


def test_no_scans_is_an_error():
    with pytest.raises(CatalogueError):
        build_catalogue([], snapshot=SNAP)


def test_reversed_first_way_is_not_a_gap(tmp_path):
    b = OsmBuilder()
    line_osm(b, reverse_first=True)
    files = build_catalogue([scan_extract(b.write(tmp_path / "t.osm.pbf"))], snapshot=SNAP, fallback_cc="at")
    doc = json.loads(zstandard.ZstdDecompressor().decompress(files.files[files.countries[0]["file"]]))
    assert files.countries[0]["cc"] == "AT" and files.countries[0]["name"] == ""
    assert doc["regions"] == [] and doc["lines"][0]["region"] == -1
    assert [v["issues"] for v in doc["lines"][0]["variants"]] == [[], []]


def ways_of(*seqs):
    return {str(100 + i): [[nid, nid * 10, nid * 10] for nid in s] for i, s in enumerate(seqs)}


def test_chain_ways_cases():
    # straight, second way reversed
    chains, gaps, missing = chain_ways([100, 101], ways_of([1, 2], [3, 2]))
    assert (gaps, missing, [len(c) for c in chains]) == (0, 0, [3])
    # disconnected
    chains, gaps, _ = chain_ways([100, 101], ways_of([1, 2], [3, 4]))
    assert gaps == 1 and len(chains) == 2
    # missing way
    chains, gaps, missing = chain_ways([100, 105, 101], ways_of([1, 2], [2, 3]))
    assert (gaps, missing) == (1, 1)
    # roundabout entered at 2, left at 4
    chains, gaps, _ = chain_ways([100, 101, 102], ways_of([1, 2], [5, 2, 3, 4, 5], [4, 9]))
    assert gaps == 0 and [n[0] // 10 for n in chains[0]] == [1, 2, 3, 4, 9]
    # roundabout never left
    chains, gaps, _ = chain_ways([100, 101, 102], ways_of([1, 2], [5, 2, 3, 4, 5], [7, 8]))
    assert gaps == 1
    # route starting on a roundabout
    chains, gaps, _ = chain_ways([100, 101], ways_of([5, 2, 3, 4, 5], [3, 9]))
    assert gaps == 0 and chains[0][-1][0] == 90


def test_quality_issues(tmp_path):
    b = OsmBuilder()
    b.node(1, 0, 0)
    b.node(2, 100, 0)
    b.node(3, 300, 0)
    b.node(4, 400, 0)
    b.way(100, [1, 2])
    b.way(101, [3, 4])  # does not connect
    b.node(20, 0, 0, public_transport="stop_position", name="Lonely")  # no platform
    b.node(21, 400, 0, public_transport="platform")  # unnamed
    b.relation(500, [("w", 100, ""), ("n", 20, "stop"), ("w", 101, ""), ("n", 21, "platform"),
                     ("w", 999, ""), ("n", 998, "stop")],
               type="route", route="bus", ref="1", **{"public_transport:version": "1"})
    b.relation(501, [("w", 100, "")], type="route", route="trolleybus", ref="2")
    b.relation(502, [("n", 20, "stop")], type="route", route="bus", ref="")
    b.relation(503, [("n", 20, "stop")], type="route", route="tram", ref="T")  # not a wanted mode
    files = build_catalogue([scan_extract(b.write(tmp_path / "q.osm.pbf"))], snapshot=SNAP, fallback_cc="ZZ")
    doc = json.loads(zstandard.ZstdDecompressor().decompress(files.files[files.countries[0]["file"]]))
    assert files.countries[0]["cc"] == "ZZ"
    by = {l["id"]: l for l in doc["lines"]}
    assert set(by) == {"r500", "r501", "r502"}
    assert by["r500"]["variants"][0]["issues"] == ["gap", "missing_members", "ptv1", "stop_without_platform",
                                                   "unnamed_stop", "unordered"]
    assert by["r501"]["mode"] == "trolleybus" and by["r501"]["variants"][0]["issues"] == ["no_stops"]
    assert by["r502"]["variants"][0]["issues"] == ["no_ways", "stop_without_platform"]
    assert by["r502"]["variants"][0]["tiles"]  # tiles from the stops when there are no ways
    tram = build_catalogue([scan_extract(str(tmp_path / "q.osm.pbf"), modes=["tram"])], snapshot=SNAP, fallback_cc="ZZ")
    assert tram.line_count == 1


def test_lone_routes_are_grouped_only_when_close(tmp_path):
    b = OsmBuilder()
    line_osm(b, master=False)
    # same ref/operator/network 20 km away: a different town's line 7
    b.node(40, 20000, 0)
    b.node(41, 20300, 0)
    b.way(110, [40, 41])
    b.relation(510, [("w", 110, "")], type="route", route="bus", ref="7", network="Net", operator="Op",
               name="Other 7")
    files = build_catalogue([scan_extract(b.write(tmp_path / "l.osm.pbf"))], snapshot=SNAP, fallback_cc="AT")
    doc = json.loads(zstandard.ZstdDecompressor().decompress(files.files[files.countries[0]["file"]]))
    assert [(l["id"], [v["relation"] for v in l["variants"]]) for l in doc["lines"]] == \
        [("r500", [500, 501]), ("r510", [510])]
    assert doc["lines"][0]["name"] == "Bus 7: Alpha => Gamma" and doc["lines"][0]["colour"] == "#AABBCC"


def cross_border(tmp_path):
    """Line 9 runs from country AA (x < 0) into country BB (x > 0); each extract holds its half."""
    paths = []
    for cc, x0, x1, nodes, stops in (("AA", -5000, 0, [(1, -600), (2, 0)], [(20, -600, "West")]),
                                     ("BB", 0, 5000, [(2, 0), (3, 600)], [(21, 600, "East")])):
        b = OsmBuilder()
        town(b, cc=cc, country_rid=9000 if cc == "AA" else 9100, x0=x0, x1=x1,
             node_base=9000 if cc == "AA" else 9100, way_base=9000 if cc == "AA" else 9100, with_state=False)
        for nid, x in nodes:
            b.node(nid, x, 0)
        b.way(100 if cc == "AA" else 101, [n for n, _ in nodes])
        for nid, x, name in stops:
            b.node(nid, x, 0, public_transport="platform", name=name)
        b.relation(500, [("n", 20, "platform"), ("n", 21, "platform"), ("w", 100, ""), ("w", 101, "")],
                   type="route", route="bus", ref="9", name="Bus 9")
        paths.append(b.write(tmp_path / f"{cc}.osm.pbf"))
    return paths


def test_cross_border_line_is_unioned(tmp_path):
    a, b = cross_border(tmp_path)
    alone = build_catalogue([scan_extract(a)], snapshot=SNAP)
    doc = json.loads(zstandard.ZstdDecompressor().decompress(alone.files[alone.countries[0]["file"]]))
    assert "gap" in doc["lines"][0]["variants"][0]["issues"]
    assert "missing_members" in doc["lines"][0]["variants"][0]["issues"]

    files = build_catalogue([scan_extract(a), scan_extract(b)], snapshot=SNAP)
    assert [(c["cc"], c["lines"]) for c in files.countries] == [("AA", 1), ("BB", 1)]
    docs = [json.loads(zstandard.ZstdDecompressor().decompress(files.files[c["file"]])) for c in files.countries]
    for d in docs:
        (line,) = d["lines"]
        assert line["id"] == "r500" and line["countries"] == ["AA", "BB"]
        assert line["variants"][0]["issues"] == []
        assert 1150 < line["length_m"] < 1250
        assert [d["stops"][i][0] for i in line["variants"][0]["stops"]] == ["West", "East"]
    assert docs[0]["lines"][0]["variants"][0]["tiles"] == docs[1]["lines"][0]["variants"][0]["tiles"]
    lobj = json.loads(files.files[f"{SNAP}/lines/r500.json"])
    assert lobj["countries"] == ["AA", "BB"]
    assert docs[0]["lines"][0]["region"] == -1  # no municipalities in this fixture


def test_unknown_country_only_when_nothing_is_known(tmp_path):
    # Only country AA's boundary is in the extract; the stop in BB has no country: the line is
    # listed under AA only, not also under ZZ.
    a, _b = cross_border(tmp_path)
    b = OsmBuilder()
    town(b, cc="AA", x0=-5000, x1=0, with_state=False)
    b.node(1, -600, 0)
    b.node(2, 600, 0)
    b.way(100, [1, 2])
    b.node(20, -600, 0, public_transport="platform", name="West")
    b.node(21, 600, 0, public_transport="platform", name="East")
    b.relation(500, [("n", 20, "platform"), ("n", 21, "platform"), ("w", 100, "")], type="route", route="bus", ref="9")
    files = build_catalogue([scan_extract(b.write(tmp_path / "one.osm.pbf"))], snapshot=SNAP)
    assert [c["cc"] for c in files.countries] == ["AA"]
    assert json.loads(files.files[f"{SNAP}/lines/r500.json"])["countries"] == ["AA"]


def test_tile_helpers():
    # Linz main square (48.3059, 14.2862) lies in z14 tile 8842/5674 (standard XYZ formula).
    x, y = tile_xy(48_305_900, 14_286_200)
    assert (int(x), int(y)) == (8842, 5674)
    x, y = tile_xy(89_000_000, 180_000_000)  # clamped to the grid
    assert int(y) == 0 and int(x) == (1 << 14) - 1
    tiles = route_tiles([[(48_305_900, 14_286_200)]])
    assert len(tiles) == 9 and tiles[0] == (8842, 5674)
    codes = delta_code(tiles)
    assert codes[:2] == [8842, 5674] and delta_decode(codes) == tiles
    assert delta_code([]) == [] and delta_decode([]) == []
    # a long segment visits every tile in between
    long = route_tiles([[(48_300_000, 14_200_000), (48_300_000, 14_400_000)]])
    xs = {t[0] for t in long}
    assert xs == set(range(min(xs), max(xs) + 1))


def test_normalise_colour():
    assert normalise_colour("#abc") == "#AABBCC"
    assert normalise_colour(" #a1B2c3 ") == "#A1B2C3"
    assert normalise_colour("red") == ""
    assert normalise_colour("") == ""


def test_admin_level_parsing_ignores_bad_values(tmp_path):
    b = OsmBuilder()
    square(b, 9000, 9000, -5000, -5000, 5000, 5000)
    admin(b, 9000, 9000, 2, "Bad", **{"ISO3166-1": "xyz"})
    b.relation(9001, [("w", 9000, "outer")], type="boundary", boundary="administrative", admin_level="x")
    b.relation(9002, [("w", 9000, "outer"), ("w", 77, "outer")], type="boundary", boundary="administrative",
               admin_level="4", name="Open")  # way 77 missing -> not assembled
    b.relation(9003, [("w", 9000, "outer"), ("w", 78, "inner")], type="boundary", boundary="administrative",
               admin_level="6", name="Open inner")
    line_osm(b)
    scan = scan_extract(b.write(tmp_path / "a.osm.pbf"))
    assert set(scan["regions"]) == {"9000"} and scan["regions"]["9000"]["cc"] == ""
    assert cat.stop_path("n20", cat.union_scans([scan]), "ZZ").cc == "ZZ"


def test_unknown_country_lines_are_left_out_without_fallback(tmp_path):
    b = OsmBuilder()
    line_osm(b)
    files = build_catalogue([scan_extract(b.write(tmp_path / "u.osm.pbf"))], snapshot=SNAP)
    assert (files.line_count, files.skipped_unknown, files.countries) == (0, 1, [])


def test_mixed_snapshots_and_modes_are_refused(simple):
    s1 = scan_extract(simple)
    s2 = dict(s1, snapshot="20261101T000000Z")
    s1 = dict(s1, snapshot="20261201T000000Z")
    with pytest.raises(CatalogueError, match="different OSM snapshots"):
        build_catalogue([s1, s2])
    assert build_catalogue([s1, s2], snapshot=SNAP).line_count == 1
    with pytest.raises(CatalogueError, match="modes"):
        build_catalogue([s1, dict(s1, modes=["tram"])])


def test_union_is_order_independent(tmp_path):
    a, b = cross_border(tmp_path)
    sa, sb = scan_extract(a), scan_extract(b)
    assert build_catalogue([sa, sb], snapshot=SNAP).files == build_catalogue([sb, sa], snapshot=SNAP).files


def test_union_prefers_higher_relation_version(simple):
    s1 = scan_extract(simple)
    s2 = json.loads(json.dumps(s1))
    s2["routes"]["500"]["v"] += 1
    s2["routes"]["500"]["tags"]["name"] = "Newer"
    merged = cat.union_scans([s1, s2])
    assert merged["routes"]["500"]["tags"]["name"] == "Newer"
    assert cat.union_scans([s2, s1])["routes"]["500"]["tags"]["name"] == "Newer"


def test_corrupt_scan_files_raise_scan_error(tmp_path):
    p = tmp_path / "bad.zst"
    p.write_bytes(b"not zstd")
    with pytest.raises(ScanError):
        read_scan(str(p))
    p.write_bytes(zstandard.ZstdCompressor().compress(b"{not json"))
    with pytest.raises(ScanError):
        read_scan(str(p))
    write_scan({"format": "omniabus-catalogue-scan", "version": 2}, str(p))
    with pytest.raises(ScanError, match="lacks"):
        read_scan(str(p))
    assert main(["catalogue", "--scan", str(p), "--out", str(tmp_path / "o"), "--snapshot", SNAP]) == 2
    assert main(["catalogue", "--scan", str(p), "--out", str(tmp_path / "o"), "--country", "AUT"]) == 2


def test_gap_restarts_first_way_flip():
    # 1-2, gap, then a new chain whose first way (3-4) is stored reversed: 4-3 then 3-5
    chains, gaps, _ = chain_ways([100, 101, 102], ways_of([1, 2], [3, 4], [3, 5]))
    assert gaps == 1 and [n[0] // 10 for n in chains[1]] == [4, 3, 5]


def test_roundabout_exit_via_way_end():
    # entered at node 2, left at node 4 by a way stored reversed (9 -> 4)
    chains, gaps, _ = chain_ways([100, 101, 102], ways_of([1, 2], [5, 2, 3, 4, 5], [9, 4]))
    assert gaps == 0 and [n[0] // 10 for n in chains[0]] == [1, 2, 3, 4, 9]


def test_platform_pairing_rules():
    places = {
        "n1": {"name": "A", "lat": 0, "lon": 0},
        "n2": {"name": "A", "lat": 3000, "lon": 0},     # same name, ~330 m away -> paired
        "n3": {"name": "B", "lat": 10000, "lon": 0},
        "n4": {"name": "B", "lat": 60000, "lon": 0},    # same name but ~5.5 km away -> separate
        "n5": {"name": "C", "lat": 80000, "lon": 0},
        "n6": {"name": "", "lat": 80500, "lon": 0},     # unnamed, 55 m away -> paired
    }
    members = [["n", 1, "stop"], ["n", 2, "platform"], ["n", 3, "stop"], ["n", 3, "stop"],
               ["n", 4, "platform"], ["n", 5, "stop_entry_only"], ["n", 6, "platform_exit_only"]]
    stops, issues, missing = cat.pair_stops(members, places)
    assert [(s.key, s.platform) for s in stops] == [("n1", "n2"), ("n3", ""), ("n4", "n4"), ("n5", "n6")]
    assert issues == {"stop_without_platform"} and missing == 0


def test_region_majority_and_also_in(tmp_path):
    b = OsmBuilder()
    square(b, 9000, 9000, -5000, -5000, 5000, 5000)
    admin(b, 9000, 9000, 2, "Land", **{"ISO3166-1:alpha2": "AT"})
    square(b, 9010, 9001, -4000, -4000, 4000, 4000)
    admin(b, 9001, 9001, 4, "State")
    square(b, 9020, 9002, -3000, -3000, 100, 3000)    # west town: stop Alpha
    admin(b, 9002, 9002, 8, "West")
    square(b, 9030, 9003, 100, -3000, 3000, 3000)     # east town: stops Beta + Gamma
    admin(b, 9003, 9003, 8, "East")
    line_osm(b)
    files = build_catalogue([scan_extract(b.write(tmp_path / "r.osm.pbf"))], snapshot=SNAP)
    doc = json.loads(zstandard.ZstdDecompressor().decompress(files.files[files.countries[0]["file"]]))
    (line,) = doc["lines"]
    names = [r["name"] for r in doc["regions"]]
    assert doc["regions"][line["region"]]["name"] == "East"
    assert [names[i] for i in line["also_in"]] == ["West"]
    assert doc["regions"][line["region"]]["parent"] == names.index("State")


def test_region_falls_back_to_state(tmp_path):
    b = OsmBuilder()
    town(b, with_state=False)
    square(b, 9010, 9001, -4000, -4000, 4000, 4000)
    admin(b, 9001, 9001, 4, "Only State")
    line_osm(b)
    files = build_catalogue([scan_extract(b.write(tmp_path / "s.osm.pbf"))], snapshot=SNAP)
    doc = json.loads(zstandard.ZstdDecompressor().decompress(files.files[files.countries[0]["file"]]))
    assert doc["regions"][doc["lines"][0]["region"]]["name"] == "Only State"


def test_boundary_with_dangling_way_is_rejected(tmp_path):
    b = OsmBuilder()
    town(b, with_state=False)
    b.node(9500, 0, 0)
    b.node(9501, 10, 10)
    b.way(9500, [9500, 9501])
    b.relation(9800, [("w", 9000, "outer"), ("w", 9500, "outer")], type="boundary", boundary="administrative",
               admin_level="4", name="Broken")
    line_osm(b)
    scan = scan_extract(b.write(tmp_path / "d.osm.pbf"))
    assert "9800" not in scan["regions"] and "9000" in scan["regions"]
    assert scan["skipped_regions"] == [[9800, 4, "Broken"]]
    messages = []
    scan_extract(str(tmp_path / "d.osm.pbf"), progress=messages.append)
    assert any("1 admin boundaries are not closed" in m and "Broken (r9800, level 4)" in m for m in messages)


def test_lone_route_clustering_is_transitive():
    def v(rid, west):
        return cat.Variant(relation=rid, mode="bus", tags={}, stops=[], chains=[], length_m=0, tiles=[], issues=[],
                           bbox=(48_000_000, west, 48_001_000, west + 1000))
    # 0.025 deg lon ~ 1.9 km at 48 deg: A-B and B-C are near, A-C are not; any order gives one cluster
    for order in ([1, 2, 3], [3, 1, 2], [1, 3, 2]):
        vs = {1: v(1, 14_000_000), 2: v(2, 14_026_000), 3: v(3, 14_052_000)}
        assert cat._cluster([vs[i] for i in order]) == [[1, 2, 3]]
    assert sorted(cat._cluster([v(1, 14_000_000), v(2, 14_100_000)])) == [[1], [2]]
