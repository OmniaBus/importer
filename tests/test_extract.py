import osmium

from omniabus_importer.extract import extract_bbox
from conftest import _lonlat


def _ids(path):
    out = {"n": set(), "w": set(), "r": set()}
    for o in osmium.FileProcessor(path):
        out["n" if o.is_node() else "w" if o.is_way() else "r"].add(o.id)
    return out


def _bbox(x0, y0, x1, y1):
    (lo0, la0), (lo1, la1) = _lonlat(x0, y0), _lonlat(x1, y1)
    return (lo0, la0, lo1, la1)


def test_extract_keeps_what_touches_the_box_and_drops_the_rest(town, tmp_path):
    out = str(tmp_path / "cut.osm.pbf")
    counts = extract_bbox(town, out, _bbox(-400, -100, 400, 100))
    ids = _ids(out)
    assert ids["w"] == {100, 101, 103, 110}  # the far road 102 is gone
    assert {50, 51}.isdisjoint(ids["n"])
    assert counts == {"nodes": len(ids["n"]), "ways": 4, "relations": 1}


def test_extract_keeps_crossing_ways_complete(town, tmp_path):
    out = str(tmp_path / "cut.osm.pbf")
    # Box only covers node 3 (x=0) and the side road's end; way 103 reaches out to y=-200.
    extract_bbox(town, out, _bbox(-10, -10, 10, 10))
    ids = _ids(out)
    assert {100, 101, 103} <= ids["w"]
    assert {1, 2, 3, 4, 5, 10} <= ids["n"], "nodes of kept ways must be kept even outside the box"


def test_extract_relation_dropped_without_included_members(town, tmp_path):
    out = str(tmp_path / "cut.osm.pbf")
    counts = extract_bbox(town, out, _bbox(4900, 4900, 5300, 5100))
    assert _ids(out)["w"] == {102}
    assert counts["relations"] == 0


def test_extract_reports_progress_and_overwrites(town, tmp_path):
    out = str(tmp_path / "cut.osm.pbf")
    msgs = []
    extract_bbox(town, out, _bbox(-400, -100, 400, 100), progress=msgs.append)
    assert [m.split(":")[0] for m in msgs] == ["pass 1/3", "pass 2/3", "pass 3/3"]
    extract_bbox(town, out, _bbox(4900, 4900, 5300, 5100))  # second run must overwrite, not fail
    assert _ids(out)["w"] == {102}
