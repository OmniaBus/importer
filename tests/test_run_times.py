"""stop_m and run_s of the line catalogue (ADR 0020 §3)."""

import json
from pathlib import Path

import numpy as np
import pytest

from omniabus_importer import run_times as rt
from omniabus_importer.catalogue import Stop, build_catalogue, variant_times
from omniabus_importer.catalogue_scan import scan_extract
from conftest import OsmBuilder, _lonlat
from test_catalogue import SNAP, line_osm, town
from test_climb import decode_country

FIXTURE = Path(__file__).parent / "fixtures" / "run_times" / "line38.json"


def limits(*ways, forward=True, length=100.0):
    return rt.bus_limits(ways, [forward] * len(ways), [length] * len(ways)).tolist()


def test_limits_tagged_implied_and_capped():
    assert limits({"highway": "primary", "maxspeed": "70"}) == [70]
    assert limits({"highway": "primary", "maxspeed": "100"}) == [80]
    assert limits({"highway": "motorway", "maxspeed": "130"}, {"highway": "motorway"}) == [100, 100]
    assert limits({"highway": "tertiary", "maxspeed:type": "AT:urban"}, {"highway": "tertiary", "zone:traffic": "AT:rural"},
                  {"highway": "primary", "source:maxspeed": "sign"}) == [50, 80, 80]
    assert limits({"highway": "living_street"}, {"highway": "service", "maxspeed": "5"}) == [10, 10]


def test_limits_per_direction():
    way = {"highway": "primary", "maxspeed": "60", "maxspeed:forward": "30", "maxspeed:backward": "70"}
    assert limits(way) == [30] and limits(way, forward=False) == [70]


def test_untagged_through_road_is_town_only_in_a_short_piece():
    town_, bare, rural = {"highway": "primary", "maxspeed": "50"}, {"highway": "secondary"}, {"maxspeed": "100"}
    assert limits(town_, bare, bare, town_) == [50, 50, 50, 50]
    assert limits(town_, bare, bare, town_, length=600.0) == [50, 80, 80, 50], "between two villages"
    assert limits(town_, bare, rural) == [50, 80, 80]
    assert limits(town_, bare) == [50, 50] and limits(bare) == [80]
    assert limits({"highway": "residential"}, {}) == [50, 80]


def test_drive_seconds_is_the_trapezoid():
    s = np.arange(0.0, 1001.0, 5.0)
    v = 50 / 3.6
    t = rt.drive_seconds(np.full(len(s), v), s, np.array([0, len(s) - 1]))
    assert t[-1] == pytest.approx(1000 / v + v / 2 / rt.ACCEL + v / 2 / rt.BRAKE, abs=0.5)
    assert np.all(np.diff(t) > 0)


def scenario(*xy, tags=None, signals=None, stops=(0, -1), platform=None):
    """run_times of one way through the points `xy` (metres) with stops at some of them."""
    ll = [_lonlat(x, y) for x, y in xy]
    nodes = [[i + 1, round(la * 1e6), round(lo * 1e6)] for i, (lo, la) in enumerate(ll)]
    merged = {"ways": {"7": nodes}, "way_tags": {"7": tags or {"highway": "primary", "maxspeed": "50"}},
              "signals": signals or {}, "places": {f"n{n[0]}": {"name": "", "lat": n[1], "lon": n[2]} for n in nodes}}
    picked = [nodes[k] for k in stops]
    return variant_times([[[*n, 7, k] for k, n in enumerate(nodes)]], [Stop(f"n{n[0]}", "", n[1], n[2]) for n in picked], merged)


def test_dwell_counts_between_the_first_and_the_last_stop():
    line = [(x, 0) for x in range(0, 1001, 500)]
    two, three = scenario(*line), scenario(*line, stops=(0, 1, 2))
    assert two.stop_m == pytest.approx([0, 1000], abs=2) and three.stop_m == pytest.approx([0, 500, 1000], abs=2)
    leg = 500 / (50 / 3.6) + 50 / 3.6 / 2 / rt.ACCEL + 50 / 3.6 / 2 / rt.BRAKE
    assert two.run_s[0] == three.run_s[0] == 0
    assert three.run_s[1] == pytest.approx(leg + rt.DWELL_S, abs=2), "departure"
    assert three.run_s[2] == pytest.approx(2 * leg + rt.DWELL_S, abs=2), "arrival at the last stop: no dwell"


def test_lights_of_the_direction_count_once_per_junction():
    line = [(x, 0) for x in (0, 300, 330, 600, 1000)]
    plain = scenario(*line).run_s[-1]
    assert scenario(*line, signals={"2": "", "3": "forward"}).run_s[-1] == plain + rt.SIGNAL_S, "30 m apart: one junction"
    assert scenario(*line, signals={"2": "", "4": ""}).run_s[-1] == plain + 2 * rt.SIGNAL_S
    assert scenario(*line, signals={"2": "backward"}).run_s[-1] == plain
    assert scenario(*line[::-1], signals={"2": "forward"}).run_s[-1] == plain + rt.SIGNAL_S


def test_a_sharp_turn_is_driven_slowly():
    straight, corner = scenario((0, 0), (300, 0), (600, 0)), scenario((0, 0), (300, 0), (300, 300))
    assert 6 < corner.run_s[-1] - straight.run_s[-1] < 25
    bend = scenario(*[(300 * np.sin(a), 300 * np.cos(a)) for a in np.linspace(0, 1.5, 30)])
    even = scenario((0, 0), (450, 0))
    assert bend.run_s[-1] == pytest.approx(even.run_s[-1], abs=2), "300 m radius: no limit at 50 km/h"


def test_two_stops_at_one_place():
    t = scenario((0, 0), (300, 0), (300, 1), (600, 0), stops=(0, 1, 2, 3))
    assert t.stop_m == sorted(t.stop_m) and t.run_s == sorted(t.run_s)
    assert t.run_s[2] - t.run_s[1] >= rt.DWELL_S


def test_catalogue_writes_the_fields_only_where_they_are_known(tmp_path):
    b = OsmBuilder()
    town(b)
    line_osm(b)
    common = dict(type="route", route="bus", ref="8", network="Net", operator="Op")
    b.way(110, [1, 2])
    b.relation(510, [("n", 20, "stop"), ("n", 21, "stop"), ("w", 100, ""), ("w", 102, "")], name="gap", **common)
    b.relation(511, [("n", 21, "stop"), ("n", 20, "stop"), ("w", 100, ""), ("w", 101, "")], name="against", **common)
    b.relation(512, [("n", 20, "stop"), ("w", 100, "")], name="one stop", **common)
    b.node(40, 0, 900, name="Far")
    b.relation(513, [("n", 20, "stop"), ("n", 40, "stop"), ("w", 100, "")], name="far", **common)
    cat = build_catalogue([scan_extract(b.write(tmp_path / "t.osm.pbf"))], snapshot=SNAP)
    vs = {v["relation"]: v for line in decode_country(cat)["lines"] for v in line["variants"]}
    for rid in (500, 501):
        assert len(vs[rid]["stop_m"]) == len(vs[rid]["run_s"]) == len(vs[rid]["stops"]) == 3
        assert vs[rid]["run_s"][0] == 0 and abs(vs[rid]["stop_m"][-1] - vs[rid]["length_m"]) <= 1
    for rid in (510, 511, 512, 513):
        assert "stop_m" not in vs[rid] and "run_s" not in vs[rid], vs[rid]["name"]
    assert (cat.timed, cat.variant_count) == (2, 6)


def test_scan_reads_speed_tags_and_lights(tmp_path):
    b = OsmBuilder()
    for i in range(4):
        b.node(1 + i, 100 * i, 0, **({"highway": "traffic_signals", "traffic_signals:direction": "forward"} if i == 1 else
                                     {"highway": "traffic_signals", "traffic_signals:direction": "both"} if i == 2 else {}))
    b.node(9, 0, 50, highway="traffic_signals")  # on no route way
    b.way(1, [1, 2, 3], highway="primary", maxspeed="50", name="Main Street")
    b.way(2, [3, 4])
    b.relation(1, [("w", 1, ""), ("w", 2, "")], type="route", route="bus")
    scan = scan_extract(b.write(tmp_path / "s.osm.pbf"))
    assert scan["way_tags"] == {"1": {"highway": "primary", "maxspeed": "50"}}
    assert scan["signals"] == {"2": "forward", "3": ""}


def test_golden_line_38():
    """Both directions of line 38 from the OSM data of 2026-12-01 (tools/run_times_golden.py)."""
    fix = json.loads(FIXTURE.read_text(encoding="utf-8"))
    merged = {**fix["scan"], "masters": {}, "regions": {}, "place_regions": {}}
    from omniabus_importer.catalogue import build_variant
    assert [v["relation"] for v in fix["variants"]] == [32260, 1148636]
    for want in fix["variants"]:
        rid = want["relation"]
        v = build_variant(rid, merged["routes"][str(rid)], merged)
        assert [[s.name, s.osm_id, m, r] for s, m, r in zip(v.stops, v.times.stop_m, v.times.run_s)] == want["stops"]
        assert len(v.stops) == 12
        assert 12 * 60 < v.times.run_s[-1] < 17 * 60, "about 14 minutes, 19 km/h"
