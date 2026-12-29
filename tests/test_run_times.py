"""stop_m and run_s of the line catalogue (ADR 0020 §3)."""

import json
from pathlib import Path

import numpy as np
import pytest

from omniabus_importer import run_times as rt
from omniabus_importer.catalogue import Stop, build_catalogue, chain_nodes, variant_times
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
    home, lane = {"highway": "residential"}, {"highway": "unclassified"}
    assert limits(home, bare, home) == [50, 50, 50], "untagged residential streets are a town too"
    assert limits(home, bare, home, length=600.0) == [50, 50, 50], "only the untagged piece itself counts"
    assert limits(lane, bare, lane) == [50, 80, 50] and limits(home, bare, rural) == [50, 80, 80]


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


def by_ways(ways, order, stops, tags=None, signals=None, xy=None):
    """run_times over several ways {id: node ids} listed in `order`; nodes lie 100 m apart by id unless `xy`."""
    def node(n):
        lo, la = _lonlat(*(xy[n] if xy else (100 * n, 0)))
        return [n, round(la * 1e6), round(lo * 1e6)]
    seqs = {str(w): [node(n) for n in ns] for w, ns in ways.items()}
    chains, gaps, _m = chain_nodes(order, {str(w): [(*n, w, k) for k, n in enumerate(seqs[str(w)])] for w in ways})
    assert gaps == 0 and len(chains) == 1
    places = {f"n{n[0]}": {"name": "", "lat": n[1], "lon": n[2]} for s in seqs.values() for n in s}
    merged = {"ways": seqs, "way_tags": {str(w): t for w, t in (tags or {}).items()}, "signals": signals or {},
              "places": places}
    return variant_times(chains, [Stop(f"n{n}", "", places[f"n{n}"]["lat"], places[f"n{n}"]["lon"]) for n in stops],
                         merged)


FIFTY, THIRTY = {"highway": "primary", "maxspeed": "50"}, {"highway": "primary", "maxspeed": "30"}
ONE_SIDED = {"highway": "primary", "maxspeed:forward": "30", "maxspeed:backward": "50"}


@pytest.mark.parametrize("second, slow", [([3, 4, 5, 6], True), ([6, 5, 4, 3], False), ([3, 6], True), ([6, 3], False)])
def test_limits_follow_the_direction_a_way_is_driven_in(second, slow):
    """Way 2 is stored along or against the route, also with only two nodes."""
    ways = {1: [0, 1, 2, 3], 2: second, 3: [6, 7]}
    got = by_ways(ways, [1, 2, 3], [0, 7], {1: FIFTY, 2: ONE_SIDED, 3: FIFTY})
    plain = by_ways(ways, [1, 2, 3], [0, 7], {1: FIFTY, 2: THIRTY if slow else FIFTY, 3: FIFTY})
    assert got == plain
    back = by_ways(ways, [3, 2, 1], [7, 0], {1: FIFTY, 2: ONE_SIDED, 3: FIFTY})
    assert (back.run_s[-1] > got.run_s[-1]) is not slow, "the way back has the other limit"


def test_each_way_keeps_its_own_limit():
    """Only the 200 m of way 2 are slow: a limit put on the wrong way would change the time."""
    ways = {1: [0, 1, 2, 3], 2: [3, 4, 5], 3: [5, 6, 7, 8, 9]}
    t = by_ways(ways, [1, 2, 3], [0, 9], {1: FIFTY, 2: THIRTY, 3: FIFTY}).run_s[-1]
    v, w = 50 / 3.6, 30 / 3.6
    ramps = v / 2 / rt.ACCEL + v / 2 / rt.BRAKE + (v - w) ** 2 / (2 * v) * (1 / rt.ACCEL + 1 / rt.BRAKE)
    assert t == pytest.approx(700 / v + 200 / w + ramps, abs=2)


def test_out_and_back_on_one_way_uses_both_directions():
    ways = {1: [0, 1, 2, 3, 4, 5]}
    t = by_ways({**ways, 2: [5, 4, 3, 2, 1, 0]}, [1, 2], [0, 5, 0], {1: ONE_SIDED, 2: ONE_SIDED})
    both = by_ways({**ways, 2: [0, 1, 2, 3, 4, 5]}, [1, 2], [0, 5, 0], {1: ONE_SIDED, 2: ONE_SIDED})
    out, back = both.run_s[1] - rt.DWELL_S, both.run_s[2] - both.run_s[1]
    assert out > back + 10 and t.run_s[2] - t.run_s[1] == pytest.approx(out, abs=1)


def test_a_roundabout_is_driven_forward_from_any_node():
    ring = {k: (500 + 40 * np.cos(a), 40 * np.sin(a)) for k, a in zip(range(10, 18), np.arange(8) * np.pi / 4)}
    xy = {0: (0, 0), 1: (900, 0), **ring}
    ways = {1: [0, 14], 2: [*range(10, 18), 10], 3: [10, 1]}  # in at the west (14), out at the east (10)
    for start in (10, 13, 16):  # wherever the closed way starts, also where the route wraps around its end
        k = start - 10
        ways[2] = [10 + (k + i) % 8 for i in range(8)] + [start]
        slow = {"highway": "primary", "maxspeed:forward": "10", "maxspeed:backward": "50"}
        t = by_ways(ways, [1, 2, 3], [0, 1], {1: FIFTY, 2: slow, 3: FIFTY}, xy=xy)
        assert t == by_ways(ways, [1, 2, 3], [0, 1], {1: FIFTY, 2: {**FIFTY, "maxspeed": "10"}, 3: FIFTY}, xy=xy)


def test_a_light_where_two_ways_join_counts_for_either():
    """Way 1 runs along the route, way 2 against it: the light at their join may be tagged for either."""
    ways, tags = {1: [0, 1, 2, 3], 2: [7, 6, 5, 4, 3]}, {1: FIFTY, 2: FIFTY}
    plain = by_ways(ways, [1, 2], [0, 7], tags).run_s[-1]
    for node, direction, counts in (("3", "forward", 1), ("3", "backward", 1), ("2", "forward", 1), ("2", "backward", 0),
                                    ("5", "forward", 0), ("5", "backward", 1)):
        got = by_ways(ways, [1, 2], [0, 7], tags, {node: direction}).run_s[-1]
        assert got == plain + counts * rt.SIGNAL_S, (node, direction)


def test_a_light_counts_on_the_leg_it_is_on():
    ways, tags = {1: list(range(10))}, {1: FIFTY}
    plain = by_ways(ways, [1], [1, 5, 8], tags).run_s
    assert by_ways(ways, [1], [1, 5, 8], tags, {"0": ""}).run_s == plain, "before the first stop"
    assert by_ways(ways, [1], [1, 5, 8], tags, {"3": ""}).run_s == [0, plain[1] + 15, plain[2] + 15]
    assert by_ways(ways, [1], [1, 5, 8], tags, {"7": ""}).run_s == [0, plain[1], plain[2] + 15]
    assert by_ways(ways, [1], [1, 5, 8], tags, {"9": ""}).run_s == plain, "after the last stop"


def test_platforms_pick_the_pass_in_the_catalogue(tmp_path):
    """A street driven out and back: the platform beside the way back puts the stop there."""
    b = OsmBuilder()
    town(b)
    for i in range(6):
        b.node(1 + i, 200 * i, 0)
    b.way(1, [1, 2, 3, 4, 5, 6], highway="primary")
    b.way(2, [6, 5, 4, 3, 2, 1], highway="primary")
    b.node(50, 200, 6, name="North")  # right of the way back
    b.node(51, 200, -6, name="South")
    ways = [("w", 1, ""), ("w", 2, "")]
    common = dict(type="route", route="bus", network="N", operator="O")
    b.relation(1, [("n", 2, "stop"), ("n", 50, "platform"), ("n", 1, "stop"), *ways], ref="1", **common)
    b.relation(2, [("n", 2, "stop"), ("n", 51, "platform"), ("n", 1, "stop"), *ways], ref="2", **common)
    b.relation(3, [("n", 50, "platform"), ("n", 1, "stop"), *ways], ref="3", **common)
    b.relation(4, [("n", 51, "platform"), ("n", 1, "stop"), *ways], ref="4", **common)
    doc = decode_country(build_catalogue([scan_extract(b.write(tmp_path / "p.osm.pbf"))], snapshot=SNAP))
    first = {v["relation"]: v["stop_m"][0] for line in doc["lines"] for v in line["variants"]}
    assert first == {1: pytest.approx(1800, abs=5), 2: pytest.approx(200, abs=2),
                     3: pytest.approx(1800, abs=5), 4: pytest.approx(200, abs=2)}


def test_speed_tags_and_lights_of_every_scan_are_used(tmp_path):
    """A line cut in two by its extracts: the second one's tags and lights count like the first one's."""
    def scan(name, half):
        b = OsmBuilder()
        town(b)
        for i in range(7):
            if half is None or i in half:
                b.node(1 + i, 200 * i, 0, **({"highway": "traffic_signals"} if i == 5 else {}))
        if half is None or 0 in half:
            b.way(1, [1, 2, 3, 4], highway="primary", maxspeed="50")
        if half is None or 6 in half:
            b.way(2, [4, 5, 6, 7], highway="primary", maxspeed="30")
        b.relation(1, [("n", 1, "stop"), ("n", 7, "stop"), ("w", 1, ""), ("w", 2, "")], type="route", route="bus")
        return scan_extract(b.write(tmp_path / f"{name}.osm.pbf"))

    def times(*scans):
        doc = decode_country(build_catalogue(list(scans), snapshot=SNAP))
        return doc["lines"][0]["variants"][0]["run_s"]

    whole, west, east = scan("whole", None), scan("west", range(4)), scan("east", range(3, 7))
    assert times(west, east) == times(east, west) == times(whole)
    assert times(west, {**east, "way_tags": {}}) != times(whole) != times(west, {**east, "signals": {}})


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
