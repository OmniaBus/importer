"""Placed objects (ADR 0014, contract "objects"): encoding, traffic lights, signs, stops and furniture
on synthetic layouts (working frame: x east, z south, metres)."""

import math
import struct

import numpy as np
import pytest

from omniabus_importer import objects
from omniabus_importer.furniture import OsmFurniture, StopElement, merge_stops, place_furniture
from omniabus_importer.junctions import build_junctions, is_vehicle_signal, signal_direction
from omniabus_importer.objects import I64, Link, Placed, decode, encode, heading_of
from omniabus_importer.road_profile import maxspeed
from omniabus_importer.roadside import POLE_INSET
from omniabus_importer.signals import place_signals, program
from omniabus_importer.signs import parse_signs, place_signs
from omniabus_importer.styles import pole_class, region_keys
from test_junctions import line


def facing(h: float) -> np.ndarray:
    """The x, z direction an object with heading `h` faces."""
    return np.array([-math.sin(h), -math.cos(h)])


# --- encoding ---------------------------------------------------------------------------------

def test_encode_decode_roundtrip():
    recs = [
        ("bus_stop.pole", np.array([1.234, 2.0, -3.456]), math.pi, 1.0,
         {"name": "Jäger im Tal", "timetable": 1, "stop": I64(13_000_000_001)}),
        ("traffic_light.vehicle.3aspect", np.array([-10.0, 0.5, 7.25]), -0.5, 1.0,
         {"signal_group": "c1.g1", "arm_length": 4.5, "mounting": "mast_arm"}),
        ("bollard", np.array([0.0, 0.0, 0.0]), 0.0, 1.0, {}),
        ("bench", np.array([5.0, 0.0, 5.0]), 3 * math.pi, 1.5, {"length": 1.8, "link": Link(0)}),
    ]
    ctrl = [{"id": "c1", "kind": "junction", "position": [0, 0, 0], "groups": {"g1": {"kind": "vehicle", "heading": 0.1}}}]
    raw = encode(recs, ctrl)
    assert raw[:4] == b"OBOB"
    version, n, s, sb, pb, cb, reserved = struct.unpack_from("<7I", raw, 4)
    assert (version, n, reserved) == (1, 4, 0)
    assert len(raw) == 32 + sb + n * (2 + 12 + 2 + 2 + 4) + pb + cb
    out, ctrl2 = decode(raw)
    assert ctrl2 == ctrl
    assert [r["class"] for r in out] == [r[0] for r in recs]
    assert np.allclose(out[0]["pos"], [1.23, 2.0, -3.46], atol=0.006)
    assert out[0]["heading"] == pytest.approx(math.pi, abs=1e-4)  # pi stays pi: range (-pi, pi]
    assert out[3]["heading"] == pytest.approx(math.pi, abs=1e-4)
    assert out[3]["scale"] == 1.5
    assert out[0]["params"] == {"name": "Jäger im Tal", "timetable": 1, "stop": I64(13_000_000_001)}
    assert out[1]["params"]["arm_length"] == pytest.approx(4.5)
    assert out[2]["params"] == {}
    assert out[3]["params"]["link"] == Link(0)


def test_identical_params_are_stored_once():
    recs = [("bollard", np.zeros(3), 0.0, 1.0, {"x": 1}) for _ in range(50)]
    raw = encode(recs, [])
    _, _, _, _, pb, _, _ = struct.unpack_from("<7I", raw, 4)
    assert pb == 1 + 2 + 1 + 4
    assert all(r["params"] == {"x": 1} for r in decode(raw)[0])


def test_placed_rejects_unknown_classes_and_params():
    with pytest.raises(ValueError):
        Placed("lamp.magic", 0, 0, 0)
    with pytest.raises(ValueError):
        Placed("bench", 0, 0, 0, params={"colour": "red"})


def test_heading_convention():
    assert heading_of((0.0, -1.0)) == pytest.approx(0.0)  # faces north (-z)
    assert heading_of((-1.0, 0.0)) == pytest.approx(math.pi / 2)  # west: counter-clockwise from above
    assert np.allclose(facing(heading_of((0.6, 0.8))), (0.6, 0.8))


# --- parsing ----------------------------------------------------------------------------------

def test_parse_austrian_signs():
    assert parse_signs("AT:52.1,54[Ausgenommen Anrainerverkehr]") == \
        ([("sign.prohibition.closed", "AT:52.1", None)], "Ausgenommen Anrainerverkehr")
    assert parse_signs("AT:52.10a[30]") == ([("sign.prohibition.speed_limit", "AT:52.10a", 30)], "")
    assert parse_signs("maxspeed", maxspeed="50") == ([("sign.prohibition.speed_limit", "AT:52.10a", 50)], "")
    assert parse_signs("maxspeed") == ([], "")  # a speed sign without a number is not drawn
    assert parse_signs("city_limit") == ([("sign.info.city_limit", "AT:53.17a", None)], "")
    assert parse_signs("AT:52.23;52.24")[0] == [("sign.priority.give_way", "AT:52.23", None),
                                                ("sign.priority.stop", "AT:52.24", None)]
    assert parse_signs("DE:253,1040-30[22:00-05:00]") == ([], "")  # other countries are skipped
    assert parse_signs("AT:WVO_F.1") == ([], "")  # unknown codes too
    assert parse_signs(None, highway="give_way") == ([("sign.priority.give_way", "AT:52.23", None)], "")
    assert parse_signs("AT:50.12")[0] == [("sign.warning.generic", "AT:50.12", None)]


def test_maxspeed_values():
    assert maxspeed("50") == 50.0
    assert maxspeed("30 mph") == 48.0
    assert maxspeed("AT:urban") == 50.0
    assert maxspeed("walk") is None and maxspeed("") is None and maxspeed("999") is None


def test_region_keys_and_pole_style():
    assert region_keys(14.29, 48.30) == ["at", "at.ooe", "at.ooe.linz"]
    assert region_keys(16.37, 48.21) == ["at"]  # Vienna
    assert region_keys(2.35, 48.85) == []
    linz = ["at", "at.ooe", "at.ooe.linz"]
    assert pole_class(linz, {}) == "bus_stop.pole.linz_ag"
    assert pole_class(linz, {"operator": "Linz AG Linien"}) == "bus_stop.pole.linz_ag"
    assert pole_class(linz, {"network": "OÖVV"}) == "bus_stop.pole"
    assert pole_class(["at", "at.ooe"], {"operator": "Linz AG"}) == "bus_stop.pole"


# --- traffic lights ---------------------------------------------------------------------------

def crossroads(highway="secondary", signal_at_centre=True, crossing_on_east=False):
    """Two two-way roads crossing at node 1 (centre at the origin)."""
    lines = [line([10, 1, 11], [[-60, 0], [0, 0], [60, 0]], highway),  # west -> east
             line([20, 1, 21], [[0, -60], [0, 0], [0, 60]], highway)]  # north -> south
    if crossing_on_east:  # a signalised crossing 20 m east
        lines[0] = line([10, 1, 12, 11], [[-60, 0], [0, 0], [20, 0], [60, 0]], highway)
    signals = {1} if signal_at_centre else set()
    return lines, build_junctions(lines, set(), signals), signals


def test_junction_gets_one_controller_with_a_head_per_approach():
    lines, layout, signals = crossroads(crossing_on_east=True)
    placed, ctrls = place_signals(lines, layout, signals, {12})
    assert len(ctrls) == 1
    c = ctrls[0]
    assert c.kind == "junction" and (c.x, c.z) == (0.0, 0.0)
    assert sorted(c.groups) == ["g1", "g2", "g3", "g4", "p1"]
    veh = [p for p in placed if p.cls == "traffic_light.vehicle.3aspect"]
    ped = [p for p in placed if p.cls == "traffic_light.pedestrian"]
    assert len(veh) == 4 and len(ped) == 2
    for h in veh:
        pos = np.array([h.x, h.z])
        f = facing(h.heading)
        # The head faces away from the junction (towards the approaching traffic) ...
        outward = np.array([np.sign(pos[0]), 0.0]) if abs(pos[0]) > abs(pos[1]) else np.array([0.0, np.sign(pos[1])])
        assert f @ outward > 0.99
        # ... and stands on the kerb to the right of the inbound traffic (travel = -f).
        travel = -f
        right = np.array([-travel[1], travel[0]])
        lateral = pos @ right
        assert lateral == pytest.approx(lines[0].prof.width / 2 + POLE_INSET, abs=0.05)
        assert h.own == (0.0, 0.0)  # owned with the controller
        gid = h.params["signal_group"].group
        assert c.groups[gid][0] == "vehicle"
        assert np.allclose(facing(c.groups[gid][1]), travel, atol=1e-6)  # group heading = travel
    # Pedestrian heads at the crossing, one on each side, facing across.
    xs = sorted(round(p.x, 1) for p in ped)
    assert xs == [20.0, 20.0]
    assert sorted(p.z for p in ped) == pytest.approx([-(lines[0].prof.width / 2 + POLE_INSET), lines[0].prof.width / 2 + POLE_INSET])
    for p in ped:
        assert facing(p.heading) @ np.array([0.0, -np.sign(p.z)]) > 0.99
    # The program: two axes, the pedestrians walk with the north-south traffic.
    prog = c.programs[0]
    greens = [ph["green"] for ph in prog["phases"] if ph["green"]]
    assert len(greens) == 2
    ew = [g for g in greens if "p1" in g][0]
    assert all(abs(math.sin(c.groups[g][1])) < 0.1 for g in ew if g.startswith("g"))  # north/south bound
    assert prog["cycle_s"] == pytest.approx(90.0)


def test_signal_on_the_approach_moves_the_head_to_it():
    lines = [line([10, 5, 1, 11], [[-60, 0], [-25, 0], [0, 0], [60, 0]], "secondary"),
             line([20, 1, 21], [[0, -60], [0, 0], [0, 60]], "secondary")]
    layout = build_junctions(lines, set(), {5})
    placed, ctrls = place_signals(lines, layout, {5}, set())
    assert len(ctrls) == 1
    west = [p for p in placed if p.x < -5]
    assert len(west) == 1 and west[0].x == pytest.approx(-25.0, abs=0.01)


def approach_mapped(direction=None):
    """A crossroads with the lights mapped on the approaches: one on the west arm, 25 m out."""
    lines = [line([10, 5, 1, 11], [[-60, 0], [-25, 0], [0, 0], [60, 0]], "secondary"),
             line([20, 1, 21], [[0, -60], [0, 0], [0, 60]], "secondary")]
    dirs = {5: direction} if direction else {}
    return lines, build_junctions(lines, set(), {5}, dirs), dirs


def test_only_approaches_with_a_mapped_light_get_a_head():
    # Lights mapped on the west approach only: no phantom heads on the three other arms.
    lines, layout, dirs = approach_mapped()
    placed, ctrls = place_signals(lines, layout, {5}, set(), dirs)
    veh = [p for p in placed if p.cls == "traffic_light.vehicle.3aspect"]
    assert len(ctrls) == 1 and ctrls[0].kind == "junction" and sorted(ctrls[0].groups) == ["g1"]
    assert len(veh) == 1 and veh[0].x == pytest.approx(-25.0, abs=0.01)
    assert facing(veh[0].heading) @ np.array([-1.0, 0.0]) > 0.99  # faces the eastbound traffic


def test_a_light_for_the_outbound_traffic_does_not_signalise_the_junction():
    # "forward" = eastbound along the west way = towards the junction: the junction's light.
    lines, layout, dirs = approach_mapped("forward")
    assert layout.junctions[0].signals
    _, ctrls = place_signals(lines, layout, {5}, set(), dirs)
    assert [c.kind for c in ctrls] == ["junction"]
    # "backward" = westbound, away from the junction: a light of its own for that traffic only.
    lines, layout, dirs = approach_mapped("backward")
    assert not layout.junctions[0].signals
    placed, ctrls = place_signals(lines, layout, {5}, set(), dirs)
    assert [c.kind for c in ctrls] == ["crossing"] and sorted(ctrls[0].groups) == ["g1"]
    veh, = [p for p in placed if p.cls == "traffic_light.vehicle.3aspect"]
    assert veh.x == pytest.approx(-25.0) and veh.z < 0  # at the light, right of the westbound traffic
    assert facing(veh.heading) @ np.array([1.0, 0.0]) > 0.99  # facing it


def test_a_light_on_the_next_way_past_a_join_is_the_approach_light():
    # The west arm is a 6 m stub; its light sits 20 m out on the way that continues it.
    lines = [line([10, 5, 9], [[-60, 0], [-20, 0], [-6, 0]], "secondary"),
             line([9, 1, 11], [[-6, 0], [0, 0], [60, 0]], "secondary"),
             line([20, 1, 21], [[0, -60], [0, 0], [0, 60]], "secondary")]
    dirs = {5: "forward"}
    layout = build_junctions(lines, set(), {5}, dirs)
    placed, ctrls = place_signals(lines, layout, {5}, set(), dirs)
    assert [c.kind for c in ctrls] == ["junction"] and sorted(ctrls[0].groups) == ["g1"]
    veh, = [p for p in placed if p.cls == "traffic_light.vehicle.3aspect"]
    assert veh.x == pytest.approx(-20.0, abs=0.01) and facing(veh.heading) @ np.array([-1.0, 0.0]) > 0.99


def test_a_signalised_crossing_past_a_join_keeps_its_pedestrian_heads():
    # As above, but the light 20 m out also signalises a pedestrian crossing: the junction takes
    # it over with its pedestrian group, the heads on the way it is mapped on.
    lines = [line([10, 5, 9], [[-60, 0], [-20, 0], [-6, 0]], "secondary"),
             line([9, 1, 11], [[-6, 0], [0, 0], [60, 0]], "secondary"),
             line([20, 1, 21], [[0, -60], [0, 0], [0, 60]], "secondary")]
    layout = build_junctions(lines, set(), {5}, {})
    placed, ctrls = place_signals(lines, layout, {5}, {5}, {})
    assert [c.kind for c in ctrls] == ["junction"] and "p1" in ctrls[0].groups
    peds = [p for p in placed if p.cls == "traffic_light.pedestrian"]
    assert len(peds) == 2 and all(p.x == pytest.approx(-20.0, abs=0.01) for p in peds)


def test_a_light_absorbed_beyond_signal_reach_still_gets_its_head():
    # Wide roads set the stop line back. The east light (20 m out) signalises the junction; the
    # west light lies just past SIGNAL_REACH from the junction node, but within setback +
    # SIGNAL_REACH, where the junction absorbs it: its arm gets a head too.
    from omniabus_importer.junctions import SIGNAL_REACH
    out = SIGNAL_REACH + 3.0
    lines = [line([10, 5, 1, 6, 11], [[-90, 0], [-out, 0], [0, 0], [20, 0], [90, 0]], "primary", lanes="4"),
             line([20, 1, 21], [[0, -90], [0, 0], [0, 90]], "primary", lanes="4")]
    dirs = {5: "forward", 6: "backward"}  # both towards the junction
    layout = build_junctions(lines, set(), {5, 6}, dirs)
    west = next(a for a in layout.junctions[0].arms if a.line == 0 and not a.forward)
    assert west.signal is None and west.setback > 3.0
    placed, ctrls = place_signals(lines, layout, {5, 6}, set(), dirs)
    assert [c.kind for c in ctrls] == ["junction"] and sorted(ctrls[0].groups) == ["g1", "g2"]
    assert len([p for p in placed if p.cls == "traffic_light.vehicle.3aspect"]) == 2


def test_a_signalised_junction_absorbs_lights_for_its_outbound_traffic():
    # West arm: the junction's own light (eastbound) at 25 m; a westbound light 15 m out is a
    # far-side head or mistagged, not a pre-signal of its own.
    lines = [line([10, 5, 6, 1, 11], [[-60, 0], [-25, 0], [-15, 0], [0, 0], [60, 0]], "secondary"),
             line([20, 1, 21], [[0, -60], [0, 0], [0, 60]], "secondary")]
    dirs = {5: "forward", 6: "backward"}
    layout = build_junctions(lines, set(), {5, 6}, dirs)
    placed, ctrls = place_signals(lines, layout, {5, 6}, set(), dirs)
    assert [c.kind for c in ctrls] == ["junction"]
    assert len([p for p in placed if p.cls == "traffic_light.vehicle.3aspect"]) == 1


def test_signals_for_no_general_traffic_are_not_traffic_lights():
    assert is_vehicle_signal({"highway": "traffic_signals"})
    assert is_vehicle_signal({"highway": "traffic_signals", "traffic_signals": "signal"})
    for kind in ("emergency", "blinker", "tram_priority", "level_crossing"):
        assert not is_vehicle_signal({"highway": "traffic_signals", "traffic_signals": kind})
    assert not is_vehicle_signal({"highway": "crossing", "crossing": "traffic_signals"})
    assert signal_direction({"traffic_signals:direction": "backward"}) == "backward"
    assert signal_direction({"direction": "forward"}) == "forward"
    assert signal_direction({"traffic_signals:direction": "both"}) is None


def test_one_way_exit_gets_no_head_and_wide_approaches_a_mast_arm():
    lines = [line([10, 1], [[-60, 0], [0, 0]], "primary", lanes="3", oneway="yes"),  # into the junction
             line([1, 11], [[0, 0], [60, 0]], "primary", lanes="3", oneway="yes"),  # out of it
             line([20, 1, 21], [[0, -60], [0, 0], [0, 60]], "residential")]
    layout = build_junctions(lines, set(), {1})
    placed, _ = place_signals(lines, layout, {1}, set())
    veh = [p for p in placed if p.cls == "traffic_light.vehicle.3aspect"]
    assert len(veh) == 3  # west, north, south; nothing for the one-way exit to the east
    west = min(veh, key=lambda p: p.x)
    assert west.params["mounting"] == "mast_arm" and west.params["arm_length"] > 5
    # The arm reaches over the lanes: object-local +x (cos h, -sin h) points to the road centre.
    arm = np.array([math.cos(west.heading), -math.sin(west.heading)])
    assert arm @ (np.array([west.x, 0.0]) - np.array([west.x, west.z])) > 0
    assert all(p.params["mounting"] == "pole" for p in veh if p is not west)


def test_mid_block_crossing_controller():
    lines = [line([10, 7, 11], [[-80, 0], [0, 0], [80, 0]], "tertiary")]
    layout = build_junctions(lines, set(), set())
    placed, ctrls = place_signals(lines, layout, set(), {7})
    assert [c.kind for c in ctrls] == ["crossing"]
    assert sorted(ctrls[0].groups) == ["g1", "g2", "p1"]
    veh = sorted((p for p in placed if p.cls == "traffic_light.vehicle.3aspect"), key=lambda p: p.x)
    assert len(veh) == 2 and veh[0].x < -2 and veh[1].x > 2  # before the crossing in each direction
    assert facing(veh[0].heading) @ np.array([-1.0, 0.0]) > 0.99  # eastbound traffic sees the western head
    assert len([p for p in placed if p.cls == "traffic_light.pedestrian"]) == 2
    greens = [ph["green"] for ph in ctrls[0].programs[0]["phases"] if ph["green"]]
    assert greens == [["g1", "g2"], ["p1"]]


def test_directional_signal_serves_one_direction():
    lines = [line([10, 7, 11], [[-80, 0], [0, 0], [80, 0]], "tertiary")]
    layout = build_junctions(lines, set(), {7})
    _, ctrls = place_signals(lines, layout, {7}, set(), {7: "forward"})
    assert sorted(ctrls[0].groups) == ["g1"]


def test_program_clusters_by_axis():
    groups = {"g1": ("vehicle", 0.0), "g2": ("vehicle", math.pi), "g3": ("vehicle", math.pi / 2),
              "p1": ("pedestrian", 0.0)}
    phases = [p["green"] for p in program(groups, 90.0)[0]["phases"]]
    assert phases == [["g1", "g2"], [], ["g3", "p1"], []]


# --- signs ------------------------------------------------------------------------------------

def test_give_way_at_the_minor_arm_of_a_priority_road():
    lines = [line([10, 1, 11], [[-80, 0], [0, 0], [80, 0]], "primary", name="Hauptstraße"),
             line([20, 1], [[0, -60], [0, 0]], "residential")]
    layout = build_junctions(lines, set(), set())
    signs = place_signs(lines, layout, ["Hauptstraße", "Nebengasse"], [])
    gw = [s for s in signs if s.cls == "sign.priority.give_way"]
    assert len(gw) == 1 and gw[0].params["generated"] == 1
    # On the side street (north), on the right of southbound traffic (= west, -x), facing north.
    assert gw[0].z < -5 and gw[0].x < 0
    assert facing(gw[0].heading) @ np.array([0.0, -1.0]) > 0.99
    names = sorted(s.params["name"] for s in signs if s.cls == "sign.info.street_name")
    assert names == ["Hauptstraße", "Nebengasse"]


def test_mapped_give_way_replaces_the_generated_one():
    lines = [line([10, 1, 11], [[-80, 0], [0, 0], [80, 0]], "primary"),
             line([20, 3, 1], [[0, -60], [0, -12], [0, 0]], "residential")]
    layout = build_junctions(lines, set(), set())
    signs = place_signs(lines, layout, ["", ""], [(3, np.array([0.0, -12.0]), {"highway": "give_way"})])
    gw = [s for s in signs if s.cls == "sign.priority.give_way"]
    assert len(gw) == 1 and "generated" not in gw[0].params
    assert facing(gw[0].heading) @ np.array([0.0, -1.0]) > 0.99  # towards the junction: faces north


def test_speed_signs_where_the_limit_changes():
    lines = [line([10, 1], [[-100, 0], [0, 0]], "secondary", maxspeed="50"),
             line([1, 11], [[0, 0], [100, 0]], "secondary", maxspeed="70")]
    layout = build_junctions(lines, set(), set())
    signs = [s for s in place_signs(lines, layout, ["", ""], []) if s.cls == "sign.prohibition.speed_limit"]
    by_value = {s.params["value"]: s for s in signs}
    assert sorted(by_value) == [50, 70]
    s70 = by_value[70]  # eastbound into the 70 road, on its right (south, +z), facing west
    assert s70.x == pytest.approx(10.0) and s70.z > 0 and facing(s70.heading) @ np.array([-1.0, 0.0]) > 0.99
    s50 = by_value[50]
    assert s50.x == pytest.approx(-10.0) and s50.z < 0


def test_one_way_street_signs():
    lines = [line([10, 1, 11], [[-80, 0], [0, 0], [80, 0]], "secondary"),
             line([1, 30], [[0, 0], [0, -60]], "residential", oneway="yes"),  # away from the junction
             line([40, 2], [[100, -60], [100, 0]], "residential", oneway="yes")]
    lines[0] = line([10, 1, 2, 11], [[-80, 0], [0, 0], [100, 0], [180, 0]], "secondary")
    layout = build_junctions(lines, set(), set())
    signs = place_signs(lines, layout, ["", "", ""], [])
    assert len([s for s in signs if s.cls == "sign.info.one_way"]) == 1
    entry = [s for s in signs if s.cls == "sign.info.one_way"][0]
    assert abs(entry.x) < 3 and entry.z < 0  # at the entry of line 1
    no_entry = [s for s in signs if s.cls == "sign.prohibition.no_entry"]
    assert len(no_entry) == 1 and abs(no_entry[0].x - 100) < 3  # at the exit of line 2, facing traffic from the junction
    assert facing(no_entry[0].heading) @ np.array([0.0, 1.0]) > 0.99


def test_mapped_signs_beside_the_road_and_city_limits():
    lines = [line([10, 5, 11], [[-80, 0], [0, 0], [80, 0]], "secondary")]
    layout = build_junctions(lines, set(), set())
    nodes = [(5, np.array([0.0, 0.0]), {"traffic_sign": "city_limit", "name": "Linz"}),
             (6, np.array([30.0, 6.0]), {"traffic_sign": "AT:52.10a[30],54[Schule]"})]
    signs = place_signs(lines, layout, [""], nodes)
    city = [s for s in signs if s.cls == "sign.info.city_limit"]
    assert len(city) == 2 and {s.params["name"] for s in city} == {"Linz"}  # both directions
    speed = [s for s in signs if s.cls == "sign.prohibition.speed_limit"][0]
    assert (speed.x, speed.z) == (30.0, 6.0) and speed.params["panel"] == "Schule"
    # South of the road (+z) = right of eastbound traffic: it faces west.
    assert facing(speed.heading) @ np.array([-1.0, 0.0]) > 0.99


def _city(nodes_tags, buildings=None):
    lines = [line([10, 5, 11], [[-400, 0], [0, 0], [400, 0]], "secondary")]
    layout = build_junctions(lines, set(), set())
    signs = place_signs(lines, layout, [""], [(5, np.array([0.0, 0.0]), nodes_tags)], None, buildings)
    return [s for s in signs if s.cls.startswith("sign.info.city_limit")]


def town_east(n=40):
    """Buildings of the town: a block east of the sign."""
    rng = np.random.default_rng(1)
    return np.column_stack([rng.uniform(60, 300, n), rng.uniform(-80, 80, n)])


def test_town_sign_for_traffic_entering_and_end_sign_for_traffic_leaving():
    signs = _city({"traffic_sign": "city_limit", "name": "Linz"}, town_east())
    assert sorted(s.cls for s in signs) == ["sign.info.city_limit", "sign.info.city_limit_end"]
    begin, = [s for s in signs if s.cls == "sign.info.city_limit"]
    end, = [s for s in signs if s.cls == "sign.info.city_limit_end"]
    # Eastbound traffic drives into the town: the town sign faces west, on its right (+z).
    assert facing(begin.heading) @ np.array([-1.0, 0.0]) > 0.99 and begin.z > 0
    # Westbound traffic leaves it: the end sign faces east, on its right (-z), and names the town.
    assert facing(end.heading) @ np.array([1.0, 0.0]) > 0.99 and end.z < 0
    assert end.params["name"] == begin.params["name"] == "Linz"
    assert end.params["code"] == "AT:53.17b" and begin.params["code"] == "AT:53.17a"


def test_tagged_direction_is_the_entering_traffic():
    # forward = eastbound enters, although the buildings say otherwise.
    signs = _city({"traffic_sign": "city_limit", "name": "Linz", "direction": "backward"}, town_east())
    begin, = [s for s in signs if s.cls == "sign.info.city_limit"]
    end, = [s for s in signs if s.cls == "sign.info.city_limit_end"]
    assert facing(begin.heading) @ np.array([1.0, 0.0]) > 0.99  # faces the westbound traffic
    assert facing(end.heading) @ np.array([-1.0, 0.0]) > 0.99
    # city_limit=end with a direction: that traffic sees the end sign whatever the buildings say,
    # the other way the town sign.
    signs = _city({"traffic_sign": "city_limit", "city_limit": "end", "direction": "forward"}, town_east())
    end, = [s for s in signs if s.cls == "sign.info.city_limit_end"]
    begin, = [s for s in signs if s.cls == "sign.info.city_limit"]
    assert facing(end.heading) @ np.array([-1.0, 0.0]) > 0.99 and facing(begin.heading) @ np.array([1.0, 0.0]) > 0.99
    # city_limit=begin|end without a direction on a two-way road never gives two town (or two
    # end) signs: the buildings tell which way enters.
    for value in ("begin", "end"):
        signs = _city({"traffic_sign": "city_limit", "city_limit": value}, town_east())
        assert sorted(s.cls for s in signs) == ["sign.info.city_limit", "sign.info.city_limit_end"], value
    # A post with the town sign and a speed limit for the entering traffic: the leaving traffic
    # sees the end sign only, not the speed limit.
    lines = [line([10, 5, 11], [[-400, 0], [0, 0], [400, 0]], "secondary")]
    signs = place_signs(lines, build_junctions(lines, set(), set()), [""],
                        [(5, np.array([0.0, 0.0]), {"traffic_sign": "city_limit;AT:52.10a[30]", "name": "Zirl",
                                                    "direction": "forward"})], None, town_east())
    assert sorted(s.cls for s in signs) == ["sign.info.city_limit", "sign.info.city_limit_end",
                                            "sign.prohibition.speed_limit"]
    speed, = [s for s in signs if s.cls == "sign.prohibition.speed_limit"]
    assert facing(speed.heading) @ np.array([-1.0, 0.0]) > 0.99  # faces the entering (eastbound) traffic
    # Untagged: the buildings tell which way leaves; that side, too, sees the end sign only.
    signs = place_signs(lines, build_junctions(lines, set(), set()), [""],
                        [(5, np.array([0.0, 0.0]), {"traffic_sign": "city_limit;AT:52.10a[30]", "name": "Reutte"})],
                        None, town_east())
    assert sorted(s.cls for s in signs) == ["sign.info.city_limit", "sign.info.city_limit_end",
                                            "sign.prohibition.speed_limit"]
    speed, = [s for s in signs if s.cls == "sign.prohibition.speed_limit"]
    assert facing(speed.heading) @ np.array([-1.0, 0.0]) > 0.99  # with the town sign, for the entering traffic
    # The end sign's own code is an end sign whatever the buildings say.
    assert {s.cls for s in _city({"traffic_sign": "AT:53.17b", "name": "Linz"})} == {"sign.info.city_limit_end"}


def test_city_limit_begin_or_end_on_a_lone_spot_is_that_sign():
    # Without a direction, city_limit=begin|end is the one sign there is when there is only one spot:
    # a sign beside the road (facing the traffic on its side) or on a one-way road, whatever the
    # buildings say (here the eastbound traffic drives towards them).
    two_way = [line([10, 11], [[-400, 0], [400, 0]], "secondary")]
    one_way = [line([10, 5, 11], [[-400, 0], [0, 0], [400, 0]], "secondary", oneway="yes")]  # eastbound
    for value, cls, code in (("end", "sign.info.city_limit_end", "AT:53.17b"),
                             ("begin", "sign.info.city_limit", "AT:53.17a")):
        tags = {"traffic_sign": "city_limit", "city_limit": value, "name": "Linz"}
        for lines, nid, xz in ((two_way, 99, np.array([0.0, 7.0])), (one_way, 5, np.array([0.0, 0.0]))):
            signs = place_signs(lines, build_junctions(lines, set(), set()), [""], [(nid, xz, tags)], None,
                                town_east())
            sign, = [s for s in signs if s.cls.startswith("sign.info.city_limit")]
            assert (sign.cls, sign.params["code"]) == (cls, code), (value, nid)
            assert facing(sign.heading) @ np.array([-1.0, 0.0]) > 0.99  # faces the eastbound traffic


def test_the_named_place_decides_before_the_buildings():
    # Where two towns meet, both sides are built up: the place of the sign's name decides.
    lines = [line([10, 5, 11], [[-400, 0], [0, 0], [400, 0]], "secondary")]
    layout = build_junctions(lines, set(), set())
    node = [(5, np.array([0.0, 0.0]), {"traffic_sign": "city_limit", "name": "Linz"})]
    places = {"Linz": [np.array([-3000.0, 500.0])], "Leonding": [np.array([2000.0, 0.0])]}
    signs = place_signs(lines, layout, [""], node, None, town_east(), places)
    begin, = [s for s in signs if s.cls == "sign.info.city_limit"]
    assert facing(begin.heading) @ np.array([1.0, 0.0]) > 0.99  # westbound traffic drives into Linz
    # A place of that name too far away does not count: back to the buildings.
    far = {"Linz": [np.array([-30000.0, 0.0])]}
    begin, = [s for s in place_signs(lines, layout, [""], node, None, town_east(), far) if s.cls == "sign.info.city_limit"]
    assert facing(begin.heading) @ np.array([-1.0, 0.0]) > 0.99


def test_city_limit_tagged_against_a_one_way_road():
    lines = [line([10, 5, 11], [[-400, 0], [0, 0], [400, 0]], "secondary", oneway="yes")]  # eastbound only
    layout = build_junctions(lines, set(), set())
    node = [(5, np.array([0.0, 0.0]), {"traffic_sign": "city_limit", "name": "Linz", "direction": "backward"})]
    signs = place_signs(lines, layout, [""], node, None, town_east())
    assert [s.cls for s in signs] == ["sign.info.city_limit"]  # the eastbound traffic drives into town


def test_city_limit_without_buildings_keeps_the_town_sign_both_ways():
    assert [s.cls for s in _city({"traffic_sign": "city_limit", "name": "Linz"})] == ["sign.info.city_limit"] * 2


# --- stops and furniture ----------------------------------------------------------------------

def _stop(kind, oid, x, z, rank, **tags):
    return StopElement(kind, oid, np.array([x, z], float), tags, rank)


def test_stop_elements_merge_but_both_directions_stay_apart():
    els = [_stop("n", 1, 0, 8, 0, name="Alpha", highway="bus_stop"),
           _stop("n", 2, 0, -8, 0, name="Alpha", highway="bus_stop"),  # other side of the road
           _stop("w", 3, 4, 10, 2, name="Alpha", public_transport="platform"),
           _stop("n", 4, 300, 8, 0, name="Beta")]
    groups = merge_stops(els)
    assert sorted(sorted(e.osm_id for e in g.elements) for g in groups) == [[1, 3], [2], [4]]


def test_stop_pole_and_generated_furniture():
    lines = [line([10, 11], [[-100, 0], [100, 0]], "secondary", sidewalk="both")]
    osm = OsmFurniture()
    osm.stops = [_stop("n", 1, 0, 0, 0, name="Alpha", highway="bus_stop", shelter="yes", bin="yes", bench="yes"),
                 _stop("n", 2, 50, -9, 0, name="Beta", highway="bus_stop", bench="yes")]
    osm.route_refs = {("n", 1): {"38", "33", "102"}}
    osm.benches = [(np.array([52.0, -11.0]), {}, None)]
    placed = place_furniture(lines, osm, {1: ("Alpha", np.array([0.0, 0.0]), None)}, lambda tags: "bus_stop.pole.linz_ag")
    poles = {p.params["name"]: p for p in placed if p.cls.startswith("bus_stop.pole")}
    a = poles["Alpha"]
    # Mapped on the centre line: moved to the kerb on the right of the way direction (south, +z).
    assert a.x == 0.0 and a.z == pytest.approx(lines[0].prof.width / 2 + POLE_INSET)
    assert a.surface == objects.SIDEWALK
    assert facing(a.heading) @ np.array([0.0, -1.0]) > 0.99  # faces the road
    assert a.params["lines"] == "33;38;102" and a.params["stop"] == I64(1) and a.params["mode"] == "bus"
    assert a.own == (0.0, 0.0)
    assert poles["Beta"].z == -9.0 and "stop" not in poles["Beta"].params
    shelters = [p for p in placed if p.cls == "bus_stop.shelter"]
    assert len(shelters) == 1 and shelters[0].z > a.z and shelters[0].x < 0  # behind the pole, upstream
    assert len([p for p in placed if p.cls == "waste_basket"]) == 1
    benches = [p for p in placed if p.cls == "bench"]
    assert len(benches) == 1 and benches[0].x == 52.0  # Alpha has a shelter, Beta's bench is mapped


def test_route_stop_without_a_platform_gets_a_pole():
    lines = [line([10, 11], [[-100, 0], [100, 0]], "secondary")]
    placed = place_furniture(lines, OsmFurniture(), {77: ("Gamma", np.array([10.0, 0.5]), np.array([1.0, 0.0]))}, lambda tags: "bus_stop.pole")
    assert [p.cls for p in placed] == ["bus_stop.pole"]
    assert placed[0].params["stop"] == I64(77) and placed[0].params["name"] == "Gamma"
    assert placed[0].z == pytest.approx(lines[0].prof.width / 2 + POLE_INSET)


def test_mapped_furniture_faces_the_road():
    lines = [line([10, 11], [[-100, 0], [100, 0]], "residential")]
    osm = OsmFurniture()
    osm.benches = [(np.array([0.0, -6.0]), {}, None), (np.array([10.0, -6.0]), {"direction": "90"}, None)]
    osm.bicycle_parking = [(np.array([20.0, 8.0]), {"capacity": "12"})]
    osm.bollards = [np.array([30.0, 5.0])]
    placed = place_furniture(lines, osm, {}, lambda tags: "bus_stop.pole")
    b0, b1 = [p for p in placed if p.cls == "bench"]
    assert facing(b0.heading) @ np.array([0.0, 1.0]) > 0.99  # north of the road: faces south
    assert facing(b1.heading) @ np.array([1.0, 0.0]) > 0.99  # direction=90: faces east
    bp = [p for p in placed if p.cls == "bicycle_parking"][0]
    assert bp.params == {"capacity": 12}
    assert [p.cls for p in placed].count("bollard") == 1


def test_no_speed_sign_when_the_through_road_keeps_its_limit():
    # Main road 50 split at a junction with a 30 side street: only the side street gets a sign.
    lines = [line([10, 1], [[-100, 0], [0, 0]], "secondary", maxspeed="50"),
             line([1, 11], [[0, 0], [100, 0]], "secondary", maxspeed="50"),
             line([1, 20], [[0, 0], [0, -100]], "residential", maxspeed="30")]
    layout = build_junctions(lines, set(), set())
    signs = [s for s in place_signs(lines, layout, ["", "", ""], []) if s.cls == "sign.prohibition.speed_limit"]
    assert [s.params["value"] for s in signs] == [30]


def test_railway_platforms_get_no_bus_pole():
    from omniabus_importer.furniture import is_stop
    assert is_stop({"highway": "bus_stop"})
    assert is_stop({"public_transport": "platform"})
    assert is_stop({"public_transport": "platform", "railway": "platform", "tram": "yes"})
    assert not is_stop({"public_transport": "platform", "railway": "platform", "train": "yes"})
    assert not is_stop({"public_transport": "platform", "train": "yes"})


def test_stop_position_joins_its_platform_and_links_the_route_stop():
    # Line runs east (+x); its stop is a stop position on the road (also tagged highway=bus_stop),
    # the platform is 15 m further on the right-hand kerb (+z). One pole, at the platform, linked.
    lines = [line([10, 11], [[-100, 0], [100, 0]], "secondary")]
    osm = OsmFurniture()
    osm.stops = [_stop("n", 5, 0, 1.5, 4, name="Biegung", highway="bus_stop", public_transport="stop_position"),
                 _stop("n", 6, 15, 7, 1, name="Biegung", public_transport="platform"),
                 _stop("n", 7, 15, -7, 1, name="Biegung", public_transport="platform")]  # other direction
    placed = place_furniture(lines, osm, {5: ("Biegung", np.array([0.0, 1.5]), np.array([1.0, 0.0]))},
                             lambda tags: "bus_stop.pole")
    poles = [p for p in placed if p.cls == "bus_stop.pole"]
    assert len(poles) == 2
    linked = [p for p in poles if "stop" in p.params]
    assert len(linked) == 1 and (linked[0].x, linked[0].z) == (15.0, 7.0) and linked[0].params["stop"] == I64(5)


def test_route_relation_pairs_the_stop_with_its_platform():
    # The stop position is nearer to the other direction's platform; the relation names the right one.
    lines = [line([10, 11], [[-100, 0], [100, 0]], "secondary")]
    osm = OsmFurniture()
    osm.stops = [_stop("n", 6, 20, 7, 1, name="Obersteg", public_transport="platform"),
                 _stop("n", 7, 2, -7, 1, name="Obersteg", public_transport="platform")]
    osm.platform_of = {5: ("n", 6)}
    placed = place_furniture(lines, osm, {5: ("Obersteg", np.array([0.0, -1.5]), np.array([1.0, 0.0]))},
                             lambda tags: "bus_stop.pole")
    linked = [p for p in placed if "stop" in p.params]
    assert len(linked) == 1 and (linked[0].x, linked[0].z) == (20.0, 7.0)


def test_lines_sharing_a_platform_share_one_pole():
    # Two lines stop at one platform, each relation with its own stop position (OSM often has one
    # per line): one pole and one shelter, linking both stops.
    lines = [line([10, 11], [[-100, 0], [100, 0]], "secondary")]
    osm = OsmFurniture()
    osm.stops = [_stop("n", 6, 10, 7, 1, name="Mühlkreisbahnhof", public_transport="platform", shelter="yes"),
                 _stop("n", 7, 10, -7, 1, name="Mühlkreisbahnhof", public_transport="platform", shelter="yes")]
    osm.platform_of = {5: ("n", 6), 8: ("n", 6)}
    osm.route_refs = {("n", 5): {"33"}, ("n", 8): {"3", "4"}, ("n", 6): {"3", "4", "33"}}
    east = np.array([1.0, 0.0])
    placed = place_furniture(lines, osm, {5: ("Mühlkreisbahnhof", np.array([0.0, 1.5]), east),
                                          8: ("Mühlkreisbahnhof", np.array([16.0, 1.5]), east)},
                             lambda tags: "bus_stop.pole")
    poles = [p for p in placed if p.cls == "bus_stop.pole"]
    assert len(poles) == 2  # this side and the other direction's
    pole, = [p for p in poles if p.z > 0]
    assert pole.params["stop"] == I64(5) and pole.params["stops"] == "5;8" and pole.params["lines"] == "3;4;33"
    assert len([p for p in placed if p.cls == "bus_stop.shelter" and p.z > 0]) == 1


def test_stop_position_joins_its_unnamed_platform():
    # Langfeldstraße (line 33): the stop position carries the name and shelter=yes, the platform the
    # relation lists with it has no name. One stop: one pole, one shelter.
    lines = [line([10, 11], [[-100, 0], [100, 0]], "secondary")]
    osm = OsmFurniture()
    osm.stops = [_stop("n", 5, 0, 1.5, 4, name="Langfeldstraße", highway="bus_stop", public_transport="stop_position",
                       shelter="yes"),
                 _stop("w", 6, 12, 7, 2, public_transport="platform", shelter="yes")]
    osm.platform_of = {5: ("w", 6)}
    placed = place_furniture(lines, osm, {5: ("Langfeldstraße", np.array([0.0, 1.5]), np.array([1.0, 0.0]))},
                             lambda tags: "bus_stop.pole")
    pole, = [p for p in placed if p.cls == "bus_stop.pole"]
    assert (pole.x, pole.z) == (12.0, 7.0) and pole.params["stop"] == I64(5) and pole.params["name"] == "Langfeldstraße"
    assert len([p for p in placed if p.cls == "bus_stop.shelter"]) == 1


def test_a_far_platform_from_a_mis_paired_relation_does_not_take_the_stop():
    # The route relation pairs stop 5 with the previous stop's platform 400 m away: stop 5 keeps a
    # pole of its own; the platform serves only its own stop 1.
    lines = [line([10, 11], [[-600, 0], [600, 0]], "secondary")]
    osm = OsmFurniture()
    osm.stops = [_stop("n", 6, -400, 7, 2, name="Alpha", public_transport="platform"),
                 _stop("n", 1, -400, 1.5, 4, name="Alpha", public_transport="stop_position"),
                 _stop("n", 5, 0, 1.5, 4, name="Beta", public_transport="stop_position")]
    osm.platform_of = {1: ("n", 6), 5: ("n", 6)}
    east = np.array([1.0, 0.0])
    placed = place_furniture(lines, osm, {1: ("Alpha", np.array([-400.0, 1.5]), east),
                                          5: ("Beta", np.array([0.0, 1.5]), east)}, lambda tags: "bus_stop.pole")
    poles = sorted((p for p in placed if p.cls == "bus_stop.pole"), key=lambda p: p.x)
    assert [p.params["stop"].value for p in poles] == [1, 5]
    assert "stops" not in poles[0].params and abs(poles[1].x) < 5


def test_route_stops_without_a_platform_share_a_pole_per_side():
    # No platform mapped: stop positions of one name close together on one side share a pole; the
    # other direction (same name, opposite travel) keeps its own.
    lines = [line([10, 11], [[-100, 0], [100, 0]], "secondary")]
    east, west = np.array([1.0, 0.0]), np.array([-1.0, 0.0])
    placed = place_furniture(lines, OsmFurniture(), {
        5: ("Gamma", np.array([0.0, 1.5]), east), 6: ("Gamma", np.array([12.0, 1.5]), east),
        7: ("Gamma", np.array([5.0, -1.5]), west), 9: ("Gamma", np.array([80.0, 1.5]), east)},
        lambda tags: "bus_stop.pole")
    poles = sorted((p for p in placed if p.cls == "bus_stop.pole"), key=lambda p: p.params["stop"].value)
    assert [p.params["stop"].value for p in poles] == [5, 7, 9]  # 9 is too far away to share
    assert poles[0].params["stops"] == "5;6" and "stops" not in poles[1].params
    assert poles[0].z > 0 > poles[1].z


def test_duplicate_platforms_on_one_side_of_a_split_road_are_one_stop():
    # Broschgasse (line 33): two platform ways of one name 26 m apart on the same side of a road
    # that OSM splits into two ways between them; the other direction's platform across the road
    # and a same-named platform round the corner on the side street stay stops of their own.
    lines = [line([10, 12], [[-100, 0], [10, 0]], "primary"), line([12, 11], [[10, 0], [100, 0]], "primary"),
             line([12, 13], [[10, 0], [10, -100]], "residential")]  # the side street, between them
    osm = OsmFurniture()
    osm.stops = [_stop("w", 1, -5, -7, 2, name="Broschgasse", public_transport="platform", shelter="yes"),
                 _stop("w", 2, 21, -7, 2, name="Broschgasse", public_transport="platform", shelter="yes"),
                 _stop("w", 3, 8, 7, 2, name="Broschgasse", public_transport="platform", shelter="yes"),
                 _stop("w", 4, 17, -28, 2, name="Broschgasse", public_transport="platform")]
    placed = place_furniture(lines, osm, {}, lambda tags: "bus_stop.pole")
    poles = [p for p in placed if p.cls == "bus_stop.pole"]
    assert len(poles) == 3
    assert len([p for p in poles if -10 < p.z < 0]) == 1  # the two north-side platforms: one pole ...
    assert len([p for p in placed if p.cls == "bus_stop.shelter" and -10 < p.z < 0]) == 1  # ... one shelter


def test_stop_elements_very_close_at_a_corner_are_one_stop():
    # A bus_stop node and its platform 4 m apart at a junction corner: each is nearest a different
    # road (main road / side street), yet they are one stop.
    lines = [line([10, 12], [[-100, 0], [0, 0]], "primary"), line([12, 11], [[0, 0], [100, 0]], "primary"),
             line([12, 13], [[0, 0], [0, -100]], "residential")]
    osm = OsmFurniture()
    osm.stops = [_stop("n", 1, -8, -6, 1, name="Corner", highway="bus_stop"),
                 _stop("w", 2, -4, -7.5, 2, name="Corner", public_transport="platform")]
    placed = place_furniture(lines, osm, {}, lambda tags: "bus_stop.pole")
    assert len([p for p in placed if p.cls == "bus_stop.pole"]) == 1


def test_platforms_on_two_parallel_roads_stay_apart():
    # Same name, both north of their road, but a parallel road runs between them.
    lines = [line([10, 11], [[-100, 0], [100, 0]], "primary"), line([20, 21], [[-100, -20], [100, -20]], "residential")]
    osm = OsmFurniture()
    osm.stops = [_stop("w", 1, 0, -7, 2, name="Alpha", public_transport="platform"),
                 _stop("w", 2, 10, -27, 2, name="Alpha", public_transport="platform")]
    placed = place_furniture(lines, osm, {}, lambda tags: "bus_stop.pole")
    assert len([p for p in placed if p.cls == "bus_stop.pole"]) == 2


def test_platforms_across_the_road_stay_apart_and_same_side_ones_merge():
    lines = [line([10, 11], [[-100, 0], [100, 0]], "secondary")]
    from omniabus_importer.furniture import _road_side
    from omniabus_importer.roadside import LineIndex
    index = LineIndex(lines)
    els = [_stop("n", 1, 0, 7, 1, name="A"), _stop("n", 2, 3, -7, 1, name="A"),  # 14 m apart, across
           _stop("n", 3, 25, 7, 1, name="A")]  # same side as 1, 25 m on
    groups = merge_stops(els, lambda xz: _road_side(index, xz))
    assert sorted(sorted(e.osm_id for e in g.elements) for g in groups) == [[1, 3], [2]]


def test_no_object_stands_on_a_carriageway():
    # A crossroads with a signalised junction, a one-way street running 5 m beside the main road
    # (its kerb-side signs would land on the main road), a mapped stop on the road and a
    # bench mapped on the carriageway: after the clearance pass nothing is on a road.
    import shapely
    from shapely.geometry import Point
    from omniabus_importer.roadside import KERB_CLEARANCE, Carriageways, keep_off_carriageways
    lines = [line([10, 1, 11], [[-80, 0], [0, 0], [80, 0]], "secondary", maxspeed="50"),
             line([20, 1, 21], [[0, -80], [0, 0], [0, 80]], "residential", maxspeed="30"),
             line([21, 30], [[0, 80], [60, 85]], "residential", oneway="yes", maxspeed="30"),
             line([11, 40], [[80, 0], [140, 0]], "secondary", maxspeed="70"),
             line([41, 42], [[90, 7.5], [140, 7.5]], "residential", oneway="yes")]
    lines.append(line([11, 41], [[80, 0], [90, 7.5]], "residential", oneway="yes"))
    layout = build_junctions(lines, set(), {1})
    lights, _ = place_signals(lines, layout, {1}, set())
    signs = place_signs(lines, layout, ["Haupt", "Neben", "Gasse", "Haupt", "Einbahn", "Einbahn"], [])
    osm = OsmFurniture()
    osm.stops = [_stop("n", 5, 30, 0.5, 0, name="Mitte", highway="bus_stop", shelter="yes", bin="yes")]
    osm.benches = [(np.array([50.0, 1.0]), {}, None)]
    osm.bollards = [np.array([60.0, 0.0])]
    furniture = place_furniture(lines, osm, {}, lambda tags: "bus_stop.pole")
    cw = Carriageways(lines, layout.junctions)
    placed = lights + signs + furniture
    road = shapely.union_all(cw.polys)
    assert any(road.distance(Point(o.x, o.z)) < KERB_CLEARANCE for o in placed)  # the scene does provoke it
    kept = keep_off_carriageways(placed, cw)
    assert len(kept) >= len(placed) - 2
    for o in kept:
        if o.cls == "bollard":
            continue
        assert road.distance(Point(o.x, o.z)) >= KERB_CLEARANCE - 1e-3 and not road.contains(Point(o.x, o.z)), o.cls
    assert any(o.cls == "bollard" and (o.x, o.z) == (60.0, 0.0) for o in kept)  # bollards stay where mapped


def test_no_bollard_in_the_way_of_a_bus():
    """Goethestraße, 9 routes: the bollards of an island stood 0.45 m inside the carriageway as it is drawn."""
    import shapely
    from omniabus_importer.roadside import KERB_CLEARANCE, Carriageways, keep_off_carriageways
    lines = [line([1, 2], [[0, 0], [100, 0]], "secondary"), line([3, 4], [[0, 40], [100, 40]], "secondary"),
             line([2, 5], [[100, 0], [100, -60]], "residential"), line([2, 6], [[100, 0], [160, 0]], "residential")]
    half = lines[0].prof.width / 2
    at = [(50.0, half - 0.45), (60.0, half + 2.0), (70.0, 0.0), (50.0, 40.0 + half - 0.45), (100.0, 1.0)]
    osm = OsmFurniture()
    osm.bollards = [np.array(p) for p in at]
    placed = place_furniture(lines, osm, {}, lambda tags: "bus_stop.pole")
    layout = build_junctions(lines, set(), set())
    bus = Carriageways(lines, layout.junctions, {0})
    assert layout.junctions and len(bus.polys) == 2  # the bus road and the junction at its end
    kept = keep_off_carriageways(placed, Carriageways(lines, layout.junctions), bus_roads=bus)
    got = sorted((o.x, o.z) for o in kept)
    edge = shapely.union_all(bus.polys)
    assert len(got) == 3  # not the ones in the middle of the bus road and of its junction
    moved = next(p for p in got if p[0] == pytest.approx(50.0, abs=0.01) and p[1] < 20)
    assert edge.distance(shapely.Point(moved)) == pytest.approx(KERB_CLEARANCE, abs=0.01)
    assert at[1] in got and at[3] in got  # beside the road, and on a road without buses: as mapped


def test_a_bollard_on_a_narrow_island_between_two_bus_roads_stays():
    """No spot there has the full clearance to both roads, but it is in no bus's way."""
    from omniabus_importer.roadside import Carriageways, keep_off_carriageways
    half = line([1, 2], [[0, 0], [100, 0]], "secondary").prof.width / 2
    for gap in (1.2, 3.0):
        far = 2 * half + gap
        lines = [line([1, 2], [[0, 0], [100, 0]], "secondary"), line([3, 4], [[0, far], [100, far]], "secondary")]
        osm = OsmFurniture()
        osm.bollards = [np.array([50.0, half + gap / 2]), np.array([60.0, 1.0])]
        roads = Carriageways(lines, (), {0, 1})
        kept = keep_off_carriageways(place_furniture(lines, osm, {}, lambda tags: "bus_stop.pole"), roads, bus_roads=roads)
        assert [(o.x, o.z) for o in kept] == [(50.0, half + gap / 2)]  # as mapped; the one on the road is gone


def test_odd_numeric_tags_are_ignored_not_fatal():
    # "²".isdigit() is True but int("²") fails: such tag values must not abort a build.
    assert maxspeed("²") is None and maxspeed("5" * 40) is None
    assert parse_signs("AT:52.10a[²]") == ([], "")
    assert parse_signs("maxspeed", maxspeed="99999999999999999999") == ([], "")
    lines = [line([10, 11], [[-100, 0], [100, 0]], "residential")]
    osm = OsmFurniture()
    osm.bicycle_parking = [(np.array([20.0, 8.0]), {"capacity": "³"})]
    placed = place_furniture(lines, osm, {}, lambda tags: "bus_stop.pole")
    assert placed[0].params == {}


def test_odd_lane_counts_fall_back_to_the_default():
    from omniabus_importer.road_profile import road_profile
    assert road_profile({"highway": "residential", "lanes": "²"}).lanes == 2
    assert road_profile({"highway": "primary", "lanes": "4", "lanes:forward": "³"}).lanes == 4


def test_encode_enforces_the_game_limits():
    ok = ("bollard", np.zeros(3), 0.0, 1.0, {})
    with pytest.raises(ValueError):
        encode([("bollard", np.array([0.0, float("nan"), 0.0]), 0.0, 1.0, {})], [])
    with pytest.raises(ValueError):
        encode([("bollard", np.array([60_000.0, 0.0, 0.0]), 0.0, 1.0, {})], [])
    with pytest.raises(ValueError):
        encode([("bench", np.zeros(3), 0.0, 1.0, {"length": 2**40})], [])  # plain int beyond i32
    with pytest.raises(ValueError):
        encode([ok], [{"id": "c1", "groups": {f"g{i}": {} for i in range(33)}}])
    assert decode(encode([("x", np.zeros(3), 0.0, 1.0, {"stop": I64(2**40)})], []))[0][0]["params"]["stop"] == I64(2**40)


def test_long_chains_of_signalised_crossings_are_split_into_valid_controllers():
    xs = list(range(-600, 601, 20))  # 61 signalised crossings 20 m apart on one road
    nodes = [10] + [100 + i for i in range(len(xs))] + [11]
    lines = [line(nodes, [[-700, 0]] + [[x, 0] for x in xs] + [[700, 0]], "tertiary")]
    layout = build_junctions(lines, set(), set())
    _, ctrls = place_signals(lines, layout, set(), set(nodes[1:-1]))
    assert len(ctrls) >= 2 and all(len(c.groups) <= 32 for c in ctrls)
    assert sum(1 for c in ctrls for k, _ in c.groups.values() if k == "pedestrian") == len(xs)


def test_sign_parsing_edge_cases():
    assert parse_signs("AT:52.10a[30],54[Mo-Fr 7-9, 16-18]") == \
        ([("sign.prohibition.speed_limit", "AT:52.10a", 30)], "Mo-Fr 7-9, 16-18")
    assert parse_signs("AT:52.11a")[0] == [("sign.info.zone_30", "AT:52.11a", 30)]
    from omniabus_importer.furniture import _compass
    assert _compass({"direction": "nan"}) is None and _compass({"direction": "inf"}) is None


def test_short_one_way_street_still_gets_its_signs():
    lines = [line([10, 1, 11], [[-80, 0], [0, 0], [80, 0]], "secondary"),
             line([1, 30], [[0, 0], [0, -15]], "residential", oneway="yes"),
             line([30, 31, 32], [[0, -15], [-30, -15], [30, -15]], "residential")]
    layout = build_junctions(lines, set(), set())
    signs = place_signs(lines, layout, ["", "", ""], [])
    assert any(s.cls == "sign.info.one_way" for s in signs)


def test_crossing_at_a_way_join_puts_the_head_on_the_continuing_way():
    lines = [line([10, 3], [[-80, 0], [0, 0]], "tertiary"), line([3, 11], [[0, 0], [80, 0]], "tertiary")]
    layout = build_junctions(lines, set(), set())
    placed, ctrls = place_signals(lines, layout, set(), {3})
    assert len(ctrls) == 1 and sorted(ctrls[0].groups) == ["g1", "g2", "p1"]
    veh = sorted((p for p in placed if p.cls == "traffic_light.vehicle.3aspect"), key=lambda p: p.x)
    assert veh[0].x < -2 and veh[1].x > 2  # before the crossing on both sides, not on it
    assert facing(veh[0].heading) @ np.array([-1.0, 0.0]) > 0.99
    assert facing(veh[1].heading) @ np.array([1.0, 0.0]) > 0.99


def test_stop_sign_on_a_way_split_faces_traffic_towards_the_junction():
    # The side street is split at the stop sign (node 3); the junction is at node 1.
    lines = [line([10, 1, 11], [[-80, 0], [0, 0], [80, 0]], "primary"),
             line([1, 3], [[0, 0], [0, -15]], "residential"),
             line([3, 20], [[0, -15], [0, -80]], "residential")]
    layout = build_junctions(lines, set(), set())
    signs = place_signs(lines, layout, ["", "", ""], [(3, np.array([0.0, -15.0]), {"highway": "stop"})])
    stop = [s for s in signs if s.cls == "sign.priority.stop"]
    assert len(stop) == 1 and facing(stop[0].heading) @ np.array([0.0, -1.0]) > 0.99  # faces southbound traffic
    assert not any(s.cls == "sign.priority.give_way" for s in signs)


def test_round2_furniture_edge_cases():
    from omniabus_importer.furniture import _natural
    assert sorted(["10", "2", "1²", "N8"], key=_natural)  # no ValueError on non-ASCII digits
    # A long stop (30 platform nodes 7 m apart, one name) stays one stop.
    els = [_stop("n", i, i * 7.0, 8, 1, name="Lang") for i in range(30)]
    assert len(merge_stops(els)) == 1


def test_encode_enforces_limits_v03():
    from omniabus_importer.objects import MAX_RECORDS
    good = {"id": "c1", "kind": "junction", "position": [0, 0, 0],
            "groups": {"g1": {"kind": "vehicle", "heading": 0.0}, "p1": {"kind": "pedestrian", "heading": 0.0}},
            "programs": program({"g1": ("vehicle", 0.0), "p1": ("pedestrian", 1.57)}, 90.0)}
    encode([], [good])
    bad_ids = [dict(good, id="c.1"), dict(good, id="c:1"), dict(good, id="c" * 65),
               dict(good, groups={"g.1": {"kind": "vehicle", "heading": 0.0}}, programs=[])]
    for c in bad_ids:
        with pytest.raises(ValueError):
            encode([], [c])
    for programs in ([good["programs"][0]] * 9,
                     [{"id": "day", "phases": []}],
                     [{"id": "day", "phases": [{"green": ["g1"], "duration_s": 5}] * 65}],
                     [{"id": "day", "phases": [{"green": ["g1"], "duration_s": 3601}]}],
                     [{"id": "day", "phases": [{"green": ["g9"], "duration_s": 5}]}]):
        with pytest.raises(ValueError):
            encode([], [dict(good, programs=programs)])
    with pytest.raises(ValueError):
        encode([], [dict(good, schedule=[{"from": "05:00", "program": "day"}] * 49)])
    many = [dict(good, id=f"c{i}", groups={f"g{j}": {"kind": "vehicle", "heading": 0.0} for j in range(32)},
                 programs=[]) for i in range(126)]  # 4032 groups
    with pytest.raises(ValueError):
        encode([], many)
    with pytest.raises(ValueError):
        encode([("bollard", np.zeros(3), 0.0, 1.0, {})] * (MAX_RECORDS + 1), [])
    with pytest.raises(ValueError):  # scale only for free-standing furniture
        encode([("sign.priority.stop", np.zeros(3), 0.0, 1.5, {})], [])
    encode([("bench", np.zeros(3), 0.0, 1.5, {})], [])
    # cycle_s is the sum of the phases
    prog = good["programs"][0]
    assert prog["cycle_s"] == pytest.approx(sum(ph["duration_s"] for ph in prog["phases"]))


def test_params_entries_never_overlap():
    # Each params entry is written once (identical ones share an offset); entries tile the blob.
    recs = [("bench", np.zeros(3), 0.0, 1.0, {"length": 1.8}), ("bench", np.zeros(3), 0.0, 1.0, {"length": 1.8}),
            ("bus_stop.pole", np.zeros(3), 0.0, 1.0, {"name": "A", "stop": I64(5)}), ("bollard", np.zeros(3), 0.0, 1.0, {})]
    raw = encode(recs, [])
    _, n, _, sb, pb, _, _ = struct.unpack_from("<7I", raw, 4)
    offs = np.frombuffer(raw, "<u4", n, 32 + sb + n * 18)
    starts = sorted({int(o) for o in offs if o != 0xFFFFFFFF})
    blob = raw[32 + sb + n * 22: 32 + sb + n * 22 + pb]
    sizes = {1: 4, 2: 4, 3: 2, 4: 4, 5: 8}
    pos = 0
    for s in starts:
        assert s == pos  # contiguous, no gaps, no overlap
        cnt = blob[s]
        pos = s + 1
        for _ in range(cnt):
            pos += 3 + sizes[blob[pos + 2]]
    assert pos == pb


def test_bridge_ends_count_as_carriageway_but_not_the_span():
    from shapely.geometry import Point
    from omniabus_importer.roadside import Carriageways
    bridge = line([1, 2], [[0, 0], [200, 0]], "secondary", bridge="yes")
    bridge.bridge = True
    cw = Carriageways([bridge])
    assert cw.clear((5.0, 0.0)) is not None and abs(cw.clear((5.0, 0.0))[1]) > bridge.prof.width / 2  # pushed off the ramp
    assert tuple(cw.clear((100.0, 0.0))) == (100.0, 0.0)  # under the deck: stays


def test_mapped_give_way_beside_the_road_suppresses_the_generated_one():
    lines = [line([10, 1, 11], [[-80, 0], [0, 0], [80, 0]], "primary"),
             line([20, 1], [[0, -60], [0, 0]], "residential")]
    layout = build_junctions(lines, set(), set())
    signs = place_signs(lines, layout, ["", ""], [(5, np.array([-4.0, -12.0]), {"highway": "give_way"})])
    gw = [s for s in signs if s.cls == "sign.priority.give_way"]
    assert len(gw) == 1 and "generated" not in gw[0].params


def test_junction_with_one_bridge_arm_stays_carriageway_and_keeps_its_heads():
    from shapely.geometry import Point
    from omniabus_importer.roadside import Carriageways
    lines = [line([10, 1, 11], [[-80, 0], [0, 0], [80, 0]], "secondary"),
             line([1, 21], [[0, 0], [0, 200]], "secondary", bridge="yes")]
    lines[1].bridge = True
    layout = build_junctions(lines, set(), {1})
    cw = Carriageways(lines, layout.junctions)
    j = layout.junctions[0]
    c = j.polygon.representative_point()
    assert cw.clear((c.x, c.y)) is None or Point(*cw.clear((c.x, c.y))).distance(c) > 0.1  # the junction counts
    placed, ctrls = place_signals(lines, layout, {1}, set())
    # The bridge arm's stop line is near the ground end of the bridge: it keeps its head.
    assert len([p for p in placed if p.cls == "traffic_light.vehicle.3aspect"]) == 3


def test_underground_platforms_get_no_street_pole():
    from omniabus_importer.furniture import is_stop
    assert not is_stop({"public_transport": "platform", "tram": "yes", "level": "-2"})
    assert not is_stop({"highway": "bus_stop", "location": "underground"})
    assert not is_stop({"public_transport": "platform", "indoor": "yes"})
    assert is_stop({"public_transport": "platform", "tram": "yes", "level": "0"})
    assert is_stop({"highway": "bus_stop", "layer": "x"})  # unparseable: treated as street level


def test_tunnel_approach_gets_no_head_and_is_no_carriageway():
    from omniabus_importer.roadside import Carriageways, on_deck
    lines = [line([10, 1, 11], [[-80, 0], [0, 0], [80, 0]], "secondary"),
             line([1, 21], [[0, 0], [0, 200]], "secondary", tunnel="yes")]
    lines[1].bridge = lines[1].tunnel = True
    assert on_deck(lines[1], 5.0) and on_deck(lines[1], 100.0)  # underground over its whole length
    layout = build_junctions(lines, set(), {1})
    placed, _ = place_signals(lines, layout, {1}, set())
    heads = [p for p in placed if p.cls == "traffic_light.vehicle.3aspect"]
    assert len(heads) == 2 and all(p.z < 15.0 for p in heads)  # none on the ground above the tunnel
    cw = Carriageways(lines, layout.junctions)
    assert tuple(cw.clear((0.0, 100.0))) == (0.0, 100.0)  # above the tunnel: free ground


def _outline(o):
    """The ground outline of a placed object with a footprint, from its position and heading."""
    from shapely.geometry import Polygon
    from omniabus_importer.roadside import footprint
    length, depth = footprint(o)
    front = np.array([-math.sin(o.heading), -math.cos(o.heading)])
    side = np.array([-front[1], front[0]])
    c = np.array([o.x, o.z])
    return Polygon([c + side * length / 2 * i + front * depth / 2 * j for i, j in ((1, 1), (1, -1), (-1, -1), (-1, 1))])


def test_no_part_of_a_shelter_reaches_onto_a_carriageway():
    # Leonfeldner Strasse (stop 296153507): the pole stands beside its road, but the road bends (or a
    # side street joins) where the generated shelter goes, 4 m before it. Its centre is clear of the
    # road, its corner is not.
    import shapely
    from omniabus_importer.roadside import FOOTPRINT_CLEARANCE, Carriageways, keep_off_carriageways
    lines = [line([1, 2], [[-60, 0], [0, 0], [60, 0]], "secondary"),
             line([3, 4], [[-8, 0], [-14, 40]], "residential")]
    layout = build_junctions(lines, set(), set())
    osm = OsmFurniture()
    osm.stops = [_stop("n", 5, -1.8, 5.0, 0, name="Leonfeldner", highway="bus_stop", shelter="yes", bin="yes")]
    osm.benches = [(np.array([40.0, 4.2]), {"direction": "90"}, None)]
    osm.bicycle_parking = [(np.array([-40.0, 4.2]), {"direction": "90"})]
    cw = Carriageways(lines, layout.junctions)
    road = shapely.union_all(cw.polys)
    placed = place_furniture(lines, osm, {}, lambda tags: "bus_stop.pole")
    big = [o for o in placed if o.cls in ("bus_stop.shelter", "bench", "bicycle_parking")]
    before = {id(o): (o.x, o.z, o.heading) for o in big}
    assert {o.cls for o in big if _outline(o).intersects(road)} == {"bus_stop.shelter", "bench", "bicycle_parking"}
    assert any(cw.clear((o.x, o.z)) is not None and tuple(cw.clear((o.x, o.z))) == (o.x, o.z)
               and _outline(o).intersects(road) for o in big)  # a centre check alone would let it stand
    kept = keep_off_carriageways(placed, cw)
    assert len(kept) == len(placed)
    for o in big:
        assert _outline(o).distance(road) >= FOOTPRINT_CLEARANCE - 0.011, o.cls
        x, z, h = before[id(o)]
        assert o.heading == h and math.hypot(o.x - x, o.z - z) < 6.0


def test_an_object_with_a_clear_outline_is_not_moved_and_one_without_room_is_dropped():
    from omniabus_importer.objects import ROAD
    from omniabus_importer.roadside import Carriageways, keep_off_carriageways
    lines = [line([1, 2], [[-60, 0], [60, 0]], "residential")]
    free = Placed("bus_stop.shelter", 0.0, lines[0].prof.width / 2 + 1.3, 0.0, ROAD, {"length": 3.0, "depth": 1.4})
    at = (free.x, free.z)
    assert keep_off_carriageways([free], Carriageways(lines)) == [free] and (free.x, free.z) == at
    # Parallel roads 2 m apart over 60 m: no room for a shelter; the pole of a route stop goes to
    # the outer kerb.
    w = lines[0].prof.width
    boxed = [line([10 + 2 * k, 11 + 2 * k], [[-60, k * (w + 1.6)], [60, k * (w + 1.6)]], "residential") for k in range(-3, 4)]
    cw = Carriageways(boxed)
    shelter = Placed("bus_stop.shelter", 0.0, w / 2 + 0.8, 0.0, ROAD, {"length": 3.0, "depth": 1.4})
    pole = Placed("bus_stop.pole", 0.0, w / 2 + 0.8, 0.0, ROAD, {"stop": I64(7)})
    assert keep_off_carriageways([shelter, pole], cw) == [pole]


def test_the_pole_of_a_route_stop_takes_the_nearest_free_spot():
    # Two carriageways too close for a pole between them: moving out of one lands on the other.
    from shapely.geometry import Point
    import shapely
    from omniabus_importer.objects import ROAD
    from omniabus_importer.roadside import KERB_CLEARANCE, Carriageways, keep_off_carriageways
    first = line([1, 2], [[-60, 0], [60, 0]], "residential")
    w = first.prof.width
    cw = Carriageways([first, line([3, 4], [[-60, w + 0.8], [60, w + 0.8]], "residential")])
    assert cw.clear((0.0, w / 2 + 0.3)) is None
    pole = Placed("bus_stop.pole", 0.0, w / 2 + 0.3, 0.0, ROAD, {"stop": I64(7)})
    sign = Placed("sign.priority.give_way", 0.0, w / 2 + 0.3, 0.0, ROAD, {})
    assert keep_off_carriageways([pole, sign], cw) == [pole]
    assert shapely.union_all(cw.polys).distance(Point(pole.x, pole.z)) >= KERB_CLEARANCE - 1e-6


def test_the_nearest_free_spot_is_found_between_two_bends():
    # The first way out of one road touches the other: rounding must not keep the box from settling.
    import shapely
    from omniabus_importer.objects import ROAD
    from omniabus_importer.roadside import Carriageways, keep_off_carriageways
    lines = [line([1, 2, 3, 4, 5], [[13.884, 8.965], [9.742, 20.227], [5.302, 31.375], [-2.196, 40.744],
                                    [-11.826, 47.904]], "residential"),
             line([6, 7, 8, 9, 10], [[28.674, 11.464], [19.947, 19.7], [12.522, 29.127], [7.56, 40.054],
                                     [5.855, 51.932]], "service")]
    cw = Carriageways(lines)
    bench = Placed("bench", 10.975, 27.211, 1.1465, ROAD, {"length": 1.8})
    assert keep_off_carriageways([bench], cw) == [bench]
    assert math.hypot(bench.x - 10.975, bench.z - 27.211) < 1.5
    assert _outline(bench).distance(shapely.union_all(cw.polys)) > 0.28


@pytest.mark.parametrize("heading", [0.5, -0.5, 2.2])
def test_the_box_is_turned_as_the_object(heading):
    # A long shelter end-on to a slanted road: only the right turn of its box tells how far it has to
    # move, and it moves no further than needed.
    import shapely
    from omniabus_importer.objects import ROAD
    from omniabus_importer.roadside import FOOTPRINT_CLEARANCE, Carriageways, keep_off_carriageways
    cw = Carriageways([line([1, 2], [[-60, -30], [60, 30]], "residential")])
    road = shapely.union_all(cw.polys)
    o = Placed("bus_stop.shelter", -1.0, 3.0, heading, ROAD, {"length": 6.0, "depth": 1.4})
    assert _outline(o).intersects(road)
    assert keep_off_carriageways([o], cw) == [o]
    assert _outline(o).distance(road) == pytest.approx(FOOTPRINT_CLEARANCE, abs=0.15)
    assert _outline(o).distance(road) >= FOOTPRINT_CLEARANCE - 0.011


def test_sweep_covers_the_way_between_the_two_ends():
    import shapely
    from omniabus_importer.roadside import _sweep
    square = shapely.box(0, 0, 1, 1)
    assert _sweep(square, np.array([5.0, 0.0])).equals(shapely.box(-5, 0, 6, 1))
    assert _sweep(square, np.array([3.0, 3.0])).area == pytest.approx(1 + 2 * 6.0)  # |v| x the width across it
    ring = shapely.box(0, 0, 10, 10).difference(shapely.box(3, 3, 7, 7))
    assert _sweep(ring, np.array([1.0, 0.0])).area == pytest.approx(12 * 10 - 2 * 4)  # the hole shrinks, stays


def test_a_shelter_mapped_in_a_gap_too_narrow_for_its_centre_moves_out_of_it():
    import shapely
    from omniabus_importer.objects import ROAD
    from omniabus_importer.roadside import Carriageways, keep_off_carriageways
    first = line([1, 2], [[-60, 0], [60, 0]], "residential")
    w = first.prof.width
    cw = Carriageways([first, line([3, 4], [[-60, w + 0.8], [60, w + 0.8]], "residential")])
    assert cw.clear((0.0, w / 2 + 0.3)) is None
    o = Placed("bus_stop.shelter", 0.0, w / 2 + 0.3, 0.0, ROAD, {"length": 3.0, "depth": 1.4})
    assert keep_off_carriageways([o], cw) == [o]
    assert not _outline(o).intersects(shapely.union_all(cw.polys))


def test_a_pinhole_between_swept_roads_is_no_free_spot():
    import shapely
    from omniabus_importer.roadside import Carriageways
    roads = [([[11.033441443, -11.498677655], [7.220194399, -8.14610722], [-3.439665175, -7.023082984],
               [-15.382676111, -7.786119365], [-22.354183918, -5.639974849], [-28.474641627, -6.049763926]], 3.214991336),
             ([[4.573281486, -5.08236466], [2.60766471, -2.466736418], [-5.635801081, 2.298194328],
               [-8.138433426, 8.389989162], [-10.189826253, 11.504590064], [-9.405338261, 21.674409777]], 1.538550608),
             ([[-22.42714958, 9.352691033], [-12.098373914, 8.685200337], [-7.741428741, 4.995194435],
               [-3.653765613, 4.795079801], [0.874789222, 5.53933719], [4.594300747, 10.193385436]], 3.133271135),
             ([[2.206959456, 4.488885177], [-0.875078948, 8.485331559], [-7.991532838, 10.648957061],
               [-16.401661407, 9.569935975]], 4.834693723)]
    cw = Carriageways([])
    cw.polys = [shapely.LineString(p).buffer(w, join_style="mitre", mitre_limit=3.0) for p, w in roads]
    cw.tree = shapely.STRtree(cw.polys)
    q = cw.clear_box((-8.055452287, 3.052061544), 1.967686326, 1.8, 0.45)
    assert q is not None and math.hypot(q[0] + 8.055452287, q[1] - 3.052061544) < 3.0
