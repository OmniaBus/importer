"""tools/tunnel_scan.py: the per-piece issues and the dump ground (the cell scan itself needs real
data and runs outside the tests)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from omniabus_importer import structures as st
from omniabus_importer.geo import EnuFrame

_spec = importlib.util.spec_from_file_location("tunnel_scan", Path(__file__).parent.parent / "tools" / "tunnel_scan.py")
ts = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ts)


def _tube(pts, y, width=9.0, height=5.5, ps=True, pe=True, carries=st.ROAD):
    return st.Tube(1, st.ARCHED, carries, 0, np.asarray(pts, float), np.asarray(y, float), width, height, ps, pe)


def flat(h):
    return lambda x, z: np.full(np.shape(x), float(h))


def test_a_buried_tube_has_no_issue_and_one_out_of_the_ground_has():
    pts = [[x, 0.0] for x in np.arange(0.0, 301.0, 10.0)]
    buried = _tube(pts, np.zeros(len(pts)))
    issues, m = ts._issues(buried, flat(10.0), np.array([pts[0], pts[-1]]), False)
    assert issues == {} and m["roof_above_max"] < 0
    issues, m = ts._issues(buried, flat(5.0), np.array([pts[0], pts[-1]]), False)
    assert issues["roof_above_surface"] == pytest.approx(1.0)  # 5.5 + shell 0.5 over a 5 m ground
    assert m["above_length"] == pytest.approx(200.0)  # points 50..250 m: beyond the 40 m portal zones
    # A covered road at grade is buried by the fill on purpose; near a portal it rises by design.
    assert "roof_above_surface" not in ts._issues(buried, flat(5.0), np.zeros((0, 2)), True)[0]
    short = _tube(pts[:5], np.zeros(5))
    assert "roof_above_surface" not in ts._issues(short, flat(0.0), np.array([pts[0], pts[4]]), False)[0]


def test_steep_and_step_and_deep():
    steep = _tube([[0, 0], [10, 0], [20, 0]], [0.0, 2.0, 4.0])
    assert ts._issues(steep, flat(100.0), np.zeros((0, 2)), False)[0]["steep"] == pytest.approx(0.2)
    # A piece of one step at a cut (a merged tube changing what it holds) is a step, not a defect.
    step = _tube([[0, 0], [2, 0]], [0.0, 2.0], ps=False, pe=True)
    issues = ts._issues(step, flat(100.0), np.zeros((0, 2)), False)[0]
    assert "step" in issues and not ts.defect({"issues": issues})
    assert ts.defect({"issues": {"steep": 0.2}}) and not ts.defect({"issues": {"deep": 80.0}})
    # A straight tube 10 m long has two points, too: steep is steep there.
    ramp = _tube([[0, 0], [10, 0]], [0.0, 2.0], ps=True, pe=False)
    assert "steep" in ts._issues(ramp, flat(100.0), np.zeros((0, 2)), False)[0]
    deep = _tube([[0, 0], [100, 0]], [0.0, 0.0])
    assert ts._issues(deep, flat(100.0), np.zeros((0, 2)), False)[0]["deep"] == pytest.approx(94.0)


def test_scan_tubes_lists_every_piece_with_its_place():
    frame = EnuFrame(14.3, 48.3)
    way = st.StructureWay(1, st.ROAD, [1, 2], np.array([[0.0, 0.0], [100.0, 0.0]]), np.zeros(2), 4.0, -1,
                          {"highway": "primary", "name": "X"}, False, "tunnel")
    culvert = st.Tube(2, st.PIPE, st.WATER, 0, np.array([[0.0, 50.0], [10.0, 50.0]]), np.zeros(2), 1.0, 1.0)
    out = ts.scan_tubes([way], [_tube([[0, 0], [100, 0]], [0.0, 0.0]), culvert], flat(20.0), frame)
    (p,) = out["pieces"]  # culverts left out
    assert p["osm_id"] == 1 and p["way"]["name"] == "X" and p["issues"] == {}
    assert p["mid"][0] == pytest.approx(48.3, abs=1e-3) and p["mid"][1] == pytest.approx(14.3, abs=2e-3)


def test_chunk_ground_matches_the_ground_it_was_taken_from():
    way = st.StructureWay(1, st.ROAD, [1, 2], np.array([[0.0, 0.0], [100.0, 30.0]]), np.zeros(2), 4.0, -1, {},
                          False, "tunnel")

    def ground(x, z):
        return 300.0 + 0.05 * np.asarray(x) - 0.02 * np.asarray(z)
    chunks = ts._ground_chunks([way], ground)
    g = ts.ChunkGround(chunks)
    x, z = np.array([0.3, 55.5, 120.0, -40.2]), np.array([0.7, 12.25, 60.0, -30.0])
    assert np.allclose(g(x, z), ground(x, z), atol=1e-3)
    with pytest.raises(ValueError):
        g(np.array([5000.0]), np.array([0.0]))  # outside the dump


def test_compare_matches_a_defect_whose_worst_point_moved(tmp_path, capsys):
    def run(name, at):
        piece = dict(osm_id=7, carries="rail", way=None, width=9.0, height=5.6, portals=[False, True],
                     at=at, mid=[48.2814, 14.2814], ends=[[48.28, 14.28], [48.283, 14.283]], floor=[0, 1],
                     length=322.5, issues={"roof_above_surface": 0.5}, in_cell=True)
        f = tmp_path / name
        f.write_text(json.dumps({"cell": "11/1105/709", "pieces": [piece]}))
        return str(f)
    b, a = run("b.json", [48.2816, 14.2816]), run("a.json", [48.2812, 14.2812])
    ts.main(["compare", "--before", b, "--after", a])
    out = capsys.readouterr().out
    assert "gone: 0, new: 0, in both: 1" in out


def test_compare_matches_a_piece_cut_differently(tmp_path, capsys):
    def run(name, ends, mid):
        piece = dict(osm_id=7, carries="rail", way=None, width=9.0, height=5.6, portals=[False, True],
                     at=[48.2814, 14.2814], mid=mid, ends=ends, floor=[0, 1], length=700.0,
                     issues={"roof_above_surface": 0.5}, in_cell=True)
        f = tmp_path / name
        f.write_text(json.dumps({"cell": "11/1105/709", "pieces": [piece]}))
        return str(f)
    # 714 m before, the first 500 m of it after (middle 107 m further on)
    b = run("b.json", [[48.2790, 14.2790], [48.2850, 14.2860]], [48.2820, 14.2825])
    a = run("a.json", [[48.2790, 14.2790], [48.2832, 14.2839]], [48.2811, 14.2815])
    ts.main(["compare", "--before", b, "--after", a])
    assert "gone: 0, new: 0, in both: 1" in capsys.readouterr().out


def test_compare_does_not_call_a_split_piece_new(tmp_path, capsys):
    def piece(ends, mid):
        return dict(osm_id=7, carries="rail", way=None, width=9.0, height=5.6, portals=[False, False],
                    at=mid, mid=mid, ends=ends, floor=[0, 1], length=300.0,
                    issues={"roof_above_surface": 0.5}, in_cell=True)

    def run(name, pieces):
        f = tmp_path / name
        f.write_text(json.dumps({"cell": "11/1105/709", "pieces": pieces}))
        return str(f)
    whole = piece([[48.2790, 14.2790], [48.2830, 14.2840]], [48.2810, 14.2815])
    halves = [piece([[48.2790, 14.2790], [48.2810, 14.2815]], [48.2800, 14.28025]),
              piece([[48.2810, 14.2815], [48.2830, 14.2840]], [48.2820, 14.28275])]
    ts.main(["compare", "--before", run("b.json", [whole]), "--after", run("a.json", halves)])
    assert "gone: 0, new: 0, in both: 2" in capsys.readouterr().out
    ts.main(["compare", "--before", run("b2.json", halves), "--after", run("a2.json", [whole])])
    assert "gone: 0, new: 0, in both: 1" in capsys.readouterr().out
