import numpy as np
import pytest

from omniabus_importer.stop_match import Track, match_stops, side_of
from conftest import _lonlat


def ll(*xy):
    """(lat, lon) in degrees of points given in metres east / north."""
    return [_lonlat(x, y)[::-1] for x, y in xy]


def test_track_length_skips_the_jump_between_chains():
    t = Track([ll((0, 0), (300, 0)), ll((900, 0), (900, 200))])
    assert t.length == pytest.approx(500, abs=2)
    assert t.breaks == [pytest.approx(300, abs=2)]


def test_stops_project_onto_the_route():
    t = Track([ll((0, 0), (300, 0), (300, 400))])
    m = match_stops(t, ll((-20, 3), (150, -4), (296, 200), (300, 450)), [None] * 4)
    assert [round(p.s, -1) for p in m] == [0, 150, 500, 700]
    assert [p.in_order for p in m] == [True] * 4
    assert m[1].distance == pytest.approx(4, abs=0.1)
    assert m[3].distance == pytest.approx(50, abs=0.5)


def test_a_street_driven_twice_keeps_the_stop_order():
    """Out and back on one street: the same place is passed twice."""
    t = Track([ll((0, 0), (1000, 0), (0, 0))])
    m = match_stops(t, ll((0, 0), (200, 0), (1000, 0), (200, 0), (0, 0)), [None] * 5)
    assert [round(p.s, -1) for p in m] == [0, 200, 1000, 1800, 2000]


def test_the_platform_on_the_right_picks_the_pass():
    """Only the pass back has the platform on the right of travel."""
    t = Track([ll((0, 0), (1000, 0), (0, 0))])
    stop, north, south = ll((200, 0), (200, 6), (200, -6))
    assert round(match_stops(t, [stop], [north])[0].s, -1) == 1800
    assert round(match_stops(t, [stop], [south])[0].s, -1) == 200


def test_circular_line_ends_at_its_end():
    t = Track([ll((0, 0), (400, 0), (400, 400), (0, 400), (0, 0))])
    m = match_stops(t, ll((0, 0), (400, 200), (0, 0)), [None] * 3)
    assert [round(p.s, -1) for p in m] == [0, 600, 1600]


def test_stops_against_the_route_are_out_of_order():
    t = Track([ll((0, 0), (1000, 0))])
    m = match_stops(t, ll((800, 0), (100, 0)), [None] * 2)
    assert [p.in_order for p in m] == [True, False]
    assert [round(p.s, -1) for p in m] == [800, 100], "the nearest place is still reported"


def test_side():
    t = Track([ll((0, 0), (300, 0), (300, 300))])
    right, left, around = ll((150, -5), (150, 5), (306, 150))
    assert side_of(t, 150.0, right) == "right"
    assert side_of(t, 150.0, left) == "left"
    assert side_of(t, 450.0, around) == "right"
    assert side_of(t, 450.0, ll((294, 150))[0]) == "left"
    assert side_of(t, 150.0, ll((150, 0))[0]) == "right", "on the line: right-hand traffic"
    # Outside the corner both segments see the platform on the same side.
    assert side_of(t, 298.0, ll((304, -4))[0]) == "right"


def test_no_route_or_no_stops():
    assert match_stops(Track([]), ll((0, 0)), [None]) is None
    assert match_stops(Track([ll((0, 0))]), ll((0, 0)), [None]) is None
    assert match_stops(Track([ll((0, 0), (10, 0))]), [], []) == []


def test_track_point_interpolation():
    t = Track([ll((0, 0), (100, 0), (100, 100))])
    lat, lon = t.at(np.array([50.0, 150.0, 1e9]))
    want = np.array(ll((50, 0), (100, 50), (100, 100)))
    assert np.abs(lat - want[:, 0]).max() < 1e-5 and np.abs(lon - want[:, 1]).max() < 1e-5


def test_a_few_metres_back_are_a_mapping_error_not_a_wrong_order():
    t = Track([ll((0, 0), (1000, 0))])
    m = match_stops(t, ll((500, 0), (488, 9), (900, 0)), [None] * 3)
    assert [p.in_order for p in m] == [True] * 3
    assert [round(p.s) for p in m] == pytest.approx([500, 488, 900], abs=2), "the places themselves are kept"
    assert not match_stops(t, ll((500, 0), (460, 0)), [None] * 2)[1].in_order


def test_equal_passes_tie_to_the_earlier_one():
    """A node the route passes twice, reached along different segments (float noise must not decide)."""
    t = Track([ll((0, 0), (333, 0.1), (700, 300), (333, 0.1), (100, -400))])
    m = match_stops(t, [ll((333, 0.1))[0]], [None])
    assert round(m[0].s, -1) == 330


@pytest.mark.parametrize("arm", [300, 333.3])
@pytest.mark.parametrize("x", range(10, 300, 11))
def test_both_passes_beside_a_turnaround_are_found(arm, x):
    """Out and back with one segment each way: rounding must not lose one of the two passes."""
    t = Track([ll((0, 0), (arm, 0), (0, 0))])
    m = match_stops(t, ll((x, 0), (arm, 0), (x, 0)), [None] * 3)
    assert [p.in_order for p in m] == [True] * 3
    assert [p.s for p in m] == pytest.approx([x, arm, 2 * arm - x], abs=1.5)
    hairpin = Track([ll((0, 0), (arm, 6), (0, 12))])  # the stop lies between the two arms
    m = match_stops(hairpin, ll((x, 6), (arm, 6), (x, 6)), [None] * 3)
    assert [p.in_order for p in m] == [True] * 3 and m[0].s < arm < m[2].s


def test_side_beside_a_turnaround_is_the_one_of_the_pass():
    t = Track([ll((0, 0), (200, 0), (0, 0))])
    south = ll((190, -5))[0]
    assert (side_of(t, 190.0, south), side_of(t, 210.0, south)) == ("right", "left")


def test_many_stops_are_projected_in_blocks(monkeypatch):
    line = ll(*[(10 * i, (i % 3) * 2) for i in range(60)])
    stops = ll(*[(7 * i, 3) for i in range(80)])
    whole = match_stops(Track([line]), stops, [None] * 80)
    monkeypatch.setattr("omniabus_importer.stop_match.BLOCK", 200)
    assert match_stops(Track([line]), stops, [None] * 80) == whole


@pytest.mark.parametrize("points", [[(0, 0), (300, 0)], [(20 * i, 0) for i in range(16)], [(0, 0), (299, 0), (300, 0)]])
def test_side_at_the_ends_of_the_route(points):
    t = Track([ll(*points)])
    for s in (0.0, 5.0, t.length - 5.0, t.length):
        x = 300 * s / t.length
        assert side_of(t, s, ll((x, -5))[0]) == "right" and side_of(t, s, ll((x, 5))[0]) == "left"
