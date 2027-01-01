"""The carriageways tile_build hands to the decks: from road lines through the junctions."""

import numpy as np

from omniabus_importer import tile_build as tb
from omniabus_importer.junctions import RoadLine, build_junctions
from omniabus_importer.road_profile import road_profile


def _line(nodes, xz, y, **tags):
    a, b = np.array(xz, float)
    n = int(np.linalg.norm(b - a) / 2)
    pts = a + (b - a) * np.linspace(0, 1, n + 1)[:, None]
    return RoadLine(nodes, np.array([a, b]), pts, np.full(len(pts), y), road_profile({"highway": "residential", **tags}))


def test_ribbons_stop_at_the_junctions_and_keep_a_possible_width():
    lines = [_line([1, 2], [(-60, 0), (0, 0)], 5.0), _line([2, 3], [(0, 0), (60, 0)], 5.0),
             _line([2, 4], [(0, 0), (0, 60)], 5.0), _line([8, 9], [(-60, 200), (60, 200)], 5.0, width="900")]
    layout = build_junctions(lines)
    assert layout.junctions
    roads = tb._road_surfaces(lines, layout)
    for ln, half in zip(roads.lines, roads.half):
        assert half <= tb.MAX_HALF_WIDTH
        assert all(ln.intersection(j.polygon).length < 0.1 for j in layout.junctions)
    at = np.array([[0.0, 0.0], [30.0, 0.0], [0.0, 200.0], [30.0, 100.0]])
    assert roads.on(at, np.full(4, 5.0), 0.75).tolist() == [True, True, True, False]
    assert not roads.on(at, np.full(4, 9.0), 0.75).any()
