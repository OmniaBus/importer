import numpy as np
from shapely.geometry import LineString, Polygon

from omniabus_importer.path_clip import clip_path, drivable_surface, overlap_area


def test_crossing_footway_is_cut_at_the_carriageway():
    road = LineString([(-50, 0), (50, 0)])
    drivable = drivable_surface([(road, 7.0)], [])
    path = np.array([[0.0, -10.0], [0.0, 10.0]])
    pieces = clip_path(path, drivable)
    assert len(pieces) == 2
    ends = sorted(float(abs(p[:, 1]).min()) for p in pieces)
    assert ends == [3.5, 3.5]


def test_path_beside_the_road_is_untouched():
    drivable = drivable_surface([(LineString([(-50, 0), (50, 0)]), 7.0)], [])
    path = np.array([[-20.0, 5.0], [20.0, 5.0]])
    pieces = clip_path(path, drivable)
    assert len(pieces) == 1 and np.allclose(pieces[0], path)


def test_junction_polygons_are_cut_out_too():
    drivable = drivable_surface([], [Polygon([(-5, -5), (5, -5), (5, 5), (-5, 5)])])
    pieces = clip_path(np.array([[-20.0, 0.0], [20.0, 0.0]]), drivable)
    assert len(pieces) == 2
    assert all(np.all(np.abs(p[:, 0]) >= 5 - 1e-6) for p in pieces)


def test_slivers_are_dropped():
    drivable = drivable_surface([(LineString([(-50, 0), (50, 0)]), 7.0)], [])
    assert clip_path(np.array([[0.0, -3.7], [0.0, 3.7]]), drivable) == []


def test_overlap_area_before_and_after():
    drivable = drivable_surface([(LineString([(-50, 0), (50, 0)]), 7.0)], [])
    path = np.array([[0.0, -10.0], [0.0, 10.0]])
    assert abs(overlap_area([(path, 2.0)], drivable) - 14.0) < 1e-6
    cut = [(p, 2.0) for p in clip_path(path, drivable)]
    assert overlap_area(cut, drivable) < 1e-6


def test_no_drivable_surface_keeps_everything():
    path = np.array([[0.0, 0.0], [5.0, 0.0]])
    assert clip_path(path, None)[0].shape == (2, 2)


def test_path_along_the_carriageway_edge_is_kept():
    drivable = drivable_surface([(LineString([(-50, 0), (50, 0)]), 7.0)], [])
    path = np.array([[0.0, 3.5], [20.0, 3.5]])
    assert len(clip_path(path, drivable)) == 1


def test_short_uncut_path_is_kept_but_short_leftovers_are_dropped():
    drivable = drivable_surface([(LineString([(-50, 0), (50, 0)]), 7.0)], [])
    stub = np.array([[0.0, 5.0], [0.5, 5.0]])
    assert len(clip_path(stub, drivable)) == 1
    pieces = clip_path(np.array([[0.0, 3.0], [0.0, 10.0]]), drivable)
    assert len(pieces) == 1 and pieces[0][:, 1].min() >= 3.5 - 1e-6


def test_path_crossing_two_roads_gives_ordered_pieces():
    roads = [(LineString([(-50, 0), (50, 0)]), 7.0), (LineString([(-50, 30), (50, 30)]), 7.0)]
    pieces = clip_path(np.array([[0.0, -20.0], [0.0, 50.0]]), drivable_surface(roads, []))
    assert [round(float(p[0, 1])) for p in pieces] == [-20, 4, 34]
