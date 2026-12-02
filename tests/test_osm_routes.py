import pytest

from omniabus_importer.osm_routes import Route, RouteNotFound, find_routes
from conftest import LAT0, LON0, make_town


def test_find_routes_chains_ways_and_collects_stops(town):
    (r,) = find_routes(town, "99")
    assert (r.relation_id, r.ref, r.tags["operator"]) == (500, "99", "Test Linien")
    assert r.name == "Bus 99: Alpha => Beta"
    assert r.way_ids == [100, 101]
    assert r.gaps == 0
    assert len(r.points) == 5  # shared node 3 is not duplicated
    assert [s.name for s in r.stops] == ["Alpha", "Beta"]
    assert [s.osm_id for s in r.stops] == [20, 21]
    assert r.point_ways == [100, 100, 100, 101, 101]
    assert 590 < r.length_m() < 610  # 600 m of road


def test_find_routes_accepts_ref_lists(town):
    assert len(find_routes(town, ["99", "nope"])) == 1


def test_unknown_ref_or_operator_raises(town):
    with pytest.raises(RouteNotFound):
        find_routes(town, "1234")
    with pytest.raises(RouteNotFound):
        find_routes(town, "99", operator="Other Operator")
    with pytest.raises(RouteNotFound):
        find_routes(town, "99", route_type="tram")


def test_operator_filter_is_case_insensitive_substring(town):
    assert len(find_routes(town, "99", operator="test lin")) == 1


def test_bbox_filters_by_stops(town):
    inside = (LON0 - 0.01, LAT0 - 0.01, LON0 + 0.01, LAT0 + 0.01)
    far = (LON0 + 1, LAT0 + 1, LON0 + 2, LAT0 + 2)
    assert len(find_routes(town, "99", bbox=inside)) == 1
    with pytest.raises(RouteNotFound, match="inside the given area"):
        find_routes(town, "99", bbox=far)


def test_way_direction_is_flipped_to_match(osm, tmp_path):
    make_town(osm)
    # Reverse way 101 (5 -> 4 -> 3): the route must still chain 1-2-3-4-5.
    osm.ways = [w for w in osm.ways if w.id != 101]
    osm.way(101, [5, 4, 3], highway="secondary")
    (r,) = find_routes(osm.write(tmp_path / "rev.osm.pbf"), "99")
    assert r.gaps == 0
    lons = [p[0] for p in r.points]
    assert lons == sorted(lons), "polyline must run west to east without a jump back"


def test_disconnected_ways_count_as_a_gap(osm, tmp_path):
    make_town(osm)
    osm.relations.clear()
    osm.relation(501, [("w", 100, ""), ("w", 102, "")], type="route", route="bus", ref="7")
    (r,) = find_routes(osm.write(tmp_path / "gap.osm.pbf"), "7")
    assert r.gaps == 1
    assert r.way_ids == [100, 102]


def test_missing_way_counts_as_a_gap_and_is_skipped(osm, tmp_path):
    make_town(osm)
    osm.relations.clear()
    osm.relation(502, [("w", 100, ""), ("w", 9999, ""), ("w", 101, "")], type="route", route="bus", ref="8")
    (r,) = find_routes(osm.write(tmp_path / "miss.osm.pbf"), "8")
    assert r.gaps == 1
    assert r.way_ids == [100, 101]


def test_non_route_relations_and_non_travel_roles_are_ignored(osm, tmp_path):
    make_town(osm)
    osm.relations.clear()
    osm.relation(503, [("w", 100, "platform")], type="route", route="bus", ref="9")
    osm.relation(504, [("w", 100, "")], type="multipolygon", route="bus", ref="9")
    (r,) = find_routes(osm.write(tmp_path / "roles.osm.pbf"), "9")
    assert r.relation_id == 503
    assert r.way_ids == []  # "platform" is not a travel way
    assert r.points == []


def test_empty_route_geometry():
    r = Route(1, "x", "", {})
    assert r.length_m() == 0.0
