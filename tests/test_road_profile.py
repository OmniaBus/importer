from omniabus_importer.road_profile import road_profile, path_width


def test_two_way_residential_has_two_lanes_and_no_centre_line():
    p = road_profile({"highway": "residential"})
    assert p.lanes == 2 and not p.oneway
    assert p.width == 5.8
    assert p.markings == []  # Linz side streets usually have no centre line


def test_two_way_tertiary_gets_dashed_centre_line_in_the_middle():
    p = road_profile({"highway": "tertiary"})
    assert len(p.markings) == 1 and p.markings[0].dashed
    assert abs(p.markings[0].offset) < 1e-9


def test_oneway_single_lane_has_no_markings_and_edge_strips():
    p = road_profile({"highway": "residential", "oneway": "yes"})
    assert p.lanes == 1 and p.oneway and p.markings == []
    assert p.width == 2.9 + 1.0
    assert road_profile({"highway": "primary_link", "oneway": "yes"}).width == 3.25 + 1.0


def test_primary_four_lanes_solid_centre_and_dividers():
    p = road_profile({"highway": "primary", "lanes": "4"})
    centre = [m for m in p.markings if abs(m.offset) < 1e-9]
    assert len(centre) == 1 and not centre[0].dashed
    dashed = [m for m in p.markings if m.dashed]
    assert len(dashed) == 2  # one divider per direction
    assert sum(1 for m in p.markings if not m.dashed) == 3  # centre + two edge lines


def test_width_tag_wins_and_sidewalks_are_parsed():
    p = road_profile({"highway": "residential", "width": "7.5", "sidewalk": "both"})
    assert p.width == 7.5 and p.sidewalk_left and p.sidewalk_right
    p = road_profile({"highway": "residential", "sidewalk:both": "separate"})
    assert not p.sidewalk_left and not p.sidewalk_right


def test_paths():
    assert path_width({"highway": "footway"}) == 2.0
    assert path_width({"highway": "residential"}) is None
    assert road_profile({"highway": "footway"}) is None
