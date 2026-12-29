"""route_pieces.split_lonlat: route polylines split at tile edges in WGS84 (ADR 0019 §4.8)."""

import numpy as np
import pytest

from omniabus_importer.geo import EnuFrame
from omniabus_importer.grid import TileId, tile_lon
from omniabus_importer.osm_routes import Route, ServedStop
from omniabus_importer.route_pieces import (MIN_PIECE_LENGTH, _length, place_stops, split_lonlat, stitch,
                                            stops_of_pieces)
from conftest import _lonlat

# A 2 x 2 block of z17 tiles; the helper frame sits on their common corner.
Z = 17
TILES = [TileId(Z, x, y) for x in (70741, 70742) for y in (45398, 45399)]
CORNER_LON, CORNER_LAT = TILES[3].corners()[0]  # NW corner of (70742, 45399) = the shared corner
WORK = EnuFrame(CORNER_LON, CORNER_LAT, 0.0)


def _route(*xz):
    """lon/lat of points given as Godot x (east), z (south) metres from the corner."""
    lon, lat, _ = WORK.godot_to_geodetic(np.array([[x, 0.0, z] for x, z in xz], float))
    return list(zip(lon, lat))


def _ids(pieces):
    return [(p.tile.x, p.tile.y) for p in pieces]


def _check(pieces, pts):
    """Pieces chain up (identical split points), keep every source vertex and lie in their tile."""
    for a, b in zip(pieces, pieces[1:]):
        assert a.lonlat[-1] == b.lonlat[0] and a.edge_end and b.edge_start
    assert not pieces[0].edge_start and not pieces[-1].edge_end
    srcs = [s for k, p in enumerate(pieces) for s in (p.src if k == 0 else p.src[1:])]
    assert srcs == sorted(srcs) and set(range(len(pts))) <= set(srcs)
    for p in pieces:
        w, s, e, n = p.tile.bounds()
        for lon, lat in p.lonlat[1:-1]:
            assert w <= lon <= e and s <= lat <= n
        assert _length(p.lonlat) >= MIN_PIECE_LENGTH


def test_split_straight_east_west():
    pts = _route((-100, -50), (100, -50))  # north of the corner: west tile -> east tile
    pieces = split_lonlat(pts, Z)
    assert _ids(pieces) == [(70741, 45398), (70742, 45398)]
    assert pieces[0].lonlat[-1][0] == tile_lon(70742, Z)  # exactly on the meridian
    assert pieces[0].src == [0, 0] and pieces[1].src == [0, 1]
    _check(pieces, pts)


def test_split_north_south_with_reentry():
    pts = _route((50, -100), (50, 100), (50, -80))  # south, then back north
    pieces = split_lonlat(pts, Z)
    assert _ids(pieces) == [(70742, 45398), (70742, 45399), (70742, 45398)]
    assert pieces[1].src == [0, 1, 1]  # turn vertex 1 lives in the middle piece
    _check(pieces, pts)


def test_split_vertex_exactly_on_edge_makes_no_tiny_piece():
    edge = WORK.to_godot(CORNER_LON, CORNER_LAT + 0.0005)[0]
    pts = _route((-100, -60), (edge, -60), (100, -60))
    pts[1] = (CORNER_LON, pts[1][1])
    pieces = split_lonlat(pts, Z)
    assert len(pieces) == 2 and pieces[0].lonlat[-1] == pts[1]
    _check(pieces, pts)


def test_split_through_corner_merges_the_clipped_piece():
    """A diagonal through (almost) the shared corner clips a third tile for a few mm only."""
    pts = _route((-100 + 0.002, -100), (100 + 0.002, 100))
    pieces = split_lonlat(pts, Z)
    assert 2 <= len(pieces) <= 3
    assert pieces[0].lonlat[0] == pts[0] and pieces[-1].lonlat[-1] == pts[-1]
    for a, b in zip(pieces, pieces[1:]):
        assert a.lonlat[-1] == b.lonlat[0]
    assert all(_length(p.lonlat) >= MIN_PIECE_LENGTH for p in pieces)


def test_split_tiny_first_and_last_pieces():
    pieces = split_lonlat(_route((-0.01, -50), (100, -50)), Z)  # starts 1 cm west of the edge
    assert _ids(pieces) == [(70742, 45398)] and pieces[0].src[0] == 0 and not pieces[0].edge_start
    pieces = split_lonlat(_route((-100, -50), (0.01, -50)), Z)  # ends 1 cm east of the edge
    assert _ids(pieces) == [(70741, 45398)] and pieces[0].src[-1] == 1 and not pieces[0].edge_end
    # Starts 1 cm NW of the shared corner: clips two tiles for ~1 cm each before the third.
    pts = _route((-0.007, -0.007), (0.007, 0.007), (80, 80))
    pieces = split_lonlat(pts, Z)
    assert _ids(pieces) == [(70742, 45399)]
    assert pieces[0].lonlat[0] == pts[0] and pieces[0].lonlat[-1] == pts[-1]


def test_split_is_independent_of_neighbouring_points():
    """The split point depends only on the segment: a longer route gives the same point."""
    a = split_lonlat(_route((-100, -50), (100, -50)), Z)
    b = split_lonlat(_route((-300, -50), (-100, -50), (100, -50), (100, 300)), Z)
    assert a[0].lonlat[-1] in [p.lonlat[-1] for p in b]


def test_short_or_empty_routes():
    assert split_lonlat([], Z) == [] and split_lonlat(_route((1, 1)), Z) == []
    (p,) = split_lonlat(_route((10, 10), (20, 20)), Z)
    assert (p.tile.x, p.tile.y) == (70742, 45399) and not p.edge_start and not p.edge_end


def _tile_json(pieces_by_tile):
    return {k: {"routes": v} for k, v in pieces_by_tile.items()}


def test_stitch_follows_matching_end_points_across_frames():
    pts = _route((-100, -50), (100, -50), (100, 60))
    pieces = split_lonlat(pts, Z)
    tiles, seqs = {}, {}
    for p in pieces:
        f = p.tile.frame()
        xyz = f.to_godot(*np.array(p.lonlat).T)
        seq = seqs.get(str(p.tile), 0)
        seqs[str(p.tile)] = seq + 1
        tiles.setdefault(str(p.tile), []).append({"osm_relation": 7, "seq": seq, "points": xyz.tolist(),
                                                  "lane_offsets": [0.0] * len(xyz)})
    chain = stitch(_tile_json(tiles), 7, str(pieces[0].tile))
    assert [c["tile"] for c in chain] == [str(p.tile) for p in pieces]
    assert max(c["gap"] for c in chain) < 1e-6
    whole = np.vstack([c["points"] for c in chain])
    anchor = pieces[0].tile.frame().to_godot(*np.array(pts).T)
    assert np.linalg.norm(whole[-1] - anchor[-1]) < 1e-6
    # A missing middle tile ends the chain there.
    del tiles[str(pieces[1].tile)]
    assert len(stitch(_tile_json(tiles), 7, str(pieces[0].tile))) == 1


def test_stitch_needs_the_start_piece():
    with pytest.raises(StopIteration):
        stitch({"17/1/1": {"routes": []}}, 7, "17/1/1")


def _tiles_of(routes_by_piece):
    tiles, seqs = {}, {}
    for rel, pieces in routes_by_piece:
        for p in pieces:
            xyz = p.tile.frame().to_godot(*np.array(p.lonlat).T)
            seq = seqs.get((str(p.tile), rel), 0)
            seqs[(str(p.tile), rel)] = seq + 1
            tiles.setdefault(str(p.tile), {"routes": [], "stops": []})["routes"].append(
                {"osm_relation": rel, "seq": seq, "points": xyz.tolist(), "lane_offsets": [0.0] * len(xyz)})
    return tiles


def test_stitch_drives_into_the_neighbour_before_turning_back():
    """Out and back over a tile edge: at the edge the return piece in the same tile starts at the
    same point, but the route goes on into the neighbour first."""
    pts = _route((-100, -50), (100, -50), (-80, -50))
    pieces = split_lonlat(pts, Z)
    assert len(pieces) == 3 and pieces[0].tile == pieces[2].tile
    chain = stitch(_tiles_of([(7, pieces)]), 7, str(pieces[0].tile))
    assert [(c["tile"], c["seq"]) for c in chain] == [(str(pieces[0].tile), 0), (str(pieces[1].tile), 0),
                                                       (str(pieces[0].tile), 1)]


def test_variant_starts_a_circular_line_at_its_beginning():
    from omniabus_importer.route_pieces import variant
    pts = _route((10, 10), (150, 10), (150, 150), (10, 150), (10, 12))  # a loop inside one tile
    tiles = _tiles_of([(9, split_lonlat(pts, Z))])
    (key,) = tiles
    stop = WORK.godot_to_geodetic(np.array([[30.0, 0.0, 6.0]]))  # kerb beside the first segment
    f = TileId.parse(key).frame()
    tiles[key]["stops"] = [{"osm_id": 1, "name": "A", "position": f.to_godot(stop[0][0], stop[1][0]).tolist()}]
    v = variant(tiles, 9, [1])
    assert v["length_m"] == pytest.approx(140 * 3 + 138, abs=1)


def test_a_segment_over_the_antimeridian_is_refused():
    with pytest.raises(ValueError, match="antimeridian"):
        split_lonlat([(179.999, 0.1), (-179.999, 0.1)], 14)


def test_tiles_near_the_poles_do_not_fail():
    assert [p.tile.y for p in split_lonlat([(10.0, -89.9999999), (10.0, -89.99)], 14)] == [16383]


def test_spawn_direction_stays_in_its_run():
    from omniabus_importer.tile_build import _run_direction
    pts = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [50, 0, 50], [50, 0, 60], [50, 0, 70]], float)
    run = np.array([0, 0, 0, 1, 1, 1])
    assert np.allclose(_run_direction(pts, run, 0), [2, 0, 0])  # not across the gap into run 1
    assert np.allclose(_run_direction(pts, run, 2), [2, 0, 0])  # at the run's end: from behind
    assert np.allclose(_run_direction(pts, run, 3), [0, 0, 20])


def _served_route(points, stops, breaks=()):
    """A Route through `points` with served stops (key, name, point, platform key, platform point), all in metres."""
    def at(p):
        return _lonlat(*p)[::-1]
    r = Route(1, "1", "", {}, points=[_lonlat(*p) for p in points], breaks=list(breaks))
    r.served = [ServedStop(k, n, at(p), pk, at(pp) if pp else None) for k, n, p, pk, pp in stops]
    return r


def test_place_stops_side_per_direction():
    """One stop node serves both directions; each relation lists its own platform."""
    out = _served_route([(0, 0), (500, 0)], [(7, "A", (200, 0), 8, (200, -5))])
    back = _served_route([(500, 0), (0, 0)], [(7, "A", (200, 0), 9, (200, 5))])
    wrong = _served_route([(500, 0), (0, 0)], [(7, "A", (200, 0), 8, (200, -5))])
    assert [e for _s, e in place_stops(out, {})[0]] == [[7, 8, "right"]]
    assert [e for _s, e in place_stops(back, {})[0]] == [[7, 9, "right"]]
    assert [e for _s, e in place_stops(wrong, {})[0]] == [[7, 8, "left"]]


def test_place_stops_falls_back_to_a_platform_of_the_name_on_the_right():
    r = _served_route([(0, 0), (500, 0)], [(7, "A", (200, 0), 0, None), (6, "", (300, 0), 0, None)])

    def names(**at):
        return {"A": [(int(k[1:]), _lonlat(*p)[::-1]) for k, p in at.items()], "": [(5, _lonlat(300, -3)[::-1])]}

    def first(platforms):
        return place_stops(r, platforms)[0][0][1]

    assert first(names(p1=(200, 4), p2=(215, -4), p3=(230, -4))) == [7, 2, "right"], "the nearest on the right"
    assert first(names(p1=(200, 4))) == [7, 0, "right"], "left of the bus: not its platform"
    assert first(names(p1=(245, -4))) == [7, 0, "right"], "more than 40 m away"
    assert place_stops(r, names())[0][1][1] == [6, 0, "right"], "an unnamed stop matches no name"
    assert first(names(p7=(200, 0), p2=(200, -4))) == [7, 2, "right"], "the stop itself is not its platform"
    assert first(names(p7=(200, 0))) == [7, 0, "right"]


def test_a_stop_just_before_the_next_chain_is_on_that_chain():
    """A gap of 20 m: the chains' end and start are the same distance along the route, but not the same place."""
    r = _served_route([(0, 0), (300, 0), (320, 0), (900, 0)], [(1, "", (318, 0), 0, None)], breaks=[2])
    got = {k: [(round(s), e[0]) for s, e in v] for k, v in place_stops(r, {}).items()}
    assert got == {0: [], 2: [(0, 1)]}


def test_place_stops_skips_stops_away_from_the_route_and_splits_at_gaps():
    pts = [(0, 0), (300, 0), (900, 0), (900, 300)]
    r = _served_route(pts, [(1, "", (0, 0), 0, None), (2, "", (300, 0), 0, None), (3, "", (600, 400), 0, None),
                            (4, "", (900, 0), 0, None), (5, "", (900, 300), 0, None)], breaks=[2])
    got = {k: [(round(s, -1), e[0]) for s, e in v] for k, v in place_stops(r, {}).items()}
    assert got == {0: [(0, 1), (300, 2)], 2: [(0, 4), (300, 5)]}, "3 is on a missing way"


def test_stops_go_to_the_piece_that_passes_them():
    tile = TILES[0]
    west, _s, east, _n = tile.bounds()
    lat = tile.centre()[1]
    lonlat = [(west - 0.001, lat), (east + 0.001, lat)]
    pieces = split_lonlat(lonlat, Z)
    assert len(pieces) == 3
    r = Route(1, "1", "", {}, points=lonlat)
    r.served = [ServedStop(i, "", (lat, lon), 0, None)
                for i, lon in enumerate((west - 0.001, west - 0.0002, west, west + 0.0002, east + 0.001))]
    got = stops_of_pieces(pieces, place_stops(r, {})[0])
    assert [[e[0] for e in es] for es in got] == [[0, 1, 2], [3], [4]]
    assert stops_of_pieces([], []) == []
