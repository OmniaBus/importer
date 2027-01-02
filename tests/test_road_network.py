import numpy as np
import pytest
import rasterio
import shapely
from rasterio.transform import from_origin

from omniabus_importer import structures as st
from omniabus_importer.profile_solve import JunctionArm, JunctionSpec, planar_cap
from omniabus_importer.road_network import GROUND_BELOW_ROAD, NetWay, RoadNetwork, carve, carve_under_bridges
from omniabus_importer.tile_build import Terrain, _lines_bbox, _path_tunnel_level
from conftest import LAT0, LON0, RegionView, build_town_region


def _ditch_terrain():
    h = np.zeros((60, 60), np.float32)
    h[:, 25:35] = -8.0  # a cutting running north-south, x = 0..20 m
    return Terrain(h, 2.0, -50.0, -50.0)


def test_joined_ways_meet_at_the_same_height():
    t = Terrain(np.random.default_rng(1).normal(0, 2, (60, 60)).astype(np.float32), 2.0, -50.0, -50.0)
    a = NetWay(1, [10, 11], np.array([[-30.0, 0.0], [0.0, 0.0]]), 3.0, False)
    b = NetWay(2, [11, 12], np.array([[0.0, 0.0], [0.0, -30.0]]), 5.0, False)
    net = RoadNetwork([a, b], t, 0.1)
    _, ya = net.profile(a)
    _, yb = net.profile(b)
    assert abs(ya[-1] - yb[0]) < 1e-9


def test_bridge_split_into_two_ways_spans_the_ditch():
    t = _ditch_terrain()
    ways = [
        NetWay(1, [1, 2], np.array([[-40.0, 0.0], [-10.0, 0.0]]), 3.0, False),
        NetWay(2, [2, 3], np.array([[-10.0, 0.0], [10.0, 0.0]]), 3.0, True),
        NetWay(3, [3, 4], np.array([[10.0, 0.0], [30.0, 0.0]]), 3.0, True),
        NetWay(4, [4, 5], np.array([[30.0, 0.0], [45.0, 0.0]]), 3.0, False),
    ]
    net = RoadNetwork(ways, t, 0.1)
    for w in ways[1:3]:
        _, y = net.profile(w)
        assert y.min() > -1.0, "bridge decks must not drop into the ditch"


def test_profile_is_smoothed_over_a_sharp_step():
    h = np.zeros((60, 60), np.float32)
    h[:, 30:] = 3.0  # 3 m step across the road at x = 10
    t = Terrain(h, 2.0, -50.0, -50.0)
    w = NetWay(1, [1, 2], np.array([[-40.0, 0.0], [50.0, 0.0]]), 3.0, False, rank=3)  # a residential street
    net = RoadNetwork([w], t, 0.1)
    pts, y = net.profile(w)
    grade = np.abs(np.diff(y)) / np.linalg.norm(np.diff(pts, axis=0), axis=1)
    # A wall in the terrain is no road surface: the road ramps over it within about one smoothing
    # length either side instead of following it.
    assert grade.max() < 0.2, f"max grade {grade.max():.2f}"
    # A smoothed step must not dip before it climbs (or crest after it).
    assert -0.1 <= y.min() and y.max() <= 3.1 + 0.1


def test_carve_flattens_terrain_under_the_road():
    h = np.zeros((40, 40), np.float32)
    h[:, :20] = 2.0  # slope across the road: left side 2 m higher
    t = Terrain(h, 2.0, -40.0, -40.0)
    pts = np.column_stack([np.zeros(30), np.arange(-30.0, 30.0, 2.0)])  # road along z at x = 0
    ys = np.full(30, 1.1)
    carve(t, [(pts, ys, 3.0)], lift=0.1)
    under = t.sample(np.array([-2.0, 0.0, 2.0]), np.array([0.0, 0.0, 0.0]))
    assert np.all(np.abs(under - (1.1 - 0.1 - GROUND_BELOW_ROAD)) < 0.05), under


def test_ground_never_pokes_through_a_bridge_deck_but_the_gap_stays():
    h = np.zeros((40, 40), np.float32)
    h[:, :10] = 3.0   # an abutment slope higher than the deck
    h[:, 15:25] = -6.0  # the gap under the bridge
    t = Terrain(h, 2.0, -40.0, -40.0)
    pts = np.column_stack([np.arange(-30.0, 10.0, 2.0), np.zeros(20)])
    ys = np.full(20, 1.0)
    carve_under_bridges(t, [(pts, ys, 3.0)], clearance=0.5)
    under = t.sample(pts[:, 0], pts[:, 1])
    assert under.max() <= 0.5 + 1e-6
    assert t.sample(-6.0, 0.0) <= -5.9  # the gap is not filled


def test_cap_is_one_plane_tilted_like_the_roads_and_faces_up():
    # Two roads meeting at a node on a 6 % slope rising to the east (+x), a level side road.
    arms = [(np.array([1.0, 0.0]), 0.06), (np.array([-1.0, 0.0]), -0.06), (np.array([0.0, 1.0]), 0.0)]
    v, f = planar_cap(np.array([0.0, 0.0]), 10.0, arms, radius=4.0)
    assert np.allclose(v[:, 1], 10.0 + 0.06 * v[:, 0])
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    assert np.all(n[:, 1] > 0)


def test_cap_of_two_nearly_straight_ways_does_not_tilt_across():
    # Slightly different slopes on a slight bend must not become a steep cross slope.
    a = np.array([np.cos(0.1), np.sin(0.1)])
    arms = [(a, 0.021), (np.array([-1.0, 0.0]), -0.019)]
    v, _ = planar_cap(np.array([0.0, 0.0]), 0.0, arms, radius=3.0)
    assert np.abs(v[:, 1]).max() <= 0.021 * 3.0 + 1e-3


def test_cap_never_becomes_a_ramp_even_with_bad_slopes():
    # An implausible arm slope (e.g. from a broken profile) must not tilt the cap into a ramp.
    arms = [(np.array([1.0, 0.0]), 0.9), (np.array([0.0, 1.0]), -0.02), (np.array([-1.0, 0.0]), 0.01)]
    v, _ = planar_cap(np.array([0.0, 0.0]), 0.0, arms, radius=6.0)
    assert np.abs(v[:, 1]).max() <= 0.15 * 6.0 + 1e-9


def test_carve_keeps_the_ground_below_every_overlapping_road_regardless_of_order():
    t1 = Terrain(np.full((40, 40), 5.0, np.float32), 2.0, -40.0, -40.0)
    t2 = Terrain(np.full((40, 40), 5.0, np.float32), 2.0, -40.0, -40.0)
    pts = np.column_stack([np.zeros(20), np.arange(-20.0, 20.0, 2.0)])
    high = (pts, np.full(20, 2.0), 3.0)
    low = (pts + [1.0, 0.0], np.full(20, 1.5), 3.0)
    level = (pts, np.full(20, 1.8), 3.0)  # as deep inside as `high`: the lower of the two counts
    n1, n2 = (Terrain(np.full((40, 40), 5.0), 2.0, -40.0, -40.0) for _ in range(2))
    carve(t1, [high, low, level], lift=0.1, nearest=n1)
    carve(t2, [level, low, high], lift=0.1, nearest=n2)
    assert np.array_equal(t1.h, t2.h) and np.array_equal(n1.h, n2.h)
    assert float(t1.sample(0.0, 0.0)) <= 1.5 - 0.1 - GROUND_BELOW_ROAD + 1e-6


def test_the_ground_under_a_steep_road_follows_the_road_point_beside_it():
    # Seeweg, Linz: 17 % down to a stream and up again, 7.6 m wide. The carve takes the lowest road
    # point within the half width + FLAT_MARGIN, metres further downhill, so on the slopes the
    # ground lies up to a metre under the road; `nearest` tells which road a cell belongs to.
    s = np.arange(-40.0, 40.01, 2.0)
    pts, ys = np.column_stack([s, np.zeros(len(s))]), 0.17 * np.abs(s)
    t, near = (Terrain(np.full((80, 80), 3.0), 1.6, -63.0, -63.0) for _ in range(2))
    carve(t, [(pts, ys, 3.8)], 0.1, nearest=near)
    x, z = (a.ravel() for a in np.meshgrid(np.arange(-30.0, 30.1, 0.5), np.arange(-3.5, 3.6, 0.5)))
    road = 0.17 * np.abs(x)
    assert (road - t.sample(x, z)).max() > 0.9
    assert 0.0 < (road - near.sample(x, z)).min() and (road - near.sample(x, z)).max() < 0.5


@pytest.mark.parametrize("height", [2.6, 8.0])  # just over LEVELS; the Nibelungenbrücke
def test_a_road_under_a_bridge_end_keeps_its_ground(height):
    # Nibelungenbrücke, Linz: a wide approach ends at the abutment, a narrow road passes under
    # it. The cells they share lie deeper inside the approach, but the lower road is their ground.
    s = np.arange(-40.0, 40.01, 2.0)
    below = (np.column_stack([np.full(len(s), 2.0), s]), np.zeros(len(s)), 2.5)
    above = (np.column_stack([np.arange(-40.0, 0.01, 2.0), np.zeros(21)]), np.full(21, height), 8.0)
    x, z = (a.ravel() for a in np.meshgrid(np.arange(-0.5, 4.6, 0.5), np.arange(-20.0, 20.1, 0.5)))
    for roads in ([below, above], [above, below]):
        t, near = (Terrain(np.full((80, 80), 3.0), 1.6, -63.0, -63.0) for _ in range(2))
        carve(t, roads, 0.1, nearest=near)
        assert np.allclose(near.sample(x, z), -0.25)
        assert np.allclose(near.sample(np.arange(-30.0, -6.0), np.zeros(24)), height - 0.25)


def test_the_nearest_carve_of_a_level_road_is_the_carve_itself_shoulder_included():
    s = np.arange(-40.0, 40.01, 2.0)
    t, near = (Terrain(np.full((80, 80), 3.0), 1.6, -63.0, -63.0) for _ in range(2))
    weight = carve(t, [(np.column_stack([s, np.zeros(len(s))]), np.zeros(len(s)), 3.8)], 0.1, nearest=near)
    assert ((weight > 0.1) & (weight < 0.9)).any()
    assert np.array_equal(t.h, near.h)


def test_a_steep_road_split_into_two_ways_has_the_same_nearest_ground():
    s = np.arange(-40.0, 40.01, 2.0)
    pts, ys = np.column_stack([s, np.zeros(len(s))]), 0.19 * s + 8.0
    out = []
    for roads in ([(pts, ys, 3.8)], [(pts[20:], ys[20:], 3.8), (pts[:21], ys[:21], 3.8)]):
        t, near = (Terrain(np.full((80, 80), 3.0), 1.6, -63.0, -63.0) for _ in range(2))
        carve(t, roads, 0.1, nearest=near)
        out.append(near.h)
    assert np.array_equal(*out)
    x = np.arange(-30.0, 30.1, 0.5)
    assert np.abs(0.19 * x + 8.0 - 0.25 - Terrain(out[0], 1.6, -63.0, -63.0).sample(x, 0 * x)).max() < 0.25


def test_the_nearest_carve_gives_each_of_two_roads_at_different_heights_its_own_ground():
    s = np.arange(-40.0, 40.01, 2.0)
    low, high = ((np.column_stack([s, np.full(len(s), z)]), np.full(len(s), y), 3.0) for z, y in ((-3.2, 0.0), (3.2, 2.0)))
    for roads in ([low, high], [high, low]):
        t, near = (Terrain(np.full((80, 80), 3.0), 1.6, -63.0, -63.0) for _ in range(2))
        carve(t, roads, 0.1, nearest=near)
        x = np.arange(-30.0, 30.1, 0.5)
        assert np.allclose(near.sample(x, np.full(len(x), 2.0)), 1.75)  # the upper road's edge
        assert np.allclose(near.sample(x, np.full(len(x), -2.0)), -0.25)
        assert t.sample(x, np.full(len(x), 1.0)).max() < 0.0  # the lower road reaches under it


def test_a_steep_road_stays_layer_0_ground_all_the_way(town, tmp_path):
    """The Seeweg fault: on a steep road (19.5 % down and up again) single triangles lay LAYER0 above
    the carved terrain, left the ground as *_elevated_* and showed strips of bare ground."""
    path, n, px = tmp_path / "valley.tif", 400, 0.0001
    dx = (np.arange(n) + 0.5 - n / 2) * px * 74_100.0  # town metres east
    with rasterio.open(path, "w", driver="GTiff", width=n, height=n, count=1, dtype="float32", crs="EPSG:4326",
                       transform=from_origin(LON0 - n / 2 * px, LAT0 + n / 2 * px, px, px), nodata=-9999.0) as ds:
        ds.write(np.tile(300.0 + 0.195 * np.abs(dx), (n, 1)).astype(np.float32), 1)
    build_town_region(town, str(path), tmp_path / "r", samples=257)
    view = RegionView(tmp_path / "r")
    assert len(view.triangles("roads_elevated_")) == 0


def _track(xz):
    xz = np.array(xz, float)
    return xz, 2.0, 1, xz[[0, -1]]


def _underpass(road_layer=0, bridge=True, others=()):
    """A road (z = 0) under ten tracks on an embankment 6 m high that the terrain model shows as solid
    (a narrow one is taken for a wall and smoothed away)."""
    x = np.arange(-120.0, 121.0, 2.0)
    h = np.interp(np.abs(x), [25.0, 31.0], [6.0, 0.0])
    t = Terrain(np.tile(h, (121, 1)).astype(np.float32), 2.0, -120.0, -120.0)
    road = NetWay(1, [1, 2], np.array([[-100.0, 0.0], [100.0, 0.0]]), 4.0, False, layer=road_layer, rank=6)
    tracks = [_track([[x0, -12.0], [x0, 12.0]]) for x0 in np.arange(-22.5, 23.0, 5.0)]
    return RoadNetwork([road, *others], t, 0.1, rail_bridges=tracks if bridge else []).profile(road)[1]


def test_a_road_runs_through_under_a_railway_bridge_the_terrain_model_shows_as_solid():
    # Friedhofstraße and Dinghoferstraße at Linz Hbf: the road climbed the embankment to the tracks.
    assert _underpass(bridge=False).max() > 4.0, "without the bridge it follows the terrain"
    assert np.abs(_underpass() - 0.1).max() < 0.3, "level through the underpass"


def test_it_stays_level_when_a_road_bridge_makes_the_network_solve_twice():
    g = [NetWay(2, [5, 6], np.array([[-110.0, 60.0], [-90.0, 60.0]]), 4.0, False, rank=6),
         NetWay(3, [6, 7], np.array([[-90.0, 60.0], [-70.0, 60.0]]), 4.0, True, layer=1, rank=6),
         NetWay(4, [7, 8], np.array([[-70.0, 60.0], [-50.0, 60.0]]), 4.0, False, rank=6)]
    assert np.abs(_underpass(others=g) - 0.1).max() < 0.3


def test_a_single_track_on_a_gentle_slope_leaves_no_hump():
    x = np.arange(-120.0, 121.0, 2.0)
    t = Terrain(np.tile(np.interp(np.abs(x), [4.0, 13.0], [6.0, 0.0]), (121, 1)).astype(np.float32), 2.0, -120.0, -120.0)
    road = NetWay(1, [1, 2], np.array([[-100.0, 0.0], [100.0, 0.0]]), 4.0, False, rank=6)
    net = RoadNetwork([road], t, 0.1, rail_bridges=[_track([[0.0, -12.0], [0.0, 12.0]])])
    assert np.abs(net.profile(road)[1] - 0.1).max() < 0.1


def test_only_the_embankment_and_its_slopes_are_buried_at_a_square_crossing():
    x = np.arange(-120.0, 121.0, 2.0)
    t = Terrain(np.tile(np.interp(np.abs(x), [4.0, 13.0], [6.0, 0.0]), (121, 1)).astype(np.float32), 2.0, -120.0, -120.0)
    road = NetWay(1, [1, 2], np.array([[-100.0, 0.0], [100.0, 0.0]]), 4.0, False, rank=6)
    net = RoadNetwork([road], t, 0.1, rail_bridges=[_track([[0.0, -12.0], [0.0, 12.0]])])
    far = np.abs([p[0] for s, p in zip(road.sid, road.sxz) if s in net.buried]).max()
    assert 9.0 < far <= 14.0 + 1e-6, "half the track bed (2 m) + the slope (12 m)"


def test_a_road_crossing_the_tracks_at_30_degrees_is_level_to_the_foot_of_the_slope():
    # The same slope is twice as long along the road.
    g = np.arange(-160.0, 161.0, 2.0)
    t = _viaduct_terrain(np.tile(np.interp(np.abs(g), [4.0, 13.0], [6.0, 0.0]), (len(g), 1)))
    a = np.radians(30.0)
    end = 130.0 * np.array([np.sin(a), np.cos(a)])
    road = NetWay(1, [1, 2], np.array([-end, end]), 4.0, False, rank=6)
    net = RoadNetwork([road], t, 0.1, rail_bridges=[_track([[0.0, -40.0], [0.0, 40.0]])])
    assert np.abs(net.profile(road)[1] - 0.1).max() < 0.1


@pytest.mark.parametrize("z, buried", [(-60.0, True), (60.0, False)])
def test_the_level_of_the_tracks_over_a_crossing_is_that_of_the_nearer_abutment(z, buried):
    # A bridge from an abutment at 1 m (z = -90) to one at 9 m (z = 90): about 2.3 m and 7.7 m over the roads.
    g = np.arange(-160.0, 161.0, 2.0)
    h = np.zeros((len(g), len(g)))
    h[g <= -88.0], h[g >= 88.0] = 1.0, 9.0
    road = NetWay(1, [1, 2], np.array([[-100.0, z], [100.0, z]]), 4.0, False, rank=6)
    net = RoadNetwork([road], _viaduct_terrain(h), 0.1, rail_bridges=[_track([[0.0, -90.0], [0.0, 90.0]])])
    assert bool(net.buried) == buried


def test_a_level_crossing_at_the_end_of_a_railway_bridge_is_not_buried():
    x = np.arange(-120.0, 121.0, 2.0)
    t = Terrain(np.tile(np.interp(np.abs(x), [5.0, 60.0], [2.0, 0.0]), (121, 1)).astype(np.float32), 2.0, -120.0, -120.0)
    road = NetWay(1, [1, 2], np.array([[-100.0, 0.0], [100.0, 0.0]]), 4.0, False, rank=6)
    assert not RoadNetwork([road], t, 0.1, rail_bridges=[_track([[0.0, 0.0], [0.0, 24.0]])]).buried


def test_a_road_on_the_level_of_the_railway_bridge_keeps_its_terrain():
    assert _underpass(road_layer=1).max() > 4.0


def test_an_open_underpass_keeps_its_terrain():
    # The model has the opening, and the road really dips under the tracks.
    x = np.arange(-120.0, 121.0, 2.0)
    t = Terrain(np.tile(np.interp(np.abs(x), [10.0, 50.0], [-3.0, 0.0]), (121, 1)).astype(np.float32), 2.0, -120.0, -120.0)
    t.h[:50], t.h[71:] = 2.0, 2.0  # the embankment beside the road, where the bridge ends stand
    road = NetWay(1, [1, 2], np.array([[-100.0, 0.0], [100.0, 0.0]]), 4.0, False, rank=6)
    net = RoadNetwork([road], t, 0.1, rail_bridges=[_track([[0.0, -24.0], [0.0, 24.0]])])
    assert not net.buried and net.profile(road)[1].min() < -2.5


def _viaduct_terrain(h):
    return Terrain(np.asarray(h, np.float32), 2.0, -160.0, -160.0)


def test_a_road_beside_a_viaduct_keeps_its_terrain_away_from_the_solid_crossing():
    # Tracks along z at x = 0, 20 m wide: solid at the crossing (z = 0). The road crosses there, then
    # follows the tracks at x = 9 through a hollow of 4 m at z = 80 .. 120.
    g = np.arange(-160.0, 161.0, 2.0)
    x, z = np.meshgrid(g, g)
    h = np.where(np.abs(z) < 30, np.interp(np.abs(x), [25.0, 31.0], [6.0, 0.0]), 0.0)
    h -= 4.0 * np.clip(np.minimum(z - 60.0, 150.0 - z) / 20.0, 0.0, 1.0)
    road = NetWay(1, [1, 2, 3, 4], np.array([[-150.0, 0.0], [9.0, 0.0], [9.0, 20.0], [9.0, 155.0]]), 4.0, False, rank=6)
    tracks = [_track([[x0, -150.0], [x0, 150.0]]) for x0 in np.arange(-22.5, 23.0, 5.0)]
    t = _viaduct_terrain(h)
    t.h[0], t.h[-1] = 6.0, 6.0  # the abutments
    t.h[:6], t.h[-6:] = 6.0, 6.0
    net = RoadNetwork([road], t, 0.1, rail_bridges=tracks)
    buried = np.array([p for s, p in zip(road.sid, road.sxz) if s in net.buried])
    assert len(buried) and buried[:, 1].max() < 30.0, "only around the crossing"
    xz, ys = net.profile(road)
    assert ys[np.argmin(np.hypot(xz[:, 0] - 9, xz[:, 1] - 105))] < -3.0, "down in the hollow"


def test_a_road_buried_from_end_to_end_keeps_its_terrain():
    g = np.arange(-160.0, 161.0, 2.0)
    t = _viaduct_terrain(np.tile(np.where(np.abs(g) < 30, 6.0, 50.0), (len(g), 1)))
    short = NetWay(1, [1, 2], np.array([[-6.0, 0.0], [6.0, 0.0]]), 2.0, False, rank=1)
    other = NetWay(2, [3, 4], np.array([[-150.0, 100.0], [-60.0, 100.0]]), 4.0, False, rank=6)
    net = RoadNetwork([short, other], t, 0.1, rail_bridges=[_track([[0.0, -12.0], [0.0, 12.0]])])
    assert set(short.sid) <= net.buried
    assert np.abs(net.profile(short)[1] - 6.1).max() < 0.5, "not the height of some other road"


def test_a_railway_bridge_of_several_ways_counts_from_abutment_to_abutment():
    from omniabus_importer import structures as st
    def rail(i, nodes, xz, bridge=True):
        return st.RawWay(i, nodes, np.array(xz, float), {}, st.RAIL, 2.0, 1, bridge, None)
    got = st.rail_bridges([rail(1, [1, 2], [[0, -24], [0, 0]]), rail(2, [3, 2], [[0, 24], [0, 0]]),
                           rail(3, [3, 4], [[0, 24], [0, 90]], bridge=False)])
    assert len(got) == 1
    pts, half, layer, ends = got[0]
    assert sorted(pts[[0, -1], 1]) == [-24, 24] and len(pts) == 3 and (half, layer) == (2.0, 1)
    assert sorted(ends[:, 1]) == [-24, 24]
    # A switch on the bridge: three ways meet at (0, 0), none of them ends on the embankment there.
    got = st.rail_bridges([rail(1, [1, 2], [[0, -24], [0, 0]]), rail(2, [2, 3], [[0, 0], [0, 24]]),
                           rail(3, [2, 4], [[0, 0], [5, 24]])])
    assert len(got) == 3
    for b in got:
        assert sorted(map(tuple, b[3])) == [(0, -24), (0, 24), (5, 24)]
    # A switch right at the abutment: two bridge ways begin where the track on the ground ends.
    got = st.rail_bridges([rail(1, [1, 2], [[0, -90], [0, 0]], bridge=False), rail(2, [2, 3], [[0, 0], [0, 24]]),
                           rail(3, [2, 4], [[0, 0], [5, 24]])])
    for b in got:
        assert sorted(map(tuple, b[3])) == [(0, 0), (0, 24), (5, 24)]


def _dam(room, half=60.0, crest=2.5, junctions=(), extra=(), top=4.0):
    """A road along x at 0 m through a 20 m tunnel under a dam `top` m high (crest +-`crest` m, sides 1:1)."""
    x = np.arange(-160.0, 161.0, 2.0)
    t = Terrain(np.tile(np.interp(np.abs(x), [crest + 2, crest + 2 + top], [top, 0.0]), (161, 1)).astype(np.float32), 2.0, -160.0, -160.0)
    west = NetWay(1, [1, 2], np.array([[-half - 10, 0.0], [-10.0, 0.0]]), 4.0, False, rank=6)
    tube = NetWay(2, [2, 3], np.array([[-10.0, 0.0], [10.0, 0.0]]), 4.0, False, tunnel=True, layer=-1, rank=6, room=room)
    east = NetWay(3, [3, 4], np.array([[10.0, 0.0], [half + 10, 0.0]]), 4.0, False, rank=6)
    return RoadNetwork([west, tube, east, *extra], t, 0.1, junctions=list(junctions)), (west, tube, east)


def _along(net, ways):
    p = np.vstack([np.column_stack([net.profile(w)[0][:, 0], net.profile(w)[1]]) for w in ways])
    return p[np.argsort(p[:, 0], kind="stable")]


def test_a_road_goes_down_to_pass_under_a_low_dam():
    """Donaulaende, 5 routes: 3 m from the road to the tracks over it; the embankment stood in the lane."""
    before, after = (_along(*_dam(r)) for r in (0.0, 4.0))
    assert np.interp(0.0, *before.T) > -0.9
    assert np.interp(0.0, *after.T) == pytest.approx(4.0 - 4.5, abs=0.06), "4 m of room and the roof"
    grade = np.abs(np.diff(after[:, 1]) / np.maximum(np.diff(after[:, 0]), 1e-6))[np.diff(after[:, 0]) > 0.1]
    assert grade.max() <= 0.0701
    assert np.abs(after[np.abs(after[:, 0]) > 50][:, 1] - 0.1).max() < 0.03, "a short dip"


def test_a_signed_height_asks_for_no_more():
    assert _dam(3.7)[0].dips == {}, "the grade between the mouths is enough"
    net, ways = _dam(3.7, top=3.5)
    assert np.interp(0.0, *_along(net, ways).T) == pytest.approx(3.5 - 4.2, abs=0.06)
    assert net.dips[2][1] == 0.0


def test_no_dip_where_there_is_room():
    net, ways = _dam(4.0, top=6.0)
    assert net.dips == {} and np.array_equal(_along(net, ways), _along(*_dam(0.0, top=6.0)))


def test_a_short_approach_gives_a_smaller_dip_and_says_so():
    net, ways = _dam(4.0, half=14.0, top=3.0)
    lower, missing = net.dips[2]
    assert 0.3 < lower and missing > 0.3
    full, _ = _dam(4.0, top=3.0)
    assert full.dips[2][0] == pytest.approx(lower + missing, abs=0.05) and full.dips[2][1] == 0.0
    at = [np.interp(0.0, *_along(*_dam(r, top=3.0)).T) for r in (0.0, 4.0)]
    assert full.dips[2][0] == pytest.approx(at[0] - at[1], abs=0.05), "lower than without the dip"


@pytest.mark.parametrize("seed", range(40))
def test_dips_of_any_layout(seed):
    """Short tunnels, crests up to the mouths, junctions near them: never a crash, never higher, never steeper."""
    rng = np.random.default_rng(seed)
    half, crest, top = rng.uniform(4, 20), rng.uniform(0.0, 1.0), rng.uniform(1.0, 5.0)
    west, east = -half - rng.uniform(0.5, 60), half + rng.uniform(0.5, 60)
    x = np.arange(-160.0, 161.0, 1.0)
    bank = np.interp(np.abs(x), [crest * half, crest * half + rng.uniform(0.1, 3)], [top, 0.0])
    t = Terrain(np.tile(bank, (161, 1)).astype(np.float32), 1.0, -160.0, -80.0)

    def profile(room):
        ways = [NetWay(1, [1, 2], np.array([[west, 0.0], [-half, 0.0]]), 4.0, False, rank=6),
                NetWay(2, [2, 3], np.array([[-half, 0.0], [half, 0.0]]), 4.0, False, tunnel=True, layer=-1, rank=6, room=room),
                NetWay(3, [3, 4], np.array([[half, 0.0], [east, 0.0]]), 4.0, False, rank=6)]
        if seed % 2:  # a side road right at the western mouth
            ways.append(NetWay(4, [2, 5], np.array([[-half, 0.0], [-half, 40.0]]), 3.0, False, rank=4))
        net = RoadNetwork(ways, t, 0.1)
        return net, [net.profile(w) for w in ways[:3]]
    (_, before), (net, after) = profile(0.0), profile(4.0)
    assert (after[1][1] <= before[1][1] + 1e-6).all()
    for (p, y), (_, z) in zip(after, before):
        run = np.linalg.norm(np.diff(p, axis=0), axis=1)
        steepest = max(float(np.max(np.abs(np.diff(z)) / run)), 0.07)
        assert (np.abs(np.diff(y)) / run <= steepest + 0.01).all()
    if 2 in net.dips:
        lower, missing = net.dips[2]
        assert lower >= 0.0 and missing >= 0.0
        assert lower == pytest.approx(float((before[1][1] - after[1][1]).max()), abs=0.7)


def test_the_road_is_no_higher_than_without_the_dip_under_an_uneven_embankment():
    x = np.arange(-160.0, 161.0, 2.0)
    bank = np.interp(x, [-13, -9, 0, 2, 11, 14.5], [0.0, 4.0, 4.0, 3.45, 3.45, 0.0])
    t = Terrain(np.tile(bank, (161, 1)).astype(np.float32), 2.0, -160.0, -160.0)

    def profile(room):
        west = NetWay(1, [1, 2], np.array([[-90.0, 0.0], [-15.0, 0.0]]), 4.0, False, rank=6)
        tube = NetWay(2, [2, 3], np.array([[-15.0, 0.0], [15.0, 0.0]]), 4.0, False, tunnel=True, layer=-1, rank=6, room=room)
        east = NetWay(3, [3, 4], np.array([[15.0, 0.0], [90.0, 0.0]]), 4.0, False, rank=6)
        net = RoadNetwork([west, tube, east], t, 0.1)
        return net, _along(net, (west, tube, east))
    (_, before), (net, after) = profile(0.0), profile(4.0)
    assert 2 in net.dips and after[:, 1].min() < 0.0
    inside = np.abs(after[:, 0]) <= 15.0
    assert (after[inside, 1] <= before[inside, 1] + 1e-6).all()


def test_a_footway_tunnel_beside_a_lowered_road_begins_on_the_ground_there():
    """Untere Donaulaende: footways go through the same underpass; no step at their tunnels."""
    net, ways = _dam(4.0, top=3.0)
    terrain = net.terrain
    lines = [(*net.profile(w), 4.0) for w in (ways[0], ways[2])]
    boxes = _lines_bbox(lines)
    mouth = np.array([10.0, 6.0])
    lowered = shapely.MultiPoint(np.array(net.lowered))

    def level_at(p, net_lowered=lowered, **kind):
        way = st.RawWay(9, [8, 9], np.array([p, p + 20.0]), {"highway": "footway"}, st.PATH, 1.0, -1, **kind)
        return _path_tunnel_level(way, p, net_lowered, terrain, lines, boxes)
    level = level_at(mouth, bridge=False, tunnel="tunnel")
    shaped = Terrain(terrain.h.copy(), terrain.spacing, terrain.min_x, terrain.min_z)
    carve(shaped, lines, 0.1)
    assert level == pytest.approx(float(shaped.sample(*mouth)), abs=0.1) and level < -0.5
    assert level_at(np.array([30.0, 20.0]), bridge=False, tunnel="tunnel") == pytest.approx(0.0), "out of the road's reach"
    assert level_at(mouth, bridge=True, tunnel=None) is None, "what passes over the road keeps its height"
    assert level_at(mouth, shapely.MultiPoint(), bridge=False, tunnel="tunnel") is None, "no road goes lower here"


def test_an_underpass_right_between_junctions_is_reported():
    net, ways = _dam(4.0, half=2.0, top=2.0)
    assert net.dips[2] == (0.0, pytest.approx(2.0, abs=0.1))
    assert np.array_equal(_along(net, ways), _along(*_dam(0.0, half=2.0, top=2.0)))


@pytest.mark.parametrize("room, top, maxheight, height", [
    (4.0, 3.0, None, 4.0), (4.0, 4.0, None, 4.0), (3.8, 3.5, "3.7", 3.8)])
def test_the_tube_has_the_height_its_road_went_down_for(room, top, maxheight, height):
    net, (_, tube, _) = _dam(room, top=top)
    assert net.dips.get(2, (0, 0))[1] == 0.0
    tags = {"highway": "tertiary", "tunnel": "yes"} | ({"maxheight": maxheight} if maxheight else {})
    p, y = net.profile(tube)
    way = st.StructureWay(2, st.ROAD, [2, 3], p, y, 4.0, -1, tags, False, "tunnel")
    (tb,), _, _ = st.build_tubes([way], net.terrain.sample)
    assert tb.height == pytest.approx(height, abs=0.06)


def test_a_dip_ends_before_the_next_junction_surface():
    """A junction at x = 36, its surface from x = 26 on: it keeps its height, and so does the side road."""
    side = NetWay(4, [4, 5], np.array([[36.0, 0.0], [36.0, 40.0]]), 3.0, False, rank=4)
    far = NetWay(5, [4, 6], np.array([[36.0, 0.0], [80.0, 0.0]]), 4.0, False, rank=6)
    arms = [JunctionArm(2, 26.0, False, 10.0, 6, np.array([-1.0, 0.0])), JunctionArm(3, 0.0, True, 10.0, 4, np.array([0.0, 1.0])),
            JunctionArm(4, 0.0, True, 10.0, 6, np.array([1.0, 0.0]))]
    junction = JunctionSpec(4, np.array([36.0, 0.0]), arms)

    def heights(room):
        net, ways = _dam(room, half=26.0, top=3.0, junctions=[junction], extra=[side, far])
        return net, _along(net, ways), _along(net, [far]), net.profile(side)[1]
    (_, before, far0, side0), (net, after, far1, side1) = heights(0.0), heights(4.0)
    at = lambda p, x: np.interp(x, *p.T)  # noqa: E731
    assert at(after, 14.0) < at(before, 14.0) - 0.2, "the approach goes lower"
    for x in (26.0, 30.0, 36.0):
        assert at(after, x) == pytest.approx(at(before, x), abs=0.07)
    assert np.abs(far1 - far0).max() < 0.07 and np.abs(side1 - side0).max() < 0.07
    assert net.dips[2][0] > 0.2


def test_no_dip_where_the_terrain_shows_no_embankment():
    """Industriepark, 6 routes: flat ground under a bridge the terrain model leaves out."""
    net, ways = _dam(4.0, top=0.5)
    assert net.dips == {} and np.array_equal(_along(net, ways), _along(*_dam(0.0, top=0.5)))
