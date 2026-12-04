"""Feature switches of build_region on a second synthetic scene: shops, woods, bridges, tunnels, tree rows.

The scene is checked in the town's own frame (RegionView), across all tiles of the region."""

import numpy as np

from omniabus_importer.vegetation import GROUND_PALETTE
from conftest import OsmBuilder, RegionView, build_town_region, make_town, read_groundcover, read_surface


def _build(osm, tmp_path, dem, extra, sidewalks=True):
    tmp_path.mkdir(exist_ok=True)
    make_town(osm, sidewalks)
    extra(osm)
    pbf = osm.write(tmp_path / "scene.osm.pbf")
    out = tmp_path / "region"
    stats = build_town_region(pbf, dem, out)
    return out, RegionView(out), stats


def test_shop_on_the_house_gives_it_shop_fronts(osm, tmp_path, flat_dem):
    def extra(b):
        b.node(60, 35, 25, shop="bakery", name="Baeckerei")  # inside the house footprint (way 110)

    _, _, with_shop = _build(osm, tmp_path, flat_dem, extra)
    assert with_shop["shop_buildings"] == 1


def test_no_shop_means_no_shop_fronts(osm, tmp_path, flat_dem):
    _, _, stats = _build(osm, tmp_path, flat_dem, lambda b: None)
    assert stats["shop_buildings"] == 0 and stats["buildings"] == 1


def test_wood_is_filled_with_conifers_and_trees_stay_off_the_road(osm, tmp_path, flat_dem):
    def extra(b):
        # The wood straddles the main road (z = 0, east-west) between x = -250 and -100.
        ring = [b.node(70 + i, dx, dy) for i, (dx, dy) in enumerate(((-250, -60), (-100, -60), (-100, 60), (-250, 60)))]
        b.way(120, ring + [ring[0]], natural="wood", leaf_type="needleleaved")

    out, view, stats = _build(osm, tmp_path, flat_dem, extra)
    recs = view.trees()
    assert stats["trees"] == len(recs) > 20
    assert (recs[:, 4] == 1).sum() > 20, "needleleaved wood must produce conifers (kind 1)"
    in_wood = recs[(recs[:, 0] > -250) & (recs[:, 0] < -100)]
    assert len(in_wood) > 20
    assert np.abs(in_wood[:, 2]).min() > 3.0, "no tree may stand on the carriageway of the road crossing the wood"
    # Ground cover: the wood's class inside it (z = -north, so the ring spans z -60..60), default outside.
    assert view.cover(-180, 40) == "wood" and view.cover(-180, -40) == "wood"
    assert view.cover(0, 100) == "default" and view.cover(-300, 0) == "default"
    classes = set()
    for key, meta in view.metas.items():
        classes |= set(np.unique(read_groundcover(out, key, meta)).tolist())
    assert classes == {0, GROUND_PALETTE.index("wood")}


def test_bridge_and_tunnel_handling(osm, tmp_path, flat_dem):
    def extra(b):
        b.node(80, -100, 100)
        b.node(81, 100, 100)
        b.node(82, -100, 150)
        b.node(83, 100, 150)
        b.way(130, [80, 81], highway="residential", bridge="yes", layer="1")
        b.way(131, [82, 83], highway="residential", tunnel="yes")

    _, view, _ = _build(osm, tmp_path, flat_dem, extra)
    roads = view.roads()
    assert roads[130]["bridge"] is True
    assert 131 not in roads, "a tunnel without connections to ground roads (an underground dead end) is left out"


def test_tree_row_and_sidewalk_ways(tmp_path, flat_dem):
    def extra(b):
        for i in range(3):
            b.node(90 + i, -50 + 40 * i, -60)
        b.way(140, [90, 91, 92], natural="tree_row")

    def paths(b):
        b.node(95, -40, -80)
        b.node(96, 40, -80)
        b.way(141, [95, 96], highway="footway")
        b.way(142, [95, 96], highway="footway", footway="sidewalk")

    # Baseline without the town's own sidewalk=both, so any sidewalk mesh comes from the new ways.
    base_dir = tmp_path / "base"
    out_dir = tmp_path / "with"
    _, base, base_stats = _build(OsmBuilder(), base_dir, flat_dem, lambda b: None, sidewalks=False)
    _, view, stats = _build(OsmBuilder(), out_dir, flat_dem, lambda b: (extra(b), paths(b)), sidewalks=False)
    assert 141 not in view.roads()  # footways are paths, not roads
    added = stats["trees"] - base_stats["trees"]
    assert added >= 3  # the row is interpolated between its nodes
    recs = view.trees()
    row = recs[np.isclose(recs[:, 2], 60.0, atol=1.5)]  # z = -north, the row lies 60 m south of the road
    assert len(row) >= 3
    assert view.faces("sidewalks_") > 0
    assert base.faces("sidewalks_") == 0
    # Paths are draped onto the terrain of the tile that holds them: never below the ground.
    walk = view.vertices("sidewalks_")
    for x, y, z in walk[::7]:
        assert y >= view.height(x, z) + 0.05


def test_junction_polygon_zebra_and_join_in_the_tile(osm, tmp_path, flat_dem):
    def extra(b):
        # Zebra crossing on way 101 at node 4 (x = 150), mapped as a footway=crossing way.
        b.node(60, 150, 12)
        b.node(61, 150, -12)
        b.way(140, [60, 4, 61], highway="footway", footway="crossing", crossing="zebra")
        # An untagged crossing way over way 100 at x = -150 says nothing: no paint.
        b.node(64, -150, 12)
        b.node(65, -150, -12)
        b.way(141, [64, 2, 65], highway="footway", footway="crossing")
        b.node(62, -250, 30, highway="traffic_signals")
        b.node(63, -250, 40, highway="crossing", crossing="unmarked")
        # The side road continues straight to the south: a plain join at node 10, no junction.
        b.node(11, 0, -400)
        b.way(104, [11, 10], highway="residential")

    _, view, _ = _build(osm, tmp_path, flat_dem, extra)
    names = [n for k in view.metas for n in view.scene(k).graph.nodes_geometry]
    assert not any(n.startswith("junction") for n in names), "junctions reuse the game's mesh prefixes"
    roads = view.vertices("roads_")
    # The T-junction at node 3 (town origin) is one asphalt surface around the node.
    near = roads[np.hypot(roads[:, 0], roads[:, 2]) < 2.0]
    assert len(near) >= 1
    # Zebra stripes across the main road at x = 150 (stripes run along the road, 3 m long).
    paint = view.vertices("markings_")
    zebra = paint[(np.abs(paint[:, 0] - 150) <= 1.6) & (np.abs(paint[:, 2]) < 3.3)]
    assert len(np.unique(np.round(zebra[:, 2], 2))) >= 10
    assert not np.any((np.abs(paint[:, 0] + 150) <= 1.4) & (np.abs(paint[:, 2]) < 3.3) &
                      (np.abs(np.abs(paint[:, 2]) - 2.95) > 0.2)), "no zebra on an unmarked crossing"
    # Kerbs bend round the junction corners (vertices off the straight kerb lines).
    kerb = view.vertices("kerbs_")
    corner = kerb[(np.abs(kerb[:, 0]) < 12) & (np.abs(kerb[:, 2]) > 3.4) & (np.abs(kerb[:, 0]) > 3.0)]
    assert len(corner) > 0
    # Terrain is shaped under the junction: never above the road surface there.
    for x in (-4.0, 0.0, 4.0):
        for z in (-4.0, 0.0, 4.0):
            assert view.height(x, z) <= near[:, 1].min()


def test_surface_part_marks_paved_ground(osm, tmp_path, flat_dem):
    def extra(b):
        ring = [b.node(150 + i, dx, dy) for i, (dx, dy) in enumerate(((100, 60), (140, 60), (140, 100), (100, 100)))]
        b.way(160, ring + [ring[0]], place="square")
        ring = [b.node(160 + i, dx, dy) for i, (dx, dy) in enumerate(((-180, 60), (-140, 60), (-140, 100), (-180, 100)))]
        b.way(161, ring + [ring[0]], amenity="parking", surface="gravel")

    out, view, _ = _build(osm, tmp_path, flat_dem, extra)
    assert view.surface(120, -80) == "paving"  # z = -north
    assert view.surface(-160, -80) == "gravel"  # the surface tag beats the parking default
    assert view.surface(0, -300) == "grass"
    key = view.owner(120, -80)
    entry = view.manifest["tiles"][key]["parts"]["surface.bin"]
    assert entry["part_version"] == 1 and entry["raw_size"] > 0
    meta = view.metas[key]
    s = meta["surface"]
    assert s["spacing"] == 2.0 and s["min_x"] == meta["terrain"]["min_x"] and s["min_z"] == meta["terrain"]["min_z"]
    assert s["palette"][0] == "grass" and len(s["palette"]) <= 8
    assert s["width"] == -(-(meta["bounds"]["max_x"] - s["min_x"]) // 2)  # ceil
    assert read_surface(out, key, meta).shape == (s["depth"], s["width"])


def test_no_surface_part_without_hard_ground(osm, tmp_path, flat_dem):
    _, view, _ = _build(osm, tmp_path, flat_dem, lambda b: None)
    for key, tile in view.manifest["tiles"].items():
        assert ("surface" in view.metas[key]) == ("surface.bin" in tile["parts"])


def test_surface_part_only_in_tiles_with_hard_ground(osm, tmp_path, flat_dem):
    def extra(b):
        ring = [b.node(150 + i, dx, dy) for i, (dx, dy) in enumerate(((100, 60), (140, 60), (140, 100), (100, 100)))]
        b.way(160, ring + [ring[0]], place="square")

    _, view, _ = _build(osm, tmp_path, flat_dem, extra)
    has = [("surface.bin" in t["parts"]) for t in view.manifest["tiles"].values()]
    assert any(has) and not all(has)  # the square lives in one tile; the others carry no part


def test_closed_highway_ways_only_paint_with_area_yes(osm, tmp_path, flat_dem):
    def extra(b):
        def ring(first, y0, **tags):
            pts = [b.node(first + i, dx, dy) for i, (dx, dy) in enumerate(((100, y0), (140, y0), (140, y0 + 40), (100, y0 + 40)))]
            return pts + [pts[0]]

        b.way(170, ring(170, 150), highway="pedestrian", area="yes")  # a pedestrian area
        b.way(171, ring(180, 210), highway="footway", surface="asphalt")  # a footway loop around a lawn

    _, view, _ = _build(osm, tmp_path, flat_dem, extra)
    assert view.surface(120, -170) == "paving"  # z = -north
    assert view.surface(120, -230) == "grass"
