"""Feature switches of build_region on a second synthetic scene: shops, woods, bridges, tunnels, tree rows.

The scene is checked in the town's own frame (RegionView), across all tiles of the region."""

import numpy as np
import pytest

from omniabus_importer.vegetation import GROUND_PALETTE
from conftest import OsmBuilder, RegionView, build_town_region, make_town, read_groundcover, read_surface


def _build(osm, tmp_path, dem, extra, sidewalks=True):
    tmp_path.mkdir(exist_ok=True)
    make_town(osm, sidewalks)
    extra(osm)
    pbf = osm.write(tmp_path / "scene.osm.pbf")
    out = tmp_path / "region"
    # The classic output (heights against the carved terrain); ground.bin: test_ground_mesh.
    stats = build_town_region(pbf, dem, out, ground=False)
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


def test_building_passage_is_an_ordinary_road(osm, tmp_path, flat_dem):
    # A driveway through a building (tunnel=building_passage) must not leave a hole in the road.
    def extra(b):
        b.node(84, -100, 120)
        b.node(85, 100, 120)
        b.way(132, [84, 85], highway="service", tunnel="building_passage", lit="yes")

    _, view, _ = _build(osm, tmp_path, flat_dem, extra)
    assert 132 in view.roads()
    road = view.vertices("roads")
    near = road[(np.abs(road[:, 0]) < 90) & (np.abs(road[:, 2] + 120) < 3)]
    assert len(near), "the passage is meshed"
    lamps = view.lamps()
    assert not len(lamps) or not np.any((np.abs(lamps[:, 0]) < 100) & (np.abs(lamps[:, 2] + 120) < 6)), \
        "no street lamps inside a building passage"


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


def _objects(view):
    """All placed objects of the region in the view frame, with their tile, and the controllers."""
    from omniabus_importer.objects import decode
    from conftest import read_part
    recs, ctrls = [], []
    for k, meta in view.metas.items():
        entry = view.manifest["tiles"][k]["parts"].get("objects.bin")
        assert (entry is None) == ("objects" not in meta)
        if entry is None:
            continue
        assert entry["part_version"] == 1
        r, c = decode(read_part(view.dir, k, "objects.bin"))
        assert meta["objects"] == {"encoding": "omniabus-objects-v1", "count": len(r), "controllers": len(c)}
        for o in r:
            recs.append({**o, "tile": k, "view": view._move(k, o["pos"])[0]})
        ctrls += [{**cc, "tile": k} for cc in c]
    return recs, ctrls


def test_placed_objects_in_the_region(osm, tmp_path, flat_dem):
    from osmium.osm.mutable import Node

    def extra(b):
        b.nodes = [Node(id=3, location=n.location, tags={"highway": "traffic_signals"}) if n.id == 3 else n
                   for n in b.nodes]
        b.node(61, -60, -9, amenity="bench")
        b.node(62, 60, 9, barrier="bollard")
        b.node(63, -250, -6, traffic_sign="AT:52.10a[30]")

    out, view, stats = _build(osm, tmp_path, flat_dem, extra)
    recs, ctrls = _objects(view)
    assert stats["objects"] == len(recs)
    assert all(m["region_keys"] == ["at", "at.ooe", "at.ooe.linz"] for m in view.metas.values())
    by_cls = {}
    for r in recs:
        by_cls.setdefault(r["class"], []).append(r)
    # Both route stops get a Linz AG pole (untagged stops in Linz) linked to tile.json stops of the same tile.
    poles = by_cls["bus_stop.pole.linz_ag"]
    stops = {s["osm_id"]: s for s in view.stops()}
    assert sorted(p["params"]["stop"].value for p in poles) == sorted(stops) == [20, 21]
    for p in poles:
        s = stops[p["params"]["stop"].value]
        assert p["tile"] == s["tile"] and p["params"]["lines"] == "99"
        assert np.linalg.norm(p["view"][[0, 2]] - s["view"][[0, 2]]) < 1.0  # mapped beside the road: kept
    # The signalised junction: one controller, heads in its tile, groups resolve.
    assert len(ctrls) == 1 and ctrls[0]["kind"] == "junction"
    heads = by_cls["traffic_light.vehicle.3aspect"]
    assert len(heads) == 3 and all(h["tile"] == ctrls[0]["tile"] for h in heads)
    assert {h["params"]["signal_group"] for h in heads} == {f"{ctrls[0]['id']}.{g}" for g in ctrls[0]["groups"]}
    assert ctrls[0]["programs"][0]["phases"]
    assert len(by_cls["sign.prohibition.speed_limit"]) == 1
    assert len(by_cls["bench"]) == 1 and len(by_cls["bollard"]) == 1
    # Every foot stands on the terrain (plus the road lift / kerb of its surface).
    for r in recs:
        x, y, z = r["view"]
        assert -0.05 < y - view.height(x, z) < 0.30, r["class"]


def test_no_pole_stands_on_a_drivable_surface(osm, tmp_path, flat_dem):
    """Region-wide: no placed object (bollards aside) and no lamp mast inside or within 0.3 m of
    the road meshes (carriageways, junction polygons, join caps), checked per tile against the
    triangles the game draws."""
    import shapely
    import trimesh
    from conftest import read_part
    from omniabus_importer.objects import decode

    def extra(b):
        b.node(64, 60, 0.5, highway="street_lamp")  # mapped in the middle of the road (main road at z = 0)
        b.node(65, 1, 1, traffic_sign="AT:52.10a[30]")  # on the junction area at node 3
        b.node(66, -2, -3, highway="give_way")

    out, view, _ = _build(osm, tmp_path, flat_dem, extra)
    checked = 0
    for k in view.metas:
        sc = view.scene(k)
        tris = []
        for node in sc.graph.nodes_geometry:
            if node.startswith("roads"):
                tf, g = sc.graph[node]
                m = sc.geometry[g]
                tris.append(trimesh.transform_points(m.vertices, tf)[m.faces][:, :, [0, 2]])
        if not tris:
            continue
        road = shapely.union_all(shapely.polygons(np.vstack(tris)))
        pts = []
        if "objects.bin" in view.manifest["tiles"][k]["parts"]:
            pts += [(r["class"], r["pos"][[0, 2]]) for r in decode(read_part(out, k, "objects.bin"))[0]
                    if r["class"] != "bollard"]
        lamps = np.frombuffer(read_part(out, k, "lamps.bin"), "<f4").reshape(-1, 13)
        pts += [("street_light.mast", l[[5, 7]]) for l in lamps if l[4] == 0]
        for cls, p in pts:
            checked += 1
            assert road.distance(shapely.Point(*p)) >= 0.3, (cls, p)
    assert checked > 10
    # The lamp mapped on the road was moved off it and its arm points back at the road (z = 0).
    lamps = view.lamps()
    moved = [l for l in lamps if l[4] == 0 and abs(l[5] - 60.0) < 3.0 and abs(l[7]) < 10.0]
    assert len(moved) == 1
    foot, head = moved[0][[5, 7]], moved[0][[0, 2]]
    assert abs(foot[1]) > 3.0  # beside the carriageway now
    assert np.sign(head[1] - foot[1]) == -np.sign(foot[1])  # arm towards the road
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


def test_footway_crossing_is_not_meshed_over_the_carriageway(osm, tmp_path, flat_dem):
    def extra(b):
        # Zebra footway across the main road (way 101, 6.5 m wide) at x = 150 and a plain path at x = 220.
        b.node(60, 150, 30)
        b.node(61, 150, -30)
        b.way(140, [60, 4, 61], highway="footway", footway="crossing", crossing="zebra")
        b.node(66, 220, 30)
        b.node(67, 220, -30)
        b.way(142, [66, 67], highway="footway")

    _, view, _ = _build(osm, tmp_path, flat_dem, extra, sidewalks=False)
    walk = view.vertices("sidewalks_")
    for x0 in (150.0, 220.0):
        col = walk[np.abs(walk[:, 0] - x0) < 1.5]
        assert len(col) > 0, "the path ends beside the road are still meshed"
        assert np.all(np.abs(col[:, 2]) >= 3.2), "no path ribbon on the carriageway"
        assert np.any(col[:, 2] > 3.2) and np.any(col[:, 2] < -3.2)
    paint = view.vertices("markings_")
    zebra = paint[(np.abs(paint[:, 0] - 150) <= 1.6) & (np.abs(paint[:, 2]) < 3.3)]
    assert len(np.unique(np.round(zebra[:, 2], 2))) >= 10, "the zebra paint stays"

def _building_mesh_in_town_frame(view):
    import trimesh
    parts = []
    for key in view.metas:
        sc = view.scene(key)
        for node in sc.graph.nodes_geometry:
            if node.startswith("buildings_"):
                tf, geom = sc.graph[node]
                g = sc.geometry[geom]
                parts.append(trimesh.Trimesh(view._move(key, g.vertices @ tf[:3, :3].T + tf[:3, 3]), g.faces, process=False))
    return trimesh.util.concatenate(parts)


def test_a_stop_shelter_tagged_as_a_building_is_no_house(osm, tmp_path, flat_dem):
    # Linke Brückenstraße: amenity=shelter + building=yes was placed as a shelter object and built
    # as a small house that stood in the carriageway.
    def ring(b, first, x0, y0, x1, y1):
        refs = [b.node(first + i, x, y) for i, (x, y) in enumerate(((x0, y0), (x1, y0), (x1, y1), (x0, y1)))]
        return refs + refs[:1]

    def shelters(b):
        stop = {"amenity": "shelter", "shelter_type": "public_transport", "building": "yes"}
        b.way(140, ring(b, 90, -40, 4, -36, 6), **stop)
        b.way(141, ring(b, 95, -80, 20, -60, 28), **stop)  # 160 m2: a station roof
        b.way(142, ring(b, 100, -40, 40, -36, 44), building="yes", amenity="shelter", shelter_type="gazebo")
        b.way(143, ring(b, 110, -40, 60, -20, 62), **stop)  # 20 m x 2 m: longer than any shelter object
        b.way(144, ring(b, 115, -80, 60, -60, 68), **{**stop, "building": "no"})

    _, view, stats = _build(osm, tmp_path, flat_dem, shelters)
    assert stats["buildings"] == 4, "the town's house, the gazebo and two station roofs"
    v = np.asarray(_building_mesh_in_town_frame(view).vertices)
    near = lambda x0, x1, z0, z1: v[(v[:, 0] > x0) & (v[:, 0] < x1) & (v[:, 2] > z0) & (v[:, 2] < z1)]
    assert len(near(-45, -30, -15, 0)) == 0, "no house where the shelter is"
    roof = near(-85, -55, -35, -15)
    assert len(roof) and roof[:, 1].min() > view.height(-70, -24) + 3.2, "an open roof, a bus fits under it"
    found = [r for r in _objects(view)[0] if r["class"] == "bus_stop.shelter"]
    assert len(found) == 4


def test_a_shelter_node_that_is_also_the_stop_is_both(osm, tmp_path):
    from omniabus_importer.furniture import collect
    from shapely.geometry import box

    osm.node(1, 0, 0, highway="bus_stop", amenity="shelter", shelter_type="public_transport")
    found = collect(osm.write(tmp_path / "stop.osm.pbf"), lambda lon, lat: (lon, lat), box(-180, -90, 180, 90))
    assert len(found.stops) == 1 and len(found.shelters) == 1


def test_building_passage_is_cut_through_the_house(osm, tmp_path, flat_dem):
    from test_buildings import _hits

    def through(b):  # the house spans x 20..50, north 15..35 (z = -north); the passage runs north-south at x = 35
        b.node(90, 35, 5)
        b.node(91, 35, 45)
        b.way(130, [90, 91], highway="service", tunnel="building_passage", maxheight="3")

    _, view, stats = _build(osm, tmp_path / "with", flat_dem, through)
    _, closed_view, _ = _build(OsmBuilder(), tmp_path / "without", flat_dem, lambda b: None)
    g = view.height(35, -25)
    walls = _building_mesh_in_town_frame(view)
    assert stats["buildings"] == 1
    assert len(_hits(walls, [35, g + 1.5, 0], [0, 0, -1])) == 0, "open from the south to the north wall"
    assert len(_hits(walls, [35, g + 3.4, 0], [0, 0, -1])) == 2, "wall above the 3 m opening"
    assert len(_hits(walls, [30, g + 1.5, 0], [0, 0, -1])) == 2, "wall beside the opening"
    ceiling = g + 1.5 + _hits(walls, [35, g + 1.5, -25], [0, 1, 0])[0]
    assert abs(ceiling - (g + 3.0)) < 0.2, "ceiling at the maxheight above the ground"
    closed = _building_mesh_in_town_frame(closed_view)
    assert len(_hits(closed, [35, g + 1.5, 0], [0, 0, -1])) == 2
    # The passage's side walls are blind: their facade eave (UV v) lies below the ground height (UV u).
    centres = _blind_wall_centres(view)
    assert len(centres) > 0, "the passage has blind side walls"
    assert np.all((np.abs(centres[:, 0] - 35) > 1.0) & (np.abs(centres[:, 0] - 35) < 4.0)), "only the side walls"
    assert np.all((-centres[:, 2] > 15) & (-centres[:, 2] < 35)), "inside the house"


def _blind_wall_centres(view):
    """Town-frame centres of building faces marked blind (facade eave below the ground height)."""
    centres = []
    for key in view.metas:
        sc = view.scene(key)
        for node in sc.graph.nodes_geometry:
            if node.startswith("buildings_"):
                tf, geom = sc.graph[node]
                m = sc.geometry[geom]
                uv = np.asarray(m.visual.uv)[m.faces[:, 0]]
                plain = uv[:, 1] < np.mod(uv[:, 0], 1000.0) - 500.0
                c = m.triangles_center[plain]
                centres.append(view._move(key, c @ tf[:3, :3].T + tf[:3, 3]))
    return np.vstack(centres)


def test_neighbour_wall_along_a_passage_is_blind(osm, tmp_path, flat_dem):
    def along(b):  # the passage runs at x = 49 through the house (x 20..50, north 15..35), 1 m from the
        # neighbour (x 50..60, north 15..55): its west wall is one segment, longer than the passage
        for nid, (dx, dy) in zip((92, 93, 94, 95), ((50, 15), (60, 15), (60, 55), (50, 55))):
            b.node(nid, dx, dy)
        b.way(111, [92, 93, 94, 95, 92], building="yes", **{"building:levels": "3"})
        b.node(90, 49, 5)
        b.node(91, 49, 45)
        b.way(130, [90, 91], highway="service", tunnel="building_passage")

    _, view, stats = _build(osm, tmp_path, flat_dem, along)
    assert stats["buildings"] == 2
    centres = _blind_wall_centres(view)
    neighbour = centres[np.abs(centres[:, 0] - 50.0) < 0.2]
    assert len(neighbour) > 0, "the neighbour's wall facing into the passage is blind"
    assert np.all((-neighbour[:, 2] > 15) & (-neighbour[:, 2] < 35.1)), "only along the passage (split at the zone)"
    assert not np.any(centres[:, 0] > 50.5), "its other walls keep their windows"
    walls = _building_mesh_in_town_frame(view)
    west = walls.triangles_center[(np.abs(walls.triangles_center[:, 0] - 50.0) < 0.2) & (walls.face_normals[:, 0] < -0.9)]
    assert np.any(-west[:, 2] > 40), "the rest of that wall stays a facade (with windows)"


def test_passage_floor_is_taken_inside_the_building_only():
    from shapely.geometry import LineString, Polygon
    from omniabus_importer.buildings import Passage
    from omniabus_importer.tile_build import _passage_floor

    class Slope:  # ground rises 1 m per metre of x
        def sample(self, x, z):
            return np.asarray(x, float)

    long_way = Passage(1, LineString([(0, 0), (100, 0)]), 1.5, 3.5, 0.0)
    house = Polygon([(10, -5), (20, -5), (20, 5), (10, 5)])
    floor = _passage_floor(long_way, house, Slope())
    assert 20.0 <= floor <= 21.6, "highest ground at the building (+ margin), not at the far end of the way"


def test_passage_floor_covers_every_piece_inside_a_ring_building():
    from shapely.geometry import LineString, Polygon
    from omniabus_importer.buildings import Passage
    from omniabus_importer.tile_build import _passage_floor

    class Slope:
        def sample(self, x, z):
            return np.asarray(x, float)

    ring = Polygon([(10, -5), (40, -5), (40, 5), (10, 5)], [[(15, -2), (35, -2), (35, 2), (15, 2)]])
    way = Passage(1, LineString([(0, 0), (100, 0)]), 1.5, 3.5, 0.0)  # in through the west wing, out through the east wing
    floor = _passage_floor(way, ring, Slope())
    assert 40.0 <= floor <= 41.6, "the east wing (x 35..40) counts as well as the west wing"


def _ring(b, first_id, corners):
    ids = [b.node(first_id + i, dx, dy) for i, (dx, dy) in enumerate(corners)]
    return ids + [ids[0]]


def test_multipolygon_buildings_are_built_with_their_courtyards(osm, tmp_path, flat_dem):
    # Relations 1302505 / 366654 / 1346333 (Linz): building=* on a type=multipolygon relation, the
    # outer and inner ways untagged.
    def extra(b):
        b.way(150, _ring(b, 300, ((-80, 20), (-40, 20), (-40, 50), (-80, 50))))
        b.way(151, _ring(b, 310, ((-70, 30), (-50, 30), (-50, 40), (-70, 40))))
        b.relation(900, [("w", 150, "outer"), ("w", 151, "inner")], type="multipolygon", building="office",
                   **{"building:levels": "4", "roof:shape": "hipped"})
        # Two outers in one relation: two buildings.
        b.way(152, _ring(b, 320, ((-80, 70), (-70, 70), (-70, 80), (-80, 80))))
        b.way(153, _ring(b, 330, ((-60, 70), (-50, 70), (-50, 80), (-60, 80))))
        b.relation(901, [("w", 152, "outer"), ("w", 153, "outer")], type="multipolygon", building="yes")

    _, view, stats = _build(osm, tmp_path, flat_dem, extra)
    assert stats["buildings"] == 1 + 1 + 2
    walls = _building_mesh_in_town_frame(view)
    g = view.height(-60, -35)
    assert len(_hits_down(walls, -75, -35, g)) > 0, "the office block stands"
    assert len(_hits_down(walls, -60, -35, g)) == 0, "its courtyard stays open"
    assert len(_hits_down(walls, -75, -75, g)) > 0 and len(_hits_down(walls, -55, -75, g)) > 0
    assert len(_hits_down(walls, -65, -75, g)) == 0


def test_multipolygon_outer_tagged_as_building_is_built_once(osm, tmp_path, flat_dem):
    def extra(b):
        b.way(150, _ring(b, 300, ((-80, 20), (-40, 20), (-40, 50), (-80, 50))), building="yes")
        b.way(151, _ring(b, 310, ((-70, 30), (-50, 30), (-50, 40), (-70, 40))))
        b.relation(900, [("w", 150, "outer"), ("w", 151, "inner")], type="multipolygon", building="office")

    _, view, stats = _build(osm, tmp_path, flat_dem, extra)
    assert stats["buildings"] == 2, "the relation wins over its outer way"
    g = view.height(-60, -35)
    assert len(_hits_down(_building_mesh_in_town_frame(view), -60, -35, g)) == 0, "with its courtyard"


def test_skywalk_over_the_road_can_be_driven_under(osm, tmp_path, flat_dem):
    # Way 180331832 (Linz): building=bridge, building:levels=3, building:min_level=2 across a road.
    def extra(b):
        b.way(155, _ring(b, 340, ((120, -10), (126, -10), (126, 10), (120, 10))), building="bridge",
              layer="1", **{"building:levels": "3", "building:min_level": "2", "roof:shape": "flat"})

    _, view, stats = _build(osm, tmp_path, flat_dem, extra)
    assert stats["buildings"] == 2
    from test_buildings import _hits
    walls = _building_mesh_in_town_frame(view)
    g = view.height(123, 0)
    up = _hits(walls, [123, g + 0.5, 0], [0, 1, 0])
    assert len(up) == 2 and abs(up[0] + 0.5 - 6.0) < 0.2, "the underside 6 m above the road"
    assert len(_hits(walls, [110, g + 3.0, 0], [1, 0, 0])) == 0, "nothing in the way at bus height"


def _hits_down(mesh, x, z, ground):
    from test_buildings import _hits
    return _hits(mesh, [x, ground + 60.0, z], [0, -1, 0])


def test_multipolygon_inherits_the_tags_its_tagged_outer_way_adds(osm, tmp_path, flat_dem):
    # Way 1547745216 (hospital, building:levels=2) is the outer of r15054447, which has no levels.
    def extra(b):
        b.way(150, _ring(b, 300, ((-80, 20), (-40, 20), (-40, 50), (-80, 50))), building="yes",
              **{"building:levels": "6", "roof:shape": "flat"})
        b.way(151, _ring(b, 310, ((-70, 30), (-50, 30), (-50, 40), (-70, 40))))
        b.relation(900, [("w", 150, "outer"), ("w", 151, "inner")], type="multipolygon", building="hospital")

    _, view, _ = _build(osm, tmp_path, flat_dem, extra)
    walls = _building_mesh_in_town_frame(view)
    g = view.height(-75, -35)
    assert abs(60.0 - _hits_down(walls, -75, -35, g)[0] - 18.0) < 0.3, "6 levels from the way"


def test_canopy_over_a_tree_and_a_shop_is_no_ground_building(osm, tmp_path, flat_dem):
    # The town's tree stands at x 100, north -6 (z 6). A petrol station roof over it.
    def extra(b):
        b.way(156, _ring(b, 350, ((92, -14), (108, -14), (108, -3), (92, -3))), building="roof",
              amenity="fuel")

    _, view, stats = _build(osm, tmp_path, flat_dem, extra)
    assert stats["buildings"] == 2 and stats["shop_buildings"] == 0, "no shop fronts on a roof"
    trees = view.trees()
    assert np.any(np.hypot(trees[:, 0] - 100, trees[:, 2] - 6) < 1.0), "the tree is not pushed out from under it"
    centres = _blind_wall_centres(view)
    assert np.any((np.abs(centres[:, 0] - 100) < 9) & (np.abs(centres[:, 2] - 8.5) < 6)), "the slab's edge is blind"


def _box_ring(b, first, x0, y0, x1, y1):
    refs = [b.node(first + i, x, y) for i, (x, y) in enumerate(((x0, y0), (x1, y0), (x1, y1), (x0, y1)))]
    return refs + refs[:1]


def test_no_building_stands_in_the_way_of_a_bus(osm, tmp_path, flat_dem):
    """The main road (y = 0) carries line 99, the side road (x = 0) no bus."""
    from test_buildings import _hits

    def extra(b):
        b.way(140, _box_ring(b, 200, 190, -15, 205, 15), building="yes", layer="2")  # a pipe bridge, no passage tag
        b.way(141, _box_ring(b, 205, -110, -15, -95, 15), building="yes", **{"building:min_level": "1", "building:levels": "2"})
        b.way(142, _box_ring(b, 210, 60, 2.5, 75, 14), building="yes")  # the outline reaches onto the carriageway
        b.way(143, _box_ring(b, 215, -8, -110, 8, -95), building="yes")  # across the side road
        b.way(144, _box_ring(b, 220, 225, -15, 240, 15), building="roof", height="2.5", min_height="0")  # too low to cut
        b.way(145, _box_ring(b, 225, -205, 2.5, -190, 14), building="yes")  # like 142, with a footway through it
        b.way(146, [b.node(230, -197, -1), b.node(231, -197, 20)], highway="footway", tunnel="building_passage")

    _, view, _ = _build(osm, tmp_path, flat_dem, extra, sidewalks=False)
    walls = _building_mesh_in_town_frame(view)
    for z in (-2.5, 0.0, 2.5):
        for dy in (0.3, 2.0, 3.4):
            hits = _hits(walls, [-290, view.height(-290, 0) + dy, z], [1, 0, 0])
            assert len(hits) == 0, f"free for a bus at z = {z}, {dy} m above the road"
    g = view.height(197, 0)
    assert len(_hits(walls, [180, g + 5.0, 0], [1, 0, 0])) == 2, "the pipe bridge itself stays, above the road"
    assert len(_hits(walls, [60, g + 1.0, -14.5], [0, 0, 1])) <= 2
    house = np.asarray(walls.vertices)
    house = house[(house[:, 0] > 59) & (house[:, 0] < 76)]
    assert -14.1 < house[:, 2].min() < -13.9 and -4.5 < house[:, 2].max() < -3.3, "only its front is moved back"
    assert len(_hits(walls, [0, view.height(0, 80) + 1.5, 80], [0, 0, 1])) == 2, "off the bus roads as mapped"


def test_a_building_under_a_bus_bridge_or_over_the_sidewalk_stays_as_mapped(osm, tmp_path, flat_dem):
    from osmium.osm.mutable import Way

    def extra(b):
        b.ways = [Way(id=101, nodes=w.nodes, tags={**dict(w.tags), "bridge": "yes", "layer": "1"}) if w.id == 101
                  else w for w in b.ways]  # x 0 .. 300
        b.way(105, [5, b.node(6, 450, 0)], highway="secondary")
        b.way(140, _box_ring(b, 200, 140, -15, 155, 15), building="yes", height="3")
        b.way(141, _box_ring(b, 205, -110, 4.6, -95, 15), building="yes", height="6", min_height="3")

    _, view, _ = _build(osm, tmp_path, flat_dem, extra)
    v = np.asarray(_building_mesh_in_town_frame(view).vertices)
    hut = v[(v[:, 0] > 139) & (v[:, 0] < 156)]
    assert np.ptp(hut[:, 2]) > 29.9 and np.any(np.abs(hut[:, 1] - hut[:, 1].max()) < 0.1)
    assert hut[:, 1].max() < view.height(147, 14) + 3.5
    raised = v[(v[:, 0] > -111) & (v[:, 0] < -94)]
    assert raised[:, 1].min() < view.height(-102, -10) + 3.3, "no carriageway under it"


def _bus(way_id, *xz):
    from shapely.geometry import LineString
    from omniabus_importer.buildings import Passage
    return Passage(way_id, LineString(xz), 4.0, 4.0, 0.0)


def _house(poly, gabled=False):
    from omniabus_importer.buildings import BuildingSpec
    return BuildingSpec(1, poly, 9.0, gabled, 3)


def test_bus_road_split_or_bending_inside_a_building_is_cut_through_as_one():
    from shapely.geometry import LineString, box
    from omniabus_importer.buildings import building_mesh
    from omniabus_importer.tile_build import _joined
    ways = [_bus(1, (-30, 0), (-5, 0)), _bus(2, (5, 5), (-5, 0)), _bus(3, (5, 5), (30, 5))]
    joined = _joined(ways)
    assert len(joined) == 1 and abs(joined[0].line.length - (50 + np.hypot(10, 5))) < 1e-3
    walls, _ = building_mesh(_house(box(-15, -20, 15, 20)), 0.0, joined)
    low = walls.triangles[walls.triangles[:, :, 1].min(1) < 3.9].reshape(-1, 3, 3)
    road = LineString([(-30, 0), (-5, 0), (5, 5), (30, 5)]).buffer(3.5)
    import shapely
    edges = shapely.linestrings(low[:, [0, 1, 2, 0]][:, :, [0, 2]])
    assert not shapely.intersects(edges, road).any(), "nothing of a wall is left in the road"
    assert [p.way_id for p in _joined([_bus(1, (0, 0), (9, 0)), _bus(2, (0, 5), (9, 5))])] == [1, 2]


def test_a_clip_leaves_no_slivers_and_ignores_points_of_the_road():
    from shapely.geometry import Polygon, box
    from omniabus_importer.tile_build import _out_of_the_way
    house = Polygon([(3, -10), (20, -10), (20, 10), (3, 10), (3, 6.6), (1, 6.6), (1, 0), (3, 0)])
    # The carriageway x < 2.5 ends at z = 6 (no bus beyond); a point of its junction reaches far into the house.
    road = [box(-5, -30, 2.5, 6), Polygon([(2.4, 1), (9, 2), (2.4, 2.5)])]
    out = _out_of_the_way(_house(house), [], road).footprint
    assert out.bounds[0] > 2.79, "the bay is gone as a whole, with the strip beyond the carriageway's end"
    assert box(3, -10, 20, 10).difference(out).area < 0.1, "the house is whole"
    # Two parts: the largest stays. More than half in the road: as mapped.
    assert _out_of_the_way(_house(box(-20, -2, 9, 2)), [], [box(-5, -30, 2.5, 30)]).footprint.bounds == (-20, -2, -5.3, 2)
    assert _out_of_the_way(_house(box(-4, -2, 4, 2)), [], [box(-5, -30, 2.5, 30)]).footprint.equals(box(-4, -2, 4, 2))


def test_a_clipped_house_keeps_no_pitched_roof_over_the_road():
    from shapely.geometry import Polygon, box
    from omniabus_importer.tile_build import _out_of_the_way
    assert _out_of_the_way(_house(box(2, 0, 12, 20), True), [], [box(-5, -30, 2.5, 30)]).gabled, "straight front"
    slanting = Polygon([(-5, -30), (1, -30), (5, 30), (-5, 30)])
    assert not _out_of_the_way(_house(box(2, 0, 12, 20), True), [], [slanting]).gabled


def test_a_building_standing_in_a_bus_road_is_left_out():
    from shapely.geometry import box
    from omniabus_importer.tile_build import _out_of_the_way
    road = [_bus(1, (-30, 0), (30, 0))]
    assert _out_of_the_way(_house(box(-2, -2, 2, 2)), road, []) is None
    assert _out_of_the_way(_house(box(-2, -4.5, 2, 2)), road, []) is None, "a strip 0.5 m wide is no house"
    assert _out_of_the_way(_house(box(-2, -20, 2, 4.4)), road, []).footprint.bounds == (-2, -20, 2, 4)


def test_bus_roads_in_a_build_are_joined_and_their_junctions_kept_free(osm, tmp_path, flat_dem):
    from osmium.osm.mutable import Way, Relation
    from test_buildings import _hits

    def extra(b):
        west, east = b.node(6, 146, 0), b.node(7, 154, 0)  # way 101 as three, the middle one inside a building
        tags = next(dict(w.tags) for w in b.ways if w.id == 101)
        b.ways = [Way(id=101, nodes=[3, west], tags=tags) if w.id == 101 else w for w in b.ways]
        b.way(106, [west, 4, east], **tags)
        b.way(107, [east, 5], **tags)
        b.relations = [Relation(id=r.id, members=[*r.members, ("w", 106, ""), ("w", 107, "")], tags=r.tags)
                       for r in b.relations]
        b.way(140, _box_ring(b, 200, 140, -15, 160, 15), building="yes")
        b.way(141, _box_ring(b, 205, 4.0, -15, 18, -4.0), building="yes")  # in the corner to the side road

    _, view, _ = _build(osm, tmp_path, flat_dem, extra, sidewalks=False)
    walls = _building_mesh_in_town_frame(view)
    assert len(_hits(walls, [100, view.height(147, 0) + 2.0, 0], [1, 0, 0])) == 0
    assert len(_hits(walls, [100, view.height(147, 0) + 5.0, 0], [1, 0, 0])) == 2, "one passage, the house goes on above it"
    v = np.asarray(walls.vertices)
    corner = v[(v[:, 0] > 3) & (v[:, 0] < 19) & (v[:, 2] > 3)]
    assert len(corner) and np.hypot(corner[:, 0], corner[:, 2]).min() > 6.2, "the kerb corner is free"


def test_a_bus_road_is_cut_through_a_house_at_any_angle():
    from shapely import affinity
    from shapely.geometry import LineString, Polygon, box
    from omniabus_importer.buildings import Passage, building_opening
    house = Polygon([(238.4804477125411, -0.366622464906385), (215.42902701049448, -19.566414224643182),
                     (226.72405828738664, -33.12731743987598), (249.77547898943322, -13.927525680139155)])
    line = LineString([(247.222922, -55.90321), (230.603836, -19.519066), (207.623496, 13.220879)])
    assert building_opening(house, Passage(1, line, 4.0, 4.0, 0.0)) is not None
    for a in np.linspace(1.0, 179.0, 400):
        house = affinity.translate(affinity.rotate(box(-10, -15, 10, 15), a), 231.7, -19.3)
        line = affinity.translate(affinity.rotate(LineString([(1, -40), (-1, 3), (2, 40)]), a), 231.7, -19.3)
        assert building_opening(house, Passage(1, line, 4.0, 4.0, 0.0)) is not None, a


def test_opened_shapes_are_valid():
    """A mitred ring may cross itself: here the yard of an irregular house grows out of its walls."""
    from shapely.geometry import Polygon
    from omniabus_importer.tile_build import _leftovers, _opened
    from shapely.geometry import box
    house = Polygon([(5.516848529958305, -4.430745848274461), (15.49542323293392, -13.786231323408177),
                     (-0.0580117772975682, -21.009989870423286), (-6.967880551884664, -16.10572873928523),
                     (-5.621718629059719, 14.677417939287492), (14.495235281833073, 3.5227641511788508)],
                    [[(-2.1900776873123533, 5.8086272393344425), (-5.492193424096431, 1.750247066672317),
                      (-0.7205254823376969, -2.1322378486957625), (2.5815902544463802, 1.9261423239663633)]])
    assert house.is_valid
    raw = house.buffer(-0.5, join_style="mitre").buffer(0.5, join_style="mitre", mitre_limit=5.0)
    assert not raw.is_valid, "the case that needs the repair"
    assert _opened(house, 1.0, 5.0).is_valid
    _leftovers(house, box(-20, -4, 20, 4))
    # Two ribbons of a fuzz run: the mitred shrinking buffer loses one of them.
    road = Polygon([(2005.46641514465, -457.8349301269487), (1975.657205660626, -442.7474557495196),
                    (1980.173076164548, -433.82518509728055), (1996.5509995565396, -442.1146199333368),
                    (1993.3364928115843, -439.86027381993165), (2009.1385124311946, -417.3279313596941),
                    (2014.4602579366265, -421.0600922318185), (1998.871104526643, -443.28890549458737),
                    (2009.982285648572, -448.91265947470964)])
    assert _opened(road, 2.0).area > 0.98 * road.area
    # Solid, and as it is after the opening but for the last digit: GEOS took it for a sliver as a whole.
    solid = Polygon([(10.943, 4.306), (0.107, 12.327), (-9.145, 8.725)])
    assert not _leftovers(solid, box(-30, -3.5, 30, 3.5))


def test_leftovers_that_become_too_small_go_as_well():
    from shapely.geometry import Polygon
    from omniabus_importer.tile_build import _out_of_the_way
    house = Polygon([(-15, -20), (15, -20), (15, 4.9), (10, 4.9), (10, 5.6), (8, 5.6), (8, 4.9), (-15, 4.9)])
    left = _out_of_the_way(_house(house), [_bus(1, (-30, 0), (30, 0))], []).footprint
    assert abs(left.bounds[3] - 4.0) < 1e-6, "nothing beyond the road"


def test_a_building_cut_by_one_bus_road_and_clipped_by_another():
    from shapely.geometry import box
    from omniabus_importer.tile_build import _out_of_the_way
    # Road 1 runs through at z = 0 (its carriageway 4 m to either side, like the cut), road 2 along x < 2.5.
    surfaces = [box(-40, -4, 40, 4), box(-5, -40, 2.5, 40)]
    out = _out_of_the_way(_house(box(1, -20, 20, 20)), [_bus(1, (-30, 0), (30, 0))], surfaces).footprint
    for z0, z1 in ((-20, -4.4), (4.4, 20)):
        side = out.intersection(box(-10, z0, 30, z1))
        assert abs(side.bounds[0] - 2.8) < 1e-6 and side.area > 0.999 * 17.2 * (z1 - z0)
    assert out.intersection(box(5, -4, 19, 4.3)).area > 14 * 8.29, "the gap beside the cut is no second cut"


def test_joined_bus_roads_take_the_widest_and_highest_of_their_ways():
    from dataclasses import replace
    from omniabus_importer.tile_build import _joined
    (p,) = _joined([_bus(1, (0, 0), (9, 0)), replace(_bus(2, (9, 0), (20, 1)), half_width=5.0, clearance=4.3)])
    assert (p.half_width, p.clearance) == (5.0, 4.3)


def test_a_raised_building_over_a_bus_road_is_lifted_and_one_at_its_edge_moved_back():
    from dataclasses import replace
    from shapely.geometry import box
    from omniabus_importer.tile_build import _lifted
    road = [replace(_bus(1, (-30, 0), (30, 0)), floor=100.5, clearance=6.0)]
    surface = [box(-30, -3.5, 30, 3.5)]
    low = replace(_house(box(-5, -10, 5, 10)), min_height=3.0)
    up = _lifted(low, 100.0, road, surface)
    assert (up.min_height, up.height) == (5.0, 11.0), "4.5 m over the road at most, as thick as before"
    assert _lifted(replace(low, min_height=5.5), 100.0, road, surface).min_height == 5.5
    edge = _lifted(replace(low, footprint=box(-5, 3, 5, 15)), 100.0, road, surface)
    assert edge.min_height == 3.0 and abs(edge.footprint.bounds[1] - 3.8) < 1e-6
    high = replace(low, footprint=box(-5, 3, 5, 15), min_height=5.5)
    assert _lifted(high, 100.0, road, surface) is high, "high enough: it may reach over the road"


def test_no_wall_is_left_where_a_cut_ends_and_the_road_goes_on():
    """Neither the gap beside the cut nor a slit of zero thickness (rounding: at any angle)."""
    import shapely
    from shapely import affinity
    from shapely.geometry import LineString, Polygon, box
    from omniabus_importer.buildings import Passage, building_mesh
    from omniabus_importer.tile_build import _out_of_the_way
    # Way 1 runs through the house's wing and ends at x = 12, outside it; the carriageway goes on past its front.
    house = Polygon([(0, -20), (30, -20), (30, -1), (11, -1), (11, 10), (0, 10)])
    for a in [0.0, *np.linspace(3.0, 177.0, 60)]:
        def turn(g):
            return affinity.translate(affinity.rotate(g, a, origin=(0, 0)), 231.7, -119.3)
        roads = [Passage(1, turn(LineString([(-20, 0), (12, 0)])), 4.0, 4.0, 0.0)]
        surface = [turn(box(-20, -3.5, 12, 3.5)), turn(box(12, -3.5, 50, 3.5))]
        walls, _ = building_mesh(_out_of_the_way(_house(turn(house)), roads, surface), 0.0, roads)
        low = walls.triangles[(walls.triangles[:, :, 1].min(1) < 3.9) & (walls.triangles[:, :, 1].max(1) > 0.1)]
        edges = shapely.linestrings(low[:, [0, 1, 2, 0]][:, :, [0, 2]])
        assert not shapely.intersects(edges, turn(box(-20, -3.45, 50, 3.45))).any(), a


def test_a_house_keeps_both_sides_of_a_bus_road_through_it():
    """The carriageway as wide as the opening (strips of zero width by rounding, at any angle) or a
    little beside it (the mapped way is not its centre): no side of the house may be taken for a leftover."""
    from shapely import affinity
    from shapely.geometry import LineString, box
    from omniabus_importer.buildings import Passage, building_opening
    from omniabus_importer.tile_build import _as_wide_as_the_road, _out_of_the_way
    for a in np.linspace(1.0, 179.0, 60):
        for side in (0.0, 0.8):
            def turn(g):
                return affinity.translate(affinity.rotate(g, a, origin=(0, 0)), 231.7, -119.3)
            surface = [turn(box(-20, side - 4.0, 40, side + 4.0))]
            house = turn(box(0, -15, 20, 12))
            roads = _as_wide_as_the_road([Passage(1, turn(LineString([(-20, 0), (40, 0)])), 4.0, 4.0, 0.0)], surface)
            left = _out_of_the_way(_house(house), roads, surface).footprint
            assert house.difference(left).area < 0.5, (a, side)
            standing = left.difference(building_opening(left, roads[0])[1])
            assert standing.intersection(surface[0]).area < 1e-3, (a, side)


@pytest.mark.parametrize("gap, yard", [(0.0, 0), (0.1, 0), (0.5, 0), (0.9, 0), (0.1, 1), (0.5, 1), (0.9, 1)])
def test_a_house_over_two_bus_roads_side_by_side_stays_whole(gap, yard):
    from shapely import affinity
    from shapely.geometry import LineString, box
    from omniabus_importer.buildings import Passage, building_opening
    from omniabus_importer.tile_build import _as_wide_as_the_road, _out_of_the_way
    y = 4.0 + gap / 2
    for a in np.arange(1.0, 180.0, 2.0 if yard else 4.5):
        def turn(g):
            return affinity.translate(affinity.rotate(g, a, origin=(0, 0)), 231.7, -119.3)
        surface = [turn(box(-30, s * y - 3.5, 30, s * y + 3.5)) for s in (-1, 1)]
        roads = _as_wide_as_the_road([Passage(i, turn(LineString([(-30, s * y), (30, s * y)])), 4.0, 4.0, 0.0)
                                      for i, s in enumerate((-1, 1))], surface)
        house = box(-16, -18, 16, 18).difference(box(-8, -10, 8, 10)) if yard else box(-8, -20, 8, 20)
        house = turn(house)  # (with a courtyard the wall between the roads is in two pieces)
        left = _out_of_the_way(_house(house), roads, surface).footprint
        assert house.difference(left).area < (8 * gap if yard else 0.0) + 0.5, "one of the two pieces at most"
        assert all(building_opening(left, p) is not None for p in roads)


def test_a_long_wall_along_a_bus_road_gives_way_though_it_falls_apart():
    from shapely.geometry import LineString, box
    from omniabus_importer.tile_build import _out_of_the_way
    wall = LineString([(0, 0), (50, 10), (100, 0)]).buffer(0.5, cap_style="flat", join_style="mitre")
    road = box(0, 9, 100, 17)  # the bend in the middle reaches onto it
    left = _out_of_the_way(_house(wall), [], [road]).footprint
    assert 0.4 * wall.area < left.area < 0.5 * wall.area and left.distance(road) > 0.29


def test_what_is_thin_as_mapped_is_no_leftover():
    from shapely.geometry import Polygon
    from omniabus_importer.tile_build import _out_of_the_way
    house = Polygon([(-10, 0), (10, 0), (10, 20), (30, 20), (30, 20.8), (10, 20.8), (10, 25), (-10, 25)])  # a garden wall
    left = _out_of_the_way(_house(house), [_bus(1, (-30, 10), (30, 10))], []).footprint
    assert left.equals(house)


def test_a_low_raised_building_over_the_corner_of_a_junction_is_moved_back():
    from dataclasses import replace
    from shapely.geometry import box
    from omniabus_importer.tile_build import _lifted
    low = replace(_house(box(-5, 3, 5, 15)), min_height=3.0)  # no mapped way under it
    back = _lifted(low, 100.0, [], [box(-30, -3.5, 30, 3.5)])
    assert back.min_height == 3.0 and abs(back.footprint.bounds[1] - 3.8) < 1e-6
    high = replace(low, min_height=4.6)
    assert _lifted(high, 100.0, [], [box(-30, -3.5, 30, 3.5)]) is high


def test_the_outside_of_a_bend_between_two_bus_ways_is_carriageway():
    import shapely
    from omniabus_importer.junctions import RoadLine, build_junctions
    from omniabus_importer.road_profile import road_profile
    from omniabus_importer.tile_build import _bus_surface
    prof = road_profile({"highway": "secondary"})
    a = np.radians(29.0)
    ways = [np.array([[-60.0, 0.0], [0.0, 0.0]]), np.array([[0.0, 0.0], [60 * np.cos(a), 60 * np.sin(a)]])]
    lines = [RoadLine(n, xz, xz, np.zeros(2), prof, False) for n, xz in zip(([1, 2], [2, 3]), ways)]
    layout = build_junctions(lines, set(), set(), {})
    assert layout.joins == {2} and not layout.junctions
    got = shapely.union_all(_bus_surface(lines, layout, {0, 1}))
    outside = np.array([np.sin(a / 2), -np.cos(a / 2)]) * (prof.width / 2 - 0.05)
    assert got.contains(shapely.Point(outside))
    assert len(_bus_surface(lines, layout, {0})) == 1, "only where both carry buses"


def test_a_house_moved_back_keeps_its_shop_front_and_the_gap_to_the_road(osm, tmp_path, flat_dem):
    def extra(b):
        b.way(140, _box_ring(b, 200, 60, 2.5, 75, 14), building="yes")
        b.node(210, 67, 2.8, shop="bakery")  # at the door, in the part that gives way
        b.way(141, _box_ring(b, 205, 190, 3.35, 205, 14), building="yes")

    _, view, stats = _build(osm, tmp_path, flat_dem, extra, sidewalks=False)
    assert stats["shop_buildings"] == 1
    v = np.asarray(_building_mesh_in_town_frame(view).vertices)
    fronts = [v[(v[:, 0] > x - 1) & (v[:, 0] < x + 16), 2].max() for x in (60, 190)]
    # The second one stands off the carriageway (3.25 m from the centre line), but nearer than the gap.
    assert np.allclose(fronts, -3.55, atol=0.02)


@pytest.mark.parametrize("seed, n_houses", [(1, 110), (3, 220)])
def test_no_side_of_an_irregular_house_is_lost_with_the_slivers(seed, n_houses):
    """Rounding leaves films along the edges of a cut; each rule against them has a case among these."""
    import shapely
    from shapely import affinity
    from shapely.geometry import LineString, Polygon, box
    from omniabus_importer import tile_build as tb
    from omniabus_importer.buildings import Passage, building_opening
    rng = np.random.default_rng(seed)
    checked = 0
    for i in range(n_houses):
        a = np.sort(rng.uniform(0, 2 * np.pi, rng.integers(4, 11)))
        house = Polygon(np.column_stack([np.cos(a), np.sin(a)]) * rng.uniform(8, 25, len(a))[:, None]) if i % 2 else box(-rng.uniform(4, 15), -15, rng.uniform(4, 15), 15)
        if rng.random() < 0.3 and house.is_valid:  # a courtyard
            house = house.difference(affinity.rotate(box(-4, -3, 3, 5), rng.uniform(0, 90)))
        if house.geom_type != "Polygon" or not house.is_valid or house.area < 30:
            continue
        move, turn, slope, n = rng.uniform(-3000, 3000, 2), rng.uniform(0, 180), rng.uniform(-12, 12), rng.integers(2, 5)
        half, off = rng.choice([3.25, 4.0, 4.0, 5.0]), rng.choice([0.0, 0.0, 0.4, 0.9])
        way = LineString(np.column_stack([rng.uniform(-5, 5, n) + slope * 0.3, np.linspace(-50, 50, n)]))
        house, way = (affinity.translate(affinity.rotate(g, turn, origin=(0, 0)), *move) for g in (house, way))
        mid = np.array((way.offset_curve(off) if off else way).coords)  # of the carriageway
        surfaces = [LineString(mid[j:j + 2]).buffer(half, cap_style="flat") for j in range(len(mid) - 1)]
        surfaces += [shapely.Point(q).buffer(half) for q in mid[1:-1]]
        ways = [Passage(j, LineString(way.coords[j:j + 2]), 4.0, 4.0, 0.0) for j in range(n - 1)]
        near = [g for g in surfaces if g.dwithin(house, 0.3)]
        roads = tb._as_wide_as_the_road(tb._joined([w for w in ways if w.line.intersects(house)]), near)
        spec = tb._out_of_the_way(_house(house), roads, near)
        cuts = [c[1] for c in (building_opening(house, p) for p in roads) if c is not None]
        if spec is None or not cuts:
            continue
        checked += 1
        free = shapely.union_all([*cuts, shapely.union_all(surfaces).buffer(0.31, join_style="mitre")])
        lost = house.difference(free).difference(spec.footprint)
        assert not [g for g in tb._polygon_parts(lost) if g.area > 4.5 and g.buffer(-0.51).area > 1.0], i
    assert checked > n_houses / 2


def test_in_a_build_the_opening_takes_in_a_carriageway_beside_the_mapped_way(osm, tmp_path, flat_dem, monkeypatch):
    from shapely import affinity
    from omniabus_importer import tile_build as tb
    from test_buildings import _hits
    made = tb._bus_surface
    monkeypatch.setattr(tb, "_bus_surface", lambda *a: [
        affinity.translate(g, 0.0, 1.5) for g in made(*a)])

    def extra(b):
        b.way(140, _box_ring(b, 200, 190, -15, 205, 15), building="yes")

    _, view, _ = _build(osm, tmp_path, flat_dem, extra, sidewalks=False)
    walls = _building_mesh_in_town_frame(view)
    g = view.height(197, 0)
    for z in (-10.0, 10.0):
        assert len(_hits(walls, [180, g + 2.0, z], [1, 0, 0])) == 2, "the house stands on both sides"
    assert len(_hits(walls, [180, g + 2.0, 4.6], [1, 0, 0])) == 0
    assert len(_hits(walls, [180, g + 7.0, 4.6], [1, 0, 0])) == 2, "and goes on above the carriageway"
