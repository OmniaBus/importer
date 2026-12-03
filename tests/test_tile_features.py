"""Feature switches of build_tile on a second synthetic scene: shops, woods, bridges, tunnels, tree rows."""

import json

import numpy as np
import pytest
import trimesh

from omniabus_importer.osm_routes import find_routes
from omniabus_importer.tile_build import TileConfig, build_tile
from omniabus_importer.vegetation import GROUND_PALETTE
from conftest import LAT0, LON0, OsmBuilder, make_town, read_groundcover, read_terrain


def _build(osm, tmp_path, dem, extra, sidewalks=True):
    tmp_path.mkdir(exist_ok=True)
    make_town(osm, sidewalks)
    extra(osm)
    pbf = osm.write(tmp_path / "scene.osm.pbf")
    cfg = TileConfig("feat", pbf, dem, (LON0 - 0.005, LAT0 - 0.003, LON0 + 0.005, LAT0 + 0.003))
    out = tmp_path / "tile"
    stats = build_tile(cfg, find_routes(pbf, "99"), str(out))
    return out, json.loads((out / "tile.json").read_text()), stats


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

    out, meta, _ = _build(osm, tmp_path, flat_dem, extra)
    recs = np.fromfile(out / "trees.bin", "<f4").reshape(-1, 5)
    assert meta["trees"]["count"] > 20
    assert (recs[:, 4] == 1).sum() > 20, "needleleaved wood must produce conifers (kind 1)"
    in_wood = recs[(recs[:, 0] > -250) & (recs[:, 0] < -100)]
    assert len(in_wood) > 20
    assert np.abs(in_wood[:, 2]).min() > 3.0, "no tree may stand on the carriageway of the road crossing the wood"
    # Ground cover: the wood's class inside it (z = -north, so the ring spans z -60..60), default outside.
    g = meta["groundcover"]
    cover = read_groundcover(out, meta)

    def at(x, z):
        return g["palette"][cover[int(round((z - g["min_z"]) / 4)), int(round((x - g["min_x"]) / 4))]]

    assert at(-180, 40) == "wood" and at(-180, -40) == "wood"
    assert at(0, 100) == "default" and at(-300, 0) == "default"
    assert set(np.unique(cover)) == {0, GROUND_PALETTE.index("wood")}


def test_bridge_and_tunnel_handling(osm, tmp_path, flat_dem):
    def extra(b):
        b.node(80, -100, 100)
        b.node(81, 100, 100)
        b.node(82, -100, 150)
        b.node(83, 100, 150)
        b.way(130, [80, 81], highway="residential", bridge="yes", layer="1")
        b.way(131, [82, 83], highway="residential", tunnel="yes")

    _, meta, _ = _build(osm, tmp_path, flat_dem, extra)
    roads = {r["osm_id"]: r for r in meta["roads"]}
    assert roads[130]["bridge"] is True
    assert 131 not in roads, "tunnels are skipped (documented v0 limitation)"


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
    out_base, base, _ = _build(OsmBuilder(), base_dir, flat_dem, lambda b: None, sidewalks=False)
    out, meta, _ = _build(OsmBuilder(), out_dir, flat_dem, lambda b: (extra(b), paths(b)), sidewalks=False)
    assert 141 not in {r["osm_id"] for r in meta["roads"]}  # footways are paths, not roads
    added = meta["trees"]["count"] - base["trees"]["count"]
    assert added >= 3  # the row is interpolated between its nodes
    recs = np.fromfile(out / "trees.bin", "<f4").reshape(-1, 5)
    row = recs[np.isclose(recs[:, 2], 60.0, atol=1.5)]  # tile z = -north, the row lies 60 m south of the road
    assert len(row) >= 3
    assert any(n.startswith("sidewalks_") for n in trimesh.load(out / "meshes.glb").geometry)
    assert not any(n.startswith("sidewalks_") for n in trimesh.load(out_base / "meshes.glb").geometry)


def _vertices(scene, prefix):
    """World-space vertices of all meshes whose node name starts with `prefix`."""
    out = []
    for node in scene.graph.nodes_geometry:
        if node.startswith(prefix):
            tf, geom = scene.graph[node]
            out.append(trimesh.transform_points(scene.geometry[geom].vertices, tf))
    return np.vstack(out) if out else np.zeros((0, 3))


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

    out, meta, _ = _build(osm, tmp_path, flat_dem, extra)
    scene = trimesh.load(out / "meshes.glb")
    names = list(scene.graph.nodes_geometry)
    assert not any(n.startswith("junction") for n in names), "junctions reuse the game's mesh prefixes"
    roads = _vertices(scene, "roads_")
    # The T-junction at node 3 (tile origin) is one asphalt surface around the node.
    near = roads[np.hypot(roads[:, 0], roads[:, 2]) < 2.0]
    assert len(near) >= 1
    # Zebra stripes across the main road at x = 150 (stripes run along the road, 3 m long).
    paint = _vertices(scene, "markings_")
    zebra = paint[(np.abs(paint[:, 0] - 150) <= 1.6) & (np.abs(paint[:, 2]) < 3.3)]
    assert len(np.unique(np.round(zebra[:, 2], 2))) >= 10
    assert not np.any((np.abs(paint[:, 0] + 150) <= 1.4) & (np.abs(paint[:, 2]) < 3.3) &
                      (np.abs(np.abs(paint[:, 2]) - 2.95) > 0.2)), "no zebra on an unmarked crossing"
    # Kerbs bend round the junction corners (vertices off the straight kerb lines).
    kerb = _vertices(scene, "kerbs_")
    corner = kerb[(np.abs(kerb[:, 0]) < 12) & (np.abs(kerb[:, 2]) > 3.4) & (np.abs(kerb[:, 0]) > 3.0)]
    assert len(corner) > 0
    # Terrain is shaped under the junction: never above the road surface there.
    t = meta["terrain"]
    h = read_terrain(out, meta)
    c0 = int(round((0 - t["min_x"]) / t["spacing"]))
    r0 = int(round((0 - t["min_z"]) / t["spacing"]))
    assert h[r0 - 2:r0 + 3, c0 - 2:c0 + 3].max() <= near[:, 1].min()
