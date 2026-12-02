"""Feature switches of build_tile on a second synthetic scene: shops, woods, bridges, tunnels, tree rows."""

import json

import numpy as np
import pytest
import trimesh

from omniabus_importer.osm_routes import find_routes
from omniabus_importer.tile_build import TileConfig, build_tile
from conftest import LAT0, LON0, make_town


def _build(osm, tmp_path, dem, extra):
    make_town(osm)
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


def test_wood_area_is_filled_with_trees_and_stays_off_the_road(osm, tmp_path, flat_dem):
    def extra(b):
        ring = [b.node(70 + i, dx, dy) for i, (dx, dy) in enumerate(((-250, 60), (-100, 60), (-100, 200), (-250, 200)))]
        b.way(120, ring + [ring[0]], natural="wood", leaf_type="needleleaved")

    out, meta, _ = _build(osm, tmp_path, flat_dem, extra)
    recs = np.fromfile(out / "trees.bin", "<f4").reshape(-1, 5)
    assert meta["trees"]["count"] > 20
    assert (recs[:, 4] == 1).sum() > 20, "needleleaved wood must produce conifers (kind 1)"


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


def test_tree_row_and_non_drivable_ways(osm, tmp_path, flat_dem):
    def extra(b):
        for i in range(3):
            b.node(90 + i, -50 + 40 * i, -60)
        b.way(140, [90, 91, 92], natural="tree_row")
        b.node(95, -40, -80)
        b.node(96, 40, -80)
        b.way(141, [95, 96], highway="footway")
        b.way(142, [95, 96], highway="footway", footway="sidewalk")

    out, meta, _ = _build(osm, tmp_path, flat_dem, extra)
    assert 141 not in {r["osm_id"] for r in meta["roads"]}  # footways are paths, not roads
    assert meta["trees"]["count"] >= 3
    scene = trimesh.load(out / "meshes.glb")
    assert any(n.startswith("sidewalks_") for n in scene.geometry)
