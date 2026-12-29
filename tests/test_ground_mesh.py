"""The constrained ground pilot (ADR 0018 stage 2): arrangement, ground.bin codec, reference mesher."""

import json

import numpy as np
import pytest
import shapely
from shapely.geometry import Point, Polygon, box

from omniabus_importer import ground_mesh as gm
from omniabus_importer import ground_tile
from omniabus_importer.grid import TileId
from conftest import build_town_region, read_meta, read_part, read_terrain


def plane(x, z):
    return 300.0 + 0.02 * np.asarray(x) + 0.01 * np.asarray(z)


def strip(x0, x1, z0, z1, lift, n=21):
    """A ribbon like tile_build._strip: vertex pairs across, rising with the plane + lift."""
    v, f = [], []
    for z in np.linspace(z0, z1, n):
        v += [[x0, plane(x0, z) + lift, z], [x1, plane(x1, z) + lift, z]]
    for k in range(n - 1):
        i = 2 * k
        f += [[i, i + 1, i + 2], [i + 1, i + 3, i + 2]]
    return np.array(v, float), np.array(f)


QUAD = np.array([[-50, -50], [50, -50], [50, 50], [-50, 50]], float)
AXIS = np.arange(-50, 50.01, 4.8)


def scene(chunk=64.0):
    soups = {"road": gm.Soup(*strip(-3.3, 3.3, -50, 50, 0.10)),
             "sidewalk": gm.Soup(*strip(3.3, 5.3, -50, 50, 0.22))}
    areas = [("paved", box(10, 10, 30, 30)), ("ground", box(15, 15, 20, 20))]
    holes = [box(-40, -40, -30, -30)]
    return gm.build(QUAD, soups, areas, holes, chunk=chunk), soups


def height_at(m: gm.GroundMesh, x: float, z: float, cls=None) -> float:
    """Height of the (non-wall) mesh triangle over (x, z), the highest if several."""
    best = -np.inf
    for t, c in zip(m.tris, m.cls):
        if c == gm.WALL or (cls is not None and gm.CLASSES[c] != cls):
            continue
        p = m.verts[t]
        if Polygon(p[:, [0, 2]]).buffer(1e-9).contains(Point(x, z)):
            best = max(best, float(gm._plane_at(p[None], np.array([[x, z]]))[0]))
    return best


def test_arrangement_classes_priority_and_chunks():
    part, _ = scene()
    names = [gm.CLASSES[f.cls] for f in part.faces]
    assert {"ground", "road", "sidewalk", "paved", "hole"} <= set(names)

    for f in part.faces:
        poly = part.polygon(f)
        assert poly.is_valid
        x0, z0, x1, z1 = poly.bounds
        # No face crosses a chunk line (x or z = 0, +-64 ...).
        assert np.floor(x0 / 64 + 1e-9) == np.floor(x1 / 64 - 1e-9)
        assert np.floor(z0 / 64 + 1e-9) == np.floor(z1 / 64 - 1e-9)
    # Faces cover the quad exactly once.
    assert sum(part.polygon(f).area for f in part.faces) == pytest.approx(100 * 100, abs=1e-3)
    # The later "ground" area wins inside the paved one.
    inner = [f for f in part.faces if part.polygon(f).contains(Point(17, 17))]
    assert [gm.CLASSES[f.cls] for f in inner] == ["ground"]


def test_heights_decided_pinned_and_heightfield():
    part, soups = scene()
    for f in part.faces:
        name = gm.CLASSES[f.cls]
        for r, h in zip(f.rings, f.heights):
            p = part.xz[r] * gm.QUANT
            if name in gm.DECIDED:
                assert np.all(h != gm.HEIGHTFIELD)
                assert np.allclose(h * gm.QUANT, soups[name].heights(p), atol=1e-3)
            elif name == "ground":
                on_road = np.abs(np.abs(p[:, 0]) - 3.3) < 1e-6
                # The ground meets the road edge (left) and the sidewalk edge (right) exactly.
                left = (p[:, 0] < 0) & on_road
                assert np.all(h[left] != gm.HEIGHTFIELD)
                assert np.allclose(h[left] * gm.QUANT, plane(-3.3, p[left, 1]) + 0.10, atol=2e-3)
                far = np.abs(p[:, 0]) > 6
                assert np.all(h[far] == gm.HEIGHTFIELD)


def test_codec_roundtrip_canonical_and_errors():
    part, _ = scene()
    blob = part.encode()
    again, _ = scene()
    assert again.encode() == blob  # deterministic
    back = gm.GroundPart.decode(blob)
    assert back.encode() == blob
    assert np.array_equal(back.xz, part.xz)
    assert np.all(np.diff(part.xz[:, 0]) >= 0)  # vertices sorted by x, then z
    for f in part.faces:
        assert gm._ring_area(part.xz[f.rings[0]]) > 0  # outer counter-clockwise
        assert all(gm._ring_area(part.xz[r]) < 0 for r in f.rings[1:])
        assert all(int(r[0]) == int(r.min()) for r in f.rings)
    with pytest.raises(ValueError, match="not a ground part"):
        gm.GroundPart.decode(b"XXXX" + blob[4:])
    with pytest.raises(ValueError, match="version"):
        gm.GroundPart.decode(blob[:4] + (2).to_bytes(4, "little") + blob[8:])
    with pytest.raises(ValueError, match="trailing"):
        gm.GroundPart.decode(blob + b"\0")


def test_mesh_is_closed_with_kerb_walls_and_follows_the_surfaces():
    part, soups = scene()
    m = gm.mesh(gm.GroundPart.decode(part.encode()), plane, AXIS, AXIS)
    assert m.stats["cracks"] == 0
    assert m.stats["nonmanifold_edges"] == 0
    assert m.stats["unmatched_vertices"] == 0
    assert m.stats["walls"] > 0
    walls = m.tris[m.cls == gm.WALL]
    # The walls stand on the kerb line x = 3.3 and are 12 cm high.
    wv = m.verts[np.unique(walls)]
    assert np.allclose(wv[:, 0], 3.3, atol=1e-3)
    # ... and face the road (the lower side, -x).
    w = m.verts[walls]
    n = np.cross(w[:, 1] - w[:, 0], w[:, 2] - w[:, 0])
    assert np.all(n[:, 0] < 0)
    for x, z in [(0.0, 7.0), (-2.0, -33.3), (2.9, 41.0)]:
        assert height_at(m, x, z, "road") == pytest.approx(plane(x, z) + 0.10, abs=2e-3)
    assert height_at(m, 4.0, 3.0, "sidewalk") == pytest.approx(plane(4.0, 3.0) + 0.22, abs=2e-3)
    # Free ground away from the road follows the heightfield; nothing inside the hole.
    assert height_at(m, -20.0, 20.0, "ground") == pytest.approx(plane(-20.0, 20.0), abs=2e-3)
    assert height_at(m, -35.0, -35.0) == -np.inf
    assert height_at(m, 25.0, 25.0, "paved") == pytest.approx(plane(25.0, 25.0), abs=2e-3)
    # Every triangle faces up (walls excluded).
    t = m.verts[m.tris[m.cls != gm.WALL]]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    assert np.all(n[:, 1] > 0)


def test_mesh_without_surfaces_is_the_heightfield():
    part = gm.build(QUAD, {}, [], [])
    assert [gm.CLASSES[f.cls] for f in part.faces] == ["ground"] * len(part.faces)
    m = gm.mesh(part, plane, AXIS, AXIS)
    assert m.stats["cracks"] == 0 and m.stats["walls"] == 0
    assert np.allclose(m.verts[:, 1], plane(m.verts[:, 0], m.verts[:, 2]))


def test_soup_heights_topmost_and_nearest():
    lo = strip(-1, 1, -5, 5, 0.0, n=3)
    hi = strip(-1, 1, -5, 5, 0.5, n=3)
    s = gm.Soup(np.vstack([lo[0], hi[0]]), np.vstack([lo[1], hi[1] + len(lo[0])]))
    h = s.heights(np.array([[0.0, 0.0], [1.0005, 0.0]]))
    assert h[0] == pytest.approx(plane(0, 0) + 0.5)
    assert h[1] == pytest.approx(plane(1.0005, 0) + 0.5, abs=1e-3)  # just outside: nearest plane
    assert gm.Soup(np.zeros((0, 3)), np.zeros((0, 3), int)).heights(np.zeros((1, 2))).tolist() == [pytest.approx(np.nan, nan_ok=True)]


def test_t_junction_is_repaired():
    t = np.array([[[0, 0], [2000, 0], [0, 2000]],
                  [[2000, 0], [1000, 0], [1000, -1000]],
                  [[1000, 0], [0, 0], [1000, -1000]]], np.int64)
    h = np.array([[0.0, 2.0, 0.0], [2.0, 5.0, 0.0], [5.0, 0.0, 0.0]])
    part = gm.GroundPart(np.array([[-5000, -5000], [5000, -5000], [5000, 5000], [-5000, 5000]]), [])
    stats = {"repaired_t_junctions": 0}
    t2, h2, c2 = gm._repair_t_junctions(t, h, np.zeros(3, np.int64), gm._Boundary(part), stats)
    assert stats["repaired_t_junctions"] == 1
    assert len(t2) == 4 and len(c2) == 4
    split = [hh[[tuple(v) for v in tt].index((1000, 0))] for tt, hh in zip(t2, h2) if (0, 2000) in map(tuple, tt)]
    assert split == [pytest.approx(1.0)] * 2  # interpolated on the big triangle's edge


def test_region_pilot_tile_gets_ground_part_and_preview(town, flat_dem, tmp_path):
    from omniabus_importer.osm_routes import find_routes
    from omniabus_importer.tile_build import region_tiles_for_routes
    pilot = region_tiles_for_routes(find_routes(town, "99"), 16, 0)[0]  # holds the main road
    out = tmp_path / "g"
    build_town_region(town, flat_dem, out, ground_tiles=[pilot], ground_preview=True)
    man = json.loads((out / "manifest.json").read_text())
    key = str(pilot)
    entry = man["tiles"][key]["parts"]["ground.bin"]
    assert entry["part_version"] == gm.PART_VERSION
    others = [k for k in man["tiles"] if k != key]
    assert all("ground.bin" not in man["tiles"][k]["parts"] for k in others)
    meta = read_meta(out, key)
    assert meta["ground"]["encoding"] == gm.ENCODING and meta["ground"]["classes"] == list(gm.CLASSES)
    part = gm.GroundPart.decode(read_part(out, key, "ground.bin"))
    assert len(part.faces) == meta["ground"]["faces"]
    assert {"road", "ground"} <= {gm.CLASSES[f.cls] for f in part.faces}
    import trimesh
    geoms = trimesh.load(trimesh.util.wrap_as_stream(read_part(out, key, "meshes.glb")), file_type="glb").geometry
    names = set(geoms)
    # The preview terrain carries the ground-cover tint (the game's terrain material reads it).
    rgb = np.vstack([g.visual.vertex_colors[:, :3] for n, g in geoms.items() if n.startswith("terrain_ground_")])
    assert rgb[:, 1].max() < 200 and rgb[:, 1].min() > 50
    assert any(n.startswith("roads_ground_") for n in names)
    assert any(n.startswith("terrain_ground_") for n in names)
    assert not any(n.startswith("roads_") and not n.startswith(("roads_ground_", "roads_elevated_")) for n in names)
    assert meta["ground"]["preview"] is True


def test_region_without_ground_has_no_ground_part(town, flat_dem, tmp_path):
    build_town_region(town, flat_dem, tmp_path / "d", ground=False)
    man = json.loads((tmp_path / "d" / "manifest.json").read_text())
    assert all("ground.bin" not in t["parts"] for t in man["tiles"].values())
    assert all("ground" not in read_meta(tmp_path / "d", k) for k in man["tiles"])


def tile_terrain(out, key):
    from omniabus_importer.tile_build import Terrain
    meta = read_meta(out, key)
    t = meta["terrain"]
    return Terrain(read_terrain(out, key, meta), t["spacing"], t["min_x"], t["min_z"])


def test_region_default_grounds_every_tile_and_the_tile_edges_meet(town, hill_dem, tmp_path):
    from omniabus_importer import ground_seams
    out = tmp_path / "g"
    build_town_region(town, hill_dem, out)
    man = json.loads((out / "manifest.json").read_text())
    assert len(man["tiles"]) >= 4
    assert all("ground.bin" in t["parts"] for t in man["tiles"].values())
    parts = {TileId.parse(k): gm.GroundPart.decode(read_part(out, k, "ground.bin")) for k in man["tiles"]}
    report = ground_seams.seam_report(parts)
    assert report["shared_edges"] >= 4
    assert report["count_mismatch"] == 0, [e for e in report["edges"] if e["counts"][0] != e["counts"][1]]
    assert report["max_delta"] <= 1.5e-3
    # The main road crosses tile edges: decided heights on both sides, a crossing in the sequence.
    assert max(min(e["counts"]) for e in report["edges"]) > 2
    # Edges decided with a neighbour tile are flagged; the region border is not.
    from omniabus_importer.ground_seams import edges_of
    for key in parts:
        flags = read_meta(out, str(key))["ground"]["shared_edges"]
        assert flags == [any(e in edges_of(o) for o in parts if o != key) for e in edges_of(key)]
    assert any(not all(read_meta(out, str(k))["ground"]["shared_edges"]) for k in parts)
    for key, part in parts.items():
        terrain = tile_terrain(out, str(key))
        step = 3
        axis = terrain.min_x + np.arange(0, terrain.h.shape[1], step) * terrain.spacing
        axis_z = terrain.min_z + np.arange(0, terrain.h.shape[0], step) * terrain.spacing
        m = gm.mesh(part, terrain.sample, axis, axis_z)
        assert m.stats["cracks"] == 0 and m.stats["nonmanifold_edges"] == 0, (key, m.stats)
        verts = ground_seams.edge_vertices(part)
        assert all(gm.HEIGHTFIELD not in h for h in verts.values())  # explicit heights on every tile edge
        assert all(part.polygon(f).is_valid for f in part.faces)


def test_ground_build_is_deterministic(town, flat_dem, tmp_path):
    build_town_region(town, flat_dem, tmp_path / "a")
    build_town_region(town, flat_dem, tmp_path / "b")
    a = json.loads((tmp_path / "a" / "manifest.json").read_text())["tiles"]
    b = json.loads((tmp_path / "b" / "manifest.json").read_text())["tiles"]
    assert {k: v["parts"] for k, v in a.items()} == {k: v["parts"] for k, v in b.items()}


def test_region_config_checks_the_ground_tiles(town, flat_dem):
    from omniabus_importer.tile_build import RegionConfig, RegionError
    t = [TileId(16, 1, 1)]
    with pytest.raises(RegionError, match="ground_tiles"):
        RegionConfig("t", town, flat_dem, t, ground_tiles=[TileId(16, 2, 2)])
    with pytest.raises(RegionError, match="ground_tiles needs ground"):
        RegionConfig("t", town, flat_dem, t, ground=False, ground_tiles=t)
    with pytest.raises(RegionError, match="ground_preview needs ground"):
        RegionConfig("t", town, flat_dem, t, ground=False, ground_preview=True)


def test_preview_names_cover_every_class():
    names = {ground_tile.PREVIEW_NAME.get(c, "terrain_ground") for c in gm.CLASSES} | {"kerbs_ground"}
    assert names <= set(ground_tile.PREVIEW_RGBA)


def test_build_tile_ground_gathers_paths_areas_and_holes():
    from types import SimpleNamespace

    from shapely.geometry import MultiPolygon

    from omniabus_importer.tile_build import Terrain
    axis = np.arange(-60, 60.01, 1.6)
    gx, gz = np.meshgrid(axis, axis)
    terrain = Terrain(plane(gx, gz), 1.6, -60.0, -60.0)
    tile = SimpleNamespace(from_w=np.eye(4), corners=QUAD, terrain=terrain)
    road = strip(-3.3, 3.3, -60, 60, 0.10)
    path_v, path_f = strip(20, 22, -60, 60, 0.0)  # draped onto the terrain here (+ lift)
    lift = np.full(len(path_v), 0.08)
    far = (np.array([[500, 0, 500], [501, 0, 500], [500, 0, 501]], float), np.array([[0, 1, 2]]))
    areas = [("paved", MultiPolygon([box(30, 30, 40, 40), box(42, 30, 45, 33)])), ("gravel", box(900, 900, 901, 901)),
             ("sand", Polygon([(30, -40), (40, -30), (30, -30), (40, -40)])),  # self-intersecting: made valid
             ("gravel", Polygon([(-20, 30), (-10, 30), (-10, 40), (-20, 40), (-20, 30), (-25, 30)]))]  # spike
    holes = [np.array([[-40, -40], [-30, -40], [-30, -30], [-40, -30]], float), np.array([[900, 900], [901, 900], [901, 901]]),
             np.array([[-40, 30], [-30, 30], [-30, 40], [-40, 40], [-40, 30], [-45, 30]], float)]  # spike: a line part
    holes = [np.column_stack([h[:, 0], plane(h[:, 0], h[:, 1]), h[:, 1]]) for h in holes]  # (n, 3) with heights
    surfaces = {"road": (*road, np.ones(len(road[1]), bool)), "sidewalk": (*far, np.ones(1, bool))}
    g = ground_tile.build_tile_ground(tile, Polygon(QUAD), 0.0, surfaces, (path_v, path_f, lift),
                                      areas, holes)
    names = {gm.CLASSES[f.cls] for f in g.part.faces}
    assert {"road", "path", "paved", "hole", "ground"} <= names
    assert "sidewalk" not in names and "sand" in names and "gravel" in names
    assert g.mesh.stats["cracks"] == 0 and g.stats["triangles"] == len(g.mesh.tris)
    assert height_at(g.mesh, 21.0, 0.0, "path") == pytest.approx(plane(22.0, 0.0) + 0.08, abs=0.02)
    nodes = ground_tile.preview_nodes(g.mesh, 256.0, lambda name, v, f, rgba, a, size, out: out.__setitem__(name, len(f)))
    assert {"roads_ground", "sidewalks_ground", "terrain_ground"} <= set(nodes)


def test_t_junctions_on_two_edges_of_one_triangle_are_both_repaired():
    big = np.array([[[0, 0], [1000, 0], [0, 1000]]], np.int64)
    h = np.array([[0.0, 1.0, 2.0]])
    # Neighbours put vertices on two edges of `big`: (500, 0) and (500, 500).
    nb = np.array([[[1000, 0], [500, 0], [500, -500]], [[500, 0], [0, 0], [500, -500]],
                   [[1000, 0], [1000, 1000], [500, 500]], [[500, 500], [1000, 1000], [0, 1000]]], np.int64)
    t = np.vstack([big, nb])
    hh = np.vstack([h, np.zeros((4, 3))])
    part = gm.GroundPart(np.array([[-5000, -5000], [5000, -5000], [5000, 5000], [-5000, 5000]]), [])
    stats = {"repaired_t_junctions": 0}
    t2, _, _ = gm._repair_t_junctions(t, hh, np.zeros(5, np.int64), gm._Boundary(part), stats)
    assert stats["repaired_t_junctions"] == 2
    verts = {tuple(v) for tri in t2[:-4] for v in tri}
    assert {(500, 0), (500, 500)} <= verts


def test_decode_rejects_corrupt_parts():
    part, _ = scene()
    blob = part.encode()
    with pytest.raises(ValueError, match="truncated"):
        gm.GroundPart.decode(blob[:-3])
    bad = gm.GroundPart(part.xz, [gm.Face(len(gm.CLASSES), part.faces[0].rings, part.faces[0].heights)])
    with pytest.raises(ValueError, match="bad ground face"):
        gm.GroundPart.decode(bad.encode())
    f = part.faces[0]
    bad = gm.GroundPart(part.xz, [gm.Face(f.cls, [f.rings[0][:2]], [f.heights[0][:2]])])
    with pytest.raises(ValueError, match="bad ground ring"):
        gm.GroundPart.decode(bad.encode())
    road = next(f for f in part.faces if gm.CLASSES[f.cls] == "road")
    hf = [h.copy() for h in road.heights]
    hf[0][0] = gm.HEIGHTFIELD
    with pytest.raises(ValueError, match="heightfield height"):
        gm.GroundPart.decode(gm.GroundPart(part.xz, [gm.Face(road.cls, road.rings, hf)]).encode())
    bad = gm.GroundPart(part.xz[:2], [f])
    with pytest.raises(ValueError, match="bad ground ring"):
        gm.GroundPart.decode(bad.encode())


def test_part_faces_marks_the_faces_of_elevated_parts():
    from omniabus_importer.tile_build import _MeshBucket, _part_faces
    b = _MeshBucket()
    b.add(strip(0, 1, 0, 10, 0.0, n=3))  # 4 faces
    b.add(strip(0, 1, 0, 10, 0.0, n=2))  # 2 faces
    assert _part_faces(b, {1}).tolist() == [False] * 4 + [True] * 2
    assert _part_faces(_MeshBucket(), set()).tolist() == []


def test_terrain_edges_between_two_roads_follow_the_terrain():
    def wavy(x, z):
        return 300.0 + 10.0 * np.sin(np.asarray(x) / 40.0) + 0.0 * np.asarray(z)

    def road(x0, x1):
        v, f = [], []
        for z in np.linspace(-256, 256, 41):
            v += [[x0, wavy(x0, z) + 0.1, z], [x1, wavy(x1, z) + 0.1, z]]
        for k in range(40):
            i = 2 * k
            f += [[i, i + 1, i + 2], [i + 1, i + 3, i + 2]]
        return np.array(v), np.array(f)

    quad = np.array([[-256, -256], [256, -256], [256, 256], [-256, 256]], float)
    v1, f1 = road(40, 46)
    v2, f2 = road(200, 206)
    part = gm.build(quad, {"road": gm.Soup(np.vstack([v1, v2]), np.vstack([f1, f2 + len(v1)]))}, [], [], chunk=256.0)
    axis = np.arange(-256, 256.01, 4.8)
    m = gm.mesh(part, wavy, axis, axis)
    assert m.stats["cracks"] == 0
    # On the chunk line z = 0 between the roads, the ground follows the wave (no 160 m chord).
    for x in (80.0, 120.0, 160.0):
        assert height_at(m, x, 1.0, "ground") == pytest.approx(wavy(x, 0.0), abs=0.25)


def test_near_keeps_big_triangles_reaching_into_the_tile():
    v = np.array([[-20, 0, -20], [-20, 0, 20], [2, 0, 0], [500, 0, 500], [501, 0, 500], [500, 0, 501]], float)
    f = np.array([[0, 1, 2], [3, 4, 5]])
    assert ground_tile._near(v, f, box(0, 0, 100, 100)).tolist() == [True, False]


def test_not_ground_takes_elevated_parts_and_faces_off_the_terrain():
    from types import SimpleNamespace

    from omniabus_importer.tile_build import Terrain
    axis = np.arange(-60, 60.01, 1.6)
    gx, gz = np.meshgrid(axis, axis)
    tile = SimpleNamespace(from_w=np.eye(4), terrain=Terrain(plane(gx, gz), 1.6, -60.0, -60.0))
    v = np.array([[x, plane(x, z) + dy, z] for dy in (0.1, 3.0, 0.1) for x, z in ((0, 0), (5, 0), (0, 5))], float)
    f = np.arange(9).reshape(3, 3)
    ng = ground_tile.not_ground(tile, v, f, np.array([False, False, True]), Polygon(QUAD))
    assert ng.tolist() == [False, True, True]  # on the ground / 3 m up (a cap at a bridge) / a bridge part


def test_decode_rejects_a_truncated_header():
    with pytest.raises(ValueError, match="truncated"):
        gm.GroundPart.decode(b"OBGD\x01\x00")


def test_seam_faces_counts_faces_reaching_past_the_quad():
    from types import SimpleNamespace
    tile = SimpleNamespace(from_w=np.eye(4), corners=QUAD)
    v = np.array([[0, 0, 0], [5, 0, 0], [0, 0, 5], [48, 0, 0], [55, 0, 0], [48, 0, 5]], float)
    f = np.arange(6).reshape(2, 3)
    assert ground_tile.seam_faces(tile, v, f) == 1
    assert ground_tile.seam_faces(tile, v, f[:0]) == 0


def test_pilot_build_leaves_the_other_tiles_unchanged(town, flat_dem, tmp_path):
    from omniabus_importer.osm_routes import find_routes
    from omniabus_importer.tile_build import region_tiles_for_routes
    pilot = str(region_tiles_for_routes(find_routes(town, "99"), 16, 0)[0])
    build_town_region(town, flat_dem, tmp_path / "d", ground=False)
    build_town_region(town, flat_dem, tmp_path / "g", ground_tiles=[TileId.parse(pilot)])
    d = json.loads((tmp_path / "d" / "manifest.json").read_text())["tiles"]
    g = json.loads((tmp_path / "g" / "manifest.json").read_text())["tiles"]
    assert d.keys() == g.keys()
    for key in d:
        sha_d = {k: v["sha256"] for k, v in d[key]["parts"].items()}
        sha_g = {k: v["sha256"] for k, v in g[key]["parts"].items()}
        if key != pilot:
            assert sha_g == sha_d, key
        else:
            assert set(sha_g) == set(sha_d) | {"ground.bin"}
            changed = {k for k in sha_d if sha_d[k] != sha_g[k]}
            # The heightfield meets the decided edges (conform pass), and what stands on it follows.
            assert "terrain.bin" in changed
            # lamps.bin and the road/sidewalk objects stay (carved terrain + lift); trees and ground
            # objects follow the conformed terrain; meshes.glb carries the paths draped on it.
            assert changed <= {"tile.json", "meshes.glb", "terrain.bin", "objects.bin", "trees.bin"}
            # What stands on the roads keeps its height (the terrain as carved, + its lift).
            md, mg = read_meta(tmp_path / "d", key), read_meta(tmp_path / "g", key)
            assert mg["routes"] == md["routes"] and mg.get("stops") == md.get("stops")


def conform_scene(drop=0.0):
    """A carved terrain under a road (and a raised sidewalk) on the plane; the DEM `drop` m below
    the plane beside them (an embankment)."""
    from types import SimpleNamespace

    from omniabus_importer.road_network import carve
    from omniabus_importer.tile_build import Terrain
    axis = np.arange(-60, 60.01, 1.6)
    gx, gz = np.meshgrid(axis, axis)
    dem = plane(gx, gz) - drop * (np.abs(gx) > 5.3)
    terrain = Terrain(dem.copy(), 1.6, -60.0, -60.0)
    zs = np.linspace(-60, 60, 61)
    carve(terrain, [(np.column_stack([np.zeros_like(zs), zs]), plane(0.0, zs) + 0.10, 5.3)], 0.10)
    tile = SimpleNamespace(from_w=np.eye(4), corners=QUAD, terrain=terrain)
    road = strip(-3.3, 3.3, -60, 60, 0.10)
    walk = strip(3.3, 5.3, -60, 60, 0.25)
    surfaces = {"road": (*road, np.ones(len(road[1]), bool)), "sidewalk": (*walk, np.ones(len(walk[1]), bool))}
    no_paths = (np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros(0))
    return tile, dem, ground_tile.decided_soups(tile, Polygon(QUAD), surfaces, no_paths)


def test_conform_meets_the_decided_edges_and_keeps_the_carve_inside():
    tile, dem, soups = conform_scene()
    t = tile.terrain
    carved = t.h.copy()
    keep = np.zeros(t.h.shape, bool)
    keep[40, 2] = True  # a later carve changed this sample (x = -56.8, outside the reach anyway)
    keep[40, 34] = True  # x = -5.6: next to the road
    keep[40, 36] = True  # x = -2.4: inside, within a cell diagonal of the edge: takes the surface anyway
    stats = ground_tile.conform(t, dem, keep, soups)
    assert stats["conformed"] > 0 and stats["edge_samples"] > 0
    zs = np.linspace(-40, 40, 33)
    for x, lift in ((-3.3, 0.10), (5.3, 0.25)):  # the outer edges: road (left), sidewalk (right)
        assert np.abs(t.sample(np.full_like(zs, x), zs) - (plane(x, zs) + lift)).max() < 0.01
    # Outward: within edge +- the bank slope, back on the DEM beyond the shoulder.
    for d in (0.5, 1.0, 2.0, 3.0):
        x = -3.3 - d
        dh = t.sample(np.full_like(zs, x), zs) - (plane(-3.3, zs) + 0.10)
        assert np.abs(dh).max() <= ground_tile.BANK_SLOPE * d + 0.01
    far = -3.3 - ground_tile.SHOULDER - 1.6
    assert np.abs(t.sample(np.full_like(zs, far), zs) - plane(far, zs)).max() < 0.01
    assert t.h[40, 37] == carved[40, 37]  # x = -0.8: deep inside the road, still carved
    assert t.h[40, 34] == carved[40, 34] and t.h[40, 2] == carved[40, 2]  # kept
    assert t.h[40, 36] == pytest.approx(plane(-2.4, 4.0) + 0.10)
    assert (t.h[0] == carved[0]).all() and (t.h[:, -1] == carved[:, -1]).all()  # shared with the neighbours


def test_conform_banks_down_to_a_lower_dem_at_the_bank_slope():
    tile, dem, soups = conform_scene(drop=3.0)
    t = tile.terrain
    ground_tile.conform(t, dem, np.zeros(t.h.shape, bool), soups)
    row = t.h[40]
    x = -60 + 1.6 * np.arange(len(row))
    left = x < -3.3
    e = plane(-3.3, -60 + 1.6 * 40) + 0.10  # the road edge height on that row (z = 4)
    d = -3.3 - x[left]
    assert (row[left] >= e - ground_tile.BANK_SLOPE * d - 1e-6).all()  # never steeper than the bank
    assert (row[left] <= e + 1e-6).all()
    bottom = d > 3.0 / ground_tile.BANK_SLOPE + ground_tile.SHOULDER
    assert np.abs(row[left][bottom] - dem[40][left][bottom]).max() < 1e-6  # the bank ends on the DEM


def test_decided_soups_take_the_given_path_heights():
    tile, _, _ = conform_scene()
    path_v, path_f = strip(20, 22, -60, 60, 0.0)
    lift = np.full(len(path_v), 0.08)
    draped = ground_tile.drape_paths(tile.terrain, tile.from_w, path_v, lift)
    assert draped[10] == pytest.approx(plane(22.0, path_v[10, 2]) + 0.08, abs=1e-6)  # the higher end of its pair
    soups = ground_tile.decided_soups(tile, Polygon(QUAD), {}, (path_v, path_f, lift), draped + 1.0)
    assert soups["path"].heights(np.array([[21.0, 0.0]]))[0] == pytest.approx(plane(22.0, 0.0) + 1.08, abs=0.01)


def test_objects_on_roads_keep_the_carved_terrain_and_ground_objects_follow_the_conformed_one():
    from types import SimpleNamespace

    from omniabus_importer import objects
    from omniabus_importer.tile_build import ROAD_LIFT, SURFACE_LIFT, Terrain, _ground_objects, _Tile
    axis = np.arange(-60, 60.01, 1.6)
    gx, gz = np.meshgrid(axis, axis)
    tile = _Tile(TileId(16, 0, 0), None, np.eye(4), np.eye(4), QUAD, np.zeros(4), 1.6,
                 Terrain(plane(gx, gz) + 0.3, 1.6, -60.0, -60.0))
    tile.road_terrain = Terrain(plane(gx, gz), 1.6, -60.0, -60.0)
    placed = [objects.Placed("sign.priority.stop", 1.0, 2.0, 0.0, objects.ROAD), objects.Placed("sign.priority.give_way", 3.0, 2.0, 0.0, objects.SIDEWALK),
              objects.Placed("sign.priority.road", 5.0, 2.0, 0.0, objects.GROUND)]
    pos, owner, _, _ = _ground_objects(placed, [], [tile], lambda p: np.zeros(len(p), int), 0.0)
    assert owner.tolist() == [0, 0, 0]
    assert pos[0, 1] == pytest.approx(plane(1.0, 2.0) + ROAD_LIFT)
    assert pos[1, 1] == pytest.approx(plane(3.0, 2.0) + SURFACE_LIFT[objects.SIDEWALK])
    assert pos[2, 1] == pytest.approx(plane(5.0, 2.0) + 0.3)


def test_merge_points_corners_and_crossings_win():
    from omniabus_importer.ground_seams import merge_points
    length = 100.0  # m: 0.005 m = 5e-5 in the edge parameter
    split = np.linspace(0, 1, 5)  # 0, 0.25, 0.5, 0.75, 1
    cross = [0.00002, 0.25003, 0.6, 0.60002, 0.9]
    s = merge_points(split, cross, length)
    # The corner beats a crossing 2 mm away, a crossing beats a split point 3 mm away, two
    # crossings 2 mm apart are their mean.
    assert s.tolist() == pytest.approx([0.0, 0.25003, 0.5, 0.60001, 0.75, 0.9, 1.0])
    assert merge_points(split, [], length).tolist() == split.tolist()


@pytest.mark.parametrize("base", [300.0, 4000.0])  # 4000 m: the edge leans ~0.5 m off the corner lines
def test_edges_split_at_three_spacings_and_meet_in_3d(base):
    from types import SimpleNamespace

    from omniabus_importer import ground_seams as gs
    from omniabus_importer.geo import geodetic_to_ecef
    a, b = TileId(14, 8842, 5674), TileId(14, 8843, 5674)  # west / east neighbours (z14: 1.6 km)
    sides = {}
    for t in (a, b):
        f = t.frame()
        # Terrain: 300 m ellipsoidal, rising 2 % to the east (given per tile frame).
        def terrain(x, z, f=f):
            p = np.column_stack([x, np.zeros_like(x), z])
            lon, lat, _ = f.godot_to_geodetic(p)
            return f.to_godot(lon, lat, base + (lon - 14.28) * 1500.0)[:, 1]
        sides[t] = gs.TileSide(t, f, terrain, 1.6)
    edges = gs.decide_edges(sides, base)
    shared = tuple(sorted(set(gs.edges_of(a)) & set(gs.edges_of(b))))
    assert len(shared) == 1
    e = edges[shared[0]]
    length = float(np.linalg.norm(np.subtract(geodetic_to_ecef(e.lon[0], e.lat[0], base),
                                              geodetic_to_ecef(e.lon[-1], e.lat[-1], base))))
    assert len(e) - 1 == int(np.ceil(length / 4.8))
    rings = {t: gs.tile_boundary(t, sides[t].frame, edges) for t in (a, b)}
    for t in (a, b):
        r = rings[t]
        assert len(r.ring) == sum(len(edges[k]) - 1 for k in gs.edges_of(t))
        assert (r.terrain != gm.HEIGHTFIELD).all() and r.decided == {}
    # Both tiles' vertices on the shared edge are the same 3D points (to the millimetre lattice).
    pts = {}
    for t in (a, b):
        part = gm.GroundPart(rings[t].ring, [gm.Face(0, [np.arange(len(rings[t].ring))], [rings[t].terrain])])
        verts = gs.edge_vertices(part)
        s_, lo, hi = gs._side_points(t, part, verts, shared[0])
        pts[t] = lo
    assert len(pts[a]) == len(pts[b]) == len(e)
    assert np.linalg.norm(pts[a] - pts[b], axis=1).max() <= 1.5e-3
    # The points stand on the terrain (where the geodetic vertical meets it).
    assert e.terrain == pytest.approx(base + (e.lon - 14.28) * 1500.0, abs=1e-3)
    # Every tile finds all four of its edges' points (corners on two edges), at any height.
    for t in (a, b):
        part = gm.GroundPart(rings[t].ring, [gm.Face(0, [np.arange(len(rings[t].ring))], [rings[t].terrain])])
        verts = gs.edge_vertices(part)
        assert sum(len(gs._side_points(t, part, verts, k)[0]) for k in gs.edges_of(t)) == len(rings[t].ring) + 4
    parts = {t: gm.GroundPart(rings[t].ring, [gm.Face(0, [np.arange(len(rings[t].ring))], [rings[t].terrain])])
             for t in (a, b)}
    report = gs.seam_report(parts)
    assert report["shared_edges"] == 1 and report["count_mismatch"] == 0 and report["max_delta"] <= 1.5e-3
    # Vertices not on the shared edge (both tiles shifted 1 m east: none found on either side)
    # fail the check instead of passing with nothing to compare.
    for t in (a, b):
        parts[t] = gm.GroundPart(rings[t].ring + [1000, 0], parts[t].faces)
    report = gs.seam_report(parts)
    assert report["edges"][0]["counts"] == [0, 0] and report["count_mismatch"] == 1


def test_boundary_fit_snaps_and_inserts_the_edge_vertices():
    ring = np.array([[0, 0], [5000, 0], [10000, 0], [10000, 10000], [0, 10000]], np.int64)
    b = gm.TileBoundary(ring, np.zeros(5, np.int64), {})
    # A face along the south edge from (0, 0) to (10000, 0) that skips (5000, 0) and has a vertex
    # 2 mm off the corner (10000, 10000) is snapped and filled in.
    q = np.array([[0, 0], [10000, 0], [9998, 10000], [10, 5000]], np.int64)
    out = b.fit(q)
    assert out.tolist() == [[0, 0], [5000, 0], [10000, 0], [10000, 10000], [10, 5000]]
    assert b.stats["snapped"] == 1 and b.stats["inserted"] == 1 and b.stats["unmatched"] == 0
    # A vertex on the tile edge with no decided point near (an outline along the edge) moves to the
    # nearest one: the neighbour tile does not have it.
    assert b.fit(np.array([[0, 0], [0, 7000], [3000, 7000]], np.int64)).tolist() == [[0, 0], [0, 10000], [3000, 7000]]
    # An edge along one tile edge that skips more than half of the ring's vertices is filled in
    # along that edge, not the other way round.
    long = np.array([[x, 0] for x in range(0, 10001, 1000)] + [[10000, 10000], [0, 10000]], np.int64)
    lb = gm.TileBoundary(long, np.zeros(len(long), np.int64), {})
    assert lb.fit(np.array([[0, 0], [10000, 0], [5000, 5000]], np.int64)).tolist() == \
        [[x, 0] for x in range(0, 10001, 1000)] + [[5000, 5000]]
    assert b.stats["unmatched"] == 1
    # A vertex 2 mm inside whose edges leave the tile edge stays; a ring that collapses onto one
    # boundary vertex comes back too short (the arrangement drops it).
    assert b.fit(np.array([[1000, 3000], [3000, 2], [6000, 3000]], np.int64)).tolist() == [[1000, 3000], [3000, 2], [6000, 3000]]
    assert len(b.fit(np.array([[4990, 0], [5000, 10], [5010, 0]], np.int64))) < 3
    # A chord between two boundary vertices through the inside is left alone.
    assert b.fit(np.array([[0, 0], [10000, 10000], [0, 10000]], np.int64)).tolist() == [[0, 0], [10000, 10000], [0, 10000]]


def test_a_hole_never_cuts_a_decided_face():
    # A portal/culvert hole reaching across the road and the sidewalk (a headwall beside the
    # road): the road and the sidewalk keep their surface, the hole keeps only the ground part.
    soups = {"road": gm.Soup(*strip(-3.3, 3.3, -50, 50, 0.10)),
             "sidewalk": gm.Soup(*strip(3.3, 5.3, -50, 50, 0.22))}
    part = gm.build(QUAD, soups, [], [box(-10, -5, 10, 5)])
    area = {}
    for f in part.faces:
        area[gm.CLASSES[f.cls]] = area.get(gm.CLASSES[f.cls], 0.0) + part.polygon(f).area
    assert area["road"] == pytest.approx(6.6 * 100, abs=0.1)
    assert area["sidewalk"] == pytest.approx(2.0 * 100, abs=0.1)
    assert area["hole"] == pytest.approx(20 * 10 - 8.6 * 10, abs=0.1)


def test_conform_opens_the_outermost_rows_only_toward_ground_neighbours():
    # The road runs north-south through the whole grid: its edges reach the north and south rows.
    tile, dem, soups = conform_scene()
    t = tile.terrain
    carved = t.h.copy()
    keep = np.zeros(t.h.shape, bool)
    ground_tile.conform(t, dem, keep, soups, open_sides=(True, False, False, False))
    changed = t.h != carved
    assert changed[0].any()  # north (row 0 = min z) conforms toward the neighbour
    assert not changed[-1].any() and not changed[:, 0].any() and not changed[:, -1].any()


def test_conform_opens_the_east_column_only_toward_an_east_neighbour():
    # An east-west road (x across the whole grid) 0.10 m above the plane: its edges reach the
    # west and east columns.
    from types import SimpleNamespace

    from omniabus_importer.tile_build import Terrain
    axis = np.arange(-60, 60.01, 1.6)
    gx, gz = np.meshgrid(axis, axis)
    dem = plane(gx, gz)
    terrain = Terrain(dem.copy(), 1.6, -60.0, -60.0)
    v, f = strip(-3.3, 3.3, -60, 60, 0.10)
    v = v[:, [2, 1, 0]]  # swap x and z: the ribbon now runs east-west
    v[:, 1] = plane(v[:, 0], v[:, 2]) + 0.10
    tile = SimpleNamespace(from_w=np.eye(4), corners=QUAD, terrain=terrain)
    no_paths = (np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros(0))
    soups = ground_tile.decided_soups(tile, Polygon(QUAD), {"road": (v, f[:, [0, 2, 1]], np.ones(len(f), bool))}, no_paths)
    ground_tile.conform(terrain, dem, np.zeros(dem.shape, bool), soups, open_sides=(False, True, False, False))
    changed = terrain.h != dem
    assert changed[:, -1].any()  # east (last column = max x) conforms toward the neighbour
    assert not changed[:, 0].any() and not changed[0].any() and not changed[-1].any()


def test_spikes_left_by_snapping_are_dropped():
    ring = np.array([[0, 0], [10000, 0], [10000, 10000], [0, 10000]], np.int64)
    b = gm.TileBoundary(ring, np.zeros(4, np.int64), {})
    # A face whose ring runs out to an interior tip and back to the same edge point.
    spiky = np.array([[0, 0], [5000, 0], [5000, 3000], [5000, 0], [10000, 0], [10000, 10000], [0, 10000]], np.int64)
    out = gm._drop_spikes([(1, [spiky])], b)
    assert out[0][1][0].tolist() == [[0, 0], [5000, 0], [10000, 0], [10000, 10000], [0, 10000]]
    assert b.stats["spikes"] == 1

    def canon(q):  # the ring from its smallest vertex on (rings are cyclic)
        q = [tuple(v) for v in np.asarray(q).tolist()]
        k = q.index(min(q))
        return q[k:] + q[:k]

    expect = canon([[0, 0], [5000, 0], [10000, 0], [10000, 10000], [0, 10000]])
    # The tip first or last in the ring (the wrap-around), and a two-level spike a, b, c, b, a.
    for rot in range(len(spiky)):  # includes the tip first (rot 2) and last (rot 3)
        got = gm._drop_spikes([(1, [np.roll(spiky, -rot, axis=0)])], b)[0][1][0]
        assert canon(got) == expect, rot
    deep = np.array([[0, 0], [5000, 0], [5000, 3000], [5000, 6000], [5000, 3000], [5000, 0], [10000, 0],
                     [10000, 10000], [0, 10000]], np.int64)
    for rot in range(len(deep)):
        assert canon(gm._drop_spikes([(1, [np.roll(deep, -rot, axis=0)])], b)[0][1][0]) == expect, rot
    # A tip another face uses stays (dropping it would leave that face a T-junction).
    other = np.array([[5000, 3000], [6000, 3000], [6000, 4000]], np.int64)
    kept = gm._drop_spikes([(1, [spiky]), (0, [other])], b)
    assert len(kept[0][1][0]) == len(spiky)


# The needle of tile 14/8841/5676 (CDN generation 15, relative to its tip on the tile edge): a
# ground face a fraction of a millimetre wide between a road and a path edge, folded over itself
# where its tip was fitted onto the tile edge; the game's mesher rejected it and with it the
# tile's whole ground part.
NEEDLE = np.array([[0, 0], [425, -146], [4994, -1734], [9564, -3323], [14134, -4911], [18703, -6499], [23273, -8087],
                   [27843, -9675], [32412, -11264], [36982, -12852], [41552, -14440], [46121, -16028],
                   [47622, -16550], [47622, -9599], [45823, -8978], [41121, -7356], [36419, -5733], [31717, -4110],
                   [27015, -2487], [22312, -864], [17610, 758], [12908, 2381], [8206, 4004], [3504, 5627],
                   [2447, 2574], [1390, -479]], np.int64)


def _orient(q, outer=True):
    return q if (gm._ring_area(q) > 0) == outer else q[::-1]


def _part_of(rings_by_face):
    """A GroundPart from faces given as (class, [rings of (x, z) mm])."""
    pts = np.vstack([np.asarray(q) for _, rs in rings_by_face for q in rs])
    xz, inv = np.unique(pts, axis=0, return_inverse=True)
    inv = inv.ravel()
    faces, pos = [], 0
    for c, rs in rings_by_face:
        idx = []
        for q in rs:
            idx.append(inv[pos:pos + len(q)])
            pos += len(q)
        faces.append(gm.Face(c, idx, [np.full(len(r), gm.HEIGHTFIELD) for r in idx]))
    return gm.GroundPart(xz.astype(np.int64), faces)


def _needle_scene():
    """The needle with the road face beside its long side and the path face beside its tip edge
    (as in tile 14/8841/5676: they share the needle's edges)."""
    needle = _orient(NEEDLE)
    area = Polygon(needle).buffer(0)

    def beside(chain, far):  # a face on the other side of the chain (vertices shared with the needle)
        mid = chain.mean(axis=0)
        d = chain[-1] - chain[0]
        nrm = np.array([-d[1], d[0]], float) / np.hypot(*d)
        if area.contains(Point(*(mid + nrm * 50.0))):  # the needle's side (50 mm out)
            nrm = -nrm
        return _orient(np.vstack([chain, np.round(mid + nrm * far).astype(np.int64)]))
    road = beside(NEEDLE[[2, 1, 0]], 400)  # 638, 467, 35 (the road edge)
    path = beside(NEEDLE[[0, 25]], 300)  # 35, 508 (the path edge)
    return [(0, [needle]), (gm.CLASSES.index("road"), [road]), (gm.CLASSES.index("path"), [path])]


def _edge_uses(part):
    uses = {}
    for f in part.faces:
        for r in f.rings:
            for k in range(len(r)):
                e = tuple(sorted((int(r[k]), int(r[(k + 1) % len(r)]))))
                uses[e] = uses.get(e, 0) + 1
    return uses


def test_a_folded_needle_is_repaired_with_the_faces_beside_it():
    scene = _needle_scene()
    assert [i for i, _, _ in gm.check_faces(_part_of(scene))] == [0]
    lone = sum(1 for n in _edge_uses(_part_of(scene)).values() if n == 1)
    for rot in range(len(NEEDLE)):  # wherever the needle's ring starts
        faces = [(c, [np.roll(rs[0], -rot, axis=0)]) if c == 0 else (c, rs) for c, rs in scene]
        st = {}
        part = _part_of(gm._untwist(faces, st))
        assert st == {"untwisted": 1}, rot
        assert gm.check_faces(part) == [], rot  # no face and no chunk outline the game rejects
        for f in part.faces:  # and no spur left (an edge twice in one face)
            for r in f.rings:
                e = [tuple(sorted((int(r[k]), int(r[(k + 1) % len(r)])))) for k in range(len(r))]
                assert len(e) == len(set(e)), rot
        # The vertex went into the edge in every face that has it: no edge is left with one face
        # (the scene's outer edges have one before and after).
        assert sum(1 for n in _edge_uses(part).values() if n == 1) == lone, rot


def test_a_real_self_crossing_is_left_for_the_check():
    bow = np.array([[0, 0], [10000, 0], [0, 10000], [10000, 10000]], np.int64)  # a bow tie: 50 m² loops
    out = gm._untwist([(0, [bow])])
    assert out[0][1][0].tolist() == bow.tolist()
    part = gm.GroundPart(bow, [gm.Face(0, [np.arange(4)], [np.full(4, gm.HEIGHTFIELD)])])
    bad = gm.check_faces(part)
    assert [(i, c) for i, c, _ in bad] == [(0, "ground")]  # (no area in all: its decoder refuses it, too)


def test_check_faces_takes_what_the_game_takes():
    sq = np.array([[0, 0], [10000, 0], [10000, 10000], [0, 10000]], np.int64)
    hf = gm.HEIGHTFIELD
    # A spur out and back along one edge of a decided face (the game inserts the constraint once)
    # and a hole touching the outer ring at a shared vertex are fine; a spur in a terrain face is
    # not (the game splits the edge at the grid lines once per use).
    xz = np.vstack([sq, [[5000, 5000], [5000, 2000], [7000, 2000], [7000, 0]]])
    road = gm.CLASSES.index("road")
    spur = gm.Face(road, [np.array([0, 7, 1, 2, 4, 2, 3])], [np.zeros(7, np.int64)])
    touch = gm.Face(0, [np.array([0, 7, 1, 2, 3]), np.array([7, 5, 6])], [np.full(5, hf), np.full(3, hf)])
    for f in (spur, touch):
        assert gm.check_faces(gm.GroundPart(xz, [f])) == []
    ground_spur = gm.Face(0, [np.array([0, 7, 1, 2, 4, 2, 3])], [np.full(7, hf)])
    assert gm.check_faces(gm.GroundPart(xz, [ground_spur]))
    # A vertex on another edge of the face (a T: the game scales mm to m, which can put it a hair
    # off the edge, and its triangulation has no tolerance), sloped so it does not round exactly:
    # rejected, and _untwist puts it into the edge.
    a, b = np.array([0, 0]), np.array([10000, 3000])
    tip = a + (b - a) * 3 // 10  # (3000, 900), exactly on a-b in mm
    tee_ring = np.array([a, b, [10000, 10000], [5000, 10000], tip, [2000, 10000], [0, 10000]], np.int64)
    assert gm.check_faces(_part_of([(0, [tee_ring])]))
    st = {}
    fixed = gm._untwist([(0, [tee_ring])], st)
    assert st == {"untwisted": 1} and gm.check_faces(_part_of(fixed)) == []
    # An outer ring the wrong way round: the game's decoder refuses the part.
    assert gm.check_faces(gm.GroundPart(sq, [gm.Face(0, [np.array([0, 3, 2, 1])], [np.full(4, hf)])]))
    # The needle as it came out of the build, and two faces overlapping (the chunk outline of
    # one crosses the other's): rejected.
    assert len(gm.check_faces(_part_of([(0, [_orient(NEEDLE)])]))) == 1
    a = _orient(sq)
    b = _orient(np.array([[5000, -5000], [15000, -5000], [15000, 5000], [5000, 5000]], np.int64))
    assert gm.check_faces(_part_of([(0, [a]), (0, [b])]))


def test_quantise_hands_the_game_no_folded_needle():
    polys = [Polygon(rs[0] * gm.QUANT) for _, rs in _needle_scene()]
    assert not polys[0].is_valid
    part = gm._quantise(polys, np.array([0, gm.CLASSES.index("road"), gm.CLASSES.index("path")]), {})
    assert gm.check_faces(part) == []


def test_drop_spurs():
    q = np.array([[0, 0], [10, 0], [10, 10], [5, 10], [5, 20], [5, 10], [0, 10]], np.int64)
    assert gm._drop_spurs(q).tolist() == [[0, 0], [10, 0], [10, 10], [5, 10], [0, 10]]
    assert gm._drop_spurs(np.array([[0, 0], [1, 0], [0, 0]], np.int64)).shape[0] < 3


def test_untwist_never_puts_a_vertex_into_an_edge_along_the_tile_edge():
    # A T on an edge between two decided tile-edge points: the neighbour tile has no vertex there,
    # so it is left (and counted) for check_faces to report.
    a, b = np.array([0, 0]), np.array([10000, 3000])
    tip = a + (b - a) * 3 // 10
    ring = np.array([a, b, [10000, 10000], [5000, 10000], tip, [2000, 10000], [0, 10000]], np.int64)
    st = {}
    out = gm._untwist([(0, [ring])], st, boundary={frozenset((tuple(a.tolist()), tuple(b.tolist())))})
    assert out[0][1][0].tolist() == ring.tolist() and st == {"untwist_skipped": 1}
    assert gm.check_faces(_part_of(out))
    # The same edge as a chord between two tile-edge points that are not neighbours along the tile
    # edge (a road cutting a tile corner): inside the tile, repaired.
    c = (10000, 0)  # a tile-edge point between them
    st = {}
    out = gm._untwist([(0, [ring])], st, boundary={frozenset((tuple(a.tolist()), c)), frozenset((c, tuple(b.tolist())))})
    assert st == {"untwisted": 1} and gm.check_faces(_part_of(out)) == []


def test_a_spur_left_by_the_tile_edge_fit_in_a_terrain_face_is_dropped():
    # A paved sliver from the tile edge (30 mm wide there: both feet snap onto one decided point)
    # whose tip touches a gravel patch: the ground face around it keeps a spur out to the tip
    # (the patch uses the tip, so _drop_spikes leaves it), which the game cannot triangulate.
    S = 20000
    ring = np.array([[0, 0], [S, 0], [S, S], [10000, S], [0, S]])
    b = gm.TileBoundary(ring, np.zeros(len(ring), np.int64), {})
    quad = np.array([[0, 0], [S, 0], [S, S], [0, S]]) * gm.QUANT
    sliver = Polygon([(9.985, 20), (10.015, 20), (10, 12)])
    patch = Polygon([(10, 12), (12, 9), (8, 9)])
    part = gm.build(quad, {}, [("paved", sliver), ("gravel", patch)], [], boundary=b)
    assert b.stats.get("spurs") == 1
    assert gm.check_faces(part) == []


def _turned(v, deg, at=(262.0, -120.0)):
    """Ribbon vertices turned about the origin and moved: coordinates off the millimetre lattice."""
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.column_stack([v[:, 0] * c - v[:, 2] * s + at[0], v[:, 1], v[:, 0] * s + v[:, 2] * c + at[1]])


def _slits(poly, width=0.01):
    """The parts of `poly`'s closing it lacks that are longer than 0.3 m: hairline slits."""
    closed = poly.buffer(width, join_style="mitre").buffer(-width, join_style="mitre")
    return [q for q in getattr(closed.difference(poly), "geoms", [closed.difference(poly)]) if q.length / 2 > 0.3]


@pytest.mark.parametrize("deg", [0, 7, 34.6, 55.3, 81])
def test_a_ribbon_footprint_has_no_slits(deg):
    v, f = strip(-3.25, 3.25, -40, 40, 0.1, n=43)
    fp = gm.Soup(_turned(v, deg), f).footprint()
    assert not _slits(fp)
    assert fp.geom_type == "Polygon" and not fp.interiors
    assert fp.area == pytest.approx(6.5 * 80, abs=0.1)


@pytest.mark.parametrize("gap", [0.004, 0.047])  # rounding; ribbons that miss each other (14/8841/5674)
def test_a_slit_between_two_ribbons_of_a_road_is_closed(gap):
    """Two ribbons of one class whose ends meet off by a few millimetres: no hairline of terrain
    (pinned to the wall top beside the road) may stay between them."""
    a, f = strip(-3.25, 3.25, -40, 0, 0.1)
    b, g = strip(-3.25, 3.25, gap, 40, 0.1)
    wall, h = strip(3.25, 5.25, -40, 40, 1.1)
    soups = {"road": gm.Soup(np.vstack([a, b]), np.vstack([f, g + len(a)])), "path": gm.Soup(wall, h)}
    part = gm.build(QUAD, soups, [], [], chunk=1000.0)
    road = shapely.union_all([part.polygon(q) for q in part.faces if gm.CLASSES[q.cls] == "road"])  # chunks
    assert road.geom_type == "Polygon" and not _slits(road, 0.03)
    m = gm.mesh(part, plane, AXIS, AXIS)
    inside = [t for t, c in zip(m.tris, m.cls) if c == gm.WALL and (np.abs(m.verts[t][:, 0]) < 3.0).any()
              and (np.abs(m.verts[t][:, 2]) < 39).all()]
    assert not inside


def test_closing_keeps_real_gaps_and_the_outline():
    """A median of 20 cm between two carriageways stays; the closing moves no outline vertex."""
    a, f = strip(-3.25, 0.0, -40, 40, 0.1)
    b, g = strip(0.2, 3.25, -40, 40, 0.1)
    fp = gm._close_slits(gm.Soup(np.vstack([a, b]), np.vstack([f, g + len(a)])).footprint())
    assert fp.geom_type == "MultiPolygon" and len(fp.geoms) == 2
    assert fp.area == pytest.approx((3.25 + 3.05) * 80, abs=1e-6)
    # With a slit to close beside it, the outline and the median stay where they are.
    c, h = strip(3.255, 6.0, -40, 40, 0.1)
    slit = gm.Soup(np.vstack([a, b, c]), np.vstack([f, g + len(a), h + len(a) + len(b)])).footprint()
    fp = gm._close_slits(slit)
    assert len(slit.geoms) == 3 and len(fp.geoms) == 2
    assert fp.symmetric_difference(slit.union(box(3.25, -40, 3.255, 40))).area < 1e-4  # a lattice step at its ends


def test_closing_never_fills_a_courtyard():
    """A block's sidewalk ring in Linz (14/8839/5674): with the 1 mm grid a union leaves on a
    geometry, GEOS's closing drops this hole of 2021 m2 altogether, and the courtyard became sidewalk."""
    yard = [(600.756, -577.965), (587.46, -628.726), (624.358, -638.666), (638.277, -588.141)]
    ring = Polygon([(598.807, -577.465), (606.553, -577.465), (638.777, -586.204), (638.777, -593.855),
                    (626.295, -639.166), (618.526, -639.166), (586.96, -630.663), (586.96, -622.734)], [yard])
    ring = shapely.set_precision(ring, gm.QUANT)
    assert gm._close_slits(ring).equals(ring)
    assert not len(gm.slits(ring, gm.SLIT))
    slit = Polygon([(586.9, -627.001), (586.9, -627.0), (587.95, -627.0)])  # a real one is still closed
    assert slit.intersection(ring).area > 4e-4
    assert slit.intersection(ring).difference(gm._close_slits(ring - slit)).area < 1e-6


def test_closing_leaves_sound_outlines_alone():
    """Neither the tip of a sharp concave corner nor the rounding noise along an edge is a slit."""
    corner = box(0, 0, 10, 10) - Polygon([(5, 5), (10, 4.2), (10, 5.8)])
    assert gm._close_slits(corner).equals(corner)
    v, f = strip(-3.25, 3.25, -40, 40, 0.1, n=43)
    for deg in (7, 34.6, 55.3, 81):
        assert not len(gm.slits(gm.Soup(_turned(v, deg), f).footprint(), gm.SLIT))


def test_build_leaves_no_hairline_face_in_a_road_whose_outline_still_has_one():
    """Snap rounding can open a slit after the outlines were closed: `build` absorbs it."""
    slit = Polygon([(-3.25, 0), (3.25, 0.002), (3.25, 0)])
    part = gm.build(QUAD, {}, [], [], chunk=1000.0, ranked=[
        ("road", box(-3.25, -40, 3.25, 40) - slit), ("sidewalk", box(3.25, -40, 5.25, 40))])
    road = shapely.union_all([part.polygon(q) for q in part.faces if gm.CLASSES[q.cls] == "road"])
    assert not _slits(road) and road.area == pytest.approx(6.5 * 80, abs=1e-6)


def test_a_hairline_face_inside_a_road_takes_its_class_and_a_kerb_sliver_does_not():
    road, terrain = gm.CLASSES.index("road"), gm.CLASSES.index("ground")
    slit = Polygon([(0, 0), (3, 0.001), (3, 0)])
    # The road all around the slit, and a hairline of ground along the outside of its edge.
    around = box(-2, -2, 5, 2) - slit
    kerb = box(-2, 2, 5, 2.005)
    faces = np.array([around, slit, kerb, box(-2, 2.005, 5, 9)], dtype=object)
    cls = np.array([road, terrain, terrain, terrain])
    gm._absorb_slits(faces, cls)
    assert cls.tolist() == [road, road, terrain, terrain]
