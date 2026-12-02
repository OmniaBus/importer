import numpy as np
from shapely.geometry import Polygon

from omniabus_importer.buildings import building_mesh, building_spec, colours, facade_uv

SQUARE = Polygon([(0, 0), (10, 0), (10, 8), (0, 8)])


def test_heights_from_levels_height_and_defaults():
    assert building_spec(1, {"building": "apartments", "building:levels": "5", "roof:shape": "flat"}, SQUARE).height == 15.0
    assert building_spec(2, {"building": "yes", "height": "12", "roof:shape": "flat"}, SQUARE).height == 12.0
    assert building_spec(3, {"building": "house"}, SQUARE).height == 6.0
    assert building_spec(4, {"building": "garage"}, SQUARE).height == 3.0
    assert building_spec(5, {"building": "yes"}, Polygon([(0, 0), (1, 0), (1, 1)])) is None


def test_houses_get_gabled_roofs_flat_roofs_stay_flat():
    assert building_spec(1, {"building": "house"}, SQUARE).gabled
    assert not building_spec(2, {"building": "apartments"}, SQUARE).gabled
    assert not building_spec(3, {"building": "house", "roof:shape": "flat"}, SQUARE).gabled
    l_shape = Polygon([(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)])
    assert not building_spec(4, {"building": "house"}, l_shape).gabled  # not rectangular


def test_meshes_face_outwards_and_sit_on_the_ground():
    spec = building_spec(7, {"building": "house"}, SQUARE)
    walls, roof = building_mesh(spec, base=100.0)
    assert np.isclose(walls.vertices[:, 1].min(), 99.5)
    assert np.isclose(walls.vertices[:, 1].max(), 106.0)
    assert walls.volume > 0, "outward-facing closed mesh has positive volume"
    top = walls.face_normals[np.isclose(walls.triangles_center[:, 1], 106.0)]
    assert np.all(top[:, 1] > 0.99)
    assert roof is not None and roof.vertices[:, 1].max() > 106.0
    centre = np.array([5.0, 106.0, 4.0])
    assert np.all(np.einsum("ij,ij->i", roof.face_normals, roof.triangles_center - centre) > 0)


def test_colours_are_deterministic():
    assert colours(123, True) == colours(123, True)


def test_levels_and_facade_uv():
    assert building_spec(1, {"building": "apartments", "building:levels": "5"}, SQUARE).levels == 5
    assert building_spec(2, {"building": "house"}, SQUARE).levels == 2
    assert building_spec(3, {"building": "yes", "height": "12", "roof:shape": "flat"}, SQUARE).levels == 4
    uv = facade_uv(3, 262.5, 5, 277.5)
    assert np.allclose(uv[0], [5762.5, 277.5])
    levels, rest = divmod(uv[0, 0], 1000.0)
    assert levels == 5 and np.isclose(rest - 500.0, 262.5)
