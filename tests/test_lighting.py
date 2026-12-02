import numpy as np

from omniabus_importer.lighting import LAMP_REACH, MAX_LEVEL, bake


def test_light_is_brightest_under_the_lamp_and_fades():
    heads = np.array([[0.0, 7.0, 0.0]])
    v = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [15.0, 0.0, 0.0], [LAMP_REACH + 1, 0.0, 0.0]])
    e = bake(v, heads)
    assert np.isclose(e[0], 1.0 / MAX_LEVEL)
    assert e[0] > e[1] > e[2] > 0.0
    assert e[3] == 0.0


def test_overlapping_lamps_saturate():
    heads = np.array([[0.0, 7.0, 0.0], [1.0, 7.0, 0.0]])
    assert bake(np.array([[0.5, 0.0, 0.0]]), heads)[0] == 1.0
