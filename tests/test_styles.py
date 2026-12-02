import dataclasses

import pytest

from omniabus_importer.styles import DEFAULT, LINZ, LightingStyle, RegionStyle


def test_default_region_is_linz():
    assert DEFAULT is LINZ and LINZ.name == "AT-Linz"


def test_linz_lighting_rules():
    s = LINZ.lighting
    # Cable-suspended lamps only on town street classes, never on motorways or tracks.
    assert {"residential", "tertiary", "secondary", "primary"} <= s.suspended_classes
    assert not s.suspended_classes & {"motorway", "trunk", "service", "track", "footway"}
    assert s.suspended_height < s.mast_height
    assert s.suspended_max_wall_distance > 0 and s.suspended_spacing > 0


def test_styles_are_immutable_and_overridable():
    with pytest.raises(dataclasses.FrozenInstanceError):
        LINZ.name = "x"
    other = RegionStyle("XX-Test", LightingStyle(suspended_classes=frozenset({"residential"})))
    assert other.lighting.suspended_classes == {"residential"}
    assert other.lighting.mast_height == LightingStyle().mast_height  # unspecified rules keep defaults
