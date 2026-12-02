"""Regional style rules: how things look where OSM has no detail.

These belong to the planned `world` repo ("regional style rules"); they live here until
that repo exists. Each rule must stay data-driven so other regions can override it.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class LightingStyle:
    # Lamps hung on a cable across the street (typical for Linz town streets) where buildings
    # stand close to the road on both sides; masts elsewhere.
    suspended_classes: frozenset = frozenset({"residential", "tertiary", "secondary", "unclassified",
                                              "living_street", "primary"})
    suspended_max_wall_distance: float = 9.0  # m from the carriageway edge to a house wall
    suspended_spacing: float = 28.0  # m
    suspended_height: float = 7.0  # m above the road
    mast_height: float = 8.0  # m


@dataclass(frozen=True)
class RegionStyle:
    name: str
    lighting: LightingStyle = field(default_factory=LightingStyle)


LINZ = RegionStyle("AT-Linz")
DEFAULT = LINZ
