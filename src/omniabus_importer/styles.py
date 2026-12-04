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


# Region keys (ADR 0014 §4: country / state / city, most general first) by coarse bounding box
# (min lon, min lat, max lon, max lat) of the region's centre. Interim: boxes, not boundaries —
# override with RegionConfig.region_keys where a box is wrong (e.g. at a border).
REGION_BOXES = (
    ("at", (9.53, 46.37, 17.16, 49.02)),
    ("at.ooe", (12.75, 47.46, 14.99, 48.77)),
    ("at.ooe.linz", (14.20, 48.24, 14.40, 48.38)),
)


def region_keys(lon: float, lat: float) -> list[str]:
    keys = []
    for key, (w, s, e, n) in REGION_BOXES:
        if w <= lon <= e and s <= lat <= n and (not keys or key.startswith(keys[-1] + ".")):
            keys.append(key)
    return keys


@dataclass(frozen=True)
class StopPoleStyle:
    """Importer-side rule for a regional stop-pole variant (class `bus_stop.pole.<suffix>`): stops
    whose operator or network names the local operator, or untagged stops of the region."""

    region: str
    suffix: str
    operators: tuple[str, ...]
    untagged: bool = True

    def applies(self, keys: list[str], tags: dict) -> bool:
        if self.region not in keys:
            return False
        who = " ".join(str(tags.get(k, "")) for k in ("operator", "network")).lower().replace(" ", "")
        if not who.strip():
            return self.untagged
        return any(o in who for o in self.operators)


STOP_POLE_STYLES = (
    StopPoleStyle("at.ooe.linz", "linz_ag", ("linzag", "linzlinien")),
)


def pole_class(keys: list[str], tags: dict) -> str:
    for st in STOP_POLE_STYLES:
        if st.applies(keys, tags):
            return f"bus_stop.pole.{st.suffix}"
    return "bus_stop.pole"
