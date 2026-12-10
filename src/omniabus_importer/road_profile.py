"""Road cross-sections from OSM tags: lanes, carriageway width, markings, sidewalks.

All widths in metres. Lateral offsets are measured from the OSM centre line,
positive to the left of the way direction.
"""

from __future__ import annotations

import math

from dataclasses import dataclass, field

# Lane width (m) by highway class; service roads are single-lane by default.
LANE_WIDTH = {
    "motorway": 3.5, "trunk": 3.5, "primary": 3.25, "secondary": 3.25, "tertiary": 3.0,
    "motorway_link": 3.5, "trunk_link": 3.5, "primary_link": 3.25, "secondary_link": 3.25,
    "tertiary_link": 3.0, "unclassified": 2.9, "residential": 2.9, "living_street": 3.0,
    "busway": 3.5, "service": 3.5,
}
DRAW_RANK = {
    "motorway": 9, "trunk": 8, "primary": 7, "secondary": 6, "tertiary": 5, "motorway_link": 4,
    "trunk_link": 4, "primary_link": 4, "secondary_link": 4, "tertiary_link": 4,
    "unclassified": 3, "residential": 3, "busway": 3, "living_street": 2, "service": 1,
}
# Footways, paths and cycleways are drawn as paved strips (no vehicle traffic).
PATH_WIDTH = {"footway": 2.0, "pedestrian": 4.0, "path": 1.5, "cycleway": 2.0, "steps": 1.5}

SIDEWALK_WIDTH = 2.0
ONE_LANE_SHOULDER = 0.5
KERB_HEIGHT = 0.12
MARKING_WIDTH = 0.12
# Classes that get a centre line on two-way roads without explicit lane tags.
CENTRE_LINE_CLASSES = {"motorway", "trunk", "primary", "secondary", "tertiary", "primary_link",
                       "secondary_link", "tertiary_link"}
EDGE_LINE_CLASSES = {"motorway", "trunk", "primary", "secondary"}


@dataclass
class Marking:
    offset: float  # lateral position of the line centre
    dashed: bool


@dataclass
class RoadProfile:
    highway: str
    oneway: bool
    lanes: int
    width: float  # carriageway
    rank: int
    sidewalk_left: bool = False
    sidewalk_right: bool = False
    markings: list[Marking] = field(default_factory=list)
    oneway_reverse: bool = False  # oneway=-1: traffic runs against the way direction
    centre_offset: float = 0.0  # between the two directions (two-way roads with 2+ lanes)
    maxspeed: float | None = None  # km/h, if tagged
    roundabout: bool = False

    @property
    def total_half_width(self) -> float:
        side = SIDEWALK_WIDTH if (self.sidewalk_left or self.sidewalk_right) else 0.0
        return self.width / 2 + side


def _float(v: str | None) -> float | None:
    if not v:
        return None
    try:
        f = float(v.replace("m", "").replace(",", ".").strip())
    except ValueError:
        return None
    return f if math.isfinite(f) else None


def _sidewalks(tags) -> tuple[bool, bool]:
    """Sidewalks attached to the carriageway (not mapped as separate ways)."""
    both = tags.get("sidewalk:both")
    s = tags.get("sidewalk")
    left = tags.get("sidewalk:left")
    right = tags.get("sidewalk:right")
    yes = ("yes",)
    l = left in yes or both in yes or s in ("both", "left", "yes")
    r = right in yes or both in yes or s in ("both", "right", "yes")
    return l, r


# Implicit speed limits (maxspeed=AT:urban etc.), km/h.
IMPLICIT_SPEED = {"urban": 50.0, "rural": 100.0, "motorway": 130.0, "trunk": 100.0, "living_street": 5.0,
                  "zone30": 30.0, "zone:30": 30.0}


def int_tag(value: str | None, lo: int, hi: int) -> int | None:
    """A plain ASCII integer tag value within lo..hi, else None (str.isdigit() also accepts
    characters such as "²" that int() rejects)."""
    if not value:
        return None
    v = value.strip()
    if not (v.isascii() and v.isdigit()) or len(v) > 9:
        return None
    n = int(v)
    return n if lo <= n <= hi else None


def maxspeed(value: str | None) -> float | None:
    """Speed limit in km/h from an OSM maxspeed value ("50", "30 mph", "AT:urban"), or None."""
    if not value:
        return None
    v = value.strip()
    if ":" in v:
        return IMPLICIT_SPEED.get(v.split(":", 1)[1].lower())
    mph = v.endswith("mph")
    num = v[:-3].strip() if mph else v
    n = int_tag(num, 1, 200)
    if n is None:
        return None
    return float(round(n * 1.609344)) if mph else float(n)


def road_profile(tags) -> RoadProfile | None:
    """Cross-section for a drivable OSM highway, or None if the way is not drivable."""
    hw = tags.get("highway")
    if hw not in LANE_WIDTH:
        return None
    oneway = tags.get("oneway") in ("yes", "1", "-1") or tags.get("junction") == "roundabout" \
        or hw in ("motorway", "motorway_link")
    lanes_tag = tags.get("lanes")
    lanes = int_tag(lanes_tag, 1, 20)
    if lanes is None:
        lanes = 1 if (oneway or hw == "service") else 2
    lane_w = LANE_WIDTH[hw]
    width = _float(tags.get("width")) or lanes * lane_w
    if oneway and lanes == 1 and not tags.get("width") and hw not in ("service", "living_street"):
        width += 2 * ONE_LANE_SHOULDER  # single-lane ramps/one-ways have edge strips (bus off-tracking)
    width = max(width, 3.0)
    left, right = _sidewalks(tags)
    p = RoadProfile(hw, oneway, lanes, width, DRAW_RANK[hw], left, right,
                    oneway_reverse=tags.get("oneway") == "-1", maxspeed=maxspeed(tags.get("maxspeed")),
                    roundabout=tags.get("junction") in ("roundabout", "circular"))

    if lanes >= 2 and hw not in ("service", "living_street"):
        actual_lane = width / lanes
        if not oneway:
            ft = tags.get("lanes:forward")
            forward = int_tag(ft, 1, lanes - 1) or (lanes + 1) // 2
            # Forward lanes are on the right (right-hand traffic).
            p.centre_offset = width / 2 - (lanes - forward) * actual_lane
            # Centre line between the directions: only on bigger roads unless lanes are tagged.
            if hw in CENTRE_LINE_CLASSES or lanes_tag:
                p.markings.append(Marking(offset=p.centre_offset, dashed=lanes <= 3))
            dividers = [i for i in range(1, lanes) if i != lanes - forward]
        else:
            dividers = list(range(1, lanes))
        for i in dividers:
            p.markings.append(Marking(offset=width / 2 - i * actual_lane, dashed=True))
    if hw in EDGE_LINE_CLASSES:
        inset = 0.25
        p.markings += [Marking(width / 2 - inset, False), Marking(-width / 2 + inset, False)]
    return p


def path_width(tags) -> float | None:
    hw = tags.get("highway")
    if hw not in PATH_WIDTH:
        return None
    return _float(tags.get("width")) or PATH_WIDTH[hw]
