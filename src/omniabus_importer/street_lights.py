"""Street lights: mapped lamps (highway=street_lamp) plus generated lamps along lit roads.

Most roads carry `lit=yes` while individual lamps are rarely mapped, so lamps are placed
along lit roads at a class-dependent spacing, on the right-hand road edge (alternating sides
on wide roads), and skipped where a mapped lamp is already close.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely

# Spacing (m) by road class; roads with lit=no or unlisted classes get no generated lamps.
LAMP_SPACING = {"primary": 30.0, "secondary": 30.0, "tertiary": 32.0, "primary_link": 30.0,
                "secondary_link": 30.0, "tertiary_link": 32.0, "residential": 35.0,
                "unclassified": 40.0, "living_street": 30.0, "service": 40.0}
# Classes that count as lit unless tagged otherwise (urban default); service roads only if tagged.
LIT_BY_DEFAULT = {"primary", "secondary", "tertiary", "primary_link", "secondary_link",
                  "tertiary_link", "residential", "living_street"}
EDGE_OFFSET = 0.8  # m beyond the carriageway edge
MAPPED_RADIUS = 15.0  # m: no generated lamp this close to a mapped one
LAMP_HEIGHT = 8.0  # m


MAST, SUSPENDED = 0, 1


@dataclass
class Lamp:
    x: float
    z: float
    heading: float  # rad about +y: the arm points along (-sin, -cos) i.e. towards the road
    height: float = LAMP_HEIGHT
    kind: int = MAST
    # Suspended lamps: cable anchors (x, z) on both sides and whether each is a pole
    # (False = fixed to a house wall).
    anchors: tuple = ()


def is_lit(tags) -> bool:
    lit = tags.get("lit")
    if lit in ("no", "disused"):
        return False
    if lit in ("yes", "automatic", "24/7", "sunset-sunrise", "limited"):
        return True
    return tags.get("highway") in LIT_BY_DEFAULT


def lamps_along(line: np.ndarray, half_width: float, highway: str, oneway: bool) -> list[Lamp]:
    """Lamps along a road centre line (x, z points), on the right edge; wide two-way roads
    alternate between both edges."""
    spacing = LAMP_SPACING.get(highway)
    if spacing is None or len(line) < 2:
        return []
    seg = np.linalg.norm(np.diff(line, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    alternate = half_width >= 4.5 and not oneway
    lamps = []
    for k, d in enumerate(np.arange(spacing / 2, cum[-1], spacing)):
        i = min(int(np.searchsorted(cum, d, side="right")) - 1, len(seg) - 1)
        t = (d - cum[i]) / max(seg[i], 1e-9)
        p = line[i] + (line[i + 1] - line[i]) * t
        fwd = (line[i + 1] - line[i]) / max(seg[i], 1e-9)
        right = np.array([-fwd[1], fwd[0]])  # x, z: right of the travel direction
        side = -1.0 if (alternate and k % 2 == 1) else 1.0
        pos = p + right * side * (half_width + EDGE_OFFSET)
        towards_road = -right * side
        heading = float(np.arctan2(-towards_road[0], -towards_road[1]))
        lamps.append(Lamp(float(pos[0]), float(pos[1]), heading))
    return lamps


def drop_near_mapped(generated: list[Lamp], mapped: list[Lamp]) -> list[Lamp]:
    if not mapped:
        return generated
    m = np.array([[l.x, l.z] for l in mapped])
    keep = []
    for l in generated:
        if np.min(np.hypot(m[:, 0] - l.x, m[:, 1] - l.z)) >= MAPPED_RADIUS:
            keep.append(l)
    return keep


class Walls:
    """The building footprints (one shapely geometry, e.g. their union) with an index of its parts:
    a wall ray is intersected with the parts near it only. On the footprints of a dense build cell
    (tens of thousands) intersecting every ray with all of them took most of a build. The parts
    near a ray are all the parts it meets, so the intersection has the same points."""

    def __init__(self, footprints):
        self.parts = shapely.get_parts(footprints)
        self.tree = shapely.STRtree(self.parts)

    def intersection(self, ray):
        near = np.sort(self.tree.query(ray, predicate="intersects"))
        if not len(near):
            return shapely.LineString()
        return ray.intersection(shapely.multipolygons(self.parts[near]) if len(near) > 1 else self.parts[near[0]])


def suspended_along(line: np.ndarray, half_width: float, buildings, style) -> tuple[list[Lamp], list[float]]:
    """Cable-suspended lamps over the road centre where house walls are close on both sides.

    `buildings`: `Walls`, or a shapely geometry of all footprints, or None. Returns (lamps,
    distances of stretches that did NOT qualify, so masts can be used there instead).
    """
    from shapely.geometry import LineString

    if buildings is not None and not isinstance(buildings, Walls):
        buildings = Walls(buildings)

    spacing = style.suspended_spacing
    reach = half_width + style.suspended_max_wall_distance
    seg = np.linalg.norm(np.diff(line, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    lamps, rejected = [], []
    for d in np.arange(spacing / 2, cum[-1], spacing):
        i = min(int(np.searchsorted(cum, d, side="right")) - 1, len(seg) - 1)
        t = (d - cum[i]) / max(seg[i], 1e-9)
        p = line[i] + (line[i + 1] - line[i]) * t
        fwd = (line[i + 1] - line[i]) / max(seg[i], 1e-9)
        right = np.array([-fwd[1], fwd[0]])
        walls = []
        for side in (1.0, -1.0):
            ray = LineString([p + right * side * half_width, p + right * side * reach])
            hit = None
            if buildings is not None:
                inter = buildings.intersection(ray)
                if not inter.is_empty:
                    pts = np.array([c for g in getattr(inter, "geoms", [inter]) for c in g.coords])
                    k = int(np.argmin(np.linalg.norm(pts - p, axis=1)))
                    hit = pts[k]
            walls.append(hit)
        if walls[0] is None or walls[1] is None:
            rejected.append(float(d))
            continue
        heading = float(np.arctan2(-fwd[0], -fwd[1]))
        lamps.append(Lamp(float(p[0]), float(p[1]), heading, style.suspended_height, SUSPENDED,
                          ((float(walls[0][0]), float(walls[0][1]), False),
                           (float(walls[1][0]), float(walls[1][1]), False))))
    return lamps, rejected
