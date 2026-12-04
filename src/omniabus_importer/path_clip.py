"""Footways, paths and cycleways must not be draped over the carriageway: where a path crosses
a road (a pedestrian crossing, or a path that simply continues on the other side) the ribbon is
cut at the drivable surface, so the asphalt and its zebra paint stay visible."""

from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import LineString

EDGE_TOLERANCE = 1e-3  # m, a path that only grazes the surface edge is not cut
MIN_PIECE = 1.0  # shorter leftovers (between two roads, at a kerb) are not worth a ribbon


class Drivable:
    """Carriageway and junction polygons with a spatial index (a region has ~10k of them)."""

    def __init__(self, polys: list):
        self.polys = [p for p in polys if p is not None and not p.is_empty]
        self.tree = shapely.STRtree(self.polys) if self.polys else None

    def near(self, geom):
        """Union of the polygons touching `geom`, or None."""
        if self.tree is None:
            return None
        hit = self.tree.query(geom, predicate="intersects")
        return shapely.union_all([self.polys[i] for i in hit]) if len(hit) else None


def drivable_surface(roads: list[tuple[LineString, float]], junction_polys: list) -> Drivable | None:
    """The carriageways (centre line, width) and the junction polygons as one surface, or None."""
    d = Drivable([ln.buffer(w / 2, cap_style="flat") for ln, w in roads] + list(junction_polys))
    return d if d.polys else None


def clip_path(xz: np.ndarray, drivable: Drivable | None) -> list[np.ndarray]:
    """The parts of the polyline `xz` (n, 2) outside the drivable surface, in path order.

    Only the path's centre line is cut: a path running alongside a road keeps its full ribbon
    (it overlaps the road edge by up to half its width, flush with the road)."""
    if drivable is None:
        return [xz]
    line = LineString(xz)
    surface = drivable.near(line)
    # A path along a carriageway edge only touches it: that is not a crossing.
    if surface is None or not line.intersects(surface.buffer(-EDGE_TOLERANCE)):
        return [xz]
    out = []
    rest = line.difference(surface)
    for g in getattr(rest, "geoms", [rest]):
        if g.geom_type == "LineString" and g.length >= MIN_PIECE:
            out.append(np.asarray(g.coords)[:, :2])
    return out


def overlap_area(ribbons: list[tuple[np.ndarray, float]], drivable: Drivable | None) -> float:
    """Total area (m²) of the path ribbons (polyline, width) lying on the drivable surface."""
    if drivable is None:
        return 0.0
    total = 0.0
    for xz, w in ribbons:
        ribbon = LineString(xz).buffer(w / 2, cap_style="flat")
        surface = drivable.near(ribbon)
        if surface is not None:
            total += ribbon.intersection(surface).area
    return total
