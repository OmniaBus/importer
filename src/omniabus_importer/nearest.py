"""Nearest point on the lines of a large geometry, through a segment index.

`shapely.ops.nearest_points(lines, p)` walks every segment of `lines` for each query: on the union
of a dense cell's roads or blocked areas (~10^6 segments) a few thousand queries take many minutes.
`NearestEdge` indexes the segments once and gives the same point: GEOS takes the first segment (in
component and vertex order) at the smallest distance and its closest point; here the segment index
finds every segment at that distance, the first of them is taken, and its closest point is computed
by GEOS on that one segment, with the same arithmetic."""

from __future__ import annotations

import numpy as np
import shapely
import shapely.ops


class NearestEdge:
    def __init__(self, lines):
        """`lines`: a (multi)linestring, e.g. the boundary of the blocked areas, or a road union."""
        parts = shapely.get_parts(lines)
        xy, part = shapely.get_coordinates(parts, return_index=True)
        same = part[1:] == part[:-1]  # consecutive vertices of one component
        a, b = xy[:-1][same], xy[1:][same]
        self.segments = shapely.linestrings(np.stack([a, b], axis=1)) if len(a) else np.empty(0, object)
        self.tree = shapely.STRtree(self.segments)

    def __len__(self) -> int:
        return len(self.segments)

    def nearest(self, p: shapely.Point) -> shapely.Point:
        """The point of the lines nearest to `p` (as `nearest_points(lines, p)[0]`)."""
        if not len(self.segments):
            raise ValueError("no lines to be near to")
        hits = self.tree.query_nearest(p, all_matches=True)
        return shapely.ops.nearest_points(self.segments[int(hits.min())], p)[0]

    def nearest_xy(self, points) -> np.ndarray:
        """(n, 2) points of the lines nearest to each of the (point) geometries `points` (as the
        far ends of `shortest_line(points, lines)`)."""
        points = np.asarray(points, dtype=object)
        if not len(self.segments):
            raise ValueError("no lines to be near to")
        first = np.full(len(points), len(self.segments))
        if len(points):
            i, k = self.tree.query_nearest(points, all_matches=True)
            np.minimum.at(first, i, k)
        lines = shapely.shortest_line(points, self.segments[first])
        return shapely.get_coordinates(lines).reshape(-1, 2, 2)[:, 1]
