"""Where the stops of a route lie along it, and on which side their platforms are (ADR 0020).

Shared by the line catalogue (`stop_m`, `run_s`) and the tile build (`stops` of the route pieces),
so both place a stop on the same pass of a street the route drives twice.

A stop is projected onto the route in stop order: of the places where the route passes near a stop,
the combination with the smallest total distance is taken in which no stop lies before the previous
one. A route that drives a street out and back, a loop or a circular line passes a stop several
times; the order decides, and where it leaves a choice, the pass with the platform on the right of
the travel direction wins (right-hand traffic).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

EARTH_RADIUS_M = 6_371_008.8  # as catalogue.haversine_m
CANDIDATE_SLACK = 40.0  # m: a pass this much farther away than the nearest one is still considered
LEFT_PENALTY = 10.0  # m: what a pass with the platform on the left counts as extra distance
ORDER_TOLERANCE = 30.0  # m: two stops swapped by less (a pole mapped a little off) still are in order
ORDER_PENALTY = 100_000.0  # going back along the route: only if nothing else is possible
SIDE_REACH = 30.0  # m along the route around the stop where its platform is looked at

LatLon = tuple[float, float]  # degrees


class Track:
    """A route's way chains as one line with a running distance; the jump between two chains (a gap
    of the relation) has no length and no segment."""

    def __init__(self, chains: Sequence[Sequence[LatLon]]):
        lines = [np.asarray(c, float) for c in chains if len(c) >= 2]
        a, b = [p[:-1] for p in lines], [p[1:] for p in lines]  # segment start / end points
        self.a = np.vstack(a) if a else np.empty((0, 2))
        self.b = np.vstack(b) if b else np.empty((0, 2))
        la, lb = np.radians(self.a), np.radians(self.b)
        h = (np.sin((lb[:, 0] - la[:, 0]) / 2) ** 2
             + np.cos(la[:, 0]) * np.cos(lb[:, 0]) * np.sin((lb[:, 1] - la[:, 1]) / 2) ** 2)
        self.seg = 2 * EARTH_RADIUS_M * np.arcsin(np.minimum(1.0, np.sqrt(h)))
        self.cum = np.concatenate([[0.0], np.cumsum(self.seg)])  # distance at each segment start, and the end
        self.length = float(self.cum[-1])
        # Distances at which a new chain starts.
        self.breaks = [float(self.cum[i]) for i in np.cumsum([len(x) for x in a])[:-1]] if a else []

    def at(self, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(lat, lon) in degrees at distances `s` (clamped to the route)."""
        s = np.clip(np.asarray(s, float), 0.0, self.length)
        i = np.clip(np.searchsorted(self.cum, s, side="right") - 1, 0, len(self.seg) - 1)
        t = np.clip((s - self.cum[i]) / np.maximum(self.seg[i], 1e-9), 0.0, 1.0)[:, None]
        p = self.a[i] + t * (self.b[i] - self.a[i])
        return p[:, 0], p[:, 1]

    def local(self, points: np.ndarray, first: int = 0, last: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Segment starts and vectors (north, east) in metres around each of `points` (lat, lon):
        two arrays (points, segments, 2). Flat, so good near the point."""
        scale = np.radians(1.0) * EARTH_RADIUS_M * np.stack([np.ones(len(points)), np.cos(np.radians(points[:, 0]))], 1)
        a = (self.a[None, first:last] - points[:, None]) * scale[:, None]
        ab = (self.b[None, first:last] - self.a[None, first:last]) * scale[:, None]
        return a, ab


@dataclass(frozen=True)
class Match:
    s: float  # metres along the route
    distance: float  # metres from the stop to the route there
    in_order: bool  # False: this stop lies before the previous one (by more than ORDER_TOLERANCE)


def _nearest(a: np.ndarray, ab: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per segment (last but one axis): (parameter 0..1, distance) of the point nearest the origin."""
    t = np.clip(-(a[..., 0] * ab[..., 0] + a[..., 1] * ab[..., 1])
                / np.maximum(ab[..., 0] ** 2 + ab[..., 1] ** 2, 1e-12), 0.0, 1.0)
    return t, np.hypot(a[..., 0] + t * ab[..., 0], a[..., 1] + t * ab[..., 1])


def side_of(track: Track, s: float, platform: LatLon) -> str:
    """"right" or "left": the side of the travel direction at distance `s` on which `platform` lies."""
    first = max(int(np.searchsorted(track.cum, s - SIDE_REACH, side="right")) - 1, 0)
    last = max(int(np.searchsorted(track.cum, s + SIDE_REACH, side="left")), first + 1)
    a, ab = track.local(np.array([platform], float), first, last)
    d = np.where(track.seg[first:last] > 0.0, _nearest(a, ab)[1][0], np.inf)
    k = int(np.argmin(d))
    # The platform is the origin: the cross product of the direction and the way to it.
    (north, east), (to_north, to_east) = ab[0, k], -a[0, k]
    cross = east * to_north - north * to_east
    return "left" if cross > 1e-6 and d[k] > 0.05 else "right"


def _step_cost(step: float) -> float:
    """What going `step` metres on to the next stop adds to the distances: nothing, unless it is back."""
    return 0.0 if step >= 0.0 else -step if step >= -ORDER_TOLERANCE else ORDER_PENALTY


def match_stops(track: Track, stops: Sequence[LatLon], platforms: Sequence[LatLon | None]) -> list[Match] | None:
    """The place of every stop along `track`, in stop order (see the module docstring); None without
    a route. `platforms`: the platform of each stop where there is one apart from the stop itself."""
    if not len(track.seg):
        return None
    if not len(stops):
        return []
    t, d = _nearest(*track.local(np.asarray(stops, float)))
    padded = np.pad(d, ((0, 0), (1, 1)), constant_values=np.inf)
    near = (d <= padded[:, :-2]) & (d <= padded[:, 2:]) & (d <= d.min(axis=1, keepdims=True) + CANDIDATE_SLACK)
    options: list[list[tuple[float, float, float]]] = []  # per stop: (s, distance, cost)
    for i, platform in enumerate(platforms):
        places: list[tuple[float, float]] = []
        for k in np.flatnonzero(near[i]).tolist():
            s = float(track.cum[k] + t[i, k] * track.seg[k])
            if not places or s - places[-1][0] > 0.01:  # at a node both of its segments are nearest
                places.append((s, round(float(d[i, k]), 3)))  # to the mm: equal passes tie exactly
        ambiguous = platform is not None and len(places) > 1
        options.append([(s, dist, dist + (LEFT_PENALTY if ambiguous and side_of(track, s, platform) == "left" else 0.0))
                        for s, dist in places])
    # Cheapest sequence; ties go to the earlier pass.
    best: list[list[tuple[float, int]]] = []  # per stop and option: (total cost, previous option)
    for i, opts in enumerate(options):
        row = []
        for s, _d, cost in opts:
            if i == 0:
                row.append((cost, -1))
                continue
            row.append(min((total + cost + _step_cost(s - options[i - 1][j][0]), j)
                           for j, (total, _p) in enumerate(best[-1])))
        best.append(row)
    out: list[Match] = []
    k = min(range(len(best[-1])), key=lambda j: (best[-1][j][0], j))
    for i in range(len(options) - 1, -1, -1):
        s, d, _cost = options[i][k]
        k_prev = best[i][k][1]
        out.append(Match(s, d, i == 0 or s - options[i - 1][k_prev][0] >= -ORDER_TOLERANCE))
        k = k_prev
    return out[::-1]
