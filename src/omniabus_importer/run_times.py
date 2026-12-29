"""Stop distances and scheduled run times of a catalogue variant (`stop_m`, `run_s`, ADR 0020 §3).

The times are generated, not a timetable: the fastest run a bus can drive with the limits below, plus
a fixed time per signalised junction and per stop.

- **Speed limit** per way: `maxspeed` (`maxspeed:forward`/`:backward` in the travel direction first),
  else an implicit limit (`maxspeed:type`, `source:maxspeed`, `zone:traffic` = `AT:urban` ...), else a
  default for the road class. An untagged through road is taken as rural (80 km/h) unless it is a
  short piece (`TOWN_PIECE`) between limits of a town (at most 50 km/h) or residential streets. A bus drives at most 80 km/h, 100 km/h on
  motorways and trunk roads.
- **Curves:** at most `CURVE_ACCEL` sideways, from the turn of the route over `CURVE_REACH` metres.
- **Stops:** a full stop at each, with constant acceleration and braking.
- **Lights:** `SIGNAL_S` per junction with traffic lights for the travel direction; lights within
  `SIGNAL_JOIN` metres are one junction.
- **Dwell:** `DWELL_S` at every stop between the first and the last.

`run_s[i]` is the departure at stop i, in whole seconds after the departure at the first stop
(`run_s[0]` = 0); for the last stop it is the arrival.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .road_profile import maxspeed
from .stop_match import Match, Track

ACCEL = 0.8  # m/s²
BRAKE = 1.0  # m/s²
CURVE_ACCEL = 1.6  # m/s² sideways (ADR 0020 §3)
CURVE_REACH = 15.0  # m of route before and after a point its curvature is measured over
DWELL_S = 20.0
SIGNAL_S = 15.0
SIGNAL_JOIN = 60.0  # m along the route
STEP = 5.0  # m between the samples of the speed profile

TOWN_LIMIT = 50.0  # km/h
RURAL_LIMIT = 80.0
TOWN_PIECE = 1000.0  # m: a longer untagged piece between two 50 km/h zones is the road between two villages
BUS_LIMIT = 80.0
FAST_ROAD_LIMIT = 100.0  # motorways and trunk roads
MIN_LIMIT = 10.0  # walking-pace streets and odd tags
FAST_ROADS = ("motorway", "motorway_link", "trunk", "trunk_link")
# Without a limit of their own: whatever surrounds them, these are driven slowly.
CLASS_LIMIT = {"residential": 50.0, "busway": 50.0, "unclassified": 50.0, "service": 30.0, "track": 30.0,
               "living_street": MIN_LIMIT, "pedestrian": MIN_LIMIT}
TOWN_CLASSES = ("residential", "living_street", "pedestrian")
IMPLICIT_TAGS = ("maxspeed:type", "source:maxspeed", "zone:traffic")

Entry = Sequence[int]  # (node id, lat_e6, lon_e6, way id, index in the way): what chain_nodes chains


@dataclass(frozen=True)
class RunTimes:
    stop_m: list[int]
    run_s: list[int]


def tagged_limit(tags: dict[str, str], forward: bool) -> float | None:
    """The way's own limit in km/h in the travel direction, tagged or implied by a zone tag."""
    values = [tags.get("maxspeed:forward" if forward else "maxspeed:backward"), tags.get("maxspeed")]
    values += [tags[k] for k in IMPLICIT_TAGS if ":" in tags.get(k, "")]
    return next((v for v in map(maxspeed, values) if v is not None), None)


def bus_limits(tags: Sequence[dict[str, str]], forward: Sequence[bool], lengths: Sequence[float]) -> np.ndarray:
    """Speed limit in km/h for a bus on each of the consecutive route sections (`lengths` in m)."""
    own = [tagged_limit(t, f) for t, f in zip(tags, forward)]
    highways = [t.get("highway", "") for t in tags]
    fast = [h in FAST_ROADS for h in highways]
    known = [v if v is not None else FAST_ROAD_LIMIT if f else CLASS_LIMIT.get(h)
             for v, f, h in zip(own, fast, highways)]
    # What a section says about the untagged through road next to it: its tag, or its class in a town.
    hint = [v if v is not None or h not in TOWN_CLASSES else CLASS_LIMIT[h] for v, h in zip(own, highways)]
    out = np.empty(len(own))
    i = 0
    while i < len(own):
        j = i + 1
        v = known[i]
        if v is None:  # a piece i..j of untagged through road
            while j < len(own) and known[j] is None:
                j += 1
            around = [hint[k] for k in (i - 1, j) if 0 <= k < len(own) and hint[k] is not None]
            town = bool(around) and max(around) <= TOWN_LIMIT and sum(lengths[i:j]) <= TOWN_PIECE
            v = TOWN_LIMIT if town else RURAL_LIMIT
        out[i:j] = min(max(v, MIN_LIMIT), FAST_ROAD_LIMIT if fast[i] else BUS_LIMIT)
        i = j
    return out


def curve_speed(track: Track, s: np.ndarray) -> np.ndarray:
    """Speed in m/s at distances `s` that keeps the sideways acceleration within CURVE_ACCEL."""
    def points(d):
        lat, lon = track.at(d)
        return np.column_stack([np.radians(lon) * np.cos(np.radians(track.a[0, 0])), np.radians(lat)])

    here = points(s)
    back, ahead = here - points(s - CURVE_REACH), points(s + CURVE_REACH) - here
    cross = back[:, 0] * ahead[:, 1] - back[:, 1] * ahead[:, 0]
    turn = np.abs(np.arctan2(cross, (back * ahead).sum(axis=1)))
    return np.sqrt(CURVE_ACCEL * CURVE_REACH / np.maximum(turn, 1e-6))


def drive_seconds(limit: np.ndarray, s: np.ndarray, stops: np.ndarray) -> np.ndarray:
    """Driving time from the start to each sample: `limit` (m/s) at the ascending distances `s`,
    standing still at the samples `stops` (indices)."""
    v2 = limit.astype(float) ** 2
    v2[stops] = 0.0
    # v² may grow by 2·a per metre: a running minimum of v² - 2·a·s, once each way.
    v2 = np.minimum.accumulate(v2 - 2 * ACCEL * s) + 2 * ACCEL * s
    v2 = np.minimum.accumulate((v2 + 2 * BRAKE * s)[::-1])[::-1] - 2 * BRAKE * s
    v = np.sqrt(np.maximum(v2, 0.0))
    mean = (v[1:] + v[:-1]) / 2
    ds = np.diff(s)
    dt = np.divide(ds, mean, out=np.zeros_like(ds), where=mean > 1e-6)
    return np.concatenate([[0.0], np.cumsum(dt)])


def _samples(length: float, stop_s: np.ndarray) -> np.ndarray:
    """Every STEP metres, every stop, and a point between two stops (so that a leg is never one
    segment between two standstills)."""
    grid = np.arange(0.0, length, STEP)
    return np.unique(np.concatenate([grid, [length], stop_s, (stop_s[1:] + stop_s[:-1]) / 2]))


def run_times(chain: Sequence[Entry], ways: dict[str, list], way_tags: dict[str, dict[str, str]],
              signals: dict[str, str], track: Track, matches: Sequence[Match]) -> RunTimes:
    """Distances and times of the stops `matches` (in order) along the single chain `chain`."""
    first, along = _sections(chain, ways)
    last_seg = np.array([*first[1:], len(chain) - 1])
    lengths = track.cum[last_seg] - track.cum[first]
    limits = np.repeat(bus_limits([way_tags.get(str(chain[i + 1][3]), {}) for i in first], along, lengths.tolist()),
                       last_seg - np.array(first)) / 3.6
    forward = np.repeat(along, last_seg - np.array(first))

    stop_s = np.maximum.accumulate(np.array([m.s for m in matches]))
    s = _samples(track.length, stop_s)
    seg = np.clip(np.searchsorted(track.cum, s, side="right") - 1, 0, len(limits) - 1)
    at_node = np.abs(track.cum[seg] - s) < 1e-9
    v = np.where(at_node & (seg > 0), np.minimum(limits[seg], limits[np.maximum(seg - 1, 0)]), limits[seg])
    idx = np.searchsorted(s, stop_s)
    t = drive_seconds(np.minimum(v, curve_speed(track, s)), s, idx)[idx]

    lights: list[float] = []  # one distance per signalised junction
    last = -np.inf
    for i, e in enumerate(chain):
        direction = signals.get(str(e[0]))
        # At a join of two ways the light may be meant for either of them.
        if direction is None or (direction and (direction == "forward") not in forward[max(i - 1, 0):i + 1]):
            continue
        d = float(track.cum[i])
        if d - last > SIGNAL_JOIN:
            lights.append(d)
        last = d
    waits = np.searchsorted(np.array(lights), stop_s, side="right") if lights else np.zeros(len(stop_s), int)
    waits = waits - waits[0]
    dwell = np.arange(len(stop_s)) * DWELL_S
    dwell[-1] = max(dwell[-1] - DWELL_S, 0.0)  # the last stop: the arrival
    total = t - t[0] + waits * SIGNAL_S + dwell
    return RunTimes([int(round(x)) for x in stop_s], [int(round(x)) for x in total])


def _sections(chain: Sequence[Entry], ways: dict[str, list]) -> tuple[list[int], list[bool]]:
    """The route cut into sections on one way in one direction: (first segment of each, whether it
    runs along the way). Segment i ends at chain node i + 1 and lies on that node's way: a node
    where two ways join is an entry of the way before."""
    first: list[int] = []
    along: list[bool] = []
    way = step = index = None
    for i, e in enumerate(chain[1:]):
        if e[3] != way or e[4] - index != step:
            forward = _is_forward(ways[str(e[3])], chain[i][0], e[4])
            if e[3] != way or forward != along[-1]:
                first.append(i)
                along.append(forward)
            way, step = e[3], 1 if forward else -1
        index = e[4]
    return first, along


def _is_forward(way: list, before: int, index: int) -> bool:
    """True if the route comes to node `index` of `way` from the node before it in the way."""
    closed = len(way) > 2 and way[0][0] == way[-1][0]
    k = index - 1 if index else (len(way) - 2 if closed else -1)
    return k >= 0 and way[k][0] == before
