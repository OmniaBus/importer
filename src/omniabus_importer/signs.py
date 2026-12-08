"""Traffic signs: mapped signs (OSM traffic_sign=*, highway=stop/give_way) plus generated ones.

Mapped signs on a road node stand on the right-hand kerb of the traffic they apply to
(`direction` / `traffic_sign:direction` forward/backward/both; a stop or give-way sign without
one applies towards the nearer junction); signs mapped beside the road stand where they are,
facing the traffic on their side. Austrian StVO codes (`AT:52.10a[30]`, several separated by
`,`/`;`, `54[text]` = additional panel) map to the classes of the registry; unknown codes are
skipped.

A city-limit node (`traffic_sign=city_limit`, `AT:53.17a`) stands for the town sign facing the
traffic entering and the end sign (`sign.info.city_limit_end`, `AT:53.17b`, the name crossed
out) facing the traffic leaving. The entering direction is the tagged `direction` (or
`city_limit=begin|end`); untagged, the traffic that comes closer to the OSM place of the sign's
name enters, and without such a place the traffic towards more buildings (within CITY_RADIUS of a
point CITY_PROBE ahead). Generated signs (param `generated` = 1):

- give way at the minor arms of an unsignalised junction a priority road runs through
  (unless a priority sign is mapped on that approach);
- speed limits where the tagged maxspeed changes between two connected roads;
- one-way at the entry and no-entry at the exit of a one-way street that starts at a junction;
- street-name plates at junctions where differently named roads meet.
"""

from __future__ import annotations

import math
import re

import numpy as np
from scipy.spatial import cKDTree

from .junctions import Layout, RoadLine, _priority
from .objects import Placed, heading_of
from .road_profile import int_tag
from .roadside import LineIndex, kerb_surface, right_side, roadside, tangent, travel_sign

PRIORITY_REACH = 30.0  # m beyond the setback: a mapped priority sign this close covers the arm
SPEED_SIGN_DIST = 10.0  # m into the road with the new limit
ONEWAY_SIGN_DIST = 6.0  # m from the junction end of a one-way street
FREE_SIGN_REACH = 20.0  # m: a sign mapped beside a road this close faces that road's traffic
ONEWAY_MAX_RANK = 5  # one-way signs up to tertiary roads (divided main roads are signed otherwise)
THROUGH_ANGLE = math.radians(45)  # a road continuing within this bend is the through road
CITY_PROBE = 150.0  # m ahead of / behind a city-limit sign where the buildings are counted
CITY_RADIUS = 120.0  # m around those points
PLACE_REACH = 20000.0  # m: the place a city-limit sign names lies at most this far away
PLACE_MARGIN = 20.0  # m: driving past the sign must bring the place this much closer (or further)
CITY_LIMIT, CITY_LIMIT_END = "sign.info.city_limit", "sign.info.city_limit_end"

# Austrian StVO numbers -> class (contract "objects" registry v1).
AT_SIGNS = {
    "52.1": "sign.prohibition.closed", "52.2": "sign.prohibition.no_entry",
    "52.3a": "sign.prohibition.no_left_turn", "52.3b": "sign.prohibition.no_right_turn",
    "52.3c": "sign.prohibition.no_u_turn", "52.4a": "sign.prohibition.no_overtaking",
    "52.10a": "sign.prohibition.speed_limit", "52.10b": "sign.prohibition.speed_limit_end",
    "52.11a": "sign.info.zone_30", "52.13a": "sign.prohibition.no_parking", "52.13b": "sign.prohibition.no_stopping",
    "52.23": "sign.priority.give_way", "52.24": "sign.priority.stop",
    "52.25a": "sign.priority.road", "52.25b": "sign.priority.road_end",
    "53.2a": "sign.info.pedestrian_crossing", "53.9a": "sign.info.residential", "53.10": "sign.info.one_way",
    "53.11": "sign.info.dead_end", "53.17a": "sign.info.city_limit", "53.17b": "sign.info.city_limit_end",
}
# Generic OSM values (no country prefix) -> Austrian code.
GENERIC = {"city_limit": "53.17a", "maxspeed": "52.10a", "give_way": "52.23", "stop": "52.24"}
VALUED = {"sign.prohibition.speed_limit", "sign.prohibition.speed_limit_end", "sign.info.zone_30"}
_TOKEN = re.compile(r"^\s*(?:(?P<cc>[A-Z]{2}):)?(?P<num>[0-9]+(?:\.[0-9]+[a-z]?)?[a-z]?)\s*(?:\[(?P<arg>[^\]]*)\])?\s*$")


def parse_signs(value: str | None, highway: str | None = None, maxspeed: str | None = None) -> tuple[list[tuple[str, str, int | None]], str]:
    """Signs of one OSM node: ([(class, code, value)], additional panel text). Codes of other
    countries and unknown codes are skipped."""
    tokens = []
    if value:
        country = "AT"
        for raw in re.split(r"[;,](?![^\[]*\])", value):  # not inside [...] (panel texts)
            raw = raw.strip()
            if raw in GENERIC:
                tokens.append(("AT", GENERIC[raw], None))
                continue
            m = _TOKEN.match(raw)
            if not m:
                continue
            country = m.group("cc") or country
            tokens.append((country, m.group("num"), m.group("arg")))
    if not tokens and highway in ("stop", "give_way"):
        tokens.append(("AT", GENERIC[highway], None))
    signs, panel = [], []
    for cc, num, arg in tokens:
        if cc != "AT":
            continue
        if num == "54" or num.startswith("54."):
            if arg:
                panel.append(arg.strip())
            continue
        cls = AT_SIGNS.get(num)
        if cls is None and (num == "50" or num.startswith("50.")):
            cls = "sign.warning.generic"
        if cls is None:
            continue
        val = None
        if cls in VALUED:
            val = int_tag(arg if arg else maxspeed, 1, 1000)
            if val is None and cls == "sign.info.zone_30":
                val = 30  # the zone sign names its limit; untagged it is the usual 30 zone
            if val is None:
                continue
        signs.append((cls, f"AT:{num}", val))
    return signs, "; ".join(panel)


def _entering(xz, travel_dir, town: np.ndarray | None, buildings: cKDTree | None) -> bool | None:
    """Whether traffic driving `travel_dir` past a city-limit sign at `xz` enters the town: it
    comes closer to the place of the sign's name (`town`, if known), else it drives towards more
    buildings. None if neither tells."""
    ahead, behind = np.asarray(xz) + CITY_PROBE * travel_dir, np.asarray(xz) - CITY_PROBE * travel_dir
    if town is not None:
        closer = float(np.linalg.norm(behind - town) - np.linalg.norm(ahead - town))
        if abs(closer) > PLACE_MARGIN:
            return closer > 0
    if buildings is None:
        return None
    n_ahead = len(buildings.query_ball_point(ahead, CITY_RADIUS))
    n_behind = len(buildings.query_ball_point(behind, CITY_RADIUS))
    return None if n_ahead == n_behind else n_ahead > n_behind


def _town(places: dict[str, list[np.ndarray]], name: str | None, xz) -> np.ndarray | None:
    """The place named `name` nearest the sign (within PLACE_REACH)."""
    cands = [p for p in places.get(name or "", []) if np.linalg.norm(p - xz) <= PLACE_REACH]
    return min(cands, key=lambda p: float(np.linalg.norm(p - xz))) if cands else None


def _city_class(cls: str, entering: bool | None) -> str:
    """The city-limit sign traffic sees: the town sign when it enters, its end sign when it leaves."""
    if cls == CITY_LIMIT and entering is False:
        return CITY_LIMIT_END
    return cls


def _sign(cls: str, xz, facing, surface: int, code: str | None = None, value: int | None = None,
          panel: str = "", stack: int = 0, generated: bool = False, name: str | None = None) -> Placed:
    params: dict = {}
    if code:
        params["code"] = code
    if value is not None:
        params["value"] = int(value)
    if panel:
        params["panel"] = panel
    if stack:
        params["stack"] = stack
    if generated:
        params["generated"] = 1
    if name:
        params["name"] = name
    return Placed(cls, float(xz[0]), float(xz[1]), heading_of(facing), surface, params)


def _travels(ln: RoadLine, direction: str | None) -> list[int]:
    if direction == "forward":
        t = [1]
    elif direction == "backward":
        t = [-1]
    else:
        t = [1, -1]
    if ln.prof.oneway:
        allowed = -1 if ln.prof.oneway_reverse else 1
        t = [x for x in t if x == allowed] or [allowed]
    return t


def _junction_distance(ln: RoadLine, k: int, junction_nodes: set[int]) -> tuple[float, int]:
    """Distance along the line from its node k to the nearest junction, and the direction to it
    (+1 ahead = larger distance, -1 behind); (inf, 0) if the line reaches none."""
    d = float(ln.node_dist[k])
    ahead = [float(ln.node_dist[i]) - d for i in range(k + 1, len(ln.nodes)) if ln.nodes[i] in junction_nodes]
    behind = [d - float(ln.node_dist[i]) for i in range(k - 1, -1, -1) if ln.nodes[i] in junction_nodes]
    a = min(ahead) if ahead else math.inf
    b = min(behind) if behind else math.inf
    if a == math.inf and b == math.inf:
        return math.inf, 0
    return (a, 1) if a <= b else (b, -1)


def _away(ln: RoadLine, k: int) -> list[np.ndarray]:
    """Directions in which the line leaves its node k."""
    d = float(ln.node_dist[k])
    out = []
    if k < len(ln.nodes) - 1:
        out.append(tangent(ln, d))
    if k > 0:
        out.append(-tangent(ln, max(d - 1e-6, 0.0)))
    return out


def _speed_changes(lines: list[RoadLine], li: int, at_start: bool, here: list[tuple[int, int]]) -> bool:
    """Whether traffic entering line `li` at this end meets a new speed limit: compared with the
    road it continues (the other road leaving the node most nearly opposite), or with any other
    road if it turns in."""
    ln = lines[li]
    v = ln.prof.maxspeed
    if v is None:
        return False
    into = tangent(ln, 0.0) if at_start else -tangent(ln, ln.length)
    best, best_bend = None, THROUGH_ANGLE
    speeds = set()
    for l2, k2 in here:
        if l2 == li:
            continue
        speeds.add(lines[l2].prof.maxspeed)
        for a in _away(lines[l2], k2):
            bend = math.acos(float(np.clip(-(a @ into), -1.0, 1.0)))
            if bend < best_bend:
                best, best_bend = l2, bend
    if best is not None:
        prev = lines[best].prof.maxspeed
        return prev is not None and prev != v
    return bool(speeds - {None, v})


def place_signs(lines: list[RoadLine], layout: Layout, names: list[str], nodes: list[tuple[int, np.ndarray, dict]],
                index: LineIndex | None = None, buildings: np.ndarray | None = None,
                places: dict[str, list[np.ndarray]] | None = None) -> list[Placed]:
    """All signs (working frame). `nodes`: (osm id, x z, tags) of nodes with traffic_sign=* or
    highway=stop/give_way; `names`: street name per line. `places` (name -> x z of OSM place
    nodes) and `buildings` ((n, 2) x z of the building centres) tell a town sign (traffic
    entering) from its end sign (leaving)."""
    places = places or {}
    buildings = cKDTree(buildings) if buildings is not None and len(buildings) else None
    index = index or LineIndex(lines)
    occ: dict[int, list[tuple[int, int]]] = {}
    for li, ln in enumerate(lines):
        for k, nid in enumerate(ln.nodes):
            occ.setdefault(nid, []).append((li, k))
    junction_nodes = {j.node for j in layout.junctions}
    out: list[Placed] = []
    priority_on: dict[int, list[float]] = {}  # line -> distances of mapped stop/give-way signs

    for nid, xz, tags in sorted(nodes, key=lambda n: n[0]):
        signs, panel = parse_signs(tags.get("traffic_sign"), tags.get("highway"), tags.get("maxspeed"))
        if not signs:
            continue
        direction = tags.get("traffic_sign:direction") or tags.get("direction")
        on = [(li, k) for li, k in occ.get(nid, []) if not lines[li].bridge]
        spots = []  # (xz, facing, surface, entering town: True/False/None = ask the buildings, city sign only)
        city = any(c == CITY_LIMIT for c, _, _ in signs)
        priority = any(c in ("sign.priority.stop", "sign.priority.give_way") for c, _, _ in signs)
        if on:
            li, k = min(on)
            if priority and direction not in ("forward", "backward", "both"):
                # No direction tagged: the sign applies towards the nearest junction, seen along every
                # way through the node (a way may be split right at the sign).
                dist, to_j, li, k = min((*_junction_distance(lines[l2], k2, junction_nodes), l2, k2) for l2, k2 in on)
                if to_j == 0:  # no junction on any of them: towards the nearer line end
                    ln = lines[li]
                    to_j = 1 if ln.length - float(ln.node_dist[k]) < float(ln.node_dist[k]) else -1
                direction = "forward" if to_j > 0 else "backward"
            ln = lines[li]
            d = float(ln.node_dist[k])
            if priority:
                priority_on.setdefault(li, []).append(d)
            elif direction not in ("forward", "backward", "both"):
                direction = "both" if city else "forward"
            if city and direction in ("forward", "backward") and \
                    (1 if direction == "forward" else -1) not in _travels(ln, "both"):
                direction = "both"  # tagged against a one-way road: the place decides
            travels = _travels(ln, direction)
            tagged = len(travels)
            if city and direction in ("forward", "backward"):
                # The direction is the one entering the town; the other way leaves it past the
                # end sign (usually on the back of the same post) - and sees only that sign.
                travels += [t for t in _travels(ln, "both") if t not in travels]
            for n_t, travel in enumerate(travels):
                s = roadside(ln, d, right_side(ln, travel))
                entering = None if direction not in ("forward", "backward") else \
                    travel == (1 if direction == "forward" else -1)
                spots.append((s.xz, -travel * tangent(ln, d), s.surface, entering, n_t >= tagged))
        else:
            near = index.nearest(xz, FREE_SIGN_REACH)
            if near is None:
                continue
            li, d, off = near
            ln = lines[li]
            if priority:  # a mapped priority sign beside the road covers that approach too
                priority_on.setdefault(li, []).append(d)
            side = 1 if off >= 0 else -1
            travel = travel_sign(ln, side)
            entering = None
            if travel > 0 and direction == "backward" or travel < 0 and direction == "forward":
                travel = -travel
            if direction in ("forward", "backward"):
                entering = True  # it faces the traffic it is tagged for
            spots.append((xz, -travel * tangent(ln, d), kerb_surface(ln, side, abs(off) - ln.prof.width / 2), entering,
                          False))
        if tags.get("city_limit") in ("begin", "end"):
            # The sign the tagged direction sees (a lone spot: the one sign there is) begins or
            # ends the town; the other way of a two-way road sees the opposite sign.
            begin = tags["city_limit"] == "begin"
            spots = [(p, f, sf, (e == begin) if e is not None else (begin if len(spots) == 1 else None), o)
                     for p, f, sf, e, o in spots]
        for p, facing, surface, entering, city_only in spots:
            if city and entering is None:
                entering = _entering(p, -facing, _town(places, tags.get("name"), p), buildings)
            city_only = city_only or city and entering is False  # leaving: the end sign alone
            for stack, (cls, code, val) in enumerate(signs):
                if city_only and cls != CITY_LIMIT:
                    continue
                cls = _city_class(cls, entering)
                if cls == CITY_LIMIT_END:
                    code = "AT:53.17b"
                out.append(_sign(cls, p, facing, surface, code, val, panel, stack,
                                 name=tags.get("name") if cls in (CITY_LIMIT, CITY_LIMIT_END) else None))

    # Give way at the minor arms of junctions on a priority road.
    for j in sorted(layout.junctions, key=lambda j: j.node):
        if j.signals or j.bridge:
            continue
        prio = _priority(j)
        if not prio:
            continue
        for arm in j.arms:
            ln = lines[arm.line]
            if id(arm) in prio or arm.stop is None or arm.rank < 2 or ln.bridge:
                continue
            reach = arm.setback + PRIORITY_REACH
            if any(abs(d - arm.d0) <= reach and (d - arm.d0) * (1 if arm.forward else -1) >= 0
                   for d in priority_on.get(arm.line, [])):
                continue
            d = float(np.clip(arm.along(arm.stop), 0.0, ln.length))
            travel = -1 if arm.forward else 1
            s = roadside(ln, d, right_side(ln, travel))
            out.append(_sign("sign.priority.give_way", s.xz, -travel * tangent(ln, d), s.surface, "AT:52.23",
                             generated=True))

    # Ends of road lines at shared nodes: speed changes and one-way streets.
    ends: dict[int, list[tuple[int, bool]]] = {}  # node -> (line, at_start)
    for li, ln in enumerate(lines):
        ends.setdefault(ln.nodes[0], []).append((li, True))
        ends.setdefault(ln.nodes[-1], []).append((li, False))
    for nid in sorted(ends):
        here = [o for o in occ.get(nid, [])]
        if len(here) < 2:
            continue
        for li, at_start in sorted(ends[nid]):
            ln = lines[li]
            if ln.bridge:
                continue
            into = 1 if at_start else -1  # travel direction into the line from this end
            allowed = _travels(ln, "both")
            v = ln.prof.maxspeed
            if ln.length >= 2 * SPEED_SIGN_DIST and into in allowed and _speed_changes(lines, li, at_start, here):
                d = SPEED_SIGN_DIST if at_start else ln.length - SPEED_SIGN_DIST
                s = roadside(ln, d, right_side(ln, into))
                out.append(_sign("sign.prohibition.speed_limit", s.xz, -into * tangent(ln, d), s.surface,
                                 "AT:52.10a", int(v), generated=True))
            pr = ln.prof
            if not pr.oneway or pr.roundabout or pr.rank > ONEWAY_MAX_RANK or pr.highway.endswith("_link") \
                    or nid not in junction_nodes or ln.length < 2 * ONEWAY_SIGN_DIST:
                continue
            d = ONEWAY_SIGN_DIST if at_start else ln.length - ONEWAY_SIGN_DIST
            if into in allowed:
                s = roadside(ln, d, right_side(ln, into))
                out.append(_sign("sign.info.one_way", s.xz, -into * tangent(ln, d), s.surface, "AT:53.10",
                                 generated=True))
            else:  # the exit: no entry for traffic coming from the junction
                s = roadside(ln, d, right_side(ln, into))
                out.append(_sign("sign.prohibition.no_entry", s.xz, -into * tangent(ln, d), s.surface, "AT:52.2",
                                 generated=True))

    # Street-name plates where differently named roads meet.
    for j in sorted(layout.junctions, key=lambda j: j.node):
        if j.bridge:
            continue
        arm_names = [(names[a.line] if a.line < len(names) else "", a) for a in j.arms]
        distinct = sorted({n for n, _ in arm_names if n})
        if len(distinct) < 2:
            continue
        for name in distinct:
            arm = next(a for n, a in arm_names if n == name)
            ln = lines[arm.line]
            if ln.bridge:
                continue
            d = float(np.clip(arm.along(arm.setback + 1.0), 0.0, ln.length))
            side = -1 if arm.forward else 1  # right of the arm, looking away from the junction
            s = roadside(ln, d, side, 1.0)
            _, _, left = ln.at(d)
            out.append(_sign("sign.info.street_name", s.xz, -side * left, s.surface, generated=True, name=name))
    return out
