"""Traffic lights: signal heads per approach, pedestrian signals and one controller per junction.

OSM maps traffic lights as `highway=traffic_signals` nodes, on the junction node or on the
approaches (junctions.py already finds the signal of every arm), and signalised pedestrian
crossings as `crossing=traffic_signals`. From those:

- A **signalised junction** gets one controller. If the junction node itself carries the
  signal, every arm with inbound lanes gets a vehicle group; if the lights are mapped on the
  approaches, only the arms with a light for their inbound traffic (`traffic_signals:direction`
  honoured) do. Each gets a 3-aspect head at its stop line, on the right-hand kerb of the inbound
  traffic, facing it (on a mast arm over the lanes when they are wider than MAST_ARM_WIDTH). Every
  signalised crossing on an arm (up to SIGNAL_REACH out) gets a pedestrian group with a head
  on each side of the road, facing across.
- Signals and signalised crossings away from junctions form **crossing controllers**: nodes of
  one road within CLUSTER metres are one controller with a vehicle group per direction of travel
  (`traffic_signals:direction` honoured) and a pedestrian group per crossing.

Each controller carries a fixed-time program as a hint (ADR 0014 §3): vehicle groups on one
axis (heading mod pi within AXIS_TOL) share a phase; pedestrian groups are green with the
phases of the other axis. No AI traffic reads it yet.
"""

from __future__ import annotations

import math

import numpy as np

from .junctions import SIGNAL_REACH, ZEBRA_LENGTH, Layout, RoadLine, _inbound, applies_to, walk_out
from .objects import MAX_GROUPS, Controller, GroupRef, Placed, heading_of
from .roadside import POLE_INSET, on_deck, right_side, roadside, tangent

MAST_ARM_WIDTH = 6.5  # m of inbound lanes from which the head hangs on a mast arm
CLUSTER = 30.0  # m: signals of one road closer than this belong to one crossing controller
AXIS_TOL = math.radians(30)
INTERGREEN = 5.0  # s between phases
JUNCTION_CYCLE = 90.0  # s
CROSSING_CYCLE = 60.0  # s
MIN_GREEN = 10.0  # s


def _axis_diff(a: float, b: float) -> float:
    d = (a - b) % math.pi
    return min(d, math.pi - d)


def program(groups: dict[str, tuple[str, float]], cycle: float) -> list[dict]:
    """Fixed-time program hint: vehicle groups clustered by axis, one phase per axis, pedestrian
    groups green while traffic on the other axis runs (or in a phase of their own)."""
    veh = sorted((h % math.pi, g) for g, (kind, h) in groups.items() if kind == "vehicle")
    axes: list[tuple[float, list[str]]] = []
    for ax, g in veh:
        for a in axes:
            if _axis_diff(a[0], ax) < AXIS_TOL:
                a[1].append(g)
                break
        else:
            axes.append((ax, [g]))
    peds = sorted((g, h % math.pi) for g, (kind, h) in groups.items() if kind == "pedestrian")
    phases = []
    served = set()
    for ax, gs in axes:
        p = [g for g, pa in peds if _axis_diff(pa, ax) >= AXIS_TOL]
        served.update(p)
        phases.append(sorted(gs) + p)
    rest = [g for g, _ in peds if g not in served]
    if rest:
        phases.append(rest)
    if not phases:
        return []
    green = max(MIN_GREEN, round((cycle - INTERGREEN * len(phases)) / len(phases), 1))
    out = []
    for p in phases:
        out += [{"green": p, "duration_s": green}, {"green": [], "duration_s": INTERGREEN}]
    return [{"id": "day", "cycle_s": round(sum(ph["duration_s"] for ph in out), 1), "offset_s": 0, "phases": out}]


def _occurrences(lines: list[RoadLine]) -> dict[int, list[tuple[int, int]]]:
    occ: dict[int, list[tuple[int, int]]] = {}
    for li, ln in enumerate(lines):
        for k, nid in enumerate(ln.nodes):
            occ.setdefault(nid, []).append((li, k))
    return occ


def _pedestrian_heads(line: RoadLine, d: float, ref: GroupRef, own) -> list[Placed]:
    """One pedestrian head on each side of the road at distance `d`, facing across."""
    out = []
    _, _, left = line.at(d)
    for side in (1, -1):
        s = roadside(line, d, side, POLE_INSET)
        out.append(Placed("traffic_light.pedestrian", float(s.xz[0]), float(s.xz[1]), heading_of(-side * left),
                          s.surface, {"signal_group": ref}, own=own))
    return out


def _vehicle_head(line: RoadLine, d: float, travel: int, lanes_width: float, ref: GroupRef, own) -> Placed:
    """A head on the right of traffic driving along (+1) or against (-1) the line, facing it."""
    s = roadside(line, d, right_side(line, travel), POLE_INSET)
    facing = -travel * tangent(line, d)
    params = {"signal_group": ref, "mounting": "pole"}
    if lanes_width > MAST_ARM_WIDTH:
        params["mounting"] = "mast_arm"
        params["arm_length"] = round(POLE_INSET + lanes_width / 2, 2)
    return Placed("traffic_light.vehicle.3aspect", float(s.xz[0]), float(s.xz[1]), heading_of(facing), s.surface,
                  params, own=own)


def _approach(lines: list[RoadLine], occ, li: int, d: float, travel: int) -> tuple[RoadLine, float, int]:
    """Where traffic travelling `travel` (+1 along line li, -1 against it) stops at distance `d`.
    If `d` lies beyond an end of the line (a signal right at a way join), the stop point is on the
    way that continues there; otherwise (or if nothing continues) it is clipped to the line."""
    ln = lines[li]
    over = -d if d < 0 else d - ln.length  # metres beyond the end the traffic comes from
    if over > 0:
        end = ln.nodes[0] if d < 0 else ln.nodes[-1]
        for l2, k2 in sorted(occ.get(end, [])):
            other = lines[l2]
            if l2 == li or other.bridge or 0 < k2 < len(other.nodes) - 1:
                continue
            if k2 == 0:  # the continuing way starts here: its traffic towards us runs against it
                return other, float(min(over, other.length)), -1
            return other, float(max(other.length - over, 0.0)), 1
    return ln, float(np.clip(d, 0.0, ln.length)), travel


def place_signals(lines: list[RoadLine], layout: Layout, signals: set[int], crossings: set[int],
                  directions: dict[int, str] | None = None) -> tuple[list[Placed], list[Controller]]:
    """Signal heads and controllers (working frame).

    `signals`: node ids with highway=traffic_signals; `crossings`: node ids of signalised
    pedestrian crossings; `directions`: traffic_signals:direction (or direction) per signal node."""
    directions = directions or {}
    occ = _occurrences(lines)
    junction_nodes = {j.node for j in layout.junctions}
    placed: list[Placed] = []
    controllers: list[Controller] = []
    used: set[int] = set()

    for j in sorted(layout.junctions, key=lambda j: j.node):
        if not j.signals:
            continue
        ci = len(controllers)
        own = (float(j.centre[0]), float(j.centre[1]))
        groups: dict[str, tuple[str, float]] = {}
        heads: list[Placed] = []
        used.add(j.node)
        for arm in j.arms:
            ln = lines[arm.line]
            outward = arm.direction
            # Walk out along the arm: its signals and signalised crossings belong to this junction.
            k0 = next(k for l2, k in occ[j.node] if l2 == arm.line and abs(ln.node_dist[k] - arm.d0) < 1e-9)
            # Lights for the outbound traffic are absorbed too (far-side heads, or the direction
            # tag is off): a light of its own just past the junction would be a phantom.
            peds = []  # (line, distance along it) of the signalised crossings
            inbound_light = False
            for _, nid, travel, at in walk_out(lines, occ, arm.line, k0, arm.forward, arm.setback + SIGNAL_REACH,
                                               junction_nodes.__contains__):
                if nid in signals:
                    used.add(nid)
                    inbound_light = inbound_light or applies_to(directions.get(nid), travel)
                if nid in crossings:
                    used.add(nid)
                    peds.append(at)
            lanes = _inbound(ln, arm.forward)
            inbound = -outward
            stop_d = float(np.clip(arm.along(arm.stop), 0.0, ln.length)) if arm.stop is not None else 0.0
            # Heads on the elevated span of a bridge would stand on the ground below it.
            signalised = j.node in signals or arm.signal is not None or inbound_light
            if signalised and arm.stop is not None and lanes is not None and len(groups) < MAX_GROUPS \
                    and not on_deck(ln, stop_d):
                gid = f"g{sum(1 for g in groups if g[0] == 'g') + 1}"
                # A light mapped on the next way (past a join) puts the head there.
                hl, d, travel = _approach(lines, occ, arm.line, arm.along(arm.stop), 1 if not arm.forward else -1)
                groups[gid] = ("vehicle", heading_of(inbound))
                heads.append(_vehicle_head(hl, d, travel, lanes[1] - lanes[0], GroupRef(ci, gid), own))
            for pl, pd in peds:
                if len(groups) >= MAX_GROUPS:  # the game refuses bigger controllers
                    break
                if on_deck(lines[pl], pd):
                    continue
                pid = f"p{sum(1 for g in groups if g[0] == 'p') + 1}"
                groups[pid] = ("pedestrian", heading_of(inbound))
                heads += _pedestrian_heads(lines[pl], pd, GroupRef(ci, pid), own)
        if groups:
            controllers.append(Controller("junction", own[0], own[1], groups, program(groups, JUNCTION_CYCLE)))
            placed += heads

    # Signals and signalised crossings away from junctions: clusters along one road.
    rest: dict[int, list[tuple[float, int]]] = {}
    for nid in sorted((signals | crossings) - used - junction_nodes):
        if nid not in occ:
            continue
        li, k = min(occ[nid])
        rest.setdefault(li, []).append((float(lines[li].node_dist[k]), nid))
    for li in sorted(rest):
        ln = lines[li]
        nodes = sorted(d_n for d_n in rest[li] if not on_deck(ln, d_n[0]))
        clusters: list[list[tuple[float, int]]] = []
        for d, nid in nodes:
            # At most MAX_GROUPS - 2 nodes (2 vehicle groups + one pedestrian group per node).
            if clusters and d - clusters[-1][-1][0] <= CLUSTER and len(clusters[-1]) < MAX_GROUPS - 2:
                clusters[-1].append((d, nid))
            else:
                clusters.append([(d, nid)])
        for cl in clusters:
            ds = [d for d, _ in cl]
            centre, _, _ = ln.at(float(np.mean(ds)))
            own = (float(centre[0]), float(centre[1]))
            ci = len(controllers)
            groups = {}
            heads = []
            ped_ds = [d for d, nid in cl if nid in crossings]
            sig = [nid for _, nid in cl if nid in signals]
            dirs = {directions.get(nid, "both") for nid in sig}
            travels = [1, -1]
            if ln.prof.oneway:
                travels = [-1 if ln.prof.oneway_reverse else 1]
            elif sig and dirs <= {"forward"}:
                travels = [1]
            elif sig and dirs <= {"backward"}:
                travels = [-1]
            margin = ZEBRA_LENGTH / 2 + 1.0 if ped_ds else 0.0
            for travel in travels:
                hl, d, t = _approach(lines, occ, li, (min(ds) - margin) if travel > 0 else (max(ds) + margin),
                                     travel)
                gid = f"g{len(groups) + 1}"
                groups[gid] = ("vehicle", heading_of(t * tangent(hl, d)))
                heads.append(_vehicle_head(hl, d, t, hl.prof.width / (1 if hl.prof.oneway else 2),
                                           GroupRef(ci, gid), own))
            for n_p, d in enumerate(ped_ds):
                pid = f"p{n_p + 1}"
                groups[pid] = ("pedestrian", heading_of(tangent(ln, d)))
                heads += _pedestrian_heads(ln, d, GroupRef(ci, pid), own)
            controllers.append(Controller("crossing", own[0], own[1], groups, program(groups, CROSSING_CYCLE)))
            placed += heads
    return placed, controllers
