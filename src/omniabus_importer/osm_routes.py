"""Extract public-transport routes (OSM PTv2 route relations) from a .osm.pbf file."""

from __future__ import annotations

from dataclasses import dataclass, field

import osmium

from .geo import EnuFrame


@dataclass
class Stop:
    osm_type: str  # "n" or "w"
    osm_id: int
    name: str
    lon: float
    lat: float


@dataclass
class Route:
    relation_id: int
    ref: str
    name: str
    tags: dict[str, str]
    # Ordered polyline (lon, lat) of the route ways, chained end to end.
    points: list[tuple[float, float]] = field(default_factory=list)
    point_ways: list[int] = field(default_factory=list)  # way id of each point's segment
    way_ids: list[int] = field(default_factory=list)
    stops: list[Stop] = field(default_factory=list)
    gaps: int = 0  # places where consecutive ways do not connect

    def length_m(self) -> float:
        if len(self.points) < 2:
            return 0.0
        lons, lats = zip(*self.points)
        enu = EnuFrame(lons[0], lats[0]).to_enu(lons, lats)
        seg = enu[1:, :2] - enu[:-1, :2]
        return float((seg ** 2).sum(axis=1).__pow__(0.5).sum())

    def bounds(self) -> tuple[float, float, float, float]:
        """(min_lon, min_lat, max_lon, max_lat)."""
        lons, lats = zip(*self.points)
        return min(lons), min(lats), max(lons), max(lats)


class RouteNotFound(LookupError):
    pass


def find_routes(pbf_path: str, refs: str | list[str], route_type: str = "bus", operator: str | None = None,
                bbox: tuple[float, float, float, float] | None = None) -> list[Route]:
    """Find all route relations with the given ref(s) (e.g. both directions of a line).

    Several refs can be passed to collect multiple lines in one pass over the file.

    `bbox` (min_lon, min_lat, max_lon, max_lat) limits the search to routes with
    at least one stop inside it, which disambiguates refs that exist in many towns.
    """
    wanted = {refs} if isinstance(refs, str) else set(refs)
    # Pass 1: relations and their member ids.
    candidates: dict[int, dict] = {}
    for rel in osmium.FileProcessor(pbf_path, osmium.osm.RELATION):
        t = rel.tags
        if t.get("type") != "route" or t.get("route") != route_type or t.get("ref") not in wanted:
            continue
        if operator and operator.lower() not in (t.get("operator") or "").lower():
            continue
        candidates[rel.id] = {
            "tags": dict(t),
            "ways": [m.ref for m in rel.members if m.type == "w" and m.role in ("", "forward", "backward")],
            "stops": [(m.type, m.ref) for m in rel.members if m.role.startswith("stop")],
        }
    if not candidates:
        raise RouteNotFound(f"no {route_type} route with ref in {sorted(wanted)}")

    way_ids = {w for c in candidates.values() for w in c["ways"]}
    stop_nodes = {r for c in candidates.values() for (typ, r) in c["stops"] if typ == "n"}

    # Pass 2: ways (with node locations) and stop nodes.
    ways: dict[int, list[tuple[int, float, float]]] = {}
    nodes: dict[int, tuple[str, float, float]] = {}
    fp = osmium.FileProcessor(pbf_path, osmium.osm.NODE | osmium.osm.WAY).with_locations()
    for obj in fp:
        if obj.is_way() and obj.id in way_ids:
            ways[obj.id] = [(n.ref, n.lon, n.lat) for n in obj.nodes if n.location.valid()]
        elif obj.is_node() and obj.id in stop_nodes:
            nodes[obj.id] = (obj.tags.get("name", ""), obj.location.lon, obj.location.lat)

    routes = []
    for rid, c in candidates.items():
        route = Route(relation_id=rid, ref=c["tags"]["ref"], name=c["tags"].get("name", ""), tags=c["tags"])
        prev_end = None
        for wid in c["ways"]:
            seq = ways.get(wid)
            if not seq:
                route.gaps += 1
                continue
            if prev_end is not None:
                if seq[0][0] == prev_end:
                    pass
                elif seq[-1][0] == prev_end:
                    seq = seq[::-1]
                else:
                    route.gaps += 1
            start = 1 if route.points and prev_end == seq[0][0] else 0
            route.points.extend((lon, lat) for _, lon, lat in seq[start:])
            route.point_ways.extend([wid] * (len(seq) - start))
            route.way_ids.append(wid)
            prev_end = seq[-1][0]
        for typ, ref_id in c["stops"]:
            if typ == "n" and ref_id in nodes:
                name, lon, lat = nodes[ref_id]
                route.stops.append(Stop("n", ref_id, name, lon, lat))
        if bbox and route.stops:
            min_lon, min_lat, max_lon, max_lat = bbox
            if not any(min_lon <= s.lon <= max_lon and min_lat <= s.lat <= max_lat for s in route.stops):
                continue
        routes.append(route)
    if not routes:
        raise RouteNotFound(f"no {route_type} route with ref in {sorted(wanted)} inside the given area")
    return routes
