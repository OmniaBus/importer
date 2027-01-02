"""Extract public-transport routes (OSM PTv2 route relations) from a .osm.pbf file.

`find_routes` picks lines by ref (region builds around named lines); `routes_in_bbox` reads every
bus, trolleybus and tram relation with a way in an area (the per-tile route pieces of ADR 0019
§4.8), chained as the line catalogue chains them, with their stop positions and platforms.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import osmium

from .geo import EnuFrame


@dataclass
class Stop:
    osm_type: str  # "n" or "w"
    osm_id: int
    name: str
    lon: float  # a way (platform area or line): the mean of its nodes, as the line catalogue does
    lat: float
    role: str = "stop"  # "stop" (stop position) or "platform"

    @property
    def key(self) -> int:
        """The id the line catalogue uses for this element: node id, or minus the way id."""
        return self.osm_id if self.osm_type == "n" else -self.osm_id


@dataclass
class ServedStop:
    """A stop of one relation as the line catalogue lists it (`catalogue.pair_stops`)."""
    key: int  # the catalogue's stop id: the stop position, else the platform
    name: str
    at: tuple[float, float]  # (lat, lon) in degrees
    platform: int  # key of its platform (`key` itself if it only has a platform), 0 = none
    platform_at: tuple[float, float] | None


@dataclass
class Route:
    relation_id: int
    ref: str
    name: str
    tags: dict[str, str]
    # Ordered polyline (lon, lat) of the route ways, chained end to end.
    points: list[tuple[float, float]] = field(default_factory=list)
    point_ways: list[int] = field(default_factory=list)  # way id of each point's segment
    point_nodes: list[int] = field(default_factory=list)  # OSM node of each point, 0 = none (`routes_in_bbox` only)
    way_ids: list[int] = field(default_factory=list)
    stops: list[Stop] = field(default_factory=list)
    served: list[ServedStop] = field(default_factory=list)  # `routes_in_bbox` only
    gaps: int = 0  # places where consecutive ways do not connect
    # Indices into `points` where a new chain starts (after a gap): no segment ends there.
    breaks: list[int] = field(default_factory=list)

    def chains(self) -> list[range]:
        """Index ranges of `points` that are driven end to end (split at `breaks`)."""
        cuts = [0, *[b for b in self.breaks if 0 < b < len(self.points)], len(self.points)]
        return [range(a, b) for a, b in zip(cuts, cuts[1:]) if b > a]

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


TRANSIT_ROUTES = ("bus", "trolleybus", "tram")


def routes_in_bbox(pbf_path: str, bbox: tuple[float, float, float, float],
                   modes: tuple[str, ...] = TRANSIT_ROUTES) -> list[Route]:
    """Every route relation of `modes` with at least one node of a member way inside `bbox`
    (min_lon, min_lat, max_lon, max_lat), sorted by relation id.

    Ways are chained like the line catalogue chains them (`catalogue.chain_nodes`: a reversed first
    way and roundabouts are handled); a gap or a way missing from the extract starts a new chain
    (`Route.breaks`). Stops are the stop positions and platforms (`role` "stop"/"platform"; nodes,
    and ways at the mean of their nodes) in member order; `served` pairs them as the catalogue does."""
    from .catalogue import chain_nodes, pair_stops, stop_id
    from .catalogue_scan import PLATFORM_ROLES, STOP_ROLES, WAY_ROLES, e6

    rels: dict[int, dict] = {}
    for rel in osmium.FileProcessor(pbf_path, osmium.osm.RELATION):
        t = rel.tags
        if t.get("type") != "route" or t.get("route") not in modes:
            continue
        rels[rel.id] = {"tags": dict(t), "members": [(m.type, m.ref, m.role) for m in rel.members]}
    if not rels:
        return []
    way_ids = {r for c in rels.values() for typ, r, role in c["members"] if typ == "w" and role in WAY_ROLES}
    stop_nodes = {r for c in rels.values() for typ, r, role in c["members"]
                  if typ == "n" and role in STOP_ROLES + PLATFORM_ROLES}
    stop_ways = {r for c in rels.values() for typ, r, role in c["members"]
                 if typ == "w" and role in STOP_ROLES + PLATFORM_ROLES}

    ways: dict[str, list[list]] = {}
    places: dict[tuple[str, int], tuple[str, float, float]] = {}
    fp = (osmium.FileProcessor(pbf_path, osmium.osm.NODE | osmium.osm.WAY).with_locations()
          .with_filter(osmium.filter.IdFilter(way_ids | stop_ways).enable_for(osmium.osm.WAY))
          .with_filter(osmium.filter.IdFilter(stop_nodes).enable_for(osmium.osm.NODE)))
    for obj in fp:
        if obj.is_node():
            if obj.location.valid():
                places[("n", obj.id)] = (obj.tags.get("name", ""), obj.location.lon, obj.location.lat)
            continue
        nodes = [n for n in obj.nodes if n.location.valid()]
        if len(nodes) != len(obj.nodes) or not nodes:
            continue  # cut by the extract: missing, as in the line catalogue
        if obj.id in way_ids:
            ways[str(obj.id)] = [[n.ref, n.lon, n.lat, obj.id] for n in nodes]
        if obj.id in stop_ways:
            ring = nodes[:-1] if len(nodes) > 1 and nodes[0].ref == nodes[-1].ref else nodes
            places[("w", obj.id)] = (obj.tags.get("name", ""), sum(n.lon for n in ring) / len(ring),
                                     sum(n.lat for n in ring) / len(ring))

    min_lon, min_lat, max_lon, max_lat = bbox

    def inside(seq) -> bool:
        return any(min_lon <= n[1] <= max_lon and min_lat <= n[2] <= max_lat for n in seq)

    routes = []
    for rid in sorted(rels):
        c = rels[rid]
        members = [ref for typ, ref, role in c["members"] if typ == "w" and role in WAY_ROLES]
        if not any(inside(ways[str(w)]) for w in members if str(w) in ways):
            continue
        chains, gaps, _missing = chain_nodes(members, ways)
        route = Route(relation_id=rid, ref=c["tags"].get("ref", ""), name=c["tags"].get("name", ""), tags=c["tags"],
                      way_ids=[w for w in members if str(w) in ways], gaps=gaps)
        for chain in chains:
            for k, n in enumerate(chain):
                # A new chain, or a segment over the antimeridian (a jump of ~360° in lon/lat).
                if route.points and (k == 0 or abs(n[1] - route.points[-1][0]) > 180.0):
                    route.breaks.append(len(route.points))
                route.points.append((n[1], n[2]))
                route.point_ways.append(n[3])
                route.point_nodes.append(n[0])
        seen = set()
        for typ, ref, role in c["members"]:
            kind = "stop" if role in STOP_ROLES else "platform" if role in PLATFORM_ROLES else None
            if kind is None or (typ, ref) not in places or (typ, ref) in seen:
                continue
            seen.add((typ, ref))
            name, lon, lat = places[(typ, ref)]
            route.stops.append(Stop(typ, ref, name, lon, lat, kind))
        members_at = {f"{typ}{ref}": {"name": places[(typ, ref)][0], "lat": e6(places[(typ, ref)][2]),
                                      "lon": e6(places[(typ, ref)][1])}
                      for typ, ref, _role in c["members"] if (typ, ref) in places}
        for st in pair_stops(c["members"], members_at)[0]:
            p = members_at.get(st.platform)
            route.served.append(ServedStop(st.osm_id, st.name, (st.lat / 1e6, st.lon / 1e6),
                                           stop_id(st.platform) if p else 0,
                                           (p["lat"] / 1e6, p["lon"] / 1e6) if p else None))
        routes.append(route)
    return routes
