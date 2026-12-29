"""First pass of the line catalogue (ADR 0017 §1): read one OSM extract into a *scan*.

A scan holds everything the catalogue needs from one extract — the route and route_master
relations of the wanted modes with their full member lists, the geometry of those member ways
and stops that are inside the extract, the speed tags of the ways and the traffic lights on them,
and the admin regions that contain each stop. It is a plain JSON-able dict, so a source job can
scan every country extract separately (one CI job each) and a second pass
(`catalogue.build_catalogue`) unions the scans by relation id. That is how a cross-border line,
cut in two by the country extracts, becomes whole again.

Coordinates are integer micro-degrees (round(deg * 1e6)), latitude first.
"""

from __future__ import annotations

import io
import json
import re
from collections.abc import Callable, Iterable

import osmium
import osmium.filter
import shapely
import zstandard

SCAN_FORMAT = "omniabus-catalogue-scan"
SCAN_VERSION = 2  # 2: way_tags, signals

DEFAULT_MODES = ("bus", "trolleybus")
ADMIN_LEVELS = range(2, 9)  # country .. municipality; finer levels are not used

STOP_ROLES = ("stop", "stop_entry_only", "stop_exit_only")
PLATFORM_ROLES = ("platform", "platform_entry_only", "platform_exit_only")
WAY_ROLES = ("", "forward", "backward")

ROUTE_TAGS = ("ref", "name", "from", "to", "network", "operator", "colour", "route", "public_transport:version")
MASTER_TAGS = ("ref", "name", "network", "operator", "colour", "route_master")
# What the run times need of a route way (run_times.py); ways without any of them are left out.
WAY_TAGS = ("highway", "maxspeed", "maxspeed:forward", "maxspeed:backward", "maxspeed:type", "source:maxspeed",
            "zone:traffic")
REGION_NAME_TAGS = ("name", "name:en")

# Also a directory name and a CDN key segment: no separators, no leading dot, no colon (Windows).
_SNAPSHOT_RE = re.compile(r"[0-9A-Za-z][0-9A-Za-z._-]{0,63}")


class ScanError(ValueError):
    pass


def e6(deg: float) -> int:
    return int(round(deg * 1_000_000))


def _kept(tags, keys: Iterable[str]) -> dict[str, str]:
    return {k: tags[k] for k in keys if k in tags and tags[k] != ""}


def _country_code(tags) -> str:
    cc = tags.get("ISO3166-1:alpha2") or tags.get("ISO3166-1") or ""
    return cc.upper() if re.fullmatch(r"[A-Za-z]{2}", cc) else ""


def _admin_level(tags) -> int | None:
    if tags.get("boundary") != "administrative" or tags.get("type") not in ("boundary", "multipolygon"):
        return None
    try:
        level = int(tags.get("admin_level", ""))
    except ValueError:
        return None
    return level if level in ADMIN_LEVELS else None


def snapshot_of(pbf_path: str) -> str | None:
    """Replication timestamp from the PBF header (Geofabrik sets it) as a snapshot id
    ("2026-12-01T21:21:00Z" -> "20261201T212100Z"), or None."""
    ts = osmium.FileProcessor(pbf_path).header.get("osmosis_replication_timestamp")
    return ts.replace("-", "").replace(":", "") if ts else None


def valid_snapshot(snapshot: str) -> bool:
    return _SNAPSHOT_RE.fullmatch(snapshot) is not None


def scan_extract(pbf_path: str, modes: Iterable[str] = DEFAULT_MODES,
                 progress: Callable[[str], None] | None = None) -> dict:
    """Read one extract into a scan (see module docstring)."""
    say = progress or (lambda _m: None)
    modes = tuple(modes)

    say(f"{pbf_path}: pass 1/2 relations")
    routes: dict[int, dict] = {}
    masters: dict[int, dict] = {}
    boundaries: dict[int, dict] = {}
    for rel in osmium.FileProcessor(pbf_path, osmium.osm.RELATION):
        t = rel.tags
        typ = t.get("type")
        if typ == "route" and t.get("route") in modes:
            routes[rel.id] = {"v": rel.version, "tags": _kept(t, ROUTE_TAGS),
                              "members": [[m.type, m.ref, m.role] for m in rel.members]}
        elif typ == "route_master" and t.get("route_master") in modes:
            masters[rel.id] = {"v": rel.version, "tags": _kept(t, MASTER_TAGS),
                               "routes": [m.ref for m in rel.members if m.type == "r"]}
        else:
            level = _admin_level(t)
            if level is not None:
                boundaries[rel.id] = {
                    "level": level, "cc": _country_code(t) if level == 2 else "",
                    "names": _kept(t, REGION_NAME_TAGS),
                    "outer": [m.ref for m in rel.members if m.type == "w" and m.role in ("outer", "")],
                    "inner": [m.ref for m in rel.members if m.type == "w" and m.role == "inner"],
                }

    route_ways: set[int] = set()
    stop_nodes: set[int] = set()
    stop_ways: set[int] = set()
    for r in routes.values():
        for typ, ref, role in r["members"]:
            if typ == "w" and role in WAY_ROLES:
                route_ways.add(ref)
            elif role in STOP_ROLES or role in PLATFORM_ROLES:
                if typ == "n":
                    stop_nodes.add(ref)
                elif typ == "w":
                    stop_ways.add(ref)
    boundary_ways = {w for b in boundaries.values() for w in b["outer"] + b["inner"]}

    say(f"{pbf_path}: pass 2/2 nodes and ways")
    ways: dict[int, list[list[int]]] = {}
    way_tags: dict[int, dict[str, str]] = {}
    places: dict[str, dict] = {}  # "n<id>" / "w<id>" -> {name, lat, lon}
    lines: dict[int, list[tuple[float, float]]] = {}
    fp = (osmium.FileProcessor(pbf_path, osmium.osm.NODE | osmium.osm.WAY).with_locations()
          .with_filter(osmium.filter.IdFilter(route_ways | stop_ways | boundary_ways).enable_for(osmium.osm.WAY))
          .with_filter(osmium.filter.IdFilter(stop_nodes).enable_for(osmium.osm.NODE)))
    for obj in fp:
        if obj.is_node():
            if obj.location.valid():
                places[f"n{obj.id}"] = {"name": obj.tags.get("name", ""),
                                        "lat": e6(obj.location.lat), "lon": e6(obj.location.lon)}
            continue
        nodes = [n for n in obj.nodes if n.location.valid()]
        if len(nodes) != len(obj.nodes) or not nodes:
            continue  # incomplete way (cut by the extract): treated as missing
        if obj.id in route_ways:
            ways[obj.id] = [[n.ref, e6(n.lat), e6(n.lon)] for n in nodes]
            tags = _kept(obj.tags, WAY_TAGS)
            if tags:
                way_tags[obj.id] = tags
        if obj.id in stop_ways:
            ring = nodes[:-1] if len(nodes) > 1 and nodes[0].ref == nodes[-1].ref else nodes
            places[f"w{obj.id}"] = {"name": obj.tags.get("name", ""),
                                    "lat": round(sum(e6(n.lat) for n in ring) / len(ring)),
                                    "lon": round(sum(e6(n.lon) for n in ring) / len(ring))}
        if obj.id in boundary_ways:
            lines[obj.id] = [(n.lon, n.lat) for n in nodes]

    say(f"{pbf_path}: traffic signals")
    signals = _signals(pbf_path, ways)

    say(f"{pbf_path}: admin regions for {len(places)} stops")
    regions, stop_regions, skipped = _locate(places, boundaries, lines)
    if skipped:
        top = [f"{name or '?'} (r{rid}, level {level})" for rid, level, name in skipped if level <= 4]
        say(f"{pbf_path}: {len(skipped)} admin boundaries are not closed in this extract and were skipped"
            + (f"; country/state level: {', '.join(top)}" if top else ""))
    return {
        "format": SCAN_FORMAT, "version": SCAN_VERSION, "modes": sorted(modes),
        "snapshot": snapshot_of(pbf_path),
        "routes": {str(k): v for k, v in sorted(routes.items())},
        "masters": {str(k): v for k, v in sorted(masters.items())},
        "ways": {str(k): v for k, v in sorted(ways.items())},
        "way_tags": {str(k): v for k, v in sorted(way_tags.items())},
        "signals": {str(k): v for k, v in sorted(signals.items())},
        "places": dict(sorted(places.items())),
        "regions": {str(k): v for k, v in sorted(regions.items())},
        "place_regions": dict(sorted(stop_regions.items())),
        "skipped_regions": skipped,
    }


def _signals(pbf_path: str, ways: dict[int, list[list[int]]]) -> dict[int, str]:
    """The traffic lights on the route ways: node id -> the way direction they are for ("forward",
    "backward", or "" = both or unknown). A pass of its own: filters on tags and on ids cannot be
    combined, and only a few nodes carry the tag."""
    lights = {n.id: n.tags.get("traffic_signals:direction", "")
              for n in osmium.FileProcessor(pbf_path, osmium.osm.NODE)
              .with_filter(osmium.filter.TagFilter(("highway", "traffic_signals")))}
    on_route = {n[0] for w in ways.values() for n in w if n[0] in lights}
    return {n: lights[n] if lights[n] in ("forward", "backward") else "" for n in on_route}


def _polygon(b: dict, lines: dict[int, list]) -> shapely.Geometry | None:
    """Assemble a boundary relation from its way rings; None if a ring is open (cut by the extract)."""
    def rings(way_ids):
        segs = [shapely.LineString(lines[w]) for w in way_ids if w in lines and len(lines[w]) >= 2]
        if len(segs) != len(way_ids):
            return None
        if not segs:
            return shapely.Polygon()
        polys, cuts, dangles, invalid = shapely.polygonize_full(segs)
        if not (shapely.is_empty(cuts) and shapely.is_empty(dangles) and shapely.is_empty(invalid)):
            return None  # a ring is open or broken: a smaller polygon would assign stops wrongly
        return shapely.union_all(shapely.get_parts(polys))

    outer = rings(b["outer"])
    if outer is None or outer.is_empty:
        return None
    inner = rings(b["inner"])
    if inner is None:
        return None
    return outer.difference(inner) if not inner.is_empty else outer


def _locate(places: dict[str, dict], boundaries: dict[int, dict], lines: dict[int, list]):
    """Admin regions (relation ids) containing each stop place, and the boundaries that could
    not be assembled ([relation id, level, name], e.g. cut by the extract)."""
    rids, polys, skipped = [], [], []
    for rid, b in sorted(boundaries.items()):
        poly = _polygon(b, lines)
        if poly is not None:
            rids.append(rid)
            polys.append(poly)
        else:
            skipped.append([rid, b["level"], b["names"].get("name", "")])
    regions = {rid: {"level": boundaries[rid]["level"], "cc": boundaries[rid]["cc"],
                     "names": boundaries[rid]["names"]} for rid in rids}
    keys = sorted(places)
    found: dict[str, list[int]] = {k: [] for k in keys}
    if polys and keys:
        tree = shapely.STRtree(polys)
        pts = shapely.points([(places[k]["lon"] / 1e6, places[k]["lat"] / 1e6) for k in keys])
        pi, ti = tree.query(pts, predicate="within")
        for p, t in zip(pi.tolist(), ti.tolist()):
            found[keys[p]].append(rids[t])
    used = {r for v in found.values() for r in v}
    return ({r: regions[r] for r in used},
            {k: sorted(v, key=lambda r: (regions[r]["level"], r)) for k, v in found.items() if v},
            skipped)


_SCAN_KEYS = ("routes", "masters", "ways", "way_tags", "signals", "places", "regions", "place_regions")


def write_scan(scan: dict, path: str) -> None:
    raw = json.dumps(scan, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    with open(path, "wb") as f:
        f.write(zstandard.ZstdCompressor(level=10).compress(raw))


def read_scan(path: str) -> dict:
    try:
        with open(path, "rb") as f:
            with zstandard.ZstdDecompressor().stream_reader(f) as r:
                scan = json.load(io.TextIOWrapper(r, encoding="utf-8"))
    except (OSError, zstandard.ZstdError, ValueError) as e:  # ValueError covers JSON and UTF-8 errors
        raise ScanError(f"{path}: cannot read scan: {e}") from e
    if not isinstance(scan, dict) or scan.get("format") != SCAN_FORMAT or scan.get("version") != SCAN_VERSION:
        raise ScanError(f"{path}: not a catalogue scan of version {SCAN_VERSION}")
    missing = [k for k in _SCAN_KEYS if not isinstance(scan.get(k), dict)]
    if missing:
        raise ScanError(f"{path}: scan lacks {', '.join(missing)}")
    return scan
