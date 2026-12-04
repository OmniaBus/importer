"""Worldwide line catalogue (ADR 0017 §1), second pass: union scans, build lines, write files.

Input: one or more scans (`catalogue_scan.scan_extract`) of extracts of the same OSM snapshot.
They are unioned by relation / way / node id first, so a line cut by country extracts is
whole again before its length, stops, tiles and quality issues are computed.

Output (contract `contract/line-catalogue`, documented in docs/line-catalogue.md):

    <out>/<sha256>.index.json             country list
    <out>/index.json                      the same bytes, for local use
    <out>/<sha256>.<CC>.json.zst          one file per country
    <out>/<snapshot>/lines/<line id>.json tiny per-line object for the build service

`<out>` corresponds to the CDN prefix `catalogue/<major>/`. All bytes are deterministic.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import zstandard

from .catalogue_scan import PLATFORM_ROLES, STOP_ROLES, WAY_ROLES, valid_snapshot

FORMAT_VERSION = "0.1"
MAJOR = FORMAT_VERSION.split(".")[0]
TILE_ZOOM = 14
UNKNOWN_COUNTRY = "ZZ"
ZSTD_LEVEL = 19

# Admin level of a country's states ("the level each country uses", ADR 0017 §1).
STATE_LEVELS = {"default": 4}
MUNICIPALITY_MAX_LEVEL = 8
# A platform belongs to the stop position just before / after it if the names match or it is this close.
PLATFORM_MATCH_M = 150.0


class CatalogueError(ValueError):
    pass


# --------------------------------------------------------------------------- union


def union_scans(scans: list[dict]) -> dict:
    """Merge scans of several extracts. Objects with the same id are the same OSM object;
    if two extracts disagree (different snapshots) the higher relation version wins."""
    if not scans:
        raise CatalogueError("no scans to merge")
    out: dict = {k: {} for k in ("routes", "masters", "ways", "places", "regions", "place_regions")}
    out["snapshot"] = next((s["snapshot"] for s in scans if s.get("snapshot")), None)
    for s in scans:
        for kind in ("routes", "masters"):
            for rid, rel in s[kind].items():
                have = out[kind].get(rid)
                if have is None or rel["v"] > have["v"]:
                    out[kind][rid] = rel
        for kind in ("ways", "places", "regions"):
            for k, v in s[kind].items():
                out[kind].setdefault(k, v)
        for k, v in s["place_regions"].items():
            # A stop near a border is in both extracts; keep the most detailed region path.
            if len(v) > len(out["place_regions"].get(k, ())):
                out["place_regions"][k] = v
    return out


# --------------------------------------------------------------------------- geometry


def haversine_m(lat1: int, lon1: int, lat2: int, lon2: int) -> float:
    p1, p2 = math.radians(lat1 / 1e6), math.radians(lat2 / 1e6)
    dp, dl = p2 - p1, math.radians((lon2 - lon1) / 1e6)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6_371_008.8 * math.asin(min(1.0, math.sqrt(a)))


def tile_xy(lat_e6: int, lon_e6: int, zoom: int = TILE_ZOOM) -> tuple[float, float]:
    """Fractional Web-Mercator tile coordinates (XYZ, y down) — ADR 0012's grid."""
    n = 1 << zoom
    lat = max(-85.0511287, min(85.0511287, lat_e6 / 1e6))
    x = (lon_e6 / 1e6 + 180.0) / 360.0 * n
    y = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n
    return min(max(x, 0.0), n - 1e-9), min(max(y, 0.0), n - 1e-9)


def route_tiles(chains: list[list[tuple[int, int]]], zoom: int = TILE_ZOOM) -> list[tuple[int, int]]:
    """Tiles touched by the polylines in route order, each followed by its unseen ring."""
    touched: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()

    def add(t):
        if t not in seen:
            seen.add(t)
            touched.append(t)

    for chain in chains:
        prev = None
        for lat, lon in chain:
            cur = tile_xy(lat, lon, zoom)
            if prev is None:
                add((int(cur[0]), int(cur[1])))
            else:
                steps = max(1, math.ceil(max(abs(cur[0] - prev[0]), abs(cur[1] - prev[1])) * 8))
                for i in range(1, steps + 1):
                    f = i / steps
                    add((int(prev[0] + (cur[0] - prev[0]) * f), int(prev[1] + (cur[1] - prev[1]) * f)))
            prev = cur
    n = 1 << zoom
    out: list[tuple[int, int]] = []
    done: set[tuple[int, int]] = set()
    for x, y in touched:
        for dy in (0, -1, 1):
            for dx in (0, -1, 1):
                t = ((x + dx) % n, y + dy)
                if 0 <= t[1] < n and t not in done:
                    done.add(t)
                    out.append(t)
    return out


def delta_code(tiles: list[tuple[int, int]]) -> list[int]:
    """[x0, y0, dx1, dy1, ...]."""
    out: list[int] = []
    px = py = 0
    for i, (x, y) in enumerate(tiles):
        out += [x, y] if i == 0 else [x - px, y - py]
        px, py = x, y
    return out


def delta_decode(codes: list[int]) -> list[tuple[int, int]]:
    tiles: list[tuple[int, int]] = []
    x = y = 0
    for i in range(0, len(codes), 2):
        x, y = (codes[i], codes[i + 1]) if i == 0 else (x + codes[i], y + codes[i + 1])
        tiles.append((x, y))
    return tiles


def chain_ways(way_ids: list[int], ways: dict[str, list]) -> tuple[list[list[tuple[int, int]]], int, int]:
    """Chain the route's ways end to end. Returns (chains of (lat, lon), gaps, missing ways).

    A gap is a place where consecutive ways do not share an end node (or a way is missing);
    the polyline is split there. Handles a reversed first way and roundabouts (closed ways
    entered and left at any node)."""
    chains: list[list[list[int]]] = []
    cur: list[list[int]] | None = None
    ring: list[list[int]] | None = None  # roundabout entered, exit not known yet
    gaps = missing = 0
    first = True

    def close_ring():
        nonlocal ring
        if ring is not None:
            cur.extend(ring[1:])
            ring = None

    for wid in way_ids:
        seq = ways.get(str(wid))
        if seq is None:
            missing += 1
            if cur is not None:
                close_ring()
                chains.append(cur)
                gaps += 1
            cur, first = None, True
            continue
        closed = len(seq) > 2 and seq[0][0] == seq[-1][0]
        if cur is None:
            cur, first = list(seq), True
            if closed:
                ring, cur = list(seq), [seq[0]]
            continue
        if ring is not None:
            ids = [n[0] for n in ring]
            hit = next((i for i, n in enumerate(ids) if n in (seq[0][0], seq[-1][0])), None)
            if hit is not None:
                cur.extend(ring[1:hit + 1])
                ring = None
            else:
                close_ring()
        end = cur[-1][0]
        if closed:
            ids = [n[0] for n in seq[:-1]]
            if end in ids:
                i = ids.index(end)
                ring = seq[i:-1] + seq[:i + 1]
                first = False
                continue
        if seq[0][0] == end:
            cur.extend(seq[1:])
        elif seq[-1][0] == end:
            cur.extend(seq[-2::-1])
        elif first and len(cur) > 1 and cur[0][0] in (seq[0][0], seq[-1][0]):
            cur.reverse()
            cur.extend(seq[1:] if seq[0][0] == cur[-1][0] else seq[-2::-1])
        else:
            gaps += 1
            chains.append(cur)
            cur = list(seq)
            if closed:
                ring, cur = list(seq), [seq[0]]
        first = False
    if cur is not None:
        close_ring()
        chains.append(cur)
    return [[(n[1], n[2]) for n in c] for c in chains], gaps, missing


# --------------------------------------------------------------------------- lines


@dataclass
class Stop:
    key: str  # "n<id>" / "w<id>" of the element giving the position
    name: str
    lat: int
    lon: int

    @property
    def osm_id(self) -> int:
        return int(self.key[1:]) * (1 if self.key[0] == "n" else -1)


@dataclass
class Variant:
    relation: int
    mode: str
    tags: dict
    stops: list[Stop]
    chains: list[list[tuple[int, int]]]
    length_m: int
    tiles: list[tuple[int, int]]
    issues: list[str]


@dataclass
class Line:
    id: str
    tags: dict
    mode: str
    variants: list[Variant] = field(default_factory=list)


def _stops(members: list, places: dict) -> tuple[list[Stop], set[str], int]:
    entries: list[dict] = []  # {stop: key|None, platform: key|None}
    missing = 0

    def near(a: str, b: str) -> bool:
        pa, pb = places[a], places[b]
        if pa["name"] and pa["name"] == pb["name"]:
            return True
        return haversine_m(pa["lat"], pa["lon"], pb["lat"], pb["lon"]) <= PLATFORM_MATCH_M

    for typ, ref, role in members:
        is_stop, is_platform = role in STOP_ROLES, role in PLATFORM_ROLES
        if not (is_stop or is_platform) or typ not in ("n", "w"):
            continue
        key = f"{typ}{ref}"
        if key not in places:
            missing += 1
            continue
        mine, other = ("stop", "platform") if is_stop else ("platform", "stop")
        last = entries[-1] if entries else None
        if last is not None and last[mine] is None and last[other] is not None and near(last[other], key):
            last[mine] = key
        else:
            entries.append({mine: key, other: None})
    stops, issues = [], set()
    for e in entries:
        pos = e["stop"] or e["platform"]
        name = (places[e["stop"]]["name"] if e["stop"] else "") or (places[e["platform"]]["name"] if e["platform"] else "")
        if e["stop"] and not e["platform"]:
            issues.add("stop_without_platform")
        if not name:
            issues.add("unnamed_stop")
        stops.append(Stop(pos, name, places[pos]["lat"], places[pos]["lon"]))
    return stops, issues, missing


def build_variant(rid: int, rel: dict, merged: dict) -> Variant:
    tags, members = rel["tags"], rel["members"]
    way_ids = [ref for typ, ref, role in members if typ == "w" and role in WAY_ROLES]
    chains, gaps, missing_ways = chain_ways(way_ids, merged["ways"])
    stops, issues, missing_stops = _stops(members, merged["places"])
    if gaps or missing_ways:
        issues.add("gap")
    if missing_ways or missing_stops:
        issues.add("missing_members")
    first_way = next((i for i, (typ, _r, role) in enumerate(members) if typ == "w" and role in WAY_ROLES), None)
    if first_way is not None and any(role in STOP_ROLES + PLATFORM_ROLES for _t, _r, role in members[first_way:]):
        issues.add("unordered")
    if tags.get("public_transport:version") == "1":
        issues.add("ptv1")
    if not stops:
        issues.add("no_stops")
    if not way_ids:
        issues.add("no_ways")
    length = sum(haversine_m(*a, *b) for c in chains for a, b in zip(c, c[1:]))
    shape = chains if any(len(c) > 1 for c in chains) else [[(s.lat, s.lon) for s in stops]]
    return Variant(relation=rid, mode=tags.get("route", ""), tags=tags, stops=stops, chains=chains,
                   length_m=int(round(length)), tiles=route_tiles(shape), issues=sorted(issues))


LONE_ROUTE_JOIN_M = 2000.0


def _bbox(v: Variant) -> tuple[int, int, int, int] | None:
    pts = [p for c in v.chains for p in c] + [(s.lat, s.lon) for s in v.stops]
    if not pts:
        return None
    return min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)


def _near_routes(a: Variant, b: Variant) -> bool:
    """True if the bounding boxes of two variants are at most LONE_ROUTE_JOIN_M apart."""
    ba, bb = _bbox(a), _bbox(b)
    if ba is None or bb is None:
        return False

    def closest(a0, a1, b0, b1):  # closest values of two intervals
        if a1 < b0:
            return a1, b0
        if b1 < a0:
            return a0, b1
        m = max(a0, b0)
        return m, m

    lat_a, lat_b = closest(ba[0], ba[2], bb[0], bb[2])
    lon_a, lon_b = closest(ba[1], ba[3], bb[1], bb[3])
    return haversine_m(lat_a, lon_a, lat_b, lon_b) <= LONE_ROUTE_JOIN_M


def build_lines(merged: dict) -> list[Line]:
    """Group route variants into lines by their route_master (lowest master id wins if a
    route is in several); a route without a master is a line of its own."""
    master_of: dict[int, int] = {}
    for mid in sorted(merged["masters"], key=int):
        for r in merged["masters"][mid]["routes"]:
            if str(r) in merged["routes"]:
                master_of.setdefault(r, int(mid))
    groups: dict[int, list[int]] = {}
    built: dict[int, Variant] = {}
    lone: dict[tuple, list[int]] = {}
    for rid in sorted(merged["routes"], key=int):
        r = int(rid)
        built[r] = build_variant(r, merged["routes"][rid], merged)
        if r in master_of:
            groups.setdefault(master_of[r], []).append(r)
        else:
            t = built[r].tags
            key = (built[r].mode, t.get("ref", ""), t.get("network", ""), t.get("operator", ""))
            lone.setdefault(key, []).append(r) if key[1] else groups.setdefault(r, []).append(r)
    # Routes without a route_master (e.g. both directions of Linz line 38) are grouped into one
    # line when mode, ref, network and operator agree and they lie close together; the line id
    # is the lowest relation id of the group.
    for rids in lone.values():
        clusters: list[list[int]] = []
        for r in rids:
            hit = next((c for c in clusters if any(_near_routes(built[r], built[o]) for o in c)), None)
            hit.append(r) if hit is not None else clusters.append([r])
        for c in clusters:
            groups[min(c)] = c
    lines = []
    for lid in sorted(groups):
        variants = [built[r] for r in sorted(groups[lid])]
        mtags = merged["masters"][str(lid)]["tags"] if str(lid) in merged["masters"] else {}
        vt = variants[0].tags
        tags = {k: mtags.get(k) or vt.get(k, "") for k in ("ref", "name", "network", "operator", "colour")}
        if not mtags:
            tags["name"] = vt.get("name", "")
        mode = mtags.get("route_master") or variants[0].mode
        lines.append(Line(id=f"r{lid}", tags=tags, mode=mode, variants=variants))
    return lines


# --------------------------------------------------------------------------- regions


def normalise_colour(c: str) -> str:
    c = (c or "").strip()
    if re.fullmatch(r"#[0-9A-Fa-f]{6}", c):
        return c.upper()
    if re.fullmatch(r"#[0-9A-Fa-f]{3}", c):
        return "#" + "".join(ch * 2 for ch in c[1:]).upper()
    return ""


@dataclass
class Path_:
    cc: str
    state: str | None  # region relation id as str
    municipality: str | None


def stop_path(key: str, merged: dict, fallback_cc: str) -> Path_:
    rids = [str(r) for r in merged["place_regions"].get(key, [])]
    regions = merged["regions"]
    cc = next((regions[r]["cc"] for r in rids if regions[r]["level"] == 2 and regions[r]["cc"]), "") or fallback_cc
    state_level = STATE_LEVELS.get(cc, STATE_LEVELS["default"])
    state = next((r for r in rids if regions[r]["level"] == state_level), None)
    munis = [r for r in rids if state_level < regions[r]["level"] <= MUNICIPALITY_MAX_LEVEL]
    muni = max(munis, key=lambda r: (regions[r]["level"], -int(r)), default=None)
    return Path_(cc, state, muni)


def line_countries(paths: list[list[Path_]], fallback_cc: str) -> list[str]:
    """Countries a line serves. Unknown (stops outside every complete country boundary, e.g. the
    foreign end of a border line in a single-country extract) counts only if nothing else is known."""
    ccs = {p.cc for vp in paths for p in vp}
    return sorted(ccs - {UNKNOWN_COUNTRY}) or sorted(ccs) or [fallback_cc]


def country_names(merged: dict) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for rid in sorted(merged["regions"], key=int):
        r = merged["regions"][rid]
        if r["level"] == 2 and r["cc"] and r["cc"] not in out:
            out[r["cc"]] = r["names"]
    return out


# --------------------------------------------------------------------------- output


def _json_bytes(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _zstd(raw: bytes) -> bytes:
    return zstandard.ZstdCompressor(level=ZSTD_LEVEL, write_content_size=True, write_checksum=False).compress(raw)


@dataclass
class CatalogueFiles:
    snapshot: str
    files: dict[str, bytes]  # relative path -> bytes
    countries: list[dict]
    line_count: int


def build_catalogue(scans: list[dict], snapshot: str | None = None, fallback_cc: str = UNKNOWN_COUNTRY) -> CatalogueFiles:
    """Build every catalogue file in memory (relative path -> bytes)."""
    merged = union_scans(scans)
    snapshot = snapshot or merged["snapshot"]
    if not snapshot:
        raise CatalogueError("no OSM snapshot id in the extracts; pass one explicitly")
    if not valid_snapshot(snapshot):
        raise CatalogueError(f"invalid snapshot id {snapshot!r}")
    fallback_cc = fallback_cc.upper()
    lines = build_lines(merged)
    names = country_names(merged)

    per_country: dict[str, list[tuple[Line, list[list[Path_]]]]] = {}
    files: dict[str, bytes] = {}
    for line in lines:
        paths = [[stop_path(s.key, merged, fallback_cc) for s in v.stops] for v in line.variants]
        ccs = line_countries(paths, fallback_cc)
        for cc in ccs:
            per_country.setdefault(cc, []).append((line, paths))
        files[f"{snapshot}/lines/{line.id}.json"] = _json_bytes(_line_object(line, ccs, snapshot))

    countries = []
    for cc in sorted(per_country):
        doc = _country_doc(cc, per_country[cc], merged, snapshot)
        raw = _json_bytes(doc)
        blob = _zstd(raw)
        sha = hashlib.sha256(blob).hexdigest()
        name = f"{sha}.{cc}.json.zst"
        files[name] = blob
        entry = {"cc": cc, "name": names.get(cc, {}).get("name", ""), "lines": len(doc["lines"]),
                 "file": name, "sha256": sha, "size": len(blob), "raw_size": len(raw)}
        if names.get(cc, {}).get("name:en"):
            entry["names"] = {"en": names[cc]["name:en"]}
        countries.append(entry)
    index = _json_bytes({"format": "omniabus-line-catalogue-index", "format_version": FORMAT_VERSION,
                         "snapshot": snapshot, "countries": countries})
    files[f"{hashlib.sha256(index).hexdigest()}.index.json"] = index
    files["index.json"] = index
    return CatalogueFiles(snapshot=snapshot, files=files, countries=countries, line_count=len(lines))


def _line_object(line: Line, ccs: list[str], snapshot: str) -> dict:
    union: list[tuple[int, int]] = []
    seen: set = set()
    for v in line.variants:
        for t in v.tiles:
            if t not in seen:
                seen.add(t)
                union.append(t)
    return {"format": "omniabus-line", "format_version": FORMAT_VERSION, "snapshot": snapshot,
            "id": line.id, "mode": line.mode, "ref": line.tags["ref"], "countries": ccs,
            "tiles": delta_code(union),
            "variants": [{"relation": v.relation, "tiles": delta_code(v.tiles),
                          "stops": [[s.name, s.lat, s.lon, s.osm_id] for s in v.stops]} for v in line.variants]}


def _country_doc(cc: str, entries: list, merged: dict, snapshot: str) -> dict:
    regions: list[dict] = []
    region_idx: dict[str, int] = {}
    stops: list[list] = []
    stop_idx: dict[str, int] = {}

    def region(rid: str | None, parent: int) -> int:
        if rid is None:
            return parent
        if rid not in region_idx:
            r = merged["regions"][rid]
            region_idx[rid] = len(regions)
            regions.append({"name": r["names"].get("name", ""), "level": r["level"], "parent": parent, "osm": int(rid)})
        return region_idx[rid]

    out_lines = []
    for line, paths in entries:
        muni_count: Counter = Counter()
        first_seen: dict[int, int] = {}
        variants = []
        for v, vpaths in zip(line.variants, paths):
            idxs = []
            for s, p in zip(v.stops, vpaths):
                if s.key not in stop_idx:
                    stop_idx[s.key] = len(stops)
                    stops.append([s.name, s.lat, s.lon, s.osm_id])
                idxs.append(stop_idx[s.key])
                if p.cc == cc:
                    m = region(p.municipality, region(p.state, -1))
                    if m >= 0:
                        muni_count[m] += 1
                        first_seen.setdefault(m, len(first_seen))
            t = v.tags
            variants.append({"relation": v.relation, "name": t.get("name", ""), "from": t.get("from", ""),
                             "to": t.get("to", ""), "length_m": v.length_m, "stops": idxs,
                             "tiles": delta_code(v.tiles), "issues": v.issues})
        ranked = sorted(muni_count, key=lambda m: (-muni_count[m], first_seen[m]))
        pts = [p for v in line.variants for c in v.chains for p in c] + \
              [(s.lat, s.lon) for v in line.variants for s in v.stops]
        bbox = [min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)] \
            if pts else []
        out_lines.append({
            "id": line.id, "mode": line.mode, "ref": line.tags["ref"], "name": line.tags["name"],
            "network": line.tags["network"], "operator": line.tags["operator"],
            "colour": normalise_colour(line.tags["colour"]),
            "region": ranked[0] if ranked else -1, "also_in": ranked[1:],
            "countries": line_countries(paths, cc),
            "bbox": bbox, "length_m": max(v.length_m for v in line.variants),
            "stop_count": len({s.key for v in line.variants for s in v.stops}),
            "variants": variants,
        })
    return {"format": "omniabus-line-catalogue", "format_version": FORMAT_VERSION, "cc": cc,
            "snapshot": snapshot, "regions": regions, "stops": stops, "lines": out_lines}


def write_catalogue(cat: CatalogueFiles, out_dir: str | os.PathLike) -> None:
    out = Path(out_dir).resolve()
    for rel, data in sorted(cat.files.items()):
        p = (out / rel).resolve()
        if not p.is_relative_to(out):
            raise CatalogueError(f"refusing to write outside the output directory: {rel!r}")
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, p)
