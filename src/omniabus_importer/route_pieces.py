"""Per-tile route pieces (ADR 0019 §4.8, tile format 0.9): split a route polyline at the tile edges.

The split is computed in WGS84 only (ADR 0012 "Seams"): a segment between two OSM nodes is the
straight line in lon/lat, and it crosses a tile edge (a meridian or a parallel of the Web-Mercator
grid) at a point found by linear interpolation in lon/lat. That point depends on nothing but the
two nodes and the grid, so two tiles built in different runs (or chunks) end and start their
pieces at the same geodetic point. A piece shorter than MIN_PIECE_LENGTH (the line clips a tile
corner) joins the piece before it, also decided from lon/lat alone.

`stitch` is the reference for the game's `WorldRegion.from_store` stitching: it follows one relation
from piece to piece by end-point matching across tiles.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .grid import MAX_LAT, TileId, apply, godot_transform, tile_lat, tile_lon
from .stop_match import STOP_ROUTE_MAX_M, LatLon, Track, match_stops, nearest_distance, side_of

if TYPE_CHECKING:
    from .osm_routes import Route

MIN_PIECE_LENGTH = 0.05  # m, shorter pieces (a line clipping a tile corner) merge into the previous one
MATCH_TOLERANCE = 0.05  # m, end point of one piece to the start point of the next (ADR 0019 §4.8)
_R = 6_371_008.8  # m, mean Earth radius: only for the MIN_PIECE_LENGTH test


@dataclass
class Piece:
    tile: TileId
    lonlat: list[tuple[float, float]]
    src: list[int]  # per point: index of the route point that starts the segment it lies on
    edge_start: bool  # the first point is a split point on a tile edge
    edge_end: bool  # the last point is a split point on a tile edge


def _length(ll: list[tuple[float, float]]) -> float:
    a = np.radians(np.asarray(ll, float))
    d = np.diff(a, axis=0)
    c = np.cos((a[1:, 1] + a[:-1, 1]) / 2)
    return float(np.hypot(d[:, 0] * c, d[:, 1]).sum() * _R)


def _tile_of(lon: float, lat: float, z: int) -> tuple[int, int]:
    n = 1 << z
    x = math.floor((lon + 180.0) / 360.0 * n)
    r = math.radians(min(max(lat, -MAX_LAT), MAX_LAT))
    y = math.floor((1.0 - math.log(math.tan(r) + 1.0 / math.cos(r)) / math.pi) / 2.0 * n)
    return min(max(x, 0), n - 1), min(max(y, 0), n - 1)


def _crossings(a: tuple[float, float], b: tuple[float, float], z: int) -> list[tuple[float, float, float]]:
    """(t, lon, lat) where the lon/lat segment a-b crosses a tile edge, 0 < t < 1, sorted by t."""
    (ax, ay), (bx, by) = _tile_of(*a, z), _tile_of(*b, z)
    out = []
    for k in range(min(ax, bx) + 1, max(ax, bx) + 1):  # meridians x = k
        lon = tile_lon(k, z)
        t = (lon - a[0]) / (b[0] - a[0])
        if 0.0 < t < 1.0:
            out.append((t, lon, a[1] + t * (b[1] - a[1])))
    for k in range(min(ay, by) + 1, max(ay, by) + 1):  # parallels y = k
        lat = tile_lat(k, z)
        t = (lat - a[1]) / (b[1] - a[1])
        if 0.0 < t < 1.0:
            out.append((t, a[0] + t * (b[0] - a[0]), lat))
    return sorted(out)


def split_lonlat(lonlat, z: int) -> list[Piece]:
    """Split one chain of route points (lon, lat) into pieces per tile of zoom `z`, in route order.

    Every piece's last point is the next piece's first point (the identical lon/lat). A tile the
    route passes several times gets several pieces."""
    pts = [(float(lo), float(la)) for lo, la in lonlat]
    if len(pts) < 2:
        return []
    raw: list[list] = []  # [tile xy, points, src]
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        if abs(b[0] - a[0]) > 180.0:
            raise ValueError("a route segment crosses the antimeridian; split the chain there first")
        cuts = [(0.0, *a), *_crossings(a, b, z), (1.0, *b)]
        for (t0, lo0, la0), (t1, lo1, la1) in zip(cuts, cuts[1:]):
            if t1 - t0 <= 0.0:
                continue
            tm = (t0 + t1) / 2
            owner = _tile_of(a[0] + tm * (b[0] - a[0]), a[1] + tm * (b[1] - a[1]), z)
            if not raw or raw[-1][0] != owner:
                raw.append([owner, [(lo0, la0)], [i]])
            raw[-1][1].append((lo1, la1))
            raw[-1][2].append(i + 1 if t1 == 1.0 else i)
    merged: list[list] = []
    for owner, p, src in raw:
        if merged and (_length(p) < MIN_PIECE_LENGTH or owner == merged[-1][0]):
            merged[-1][1].extend(p[1:])  # drop the shared split point, continue the previous piece
            merged[-1][2].extend(src[1:])
        else:
            merged.append([owner, list(p), list(src)])
    if len(merged) > 1 and _length(merged[0][1]) < MIN_PIECE_LENGTH:
        # A tiny first piece: the second piece starts at the route's first point instead.
        o, p, src = merged.pop(0)
        merged[0][1][0], merged[0][2][0] = p[0], src[0]
    out = []
    for k, (owner, p, src) in enumerate(merged):
        out.append(Piece(TileId(z, *owner), p, src, edge_start=k > 0, edge_end=k < len(merged) - 1))
    return out


# --------------------------------------------------------------------------- stops on the pieces

PLATFORM_REACH = 40.0  # m: a stop without a platform of its own takes one of its name this close, on its right


def place_stops(route: Route, platforms: dict[str, list[tuple[int, LatLon]]]) -> dict[int, list[tuple[float, list]]]:
    """The stops `route` serves, in its stop order, per chain (`route.chains()`, by its first point):
    (metres along the chain, the tile's `[stop key, platform | 0, side]`).

    The platform is the one the relation lists with the stop, else the nearest of `platforms` (name
    -> key, (lat, lon)) within PLATFORM_REACH that lies right of the bus. A stop farther than
    STOP_ROUTE_MAX_M from the route is left out: its way is missing from the extract, or it is no
    stop of this route."""
    chains = [c for c in route.chains() if len(c) >= 2]
    track = Track([[route.points[i][::-1] for i in c] for c in chains])
    served = [st for st, d in zip(route.served, nearest_distance(track, [st.at for st in route.served]))
              if d <= STOP_ROUTE_MAX_M]
    out: dict[int, list[tuple[float, list]]] = {c.start: [] for c in chains}
    for st, m in zip(served, match_stops(track, [st.at for st in served], [st.platform_at for st in served]) or []):
        platform, side = st.platform, "right"
        if st.platform_at is not None:
            side = side_of(track, m.s, st.platform_at)
        elif st.name:
            near = sorted((_length([st.at[::-1], at[::-1]]), key, at) for key, at in platforms.get(st.name, [])
                          if key != st.key)  # another relation may list the stop itself as a platform
            platform = next((key for d, key, at in near
                             if d <= PLATFORM_REACH and side_of(track, m.s, at) == "right"), 0)
        k = bisect.bisect_right(track.first_seg, m.seg) - 1
        out[chains[k].start].append((m.s - float(track.cum[track.first_seg[k]]), [st.key, platform, side]))
    return out


def stops_of_pieces(pieces: list[Piece], stops: list[tuple[float, list]]) -> list[list]:
    """The entries of `stops` (`place_stops` of this chain) on each of the chain's `pieces`. A stop
    exactly on a tile edge belongs to the piece that ends there."""
    ends = np.cumsum([Track([[p[::-1] for p in piece.lonlat]]).length for piece in pieces])
    out: list[list] = [[] for _ in pieces]
    for s, entry in stops:
        k = int(np.searchsorted(ends, s - 0.001))  # rounding of the lengths
        out[min(k, len(pieces) - 1)].append(entry)
    return out


# --------------------------------------------------------------------------- stitching reference


def _frame_transform(src: TileId, dst: TileId, cache: dict) -> np.ndarray:
    key = (src, dst)
    if key not in cache:
        cache[key] = godot_transform(src.frame(), dst.frame())
    return cache[key]


def stitch(tiles: dict[str, dict], relation: int, start_tile: str, start_seq: int = 0,
           tolerance: float = MATCH_TOLERANCE) -> list[dict]:
    """Follow `relation` through the `routes` of loaded tile.json documents (`tiles`: "z/x/y" ->
    tile.json), starting at piece (start_tile, start_seq), as the game's `from_store` does: from each
    piece's last point continue with the piece of the same relation in a neighbouring tile (or the
    same tile) whose first point lies within `tolerance` metres. Returns the chain of
    {tile, seq, points (in the start tile's frame), lane_offsets, stops, gap (m to the previous piece)}.
    Stops where no piece matches (end of the relation, a missing tile, or a gap in OSM)."""
    cache: dict = {}
    anchor = TileId.parse(start_tile)
    by_tile = {tid: [r for r in t.get("routes", []) if r["osm_relation"] == relation] for tid, t in tiles.items()}
    cur = next(r for r in by_tile[start_tile] if r["seq"] == start_seq)
    cur_tile = start_tile
    out = [{"tile": cur_tile, "seq": cur["seq"], "points": np.asarray(cur["points"], float),
            "lane_offsets": cur["lane_offsets"], "stops": cur.get("stops", []), "gap": 0.0}]
    used = {(cur_tile, cur["seq"])}
    while True:
        here = TileId.parse(cur_tile)
        end = np.asarray(cur["points"][-1], float)
        best = None
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                key = f"{here.z}/{here.x + dx}/{here.y + dy}"
                if key not in by_tile:
                    continue
                m = _frame_transform(here, TileId.parse(key), cache)
                e = apply(m, end[None])[0]
                for r in by_tile[key]:
                    if (key, r["seq"]) in used:
                        continue
                    d = float(np.linalg.norm(np.asarray(r["points"][0], float) - e))
                    # A piece across the edge wins over one in the same tile: a route that turns
                    # back at the edge starts its next pass here at the very same point.
                    rank = (key == cur_tile, d, r["seq"])
                    if d <= tolerance and (best is None or rank < best[0]):
                        best = (rank, key, r)
        if best is None:
            return out
        (_, d, _), cur_tile, cur = best
        used.add((cur_tile, cur["seq"]))
        m = _frame_transform(TileId.parse(cur_tile), anchor, cache)
        out.append({"tile": cur_tile, "seq": cur["seq"], "points": apply(m, np.asarray(cur["points"], float)),
                    "lane_offsets": cur["lane_offsets"], "stops": cur.get("stops", []), "gap": d})


def variant(tiles: dict[str, dict], relation: int, stop_ids: list[int]) -> dict:
    """One line variant stitched from the tiles as the game does it (ADR 0019 §4.8): start at the
    piece of `relation` in the first stop's tile nearest that stop, follow `stitch`, then match the
    stops (`stop_ids`, catalogue ids) by id. `served`: `[stop key, platform, side, tile, seq]` of every
    stop on the pieces, in route order. Everything in the start tile's frame.
    Raises LookupError if the first stop or a piece of the relation in its tile is missing."""
    owner = {s["osm_id"]: (k, s) for k, t in tiles.items() for s in t.get("stops", [])}
    if not stop_ids or stop_ids[0] not in owner:
        raise LookupError(f"relation {relation}: the first stop is in none of the tiles")
    start_tile, first = owner[stop_ids[0]]
    cands = [r for r in tiles[start_tile].get("routes", []) if r["osm_relation"] == relation]
    if not cands:
        raise LookupError(f"relation {relation}: no piece in the first stop's tile {start_tile}")
    p0 = np.asarray(first["position"], float)[[0, 2]]

    def nearness(r):
        """(the stop lies at the piece's very end, distance to the piece): a circular line ends
        next to its first stop too, but the variant starts there."""
        q = np.asarray(r["points"], float)[:, [0, 2]]
        a, ab = q[:-1], np.diff(q, axis=0)
        t = np.clip(np.einsum("ij,ij->i", p0 - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12), 0.0, 1.0)
        d = np.linalg.norm(a + ab * t[:, None] - p0, axis=1)
        k = int(np.argmin(d))
        return (k == len(d) - 1 and t[k] >= 1.0, float(d[k]), r["seq"])

    start = min(cands, key=nearness)
    chain = stitch(tiles, relation, start_tile, start["seq"])
    pts = np.vstack([c["points"] if k == 0 else c["points"][1:] for k, c in enumerate(chain)])
    offs = [o for k, c in enumerate(chain) for o in (c["lane_offsets"] if k == 0 else c["lane_offsets"][1:])]
    cache: dict = {}
    anchor = TileId.parse(start_tile)
    stops = []
    for sid in stop_ids:
        if sid not in owner:
            continue
        key, s = owner[sid]
        pos = apply(_frame_transform(TileId.parse(key), anchor, cache), np.asarray(s["position"], float)[None])[0]
        stops.append({"osm_id": sid, "name": s["name"], "role": s.get("role", "stop"), "tile": key,
                      "position": [round(float(v), 3) for v in pos]})
    return {"osm_relation": relation, "start_tile": start_tile,
            "pieces": [{"tile": c["tile"], "seq": c["seq"], "points": len(c["points"]), "gap": round(c["gap"], 4)}
                       for c in chain],
            "length_m": round(float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()), 2),
            "points": [[round(float(v), 3) for v in p] for p in pts], "lane_offsets": offs, "stops": stops,
            "served": [[*e, c["tile"], c["seq"]] for c in chain for e in c["stops"]]}


def tile_metas(region) -> dict[str, dict]:
    """tile.json of every tile of a region directory."""
    import json
    from pathlib import Path

    import zstandard
    region = Path(region)
    m = json.loads((region / "manifest.json").read_text())
    return {k: json.loads(zstandard.ZstdDecompressor().decompress((region / k / "tile.json.zst").read_bytes()))
            for k in m["tiles"]}


def golden(region, pbf: str, relations: list[int]) -> dict:
    """The golden stitched variants of `relations` (docs/routes.md) from a built region directory;
    each relation's stops are its stop positions and platforms in member order, by catalogue id."""
    from pathlib import Path

    from .osm_routes import routes_in_bbox
    from .tile_build import _sha256_file
    metas = tile_metas(region)
    rels = {r.relation_id: r for r in routes_in_bbox(pbf, (-180.0, -85.0, 180.0, 85.0))}
    out = []
    for rid in relations:
        r = rels[rid]
        out.append({"ref": r.ref, "name": r.name, **variant(metas, rid, [s.key for s in r.stops])})
    return {"format": "omniabus-route-golden", "format_version": 1,
            "tile_format": next(iter(metas.values()))["format_version"],
            "osm": {"file": Path(pbf).name, "sha256": _sha256_file(pbf)},
            "variants": out}
