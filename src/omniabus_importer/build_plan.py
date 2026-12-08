"""Plan a tile build run (ADR 0019 §3): build areas, tile ranges and lines -> chunks.

`ci/build-areas.toml` names rectangles; a run builds every z14 tile that intersects the chosen
areas, plus an explicit tile range, plus the route + 1 ring tiles of a line. Each tile is
assigned to the first area (file order) that contains it, which decides its sources (OSM
extracts, DEM, geoid, countries). Tiles are cut into chunks of at most 120 tiles, compact
blocks inside one z8 cell, which the build matrix builds in parallel. The weekly run skips a
tile whose live entry was built by the same importer from the same inputs.
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from . import world_index as wi
from .grid import TileId, tiles_covering

AREA_ID = re.compile(r"[a-z0-9-]{1,32}")
CHUNK_TILES = 120
MAX_CHUNKS = 256
MAX_RANGE_TILES = 5000
# Tiles per run while simulate/publish download every chunk artifact at once (~2.1 MB per
# urban tile, artifacts + staged copy on a ~14 GB runner disk). Lifted by per-chunk publishing.
MAX_RUN_TILES = 2000
# `build-tiles` decides a whole z11 cell (8 × 8 z14 tiles) + 1 ring of tiles around it and
# writes only the requested tiles (docs/routes.md): chunks are whole cells, never a split one.
DECISION_ZOOM = 11
CHUNK_BUFFER_M = 2000.0  # extract cut around the decided area (ADR 0017 §6: influence radius < buffer)
CELL_ZOOM = 8  # chunks stay inside one z8 cell (compact extracts)
MAX_CHUNK_CELLS = 2  # z11 cells per chunk, each way


class PlanError(ValueError):
    pass


@dataclass(frozen=True)
class Area:
    id: str
    name: str
    bbox: tuple[float, float, float, float]
    osm: tuple[str, ...]
    dem: tuple[str, ...]
    geoid: str
    cc: tuple[str, ...]
    weekly: bool

    def tiles(self) -> list[str]:
        return [str(t) for t in tiles_covering(self.bbox, wi.TILE_ZOOM)]


@dataclass
class AreaConfig:
    areas: list[Area]
    geoids: dict[str, dict]

    def area(self, area_id: str) -> Area:
        for a in self.areas:
            if a.id == area_id:
                return a
        raise PlanError(f"no build area {area_id!r} (known: {', '.join(a.id for a in self.areas)})")


def load_areas(path: str | Path) -> AreaConfig:
    return parse_areas(Path(path).read_text(encoding="utf-8"))


def parse_areas(text: str) -> AreaConfig:
    try:
        doc = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise PlanError(f"build-areas.toml: {e}") from None
    if doc.get("format") != 1:
        raise PlanError("build-areas.toml: format must be 1")
    geoids = doc.get("geoid") or {}
    for name, g in geoids.items():
        if not (isinstance(g, dict) and str(g.get("url", "")).startswith("https://")
                and isinstance(g.get("sha256"), str) and wi.HEX64.fullmatch(g["sha256"])):
            raise PlanError(f"build-areas.toml: geoid {name} needs an https url and a sha256")
    areas, seen = [], set()
    for raw in doc.get("area") or []:
        aid = raw.get("id")
        if not isinstance(aid, str) or not AREA_ID.fullmatch(aid) or aid in seen:
            raise PlanError(f"build-areas.toml: area id {aid!r} must match [a-z0-9-]{{1,32}} and be unique")
        seen.add(aid)
        bbox = raw.get("bbox")
        if not (isinstance(bbox, list) and len(bbox) == 4 and all(isinstance(v, (int, float)) for v in bbox)
                and -180 <= bbox[0] < bbox[2] <= 180 and -85 <= bbox[1] < bbox[3] <= 85):
            raise PlanError(f"area {aid}: bbox must be [west, south, east, north] with west < east, south < north")
        osm = raw.get("osm")
        if not (isinstance(osm, list) and osm and all(isinstance(u, str) and u.startswith("https://") for u in osm)):
            raise PlanError(f"area {aid}: osm must be a list of https URLs")
        dem = raw.get("dem")
        if not (isinstance(dem, list) and dem and all(isinstance(u, str) for u in dem)):
            raise PlanError(f"area {aid}: dem must be a list of rasters")
        if raw.get("geoid") not in geoids:
            raise PlanError(f"area {aid}: geoid {raw.get('geoid')!r} is not in [geoid.*]")
        cc = raw.get("cc")
        if not (isinstance(cc, list) and cc and all(isinstance(c, str) and wi.CC.fullmatch(c) for c in cc)):
            raise PlanError(f"area {aid}: cc must be a list of uppercase ISO 3166-1 alpha-2 codes")
        areas.append(Area(id=aid, name=str(raw.get("name") or aid), bbox=tuple(float(v) for v in bbox),
                          osm=tuple(osm), dem=tuple(dem), geoid=raw["geoid"], cc=tuple(sorted(set(cc))),
                          weekly=bool(raw.get("weekly", False))))
    if not areas:
        raise PlanError("build-areas.toml: no [[area]]")
    return AreaConfig(areas, geoids)


def parse_line(text: str) -> tuple[str, int]:
    """`area:r<relation id>` (a route_master or a route relation) -> (area id, relation id)."""
    m = re.fullmatch(r"([a-z0-9-]{1,32}):r([1-9][0-9]*)", text.strip())
    if m is None:
        raise PlanError(f"line {text!r} must be <area id>:r<relation id>, e.g. linz:r32260")
    return m[1], int(m[2])


def line_tiles(scan: dict, relation: int, catalogue_lines: list[dict] | None = None) -> list[str]:
    """Route + 1 ring tiles of every variant of the line that `relation` is (its catalogue id:
    the route_master, or the lowest variant id of a master-less line) or belongs to (a variant
    relation). Looked up like the catalogue does, in a `catalogue_scan` result of the area's
    extract first; then in `catalogue_lines` (lines of the published catalogue's country files),
    whose variants are taken from the scan if it has them. A bbox extract may drop route
    masters, so the catalogue is what resolves a master id there."""
    from .catalogue import build_lines, build_variant, delta_decode, union_scans
    merged = union_scans([scan])
    for line in build_lines(merged):
        if line.id == f"r{relation}" or any(v.relation == relation for v in line.variants):
            return _keys(t for v in line.variants for t in v.tiles)
    for line in catalogue_lines or []:
        variants = line.get("variants") or []
        if line.get("id") == f"r{relation}" or any(v.get("relation") == relation for v in variants):
            out = []
            for v in variants:
                rid = str(v["relation"])
                if rid in merged["routes"]:
                    out += build_variant(int(rid), merged["routes"][rid], merged).tiles
                else:
                    out += delta_decode(v["tiles"])
            return _keys(out)
    raise PlanError(f"relation {relation} is no line or line variant in the extract or the catalogue")


def _keys(tiles) -> list[str]:
    return wi.sort_tiles(wi.tile_key(wi.TILE_ZOOM, x, y) for x, y in tiles)


@dataclass
class Chunk:
    id: str
    area: str
    tiles: list[str]

    def context(self) -> list[str]:
        """Every tile `build-tiles` decides for this chunk: its z11 cells + 1 ring (the DEM window)."""
        return decision_tiles(self.tiles)

    def bbox(self, buffer_m: float = CHUNK_BUFFER_M) -> tuple[float, float, float, float]:
        """lon/lat box of the decided tiles plus `buffer_m` (for the extract cut)."""
        import math
        bs = [TileId.parse(k).bounds() for k in self.context()]
        w, s, e, n = min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs)
        dlat = buffer_m / 111_320.0
        dlon = buffer_m / (111_320.0 * math.cos(math.radians(max(abs(s), abs(n)))))
        return (round(w - dlon, 6), round(s - dlat, 6), round(e + dlon, 6), round(n + dlat, 6))


def decision_cell(tile: str) -> tuple[int, int]:
    _z, x, y = wi.check_tile_key(tile)
    s = wi.TILE_ZOOM - DECISION_ZOOM
    return x >> s, y >> s


def decision_tiles(tiles: Iterable[str]) -> list[str]:
    """The z11 cells of `tiles`, all their z14 tiles plus one ring around each cell."""
    n = 1 << (wi.TILE_ZOOM - DECISION_ZOOM)
    top = (1 << wi.TILE_ZOOM) - 1
    out = set()
    for cx, cy in {decision_cell(t) for t in tiles}:
        for x in range(max(cx * n - 1, 0), min(cx * n + n, top) + 1):
            for y in range(max(cy * n - 1, 0), min(cy * n + n, top) + 1):
                out.add(wi.tile_key(wi.TILE_ZOOM, x, y))
    return wi.sort_tiles(out)


@dataclass
class Plan:
    chunks: list[Chunk]
    skipped: list[str] = field(default_factory=list)  # unchanged inputs (weekly / not forced)
    assignment: dict[str, str] = field(default_factory=dict)  # tile -> area

    @property
    def tiles(self) -> list[str]:
        return wi.sort_tiles(t for c in self.chunks for t in c.tiles)


def _inputs_key(inputs: dict | None) -> tuple | None:
    """What the weekly skip compares: extract URLs + md5s, DEM URLs, geoid sha256."""
    if not isinstance(inputs, dict):
        return None
    try:
        osm = tuple(sorted((o["url"], o["md5"]) for o in inputs.get("osm", [])))
        dem = tuple(d["url"] for d in inputs.get("dem", []))
        geoid = inputs.get("geoid", {}).get("sha256")
    except (KeyError, TypeError, AttributeError):
        return None
    return osm, dem, geoid


def plan(cfg: AreaConfig, *, areas: Iterable[str] = (), tile_range: str = "", line: tuple[str, list[str]] | None = None,
         live_index: dict | None = None, importer: str = "", inputs: dict[str, dict] | None = None,
         force: bool = False, chunk_tiles: int = CHUNK_TILES, max_chunks: int = MAX_CHUNKS,
         max_tiles: int = MAX_RUN_TILES) -> Plan:
    """Tiles = ∪ areas ∪ range ∪ line (line = (area id, its tiles)); each assigned to the first
    area containing it (a line's tiles outside every area take the line's area; a range tile
    outside every area is an error). Unless `force`, tiles whose live entry has the same
    importer and the same inputs (`inputs`: area id -> current inputs) are skipped, and so are
    retired tiles that only an area names (retire-tiles.yml removed them on purpose; a range or a
    line builds them again)."""
    owner: dict[str, str] = {}
    for a in cfg.areas:
        for t in a.tiles():
            owner.setdefault(t, a.id)
    wanted: dict[str, str] = {}
    from_areas: set[str] = set()
    for aid in areas:
        for t in cfg.area(aid).tiles():
            wanted[t] = owner[t]
            from_areas.add(t)
    if tile_range:
        for t in wi.parse_range(tile_range, MAX_RANGE_TILES):
            if t not in owner:
                raise PlanError(f"range tile {t} lies in no build area: add an area first (sources come from it)")
            wanted[t] = owner[t]
            from_areas.discard(t)
    if line is not None:
        aid, ltiles = line
        cfg.area(aid)
        for t in ltiles:
            wanted[t] = owner.get(t, aid)
            from_areas.discard(t)
    if not wanted:
        raise PlanError("nothing to build: name areas, a range or a line")
    # build-tiles decides a whole z11 cell with one set of sources: a cell belongs to the first
    # area (file order) that contains any of its tiles — a property of the configuration, not
    # of the request, so every run decides it alike. A cell no area touches (line tiles outside
    # every area) takes the line's area. An area's extract must cover its cells + 1 ring.
    cell_area: dict[tuple[int, int], str] = {}
    for a in cfg.areas:
        for t in a.tiles():
            cell_area.setdefault(decision_cell(t), a.id)
    wanted = {t: cell_area.get(decision_cell(t), area_id) for t, area_id in wanted.items()}
    skipped = []
    if not force and live_index is not None:
        for t in list(wanted):
            if t in from_areas and t in live_index.get("retired", {}):
                skipped.append(t)
                del wanted[t]
                continue
            e = live_index["tiles"].get(t)
            if e is None:
                continue
            b = live_index["builds"].get(e["b"], {})
            now = _inputs_key((inputs or {}).get(wanted[t]))
            was = _inputs_key(b.get("inputs", {}).get(wanted[t]))
            if importer and b.get("importer") == importer and now is not None and was == now:
                skipped.append(t)
                del wanted[t]
    if len(wanted) > max_tiles:
        raise PlanError(f"{len(wanted)} tiles, more than {max_tiles} per run (runner disk while chunks are "
                        "published together): split the request into ranges")
    chunks = _chunk(wanted, chunk_tiles)
    if len(chunks) > max_chunks:
        raise PlanError(f"{len(chunks)} chunks, more than {max_chunks} (GitHub's matrix limit): split the request")
    return Plan(chunks, wi.sort_tiles(skipped), wanted)


def _chunk(wanted: dict[str, str], chunk_tiles: int) -> list[Chunk]:
    """Whole z11 decision cells (≤ 64 tiles each), packed in order into chunks of at most
    `chunk_tiles` tiles inside one z8 cell and one area. A cell joins the current chunk only if
    it touches one of its cells (8-neighbourhood) and the chunk then spans at most
    MAX_CHUNK_CELLS cells each way, so the decided area — extract cut and DEM window (~3.4 GB of
    1 m DEM for 2 × 2 cells + ring) — stays bounded. A cell is never split."""
    if chunk_tiles < (1 << 2 * (wi.TILE_ZOOM - DECISION_ZOOM)):
        raise PlanError(f"chunk size {chunk_tiles} is smaller than one z{DECISION_ZOOM} cell")
    cells: dict[tuple, list[str]] = {}
    shift = DECISION_ZOOM - CELL_ZOOM
    for t in wanted:
        cx, cy = decision_cell(t)
        cells.setdefault((wanted[t], cx >> shift, cy >> shift, cy, cx), []).append(t)
    chunks: list[Chunk] = []
    cur: list[str] = []
    cur_cells: list[tuple[int, int]] = []
    cur_key = None

    def touches(c) -> bool:
        if not any(abs(c[0] - o[0]) <= 1 and abs(c[1] - o[1]) <= 1 for o in cur_cells):
            return False
        xs = [o[0] for o in cur_cells] + [c[0]]
        ys = [o[1] for o in cur_cells] + [c[1]]
        return max(xs) - min(xs) < MAX_CHUNK_CELLS and max(ys) - min(ys) < MAX_CHUNK_CELLS

    for key in sorted(cells):  # area, z8 cell, then cells row by row: deterministic
        tiles = wi.sort_tiles(cells[key])
        group, cell = key[:3], (key[4], key[3])
        if cur and (cur_key != group or len(cur) + len(tiles) > chunk_tiles or not touches(cell)):
            chunks.append(Chunk(f"c{len(chunks):03d}", cur_key[0], wi.sort_tiles(cur)))
            cur, cur_cells = [], []
        cur += tiles
        cur_cells.append(cell)
        cur_key = group
    if cur:
        chunks.append(Chunk(f"c{len(chunks):03d}", cur_key[0], wi.sort_tiles(cur)))
    return chunks


def area_inputs(area: Area, md5s: dict[str, str], geoids: dict[str, dict]) -> dict:
    """The inputs record of an area as the plan knows it (sha256/snapshot are added by the
    sources job)."""
    return {"osm": [{"url": u, "md5": md5s[u]} for u in area.osm], "dem": [{"url": d} for d in area.dem],
            "geoid": {"name": area.geoid, "sha256": geoids[area.geoid]["sha256"]}}


def chunk_entries(p: Plan, cfg: AreaConfig) -> list[dict]:
    """One entry per chunk with everything its build job needs (written to plan.json)."""
    out = []
    for c in p.chunks:
        a = cfg.area(c.area)
        out.append({"chunk": c.id, "area": a.id, "tiles": " ".join(c.tiles), "count": len(c.tiles),
                    "context": " ".join(c.context()),
                    "bbox": " ".join(f"{v:.6f}" for v in c.bbox()), "osm": " ".join(a.osm),
                    "dem": " ".join(a.dem), "geoid": a.geoid, "cc": " ".join(a.cc)})
    return out


def matrix(p: Plan) -> list[dict]:
    """The build matrix (a job output, limited to 1 MB): only the chunk id, area and size; the
    job reads the rest from plan.json."""
    return [{"chunk": c.id, "area": c.area, "count": len(c.tiles)} for c in p.chunks]
