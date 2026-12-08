"""Coarse overview rasters for the game's map background (ADR 0019 §5.5).

An own simple render of an OSM extract with four layers only — water, forest, settlement
(residential/commercial/industrial/retail land use and buildings) and main roads (motorway to
secondary) — on a neutral land colour. No hillshade, no orthophotos. Output, laid out like the
CDN prefix `overview/1/`:

    <out>/index.json                     {"format": "omniabus-overview-index", "levels": {"6": {"6/x/y": {sha256, size}}, …}}
    <out>/<z>/<x>/<y>/<sha256>.webp      256 px Web-Mercator tiles

Features are drawn while the extract is streamed, straight into one supersampled mask per
layer and level, so memory depends on the covered extent, not on the number of features.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import osmium
from PIL import Image, ImageDraw

FORMAT = "omniabus-overview-index"
LEVELS = (6, 10)
TILE_PX = 256
SUPERSAMPLE = 2
# Per axis and level (supersampled). The masks hold 7 bytes per pixel for the whole level
# (3 layers + RGBA roads; composed one tile row at a time): 24 000² ≈ 4 GB, about Austria +
# Switzerland at z10 (Austria alone: 11 264 × 6 656).
MAX_LEVEL_PX = 24_000
WEBP_QUALITY = 80

LAND = (242, 239, 233)
COLOURS = {"forest": (200, 220, 181), "settlement": (221, 213, 206), "water": (170, 211, 223)}
ROAD_COLOURS = {"motorway": (232, 146, 162), "trunk": (249, 178, 156), "primary": (252, 214, 164),
                "secondary": (240, 236, 170)}
# Line widths in output pixels per level; 0 = not drawn at that level.
ROAD_WIDTH = {6: {"motorway": 1.0, "trunk": 0.8}, 10: {"motorway": 2.5, "trunk": 2.0, "primary": 1.6, "secondary": 1.2}}
RIVER_WIDTH = {6: 0.0, 10: 1.2}
WATER = {("natural", "water"), ("waterway", "riverbank"), ("landuse", "reservoir"), ("landuse", "basin")}
FOREST = {("landuse", "forest"), ("natural", "wood")}
SETTLEMENT = {("landuse", "residential"), ("landuse", "commercial"), ("landuse", "industrial"), ("landuse", "retail")}

Progress = Callable[[str], None]


class OverviewError(ValueError):
    pass


def _gx(lon: float, z: int) -> float:
    return (lon + 180.0) / 360.0 * (1 << z)


def _gy(lat: float, z: int) -> float:
    lat = max(-85.0511287, min(85.0511287, lat))
    return (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * (1 << z)


@dataclass
class _Level:
    z: int
    x0: int  # first tile column / row covered
    y0: int
    nx: int
    ny: int
    layers: dict[str, Image.Image]
    roads: Image.Image  # RGBA, drawn over the area layers

    @property
    def scale(self) -> float:
        return TILE_PX * SUPERSAMPLE

    def px(self, lon: float, lat: float) -> tuple[float, float]:
        return ((_gx(lon, self.z) - self.x0) * self.scale, (_gy(lat, self.z) - self.y0) * self.scale)


def _level(z: int, bbox: tuple[float, float, float, float]) -> _Level:
    w, s, e, n = bbox
    x0, x1 = int(_gx(w, z)), int(_gx(e, z))
    y0, y1 = int(_gy(n, z)), int(_gy(s, z))
    nx, ny = x1 - x0 + 1, y1 - y0 + 1
    size = (nx * TILE_PX * SUPERSAMPLE, ny * TILE_PX * SUPERSAMPLE)
    if max(size) > MAX_LEVEL_PX:
        raise OverviewError(f"z{z}: the extent needs {size[0]}x{size[1]} px, more than {MAX_LEVEL_PX}")
    return _Level(z, x0, y0, nx, ny, {k: Image.new("L", size, 0) for k in COLOURS},
                  Image.new("RGBA", size, (0, 0, 0, 0)))


def _area_class(tags) -> str | None:
    for k, v in tags:
        if (k, v) in WATER:
            return "water"
    for k, v in tags:
        if (k, v) in FOREST:
            return "forest"
    for k, v in tags:
        if (k, v) in SETTLEMENT or k == "building":
            return "settlement"
    return None


def _draw(pbf, lv: list[_Level], draws: dict, roads: list, rivers: list) -> int:
    """Stream one extract: areas straight into the masks, roads and rivers into the lists."""
    areas = 0
    keys = osmium.filter.KeyFilter("natural", "landuse", "waterway", "building", "highway")
    fp = osmium.FileProcessor(str(pbf), osmium.osm.NODE | osmium.osm.WAY | osmium.osm.RELATION | osmium.osm.AREA) \
        .with_areas(keys).with_filter(keys)
    for obj in fp:
        if obj.is_area():
            cls = _area_class(obj.tags)
            if cls is None:
                continue
            for outer in obj.outer_rings():
                ring = [(nd.lon, nd.lat) for nd in outer if nd.location.valid()]
                if len(ring) < 3:
                    continue
                inners = [[(nd.lon, nd.lat) for nd in inner if nd.location.valid()] for inner in obj.inner_rings(outer)]
                for l in lv:
                    if cls == "settlement" and l.z < 10 and "building" in obj.tags:
                        continue  # buildings are invisible at z6
                    d = draws[(l.z, cls)]
                    d.polygon([l.px(*p) for p in ring], fill=255)
                    for inner in inners:
                        if len(inner) >= 3:
                            d.polygon([l.px(*p) for p in inner], fill=0)
            areas += 1
        elif obj.is_way():
            hw = obj.tags.get("highway")
            if hw in ROAD_COLOURS or obj.tags.get("waterway") == "river":
                try:
                    line = [(nd.lon, nd.lat) for nd in obj.nodes if nd.location.valid()]
                except osmium.InvalidLocationError:
                    continue
                if len(line) >= 2:
                    (roads.append((hw, line)) if hw in ROAD_COLOURS else rivers.append(line))
    return areas


def render(pbf: str | os.PathLike | list, bbox: tuple[float, float, float, float], out_dir: str | os.PathLike,
           levels: tuple[int, ...] = LEVELS, progress: Progress | None = None) -> dict:
    """Render one extract or a list of extracts (e.g. neighbouring countries, drawn into the
    same rasters) within `bbox` (west, south, east, north) into `out_dir` (see the module
    docstring). Returns the overview index document."""
    say = progress or (lambda _m: None)
    w, s, e, n = bbox
    if not (-180 <= w < e <= 180 and -85.06 <= s < n <= 85.06):
        raise OverviewError(f"bad bbox {bbox}")
    lv = [_level(z, bbox) for z in levels]
    draws = {(l.z, k): ImageDraw.Draw(img) for l in lv for k, img in l.layers.items()}
    road_draws = {l.z: ImageDraw.Draw(l.roads) for l in lv}
    roads: list[tuple[str, list[tuple[float, float]]]] = []
    rivers: list[list[tuple[float, float]]] = []
    areas = 0
    for path in pbf if isinstance(pbf, list) else [pbf]:
        areas += _draw(path, lv, draws, roads, rivers)
    for l in lv:
        for line in rivers:
            if RIVER_WIDTH.get(l.z):
                draws[(l.z, "water")].line([l.px(*p) for p in line], fill=255,
                                           width=max(1, round(RIVER_WIDTH[l.z] * SUPERSAMPLE)))
        for cls in ("secondary", "primary", "trunk", "motorway"):  # bigger roads on top
            width = ROAD_WIDTH.get(l.z, {}).get(cls, 0)
            if not width:
                continue
            for hw, line in roads:
                if hw == cls:
                    road_draws[l.z].line([l.px(*p) for p in line], fill=ROAD_COLOURS[cls] + (255,),
                                         width=max(1, round(width * SUPERSAMPLE)), joint="curve")
    say(f"overview: {areas} areas, {len(roads)} roads, {len(rivers)} rivers")
    return _write(lv, Path(out_dir), say)


def _compose(l: _Level, ty: int) -> Image.Image:
    """Tile row `ty` of a level, composed and downsampled (a band, so memory stays bounded)."""
    band = (0, ty * TILE_PX * SUPERSAMPLE, l.roads.size[0], (ty + 1) * TILE_PX * SUPERSAMPLE)
    size = (band[2], band[3] - band[1])
    img = np.empty((size[1], size[0], 3), np.float32)
    img[:] = LAND
    for cls in ("forest", "settlement", "water"):
        a = np.asarray(l.layers[cls].crop(band), np.float32)[..., None] / 255.0
        img = img * (1 - a) + np.array(COLOURS[cls], np.float32) * a
    r = np.asarray(l.roads.crop(band), np.float32)
    a = r[..., 3:4] / 255.0
    img = img * (1 - a) + r[..., :3] * a
    out = Image.fromarray(np.clip(img + 0.5, 0, 255).astype(np.uint8), "RGB")
    return out.resize((size[0] // SUPERSAMPLE, size[1] // SUPERSAMPLE), Image.Resampling.BOX)


def _write(levels: list[_Level], out: Path, say: Progress) -> dict:
    index: dict = {"format": FORMAT, "levels": {}}
    for l in levels:
        tiles = {}
        for ty in range(l.ny):
            img = _compose(l, ty)
            for tx in range(l.nx):
                crop = img.crop((tx * TILE_PX, 0, (tx + 1) * TILE_PX, TILE_PX))
                buf = io.BytesIO()
                crop.save(buf, "WEBP", quality=WEBP_QUALITY, method=6)
                data = buf.getvalue()
                sha = hashlib.sha256(data).hexdigest()
                key = f"{l.z}/{l.x0 + tx}/{l.y0 + ty}"
                p = out / key / f"{sha}.webp"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)
                tiles[key] = {"sha256": sha, "size": len(data)}
        index["levels"][str(l.z)] = tiles
        say(f"overview z{l.z}: {len(tiles)} tiles")
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.json").write_bytes(json.dumps(index, sort_keys=True, separators=(",", ":")).encode())
    return index
