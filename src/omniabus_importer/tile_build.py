"""Build a region of OmniaBus world tiles (tile format 0.8, see omniabus/docs/formats/tile-v0.md).

Format 0.8 = 0.7 + the optional part water.bin (water.py; listed with its own "part_version").
Optional part objects.bin (objects.py, ADR 0014; "part_version" 1): generic placed objects —
traffic lights with their signal controllers (signals.py), traffic signs (signs.py), stop poles
and street furniture (furniture.py), all kept off the carriageways (roadside.py); every tile.json
also carries "region_keys" (styles.region_keys) for the game's regional styles.

Format 0.7 = ADR 0012 migration steps "zstd + manifest" and "global grid", shipped together:
- The region is a set of Web-Mercator tiles (z14 for the world; see grid.py). Each tile has
  its own true ENU frame (`enu-v1`) at its centre, ellipsoidal height 0; every height is
  ellipsoidal (DEM height + geoid undulation, ADR 0007), so y includes the Earth-curvature drop.
- Every decision (road network and heights, junctions, buildings, trees, lamps, stops) is
  taken ONCE for the whole region in one working frame. Each object then goes to exactly one
  tile (the tile whose geodetic bounds hold its reference point: triangle centroid, building
  footprint centroid, tree/lamp/stop position) and is moved into that tile's frame with the
  exact rigid transform through ECEF. So nothing is missing or duplicated at tile edges, and
  roads continue across them. Route polylines are split at the tile edge; both pieces hold the
  same split vertex.
- Each tile's heightfield (1025 x 1025 samples, centred on the tile origin, covering the tile
  plus at least one sample of overlap) is sampled from the DEM in the tile's own frame and
  shaped to the same road surfaces, so neighbours agree in the overlap up to quantisation.
- Every part is one zstd frame; `manifest.json` lists the tiles with sha256, size and
  decompressed size of every part, plus sources, attribution, lines and the spawn point.
- The output is deterministic: the same inputs give byte-identical files.

Roads are ribbons on a network-wide profile (see profile_solve.py), cut back at junctions, which
get their own polygons (see junctions.py) lying on one plane each; road ends tilt to meet that
plane. Building passages are ordinary roads. Bridges and tunnels (structures.py) decide the
heights of the ways on them; their decks, supports, tubes and portal holes go to the optional part
structures.bin. Railway and tram tracks, switches, level crossings and overhead lines go to the
optional part rail.bin (rail.py; on bridges and in tunnels the track follows the structures
profile). Terrain carving order per tile: roads, then water, then rail, then structures.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import random
import shutil
import tempfile
import struct
from collections.abc import Callable
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from urllib.parse import parse_qs, urlsplit, urlunsplit

import numpy as np
import osmium
import rasterio.errors
import shapely
import trimesh
import zstandard
from scipy.ndimage import distance_transform_edt
from shapely.geometry import LineString, Polygon, box

from . import __version__, heightfield, objects, parallel, rail
from . import structures
from .buildings import (BRIDGE_CLEARANCE, LEVEL_HEIGHT, PASSAGE_LINTEL, SHOP_BUILDING_TYPES, BuildingSpec, Passage,
                        PassageZone, building_mesh, building_opening, building_spec, colours,
                        facade_uv, is_passage, is_shop_poi, neighbour_passage_faces, passage_for_way, passage_wall_faces,
                        passage_zones, shopfront_faces, split_footprint)
from .elevation import ElevationModel, Geoid
from .furniture import collect as collect_furniture, is_stop_shelter, place_furniture
from .geo import EnuFrame, geodetic_to_ecef
from .grid import TileId, apply, godot_transform, tile_xy
from .junctions import (RoadLine, Surfaces, build_junctions, crossing_marking, is_vehicle_signal, offset_normals,
                        signal_direction, split_line)
from .lighting import bake as bake_light
from .nearest import NearestEdge
from .osm_routes import Route, routes_in_bbox
from . import route_pieces as route_pieces_mod
from .path_clip import clip_path, drivable_surface, overlap_area
from .profile_solve import apply_planes, fade_along, junction_specs, planar_cap
from .road_network import FLAT_MARGIN, GROUND_BELOW_ROAD, NetWay, RoadNetwork, carve
from .road_profile import DRAW_RANK, KERB_HEIGHT, MARKING_WIDTH, SIDEWALK_WIDTH, RoadProfile, path_width, road_profile
from .route_lanes import RoadEnds, in_lane, offsets_at
from .roadside import Carriageways, LineIndex, keep_off_carriageways
from .signals import place_signals
from .signs import place_signs
from .street_lights import MAST, Lamp, Walls, drop_near_mapped, is_lit, lamps_along, suspended_along
from .styles import DEFAULT as STYLE, pole_class, region_keys
from .surface import PART_VERSION as SURFACE_PART_VERSION, SURFACE_PALETTE, SURFACE_SPACING
from .surface import SurfacePaints, cell_centres, rasterize_surface, surface_paint
from .vegetation import (GROUND_PALETTE, Tree, clear_of, fill_wood, ground_class, rasterize_ground, tree_height,
                         tree_kind, tree_row)
from . import water as water_mod
from . import ground_mesh, ground_seams, ground_tile

FORMAT_VERSION = "0.9"
MIN_MESHER = 1  # game mesher version the tiles need
ROAD_LIFT = 0.10  # m, road surface above the terrain under it
GROUNDCOVER_SPACING = 4.0  # m between ground-cover samples
HEIGHTFIELD_SAMPLES = 1025  # per tile edge (ADR 0012)
ZSTD_LEVEL = 19
SURFACE_ITERATIONS = 3  # fixed-point steps to meet the ground along a frame's vertical
LAMP_RECORD = 13  # floats per lamp in lamps.bin
OWNER_TOLERANCE = 1e-3  # m, two route points this close are one
TRANSIT_MARGIN = 0.02  # degrees around the region in which transit relations are looked for
# build_tiles: decisions for a tile are taken over it plus this much around it (whole tile rings,
# at least one), in the frame of its z(z-FRAME_CELL_LEVELS) cell; see decision_plan.
DECISION_MARGIN = 1000.0  # m
PROFILE_SNAP = 0.5  # m, a route split point this close to a way's decided centre line takes its height
RAIL_SNAP = 3.0  # m, the same for a track of a rail way (parallel tracks lie beside the OSM line)
FRAME_CELL_LEVELS = 3  # z14 tiles -> z11 cells (8 x 8 tiles, ~13 km at Linz)
MIN_ZOOM, MAX_ZOOM = 12, 17  # base tiles are z14 (ADR 0012); others for tests and experiments
MAX_PART_RAW_SIZE = 512 * 1024 * 1024  # bytes; the game refuses bigger parts (contract tile-0.7)
MAX_SAMPLES = 4097  # heightfield samples per tile edge
MAX_TILES = 64  # default cap: every tile keeps ~10 MB of terrain in memory during the build
ATTRIBUTION_OSM = "Map data © OpenStreetMap contributors, ODbL 1.0 (https://www.openstreetmap.org/copyright)"

Progress = Callable[[str], None]


class RegionError(ValueError):
    """The region cannot be built from these inputs (bad configuration or data); the message
    says why. Other exceptions are internal errors."""


class DemCoverageError(RegionError):
    """The elevation model (or the geoid model) does not cover enough of a tile."""


@dataclass
class RegionConfig:
    region_id: str
    pbf: str
    dem: str
    tiles: list[TileId]
    # Geoid undulation: path to a raster of N (ellipsoidal = DEM height + N), or a constant (m).
    geoid: str | float = 0.0
    name: str = ""  # human-readable region name shown in the game's place search
    chunk_size: float = 256.0  # m, render mesh chunks (for culling)
    # Required fraction of each tile's heightfield with real DEM data (inside the raster, not
    # nodata). 1.0 = fail unless fully covered; lower values fill the rest with the nearest
    # valid height. A tile with no coverage at all is always rejected.
    min_dem_coverage: float = 1.0
    samples: int = HEIGHTFIELD_SAMPLES  # heightfield samples per tile edge (odd)
    # Worker processes for the per-tile passes (parallel.py; the output does not depend on it).
    jobs: int = field(default_factory=parallel.default_jobs)
    max_tiles: int = MAX_TILES
    dem_attribution: str = "Datenquelle: BEV – Bundesamt für Eich- und Vermessungswesen, ALS DTM Höhenraster 1m, CC BY 4.0"
    geoid_attribution: str = "Geoid: BEV – Bundesamt für Eich- und Vermessungswesen, GEOID_GRS80_Oesterreich, CC BY 4.0"
    # Region keys for the game's style choice (ADR 0014 §4, e.g. ["at", "at.ooe", "at.ooe.linz"]);
    # None = derived from the region centre (styles.region_keys).
    region_keys: list[str] | None = None
    # Sea: an ESRI shapefile of water polygons in WGS84 (osmdata.openstreetmap.de, ODbL); None = no sea.
    water_polygons: str | None = None
    # ADR 0018: the constrained ground part `ground.bin` (stage 3: on every tile by default).
    ground: bool = True
    # Only these tiles get it (empty = every tile; the stage-2 pilot used one).
    ground_tiles: list[TileId] = field(default_factory=list)
    # Debug only: on those tiles, draw the reference ground mesh instead of the road/sidewalk/kerb
    # meshes and sink the heightfield under it (ground_tile.PREVIEW_DROP), so today's game shows it.
    ground_preview: bool = False

    def __post_init__(self):
        if not 0.0 <= self.min_dem_coverage <= 1.0:  # also rejects NaN
            raise RegionError(f"min_dem_coverage must be within 0..1, got {self.min_dem_coverage}")
        if not self.tiles:
            raise RegionError("a region needs at least one tile")
        if len({t.z for t in self.tiles}) != 1:
            raise RegionError("all tiles of a region must have the same zoom level")
        if not MIN_ZOOM <= self.tiles[0].z <= MAX_ZOOM:
            raise RegionError(f"zoom must be within {MIN_ZOOM}..{MAX_ZOOM}, got {self.tiles[0].z}")
        if len(set(self.tiles)) > self.max_tiles:
            raise RegionError(f"the region has {len(set(self.tiles))} tiles, more than the limit of {self.max_tiles}")
        extent = (max(t.x for t in self.tiles) - min(t.x for t in self.tiles) + 1) * \
                 (max(t.y for t in self.tiles) - min(t.y for t in self.tiles) + 1)
        if extent > 4 * self.max_tiles:
            raise RegionError(f"the tiles span {extent} grid cells; a region must be compact (at most "
                              f"{4 * self.max_tiles} for max_tiles {self.max_tiles})")
        if not set(self.ground_tiles) <= set(self.tiles):
            raise RegionError("ground_tiles must be tiles of the region")
        if self.ground_tiles and not self.ground:
            raise RegionError("ground_tiles needs ground")
        if self.ground_preview and not self.ground:
            raise RegionError("ground_preview needs ground")
        if not 5 <= self.samples <= MAX_SAMPLES or self.samples % 2 == 0:
            raise RegionError(f"samples must be odd and within 5..{MAX_SAMPLES}, got {self.samples}")
        if self.jobs < 1:
            raise RegionError(f"jobs must be at least 1, got {self.jobs}")


def ground_set(cfg: RegionConfig) -> frozenset[TileId]:
    """The tiles that get `ground.bin`."""
    return frozenset(cfg.ground_tiles or cfg.tiles) if cfg.ground else frozenset()


class Terrain:
    """Regular height grid in the tile frame. Row 0 is the northern edge (Godot -z)."""

    def __init__(self, heights: np.ndarray, spacing: float, min_x: float, min_z: float):
        self.h = heights  # shape (depth, width), index [row(z), col(x)]
        self.spacing = spacing
        self.min_x = min_x
        self.min_z = min_z

    def sample(self, x, z) -> np.ndarray:
        fx = (np.asarray(x, float) - self.min_x) / self.spacing
        fz = (np.asarray(z, float) - self.min_z) / self.spacing
        c0 = np.clip(np.floor(fx).astype(int), 0, self.h.shape[1] - 2)
        r0 = np.clip(np.floor(fz).astype(int), 0, self.h.shape[0] - 2)
        tx = np.clip(fx - c0, 0, 1)
        tz = np.clip(fz - r0, 0, 1)
        h = self.h
        top = h[r0, c0] * (1 - tx) + h[r0, c0 + 1] * tx
        bot = h[r0 + 1, c0] * (1 - tx) + h[r0 + 1, c0 + 1] * tx
        return top * (1 - tz) + bot * tz



class Surface:
    """The ground as seen from one frame: the height y (true ENU up, Godot y) where the
    frame's vertical through (x, z) meets the DEM surface, with the geoid applied.
    Points outside the DEM take the clamped edge value; `heights` reports coverage."""

    def __init__(self, frame: EnuFrame, dem: ElevationModel, geoid: Geoid, guess: float):
        self.frame = frame
        self.dem = dem
        self.geoid = geoid
        self.guess = guess

    def heights(self, x, z) -> tuple[np.ndarray, np.ndarray]:
        """(y, covered) at the points (x, z) of the frame."""
        x = np.asarray(x, float)
        z = np.asarray(z, float)
        u = np.full(x.shape, self.guess)
        for _ in range(SURFACE_ITERATIONS):
            lon, lat, hg = self.frame.to_geodetic(np.stack([x, -z, u], axis=-1))
            lon, lat = lon.ravel(), lat.ravel()
            ground = (self.dem.sample(lon, lat) + self.geoid.undulation(lon, lat)).reshape(x.shape)
            u = u + (ground - hg)  # the frame's up is within a fraction of a degree of the local up
        lon, lat, _ = self.frame.to_geodetic(np.stack([x, -z, u], axis=-1))
        lon, lat = lon.ravel(), lat.ravel()
        covered = (self.dem.covered(lon, lat) & self.geoid.covered(lon, lat)).reshape(x.shape)
        return u, covered

    def sample(self, x, z) -> np.ndarray:
        return self.heights(x, z)[0]


@dataclass
class Centreline:
    p: np.ndarray  # (n, 2) x, z
    left: np.ndarray  # (n, 2) unit vectors to the left
    y: np.ndarray  # (n,) surface height
    dist: np.ndarray  # (n,) distance along the line
    bank: np.ndarray | None = None  # (n,) height change per metre to the left (None: level)

    def at_offset(self, o: float) -> np.ndarray:
        """Surface height `o` metres to the left of the centre line."""
        return self.y if self.bank is None else self.y + self.bank * o


def _centreline(points: np.ndarray, half_width: float, terrain: Terrain, lift: float,
                bridge_ends: tuple[np.ndarray, np.ndarray] | None = None) -> Centreline | None:
    """Densify a 2D polyline (x, z) to <= 2 m steps and compute a surface height per point.

    Roads are draped over the terrain (flat across: the highest of centre and edges, so the
    terrain never pokes through). Bridges (`bridge_ends` = the bridge's two end points) run
    straight between the terrain heights at their ends, because a bare-earth model has no decks.
    """
    dense = [points[0]]
    for a, b in zip(points[:-1], points[1:]):
        n = max(1, int(math.ceil(np.linalg.norm(b - a) / 2.0)))
        for k in range(1, n + 1):
            dense.append(a + (b - a) * k / n)
    p = np.array(dense)
    if len(p) < 2:
        return None
    tang = np.zeros_like(p)
    tang[1:-1] = p[2:] - p[:-2]
    tang[0] = p[1] - p[0]
    tang[-1] = p[-1] - p[-2]
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
    left = np.stack([tang[:, 1], -tang[:, 0]], axis=1)
    if bridge_ends is not None:
        a, b = bridge_ends
        ha = float(terrain.sample(a[0], a[1]))
        hb = float(terrain.sample(b[0], b[1]))
        ab = b - a
        t = np.clip(((p - a) @ ab) / max(float(ab @ ab), 1e-9), 0.0, 1.0)
        y = ha + (hb - ha) * t + lift
    else:
        l2 = p + left * half_width
        r2 = p - left * half_width
        y = np.maximum.reduce([terrain.sample(p[:, 0], p[:, 1]), terrain.sample(l2[:, 0], l2[:, 1]),
                               terrain.sample(r2[:, 0], r2[:, 1])]) + lift
    dist = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    return Centreline(p, left, y, dist)


def _centreline_from(p: np.ndarray, y: np.ndarray, bank: np.ndarray | None = None) -> Centreline | None:
    if len(p) < 2:
        return None
    tang = np.zeros_like(p)
    tang[1:-1] = p[2:] - p[:-2]
    tang[0] = p[1] - p[0]
    tang[-1] = p[-1] - p[-2]
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-9)
    left = np.stack([tang[:, 1], -tang[:, 0]], axis=1)
    dist = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    return Centreline(p, left, y, dist, bank)


BANK_CARVE_STRIPS = 4


def _banked_carve(c: Centreline, half: float) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Carve lines (points, heights, half width) for a road whose cross-section tilts (`c.bank`):
    lateral strips, each at the lower of its two edges, lowest first (`carve` keeps the first
    line at full weight), so the ground stays below the road without a deep trench beside it."""
    out = []
    w = 2 * half / BANK_CARVE_STRIPS
    for k in range(BANK_CARVE_STRIPS):
        o0, o1 = -half + k * w, -half + (k + 1) * w
        out.append((c.p + c.left * ((o0 + o1) / 2), np.minimum(c.at_offset(o0), c.at_offset(o1)), w / 2))
    return sorted(out, key=lambda line: float(np.mean(line[1])))


def _shaped_ground(surf, carve_lines, boxes: np.ndarray, p: np.ndarray) -> float:
    """Ground at point `p` (x, z) once the roads near it (`boxes`: `_lines_bbox` of the lines) are carved
    into the terrain."""
    patch = Terrain(np.full((3, 3), float(surf.sample(p[0], p[1]))), 1.0, float(p[0]) - 1.0, float(p[1]) - 1.0)
    reach = FLAT_MARGIN + 4.0 + 1.0  # m: the flat zone, the shoulder of `carve` and the patch
    near = ((boxes[:, :2] - reach <= p) & (boxes[:, 2:] + reach >= p)).all(axis=1)
    carve(patch, [carve_lines[k] for k in np.flatnonzero(near)], ROAD_LIFT)
    return float(patch.h[1, 1])


def _path_tunnel_level(w, p: np.ndarray, lowered, surf, carve_lines, boxes: np.ndarray) -> float | None:
    """Ground at the end `p` of a footway's tunnel beside a road that goes lower for its underpass (`lowered`:
    its points, `RoadNetwork.lowered`), as the roads shape it. None elsewhere: the terrain model's ground.
    Bridges keep that in any case: what passes over the road does not go lower with it."""
    if w.carries != structures.PATH or w.bridge or not w.tunnel or not lowered.distance(shapely.Point(p)) < MAX_HALF_WIDTH:
        return None
    return _shaped_ground(surf, carve_lines, boxes, p)


def _carve_with_banks(pts: np.ndarray, ys: np.ndarray, bank: np.ndarray, half: float):
    """Carve lines for a road line as (tilted, level): runs of the same bank sign separately
    (sharing their end points); tilted runs via `_banked_carve`, level runs as one line each.
    `carve` keeps the first line at full weight, so pass all tilted strips first."""
    key = np.sign(np.where(np.abs(bank) < 1e-9, 0.0, bank))
    out, level = [], []
    start = 0
    for k in range(1, len(pts) + 1):
        if k < len(pts) and key[k] == key[start]:
            continue
        sl = slice(start, min(k + 1, len(pts)))  # include the first point of the next run
        if key[start] == 0:
            level.append((pts[sl], ys[sl], half))
        else:
            c = _centreline_from(pts[sl], ys[sl], bank[sl])
            if c is not None:
                out += _banked_carve(c, half)
        start = k
    return out, level


def _strip(c: Centreline, o1: float, o2: float, dy: float = 0.0, mask: np.ndarray | None = None):
    """Horizontal band between lateral offsets o1 < o2 (left positive), facing up.

    `mask` (n-1 booleans) selects which segments to emit (for dashed lines).
    """
    a = np.column_stack([(c.p + c.left * o2)[:, 0], c.at_offset(o2) + dy, (c.p + c.left * o2)[:, 1]])  # left edge
    b = np.column_stack([(c.p + c.left * o1)[:, 0], c.at_offset(o1) + dy, (c.p + c.left * o1)[:, 1]])  # right edge
    n = len(c.p)
    verts = np.empty((2 * n, 3))
    verts[0::2] = a
    verts[1::2] = b
    faces = []
    for i in range(n - 1):
        if mask is not None and not mask[i]:
            continue
        i0, i1, i2, i3 = 2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3
        faces += [[i0, i1, i2], [i1, i3, i2]]  # counter-clockwise seen from above (+y)
    if not faces:
        return None
    return verts, np.array(faces)


def _wall(c: Centreline, offset: float, y0: float, y1: float, facing_left: bool,
          mask: np.ndarray | None = None):
    """Vertical band along the line at `offset`, from y+y0 to y+y1 (e.g. a kerb face)."""
    q = c.p + c.left * offset
    y = c.at_offset(offset)
    n = len(q)
    verts = np.empty((2 * n, 3))
    verts[0::2] = np.column_stack([q[:, 0], y + y1, q[:, 1]])
    verts[1::2] = np.column_stack([q[:, 0], y + y0, q[:, 1]])
    faces = []
    for i in range(n - 1):
        if mask is not None and not mask[i]:
            continue
        i0, i1, i2, i3 = 2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3
        faces += [[i0, i2, i1], [i1, i2, i3]] if facing_left else [[i0, i1, i2], [i1, i3, i2]]
    if not faces:
        return None
    return verts, np.array(faces)


def _dash_mask(c: Centreline, dash: float = 3.0, gap: float = 6.0) -> np.ndarray:
    """Segments that carry paint in a dash pattern."""
    mid = (c.dist[:-1] + c.dist[1:]) / 2
    return (mid % (dash + gap)) < dash


def _gap_mask(c: Centreline, gaps: list[tuple[float, float]]) -> np.ndarray:
    """Segments outside the `gaps` distance intervals (junctions, crossings)."""
    mid = (c.dist[:-1] + c.dist[1:]) / 2
    keep = np.ones(len(mid), bool)
    for a, b in gaps:
        keep &= (mid < a) | (mid > b)
    return keep


def _ribbon(points: np.ndarray, width: float, terrain: Terrain, lift: float,
            bridge_ends: tuple[np.ndarray, np.ndarray] | None = None):
    """Plain road band (kept for tests and simple callers)."""
    c = _centreline(points, width / 2, terrain, lift, bridge_ends)
    return _strip(c, -width / 2, width / 2) if c else None




class _MeshBucket:
    def __init__(self):
        self.parts: list[trimesh.Trimesh] = []

    def add(self, geom):
        if geom:
            self.parts.append(trimesh.Trimesh(*geom, process=False))


def groundcover_axis(lo: float, hi: float, spacing: float = GROUNDCOVER_SPACING) -> np.ndarray:
    """Sample positions lo, lo + spacing, ... with the last one clamped onto hi (so the raster
    reaches the tile edge even when the extent is not a multiple of the spacing)."""
    n = int(math.ceil(round((hi - lo) / spacing, 6))) + 1
    return np.minimum(lo + np.arange(n) * spacing, hi)


def _tube_faces_apart(bucket: _MeshBucket, elevated: set[int], tubes: list[structures.Tube]) -> None:
    """What reaches into a tube under thin ground becomes a part of its own among the `elevated` ones (not ground)."""
    tubes = [t for t in tubes if t.cover < structures.FILL_COVER]
    if not tubes:
        return
    for k, part in enumerate(list(bucket.parts)):
        if k in elevated:
            continue
        v, f = np.asarray(part.vertices, float), np.asarray(part.faces, np.int64)
        inside = structures.faces_in_thin_tubes(tubes, v, f)
        if inside.any():
            bucket.parts[k] = trimesh.Trimesh(v, f[~inside], process=False)
            elevated.add(len(bucket.parts))
            bucket.parts.append(trimesh.Trimesh(v, f[inside], process=False))


def _add_junction_caps(profiles, joins: set[int], carriageway: _MeshBucket, elevated: set | None = None) -> None:
    """A plane disc where ways simply continue into each other (closes the wedge gaps). Not on
    bridges; where all the ways are in a tube (tunnel, covered road) the disc is not ground: its
    part goes into `elevated` (the ground there is the cover over the tube)."""
    arms: dict[int, list] = {}
    info: dict[int, tuple[np.ndarray, float, float]] = {}
    in_tube: dict[int, bool] = {}
    for nw, prof, pts, ys in profiles:
        if nw.bridge:
            continue
        dist = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        for k, nid in enumerate(nw.nodes):
            if nid not in joins:
                continue
            p = nw.xz[k]
            in_tube[nid] = in_tube.get(nid, True) and (nw.tunnel or nw.covered)
            i = int(np.argmin(np.linalg.norm(pts - p, axis=1)))
            h = float(ys[i])
            centre, _, rad = info.get(nid, (p, h, 0.0))
            info[nid] = (p, h, max(rad, prof.width / 2))
            for sign in (-1, 1):  # both directions along the way from this node
                target = dist[i] + sign * 4.0
                if target < 0 or target > dist[-1]:
                    continue
                j = int(np.argmin(np.abs(dist - target)))
                d = pts[j] - p
                n = np.linalg.norm(d)
                if n > 0.5:
                    arms.setdefault(nid, []).append((d / n, (float(ys[j]) - h) / n))
    for nid, (p, h, rad) in info.items():
        v, f = planar_cap(p, h - 0.008, arms.get(nid, []), rad)
        if elevated is not None and in_tube.get(nid, False):
            elevated.add(len(carriageway.parts))
        carriageway.parts.append(trimesh.Trimesh(v, f, process=False))


def _add_road(prof: RoadProfile, c: Centreline, pieces: list[Centreline], mark_gaps, edge_gaps,
              carriageway: _MeshBucket, sidewalks: _MeshBucket, kerbs: _MeshBucket, markings: _MeshBucket) -> None:
    """Carriageway, sidewalks and kerbs on the `pieces` left between junctions; markings along
    the whole centre line `c` except in the gaps (edge lines have their own gaps)."""
    half = prof.width / 2
    for pc in pieces:
        carriageway.add(_strip(pc, -half, half))
        if prof.sidewalk_left:
            sidewalks.add(_strip(pc, half, half + SIDEWALK_WIDTH, KERB_HEIGHT))
            kerbs.add(_wall(pc, half, 0.0, KERB_HEIGHT, facing_left=False))
        if prof.sidewalk_right:
            sidewalks.add(_strip(pc, -half - SIDEWALK_WIDTH, -half, KERB_HEIGHT))
            kerbs.add(_wall(pc, -half, 0.0, KERB_HEIGHT, facing_left=True))
    for mk in prof.markings:
        edge = abs(mk.offset) > half - 0.5
        mask = _gap_mask(c, edge_gaps if edge else mark_gaps)
        if mk.dashed:
            mask &= _dash_mask(c)
        markings.add(_strip(c, mk.offset - MARKING_WIDTH / 2, mk.offset + MARKING_WIDTH / 2, 0.012, mask))


def _sub_centreline(line: RoadLine, d0: float, d1: float, bank=None) -> Centreline | None:
    """The part of `line` between d0 and d1; `bank(dist)` gives its bank (None: level)."""
    pieces = split_line(line, [(-1.0, d0), (d1, line.length + 1.0)])
    if not pieces:
        return None
    p = pieces[0]
    dd = p.d0 + np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p.pts, axis=0), axis=1))])
    return _centreline_from(p.pts, p.ys, bank(dd) if bank is not None else None)


def _add_junctions(layout, lines: list[RoadLine], carriageway: _MeshBucket, sidewalks: _MeshBucket,
                   kerbs: _MeshBucket, markings: _MeshBucket, bank=None, elevated: dict | None = None) -> None:
    """Junction surfaces, corner kerbs with their sidewalks, zebra crossings and stop lines.
    All paint inside a junction (zebras, priority lines, stop lines) is draped onto its surface,
    which blends the roads there. A junction whose arms are all on structures (ramps meeting in a
    tunnel or under a cover) is not ground: its surface, kerbs and sidewalks go into `elevated`."""
    surfaces = Surfaces(layout.junctions)
    on_structure = [bool(j.arms) and all(lines[a.line].bridge for a in j.arms) for j in layout.junctions]
    for j, mesh, up in zip(layout.junctions, surfaces.meshes, on_structure):
        if elevated is not None and mesh and up:
            elevated["roads"].add(len(carriageway.parts))
        carriageway.add(mesh)
    for j, up in zip(layout.junctions, on_structure):
        marks = (len(sidewalks.parts), len(kerbs.parts))
        for k, (pts, ys) in enumerate(j.kerbs):
            dist = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
            kb = j.kerb_banks[k] if k < len(j.kerb_banks) else None
            c = Centreline(pts, offset_normals(pts), ys, dist, kb)  # carriageway on the left
            sidewalks.add(_strip(c, -SIDEWALK_WIDTH, 0.0, KERB_HEIGHT))
            kerbs.add(_wall(c, 0.0, 0.0, KERB_HEIGHT, facing_left=True))
        if elevated is not None and up:
            elevated["sidewalks"].update(range(marks[0], len(sidewalks.parts)))
            elevated["kerbs"].update(range(marks[1], len(kerbs.parts)))
    for s in layout.zebras + layout.stop_lines:
        c = _sub_centreline(lines[s.line], s.d0, s.d1,
                            None if bank is None else (lambda dd, li=s.line: bank(li, dd)))
        if c is not None:
            markings.add(_strip(c, s.o1, s.o2, 0.012))
    for part in markings.parts:
        v = surfaces.drape(np.array(part.vertices), 0.012)
        if v is not None:
            part.vertices = v




def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _source(source_id: str, path: str, license_: str) -> dict:
    """Provenance of an input: file name + sha256 for local files; for remote or GDAL virtual
    paths (/vsicurl/..., URLs) only scheme, host and path — no user info, query or fragment
    (they may hold credentials) — as hashing would mean downloading the whole file."""
    if path.startswith("file://"):
        path = urlsplit(path).path
    if path.startswith("/vsi") and not any(path.startswith(p) for p in _NETWORK_VSI) and "://" not in path:
        # A local file inside a GDAL virtual file system (/vsigzip/, /vsizip/...): keep the
        # handler chain and the file name, not the absolute local path.
        handlers = [p for p in path.split("/") if p.startswith("vsi")]
        return {"id": source_id, "url": "/" + "/".join(handlers) + "/" + Path(path.split("?", 1)[0]).name,
                "license": license_}
    if path.startswith("/vsi") or "://" in path:
        return {"id": source_id, "url": _clean_location(path), "license": license_}
    try:
        digest = _sha256_file(path)
    except OSError as e:
        raise RegionError(f"cannot read {path}: {e}") from e
    return {"id": source_id, "file": Path(path).name, "sha256": digest, "license": license_}


_NETWORK_VSI = ("/vsicurl", "/vsis3", "/vsigs", "/vsiaz", "/vsiadls", "/vsioss", "/vsiswift", "/vsiwebhdfs",
                "/vsihdfs")


def _clean_location(path: str) -> str:
    """`path` with user info, query, fragment and ;params removed (also nested: /vsicurl?url=...)."""
    head, q, query = path.partition("?")
    if q and head.startswith("/vsi") and "://" not in head:
        # GDAL's option form /vsicurl?url=<encoded url>&...: keep only the (cleaned) url option.
        url = parse_qs(query).get("url", [""])[0]
        return head + ("?url=" + _clean_location(url) if url else "")
    prefix, sep, rest = path.partition("://")
    if not sep:
        return path.split("?", 1)[0].split("#", 1)[0].split(";", 1)[0]
    scheme = prefix.rsplit("/", 1)[-1]
    prefix = prefix[:len(prefix) - len(scheme)]
    try:
        u = urlsplit(f"{scheme}://{rest}")
        host, port = u.hostname or "", u.port
    except ValueError:  # malformed (e.g. a bad port): keep nothing but the scheme
        return f"{prefix}{scheme}://"
    netloc = f"[{host}]" if ":" in host else host
    if port is not None:
        netloc += f":{port}"
    return prefix + urlunsplit((u.scheme, netloc, u.path.split(";", 1)[0], "", ""))


def _osm_timestamp(pbf: str) -> str | None:
    """Data timestamp from the PBF header (replication timestamp), if the file has one."""
    header = osmium.io.Reader(pbf, osmium.osm.NOTHING).header()
    return header.get("osmosis_replication_timestamp") or header.get("timestamp") or None


def _empty_glb() -> bytes:
    """A valid GLB with an empty scene (trimesh refuses to export one)."""
    doc = json.dumps({"asset": {"version": "2.0", "generator": "omniabus-importer"}, "scene": 0,
                      "scenes": [{"nodes": []}]}, separators=(",", ":")).encode()
    doc += b" " * (-len(doc) % 4)
    return struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(doc)) + struct.pack("<I4s", len(doc), b"JSON") + doc


def _road_widths(tags) -> tuple[float | None, float | None]:
    """(carriageway width of a drivable road, width of a path) — one of them None."""
    prof = road_profile(tags)
    return (prof.width, None) if prof is not None else (None, path_width(tags))


def _lines_bbox(lines) -> np.ndarray:
    """(n, 4) min_x, min_z, max_x, max_z of (points, ys, half) lines, widened by their half width."""
    if not lines:
        return np.zeros((0, 4))
    return np.array([[p[:, 0].min() - h, p[:, 1].min() - h, p[:, 0].max() + h, p[:, 1].max() + h]
                     for p, _, h in lines])


@dataclass
class _Tile:
    """One output tile: frame, transforms from/to the working frame, heightfield."""

    id: TileId
    frame: EnuFrame
    from_w: np.ndarray  # 4x4: working frame -> tile frame (Godot coordinates)
    to_w: np.ndarray  # 4x4: tile frame -> working frame
    corners: np.ndarray  # (4, 2) x, z of the geodetic corners NW, NE, SE, SW
    bbox: np.ndarray  # (4,) min_x, max_x, min_z, max_z of the whole tile (edges included)
    spacing: float
    terrain: Terrain | None = None
    offset: float = 0.0
    step: float = 0.0
    covered_fraction: float = 1.0
    stats: dict = field(default_factory=dict)
    path_y: np.ndarray | None = None  # ground tiles: path vertex heights decided before the conform pass
    road_terrain: Terrain | None = None  # ground tiles: the (quantised) terrain before the conform pass
    # Ground tiles: the terrain as carved by the roads and under the decks (not by water, rail and
    # cuttings): what tells layer-0 road/sidewalk faces from those off the ground (not_ground).
    layer0_terrain: Terrain | None = None

    @property
    def half_extent(self) -> float:
        return float(self.terrain.h.shape[0] // 2 * self.spacing) if self.terrain is not None else 0.0

    def ground(self, pts_w: np.ndarray, lift: float = 0.0) -> np.ndarray:
        """Points (n, 3) of the working frame -> tile frame, standing on this tile's
        (quantised) terrain + `lift`."""
        p = apply(self.from_w, pts_w)
        p[:, 1] = self.terrain.sample(p[:, 0], p[:, 2]) + lift
        return p

    def on_road(self, pts_w: np.ndarray, lift: float = 0.0) -> np.ndarray:
        """As `ground`, on the terrain as carved under the roads: on a ground tile the one before
        the conform pass. For what stands on a road or sidewalk with a lift above that carve
        (route points, stops, lamps, signals): the conform pass sets the samples at the road
        edges to the surface height, so terrain + lift would float there; and a split point
        shared with a neighbour tile stays where it was."""
        p = apply(self.from_w, pts_w)
        p[:, 1] = self.road_height(p[:, 0], p[:, 2]) + lift
        return p

    def road_height(self, x, z) -> np.ndarray:
        """The terrain of `on_road` at tile-frame (x, z)."""
        return (self.terrain if self.road_terrain is None else self.road_terrain).sample(x, z)


class _Owners:
    """Which tile of the region owns a point (half-open geodetic bounds), from working-frame
    coordinates. -1 = outside the region."""

    def __init__(self, frame: EnuFrame, tiles: list[TileId]):
        self.frame = frame
        self.z = tiles[0].z
        xs = [t.x for t in tiles]
        ys = [t.y for t in tiles]
        self.x0, self.y0 = min(xs), min(ys)
        self.table = np.full((max(xs) - self.x0 + 1, max(ys) - self.y0 + 1), -1, np.int64)
        for i, t in enumerate(tiles):
            self.table[t.x - self.x0, t.y - self.y0] = i

    def __call__(self, pts_w) -> np.ndarray:
        p = np.asarray(pts_w, float).reshape(-1, 3)
        if len(p) == 0:
            return np.zeros(0, np.int64)
        lon, lat, _ = self.frame.godot_to_geodetic(p)
        tx, ty = tile_xy(lon, lat, self.z)
        i, j = tx - self.x0, ty - self.y0
        ok = (i >= 0) & (i < self.table.shape[0]) & (j >= 0) & (j < self.table.shape[1])
        out = np.full(len(p), -1, np.int64)
        out[ok] = self.table[i[ok], j[ok]]
        return out


def _bucket_arrays(bucket: _MeshBucket) -> tuple[np.ndarray, np.ndarray]:
    """All parts of a bucket as one vertex and one face array (parts keep their vertex order)."""
    if not bucket.parts:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    verts, faces, off = [], [], 0
    for p in bucket.parts:
        v = np.asarray(p.vertices, float)
        verts.append(v)
        faces.append(np.asarray(p.faces, np.int64) + off)
        off += len(v)
    return np.vstack(verts), np.vstack(faces)


def _select(verts: np.ndarray, faces: np.ndarray, sel: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Faces `sel` with only the vertices they use: (vertex indices into `verts`, new faces)."""
    f = faces[sel]
    used, inverse = np.unique(f.ravel(), return_inverse=True)
    return used, inverse.reshape(-1, 3), f


def _chunk(name: str, verts: np.ndarray, faces: np.ndarray, rgba, alpha: np.ndarray, size: float,
           out: dict[str, tuple[trimesh.Trimesh, np.ndarray]]) -> None:
    """Split a tile's mesh into square chunks (by triangle centre) so the game can cull and fade
    them; vertex colour alpha carries the baked street light."""
    if len(faces) == 0:
        return
    centres = verts[faces].mean(axis=1)
    keys = np.floor(centres[:, [0, 2]] / size).astype(int)
    for key in np.unique(keys, axis=0):
        used, f, _ = _select(verts, faces, np.all(keys == key, axis=1))
        centre = np.array([(key[0] + 0.5) * size, 0.0, (key[1] + 0.5) * size])
        sub = trimesh.Trimesh(verts[used] - centre, f, process=False)
        colours = np.tile(np.array(rgba, float), (len(used), 1))
        colours[:, 3] = alpha[used]
        sub.visual = trimesh.visual.ColorVisuals(sub, vertex_colors=np.round(colours * 255).astype(np.uint8))
        out[f"{name}_{key[0]}_{key[1]}"] = (sub, centre)


@dataclass
class _Building:
    owner: int
    centroid: np.ndarray  # (x, z), working frame
    footprint: np.ndarray  # (n, 2) x, z, working frame
    base: float  # y of the base in the working frame
    height: float
    levels: int
    parts: list  # (vertices (n, 3), faces, vertex rgba uint8 (n, 4), blind (n,) bool), working frame
    min_height: float = 0.0  # m above `base` where a raised building (skywalk, canopy) starts


def _passage(w, to_w, region_box, bus: bool):
    """The Passage of a tunnel=building_passage way, if it touches the region. Its floor is set
    per building (_passage_floor)."""
    pts = [(n.lon, n.lat) for n in w.nodes if n.location.valid()]
    if len(pts) < 2:
        return None
    x, z = to_w(*np.array(pts).T)
    xz = np.column_stack([x, z])
    if not LineString(xz).intersects(region_box):
        return None
    return passage_for_way(w.id, w.tags, xz, 0.0, bus)


PASSAGE_FLOOR_MARGIN = 1.5  # m around the footprint over which the ground counts for a passage floor


def _road_surfaces(lines: list[RoadLine], layout) -> structures.RoadSurfaces:
    """The carriageways as built: the ribbons between the junctions, and the junctions."""
    one = functools.cache(lambda j: Surfaces([layout.junctions[j]]))  # triangulated only where a deck asks
    return structures.RoadSurfaces(
        [(p.pts, p.ys, min(ln.prof.width / 2, MAX_HALF_WIDTH)) for li, ln in enumerate(lines)
         for p in split_line(ln, layout.cuts.get(li, []))],
        [j.polygon for j in layout.junctions], lambda j, xz: one(j).height_on(0, xz))


def _passage_floor(p, poly: Polygon, surf: Surface) -> float:
    """Highest ground along the parts of the passage inside (or at) the building; the whole way
    when it does not touch it."""
    part = p.line.intersection(poly.buffer(PASSAGE_FLOOR_MARGIN))
    pieces = [g for g in getattr(part, "geoms", [part]) if g.geom_type == "LineString" and not g.is_empty] or [p.line]
    best = -np.inf
    for line in pieces:
        n = max(2, int(line.length) + 1)
        pts = np.array([line.interpolate(d).coords[0] for d in np.linspace(0, line.length, n)])
        best = max(best, float(np.max(surf.sample(pts[:, 0], pts[:, 1]))))
    return best


# m: a stop shelter also tagged as a building is no house. Up to this size only its object
# (`bus_stop.shelter`, which the game draws at most 12 m x 4 m; none where roads leave it no room) is
# placed; a larger one is an open station roof.
STOP_SHELTER_SIZE = (14.0, 5.0)


def _fits_shelter(poly: Polygon) -> bool:
    c = np.asarray(poly.minimum_rotated_rectangle.exterior.coords)
    short, long_ = sorted((float(np.linalg.norm(c[1] - c[0])), float(np.linalg.norm(c[2] - c[1]))))
    return long_ <= STOP_SHELTER_SIZE[0] and short <= STOP_SHELTER_SIZE[1]


STRIP = 0.05  # m: narrower is rounding
WALL_GAP = 0.3  # m between a bus road's carriageway and a wall
MAX_CLIPPED = 0.5  # of a footprint: one that lies further in the carriageway is left as mapped
MIN_ROAD_WIDTH = 2.0  # m: a narrower point of a road surface is nothing to drive on
ROAD_BESIDE_WAY = 2.0  # m: so far beside the mapped way its carriageway may reach
MIN_WALL = 1.0  # m: a narrower leftover beside a cut is no part of a building
MIN_LEFTOVER = 4.0  # m2, likewise


def _opened(g, width: float, mitre_limit: float = 1.5):
    """`g` without what is narrower than `width`. The default limit keeps right-angled corners and
    cuts off sharp points, a high one keeps those wider than `width` at their foot."""
    core, whole = g.buffer(-width / 2, join_style="mitre"), g.buffer(-width / 2)
    if core.area < 0.9 * whole.area - 1.0:  # (GEOS now and then loses a part of a mitred one)
        core = whole
    out = core.buffer(width / 2, join_style="mitre", mitre_limit=mitre_limit)
    return shapely.union_all(_polygon_parts(out))  # (the union repairs a mitred ring that crosses itself)


def _drivable(surfaces: list[Polygon]):
    """Where a bus drives on these carriageways."""
    return _opened(shapely.union_all(surfaces), MIN_ROAD_WIDTH)


def _leftovers(poly: Polygon, hole) -> list[Polygon]:
    """What a cut of `hole` would leave standing of `poly` as slivers beside it (what is as thin
    without the cut, like a garden wall, is none)."""
    # (On a grid: GEOS may take nothing away where the two differ by the last digit only.)
    mapped = _polygon_parts(poly.difference(_opened(poly, MIN_WALL, 5.0), grid_size=1e-6))
    out = []
    for part in _polygon_parts(poly.difference(hole)):
        thin = part.difference(shapely.union_all([_opened(part, MIN_WALL, 5.0), *mapped]), grid_size=1e-6)
        # (Opened: a film along the edge of the cut, from rounding, would take the part off the building.)
        thin = [g for g in _polygon_parts(_opened(thin, STRIP, 5.0)) if g.area > 0.05]
        rest = _polygon_parts(part.difference(shapely.union_all(thin))) if thin else [part]
        out += thin + [g for g in rest if g.area < MIN_LEFTOVER]
    return out


def _clip_to_road(poly: Polygon, road) -> Polygon:
    """The footprint without what lies on `road` and without the slivers that leaves (the largest
    part of the rest)."""
    on_road = poly.intersection(road).area
    if on_road < 1e-6 or on_road > MAX_CLIPPED * poly.area:
        return poly
    left = max(_polygon_parts(poly.difference(shapely.union_all([road, *_leftovers(poly, road)]))),
               key=lambda p: p.area, default=None)
    return poly if left is None or left.area < MIN_LEFTOVER else left


def _bus_surface(lines: list[RoadLine], layout, bus_lines) -> list[Polygon]:
    """The carriageways of the lines `bus_lines`: ribbons, junctions, and the outside of the bend where
    two of them join without a junction."""
    half = {li: min(lines[li].prof.width / 2, MAX_HALF_WIDTH) for li in sorted(bus_lines)}
    out = [LineString(lines[li].pts).buffer(h, cap_style="flat") for li, h in half.items()]
    ends: dict[int, list[tuple[float, np.ndarray]]] = {}
    for li, h in half.items():
        for e in (0, -1):
            ends.setdefault(lines[li].nodes[e], []).append((h, lines[li].pts[e]))
    out += [shapely.Point(at[0][1]).buffer(min(h for h, _ in at))
            for n, at in sorted(ends.items()) if n in layout.joins and len(at) > 1]
    return out + [j.polygon for j in layout.junctions if any(a.line in bus_lines for a in j.arms)]


def _joined(ways: list[Passage]) -> list[Passage]:
    """Bus roads that continue each other as one: a way may end, or bend into the next, inside a building."""
    lines = [shapely.transform(p.line, lambda xz: np.round(xz, 6)) for p in ways]
    merged = shapely.line_merge(shapely.multilinestrings(lines)) if lines else None
    out = []
    for line in [] if merged is None else getattr(merged, "geoms", [merged]):
        own = [p for p, own_line in zip(ways, lines) if own_line.intersection(line).length > 1e-6]
        out.append(Passage(own[0].way_id, line, max(p.half_width for p in own), max(p.clearance for p in own), 0.0))
    return out


def _as_wide_as_the_road(roads: list[Passage], surfaces: list[Polygon]) -> list[Passage]:
    """The bus roads through a building with an opening that takes in their carriageway: it may lie a
    little beside the mapped way, and a strip of it beside the cut would take the building apart."""
    if not roads or not surfaces:
        return roads
    free = _drivable(surfaces)
    return [replace(p, beside=shapely.union_all(_polygon_parts(free.intersection(
        p.line.buffer(p.half_width + ROAD_BESIDE_WAY, cap_style="flat", join_style="mitre"))))) for p in roads]


def _out_of_the_way(spec: BuildingSpec, roads: list[Passage], surfaces: list[Polygon]) -> BuildingSpec | None:
    """A building on the ground out of the way of the bus roads that run through it (`roads`, cut
    later by building_mesh) or beside it (`surfaces`: their carriageways). None: it stands in the
    road with nothing left beside it."""
    poly = spec.footprint
    cuts = [found[1] for found in (building_opening(poly, p) for p in roads) if found is not None]
    hole = shapely.union_all(cuts)
    if cuts:
        gone = []
        for sliver in _leftovers(poly, hole):
            # One that holds the house together stays, like the wall between two passages side by side.
            # (Widened, also those gone before: where one was, a film of no width may be left.)
            gone.append(sliver.buffer(STRIP))
            apart = sorted(_polygon_parts(poly.difference(shapely.union_all(gone))), key=lambda p: -p.area)
            if all(p.difference(hole).area < MIN_LEFTOVER for p in apart[1:]):
                poly = max(_polygon_parts(poly.difference(sliver)), key=lambda p: p.area, default=poly)
            else:
                gone.pop()
        if poly.difference(hole).area < MIN_LEFTOVER:
            return None
    if surfaces:
        free = _drivable(surfaces)
        road = free.buffer(WALL_GAP, join_style="mitre")
        if cuts:  # the gap beside the cut itself is no wall to move, but the road goes on at its ends
            beyond = _opened(road.difference(hole.buffer(WALL_GAP, join_style="mitre")), 2 * WALL_GAP)
            # (Without strips of no width: where the carriageway is as wide as the cut, rounding leaves them along
            # its edges, and they would take the house apart.)
            road = shapely.union_all([_opened(free.difference(hole), STRIP), beyond])
        clipped = _clip_to_road(poly, road)
        if clipped is not poly and spec.gabled and clipped.minimum_rotated_rectangle.intersection(road).area > 0.05:
            spec = replace(spec, gabled=False)  # the pitched roof stands on that rectangle
        poly = clipped
    return spec if poly is spec.footprint else replace(spec, footprint=poly)


def _lifted(spec: BuildingSpec, base: float, roads: list[Passage], surfaces: list[Polygon]) -> BuildingSpec:
    """A raised building high enough above the bus roads (`roads`: with their floor) under it. One
    that is too low and only reaches onto a carriageway (`surfaces`) is moved back instead, also where
    that is all there is (the corner of a junction)."""
    need = max((p.floor + min(p.clearance, BRIDGE_CLEARANCE) for p in roads), default=base + BRIDGE_CLEARANCE) - base
    if need <= spec.min_height:
        return spec
    if not any(p.line.intersects(spec.footprint) for p in roads):
        back = _out_of_the_way(spec, [], surfaces)
        if back.footprint is not spec.footprint:
            return back
    return replace(spec, min_height=need, height=spec.height + need - spec.min_height)


def _buildings(cfg: RegionConfig, surf: Surface, to_w, region_box, owners: _Owners, roads=None,
               bus_ways: frozenset[int] = frozenset(), bus_ground: frozenset[int] = frozenset(),
               bus_surface: list[Polygon] = ()):
    """Extrude OSM building footprints (closed ways and multipolygon relations) in the working frame.

    Buildings with a shop or restaurant inside (or tagged as retail/commercial) get shop
    fronts on the ground floor of their road-facing walls (vertex alpha 0 on those faces).
    Ways with tunnel=building_passage (`bus_ways`: used by a bus route) are cut through the
    buildings they cross, as openings with side walls and a ceiling.

    Nothing stands in the way of a bus: the roads of bus routes on the ground (`bus_ground`) are cut
    through a building they cross whatever their tags (covered=yes, a pipe bridge mapped as a plain
    building), a low one is made high enough for that; a raised building over their carriageway
    (`bus_surface`: a default width, a rough outline) keeps a bus's height; a wall that reaches onto
    it is moved back to its edge. Slivers that leaves are dropped.
    """
    shop_points = []
    passages = []
    for o in osmium.FileProcessor(cfg.pbf, osmium.osm.NODE | osmium.osm.WAY).with_locations():
        if o.is_way() and (is_passage(o.tags) or o.id in bus_ground):
            p = _passage(o, to_w, region_box, o.id in bus_ways)
            if p is not None:
                passages.append(p)
            continue
        if not is_shop_poi(o.tags):
            continue
        if o.is_node() and o.location.valid():
            shop_points.append(to_w(o.location.lon, o.location.lat))
        elif o.is_way():
            n = [x for x in o.nodes if x.location.valid()]
            if n:
                shop_points.append(to_w(np.mean([x.lon for x in n]), np.mean([x.lat for x in n])))
    shop_tree = shapely.STRtree(shapely.points(np.array(shop_points, float).reshape(-1, 2))) if shop_points else None
    passage_tree = shapely.STRtree([p.line for p in passages]) if passages else None
    under = [p for p in passages if p.way_id in bus_ground]
    under_tree = shapely.STRtree([p.line.buffer(p.half_width, cap_style="flat") for p in under]) if under else None
    surface_tree = shapely.STRtree(bus_surface) if bus_surface else None
    out: list[_Building] = []
    polys: list[Polygon] = []
    n_shopfronts = 0

    relations, relation_outers = _building_relations(cfg.pbf)

    def xz(coords):
        x, z = to_w(*np.array(coords).T)
        return np.column_stack([x, z])

    def outlines():
        """(key, osm id, tags, polygon) of every building outline: closed ways, then multipolygon
        relations (one per outer ring). Key: ("w" | "r", id), unique across both."""
        inherited: dict[int, dict] = {}  # relation id: tags of its outer ways tagged as buildings
        for w in osmium.FileProcessor(cfg.pbf, osmium.osm.NODE | osmium.osm.WAY).with_locations():
            if not w.is_way() or "building" not in w.tags or not w.is_closed():
                continue
            if w.id in relation_outers:
                inherited.setdefault(relation_outers[w.id], {}).update(dict(w.tags))
                continue
            coords = [(n.lon, n.lat) for n in w.nodes if n.location.valid()]
            if len(coords) < 4:
                continue
            poly = Polygon(xz(coords))
            if not poly.is_valid:
                continue
            tags = w.tags
            if is_stop_shelter(tags):  # placed as an object
                if _fits_shelter(poly):
                    continue
                if building_spec(w.id, tags, poly) is not None:  # (not building=no, ruins, ...)
                    tags = {**dict(tags), "building": "roof"}
            yield ("w", w.id), w.id, tags, poly
        for rid, (rel_tags, rings) in relations.items():
            tags = {**inherited.get(rid, {}), **rel_tags}  # the relation's own tags win
            for outer, inners in rings:
                poly = Polygon(xz(outer), [xz(h) for h in inners])
                for part in ([poly] if poly.is_valid else _polygon_parts(poly.buffer(0))):
                    yield ("r", rid), rid, tags, part

    def footprints(cut_only: bool = False):
        """(key, osm id, tags, outline as mapped, x, z, polygon, owner, spec, base, passages through
        it) of every building that is built; `cut_only`: only those a passage runs through."""
        for key, oid, tags, mapped in outlines():
            poly = mapped
            if not region_box.contains(poly.centroid):
                continue
            through = [passages[i] for i in sorted(passage_tree.query(poly, predicate="intersects"))] \
                if passage_tree is not None else []
            spec = building_spec(oid, tags, poly)
            raised = spec is not None and spec.min_height > 0
            if raised:
                through = []  # the way runs below it
            if cut_only and not through:
                continue
            c = np.array([poly.centroid.x, poly.centroid.y])
            cy = float(surf.sample(c[0], c[1]))
            owner = int(owners(np.array([[c[0], cy, c[1]]]))[0])
            if owner < 0 or spec is None:
                continue
            roads = _joined([p for p in through if p.way_id in bus_ground])
            beside = [bus_surface[i] for i in sorted(surface_tree.query(poly, predicate="dwithin", distance=WALL_GAP))] \
                if surface_tree is not None else []
            roads = _as_wide_as_the_road(roads, beside)
            through = [p for p in through if p.way_id not in bus_ground] + roads
            if (roads or beside) and not raised:
                spec = _out_of_the_way(spec, roads, beside)
                if spec is None:
                    continue
                poly = spec.footprint
            x, z = np.asarray(poly.exterior.coords).T
            base = float(np.min(surf.sample(x, z)))
            if raised and under_tree is not None and any(poly.intersection(b).area > 0.05 for b in beside):
                below = [replace(under[i], floor=_passage_floor(under[i], poly, surf))
                         for i in sorted(under_tree.query(poly, predicate="intersects"))]
                spec = _lifted(spec, base, below, beside)
                poly = spec.footprint
                x, z = np.asarray(poly.exterior.coords).T
            through = [replace(p, floor=_passage_floor(p, poly, surf)) for p in through]
            need = max((p.floor + p.clearance + PASSAGE_LINTEL - base for p in through[len(through) - len(roads):]
                        if building_opening(poly, p) is not None), default=0.0)
            if need > spec.height:  # a low building: the passage would end up too low for a bus
                spec = replace(spec, height=need)
            yield key, oid, tags, mapped, x, z, poly, owner, spec, base, through

    # Passage zones first (a pass of their own): a neighbour the passage runs along needs its wall
    # split at the zone and kept blind there, whichever building comes first in the file.
    zones: list[tuple[tuple[str, int], PassageZone]] = []  # (building key, zone)
    if passages:
        for key, _, _, _, _, _, poly, _, spec, base, through in footprints(cut_only=True):
            zones += [(key, zone) for zone in passage_zones(poly, through, base + spec.height)]
    zone_tree = shapely.STRtree([zone.area for _, zone in zones]) if zones else None

    for key, oid, tags, mapped, x, z, poly, owner, spec, base, through in footprints():
        raised = spec.min_height > 0
        c = np.array([poly.centroid.x, poly.centroid.y])
        near = [zones[i][1] for i in sorted(zone_tree.query(poly, predicate="intersects"))
                if zones[i][0] != key] if zone_tree is not None and not raised else []
        if near:
            spec = replace(spec, footprint=split_footprint(spec.footprint, near))
        walls, roof = building_mesh(spec, base, through)
        # Flat shading: no shared vertices between faces, so exported normals are face normals
        # (the game's facade shader lays windows out along them).
        walls.unmerge_vertices()
        if roof is not None:
            roof.unmerge_vertices()
        wall_rgb, roof_rgb = colours(oid, spec.gabled)
        has_shop = not raised and (tags.get("building") in SHOP_BUILDING_TYPES or is_shop_poi(tags) or (
            shop_tree is not None and len(shop_tree.query(mapped, predicate="intersects")) > 0))
        parts = []
        for part in ([walls] if roof is None else [walls, roof]):
            # Per-vertex colour (flat roofs: top faces in roof colour). Alpha 0 marks shop-front
            # faces (vertices are unshared, so per face).
            is_roof = part is roof
            vc = np.tile([*(roof_rgb if is_roof else wall_rgb), 1.0], (len(part.vertices), 1))
            if not is_roof and roof is None:
                top = part.vertex_normals[:, 1] > 0.9
                vc[top, :3] = roof_rgb
            if has_shop and not is_roof:
                fronts = shopfront_faces(part, roads, poly.boundary if through else None)
                vc[part.faces[fronts].ravel(), 3] = 0.0
                n_shopfronts += int(fronts.any())
            # A slab thinner than a storey (an open roof) has no facade: no windows, plinth or cornice.
            blind = np.full(len(part.vertices), raised and spec.height - spec.min_height < LEVEL_HEIGHT)
            if through and not is_roof:
                blind[part.faces[passage_wall_faces(part, poly.boundary)].ravel()] = True
            if near:
                blind[part.faces[neighbour_passage_faces(part, near)].ravel()] = True
            parts.append((np.asarray(part.vertices, float), np.asarray(part.faces, np.int64),
                          (vc * 255).astype(np.uint8), blind))
        out.append(_Building(owner, c, np.column_stack([x, z]), base, spec.height, spec.levels, parts,
                             spec.min_height))
        if not raised:  # a skywalk or canopy is no wall on the ground (lamps, overhead lines, trees)
            polys.append(poly)
    return out, polys, n_shopfronts


def _polygon_parts(g) -> list[Polygon]:
    return [p for p in ([g] if g.geom_type == "Polygon" else getattr(g, "geoms", [])) if p.geom_type == "Polygon"]


def _building_relations(pbf: str) -> tuple[dict[int, tuple[dict, list]], dict[int, int]]:
    """Buildings mapped as multipolygon relations: {relation id: (tags, [(outer ring, [inner
    rings])])} with rings as lon/lat lists, and {outer way id: relation id} (a way tagged as a
    building itself is built by its relation instead, so it is not built twice; the relation
    takes the tags it lacks from it)."""
    keys = osmium.filter.KeyFilter("building")
    found: dict[int, tuple[dict, list]] = {}
    for a in osmium.FileProcessor(pbf).with_areas(keys).with_filter(osmium.filter.EntityFilter(osmium.osm.AREA)):
        if a.from_way() or "building" not in a.tags:
            continue
        rings = []
        for outer in a.outer_rings():
            coords = [(n.lon, n.lat) for n in outer if n.location.valid()]
            if len(coords) < 4:
                continue
            holes = [h for h in ([(n.lon, n.lat) for n in inner if n.location.valid()]
                                 for inner in a.inner_rings(outer)) if len(h) >= 4]
            rings.append((coords, holes))
        if rings:
            found[a.orig_id()] = (dict(a.tags), rings)
    outer_ways: dict[int, int] = {}
    if found:
        for r in osmium.FileProcessor(pbf, osmium.osm.RELATION):
            if r.id in found:
                outer_ways.update({m.ref: r.id for m in r.members if m.type == "w" and m.role in ("outer", "")})
    return found, outer_ways



def _building_chunks(buildings: list[_Building], tile: _Tile, size: float,
                     out: dict[str, tuple[trimesh.Trimesh, np.ndarray]]) -> int:
    """Owned buildings moved into the tile frame onto its terrain, chunked. Each chunk node is
    lifted to a reference height, so the facade data in UV (ground and eave height, see
    buildings.facade_uv) is relative to the node and stays inside the shader's range."""
    per_chunk: dict[tuple[int, int], list] = {}
    for b in buildings:
        foot = np.column_stack([b.footprint[:, 0], np.full(len(b.footprint), b.base), b.footprint[:, 1]])
        foot_t = apply(tile.from_w, foot)
        base_t = float(np.min(tile.terrain.sample(foot_t[:, 0], foot_t[:, 2])))
        anchor = apply(tile.from_w, np.array([[b.centroid[0], b.base, b.centroid[1]]]))[0]
        dy = base_t - anchor[1]
        parts = []
        for v, f, rgba, blind in b.parts:
            vt = apply(tile.from_w, v)
            vt[:, 1] += dy
            parts.append((vt, f, rgba, blind))
        key = (int(np.floor(anchor[0] / size)), int(np.floor(anchor[2] / size)))
        per_chunk.setdefault(key, []).append((base_t, b, parts))
    for (i, j), items in per_chunk.items():
        ref = float(np.floor(min(base for base, _, _ in items)))
        centre = np.array([(i + 0.5) * size, ref, (j + 0.5) * size])
        verts, faces, rgba, uv, off = [], [], [], [], 0
        for base_t, b, parts in items:
            for v, f, c, blind in parts:
                verts.append(v - centre)
                faces.append(f + off)
                rgba.append(c)
                uv.append(facade_uv(len(v), base_t + b.min_height - ref, b.levels, base_t + b.height - ref, blind))
                off += len(v)
        m = trimesh.Trimesh(np.vstack(verts), np.vstack(faces), process=False)
        m.visual = trimesh.visual.TextureVisuals(
            uv=np.vstack(uv), material=trimesh.visual.material.PBRMaterial(baseColorFactor=[1, 1, 1, 1]))
        m.visual.vertex_attributes["color"] = np.vstack(rgba)
        out[f"buildings_{i}_{j}"] = (m, centre)
    return sum(len(v) for v in per_chunk.values())


def _vegetation(cfg: RegionConfig, to_w, region_box, blocked):
    """Trees (single, rows, woods) and land-use polygons for the ground-cover classes."""
    trees = []
    ground: list[tuple[str, Polygon]] = []
    paints: list[tuple[str, int, Polygon]] = []  # hard-ground surface classes (surface.py)

    def to_poly(ring_lonlat):
        lo, la = np.array(ring_lonlat).T
        x, z = to_w(lo, la)
        return np.column_stack([x, z])

    # Areas (closed ways and multipolygons) for land use and woods.
    for a in osmium.FileProcessor(cfg.pbf).with_areas().with_filter(osmium.filter.EntityFilter(osmium.osm.AREA)):
        cls = ground_class(a.tags)
        paint = surface_paint(a.tags, a.from_way())
        if cls is None and paint is None:
            continue
        for outer in a.outer_rings():
            coords = [(n.lon, n.lat) for n in outer if n.location.valid()]
            if len(coords) < 4:
                continue
            holes = []
            for inner in a.inner_rings(outer):
                hc = [(n.lon, n.lat) for n in inner if n.location.valid()]
                if len(hc) >= 4:
                    holes.append(to_poly(hc))
            poly = Polygon(to_poly(coords), holes).buffer(0)
            if poly.is_empty or not poly.intersects(region_box):
                continue
            poly = poly.intersection(region_box)
            if paint:
                paints.append((paint[0], paint[1], poly))
            if cls is None:
                continue
            ground.append((cls, poly))
            if cls in ("forest", "wood"):
                trees += fill_wood(a.orig_id(), poly, a.tags, blocked)

    # Single trees and tree rows (mapped positions, moved off roads and out of buildings).
    mapped = []
    for obj in osmium.FileProcessor(cfg.pbf, osmium.osm.NODE | osmium.osm.WAY).with_locations():
        if obj.is_node() and obj.tags.get("natural") == "tree" and obj.location.valid():
            x, z = to_w(obj.location.lon, obj.location.lat)
            if region_box.contains(shapely.Point(float(x), float(z))):
                rng = random.Random(obj.id)
                kind = max(tree_kind(obj.tags), 0)
                mapped.append(Tree(float(x), float(z), tree_height(obj.tags, rng, kind), kind))
        elif obj.is_way() and obj.tags.get("natural") == "tree_row":
            coords = [(n.lon, n.lat) for n in obj.nodes if n.location.valid()]
            if len(coords) >= 2:
                line = to_poly(coords)
                mapped += [t for t in tree_row(obj.id, line, obj.tags)
                           if region_box.contains(shapely.Point(t.x, t.z))]
    return trees + clear_of(mapped, blocked), ground, paints


def _street_lights(cfg: RegionConfig, to_w, region_box, surf: Surface, profiles, lit_by_way, buildings,
                   carriageways: Carriageways | None = None):
    """Lamp records in the working frame: head x,y,z, heading, kind, anchor A x,y,z,is_pole,
    anchor B x,y,z,is_pole; plus each lamp's foot (x, ground y, z) it stands on.

    Mapped lamps (highway=street_lamp) are masts at their real position; lit roads get
    generated lamps: cable-suspended over the road where the regional style says so and
    house walls are close on both sides, masts on the right-hand edge otherwise. Masts stand at
    least KERB_CLEARANCE outside every carriageway (`carriageways`): a mast placed beside one road
    can land on another one at a junction, and mapped lamps are not always mapped precisely; a
    mast boxed in by roads is dropped.
    """
    style = STYLE.lighting
    mapped: list[Lamp] = []
    road_lines = [LineString(pts) for nw, _, pts, _ in profiles if not _structural(nw)]
    roads_union = shapely.union_all(road_lines) if road_lines else None
    road_edge = NearestEdge(roads_union) if roads_union is not None else None
    for n in osmium.FileProcessor(cfg.pbf, osmium.osm.NODE):
        if n.tags.get("highway") != "street_lamp" or not n.location.valid():
            continue
        x, z = to_w(n.location.lon, n.location.lat)
        p = shapely.Point(float(x), float(z))
        if not region_box.contains(p):
            continue
        heading = 0.0
        if roads_union is not None:
            q = road_edge.nearest(p)
            d = np.array([q.x - p.x, q.y - p.y])
            if np.linalg.norm(d) > 0.1:
                heading = float(np.arctan2(-d[0], -d[1]))  # arm towards the road
        mapped.append(Lamp(float(x), float(z), heading, style.mast_height))

    generated: list[Lamp] = []
    for nw, prof, pts, _ in profiles:
        if _structural(nw) or not lit_by_way.get(nw.way_id, False):
            continue
        half = prof.width / 2
        hanging = []
        if prof.highway in style.suspended_classes:
            hanging, _ = suspended_along(pts, half, buildings, style)
        masts = lamps_along(pts, half, prof.highway, prof.oneway)
        if hanging:
            hx = np.array([[l.x, l.z] for l in hanging])
            masts = [m for m in masts if np.min(np.hypot(hx[:, 0] - m.x, hx[:, 1] - m.z)) > style.suspended_spacing * 0.7]
        generated += hanging + masts
    lamps = [l for l in mapped + drop_near_mapped(generated, mapped) if region_box.contains(shapely.Point(l.x, l.z))]
    if carriageways is not None:
        kept = []
        for l in lamps:
            if l.kind == MAST:
                p = carriageways.clear((l.x, l.z))
                if p is None:
                    continue
                if roads_union is not None and np.hypot(p[0] - l.x, p[1] - l.z) > 1e-3:
                    # Moved off a road: point the arm at the nearest road again from the new spot.
                    q = road_edge.nearest(shapely.Point(float(p[0]), float(p[1])))
                    dv = np.array([q.x - p[0], q.y - p[1]])
                    if np.linalg.norm(dv) > 0.1:
                        l.heading = float(np.arctan2(-dv[0], -dv[1]))
                l.x, l.z = float(p[0]), float(p[1])
            kept.append(l)
        lamps = kept
    if not lamps:
        return np.zeros((0, LAMP_RECORD)), np.zeros((0, 3))
    grounds = surf.sample(np.array([l.x for l in lamps]), np.array([l.z for l in lamps])) + ROAD_LIFT
    records, feet = [], []
    for l, ground in zip(lamps, grounds.tolist()):
        if l.kind == MAST:
            arm = np.array([-np.sin(l.heading), -np.cos(l.heading)]) * 1.6
            head = (l.x + arm[0], ground + l.height - 0.15, l.z + arm[1])
            records.append([*head, l.heading, MAST, l.x, ground, l.z, 1.0, *head, 0.0])
        else:
            head = (l.x, ground + l.height, l.z)
            (ax, az, apole), (bx, bz, bpole) = l.anchors
            records.append([*head, l.heading, l.kind, ax, head[1] + 0.4, az, float(apole),
                            bx, head[1] + 0.4, bz, float(bpole)])
        feet.append([l.x, ground, l.z])
    return np.array(records, float), np.array(feet, float)


SURFACE_LIFT = {objects.GROUND: 0.0, objects.ROAD: ROAD_LIFT, objects.SIDEWALK: ROAD_LIFT + KERB_HEIGHT}


def _route_travel(routes: list[Route], to_w, stop_w) -> dict[int, np.ndarray]:
    """Direction (x, z) the line runs at each of its stops: the route segment nearest the stop."""
    out: dict[int, np.ndarray] = {}
    for r in routes:
        lo, la = np.array(r.points).T
        x, z = to_w(lo, la)
        pts = np.column_stack([x, z]).astype(float)
        if len(pts) < 2:
            continue
        a, ab = pts[:-1], np.diff(pts, axis=0)
        ll = np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12)
        for st in r.stops:
            if st.key in out or st.key not in stop_w:
                continue
            p = stop_w[st.key][1][[0, 2]]
            t = np.clip(np.einsum("ij,ij->i", p - a, ab) / ll, 0.0, 1.0)
            k = int(np.argmin(np.linalg.norm(a + ab * t[:, None] - p, axis=1)))
            out[st.key] = ab[k] / np.sqrt(ll[k])
    return out


def _placed_objects(cfg: RegionConfig, to_w, region_box, lines, layout, signals: set[int], road_meta, stop_w,
                    keys: list[str], routes: list[Route], carriageways: Carriageways, bus_roads: Carriageways,
                    building_xz: np.ndarray) -> tuple[list[objects.Placed], list[objects.Controller]]:
    """Traffic lights + controllers, signs, stops and street furniture (working frame, ADR 0014).
    `building_xz`: building centres (they tell a town sign from its end sign)."""
    osm = collect_furniture(cfg.pbf, to_w, region_box)
    index = LineIndex(lines)
    lights, controllers = place_signals(lines, layout, signals, osm.ped_signals, osm.signal_directions)
    signs = place_signs(lines, layout, [m["name"] for _, m in road_meta], osm.signs, index, building_xz,
                        osm.places)
    travel = _route_travel(routes, to_w, stop_w)
    route_stops = {sid: (name, p[[0, 2]], travel.get(sid)) for sid, (name, p, o) in stop_w.items() if o >= 0}
    furniture = place_furniture(lines, osm, route_stops, lambda tags: pole_class(keys, tags), index)
    # Poles placed beside one road can land on another (junction corners, parallel carriageways).
    placed = keep_off_carriageways(lights + signs + furniture, carriageways, bus_roads=bus_roads)
    for o in placed:  # the pole of a tile.json stop belongs to that stop's tile (contract objects)
        sid = o.params.get("stop")
        if sid is not None:
            o.tile = stop_w[sid.value][2]
    return placed, controllers


def _ground_objects(placed, controllers, tiles: list[_Tile], owners: _Owners, h_ref: float):
    """Working-frame positions of the objects' feet and of the controllers, standing on the
    (quantised) terrain of the tile under each point, and the tile that owns each (the tile of
    its owner point; -1 = outside the region, dropped)."""
    def ground(xz: np.ndarray, lift: np.ndarray, fallback: np.ndarray) -> np.ndarray:
        p = np.column_stack([xz[:, 0], np.full(len(xz), h_ref), xz[:, 1]])
        under = owners(p)
        under = np.where(under >= 0, under, fallback)
        out = p.copy()
        for ti in np.unique(under[under >= 0]):
            if tiles[ti].terrain is None:
                continue  # a tile this build does not write (and not next to one)
            sel = under == ti
            # Objects on a road or sidewalk (a lift) stand on the carved terrain + their lift, as
            # their surface was decided; on the ground, on the (conformed) terrain.
            q = tiles[ti].ground(p[sel])
            r = tiles[ti].on_road(p[sel])
            q[:, 1] = np.where(lift[sel] > 0, r[:, 1], q[:, 1]) + lift[sel]
            out[sel] = apply(tiles[ti].to_w, q)
        return out

    if placed:
        xz = np.array([[o.x, o.z] for o in placed], float)
        own = np.array([o.owner_point for o in placed], float)
        owner = owners(np.column_stack([own[:, 0], np.full(len(own), h_ref), own[:, 1]]))
        forced = np.array([o.tile if o.tile is not None else -2 for o in placed])
        owner = np.where(forced != -2, forced, owner)
        pos = ground(xz, np.array([SURFACE_LIFT[o.surface] for o in placed]), owner)
    else:
        owner, pos = np.zeros(0, np.int64), np.zeros((0, 3))
    if controllers:
        cxz = np.array([[c.x, c.z] for c in controllers], float)
        c_owner = owners(np.column_stack([cxz[:, 0], np.full(len(cxz), h_ref), cxz[:, 1]]))
        c_pos = ground(cxz, np.full(len(cxz), ROAD_LIFT), c_owner)
    else:
        c_owner, c_pos = np.zeros(0, np.int64), np.zeros((0, 3))
    return pos, owner, c_pos, c_owner


def _tile_objects(t: _Tile, ti: int, placed, pos_w, owner, controllers, c_pos_w, c_owner):
    """objects.bin of one tile (None if it has no objects), its record and controller count."""
    sel = np.nonzero(owner == ti)[0]
    csel = np.nonzero(c_owner == ti)[0]
    if not len(sel) and not len(csel):
        return None, 0, 0
    local = {int(g): k for k, g in enumerate(sel)}
    c_local = {int(g): f"c{k + 1}" for k, g in enumerate(csel)}
    pos = apply(t.from_w, pos_w[sel]) if len(sel) else np.zeros((0, 3))
    heads = _heading_in(t.from_w, np.array([placed[g].heading for g in sel], float)) if len(sel) else []
    records = []
    for k, g in enumerate(sel):
        o = placed[g]
        params = {}
        for key, v in o.params.items():
            if isinstance(v, objects.Link):
                if v.index not in local:
                    raise AssertionError(f"{o.cls}: link to an object of another tile")
                v = objects.Link(local[v.index])
            elif isinstance(v, objects.GroupRef):
                if v.controller not in c_local:
                    raise AssertionError(f"{o.cls}: signal group of a controller in another tile")
                v = f"{c_local[v.controller]}.{v.group}"
            params[key] = v
        records.append((o.cls, pos[k], float(heads[k]), o.scale, params))
    ctrl = []
    if len(csel):
        cp = apply(t.from_w, c_pos_w[csel])
        for k, g in enumerate(csel):
            c = controllers[g]
            gh = _heading_in(t.from_w, np.array([h for _, h in c.groups.values()], float))
            entry = {"id": c_local[int(g)], "kind": c.kind, "position": _r(cp[k].tolist(), 3),
                     "groups": {gid: {"kind": kind, "heading": round(float(h), 4)}
                                for (gid, (kind, _)), h in zip(c.groups.items(), gh)}}
            if c.programs:
                entry["programs"] = c.programs
            ctrl.append(entry)
    try:
        return objects.encode(records, ctrl), len(records), len(ctrl)
    except ValueError as e:  # beyond the game's limits: it would refuse the part
        raise RegionError(f"tile {t.id}: objects part: {e}") from e


class _SeaLevel:
    """Stands in for the DEM where the ground is orthometric height 0 (the sea surface)."""

    def sample(self, lon, lat) -> np.ndarray:
        return np.zeros(np.shape(np.atleast_1d(np.asarray(lon, float))))

    def covered(self, lon, lat) -> np.ndarray:
        return np.ones(np.shape(np.atleast_1d(np.asarray(lon, float))), bool)


def _water(cfg: RegionConfig, tile_ids: list[TileId], to_w, region_box, surf: Surface, sea: Surface) -> water_mod.Water:
    """Water areas, waterways and (with `cfg.water_polygons`) the sea of the region."""
    areas, lines = water_mod.read_osm(cfg.pbf, to_w, region_box)
    if cfg.water_polygons:
        bounds = [t.bounds() for t in tile_ids]
        bbox = (min(b[0] for b in bounds) - 0.01, min(b[1] for b in bounds) - 0.01,
                max(b[2] for b in bounds) + 0.01, max(b[3] for b in bounds) + 0.01)
        try:
            polys = water_mod.read_water_polygons(cfg.water_polygons, bbox)
        except (OSError, ValueError) as e:
            raise RegionError(f"cannot read the water polygons {cfg.water_polygons}: {e}") from e
        ring = lambda r: np.column_stack(to_w(*np.asarray(r.coords).T))  # noqa: E731
        # One union: the dataset splits the sea into records, their split lines are no coast.
        sea_w = shapely.union_all([Polygon(ring(p.exterior), [ring(h) for h in p.interiors]).buffer(0)
                                   for p in polys]) if polys else None
        if sea_w is not None:
            for piece in water_mod._polygons(sea_w.intersection(region_box)):
                if piece.area >= water_mod.MIN_AREA:
                    areas.append(water_mod.Area(water_mod.OSM_NONE, 0, water_mod.SEA, 0, piece))
    return water_mod.Water(areas, lines, surf.sample, sea.sample, region_box)


def _heading_in(m: np.ndarray, heading: np.ndarray) -> np.ndarray:
    """Headings (rad about +y; forward = (-sin, -cos) in x, z) moved into another frame."""
    d = np.column_stack([-np.sin(heading), np.zeros_like(heading), -np.cos(heading)]) @ m[:3, :3].T
    return np.arctan2(-d[:, 0], -d[:, 2])


def _profile_height(q: np.ndarray, ways: list[int], centre_profiles) -> float | None:
    """Height of the decided line (working frame) at the point q (x, z): the nearest of the
    candidate ways' lines (road centre-line profiles, else rail tracks: `centre_profiles` maps a
    way id to [(points, heights, snap distance)]), if one passes within its snap distance."""
    best = None
    for pts, ys, snap in (line for w in dict.fromkeys(ways) for line in centre_profiles.get(w, [])):
        if len(pts) < 2:
            continue
        a, ab = pts[:-1], np.diff(pts, axis=0)
        ll = np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12)
        t = np.clip(np.einsum("ij,ij->i", q - a, ab) / ll, 0.0, 1.0)
        d = np.linalg.norm(a + ab * t[:, None] - q, axis=1)
        k = int(np.argmin(d))
        if d[k] <= snap and (best is None or d[k] < best[0]):
            best = (float(d[k]), float(ys[k] + (ys[k + 1] - ys[k]) * t[k]))
    return None if best is None else best[1]


def _run_direction(pts: np.ndarray, run: np.ndarray, i: int, ahead: int = 5) -> np.ndarray:
    """Direction of travel at point i: towards the point `ahead` further on, never past the end of
    its run (pieces that continue each other); at a run's end, from the points before it."""
    same = np.nonzero(run == run[i])[0]
    j = min(i + ahead, int(same[-1]))
    return pts[j] - pts[i] if j > i else pts[i] - pts[max(i - ahead, int(same[0]))]


def _route_points(t: _Tile, piece, src: list[int], point_ways: list[int], centre_profiles, struct_ways, rail_ways,
                  to_w, surf: Surface, h_ref: float) -> np.ndarray:
    """Tile-frame points of one route piece on the road surface (on a bridge or in a tunnel at the
    way's decided level). Inner points go through the working frame like the roads. A split point
    on a tile edge is placed from its lon/lat along the ellipsoid normal of this tile, at the height
    of the decided road centre line there: the neighbour tile (also one built in another run)
    computes the same point. Off the road network it stands on this tile's road surface."""
    lo, la = np.array(piece.lonlat).T
    x, z = to_w(lo, la)
    pw = np.column_stack([x, surf.sample(x, z), z])
    p = t.on_road(pw, ROAD_LIFT)
    for m, i in enumerate(src):
        if i < len(point_ways) and point_ways[i] in struct_ways:
            q = pw[m]
            line = centre_profiles[point_ways[i]][:1]
            y = _profile_height(q[[0, 2]], [0], {0: line})  # a point put in lies between two samples
            if y is None:
                sp = line[0]
                y = float(sp[1][np.argmin(np.hypot(sp[0][:, 0] - q[0], sp[0][:, 1] - q[2]))])
            p[m] = apply(t.from_w, np.array([[q[0], y, q[2]]]))[0]
        elif i < len(point_ways) and point_ways[i] in rail_ways:
            y = _profile_height(pw[m, [0, 2]], point_ways[i:i + 2], centre_profiles)
            if y is not None:
                p[m] = apply(t.from_w, np.array([[pw[m, 0], y, pw[m, 2]]]))[0]
    for m in [k for k, edge in ((0, piece.edge_start), (len(p) - 1, piece.edge_end)) if edge]:
        i = src[m]
        y_w = _profile_height(pw[m, [0, 2]], point_ways[i:i + 2], centre_profiles)
        if y_w is not None:
            _, _, h = surf.frame.godot_to_geodetic(np.array([[pw[m, 0], y_w, pw[m, 2]]]))
            p[m] = t.frame.to_godot(lo[m], la[m], float(h[0]))
            continue
        h = h_ref
        for _ in range(SURFACE_ITERATIONS):
            q = t.frame.to_godot(lo[m], la[m], h)
            h += float(t.road_height(q[0], q[2])) + ROAD_LIFT - float(q[1])
        p[m] = t.frame.to_godot(lo[m], la[m], h)
    return p


def _part(out_dir: Path, tile: TileId, name: str, raw: bytes) -> dict:
    """Write one part as a single zstd frame; its manifest entry."""
    if len(raw) > MAX_PART_RAW_SIZE:
        raise RegionError(f"tile {tile} part {name} is {len(raw)} bytes, more than the {MAX_PART_RAW_SIZE} the game accepts")
    blob = zstandard.ZstdCompressor(level=ZSTD_LEVEL, write_content_size=True).compress(raw)
    d = out_dir / str(tile.z) / str(tile.x) / str(tile.y)
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.zst").write_bytes(blob)
    return {"file": f"{name}.zst", "sha256": hashlib.sha256(blob).hexdigest(), "size": len(blob), "raw_size": len(raw)}


def _r(v, nd: int = 3):
    """Round floats (and nested lists) for JSON."""
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_r(x, nd) for x in v]
    return round(float(v), nd)


def region_tiles_for_routes(routes: list[Route], zoom: int = 14, buffer: int = 1,
                            max_tiles: int | None = MAX_TILES) -> list[TileId]:
    """All tiles touched by the bounding box of the routes, plus `buffer` rings around them.
    Raises RegionError if that would be more than `max_tiles` (None = no limit)."""
    from .grid import tiles_covering
    b = (min(r.bounds()[0] for r in routes), min(r.bounds()[1] for r in routes),
         max(r.bounds()[2] for r in routes), max(r.bounds()[3] for r in routes))
    try:
        return tiles_covering(b, zoom, buffer, max_tiles)
    except ValueError as e:
        raise RegionError(str(e)) from e


def build_region(cfg: RegionConfig, routes: list[Route], out_dir: str, progress: Progress | None = None) -> dict:
    """Build every tile of the region into `out_dir` (`manifest.json` + `<z>/<x>/<y>/<part>.zst`).
    `routes` are the named lines: the manifest lists them (`lines`) and the spawn point is on the
    first of them. Every tile carries the pieces of every transit relation either way."""
    if not routes:
        raise RegionError("a region needs at least one route (for the spawn point)")
    return _build_dir(cfg, routes, out_dir, progress)


def build_tiles(cfg: RegionConfig, out_dir: str, progress: Progress | None = None) -> dict:
    """Build the tiles `cfg.tiles` without named lines (ADR 0019 §3 area builds, in chunks): the
    same directory as `build_region`, with no `lines` and the spawn point (if any) on the first
    transit relation with a stop in the tiles. A tile's route pieces and stops do not depend on
    which other tiles are built with it (route_pieces.py)."""
    plan = decision_plan(cfg.tiles)
    decided = sum(len(d) for d, _, _ in plan)
    limit = max(4 * cfg.max_tiles, max(len(d) for d, _, _ in plan))  # one cell is always allowed
    if decided > limit:
        raise RegionError(f"the tiles lie in {len(plan)} frame cells, which means deciding {decided} tiles "
                          f"(more than {limit}: 4 x max_tiles, at least one cell); build them in chunks "
                          f"along the z{plan[0][1].z} cells")
    return _build_dir(cfg, [], out_dir, progress, plan=plan)


def frame_cell(tile: TileId) -> TileId:
    """The cell whose frame a tile's decisions are taken in (FRAME_CELL_LEVELS coarser)."""
    k = min(FRAME_CELL_LEVELS, tile.z)
    return TileId(tile.z - k, tile.x >> k, tile.y >> k)


def margin_rings(z: int, lat: float) -> int:
    """Rings of margin tiles around the written ones: at least 1, enough for DECISION_MARGIN."""
    edge = 2 * math.pi * 6_378_137.0 * math.cos(math.radians(lat)) / (1 << z)
    return max(1, math.ceil(DECISION_MARGIN / edge))


def cell_tiles(cell: TileId, z: int, rings: int = 0) -> list[TileId]:
    """The zoom-`z` tiles of a frame cell, plus `rings` rings of tiles around the cell."""
    k = z - cell.z
    n = 1 << z
    x0, y0 = cell.x << k, cell.y << k
    return [TileId(z, x, y) for x in range(max(x0 - rings, 0), min(x0 + (1 << k) + rings, n))
            for y in range(max(y0 - rings, 0), min(y0 + (1 << k) + rings, n))]


def decision_plan(tiles: list[TileId]) -> list[tuple[list[TileId], TileId, frozenset[TileId]]]:
    """Group the tiles to write by frame cell: (tiles to decide, frame cell, tiles to write) per
    group. The tiles to decide are always the whole cell plus `margin_rings` rings around it, so
    every build of a tile takes its decisions from the same inputs in the same frame: its parts do
    not depend on which other tiles are built in the same call (ADR 0017 §6, docs/routes.md)."""
    groups: dict[TileId, list[TileId]] = {}
    for t in sorted(set(tiles)):
        groups.setdefault(frame_cell(t), []).append(t)
    return [(cell_tiles(cell, write[0].z, margin_rings(write[0].z, cell.centre()[1])), cell, frozenset(write))
            for cell, write in sorted(groups.items())]


def _build_dir(cfg: RegionConfig, routes: list[Route], out_dir: str, progress: Progress | None,
               plan: list[tuple[list[TileId], TileId, frozenset[TileId]]] | None = None) -> dict:
    say = progress or (lambda _m: None)
    out = Path(out_dir).resolve()  # also follows a symlink: the region replaces its target
    if not out.name:
        raise RegionError(f"{out_dir} cannot be a region directory")
    cwd = Path.cwd().resolve()
    if out == cwd or out in cwd.parents:
        raise RegionError(f"{out} contains the current directory; build the region from somewhere else")
    if out.exists() and not _is_region_dir(out):
        raise RegionError(f"{out} exists and is not a region directory; refusing to replace it")
    if not out.exists() and out.parent.is_dir():
        for d in sorted(out.parent.iterdir()):
            if d.name.startswith(f".{out.name}.partial-") and d.name.endswith(".old") and _is_region_dir(d):
                raise RegionError(f"an interrupted build left the previous region in {d}; move it back to {out} "
                                  "or delete it, then try again")
    tiles_ids = sorted(set(cfg.tiles))
    try:
        dem = ElevationModel(cfg.dem)
    except (OSError, rasterio.errors.RasterioError) as e:
        raise RegionError(f"cannot open the elevation model {cfg.dem}: {e}") from e
    try:
        geoid = Geoid(cfg.geoid)
    except (OSError, rasterio.errors.RasterioError, ValueError) as e:
        dem.close()
        raise RegionError(f"cannot use the geoid model {cfg.geoid}: {e}") from e
    except BaseException:
        dem.close()
        raise
    # Build next to the target and swap it in at the end, so a failed or smaller rebuild never
    # leaves a manifest that does not match the parts beside it.
    # A killed build leaves its hidden .<name>.partial-* work dir behind (never deleted
    # automatically: it may belong to a build that is still running).
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{out.name}.partial-", dir=out.parent))
    umask = os.umask(0)
    os.umask(umask)
    tmp.chmod(0o777 & ~umask)  # mkdtemp makes it 0700; the region gets normal directory permissions
    try:
        if plan is None:
            manifest, stats = _build(cfg, tiles_ids, routes, tmp, dem, geoid, say)
        else:
            manifest, stats = None, {}
            for decide, cell, write in plan:
                say(f"cell {cell}: {len(write)} tiles to write, {len(decide) - len(write)} margin tiles")
                gcfg = replace(cfg, tiles=decide, ground_tiles=[], max_tiles=max(cfg.max_tiles, len(decide)))
                m, st = _build(gcfg, decide, routes, tmp, dem, geoid, say, cell=cell, write=write)
                if manifest is None:
                    manifest = m
                else:
                    manifest["tiles"].update(m["tiles"])
                    if "spawn" not in manifest and "spawn" in m:
                        manifest["spawn"] = m["spawn"]
                for k, v in st.items():
                    stats[k] = max(stats.get(k, 0), v) if k == "dem_uncovered_fraction" else stats.get(k, 0) + v
            manifest["tiles"] = dict(sorted(manifest["tiles"].items()))
        (tmp / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        if out.exists():
            old = tmp.with_name(tmp.name + ".old")
            out.rename(old)
            try:
                tmp.rename(out)
            except BaseException:
                old.rename(out)  # roll back: the previous region stays in place
                raise
            try:
                shutil.rmtree(old)
            except OSError as e:
                say(f"warning: the new region is in place, but the old one could not be removed from {old}: {e}")
        else:
            tmp.rename(out)
        return stats
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        dem.close()
        geoid.close()


def _is_region_dir(path: Path) -> bool:
    """An empty directory, or one holding only an OmniaBus region (its manifest and zoom-level
    directories) — anything else in it would be lost when the region is replaced."""
    if not path.is_dir() or path.is_symlink():
        return False
    entries = list(path.iterdir())
    if not entries:
        return True
    if any(not (e.name == "manifest.json" or (e.name.isdigit() and e.is_dir())) for e in entries):
        return False
    try:
        return json.loads((path / "manifest.json").read_text(encoding="utf-8")).get("format") == "omniabus-tile-manifest"
    except (OSError, ValueError, AttributeError):
        return False


def _ground_or_water(surf: Surface, water: water_mod.Water):
    """Natural ground height, or the water surface where that is higher (rivers, lakes): what a
    bridge stands over when deciding piers, arches and clearances."""
    def sample(x, z):
        g = np.asarray(surf.sample(x, z), float)
        w = water.surface_at(np.column_stack([np.ravel(x), np.ravel(z)])).reshape(g.shape)
        return np.where(np.isfinite(w), np.maximum(g, w), g)
    return sample


def _clearance(extras: structures.OsmExtras, path_ways, surf: Surface, over) -> structures.Clearance:
    """What bridges must clear besides the road network (which adds its own roads): ground
    railways and paths at the natural ground height, waterways at their water surface (`over`:
    ground or water surface, see _ground_or_water)."""
    c = structures.Clearance()

    def add(xz, half, kind, layer, nodes=()):
        p = structures.densify(xz, 10.0)
        c.add(p, surf.sample(p[:, 0], p[:, 1]) + (structures.TRACK_HEIGHT if kind == "rail" else 0.0), half,
              structures.CLEARANCE[kind], layer, nodes, ramp=kind == "rail")

    for w in extras.rails:
        if not w.bridge and not w.tunnel:
            add(w.xz, w.half, "rail", w.layer, w.nodes)
    for w in extras.waterways:
        if not w.tunnel:
            kind = w.tags.get("waterway") if w.tags.get("waterway") in structures.CLEARANCE else "ditch"
            p = structures.densify(w.xz, 10.0)
            clear = structures.NAVIGABLE_CLEARANCE if structures.navigable(w.tags) else structures.CLEARANCE[kind]
            c.add(p, over(p[:, 0], p[:, 1]), w.half, clear, w.layer, w.nodes, water=True)
    for xz, pw, _, _ in path_ways:
        add(xz, pw / 2, "path", 0)
    return c


MAX_HALF_WIDTH = structures.MAX_TUBE_WIDTH / 2  # m, widest road the network and the structures take


def _structural(nw: NetWay) -> bool:
    """A way on a structure (bridge, tunnel, covered road): drawn at its decided level, not on the
    ground."""
    return nw.bridge or nw.tunnel or nw.covered


def _road_structure(nw: NetWay, prof: RoadProfile, pts: np.ndarray, ys: np.ndarray, tags: dict,
                    bus: bool = False) -> structures.StructureWay:
    """A drivable bridge/tunnel way with the network's profile, for the structures module."""
    return structures.StructureWay(nw.way_id, structures.ROAD, list(nw.nodes), np.asarray(pts, float), np.asarray(ys, float),
                           nw.half_width, nw.layer, tags, nw.bridge,
                           "covered" if nw.covered else "tunnel" if nw.tunnel else None,
                           (prof.sidewalk_left, prof.sidewalk_right), spans=bus)


def _crossings(profiles, ground_paths, rail_plan: rail.RailPlan, decks: list[structures.Deck]) -> list[structures.Crossing]:
    """The roads, tracks (their formation) and paths at the ground and the bridges, for the short tunnels they cross."""
    return [structures.Crossing(np.asarray(pts, float), np.asarray(ys, float), nw.half_width, f"road {nw.way_id}")
            for nw, _, pts, ys in profiles if not _structural(nw)] + \
        [structures.Crossing(p, y, half, structures.TRACK) for p, y, half in rail_plan.carve_lines() if len(p) > 1] + \
        [structures.Crossing(np.asarray(xz, float), None, pw / 2, "path") for xz, pw in ground_paths] + \
        [structures.Crossing(d.pts, d.y - np.maximum(d.carve_below(), d.depth), float(max(d.w_left.max(), d.w_right.max())),
                             structures.BRIDGE) for d in decks]


def _deck_in(t: _Tile, d: structures.Deck):
    """A deck in the tile frame for the carve pass: (points, top y, w_left, w_right, below)."""
    q = apply(t.from_w, np.column_stack([d.pts[:, 0], d.y, d.pts[:, 1]]))
    return q[:, [0, 2]], q[:, 1], d.w_left, d.w_right, d.carve_below()


def _structure_pieces(decks: list[structures.Deck], tubes: list[structures.Tube], holes: list[np.ndarray], owners: _Owners,
                      surf: Surface):
    """Decks and tubes cut at tile edges (working frame), holes with heights."""
    deck_pieces, tube_pieces, holes_w = [], [], []
    for d in decks:
        pts3 = np.column_stack([d.pts[:, 0], d.y, d.pts[:, 1]])
        attrs = np.column_stack([d.w_left, d.w_right, d.depth])
        deck_pieces += [(pc.owner, d, pc) for pc in structures.split_by_owner(pts3, attrs, owners)]
    for tb in tubes:
        pts3 = np.column_stack([tb.pts[:, 0], tb.y, tb.pts[:, 1]])
        tube_pieces += [(pc.owner, tb, pc) for pc in structures.split_by_owner(pts3, np.zeros((len(pts3), 1)), owners)]
    for h in holes:
        holes_w.append(np.column_stack([h[:, 0], surf.sample(h[:, 0], h[:, 1]), h[:, 1]]))
    return deck_pieces, tube_pieces, holes_w


def _near_lines(terrain: Terrain, lines, extra: float = 0.0, box=None) -> np.ndarray:
    """Cells within half width + `extra` of any of `lines` ((points, heights, half width), points
    <= a few metres apart); with `box` (x0, z0, x1, z1) only lines reaching into it are looked at."""
    h = terrain.h
    s = terrain.spacing
    out = np.zeros(h.shape, bool)
    for pts, _, half in lines:
        r = half + extra
        if box is not None and (pts[:, 0].max() + r < box[0] or pts[:, 0].min() - r > box[2] or
                                pts[:, 1].max() + r < box[1] or pts[:, 1].min() - r > box[3]):
            continue
        for x, z in pts:
            c0 = max(int(np.floor((x - r - terrain.min_x) / s)), 0)
            c1 = min(int(np.ceil((x + r - terrain.min_x) / s)), h.shape[1] - 1)
            r0 = max(int(np.floor((z - r - terrain.min_z) / s)), 0)
            r1 = min(int(np.ceil((z + r - terrain.min_z) / s)), h.shape[0] - 1)
            if c0 > c1 or r0 > r1:
                continue
            cc, rr = np.meshgrid(np.arange(c0, c1 + 1), np.arange(r0, r1 + 1))
            d = np.hypot(terrain.min_x + cc * s - x, terrain.min_z + rr * s - z)
            out[rr[d <= r], cc[d <= r]] = True
    return out


def _carve_cuttings(terrain: Terrain, lines, protect: np.ndarray, surfaces=(),
                    beds: np.ndarray | None = None) -> None:
    """Open tunnel ramps (structures.build_tubes cuttings) carved down to their floor, blending
    back to the ground across their shoulders. Across the shoulders every `protect`ed cell (roads
    with their flat margin, rails with their slopes, water) keeps its ground. In the ramp's own
    flat zone only cells another surface really covers keep theirs: a road or track within its
    half width (`surfaces`, the road and rail carve lines: a street crossing over an open stretch)
    or a water bed (`beds`), so neither the flat margin of a carriageway nor the blend slope of a
    track beside a ramp fills the ramp. The ramp's own way is never protected (tunnel ways are not
    carved by the road or rail pass)."""
    if not lines:
        return
    before = terrain.h.copy()
    carve(terrain, lines, ROAD_LIFT)
    core = _near_lines(terrain, lines, FLAT_MARGIN)
    covered = beds.copy() if beds is not None else np.zeros(core.shape, bool)
    if core.any() and surfaces:
        rows, cols = np.nonzero(core)
        box = (terrain.min_x + cols.min() * terrain.spacing, terrain.min_z + rows.min() * terrain.spacing,
               terrain.min_x + cols.max() * terrain.spacing, terrain.min_z + rows.max() * terrain.spacing)
        covered |= _near_lines(terrain, surfaces, 0.0, box)
    keep = protect & (~core | covered)
    terrain.h[keep] = before[keep]


def _structures_part(t: _Tile, ti: int, deck_pieces, tube_pieces, holes_w) -> tuple[bytes | None, dict]:
    """structures.bin of one tile (None if it has no structures) and its tile.json header."""
    decks, tunnels, holes = [], [], []
    for o, d, pc in deck_pieces:
        if o != ti:
            continue
        q = apply(t.from_w, pc.pts)
        flags = (structures.START_OPEN if pc.open_start or (pc.s[0] < 1e-6 and d.open_start) else 0) | \
                (structures.END_OPEN if pc.open_end or (pc.s[-1] > d.length - 1e-6 and d.open_end) else 0)
        sups, sup_stations = [], []
        for u in d.supports:
            if not (pc.s[0] <= u.station < pc.s[-1] or (u.station == pc.s[-1] and not pc.open_end)):
                continue
            sup_stations.append(u.station)
            c = apply(t.from_w, np.array([[u.x, u.y_top, u.z]]))[0]
            heading = float(_heading_in(t.from_w, np.array([u.heading]))[0])
            fp = structures._footprint(c[0], c[2], heading, u.length, u.width)
            g = float(np.min(t.terrain.sample(np.append(fp[:, 0], c[0]), np.append(fp[:, 1], c[2]))))
            bottom = min(g - 0.5, c[1] - 0.2)
            sups.append((u.kind, u.material, c[0], c[1], c[2], bottom, heading, u.length, u.width))
        pts = np.column_stack([q, np.clip(pc.attrs[:, 0:2], 0.1, 100.0), np.clip(pc.attrs[:, 2], 0.2, 30.0)])
        ranges = structures.split_points(len(pts))
        for k, (a, b) in enumerate(ranges):  # contract v0.3: at most MAX_ITEM_POINTS per deck
            fl = flags & ~(structures.START_OPEN | structures.END_OPEN)
            fl |= (flags & structures.START_OPEN) if k == 0 else structures.START_OPEN
            fl |= (flags & structures.END_OPEN) if k == len(ranges) - 1 else structures.END_OPEN
            sa, sb = pc.s[a], pc.s[b]
            own = [u for u, st in zip(sups, sup_stations) if sa <= st < sb or (k == len(ranges) - 1 and st == sb)]
            decks.append((d.structure, d.material, d.carries, fl, d.parapet_left, d.parapet_right, d.osm_type,
                          d.osm_id, 0.0, 0.0, d.super_height, pts[a:b + 1], own))
    for o, tb, pc in tube_pieces:
        if o != ti:
            continue
        q = apply(t.from_w, pc.pts)
        flags = tb.flags | (structures.START_OPEN if pc.open_start or not tb.portal_start else 0) | \
            (structures.END_OPEN if pc.open_end or not tb.portal_end else 0)
        lo_w, lo_h = (0.3, 0.3) if tb.carries == structures.WATER else (3.0, 2.5)
        ranges = structures.split_points(len(q))
        for k, (a, b) in enumerate(ranges):  # contract v0.3: at most MAX_ITEM_POINTS per tunnel
            fl = flags if len(ranges) == 1 else (
                (flags & ~(structures.START_OPEN | structures.END_OPEN))
                | ((flags & structures.START_OPEN) if k == 0 else structures.START_OPEN)
                | ((flags & structures.END_OPEN) if k == len(ranges) - 1 else structures.END_OPEN))
            tunnels.append((tb.shape, tb.carries, fl, structures.OSM_WAY, tb.osm_id,
                            float(np.clip(tb.width, lo_w, 60.0)), float(np.clip(tb.height, lo_h, 15.0)), q[a:b + 1]))
    g = t.half_extent
    for hw in holes_w:
        q = apply(t.from_w, hw)[:, [0, 2]]
        if q[:, 0].max() >= -g and q[:, 0].min() <= g and q[:, 1].max() >= -g and q[:, 1].min() <= g:
            holes.append(q)
    if not (decks or tunnels or holes):
        return None, {}
    return structures.pack(decks, tunnels, holes), {"encoding": structures.ENCODING, "decks": len(decks), "tunnels": len(tunnels),
                                            "holes": len(holes)}


def _part_faces(bucket: _MeshBucket, parts: set[int]) -> np.ndarray:
    """Per face of _bucket_arrays(bucket): does it belong to one of `parts`?"""
    return np.repeat([k in parts for k in range(len(bucket.parts))],
                     [len(p.faces) for p in bucket.parts]).astype(bool)


def _ground_inputs(cfg: RegionConfig, carriageway: _MeshBucket, sidewalks: _MeshBucket, elevated: dict,
                   paths, surface_paints: SurfacePaints, water_polys, rail_bed, holes) -> tuple:
    """The ground pilot's inputs (working frame), shared by every pilot tile (ground_tile)."""
    if not ground_set(cfg):
        return ()
    # The same arrays as the tile meshes (_bucket_arrays), with the faces of the bridge/tunnel parts.
    surfaces = {name: (*_bucket_arrays(bucket), _part_faces(bucket, elevated[name + "s"]))
                for name, bucket in (("road", carriageway), ("sidewalk", sidewalks))}
    # Grass paints count too: a park painted over a paved landuse is ground again.
    areas = [("ground" if c == 0 else SURFACE_PALETTE[c], p) for c, p in zip(surface_paints.classes, surface_paints.polys)]
    areas = [("rail", rail_bed)] * (rail_bed is not None) + [("water", p) for p in water_polys] + areas
    return surfaces, paths, areas, [np.asarray(h, float) for h in holes]  # (n, 3) rings with heights


def _conform_inputs(cfg: RegionConfig, carriageway: _MeshBucket, sidewalks: _MeshBucket, elevated: dict,
                    paths: _MeshBucket, path_lift: list[np.ndarray]) -> tuple:
    """What the conform pass of the ground tiles needs (working frame): the road and sidewalk
    arrays with their bridge/tunnel faces, and the paths with their lifts."""
    if not ground_set(cfg):
        return ()
    surfaces = {name: (*_bucket_arrays(bucket), _part_faces(bucket, elevated[name + "s"]))
                for name, bucket in (("road", carriageway), ("sidewalk", sidewalks))}
    return surfaces, (*_bucket_arrays(paths), np.concatenate(path_lift) if path_lift else np.zeros(0))


def _conform_ground(t: _Tile, quad_w: Polygon, dem_h: np.ndarray, road_carved: np.ndarray, inputs: tuple,
                    decks: list, open_sides=(False, False, False, False)) -> dict:
    """Ground tiles (docs/ground.md): the terrain beside the decided surfaces meets their edges
    instead of carrying the road carve. Samples a later carve changed (water, rail, structures)
    keep it. Sets `t.path_y`: the paths are draped once, onto the terrain conformed to the roads
    and sidewalks, and the terrain then meets the path edges too (draping again would lift them)."""
    surfaces, paths = inputs
    keep = t.terrain.h != road_carved
    surfaces = {name: (v, f, ~ground_tile.not_ground(t, v, f, el, quad_w, t.layer0_terrain))
                for name, (v, f, el) in surfaces.items()}
    carved = t.terrain.h.copy()
    no_paths = (np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros(0))
    ground_tile.conform(t.terrain, dem_h, keep, ground_tile.decided_soups(t, quad_w, surfaces, no_paths), open_sides)
    pv, _, lift = paths
    t.path_y = ground_tile.drape_paths(t.terrain, t.from_w, pv, lift)
    t.terrain.h = carved
    stats = ground_tile.conform(t.terrain, dem_h, keep, ground_tile.decided_soups(t, quad_w, surfaces, paths, t.path_y),
                                open_sides)
    structures.carve(t.terrain, decks)  # the banks never reach into a deck
    stats["kept_by_later_carves"] = int(keep.sum())
    return stats


def _build(cfg: RegionConfig, tile_ids: list[TileId], routes: list[Route], out: Path, dem: ElevationModel,
           geoid: Geoid, say: Progress, cell: TileId | None = None,
           write: frozenset[TileId] | None = None) -> tuple[dict, dict]:
    """Decide everything for `tile_ids` and write the tiles (all, or only `write`); returns the
    manifest and the stats. With `cell`, the working frame and the reference height come from that
    frame cell instead of the tiles, so they are the same in every build of a tile there."""
    sources = [_source("osm", cfg.pbf, "ODbL-1.0"), _source("dem", cfg.dem, "CC-BY-4.0")]
    sources[0]["timestamp"] = _osm_timestamp(cfg.pbf)
    attribution = [ATTRIBUTION_OSM, cfg.dem_attribution]
    if isinstance(cfg.geoid, str):
        sources.append(_source("geoid", cfg.geoid, "CC-BY-4.0"))
        attribution.append(cfg.geoid_attribution)
    else:
        sources.append({"id": "geoid", "constant": float(cfg.geoid)})
    if cfg.water_polygons:
        sources.append(_source("water-polygons", cfg.water_polygons, "ODbL-1.0"))

    grounded = ground_set(cfg)
    if write is None:
        need, edge_tiles = set(tile_ids), grounded
    else:
        # Terrain for the written tiles and their neighbours (objects and edges near them); ground
        # edges are shared only inside the frame cell: across a cell edge the two tiles are decided
        # in different builds, so they keep a skirt there (docs/routes.md).
        need = {TileId(t.z, t.x + dx, t.y + dy) for t in write for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                if 0 <= t.x + dx < (1 << t.z) and 0 <= t.y + dy < (1 << t.z)} & set(tile_ids)
        edge_tiles = frozenset(t for t in grounded if frame_cell(t) == cell)
    west = min(t.bounds()[0] for t in tile_ids)
    south = min(t.bounds()[1] for t in tile_ids)
    east = max(t.bounds()[2] for t in tile_ids)
    north = max(t.bounds()[3] for t in tile_ids)
    work = EnuFrame((west + east) / 2, (south + north) / 2, 0.0) if cell is None else cell.frame()
    owners = _Owners(work, tile_ids)

    # Reference ellipsoidal height: horizontal positions are projected at it, and it seeds the
    # search for the ground along each vertical.
    pw_, ps_, pe_, pn_ = (west, south, east, north) if cell is None else cell.bounds()
    probe_lon, probe_lat = np.meshgrid(np.linspace(pw_, pe_, 9), np.linspace(ps_, pn_, 9))
    probe_lon, probe_lat = probe_lon.ravel(), probe_lat.ravel()
    ok = dem.covered(probe_lon, probe_lat) & geoid.covered(probe_lon, probe_lat)
    if not ok.any():
        raise DemCoverageError("the elevation model (or the geoid model) has no data for the region")
    h_ref = float(np.round(np.median(dem.sample(probe_lon[ok], probe_lat[ok]) +
                                     geoid.undulation(probe_lon[ok], probe_lat[ok]))))
    surf = Surface(work, dem, geoid, h_ref)

    def to_w(lon, lat):
        p = work.to_godot(lon, lat, h_ref)
        return p[..., 0], p[..., 2]

    say(f"region: {len(tile_ids)} tiles, zoom {tile_ids[0].z}")
    half = cfg.samples // 2
    tiles: list[_Tile] = []
    extent = []
    for tid in tile_ids:
        f = tid.frame()
        corners = f.to_godot(*np.array(tid.corners()).T)[:, [0, 2]]
        # Edges of constant latitude bulge between the corners: sample them all.
        ring = np.array(tid.corners() + tid.corners()[:1])
        edge = np.vstack([np.linspace(ring[k], ring[k + 1], 33) for k in range(4)])
        exz = f.to_godot(edge[:, 0], edge[:, 1])[:, [0, 2]]
        bbox = np.array([exz[:, 0].min(), exz[:, 0].max(), exz[:, 1].min(), exz[:, 1].max()])
        e = float(np.abs(bbox).max())
        s = math.ceil(e / (half - 1) * 1e4) / 1e4  # covers the tile plus >= 1 sample on every side
        t = _Tile(tid, f, godot_transform(work, f), godot_transform(f, work), corners, bbox, s)
        tiles.append(t)
        g = half * s
        extent.append(apply(t.to_w, np.array([[-g, h_ref, -g], [g, h_ref, -g], [g, h_ref, g], [-g, h_ref, g]])))
    extent = np.vstack(extent)
    min_x, min_z = extent[:, 0].min() - 60.0, extent[:, 2].min() - 60.0
    max_x, max_z = extent[:, 0].max() + 60.0, extent[:, 2].max() + 60.0
    region_box = box(min_x, min_z, max_x, max_z)
    say("transit routes")
    # Every bus/trolleybus/tram relation with a node near the region; their pieces in the region's
    # tiles go into tile.json (ADR 0019 §4.8). The margin catches long segments crossing a tile.
    transit = routes_in_bbox(cfg.pbf, (west - TRANSIT_MARGIN, south - TRANSIT_MARGIN,
                                       east + TRANSIT_MARGIN, north + TRANSIT_MARGIN))
    say("water")
    water = _water(cfg, tile_ids, to_w, region_box, surf, Surface(work, _SeaLevel(), geoid, h_ref))
    cells = water_mod.cell_polygons(tile_ids, to_w)
    quads_w = [Polygon(apply(t.to_w, np.column_stack([t.corners[:, 0], np.full(4, h_ref), t.corners[:, 1]]))[:, [0, 2]])
               for t in tiles]

    say("roads")
    road_meta = []
    carriageway, sidewalks, kerbs, markings = _MeshBucket(), _MeshBucket(), _MeshBucket(), _MeshBucket()
    paths = _MeshBucket()  # draped onto each tile's own terrain when distributed
    path_lift: list[np.ndarray] = []
    drivable: list[tuple[NetWay, RoadProfile]] = []
    bus_ways = frozenset(w for r in [*routes, *transit] for w in r.way_ids)
    lit_by_way: dict[int, bool] = {}
    path_ways: list[tuple[np.ndarray, float, bool, bool]] = []
    path_structures: list[structures.RawWay] = []
    structure_tags: dict[int, dict] = {}
    daylight: set[int] = set()  # OSM nodes of ways at the surface: where a tunnel way meets one, it has a portal
    crossings: set[int] = set()
    unmarked: set[int] = set()
    signals: set[int] = set()
    signal_dirs: dict[int, str] = {}
    for w in osmium.FileProcessor(cfg.pbf, osmium.osm.NODE | osmium.osm.WAY).with_locations():
        if w.is_node():
            if is_vehicle_signal(w.tags):
                signals.add(w.id)
                if signal_direction(w.tags):
                    signal_dirs[w.id] = signal_direction(w.tags)
            else:
                marked = crossing_marking(w.tags)
                if marked is not None:  # unknown nodes defer to their crossing way
                    (crossings if marked else unmarked).add(w.id)
            continue
        if "highway" not in w.tags:
            continue
        tags = w.tags
        if structures.underground(tags):  # below the surface, not in a tube: nothing to draw
            continue
        if structures.tunnel_kind(tags) != "tunnel":
            daylight.update(n.ref for n in w.nodes)
        if crossing_marking(tags, way=True):
            crossings.update(n.ref for n in w.nodes)
        # Building passages are ordinary ground roads (no tube, no lamps; the opening in the
        # building is cut separately).
        if tags.get("area") == "yes":
            continue
        prof = road_profile(tags)
        pw = None if prof else path_width(tags)
        if prof is None and pw is None:
            continue
        nodes = [(n.ref, n.lon, n.lat) for n in w.nodes if n.location.valid()]
        if len(nodes) < 2:
            continue
        ids, lo, la = zip(*nodes)
        x, z = to_w(np.array(lo), np.array(la))
        xz = np.column_stack([x, z])
        if not LineString(xz).intersects(region_box):
            continue
        is_bridge = structures.is_bridge(tags)
        kind = None if is_bridge else structures.tunnel_kind(tags)
        is_tunnel = kind == "tunnel"
        layer = structures.layer_of(tags, 1 if is_bridge else (-1 if is_tunnel else 0))
        if prof is not None:
            # A bridge over a covered road clears its box and the soil the cover fill puts on it.
            clear = structures.road_clearance(tags)
            if kind == "covered":
                clear = max(clear, structures.TUBE_HEIGHT[structures.ROAD] + structures.FILL_COVER)
            # (half width capped: a broken width tag must not make km-sized holes or lifts)
            drivable.append((NetWay(w.id, list(ids), xz, min(prof.total_half_width, MAX_HALF_WIDTH), is_bridge,
                                    is_tunnel, layer,
                                    prof.rank, clear, covered=kind == "covered",
                                    room=structures.underpass_room(tags) if is_tunnel and (
                                        w.id in bus_ways or prof.rank >= DRAW_RANK["tertiary"]) else 0.0), prof))
            if is_bridge or kind in ("tunnel", "covered"):
                structure_tags[w.id] = dict(tags)
            lit_by_way[w.id] = is_lit(tags) and tags.get("tunnel") not in ("building_passage", "passage")
            road_meta.append((LineString(xz), {"osm_id": w.id, "highway": prof.highway, "name": tags.get("name", ""),
                                               "width": round(prof.width, 2), "lanes": prof.lanes,
                                               "oneway": prof.oneway, "bridge": is_bridge}))
        elif is_bridge or is_tunnel:
            path_structures.append(structures.RawWay(w.id, list(ids), xz, dict(tags), structures.PATH, pw / 2, layer, is_bridge,
                                             "tunnel" if is_tunnel else None, tags.get("footway") == "sidewalk"))
        else:
            path_ways.append((xz, pw, tags.get("footway") == "sidewalk", False))

    # A short covered=yes stretch (under a building, a skywalk) is an ordinary ground road.
    short = structures.short_covered([(nw.way_id, nw.nodes, nw.xz, structure_tags[nw.way_id])
                                      for nw, _ in drivable if nw.covered])
    for nw, _ in drivable:
        if nw.way_id in short:
            nw.covered = False
            nw.clearance = structures.road_clearance(structure_tags.pop(nw.way_id))
    say("bridges and tunnels: rail, waterways, outlines")
    extras = structures.scan_osm(cfg.pbf, to_w, region_box)
    over = _ground_or_water(surf, water)
    clearance = _clearance(extras, path_ways, surf, over)
    say("road network: profiles")
    # The junction layout depends only on the plan view: lay it out once without heights to
    # know where each junction plane reaches, solve the profiles, then lay it out for real.
    flat = [RoadLine(nw.nodes, nw.xz, nw.xz, np.zeros(len(nw.xz)), prof, _structural(nw))
            for nw, prof in drivable]
    specs = junction_specs(build_junctions(flat, crossings - unmarked, signals, signal_dirs))
    net = RoadNetwork([nw for nw, _ in drivable], surf, ROAD_LIFT, clearance, specs,
                      structures.rail_bridges(extras.rails))
    if net.dips:
        short = [f"{w} {m:.1f} m" for w, (_, m) in net.dips.items() if m > 0.1]
        say(f"{sum(d > 0 for d, _ in net.dips.values())} underpasses lowered for their clear height" +
            (f"; warning, still missing (too near a junction): {', '.join(short[:8])}" + (" ..." if len(short) > 8 else "") if short else ""))
    drivable = [(nw, prof) for nw, prof in drivable if nw.way_id not in net.dropped]
    road_meta = [(ls, meta) for ls, meta in road_meta if meta["osm_id"] not in net.dropped]
    profile_by_way = {nw.way_id: prof for nw, prof in drivable}
    profiles = [(nw, prof, *net.profile(nw)) for nw, prof in drivable]
    lines = [RoadLine(nw.nodes, nw.xz, pts, ys, prof, _structural(nw), nw.tunnel or nw.covered)
             for nw, prof, pts, ys in profiles]
    layout = build_junctions(lines, crossings - unmarked, signals, signal_dirs)
    bank_ends, shift_ends = apply_planes(layout, lines, net.planes)
    # Road ends that junctions crowding together kept off their plane are moved onto it.
    for li, ends in shift_ends.items():
        ln = lines[li]
        ln.ys = ln.ys + fade_along(ln.dist, ln.length, ends, layout.cuts.get(li, []))
        profiles[li] = (*profiles[li][:2], ln.pts, ln.ys)
    dev = np.abs(net.deviation[~np.isnan(net.deviation)])
    if len(dev):
        say(f"road profiles: {len(net.deviation)} support points, {len(net.deviation) - len(dev)} on structures or "
            f"near terrain walls; the others moved from the terrain by p99 {np.percentile(dev, 99):.2f} m, "
            f"max {dev.max():.2f} m")

    def bank(li: int, dist: np.ndarray) -> np.ndarray | None:
        ends = bank_ends.get(li)
        return None if not ends else fade_along(dist, lines[li].length, ends, layout.cuts.get(li, []))

    # Tilted road ends first (lateral strips, lowest first): `carve` keeps the first line at
    # full weight, so no level road beside them can hold the ground above their low edge.
    tilted, level = [], []
    for li, ln in enumerate(lines):
        if ln.bridge:
            continue
        b = bank(li, ln.dist)
        if b is None:
            level.append((ln.pts, ln.ys, profiles[li][0].half_width))
        else:
            t, lv = _carve_with_banks(ln.pts, ln.ys, b, profiles[li][0].half_width)
            tilted += t
            level += lv
    carve_lines = tilted + level + layout.carve_lines()
    say("bridges and tunnels: profiles, decks, supports, tubes")
    on_path = {True: ROAD_LIFT - 0.02 + KERB_HEIGHT, False: ROAD_LIFT - 0.02}
    # Rail bridges/tunnels start at the height of the approaching track (rail.py decides it).
    road_refs = [rail.RoadRef(nw.way_id, pts, ys, prof.width / 2, nw.bridge, prof.total_half_width,
                              nw.tunnel or nw.covered)
                 for nw, prof, pts, ys in profiles]
    ground_paths = [(xz, pw) for xz, pw, _, is_bridge in path_ways if not is_bridge]
    rail_data = rail.read(cfg.pbf, to_w, region_box, _road_widths)
    rail_beds = rail.BedIndex(road_refs, ground_paths, rail_data.squares, ways=rail_data.ways)
    own_rails = structures.own_rail_structures(extras.rails, [(nw.xz, nw.half_width) for nw, _ in drivable
                                                              if _structural(nw)])
    own_ids = {w.osm_id for w in own_rails}
    # Tracks at the surface (also beyond the region box), and trams riding in a road tunnel (at
    # the road's level).
    daylight |= extras.daylight
    daylight.update(n for w in extras.rails if not w.tunnel or w.osm_id not in own_ids for n in w.nodes)
    lowered = shapely.MultiPoint(np.array(net.lowered).reshape(-1, 2))
    road_boxes = _lines_bbox(carve_lines)

    def end_level(w, p):
        if w.carries == structures.RAIL:
            return rail.approach_level(rail_beds, w.tags, p, surf.sample)
        g = _path_tunnel_level(w, p, lowered, surf, carve_lines, road_boxes)
        return None if g is None else g + on_path[w.raised]
    other = structures.standalone(path_structures + own_rails + [w for w in extras.waterways if w.tunnel],
                          surf.sample, lambda w: structures.TRACK_HEIGHT if w.carries == structures.RAIL else
                          (on_path[w.raised] if w.carries == structures.PATH else 0.0), clearance,
                          end_level, daylight,
                          {n for w in extras.rails if not (w.bridge or w.tunnel) for n in (w.nodes[0], w.nodes[-1])})
    struct_ways = [_road_structure(nw, prof, pts, ys, structure_tags[nw.way_id], nw.way_id in bus_ways)
                   for nw, prof, pts, ys in profiles if _structural(nw)] + other
    decks = structures.build_decks(struct_ways, extras.outlines, clearance, over, extras.piers,
                                   _road_surfaces(lines, layout))
    stacked = structures.stacking_conflicts(decks)
    if stacked:
        say(f"warning: {len(stacked)} crossing decks leave less than the clear height under them (grade limits): " +
            ", ".join(f"{c.upper} over {c.lower} {c.gap:.1f}/{c.need:.1f} m" for c in stacked[:8]) +
            (" ..." if len(stacked) > 8 else ""))
    elevated = {"roads": set(), "sidewalks": set(), "kerbs": set()}  # bucket parts on bridges / in tunnels (not ground)
    for li, ln in enumerate(lines):
        c = _centreline_from(ln.pts, ln.ys, bank(li, ln.dist))
        if c is None:
            continue
        marks = (len(carriageway.parts), len(sidewalks.parts), len(kerbs.parts))
        pieces = []
        for p in split_line(ln, layout.cuts.get(li, [])):
            dd = p.d0 + np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p.pts, axis=0), axis=1))])
            pieces.append(_centreline_from(p.pts, p.ys, bank(li, dd)))
        _add_road(ln.prof, c, [p for p in pieces if p is not None], layout.mark_gaps.get(li, []),
                  layout.edge_gaps.get(li, []), carriageway, sidewalks, kerbs, markings)
        if ln.bridge:  # bridges and tunnels
            elevated["roads"].update(range(marks[0], len(carriageway.parts)))
            elevated["sidewalks"].update(range(marks[1], len(sidewalks.parts)))
            elevated["kerbs"].update(range(marks[2], len(kerbs.parts)))
    say(f"junctions: {len(layout.junctions)} polygons, {len(net.planes)} on planes, {len(layout.zebras)} zebra "
        f"stripes, {len(layout.stop_lines)} stop lines")
    _add_junctions(layout, lines, carriageway, sidewalks, kerbs, markings, bank, elevated)
    _add_junction_caps(profiles, layout.joins, carriageway, elevated["roads"])
    # Paths never lie on the carriageway: cut them where they cross a road or a junction.
    on_road = drivable_surface([(LineString(nw.xz), prof.width) for nw, prof in drivable
                                if not _structural(nw)], [j.polygon for j in layout.junctions])
    before = overlap_area(ground_paths, on_road)
    clipped_ways = [(piece, pw, raised) for xz, pw, raised, _ in path_ways for piece in clip_path(xz, on_road)]
    after = overlap_area([(xz, pw) for xz, pw, _ in clipped_ways], on_road)
    say(f"paths: cut at carriageways, {before:.0f} m2 -> {after:.0f} m2 of path ribbon on drivable surface")
    for xz, pw, raised in clipped_ways:
        # Separately mapped sidewalks are raised like a kerb; other paths sit on the ground.
        lift = ROAD_LIFT - 0.02 + (KERB_HEIGHT if raised else 0.0)
        c = _centreline(xz, pw / 2, surf, ROAD_LIFT - 0.02)
        if c is None:
            continue
        g = _strip(c, -pw / 2, pw / 2, KERB_HEIGHT if raised else 0.0)
        paths.add(g)
        path_lift.append(np.full(len(g[0]), lift))
    for sw in other:
        # Paths on bridges and in tunnels keep their decided level (the kerb lift is in it).
        if sw.carries == structures.PATH:
            c = _centreline_from(sw.pts, sw.y)
            if c is not None:
                n = len(sidewalks.parts)
                sidewalks.add(_strip(c, -sw.half, sw.half))
                elevated["sidewalks"].update(range(n, len(sidewalks.parts)))

    say("rail: tracks")
    rail_plan = rail.build_tracks(rail_data, surf.sample, road_refs,
                                  _bucket_arrays(carriageway), ground_paths, structures.structure_profiles(other),
                                  structures.deck_surface(decks))
    rail_lines = rail_plan.carve_lines()
    # The tubes after the tracks: a short tunnel passes under those, too, and never through them.
    spacing = max((t.spacing for t in tiles), default=1.6)
    tubes, holes, cuttings = structures.build_tubes(struct_ways, surf.sample, spacing,
                                                    _crossings(profiles, ground_paths, rail_plan, decks), say)
    holes += structures.inner_road_holes(tubes, [(pts, ys, nw.half_width) for nw, _, pts, ys in profiles
                                                 if not _structural(nw)], spacing)
    say(f"structures: {len(decks)} decks, {sum(len(d.supports) for d in decks)} supports, {len(tubes)} tubes, "
        f"{len(holes)} portal holes")
    for name, bucket in (("roads", carriageway), ("sidewalks", sidewalks), ("kerbs", kerbs)):
        _tube_faces_apart(bucket, elevated[name], tubes)
    # Footways near the tracks keep their ground (they are draped on it, not carved).
    rail_zone = rail_plan.footprint(margin=8.0)
    rail_keep = [(xz, pw / 2) for xz, pw in ground_paths
                 if rail_zone is not None and LineString(xz).intersects(rail_zone)]
    keep_box = _lines_bbox([(xz, None, hw) for xz, hw in rail_keep])
    say(f"rail: {len(rail_plan.pieces)} track pieces, {len(rail_plan.switches)} switches, "
        f"{len(rail_plan.crossings)} level crossings")

    say("terrain: sampling the elevation model per tile")
    carve_box = _lines_bbox(carve_lines)
    # Rail beds blend out over up to MAX_BLEND (more than `reach` below): search wider for them.
    rail_box = _lines_bbox([(p, y, hw + rail.MAX_BLEND + 1.0) for p, y, hw in rail_lines])
    cutting_box = _lines_bbox(cuttings)
    # Cover fill over the tubes (dense centrelines; reach = walls + one sample + margin).
    fill_tubes = []
    for tb in tubes:
        if tb.carries != structures.WATER:
            p = structures.densify(tb.pts, structures.DECK_STEP)
            fill_tubes.append((p, np.interp(structures.arclength(p), structures.arclength(tb.pts), tb.y),
                               tb.width / 2, tb.height, tb.portal_start, tb.portal_end, tb.cover))
    fill_lines = [(p, y, half + structures.TUBE_SHELL + 4.0 + structures.SPAN_REACH) for p, y, half, *_ in fill_tubes]
    fill_box = _lines_bbox(fill_lines)
    deck_lines = [(d.pts, d.y, float(max(d.w_left.max(), d.w_right.max()))) for d in decks]
    deck_box = _lines_bbox(deck_lines)
    reach = 2.0 + 4.0 + 1.0  # FLAT_MARGIN + shoulder + a sample
    axis = (np.arange(cfg.samples) - half)
    conform_inputs = _conform_inputs(cfg, carriageway, sidewalks, elevated, paths, path_lift)

    def tile_terrain(ti: int) -> tuple[list[str], dict]:
        """The terrain of tile `ti` (carves, ground conform, quantised): its progress notes and the
        tile fields it sets (a forked worker sends them back to the parent; see parallel.py)."""
        t = tiles[ti]
        notes: list[str] = []
        s = t.spacing
        gx, gz = np.meshgrid(axis * s, axis * s)
        tsurf = Surface(t.frame, dem, geoid, h_ref)
        heights, covered = tsurf.heights(gx, gz)
        t.covered_fraction = float(covered.mean())
        if write is not None and t.id not in write and t.covered_fraction < 1.0:
            # A margin tile (never written): whatever the DEM has, the rest at the reference height.
            if covered.any():
                _, (ri, ci) = distance_transform_edt(~covered, return_indices=True)
                heights = heights[ri, ci]
            else:
                heights = np.full(heights.shape, h_ref)
        elif not covered.any() or t.covered_fraction < cfg.min_dem_coverage:
            raise DemCoverageError(
                f"tile {t.id}: elevation (or geoid) model has no data for part of the tile (it covers only "
                f"{t.covered_fraction * 100:.1f}% of it; the rest lies outside the raster or is nodata). Use a "
                f"larger DEM or lower min_dem_coverage to fill the gap with the nearest valid height")
        if t.covered_fraction < 1.0:
            # Documented fallback: copy the height of the nearest covered grid sample.
            _, (ri, ci) = distance_transform_edt(~covered, return_indices=True)
            heights = heights[ri, ci]
            notes.append(f"warning: {(1 - t.covered_fraction) * 100:.1f}% of tile {t.id} lies outside the elevation model "
                f"(or on nodata); filled with the nearest valid height")
        t.terrain = Terrain(heights, s, -half * s, -half * s)
        g = half * s + reach
        corners_w = apply(t.to_w, np.array([[-g, h_ref, -g], [g, h_ref, -g], [g, h_ref, g], [-g, h_ref, g]]))
        lo, hi = corners_w[:, [0, 2]].min(axis=0), corners_w[:, [0, 2]].max(axis=0)

        def near(bb):
            return np.nonzero((bb[:, 0] <= hi[0]) & (bb[:, 2] >= lo[0]) & (bb[:, 1] <= hi[1]) & (bb[:, 3] >= lo[1]))[0] \
                if len(bb) else []

        def moved(ls):
            res = []
            for p, ys, hw in ls:
                q = apply(t.from_w, np.column_stack([p[:, 0], ys, p[:, 1]]))
                res.append((q[:, [0, 2]], q[:, 1], hw))
            return res

        dem_h = t.terrain.h.copy() if t.id in grounded else None
        if dem_h is not None:
            t.layer0_terrain = Terrain(dem_h.copy(), s, t.terrain.min_x, t.terrain.min_z)
        road_weight = carve(t.terrain, moved([carve_lines[k] for k in near(carve_box)]), ROAD_LIFT,
                            nearest=t.layer0_terrain)
        before_water = t.terrain.h.copy()
        if dem_h is not None:
            # Roads + the decks carve (a deck end at its abutment is no ground), not the water,
            # rail and cutting carves (a road over a culvert stays ground). Each road over its own
            # ground: the lowest road in reach would put a steep one LAYER0 above the terrain.
            structures.carve(t.layer0_terrain, [_deck_in(t, decks[k]) for k in near(deck_box)])
            t.layer0_terrain.h = t.layer0_terrain.h.astype(np.float32)
        water.carve(t.terrain, t.to_w, t.from_w)
        water_bed = t.terrain.h != before_water  # the cover fill raises these only to a tube's roof top
        # Rail beds after roads and water, never on road surfaces or water beds.
        rail.carve(t.terrain, moved([rail_lines[k] for k in near(rail_box)]),
                   protect=(road_weight >= 1.0) | (t.terrain.h != before_water),
                   keep=[(apply(t.from_w, np.column_stack([xz[:, 0], np.zeros(len(xz)), xz[:, 1]]))[:, [0, 2]], hw)
                         for xz, hw in (rail_keep[k] for k in near(keep_box))])
        # Structures carve pass, last (contract tile-parts): open tunnel ramps cut down to their
        # floor, the cover fill over tubes, then ground poking into a bridge deck cut below its
        # underside.
        protect = (road_weight >= 1.0) | (t.terrain.h != before_water)  # roads, water, rail (with slopes)
        open_cuttings = moved([cuttings[k] for k in near(cutting_box)])
        _carve_cuttings(t.terrain, open_cuttings, protect,
                        moved([carve_lines[k] for k in near(carve_box)] + [rail_lines[k] for k in near(rail_box)]),
                        water_bed)
        # The cover fill: the ground over a tube buries its roof (no terrain inside it).
        near_tubes = near(fill_box)
        lanes = _near_lines(t.terrain, open_cuttings, t.terrain.spacing)  # no fill beside a tube on them
        structures.fill(t.terrain, [(q, y, *fill_tubes[k][2:])
                                    for k, (q, y, _) in zip(near_tubes, moved([fill_lines[k] for k in near_tubes]))],
                        protect, water_bed, lanes)
        structures.carve(t.terrain, [_deck_in(t, decks[k]) for k in near(deck_box)])
        if dem_h is not None:
            carved_h = t.terrain.h.copy()
            # Toward a ground neighbour of this build (stage 3) the outermost rows conform too.
            stats = _conform_ground(t, quads_w[ti], dem_h, before_water, conform_inputs,
                                    [_deck_in(t, decks[k]) for k in near(deck_box)],
                                    open_sides=tuple(ground_seams.shared_edges(t.id, edge_tiles)))
            notes.append(f"tile {t.id}: ground conform {stats}")
        # Quantise now: everything placed on the terrain from here on (buildings, trees, lamps,
        # stops) stands on exactly the heights the game decodes.
        q, t.offset, t.step = heightfield.encode(t.terrain.h)
        t.terrain.h = heightfield.decode(q, t.offset, t.step)
        t.stats["terrain"] = heightfield.residual_bytes(q)
        if dem_h is not None:
            t.road_terrain = Terrain(heightfield.decode(*heightfield.encode(carved_h)), s, t.terrain.min_x, t.terrain.min_z)
        return notes, {f.name: getattr(t, f.name) for f in fields(_Tile)}  # all of them: none is forgotten

    todo = [ti for ti, t in enumerate(tiles) if t.id in need]  # the others: no terrain needed in this build
    for ti, (notes, decided) in zip(todo, parallel.fork_map(tile_terrain, todo, cfg.jobs)):
        for m in notes:
            say(m)
        for k, v in decided.items():
            setattr(tiles[ti], k, v)
    del tile_terrain, conform_inputs  # a dense cell's road meshes: no longer needed

    say("buildings")
    road_union = shapely.union_all([LineString(pts) for nw, _, pts, _ in profiles
                                    if not _structural(nw)]) if profiles else None
    road_edge = NearestEdge(road_union) if road_union is not None and not road_union.is_empty else road_union
    bus_lines = {li for li, (nw, *_) in enumerate(profiles) if nw.way_id in bus_ways and not _structural(nw)}
    buildings, building_polys, n_shopfronts = _buildings(
        cfg, surf, to_w, region_box, owners, road_edge, bus_ways,
        frozenset(profiles[li][0].way_id for li in bus_lines), _bus_surface(lines, layout, bus_lines))

    say("rail: overhead lines")
    rail.place_overhead(rail_plan, road_refs, building_polys, surf.sample)
    rail_tiles = rail.TileParts(rail_plan, owners)

    say("vegetation and ground cover")
    water_polys = water.cover_polygons()
    rail_bed = rail_plan.footprint()
    blocked = shapely.union_all([LineString(nw.xz).buffer(nw.half_width + 1.0) for nw, _ in drivable if not (nw.tunnel or nw.covered)] +
                                building_polys + water_polys + ([rail_bed] if rail_bed is not None else []))
    trees, ground_areas, surface_paints = _vegetation(cfg, to_w, region_box, blocked)
    surface_paints = SurfacePaints(surface_paints)
    ground_areas += [("water", p) for p in water_polys]
    tree_arr = np.array([[tr.x, tr.z, tr.height, tr.kind] for tr in trees], float).reshape(-1, 4)
    tree_pos = np.column_stack([tree_arr[:, 0], surf.sample(tree_arr[:, 0], tree_arr[:, 1]), tree_arr[:, 1]]) \
        if len(tree_arr) else np.zeros((0, 3))
    tree_owner = owners(tree_pos)

    say("street lights")
    carriageways = Carriageways(lines, layout.junctions)
    lamp_rec, lamp_feet = _street_lights(cfg, to_w, region_box, surf, profiles, lit_by_way,
                                         Walls(shapely.union_all(building_polys)) if building_polys else None,
                                         carriageways)
    lamp_owner = owners(lamp_feet)
    heads = lamp_rec[:, 0:3]
    light = (lambda verts: bake_light(np.asarray(verts), heads)) if len(heads) else (lambda verts: np.zeros(len(verts)))

    say("stops and routes")
    # Every stop position and platform of every transit relation in the region, keyed as in the
    # line catalogue (node id, or minus the way id); stop positions first, so an element that is a
    # stop in one relation and a platform in another counts as a stop.
    stop_all: dict[int, tuple[str, np.ndarray, int, str]] = {}
    for role in ("stop", "platform"):
        for r in [*routes, *transit]:
            for st in r.stops:
                if st.role == role and st.key not in stop_all:
                    x, z = to_w(st.lon, st.lat)
                    p = np.array([float(x), float(surf.sample(x, z)), float(z)])
                    stop_all[st.key] = (st.name, p, int(owners(p[None])[0]), role)
    # The stop positions (nodes) link their poles (furniture) and give the spawn point.
    stop_w = {k: (name, p, o) for k, (name, p, o, role) in stop_all.items() if role == "stop" and k > 0}
    route_pieces: dict[int, list[dict]] = {i: [] for i in range(len(tiles))}
    tile_index = {t.id: i for i, t in enumerate(tiles)}
    # Decided heights for the split points, on the same reference as the inner points: road centre
    # lines less GROUND_BELOW_ROAD (= the carved ground + ROAD_LIFT of `_Tile.on_road`); bridges and
    # tunnels at their decided level. A way off the road network (a tram on its own track) takes
    # the rail top of its tracks at every point (`rail_ways`).
    centre_profiles: dict[int, list] = {}
    for tr in rail_plan.tracks:
        if tr.y is not None:  # street-embedded points: the rail top is the road surface, less GROUND_BELOW_ROAD
            y = tr.y - np.where(tr.bed == rail.EMBEDDED, GROUND_BELOW_ROAD, 0.0)
            centre_profiles.setdefault(tr.way.osm_id, []).append((tr.pts, y, RAIL_SNAP))
    rail_ways = set(centre_profiles) - {nw.way_id for nw, _, _, _ in profiles}
    centre_profiles.update({nw.way_id: [(pts, ys - (0.0 if _structural(nw) else GROUND_BELOW_ROAD),
                                         PROFILE_SNAP)] for nw, _, pts, ys in profiles})
    struct_ways = {nw.way_id for nw, _, _, _ in profiles if _structural(nw)}
    pieces_of: dict[int, list[tuple[int, np.ndarray, list[float], int]]] = {}  # relation -> (tile, points w, lane offsets, seq)
    platforms: dict[str, list[tuple[int, tuple[float, float]]]] = {}  # name -> (key, (lat, lon))
    for key, name, at in sorted({(st.key, st.name, (st.lat, st.lon)) for r in transit for st in r.stops
                                 if st.role == "platform" and st.name}):
        platforms.setdefault(name, []).append((key, at))
    ends = RoadEnds()
    for nw, prof in drivable:
        ends.add(nw.way_id, nw.nodes, nw.xz, prof)
    in_lanes = [in_lane(r, profile_by_way, struct_ways, ends) for r in transit]
    transit = [r for r, _ in in_lanes]
    lane_offsets = {r.relation_id: offsets for r, offsets in in_lanes}
    for r in transit:
        seqs: dict[int, int] = {}
        placed = pieces_of.setdefault(r.relation_id, [])
        offsets = lane_offsets[r.relation_id]
        stops_at = route_pieces_mod.place_stops(r, platforms)
        for chain in r.chains():
            split = route_pieces_mod.split_lonlat(r.points[chain.start:chain.stop], tile_ids[0].z)
            for piece, served in zip(split, route_pieces_mod.stops_of_pieces(split, stops_at.get(chain.start, []))):
                o = tile_index.get(piece.tile)
                if o is None or tiles[o].terrain is None:
                    continue  # not written by this build
                src = [chain.start + i for i in piece.src]
                pt = _route_points(tiles[o], piece, src, r.point_ways, centre_profiles, struct_ways, rail_ways, to_w,
                                   surf, h_ref)
                seq = seqs.get(o, 0)
                seqs[o] = seq + 1
                lane = offsets_at(piece.lonlat, src, r, offsets)
                route_pieces[o].append({"osm_relation": r.relation_id, "ref": r.ref, "name": r.name, "seq": seq,
                                        "points": _r(np.round(pt, 3).tolist(), 3),
                                        "lane_offsets": [round(v, 2) for v in lane],
                                        **({"stops": served} if served else {})})
                placed.append((o, apply(tiles[o].to_w, pt), lane, seq))
    lines_meta = []
    spawn = None
    for r in routes:
        placed = pieces_of.get(r.relation_id, [])
        lines_meta.append({"osm_relation": r.relation_id, "ref": r.ref, "name": r.name,
                           "stops": [st.osm_id for st in r.stops if st.key in stop_w and stop_w[st.key][2] >= 0],
                           "tiles": [str(tiles[o].id) for o, _, _, _ in placed],
                           "pieces": [{"tile": str(tiles[o].id), "seq": seq} for o, _, _, seq in placed]})
    # Spawn at the first stop (inside the region) of the first named route that has one (without
    # named routes: of the first transit relation), facing along the route, in the lane.
    for r in routes or transit:
        placed = pieces_of.get(r.relation_id, [])
        # Only a stop in a tile this build writes (build_tiles also decides margin tiles).
        owned_stops = [st for st in r.stops if st.key in stop_w and stop_w[st.key][2] >= 0
                       and (write is None or tiles[stop_w[st.key][2]].id in write)]
        if spawn is not None or not placed or not owned_stops:
            continue
        # One polyline: a piece that continues the previous one drops their shared split point.
        joined = [k == 0 or float(np.linalg.norm(placed[k][1][0] - placed[k - 1][1][-1])) > OWNER_TOLERANCE
                  for k in range(len(placed))]
        allpts = np.vstack([pw_k if j else pw_k[1:] for (_, pw_k, _, _), j in zip(placed, joined)])
        # Run (pieces that continue each other) of every point: the heading stays inside one run.
        run = np.concatenate([np.full(len(pw_k) - (0 if new else 1), r_)
                              for r_, ((_, pw_k, _, _), new) in zip(np.cumsum(joined), zip(placed, joined))])
        all_lanes = [v for (_, _, lane, _), j in zip(placed, joined) for v in (lane if j else lane[1:])]
        start = stop_w[owned_stops[0].key][1]
        i = int(np.argmin(np.linalg.norm(allpts[:, [0, 2]] - start[[0, 2]], axis=1)))
        d = _run_direction(allpts, run, i)
        if float(np.hypot(d[0], d[2])) < 1e-6:
            continue
        right = np.array([-d[2], 0.0, d[0]]) / float(np.hypot(d[0], d[2]))
        pos = allpts[i] + right * all_lanes[i] + np.array([0, 0.3, 0])
        o = int(owners(pos[None])[0])
        if o >= 0 and (write is None or tiles[o].id in write):
            m = tiles[o].from_w
            p = apply(m, pos[None])[0]
            heading = float(np.degrees(_heading_in(m, np.array([math.atan2(-d[0], -d[2])]))[0]))
            spawn = {"tile": str(tiles[o].id), "position": _r(p.tolist(), 3), "heading_deg": round(heading, 2)}

    if spawn is None and routes:
        raise RegionError("no spawn point: no route has a stop inside the region")

    say("placed objects: traffic lights, signs, stops, street furniture")
    keys = cfg.region_keys if cfg.region_keys is not None else \
        region_keys(*((west + east) / 2, (south + north) / 2) if cell is None else cell.centre())
    building_xz = np.array([[c.x, c.y] for c in (p.centroid for p in building_polys)], float).reshape(-1, 2)
    placed, controllers = _placed_objects(cfg, to_w, region_box, lines, layout, signals, road_meta, stop_w, keys,
                                          [*routes, *transit], carriageways,
                                          Carriageways(lines, layout.junctions, bus_lines), building_xz)
    obj_pos, obj_owner, ctrl_pos, ctrl_owner = _ground_objects(placed, controllers, tiles, owners, h_ref)
    say(f"placed objects: {int((obj_owner >= 0).sum())} objects, {int((ctrl_owner >= 0).sum())} signal controllers")

    say("meshes and parts")
    buckets = []
    bucket_of = {"roads": carriageway, "sidewalks": sidewalks, "kerbs": kerbs}
    for name, bucket, rgba in (("roads", carriageway, [0.27, 0.27, 0.29, 1.0]),
                               ("sidewalks", sidewalks, [0.62, 0.62, 0.60, 1.0]),
                               ("kerbs", kerbs, [0.70, 0.70, 0.68, 1.0]),
                               ("markings", markings, [0.95, 0.95, 0.95, 1.0])):
        v, f = _bucket_arrays(bucket)
        buckets.append((name, rgba, v, f, light(v) if len(v) else np.zeros(0), owners(v[f].mean(axis=1)) if len(f) else np.zeros(0, int)))
    pv, pf = _bucket_arrays(paths)
    p_lift = np.concatenate(path_lift) if path_lift else np.zeros(0)
    p_alpha = light(pv) if len(pv) else np.zeros(0)
    p_owner = owners(pv[pf].mean(axis=1)) if len(pf) else np.zeros(0, int)
    deck_pieces, tube_pieces, holes_w = _structure_pieces(decks, tubes, holes, owners, surf)
    ground_inputs = _ground_inputs(cfg, carriageway, sidewalks, elevated, (pv, pf, p_lift), surface_paints,
                                   water_polys, rail_bed, holes_w)
    b_by_owner: dict[int, list[_Building]] = {}
    for b in buildings:
        b_by_owner.setdefault(b.owner, []).append(b)

    def tile_surfaces(ti: int, t: _Tile):
        """Per ground tile: the bucket faces that are not ground (bridges, tunnels, and what lies
        off the terrain next to them: they stay meshes of their own, *_elevated_*, docs/ground.md)
        and the decided surfaces with their ground faces."""
        not_ground = {name: ground_tile.not_ground(t, v, f, _part_faces(bucket_of[name], elevated[name]),
                                                   quads_w[ti], t.layer0_terrain)
                      for name, _, v, f, _, _ in buckets if name in elevated}
        return not_ground, {k: (v, f, ~not_ground[k + "s"]) for k, (v, f, _) in ground_inputs[0].items()}

    # Stage 3 (ground_seams): the tile edges are decided once for the tiles along them.
    prepared, boundaries = {}, {}
    if grounded:
        sides = {}

        def prepare_tile(ti: int):
            t = tiles[ti]
            return ground_tile.prepare(t, quads_w[ti], h_ref, tile_surfaces(ti, t)[1], *ground_inputs[1:], path_y=t.path_y)

        todo = [ti for ti, t in enumerate(tiles) if t.id in edge_tiles and t.id in need]
        for ti, (prep, side) in zip(todo, parallel.fork_map(prepare_tile, todo, cfg.jobs)):
            prepared[tiles[ti].id], sides[tiles[ti].id] = prep, side
            for geom in side.footprints.values():
                shapely.prepare(geom)  # as prepare() left them (a worker's preparation does not travel)
        edges = ground_seams.decide_edges(sides, h_ref)
        boundaries = {tid: ground_seams.tile_boundary(tid, sides[tid].frame, edges) for tid in sides}
        say(f"ground: {len(edges)} tile edges, {sum(len(e) for e in edges.values())} edge points")
        del sides
    if write is not None:
        # The margin tiles are decided: only the written ones are meshed from here on.
        for t in tiles:
            if t.id not in write:
                prepared.pop(t.id, None)
                t.stats.pop("terrain", None)
                t.terrain = t.road_terrain = t.layer0_terrain = t.path_y = None

    manifest_tiles = {}
    totals = {"triangles": 0, "buildings": 0, "trees": 0, "lamps": 0, "stops": 0, "objects": 0, "bytes": 0,
              "water_areas": 0, "water_lines": 0, "decks": 0, "tunnels": 0}

    def write_tile(ti: int) -> tuple[list[str], dict, dict]:
        """Mesh tile `ti` and write its parts: its progress notes, manifest entry and totals (a
        forked worker sends them back to the parent; see parallel.py)."""
        t = tiles[ti]
        notes: list[str] = []
        tt = dict.fromkeys(totals, 0)
        nodes: dict[str, tuple[trimesh.Trimesh, np.ndarray]] = {}
        ground, not_ground = None, {}
        if t.id in edge_tiles:
            not_ground, surfaces = tile_surfaces(ti, t)
            ground = ground_tile.build_tile_ground(t, quads_w[ti], h_ref, surfaces, *ground_inputs[1:], path_y=t.path_y,
                                                   boundary=boundaries[t.id], prepared=prepared[t.id],
                                                   reference=cfg.ground_preview)
            if not grounded >= set(tile_ids):
                # Pilot limitation (docs/ground.md): owned road faces reaching past the quad.
                ground.stats["seam_faces"] = sum(
                    int(ground_tile.seam_faces(t, v, f[(own == ti) & ~not_ground.get(name, np.zeros(len(f), bool))]))
                    for name, _, v, f, _, own in buckets if name in ("roads", "sidewalks"))
            notes.append(f"tile {t.id}: ground {ground.stats}")
        for name, rgba, v, f, alpha, own in buckets:
            sel = own == ti
            if name in not_ground:
                used, nf, _ = _select(v, f, sel & not_ground[name])
                _chunk(f"{name}_elevated", apply(t.from_w, v[used]), nf, rgba, alpha[used], cfg.chunk_size, nodes)
                sel = sel & ~not_ground[name]
            if name == "sidewalks" and len(pf):
                # Paths: drape each cross-section (vertex pairs 2k, 2k+1) flat onto this tile's terrain.
                used, nf, _ = _select(pv, pf, p_owner == ti)
                if len(used):
                    a = apply(t.from_w, pv[used])
                    b = apply(t.from_w, pv[used ^ 1])
                    mid = (a + b) / 2
                    ys = np.maximum.reduce([t.terrain.sample(q[:, 0], q[:, 2]) for q in (a, b, mid)])
                    a[:, 1] = ys + p_lift[used] if t.path_y is None else t.path_y[used]
                    used_s, nf_s, _ = _select(v, f, sel)
                    va = np.vstack([apply(t.from_w, v[used_s]), a])
                    fa = np.vstack([nf_s, nf + len(used_s)])
                    _chunk(name, va, fa, rgba, np.concatenate([alpha[used_s], p_alpha[used]]), cfg.chunk_size, nodes)
                    continue
            used, nf, _ = _select(v, f, sel)
            _chunk(name, apply(t.from_w, v[used]), nf, rgba, alpha[used], cfg.chunk_size, nodes)
        n_buildings = _building_chunks(b_by_owner.get(ti, []), t, cfg.chunk_size, nodes)
        if ground is not None and cfg.ground_preview:
            # The ground replaces the regular road/sidewalk/kerb meshes; *_elevated_* stay.
            for key in [k for k in nodes if k.split("_")[0] in elevated and k.split("_")[1] != "elevated"]:
                del nodes[key]
            def cover_at(v, t=t):
                w = apply(t.to_w, np.asarray(v, float))
                return [GROUND_PALETTE[k] for k in rasterize_ground(ground_areas, w[:, 0:1], w[:, 2:3]).ravel()]
            nodes.update(ground_tile.preview_nodes(ground.mesh, cfg.chunk_size, _chunk, cover_at))
            q, t.offset, t.step = heightfield.encode(t.terrain.h - ground_tile.PREVIEW_DROP)
            t.stats["terrain"] = heightfield.residual_bytes(q)
        if nodes:
            scene = trimesh.Scene()
            for key in sorted(nodes):
                m, centre = nodes[key]
                scene.add_geometry(m, geom_name=key, node_name=key,
                                   transform=trimesh.transformations.translation_matrix(centre))
            glb = scene.export(file_type="glb")
        else:
            glb = _empty_glb()

        trees_t = tree_arr[tree_owner == ti]
        tp = t.ground(tree_pos[tree_owner == ti]) if len(trees_t) else np.zeros((0, 3))
        tree_bin = np.column_stack([tp, trees_t[:, 2:4]]).astype("<f4") if len(trees_t) else np.zeros((0, 5), "<f4")

        lsel = lamp_owner == ti
        recs = lamp_rec[lsel].copy()
        if len(recs):
            feet = apply(t.from_w, lamp_feet[lsel])
            dy = t.road_height(feet[:, 0], feet[:, 2]) + ROAD_LIFT - feet[:, 1]
            for k0 in (0, 5, 9):
                recs[:, k0:k0 + 3] = apply(t.from_w, recs[:, k0:k0 + 3])
                recs[:, k0 + 1] += dy
            recs[:, 3] = _heading_in(t.from_w, recs[:, 3])
        lamp_bin = recs.astype("<f4").reshape(-1, LAMP_RECORD)

        stops = []
        for osm_id, (sname, p, o, role) in sorted(stop_all.items(), key=lambda kv: (kv[1][3] != "stop", kv[0])):
            if o == ti:
                q = t.on_road(p[None], ROAD_LIFT)[0]
                stops.append({"osm_id": osm_id, "name": sname, "position": _r(q.tolist(), 2), "role": role})

        gc_x = groundcover_axis(t.terrain.min_x, t.terrain.min_x + (cfg.samples - 1) * t.spacing)
        gc_z = groundcover_axis(t.terrain.min_z, t.terrain.min_z + (cfg.samples - 1) * t.spacing)
        gx, gz = np.meshgrid(gc_x, gc_z)
        gw = apply(t.to_w, np.stack([gx, t.terrain.sample(gx, gz), gz], axis=-1).reshape(-1, 3))
        cover = rasterize_ground(ground_areas, gw[:, 0].reshape(gx.shape), gw[:, 2].reshape(gx.shape))

        objects_bin, n_objects, n_controllers = _tile_objects(t, ti, placed, obj_pos, obj_owner, controllers,
                                                              ctrl_pos, ctrl_owner)
        g = half * t.spacing
        bmax_x, bmax_z = math.ceil(t.bbox[1] * 1e3) / 1e3, math.ceil(t.bbox[3] * 1e3) / 1e3
        sc_x, sc_z = cell_centres(-g, bmax_x), cell_centres(-g, bmax_z)
        sgx, sgz = np.meshgrid(sc_x, sc_z)
        sw = apply(t.to_w, np.stack([sgx, t.terrain.sample(sgx, sgz), sgz], axis=-1).reshape(-1, 3))
        surface = rasterize_surface(surface_paints, sw[:, 0].reshape(sgx.shape), sw[:, 2].reshape(sgx.shape))
        structures_bin, structures_meta = _structures_part(t, ti, deck_pieces, tube_pieces, holes_w)

        quad = quads_w[ti]
        roads_t = [meta for ls, meta in road_meta if ls.intersects(quad)]
        o_lon, o_lat = t.id.centre()
        ecef = np.array(geodetic_to_ecef(o_lon, o_lat, 0.0))
        meta = {
            "format": "omniabus-tile",
            "format_version": FORMAT_VERSION,
            "id": str(t.id),
            "name": cfg.name or cfg.region_id,
            "frame": "enu-v1",
            "origin": {"lon": o_lon, "lat": o_lat, "h": 0.0, "ecef": [float(v) for v in ecef]},
            "bounds": {"min_x": math.floor(t.bbox[0] * 1e3) / 1e3, "max_x": math.ceil(t.bbox[1] * 1e3) / 1e3,
                       "min_z": math.floor(t.bbox[2] * 1e3) / 1e3, "max_z": math.ceil(t.bbox[3] * 1e3) / 1e3},
            "corners": _r(t.corners.tolist(), 3),
            "terrain": {"encoding": "int16-le-pred2d", "width": cfg.samples, "depth": cfg.samples,
                        "spacing": t.spacing, "min_x": -g, "min_z": -g, "offset": t.offset, "step": t.step},
            "groundcover": {"encoding": "uint8", "width": len(gc_x), "depth": len(gc_z), "spacing": GROUNDCOVER_SPACING,
                            "min_x": -g, "min_z": -g, "palette": list(GROUND_PALETTE)},
            **({"surface": {"encoding": "uint8", "width": len(sc_x), "depth": len(sc_z), "spacing": SURFACE_SPACING,
                            "min_x": -g, "min_z": -g, "palette": list(SURFACE_PALETTE)}} if surface.any() else {}),
            "lamps": {"count": int(len(lamp_bin)), "record_floats": LAMP_RECORD,
                      "encoding": "float32-le head x,y,z, heading, kind (0 mast, 1 suspended), anchor A x,y,z,"
                                  " is_pole, anchor B x,y,z, is_pole"},
            "trees": {"encoding": "float32-le x,y,z,height,kind (0 broadleaf, 1 conifer)", "count": int(len(tree_bin))},
            "roads": roads_t,
            "stops": stops,
            "routes": route_pieces[ti],
            "region_keys": keys,
        }
        if objects_bin is not None:
            meta["objects"] = {"encoding": objects.ENCODING, "count": n_objects, "controllers": n_controllers}
        try:
            tile_water = water.tile(cells[t.id], t.from_w)
        except ValueError as e:  # a contract limit (vertices, rings) exceeded
            raise RegionError(f"tile {t.id}: {e}") from e
        if tile_water is not None:
            meta["water"] = {"encoding": water_mod.ENCODING, "areas": tile_water.areas, "lines": tile_water.lines}
        if structures_bin is not None:
            meta["structures"] = structures_meta
        if ground is not None:
            ground_raw = ground.part.encode()
            if len(ground_raw) > ground_mesh.MAX_RAW_SIZE:
                raise RegionError(f"tile {t.id} part ground.bin is {len(ground_raw)} bytes, more than the "
                                  f"{ground_mesh.MAX_RAW_SIZE} the game accepts")
            meta["ground"] = {"encoding": ground_mesh.ENCODING, "classes": list(ground_mesh.CLASSES),
                              "chunk": ground_mesh.CHUNK, "faces": len(ground.part.faces),
                              "vertices": len(ground.part.xz), "preview": cfg.ground_preview,
                              # Edges NW-NE, NE-SE, SE-SW, SW-NW decided with the neighbour tile
                              # (docs/ground.md "Tile edges"); on the others the game keeps a skirt.
                              "shared_edges": ground_seams.shared_edges(t.id, edge_tiles)}
            for k in ("unmatched", "missing", "invalid_faces", "rejected_faces"):
                tt[f"ground_{k}"] = tt.get(f"ground_{k}", 0) + int(ground.stats.get(k, 0))
        parts = {
            "tile.json": _part(out, t.id, "tile.json", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode()),
            "terrain.bin": _part(out, t.id, "terrain.bin", t.stats["terrain"]),
            "groundcover.bin": _part(out, t.id, "groundcover.bin", cover.astype(np.uint8).tobytes()),
            "meshes.glb": _part(out, t.id, "meshes.glb", glb),
            "lamps.bin": _part(out, t.id, "lamps.bin", lamp_bin.tobytes()),
            **({"surface.bin": {**_part(out, t.id, "surface.bin", surface.tobytes()),
                                "part_version": SURFACE_PART_VERSION}} if surface.any() else {}),
            "trees.bin": _part(out, t.id, "trees.bin", tree_bin.tobytes()),
        }
        if objects_bin is not None:  # optional part (contract tile-parts), versioned on its own
            parts["objects.bin"] = {**_part(out, t.id, "objects.bin", objects_bin), "part_version": objects.PART_VERSION}
        if tile_water is not None:
            parts["water.bin"] = {**_part(out, t.id, "water.bin", tile_water.data), "part_version": water_mod.VERSION}
            tt["water_areas"] += tile_water.areas
            tt["water_lines"] += tile_water.lines
        if ground is not None:
            parts["ground.bin"] = {**_part(out, t.id, "ground.bin", ground_raw), "part_version": ground_mesh.PART_VERSION}
        if structures_bin is not None:
            parts["structures.bin"] = {**_part(out, t.id, "structures.bin", structures_bin),
                                       "part_version": structures.PART_VERSION}
            tt["decks"] += structures_meta["decks"]
            tt["tunnels"] += structures_meta["tunnels"]
        rail_raw = rail_tiles.pack(ti, t.from_w, lambda q: t.terrain.sample(q[:, 0], q[:, 2]))
        if rail_raw is not None:
            if len(rail_raw) > rail.MAX_RAW_SIZE:
                raise RegionError(f"tile {t.id} part rail.bin is {len(rail_raw)} bytes, more than the "
                                  f"{rail.MAX_RAW_SIZE} the game accepts")
            parts["rail.bin"] = {**_part(out, t.id, "rail.bin", rail_raw), "part_version": rail.PART_VERSION}
            for k, v in rail_tiles.counts(ti).items():
                tt[f"rail_{k}"] = tt.get(f"rail_{k}", 0) + v
        w_, s_, e_, n_ = t.id.bounds()
        entry = {"format_version": FORMAT_VERSION, "min_mesher": MIN_MESHER,
                                     "origin": {"lon": o_lon, "lat": o_lat}, "bounds_lonlat": [w_, s_, e_, n_],
                                     "dem_covered_fraction": round(t.covered_fraction, 6), "parts": parts}
        tri = sum(len(m.faces) for m, _ in nodes.values())
        tt["triangles"] += tri
        tt["buildings"] += n_buildings
        tt["trees"] += len(tree_bin)
        tt["lamps"] += len(lamp_bin)
        tt["stops"] += len(stops)
        tt["objects"] += n_objects
        tt["bytes"] += sum(p["size"] for p in parts.values())
        notes.append(f"tile {t.id}: {tri} triangles, {n_buildings} buildings, {len(tree_bin)} trees, {len(lamp_bin)} lamps")
        return notes, entry, tt

    todo = [ti for ti, t in enumerate(tiles) if write is None or t.id in write]  # the others: margin tiles
    say(f"tiles: meshing and writing {len(todo)}")
    for ti, (notes, entry, tt) in zip(todo, parallel.fork_map(write_tile, todo, cfg.jobs)):
        for m in notes:
            say(m)
        t = tiles[ti]
        manifest_tiles[str(t.id)] = entry
        for k, v in tt.items():
            totals[k] = totals.get(k, 0) + v
        prepared.pop(t.id, None)
        t.stats.pop("terrain")
        t.terrain = None  # written; frees ~10 MB per tile

    manifest = {
        "format": "omniabus-tile-manifest",
        "format_version": FORMAT_VERSION,
        "id": cfg.region_id,
        "name": cfg.name or cfg.region_id,
        "importer": {"name": "omniabus-importer", "version": __version__},
        "grid": {"scheme": "web-mercator-xyz", "z": tile_ids[0].z},
        "frame": "enu-v1",
        "sources": sources,
        "attribution": attribution,
        **({"spawn": spawn} if spawn is not None else {}),
        "lines": lines_meta,
        "tiles": manifest_tiles,
    }
    written = [t for t in tiles if write is None or t.id in write]
    return manifest, {"tiles": len(written), "roads": len(road_meta), "buildings": totals["buildings"],
            "shop_buildings": n_shopfronts, "trees": totals["trees"], "lamps": totals["lamps"],
            "stops": totals["stops"], "objects": totals["objects"], "triangles": totals["triangles"],
            "bytes": totals["bytes"],
            "water_areas": totals["water_areas"], "water_lines": totals["water_lines"],
            "decks": totals["decks"], "tunnels": totals["tunnels"],
            "dem_uncovered_fraction": max(1.0 - t.covered_fraction for t in written),
            # Ground arrangement warnings (docs/ground.md): expected 0.
            **{k: v for k, v in totals.items() if k.startswith(("rail_", "ground_"))}}
