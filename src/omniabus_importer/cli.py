"""Command-line front end. Thin wrapper around the library — a GUI can call the same functions."""

from __future__ import annotations

import argparse
import sys
import time

try:
    import resource
except ImportError:  # not on Windows
    resource = None

from . import __version__, cli_catalogue, cli_cdn, cli_world
from .elevation import ElevationModel, profile_along
from .extract import extract_bbox
from .grid import TileId
from .heightfield import HeightRangeError
from .tile_build import (MAX_TILES, MAX_ZOOM, MIN_ZOOM, DemCoverageError, RegionConfig, RegionError, build_region,
                         build_tiles, region_tiles_for_routes)
from .osm_routes import RouteNotFound, find_routes
from .parallel import JobsError


BUILD_TILES_MAX = 120  # tiles per build-tiles call: one chunk of build-tiles.yml (ADR 0019 §3.2)
MAX_RANGE_TILES = 4096  # tiles one --range may name (the --max-tiles ceiling); checked before expanding


def _cmd_route_info(args: argparse.Namespace) -> int:
    bbox = tuple(args.bbox) if args.bbox else None
    try:
        routes = find_routes(args.pbf, args.ref, operator=args.operator, bbox=bbox)
        dem = ElevationModel(args.dem) if args.dem else None
    except RouteNotFound as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for r in routes:
        min_lon, min_lat, max_lon, max_lat = r.bounds()
        print(f"relation {r.relation_id}: {r.name}")
        print(f"  operator {r.tags.get('operator', '?')}, {len(r.way_ids)} ways, gaps {r.gaps}")
        print(f"  length {r.length_m() / 1000:.2f} km, {len(r.stops)} stops")
        print(f"  bounds lon {min_lon:.4f}..{max_lon:.4f}, lat {min_lat:.4f}..{max_lat:.4f}")
        if dem is not None:
            prof = profile_along(r.points, dem)
            print(f"  height {prof.height.min():.0f}..{prof.height.max():.0f} m, ascent {prof.total_ascent:.0f} m, "
                  f"steepest 100 m: {prof.max_grade() * 100:.1f} %")
            if prof.uncovered_fraction > 0.0:
                print(f"  warning: {prof.uncovered_fraction * 100:.1f}% of the line lies outside the elevation "
                      f"model (or on nodata); those heights are clamped to the nearest edge", file=sys.stderr)
        if args.stops:
            for s in r.stops:
                print(f"    - {s.name or '(unnamed)'}  [{s.lat:.5f}, {s.lon:.5f}]")
    return 0


def _cmd_extract(args: argparse.Namespace) -> int:
    counts = extract_bbox(args.pbf, args.out, tuple(args.bbox), progress=lambda m: print(m, file=sys.stderr))
    print(f"wrote {args.out}: {counts['nodes']} nodes, {counts['ways']} ways, {counts['relations']} relations")
    return 0


def _cmd_build_region(args: argparse.Namespace) -> int:
    if not 0.0 <= args.min_dem_coverage <= 1.0:
        print("error: --min-dem-coverage must be within 0..1", file=sys.stderr)
        return 2
    try:
        routes = find_routes(args.pbf, args.ref, operator=args.operator)
    except RouteNotFound as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    try:
        tiles = region_tiles_for_routes(routes, args.zoom, args.buffer_tiles, args.max_tiles)
        geoid = args.geoid if args.geoid is not None else args.geoid_constant
        keys = [k.strip() for k in args.region_keys.split(",") if k.strip()] if args.region_keys is not None else None
        cfg = RegionConfig(region_id=args.id, name=args.name or "", pbf=args.pbf, dem=args.dem, geoid=geoid,
                           tiles=tiles, min_dem_coverage=args.min_dem_coverage, max_tiles=args.max_tiles,
                           region_keys=keys, water_polygons=args.water_polygons,
                           ground=not args.no_ground, ground_tiles=args.ground_tile,
                           ground_preview=args.ground_preview)
        stats = build_region(cfg, routes, args.out, progress=lambda m: print(m, file=sys.stderr))
    except DemCoverageError as e:
        print(f"error: {e} (see --min-dem-coverage)", file=sys.stderr)
        return 2
    except (HeightRangeError, RegionError, JobsError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"region {args.id} ({len(tiles)} tiles) -> {args.out}: {stats}")
    _report(stats)
    return 0


def _report(stats: dict) -> None:
    if stats.get("ground_rejected_faces"):
        print(f"warning: ground.bin: {stats['ground_rejected_faces']} faces the game cannot take (edges crossing, "
              "overlapping or touching in a T, a ring the wrong way round or without area, a spur in a terrain face): "
              "it ignores the whole ground part of their tiles (see rejected_at_mm in the tile log lines)",
              file=sys.stderr)
    if stats.get("ground_unmatched") or stats.get("ground_missing") or stats.get("ground_invalid_faces"):
        print(f"warning: ground.bin: {stats.get('ground_unmatched', 0)} tile-edge vertices moved to a far edge point, "
              f"{stats.get('ground_missing', 0)} edge points used by no face, "
              f"{stats.get('ground_invalid_faces', 0)} invalid faces (see the tile log lines)", file=sys.stderr)


def _tile_range(text: str) -> tuple[int, int, int, int, int]:
    """`z/x0-x1/y0-y1` (or single numbers) -> (z, x0, x1, y0, y1), checked against the grid."""
    try:
        z, xs, ys = text.split("/")
        x0, _, x1 = xs.partition("-")
        y0, _, y1 = ys.partition("-")
        z, x0, y0 = int(z), int(x0), int(y0)
        x1, y1 = int(x1 or x0), int(y1 or y0)
        if x1 < x0 or y1 < y0 or (x1 - x0 + 1) * (y1 - y0 + 1) > MAX_RANGE_TILES:
            raise ValueError
        TileId(z, x0, y0), TileId(z, x1, y1)  # inside the grid
        return z, x0, x1, y0, y1
    except ValueError:
        raise argparse.ArgumentTypeError(f"tile range must be z/x0-x1/y0-y1 inside the grid with at most "
                                         f"{MAX_RANGE_TILES} tiles, got {text!r}") from None


class _StageTimer:
    """Progress printer of build-tiles that also times the stages (each progress line that is not
    about a single tile or a warning starts one) and reports them with the peak memory at the end,
    so a CI log shows where a chunk's time and memory went."""

    def __init__(self):
        self.start = self.mark = time.monotonic()
        self.stage = "start"
        self.times: dict[str, float] = {}

    def __call__(self, m: str) -> None:
        print(m, file=sys.stderr)
        if m.startswith(("tile ", "warning")):
            return
        now = time.monotonic()
        self.times[self.stage] = self.times.get(self.stage, 0.0) + now - self.mark
        self.stage, self.mark = m.split(":")[0], now

    def report(self, jobs: int) -> None:
        self("done")
        top = sorted(self.times.items(), key=lambda kv: -kv[1])[:8]
        print(f"build-tiles: {time.monotonic() - self.start:.0f} s with up to {jobs} worker(s); slowest stages: " +
              ", ".join(f"{k} {v:.0f} s" for k, v in top), file=sys.stderr)
        if resource is not None:  # ru_maxrss is in KiB on Linux
            # Of the main process only: a forked worker's RSS also counts the pages it shares with it.
            own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
            print(f"build-tiles: peak RSS {own:.1f} GiB (main process)", file=sys.stderr)


def _cmd_build_tiles(args: argparse.Namespace) -> int:
    if not 0.0 <= args.min_dem_coverage <= 1.0:
        print("error: --min-dem-coverage must be within 0..1", file=sys.stderr)
        return 2
    area = len(args.tile) + sum((x1 - x0 + 1) * (y1 - y0 + 1) for _, x0, x1, y0, y1 in args.range)
    if area > args.max_tiles:  # before any range is expanded
        print(f"error: {area} tiles given, more than --max-tiles {args.max_tiles}", file=sys.stderr)
        return 2
    tiles = sorted(set(args.tile) | {TileId(z, x, y) for z, x0, x1, y0, y1 in args.range
                                     for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)})
    if not tiles:
        print("error: give --tile or --range", file=sys.stderr)
        return 2
    try:
        geoid = args.geoid if args.geoid is not None else args.geoid_constant
        keys = [k.strip() for k in args.region_keys.split(",") if k.strip()] if args.region_keys is not None else None
        cfg = RegionConfig(region_id=args.id, name=args.name or "", pbf=args.pbf, dem=args.dem, geoid=geoid,
                           tiles=tiles, min_dem_coverage=args.min_dem_coverage, max_tiles=args.max_tiles,
                           region_keys=keys, water_polygons=args.water_polygons, ground=not args.no_ground)
        timer = _StageTimer()
        stats = build_tiles(cfg, args.out, progress=timer)
        timer.report(cfg.jobs)
    except DemCoverageError as e:
        print(f"error: {e} (see --min-dem-coverage)", file=sys.stderr)
        return 2
    except (HeightRangeError, RegionError, JobsError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"{len(tiles)} tiles -> {args.out}: {stats}")
    _report(stats)
    return 0


def _tile_id(text: str) -> TileId:
    try:
        return TileId.parse(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _int_range(lo: int, hi: int):
    def parse(text: str) -> int:
        try:
            v = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not an integer: {text!r}") from None
        if not lo <= v <= hi:
            raise argparse.ArgumentTypeError(f"must be within {lo}..{hi}, got {v}")
        return v
    return parse


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="omniabus-import", description="OmniaBus world importer")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("route-info", help="show length, stops and extent of a transit line")
    p.add_argument("--pbf", required=True, help="OpenStreetMap extract (.osm.pbf)")
    p.add_argument("--ref", required=True, nargs="+", help="line number(s), e.g. 33 38")
    p.add_argument("--operator", help="filter by operator substring, e.g. 'Linz Linien'")
    p.add_argument("--bbox", type=float, nargs=4, metavar=("MIN_LON", "MIN_LAT", "MAX_LON", "MAX_LAT"))
    p.add_argument("--stops", action="store_true", help="list the stops")
    p.add_argument("--dem", help="elevation raster (GeoTIFF) for a height profile")
    p.set_defaults(func=_cmd_route_info)

    p = sub.add_parser("extract", help="cut a bounding box out of a large .osm.pbf")
    p.add_argument("--pbf", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--bbox", type=float, nargs=4, required=True, metavar=("MIN_LON", "MIN_LAT", "MAX_LON", "MAX_LAT"))
    p.set_defaults(func=_cmd_extract)

    p = sub.add_parser("build-region", help="build the z14 tiles (format 0.9) around one or more transit lines")
    p.add_argument("--pbf", required=True)
    p.add_argument("--dem", required=True, help="bare-earth elevation raster covering the region")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--geoid", help="geoid undulation raster N (ellipsoidal = DEM height + N), e.g. the PROJ grid "
                                   "at_bev_GEOID_GRS80_Oesterreich.tif for Austrian DEM heights")
    g.add_argument("--geoid-constant", type=float, metavar="METRES",
                   help="constant geoid undulation instead of a raster (0 if the DEM is already ellipsoidal)")
    p.add_argument("--ref", required=True, nargs="+")
    p.add_argument("--operator")
    p.add_argument("--id", required=True, help="region id, e.g. linz38")
    p.add_argument("--name", help="region name for the place search, e.g. 'Linz'")
    p.add_argument("--out", required=True, help="output directory (manifest.json + <z>/<x>/<y>/<part>.zst)")
    p.add_argument("--zoom", type=_int_range(MIN_ZOOM, MAX_ZOOM), default=14,
                   help=f"tile zoom level, {MIN_ZOOM}-{MAX_ZOOM} (default 14)")
    p.add_argument("--buffer-tiles", type=_int_range(0, 8), default=1, metavar="N",
                   help="rings of tiles around the tiles the lines touch, 0-8 (default 1)")
    p.add_argument("--max-tiles", type=_int_range(1, 4096), default=MAX_TILES, metavar="N",
                   help=f"fail if the region would have more tiles (default {MAX_TILES}; ~10 MB of memory per tile)")
    p.add_argument("--min-dem-coverage", type=float, default=1.0, metavar="FRACTION",
                   help="required fraction (0-1) of every tile covered by real DEM data; default 1 = fail if any "
                        "part is outside the raster or nodata; lower values fill the gap with the nearest valid "
                        "height and warn (0 = accept any partial coverage; no coverage at all always fails)")
    p.add_argument("--region-keys", metavar="KEYS",
                   help="comma-separated region keys for the game's regional styles, most general first "
                        "(e.g. at,at.ooe,at.ooe.linz); default: derived from the region centre")
    p.add_argument("--water-polygons", metavar="SHP",
                   help="sea: water-polygons-split-4326/water_polygons.shp from osmdata.openstreetmap.de (ODbL); "
                        "without it the region has no sea (lakes and rivers come from --pbf)")
    p.add_argument("--no-ground", action="store_true",
                   help="leave out the constrained ground part ground.bin (ADR 0018; written for every tile by default)")
    p.add_argument("--ground-tile", type=_tile_id, nargs="+", action="extend", default=[], metavar="Z/X/Y",
                   help="write ground.bin only for these tiles (repeatable; default: every tile)")
    p.add_argument("--ground-preview", action="store_true",
                   help="debug: draw the ground tiles' reference ground mesh instead of their road meshes and "
                        "sink their heightfield under it, so a game without ground.bin support shows it")
    p.set_defaults(func=_cmd_build_region)

    p = sub.add_parser("build-tiles", help="build given z14 tiles (format 0.9) with the route pieces of every transit "
                                           "line in them, no line list (ADR 0019 area builds, one chunk per call)")
    p.add_argument("--pbf", required=True, help="OpenStreetMap extract covering the tiles' whole z11 cells plus "
                                                "~4 km (each cell is decided as a whole, docs/routes.md); use the "
                                                "same file for every build of a cell")
    p.add_argument("--dem", required=True, help="bare-earth elevation raster covering the tiles' whole z11 cells "
                                                "plus one tile ring")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--geoid", help="geoid undulation raster N (ellipsoidal = DEM height + N)")
    g.add_argument("--geoid-constant", type=float, metavar="METRES", help="constant geoid undulation instead")
    p.add_argument("--tile", type=_tile_id, nargs="+", action="extend", default=[], metavar="Z/X/Y",
                   help="tiles to build (repeatable)")
    p.add_argument("--range", type=_tile_range, nargs="+", action="extend", default=[], metavar="Z/X0-X1/Y0-Y1",
                   help="rectangles of tiles to build, e.g. 14/8838-8847/5670-5678 (repeatable)")
    p.add_argument("--out", required=True, help="output directory (manifest.json + <z>/<x>/<y>/<part>.zst)")
    p.add_argument("--id", default="tiles", help="id written into the manifest (default: tiles)")
    p.add_argument("--name", help="name written into the tiles, e.g. 'Linz'")
    p.add_argument("--max-tiles", type=_int_range(1, 4096), default=BUILD_TILES_MAX, metavar="N",
                   help=f"fail if more tiles are given (default {BUILD_TILES_MAX}; ~10 MB of memory per tile)")
    p.add_argument("--min-dem-coverage", type=float, default=1.0, metavar="FRACTION",
                   help="required fraction (0-1) of every tile covered by real DEM data (see build-region)")
    p.add_argument("--region-keys", metavar="KEYS", help="comma-separated region keys (see build-region)")
    p.add_argument("--water-polygons", metavar="SHP", help="sea polygons (see build-region)")
    p.add_argument("--no-ground", action="store_true", help="leave out ground.bin")
    p.set_defaults(func=_cmd_build_tiles)

    cli_catalogue.register(sub)
    cli_cdn.register(sub, _int_range)
    cli_world.register(sub)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
