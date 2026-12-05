"""Command-line front end. Thin wrapper around the library — a GUI can call the same functions."""

from __future__ import annotations

import argparse
import sys

from . import __version__, cli_catalogue, cli_cdn
from .elevation import ElevationModel, profile_along
from .extract import extract_bbox
from .grid import TileId
from .heightfield import HeightRangeError
from .tile_build import (MAX_TILES, MAX_ZOOM, MIN_ZOOM, DemCoverageError, RegionConfig, RegionError, build_region,
                         region_tiles_for_routes)
from .osm_routes import RouteNotFound, find_routes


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
    except (HeightRangeError, RegionError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"region {args.id} ({len(tiles)} tiles) -> {args.out}: {stats}")
    if stats.get("ground_unmatched") or stats.get("ground_missing") or stats.get("ground_invalid_faces"):
        print(f"warning: ground.bin: {stats.get('ground_unmatched', 0)} tile-edge vertices moved to a far edge point, "
              f"{stats.get('ground_missing', 0)} edge points used by no face, "
              f"{stats.get('ground_invalid_faces', 0)} invalid faces (see the tile log lines)", file=sys.stderr)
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

    p = sub.add_parser("build-region", help="build the z14 tiles (format 0.8) around one or more transit lines")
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
    p.add_argument("--ground-tile", type=_tile_id, action="append", default=[], metavar="Z/X/Y",
                   help="write ground.bin only for this tile (repeatable; default: every tile)")
    p.add_argument("--ground-preview", action="store_true",
                   help="debug: draw the ground tiles' reference ground mesh instead of their road meshes and "
                        "sink their heightfield under it, so a game without ground.bin support shows it")
    p.set_defaults(func=_cmd_build_region)

    cli_catalogue.register(sub)
    cli_cdn.register(sub, _int_range)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
