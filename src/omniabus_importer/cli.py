"""Command-line front end. Thin wrapper around the library — a GUI can call the same functions."""

from __future__ import annotations

import argparse
import sys

from . import __version__, cli_catalogue
from .elevation import ElevationModel, profile_along
from .extract import extract_bbox
from .heightfield import HeightRangeError
from .tile_build import DemCoverageError, TileConfig, build_tile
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


def _cmd_build_tile(args: argparse.Namespace) -> int:
    routes = find_routes(args.pbf, args.ref, operator=args.operator)
    min_lon = min(r.bounds()[0] for r in routes)
    min_lat = min(r.bounds()[1] for r in routes)
    max_lon = max(r.bounds()[2] for r in routes)
    max_lat = max(r.bounds()[3] for r in routes)
    # Margin in degrees (~args.margin metres).
    dlat = args.margin / 111_320.0
    dlon = dlat / max(0.1, __import__("math").cos(__import__("math").radians((min_lat + max_lat) / 2)))
    if not 0.0 <= args.min_dem_coverage <= 1.0:
        print("error: --min-dem-coverage must be within 0..1", file=sys.stderr)
        return 2
    cfg = TileConfig(tile_id=args.id, name=args.name or "", pbf=args.pbf, dem=args.dem,
                     min_dem_coverage=args.min_dem_coverage,
                     bounds=(min_lon - dlon, min_lat - dlat, max_lon + dlon, max_lat + dlat))
    try:
        stats = build_tile(cfg, routes, args.out, progress=lambda m: print(m, file=sys.stderr))
    except DemCoverageError as e:
        print(f"error: {e} (see --min-dem-coverage)", file=sys.stderr)
        return 2
    except HeightRangeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"tile {args.id} -> {args.out}: {stats}")
    return 0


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

    p = sub.add_parser("build-tile", help="build a v0 tile around one or more transit lines")
    p.add_argument("--pbf", required=True)
    p.add_argument("--dem", required=True, help="bare-earth elevation raster covering the area")
    p.add_argument("--ref", required=True, nargs="+")
    p.add_argument("--operator")
    p.add_argument("--id", required=True, help="tile id, e.g. linz38-dev")
    p.add_argument("--name", help="region name for the place search, e.g. 'Linz'")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--min-dem-coverage", type=float, default=1.0, metavar="FRACTION",
                   help="required fraction (0-1) of the tile covered by real DEM data; default 1 = fail if any "
                        "part is outside the raster or nodata; lower values fill the gap with the nearest valid "
                        "height and warn (0 = accept any partial coverage; no coverage at all always fails)")
    p.add_argument("--margin", type=float, default=300.0, help="metres around the lines")
    p.set_defaults(func=_cmd_build_tile)

    cli_catalogue.register(sub)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
