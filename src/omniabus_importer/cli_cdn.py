"""CLI for world releases on the CDN (ADR 0016/0017): `dem-window` and `cdn-release`."""

from __future__ import annotations

import argparse
import sys

from .cdn_release import DEFAULT_BASE_URL, ReleaseError, package_release
from .dem_window import DEFAULT_MARGIN_M, DemWindowError, cut_dem_window
from .grid import TileId
from .osm_routes import RouteNotFound, find_routes
from .tile_build import MAX_TILES, MAX_ZOOM, MIN_ZOOM, RegionError, region_tiles_for_routes


def _progress(m: str) -> None:
    print(m, file=sys.stderr)


def _cmd_dem_window(args: argparse.Namespace) -> int:
    try:
        if args.tiles:
            tiles = [TileId.parse(t) for t in args.tiles]
        elif args.pbf and args.ref:
            routes = find_routes(args.pbf, args.ref, operator=args.operator)
            tiles = region_tiles_for_routes(routes, args.zoom, args.buffer_tiles, args.max_tiles)
        else:
            print("error: give --tile, or --pbf and --ref", file=sys.stderr)
            return 2
        info = cut_dem_window(args.src, tiles, args.out, margin_m=args.margin, progress=_progress)
    except RouteNotFound as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except (RegionError, DemWindowError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"wrote {args.out}: {info['width']} x {info['height']} px ({info['crs']}) for {len(tiles)} tiles, "
          f"{info['covered_fraction'] * 100:.1f} % covered")
    return 0


def _cmd_cdn_release(args: argparse.Namespace) -> int:
    try:
        info = package_release(args.region, args.release, args.out, source_dirs=args.sources or [],
                               base_url=args.base_url, commit=args.commit, progress=_progress)
    except ReleaseError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"release {info['release']} ({', '.join(info['regions'])}) -> {args.out}: {info['objects']} objects, "
          f"{info['bytes']} bytes, release index {info['release_index_sha256']}")
    return 0


def register(sub, int_range) -> None:
    p = sub.add_parser("dem-window", help="cut the DEM window of a region out of large or remote rasters")
    p.add_argument("--tile", dest="tiles", nargs="+", metavar="Z/X/Y", help="the tiles to cover (instead of lines)")
    p.add_argument("--pbf", help="OpenStreetMap extract (.osm.pbf) with the lines")
    p.add_argument("--ref", nargs="+")
    p.add_argument("--operator")
    p.add_argument("--zoom", type=int_range(MIN_ZOOM, MAX_ZOOM), default=14)
    p.add_argument("--buffer-tiles", type=int_range(0, 8), default=1, metavar="N")
    p.add_argument("--max-tiles", type=int_range(1, 4096), default=MAX_TILES, metavar="N")
    p.add_argument("--src", required=True, nargs="+",
                   help="DEM rasters of one grid, local or GDAL virtual (/vsicurl/https://…); first wins")
    p.add_argument("--margin", type=float, default=DEFAULT_MARGIN_M, metavar="METRES",
                   help=f"margin around the tiles (default {DEFAULT_MARGIN_M:g} m)")
    p.add_argument("--out", required=True, help="GeoTIFF to write")
    p.set_defaults(func=_cmd_dem_window)

    p = sub.add_parser("cdn-release", help="package built regions as a world release in the CDN layout (ADR 0016)")
    p.add_argument("--region", required=True, nargs="+", help="region directories written by build-region")
    p.add_argument("--release", required=True, type=int_range(1, 2_000_000_000), help="data release number")
    p.add_argument("--out", required=True, help="empty output directory (cdn/, release.json, release.objects)")
    p.add_argument("--sources", nargs="+", metavar="DIR",
                   help="directories holding the build inputs the manifests name (OSM extract, DEM, geoid)")
    p.add_argument("--base-url", default=DEFAULT_BASE_URL, help=f"CDN base URL (default {DEFAULT_BASE_URL})")
    p.add_argument("--commit", help="importer commit for the release note")
    p.set_defaults(func=_cmd_cdn_release)
