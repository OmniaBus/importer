"""CLI for the line catalogue (ADR 0017 §1): `catalogue-scan` and `catalogue`."""

from __future__ import annotations

import argparse
import contextlib
import re
import sys
import tempfile

from .catalogue import CatalogueError, build_catalogue, write_catalogue
from .catalogue_scan import DEFAULT_MODES, ScanError, read_scan, scan_extract, write_scan
from .climb import DEM_RESOLUTION_M, ClimbDem


def _progress(m: str) -> None:
    print(m, file=sys.stderr)


def _cmd_scan(args: argparse.Namespace) -> int:
    scan = scan_extract(args.pbf, modes=args.modes, progress=_progress)
    write_scan(scan, args.out)
    print(f"wrote {args.out}: {len(scan['routes'])} routes, {len(scan['masters'])} route masters, "
          f"{len(scan['places'])} stops, {len(scan['regions'])} admin regions "
          f"({len(scan['skipped_regions'])} boundaries not closed, skipped)")
    return 0


def _cmd_catalogue(args: argparse.Namespace) -> int:
    with contextlib.ExitStack() as stack:  # the default mirror cache is removed afterwards
        return _catalogue(args, stack)


def _catalogue(args: argparse.Namespace, stack: contextlib.ExitStack) -> int:
    if args.country is not None and not re.fullmatch(r"[A-Za-z]{2}", args.country):
        print("error: --country must be a two-letter ISO 3166-1 code", file=sys.stderr)
        return 2
    if (args.dem_mirror_only or args.dem_mirror_base or args.dem_mirror_cache) and not args.dem_mirror:
        print("error: --dem-mirror-only, --dem-mirror-base and --dem-mirror-cache need --dem-mirror", file=sys.stderr)
        return 2
    try:
        scans = [read_scan(p) for p in args.scan or []]
        scans += [scan_extract(p, modes=args.modes, progress=_progress) for p in args.pbf or []]
        mirror = None
        if args.dem and args.dem_mirror:
            from .dem_mirror import DemMirror
            cache = args.dem_mirror_cache or stack.enter_context(tempfile.TemporaryDirectory(prefix="omniabus-dem-mirror-"))
            mirror = DemMirror.load(args.dem_mirror, cache, args.dem_mirror_base, progress=_progress)
        dem = (ClimbDem(args.dem, args.dem_resolution, progress=_progress, mirror=mirror,
                        fallback=not args.dem_mirror_only) if args.dem else None)
        cat = build_catalogue(scans, snapshot=args.snapshot, fallback_cc=args.country, dem=dem)
    except (CatalogueError, ScanError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    write_catalogue(cat, args.out)
    print(f"catalogue {cat.snapshot} -> {args.out}: {cat.line_count} lines")
    print(f"  stop_m and run_s for {cat.timed} of {cat.variant_count} variants (the others have a gap, fewer than two "
          "stops, or stops away from the route or against its direction)")
    if args.dem:
        print(f"  climb_m for {cat.climbed} of {cat.variant_count} variants (the others have no ways or leave the terrain)")
    if cat.skipped_unknown:
        print(f"  left out {cat.skipped_unknown} lines without a known country (see --country)")
    for c in cat.countries:
        print(f"  {c['cc']} {c['name'] or '?'}: {c['lines']} lines, {c['size']} bytes zstd "
              f"({c['raw_size']} raw) {c['file']}")
    return 0


def register(sub) -> None:
    p = sub.add_parser("catalogue-scan", help="scan one OSM extract for the line catalogue (first pass)")
    p.add_argument("--pbf", required=True, help="OpenStreetMap extract (.osm.pbf)")
    p.add_argument("--out", required=True, help="scan file to write (.scan.json.zst)")
    p.add_argument("--modes", nargs="+", default=list(DEFAULT_MODES), help="route modes (default: bus trolleybus)")
    p.set_defaults(func=_cmd_scan)

    p = sub.add_parser("catalogue", help="build the line catalogue from extracts and/or scans (ADR 0017)")
    p.add_argument("--pbf", nargs="+", help="OSM extracts of one snapshot (scanned in-process)")
    p.add_argument("--scan", nargs="+", help="scan files written by catalogue-scan")
    p.add_argument("--out", required=True, help="output directory (= CDN prefix catalogue/<major>/)")
    p.add_argument("--snapshot", help="OSM snapshot id; default: replication timestamp of the extracts")
    p.add_argument("--country",
                   help="country code for stops outside every complete country boundary; without it, lines "
                        "with no known country are left out")
    p.add_argument("--modes", nargs="+", default=list(DEFAULT_MODES), help="route modes for --pbf")
    p.add_argument("--dem", nargs="+",
                   help="terrain rasters (local files or GDAL paths such as /vsicurl/https://...; the first one with "
                        "data wins) for the variants' climb_m; without them no climb_m is written")
    p.add_argument("--dem-resolution", type=float, default=DEM_RESOLUTION_M,
                   help=f"metres the terrain is averaged to for the climb (default {DEM_RESOLUTION_M:g})")
    p.add_argument("--dem-mirror", metavar="MANIFEST",
                   help="DEM mirror manifest (ci/dem-mirror.json): climb reads come from the mirror first")
    p.add_argument("--dem-mirror-base", metavar="URL", help="mirror base URL instead of the manifest's")
    p.add_argument("--dem-mirror-cache", metavar="DIR", help="where fetched mirror objects are kept")
    p.add_argument("--dem-mirror-only", action="store_true",
                   help="skip rasters the mirror does not hold instead of reading them (their variants get no climb_m)")
    p.set_defaults(func=_cmd_catalogue)
