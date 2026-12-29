"""CLI for world releases on the CDN (ADR 0016/0017): `dem-window`, `dem-mirror` and `cdn-release`."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import tempfile
import tomllib
from pathlib import Path

from .cdn_release import DEFAULT_BASE_URL, ReleaseError, package_release
from .dem_mirror import BLOCK_PX, DemMirror, DemMirrorError, DemMirrorMiss, build_windows, empty_manifest, \
    load_manifest, prove, seed
from .dem_window import DEFAULT_MARGIN_M, DemWindowError, cut_dem_window, synthetic_window
from .grid import TileId
from .osm_routes import RouteNotFound, find_routes
from .tile_build import MAX_TILES, MAX_ZOOM, MIN_ZOOM, RegionError, region_tiles_for_routes


def _progress(m: str) -> None:
    print(m, file=sys.stderr)


def _cmd_dem_window(args: argparse.Namespace) -> int:
    with contextlib.ExitStack() as stack:  # the default mirror cache is removed afterwards
        return _dem_window(args, stack)


def _dem_window(args: argparse.Namespace, stack: contextlib.ExitStack) -> int:
    try:
        if args.tiles:
            tiles = [TileId.parse(t) for t in args.tiles]
        elif args.pbf and args.ref:
            routes = find_routes(args.pbf, args.ref, operator=args.operator)
            tiles = region_tiles_for_routes(routes, args.zoom, args.buffer_tiles, args.max_tiles)
        else:
            print("error: give --tile, or --pbf and --ref", file=sys.stderr)
            return 2
        if (args.mirror_only or args.mirror_base or args.mirror_cache) and not args.mirror:
            print("error: --mirror-only, --mirror-base and --mirror-cache need --mirror", file=sys.stderr)
            return 2
        if args.mirror:
            cache = args.mirror_cache or stack.enter_context(tempfile.TemporaryDirectory(prefix="omniabus-dem-mirror-"))
            mirror = DemMirror.load(args.mirror, cache, args.mirror_base, progress=_progress)
        else:
            mirror = None
        try:
            if args.synthetic_if_unmirrored and mirror is None:
                raise DemMirrorMiss("no mirror")
            info = cut_dem_window(args.src, tiles, args.out, margin_m=args.margin, progress=_progress,
                                  mirror=mirror, fallback=not (args.mirror_only or args.synthetic_if_unmirrored))
        except DemMirrorMiss as e:
            if not args.synthetic_if_unmirrored:
                raise
            # GitHub annotation (plain text elsewhere): the dry run is on made-up terrain.
            print(f"::warning title=Synthetic terrain::{e}; this build uses made-up terrain, the DEM sources "
                  "were not read (--synthetic-if-unmirrored)")
            info = synthetic_window(tiles, args.out, margin_m=args.margin)
    except RouteNotFound as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except DemMirrorMiss as e:
        print(f"error: {e} (--mirror-only)", file=sys.stderr)
        return 3
    except DemMirrorError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except (RegionError, DemWindowError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"wrote {args.out}: {info['width']} x {info['height']} px ({info['crs']}) for {len(tiles)} tiles, "
          f"{info['covered_fraction'] * 100:.1f} % covered"
          + (f", {info['mirrored']} of {len(args.src)} source(s) from the mirror" if args.mirror else "")
          + (", SYNTHETIC terrain" if info.get("synthetic") else ""))
    return 0


def _climb_sources(path: str | None) -> list[str]:
    if not path:
        return []
    cfg = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    return [src for c in cfg.get("country", []) for src in c.get("dem", [])]


def _cmd_dem_mirror(args: argparse.Namespace) -> int:
    try:
        manifest = load_manifest(args.manifest) if args.manifest else empty_manifest()
        areas = [a.strip() for a in args.areas.split(",") if a.strip()]
        windows = build_windows(args.areas_config, areas) if areas else []
        files = {}
        if args.areas_config and not args.no_geoids:
            from .build_plan import load_areas
            files = {g["url"]: g["sha256"] for g in load_areas(args.areas_config).geoids.values()}
        climb = _climb_sources(args.catalogue)
        if args.action == "prove":
            if not args.base:
                print("error: prove needs --base (the mirror to compare, e.g. file:///…/cdn/)", file=sys.stderr)
                return 2
            recs = prove(manifest, args.base, args.out, windows, climb, progress=_progress)
            Path(args.out, "prove.json").write_text(json.dumps(recs, indent=1) + "\n", encoding="utf-8")
            bad = [r["read"] for r in recs if not r["same"]]
            if not windows and not climb:
                print("prove: no windows or climb reads requested (files are checked against their pins)")
                return 0
            print(f"prove: {len(recs) - len(bad)} of {len(recs)} reads identical"
                  + (f"; DIFFERENT: {', '.join(bad)}" if bad else ""))
            if not recs and (windows or climb):
                return 1
            return 1 if bad else 0
        r = seed(args.out, manifest, windows, climb, files=files, block_px=args.block_px, progress=_progress,
                 count_only=args.action == "plan")
    except (DemMirrorError, DemWindowError, OSError, ValueError, tomllib.TOMLDecodeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    st = r["stats"]
    if args.action == "plan":
        for src, n in sorted(st["needed"].items()):
            print(f"{src}: {n['blocks']} blocks needed, {n['new']} not mirrored yet")
        print(f"plan: {len(windows)} build windows, {len(climb)} climb rasters, {len(files)} files")
        return 0
    Path(args.out, "seed.json").write_text(json.dumps(st, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"seed -> {args.out}: {st['blocks_new']} new blocks ({st['blocks_empty']} empty), {st['climb_new']} climb "
          f"reads, {st['files_new']} files, {st['bytes_new'] / 1e6:.0f} MB new, {st['bytes_total'] / 1e6:.0f} MB "
          f"mirrored in all; manifest {st['manifest_sha256']}")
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
    p.add_argument("--mirror", metavar="MANIFEST",
                   help="DEM mirror manifest (ci/dem-mirror.json): read mirrored windows from the mirror first")
    p.add_argument("--mirror-base", metavar="URL", help="mirror base URL instead of the manifest's (file:// works)")
    p.add_argument("--mirror-cache", metavar="DIR", help="where fetched mirror objects are kept (default: a temp dir)")
    p.add_argument("--mirror-only", action="store_true",
                   help="never read a source the mirror cannot serve (exit 3 instead)")
    p.add_argument("--synthetic-if-unmirrored", action="store_true",
                   help="never read the sources: where the mirror (if any) lacks the window, write synthetic "
                        "terrain (pull-request dry runs)")
    p.set_defaults(func=_cmd_dem_window)

    p = sub.add_parser("dem-mirror", help="seed, size or prove the DEM mirror (docs/dem-mirror.md)")
    p.add_argument("action", choices=("plan", "seed", "prove"),
                   help="plan: count the blocks (headers only); seed: read new objects into OUT; "
                        "prove: compare reads from the sources with reads from the mirror at --base")
    p.add_argument("--manifest", help="current mirror manifest (default: an empty one)")
    p.add_argument("--areas-config", default="ci/build-areas.toml", help="build areas (default ci/build-areas.toml)")
    p.add_argument("--areas", default="", help='comma-separated area ids, or "all" (their tile builds\' windows)')
    p.add_argument("--catalogue", help="catalogue.toml: mirror the climb reads of its rasters")
    p.add_argument("--no-geoids", action="store_true", help="do not mirror the geoids of --areas-config")
    p.add_argument("--block-px", type=int_range(256, 20000), default=BLOCK_PX, metavar="N")
    p.add_argument("--base", nargs="+", metavar="URL",
                   help="prove: mirror base URL(s), tried in order (e.g. file:///…/cdn/ of a seed, then the CDN)")
    p.add_argument("--out", required=True, help="output directory")
    p.set_defaults(func=_cmd_dem_mirror)

    p = sub.add_parser("cdn-release", help="package built regions as a world release in the CDN layout (ADR 0016)")
    p.add_argument("--region", required=True, nargs="+", help="region directories written by build-region")
    p.add_argument("--release", required=True, type=int_range(1, 2_000_000_000), help="data release number")
    p.add_argument("--out", required=True, help="empty output directory (cdn/, release.json, release.objects)")
    p.add_argument("--sources", nargs="+", metavar="DIR",
                   help="directories holding the build inputs the manifests name (OSM extract, DEM, geoid)")
    p.add_argument("--base-url", default=DEFAULT_BASE_URL, help=f"CDN base URL (default {DEFAULT_BASE_URL})")
    p.add_argument("--commit", help="importer commit for the release note")
    p.set_defaults(func=_cmd_cdn_release)
