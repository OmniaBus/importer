"""CLI for the world index on the CDN (ADR 0019): planning, publishing, verifying, fixtures."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import __version__, build_plan as bp, world_index as wi, world_publish as wp
from .tile_build import ATTRIBUTION_OSM

DEFAULT_COMPAT = Path(__file__).resolve().parents[2] / "ci" / "compat.toml"


def _progress(m: str) -> None:
    print(m, file=sys.stderr)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _compat(path: str | None) -> wi.Compat:
    p = Path(path) if path else DEFAULT_COMPAT
    if not p.is_file():
        raise wi.WorldError(f"no compat table at {p} (pass --compat ci/compat.toml)")
    return wi.load_compat(p)


def _report(plan: wp.Plan | None, out: str | None, what: str) -> int:
    if plan is None:
        print(f"{what}: nothing to publish")
        return 0
    if out:
        info = wp.write_plan(plan, out)
        print(f"{what}: generation {info['live_generation']} -> {info['generation']}, {len(plan.files)} new objects "
              f"staged in {out} ({json.dumps(plan.summary, sort_keys=True)})")
    return 0


def _run(fn) -> int:
    try:
        return fn()
    except (wi.WorldError, wp.PublishError, bp.PlanError, OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


def _cmd_fixture(a: argparse.Namespace) -> int:
    from .cdn_fixture import write_fixture

    def go():
        info = write_fixture(a.out, progress=_progress if a.verbose else None)
        for g, t in info["trees"].items():
            print(f"{a.out}/{g}: generation {t['generation']}, {t['tiles']} tiles, catalogue {t['catalogue']}, "
                  f"overview {t['overview']}")
        return 0
    return _run(go)


def _cmd_publish_local(a: argparse.Namespace) -> int:
    def go():
        root = Path(a.dir)
        read = wi.make_reader(str(root))
        compat = _compat(a.compat)
        generated = a.generated or _now()
        if a.region:
            first = wi.read_head(read) is None
            if first and root.is_dir() and any(root.iterdir()) and not a.first:
                raise wp.PublishError(f"{root} has no {wi.HEAD_KEY} but is not empty: is it the right directory? "
                                      "Pass --first to start a new tree there")
            regions = [wp.load_region(r, a.cc) for r in a.region]
            build = a.build_id or "b" + generated.replace("-", "").replace(":", "").replace("T", "-")[:15] + "-local"
            r = wp.apply_local(wp.prepare_build(read, regions, build_id=build, compat=compat, generated=generated,
                                                first=first, importer=f"{__version__}+local", progress=_progress),
                               root)
            print(f"{root}: generation {r['generation']} (build {build}), {r['new']} new objects")
        if a.catalogue:
            plan = wp.prepare_catalogue(read, a.catalogue, generated=generated, overview_dir=a.overview,
                                        compat=compat, attribution=[ATTRIBUTION_OSM], force=a.force)
            if plan is None:
                print(f"{root}: catalogue unchanged")
            else:
                r = wp.apply_local(plan, root)
                print(f"{root}: generation {r['generation']} (catalogue {plan.summary['snapshot']})")
        if a.retire:
            plan = wp.prepare_retire(read, wi.parse_range(a.retire), generated=generated, compat=compat)
            if plan is None:
                print(f"{root}: no listed tile in {a.retire}")
            else:
                r = wp.apply_local(plan, root)
                print(f"{root}: generation {r['generation']} (retired {len(plan.summary['retired'])} tiles)")
        if not (a.region or a.catalogue or a.retire):
            raise wp.PublishError("nothing to publish: give --region, --catalogue or --retire")
        s = wi.verify(read)
        print(f"{root}: verified generation {s['generation']}, {s['tiles']} tiles, {s['objects']} objects")
        return 0
    return _run(go)


def _cmd_plan_build(a: argparse.Namespace) -> int:
    def go():
        regions = [wp.load_region(r) for r in a.region]
        inputs = json.loads(Path(a.inputs).read_text("utf-8")) if a.inputs else {}
        plan = wp.prepare_build(wi.make_reader(a.live), regions, build_id=a.build_id, compat=_compat(a.compat),
                                generated=a.generated or _now(), inputs=inputs, importer=a.importer,
                                first=a.first, progress=_progress)
        return _report(plan, a.out, "build")
    return _run(go)


def _cmd_plan_catalogue(a: argparse.Namespace) -> int:
    def go():
        plan = wp.prepare_catalogue(wi.make_reader(a.live), a.catalogue, generated=a.generated or _now(),
                                    overview_dir=a.overview, compat=_compat(a.compat),
                                    attribution=[ATTRIBUTION_OSM], force=a.force)
        return _report(plan, a.out, "catalogue")
    return _run(go)


def _cmd_plan_retire(a: argparse.Namespace) -> int:
    def go():
        plan = wp.prepare_retire(wi.make_reader(a.live), wi.parse_range(a.range), generated=a.generated or _now(),
                                 compat=_compat(a.compat))
        return _report(plan, a.out, "retire")
    return _run(go)


def _cmd_verify(a: argparse.Namespace) -> int:
    def go():
        s = wi.verify(wi.make_reader(a.base), generation=a.generation, progress=_progress)
        print(f"generation {s['generation']} OK ({s['tiles']} tiles, {s['objects']} objects)")
        return 0
    return _run(go)


def _cmd_objects(a: argparse.Namespace) -> int:
    """Every key a head names (for the GC planner): one per line, prefixes end with '/'."""
    def go():
        data = Path(a.head).read_bytes()
        head = wi.check_head(wi.json_of(data, a.head))
        w = wi.walk(wi.make_reader(a.base), head, wi.head_key(wi.sha256(data)))
        sys.stdout.write("".join(k + "\n" for k in sorted(w.objects) + w.prefixes))
        return 0
    return _run(go)


def _cmd_overview(a: argparse.Namespace) -> int:
    from .overview import OverviewError, render
    try:
        idx = render(list(a.pbf), tuple(a.bbox), a.out, progress=_progress)
    except OverviewError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"overview -> {a.out}: " + ", ".join(f"z{z} {len(t)} tiles" for z, t in idx["levels"].items()))
    return 0


def register(sub) -> None:
    p = sub.add_parser("cdn-fixture", help="write the mini CDN fixture trees g1/g2/g3 for game tests (ADR 0019)")
    p.add_argument("out", help="empty output directory")
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(func=_cmd_fixture)

    p = sub.add_parser("publish-local", help="publish built regions / a catalogue into a local CDN tree "
                                             "(developer source, ADR 0019 §4.1)")
    p.add_argument("dir", help="local CDN tree (created if missing)")
    p.add_argument("--region", nargs="+", help="region directories written by build-region / build-tiles")
    p.add_argument("--cc", nargs="+", help="country codes of the regions (default: their chunk.json)")
    p.add_argument("--catalogue", help="catalogue directory written by `omniabus-import catalogue`")
    p.add_argument("--overview", help="overview directory written by `omniabus-import overview`")
    p.add_argument("--retire", metavar="RANGE", help="retire the listed tiles of 14/x0-x1/y0-y1")
    p.add_argument("--force", action="store_true", help="publish the catalogue even if its snapshot is live")
    p.add_argument("--first", action="store_true",
                   help="start a new tree in a non-empty directory without a head (a missing or empty one needs no flag)")
    p.add_argument("--build-id")
    p.add_argument("--generated", help="timestamp for the head (default: now)")
    p.add_argument("--compat", help=f"compat table (default {DEFAULT_COMPAT})")
    p.set_defaults(func=_cmd_publish_local)

    p = sub.add_parser("world-plan-build", help="stage the publish of built chunks against the live CDN")
    p.add_argument("--live", required=True, help="live CDN: https base URL or local tree")
    p.add_argument("--region", required=True, nargs="+")
    p.add_argument("--build-id", required=True)
    p.add_argument("--importer", required=True, help="importer version+commit for the index builds entry")
    p.add_argument("--inputs", help="JSON file: area id -> inputs (sources job)")
    p.add_argument("--first", action="store_true", help="nothing is live yet (the very first publish)")
    p.add_argument("--out", required=True, help="empty staging directory")
    p.add_argument("--generated")
    p.add_argument("--compat")
    p.set_defaults(func=_cmd_plan_build)

    p = sub.add_parser("world-plan-catalogue", help="stage a catalogue (+ overview) publish against the live CDN")
    p.add_argument("--live", required=True)
    p.add_argument("--catalogue", required=True)
    p.add_argument("--overview")
    p.add_argument("--force", action="store_true")
    p.add_argument("--out", required=True)
    p.add_argument("--generated")
    p.add_argument("--compat")
    p.set_defaults(func=_cmd_plan_catalogue)

    p = sub.add_parser("world-plan-retire", help="stage retiring a tile range against the live CDN")
    p.add_argument("--live", required=True)
    p.add_argument("--range", required=True, help="14/x0-x1/y0-y1")
    p.add_argument("--out", required=True)
    p.add_argument("--generated")
    p.add_argument("--compat")
    p.set_defaults(func=_cmd_plan_retire)

    p = sub.add_parser("world-verify", help="walk head -> index -> parts like the game and check every hash")
    p.add_argument("base", help="https base URL, file:// URL or local tree")
    p.add_argument("--generation", type=int)
    p.set_defaults(func=_cmd_verify)

    p = sub.add_parser("world-objects", help="list every key a head names (for the GC planner)")
    p.add_argument("base")
    p.add_argument("--head", required=True, help="head file (heads/1/<sha>.json)")
    p.set_defaults(func=_cmd_objects)

    p = sub.add_parser("overview", help="render the overview rasters (z6, z10) of OSM extracts")
    p.add_argument("--pbf", required=True, nargs="+", help="extracts drawn into the same rasters")
    p.add_argument("--bbox", type=float, nargs=4, required=True, metavar=("WEST", "SOUTH", "EAST", "NORTH"))
    p.add_argument("--out", required=True)
    p.set_defaults(func=_cmd_overview)
