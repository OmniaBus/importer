#!/usr/bin/env python3
"""Stage a world publish against the live CDN (ADR 0019 §1.3) — standard library only.

    python3 ci/world_stage.py build --live BASE --region DIR... --build-id ID --importer V
                                    [--inputs inputs.json] [--first] --out OUT
    python3 ci/world_stage.py catalogue --live BASE --catalogue DIR [--overview DIR] --out OUT
    python3 ci/world_stage.py retire --live BASE --range 14/x0-x1/y0-y1 --out OUT
    python3 ci/world_stage.py check-live --live BASE --plan OUT/plan.json [--head-file LIVE.json]

The publish jobs run this next to the CDN credentials, so it uses only the standard library
and this repository's own `world_index` / `world_publish` modules (no installed packages; zstd
via Python 3.14's `compression.zstd` or the `zstd` command). OUT gets cdn/ (new objects),
head/head.json, head.objects and plan.json (see world_publish.write_plan). Without anything to
publish (catalogue snapshot unchanged, no listed tile to retire) OUT stays absent and the
script prints "nothing to publish". `check-live` fails if the live generation is no longer the
one the plan was made against.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from omniabus_importer import world_index as wi  # noqa: E402
from omniabus_importer import world_publish as wp  # noqa: E402

ATTRIBUTION_OSM = "Map data © OpenStreetMap contributors, ODbL 1.0 (https://www.openstreetmap.org/copyright)"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("build", "catalogue", "retire", "check-live"):
        p = sub.add_parser(name)
        p.add_argument("--live", required=True, help="https base URL or local tree")
        if name != "check-live":
            p.add_argument("--out", required=True)
            p.add_argument("--compat", default=str(ROOT / "ci" / "compat.toml"))
            p.add_argument("--generated", default=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    b = sub.choices["build"]
    b.add_argument("--region", required=True, nargs="+")
    b.add_argument("--build-id", required=True)
    b.add_argument("--importer", required=True)
    b.add_argument("--inputs")
    b.add_argument("--first", action="store_true")
    c = sub.choices["catalogue"]
    c.add_argument("--catalogue", required=True)
    c.add_argument("--overview")
    c.add_argument("--force", action="store_true")
    sub.choices["retire"].add_argument("--range", required=True)
    sub.choices["check-live"].add_argument("--plan", required=True)
    sub.choices["check-live"].add_argument(
        "--head-file", help="the live pointer read from the bucket itself (rclone cat; empty file = no head) "
                            "instead of --live, so no edge cache can answer")
    a = ap.parse_args(argv)
    read = wi.make_reader(a.live)
    try:
        if a.cmd == "check-live":
            want = json.loads(Path(a.plan).read_text(encoding="utf-8"))["live_generation"]
            if a.head_file is not None:
                raw = Path(a.head_file).read_bytes()
                head = wi.check_head(wi.json_of(raw, a.head_file)) if raw.strip() else None
            else:
                head = wi.read_head(read)
            got = head["generation"] if head else None
            if got != want:
                raise wp.PublishError(f"the live generation is {got}, the plan was made against {want}: "
                                      "another publish ran in between; run this one again")
            print(f"live generation {got} as planned")
            return 0
        compat = wi.load_compat(a.compat)
        if a.cmd == "build":
            inputs = json.loads(Path(a.inputs).read_text(encoding="utf-8")) if a.inputs else {}
            plan = wp.prepare_build(read, [wp.load_region(r) for r in a.region], build_id=a.build_id,
                                    compat=compat, generated=a.generated, inputs=inputs, importer=a.importer,
                                    first=a.first, progress=lambda m: print(m, file=sys.stderr))
        elif a.cmd == "catalogue":
            plan = wp.prepare_catalogue(read, a.catalogue, generated=a.generated, overview_dir=a.overview,
                                        compat=compat, attribution=[ATTRIBUTION_OSM], force=a.force)
        else:
            plan = wp.prepare_retire(read, wi.parse_range(a.range), generated=a.generated, compat=compat)
    except (wi.WorldError, wp.PublishError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if plan is None:
        print(f"{a.cmd}: nothing to publish")
        return 0
    info = wp.write_plan(plan, a.out)
    print(f"{a.cmd}: generation {info['live_generation']} -> {info['generation']}, {len(plan.files)} new objects "
          f"staged in {a.out}")
    print(json.dumps(info["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
