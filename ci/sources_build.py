#!/usr/bin/env python3
"""Sources job of build-tiles.yml (ADR 0019 §3.2): download every distinct input once.

    python3 ci/sources_build.py --plan PLAN.json --out DIR

Downloads each OSM extract the plan names (checked against the md5 the plan saw: a different
md5 means the extract was updated in between — run again) and each geoid (sha256-pinned).
Writes DIR/osm/<n>.osm.pbf, DIR/geoid/<file>, DIR/extracts.json (URL -> file) and
DIR/inputs.json: the plan's inputs per area with the sha256 and snapshot of every extract
(recorded in the index `builds` entry and the ODbL release note).
"""

from __future__ import annotations

import argparse
import email.utils
import hashlib
import json
import sys
from pathlib import Path

from build_curated import fetch

from omniabus_importer.catalogue_scan import snapshot_of


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot(pbf: Path, last_modified: str | None) -> str:
    """OSM snapshot id (YYYYMMDDTHHMMSSZ): the replication timestamp in the PBF header, else
    the Last-Modified header of the download, else "unknown"."""
    s = snapshot_of(str(pbf))
    if s:
        return s
    if last_modified:
        try:
            return email.utils.parsedate_to_datetime(last_modified).strftime("%Y%m%dT%H%M%SZ")
        except (TypeError, ValueError):
            pass
    return "unknown"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    out = Path(a.out)
    md5_seen = {o["url"]: o["md5"] for inp in plan["inputs"].values() for o in inp["osm"]}
    files, facts = {}, {}
    for n, url in enumerate(plan["extracts"]):
        dst = out / "osm" / f"{n}.osm.pbf"
        _final, md5, modified = fetch(url, dst, "md5")
        if md5 != md5_seen[url]:
            raise SystemExit(f"error: {url} changed since the plan (md5 {md5}, plan saw {md5_seen[url]}): run again")
        files[url] = dst.relative_to(out).as_posix()
        facts[url] = {"sha256": _sha256(dst), "snapshot": snapshot(dst, modified)}
    for name, g in plan["geoids"].items():
        dst = out / "geoid" / Path(g["url"]).name
        _f, got, _m = fetch(g["url"], dst, "sha256")
        if got != g["sha256"]:
            raise SystemExit(f"error: sha256 of geoid {name} is {got}, expected {g['sha256']}")
        files[name] = dst.relative_to(out).as_posix()
    inputs = {aid: {**inp, "osm": [{**o, **facts[o["url"]]} for o in inp["osm"]]}
              for aid, inp in plan["inputs"].items()}
    (out / "inputs.json").write_text(json.dumps(inputs, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (out / "extracts.json").write_text(json.dumps(files, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"sources: {len(plan['extracts'])} extracts, {len(plan['geoids'])} geoids -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
