#!/usr/bin/env python3
"""Sources job of build-tiles.yml (ADR 0019 §3.2): download every distinct input once.

    python3 ci/sources_build.py --plan PLAN.json --out DIR [--osm-updates]

Downloads each OSM extract the plan names (checked against the md5 the plan saw: a different
md5 means the extract was updated in between — run again) and each geoid (sha256-pinned; from
the DEM mirror of ci/dem-mirror.json first, docs/dem-mirror.md).
Writes DIR/osm/<n>.osm.pbf, DIR/geoid/<file>, DIR/extracts.json (URL -> file) and
DIR/inputs.json: the plan's inputs per area with the sha256 and snapshot of every extract
(recorded in the index `builds` entry and the ODbL release note).

--osm-updates brings every extract up to date with the minutely diffs openstreetmap.fr publishes
for the same region: the extracts themselves are only renewed every other night. The record then
holds the sha256 and snapshot of the updated file, next to the md5 of the extract it started from.
"""

from __future__ import annotations

import argparse
import email.utils
import hashlib
import json
import shutil
import sys
from pathlib import Path

import osmium
from build_curated import fetch
from osmium.replication.server import ReplicationServer

from omniabus_importer.catalogue_scan import snapshot_of
from omniabus_importer.dem_mirror import DemMirror

ROOT = Path(__file__).resolve().parents[1]
MAX_DIFF_KB = 1 << 20  # 1 GB of diffs in memory; two days of a region are a few MB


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


def updates_url(extract_url: str) -> str:
    """Minutely replication directory of an openstreetmap.fr extract (same path, other tree)."""
    base, end = "https://download.openstreetmap.fr/", ".osm.pbf"
    if not (extract_url.startswith(base + "extracts/") and extract_url.endswith(end)):
        raise SystemExit(f"error: --osm-updates knows only extracts of {base}extracts/, not {extract_url}")
    return base + "replication/" + extract_url[len(base + "extracts/"):-len(end)] + "/minute"


def apply_updates(pbf: Path, url: str, server_type=ReplicationServer) -> None:
    """Bring `pbf` up to date in place with the diffs at `url`. All or nothing: a download that
    stops half-way is an error, never a silently older file."""
    seq = osmium.FileProcessor(str(pbf)).header.get("osmosis_replication_sequence_number")
    if not seq:
        raise SystemExit(f"error: {pbf.name} has no replication sequence number, cannot be updated")
    with server_type(url) as server:
        state = server.get_state_info()
        if state is None:
            raise SystemExit(f"error: no replication state at {url}")
        if state.sequence <= int(seq):
            print(f"{url}: already up to date at {seq}", file=sys.stderr)
            return
        new = pbf.with_name("updated-" + pbf.name)
        new.unlink(missing_ok=True)  # left by an incomplete run; pyosmium does not overwrite
        stamp = f"{state.timestamp:%Y-%m-%dT%H:%M:%SZ}"
        # The header timestamp is the recorded snapshot: set here, because pyosmium silently leaves
        # it out when its own second look at the state file fails.
        got = server.apply_diffs_to_file(str(pbf), str(new), int(seq) + 1, max_size=MAX_DIFF_KB,
                                         end_id=state.sequence,
                                         extra_headers={"osmosis_replication_timestamp": stamp})
        if got is None or got[0] < state.sequence:
            raise SystemExit(f"error: {url}: updates {seq} -> {state.sequence} incomplete (got {got}): run again")
    new.replace(pbf)
    print(f"{url}: updated {seq} -> {got[0]} ({stamp})", file=sys.stderr)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mirror", default=str(ROOT / "ci" / "dem-mirror.json"),
                    help='DEM mirror manifest for the geoids ("" = fetch them from their URLs only)')
    ap.add_argument("--mirror-base", default="", help="mirror base URL instead of the manifest's")
    ap.add_argument("--osm-updates", action="store_true",
                    help="apply the minutely updates of openstreetmap.fr to the extracts")
    a = ap.parse_args(argv)
    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    out = Path(a.out)
    md5_seen = {o["url"]: o["md5"] for inp in plan["inputs"].values() for o in inp["osm"]}
    files, facts = {}, {}
    mirror = (DemMirror.load(a.mirror, out / ".dem-mirror", a.mirror_base or None,
                             progress=lambda m: print(m, file=sys.stderr)) if a.mirror else None)
    for n, url in enumerate(plan["extracts"]):
        dst = out / "osm" / f"{n}.osm.pbf"
        _final, md5, modified = fetch(url, dst, "md5")
        if md5 != md5_seen[url]:
            raise SystemExit(f"error: {url} changed since the plan (md5 {md5}, plan saw {md5_seen[url]}): run again")
        if a.osm_updates:
            apply_updates(dst, updates_url(url))
        files[url] = dst.relative_to(out).as_posix()
        facts[url] = {"sha256": _sha256(dst), "snapshot": snapshot(dst, modified)}
    for name, g in plan["geoids"].items():
        dst = out / "geoid" / Path(g["url"]).name
        mirrored = mirror.file(g["url"], g["sha256"]) if mirror else None
        if mirrored is not None:  # verified against the pinned sha256
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(mirrored, dst)
            print(f"geoid {name}: from the DEM mirror", file=sys.stderr)
        else:
            _f, got, _m = fetch(g["url"], dst, "sha256")
            if got != g["sha256"]:
                raise SystemExit(f"error: sha256 of geoid {name} is {got}, expected {g['sha256']}")
        files[name] = dst.relative_to(out).as_posix()
    inputs = {aid: {**inp, "osm": [{**o, **facts[o["url"]]} for o in inp["osm"]]}
              for aid, inp in plan["inputs"].items()}
    (out / "inputs.json").write_text(json.dumps(inputs, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    shutil.rmtree(out / ".dem-mirror", ignore_errors=True)  # not part of the sources artifact
    (out / "extracts.json").write_text(json.dumps(files, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"sources: {len(plan['extracts'])} extracts, {len(plan['geoids'])} geoids -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
