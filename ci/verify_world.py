#!/usr/bin/env python3
"""Walk the published world data the way the game does and check every hash.

    python3 ci/verify_world.py BASE [--generation N] [--only-new DIR]   index-1 (ADR 0019)
    python3 ci/verify_world.py BASE --legacy [--major 1] [--release N]   frozen world-1 chain (ADR 0016)

BASE is a local bucket directory (a dry run into a local rclone remote) or an https base URL
such as https://cdn.omniabus.org/. The default follows latest/index-1.json (the head) → tile
index → every tile part, the catalogue, the overview and the attribution, and checks size +
sha256 of each (`world_index.verify`). `--legacy` (implied by `--release`) follows
latest/world-<major>.json → release index → region manifests → parts instead. Exit 1 on the
first mismatch or missing object.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

# Standard library only: the publish job runs this without installing the importer (no
# third-party code next to the CDN credentials). The index walk is this repository's own
# world_index module, which needs nothing else.
ROOT = Path(__file__).resolve().parents[1]
USER_AGENT = "omniabus-importer-ci (+https://github.com/OmniaBus/importer)"


def _reader(base: str):
    if base.startswith("https://"):
        base = base if base.endswith("/") else base + "/"

        def read(key: str, fresh: bool = False) -> bytes:
            # The mutable pointer gets a unique query string: an edge cache (or a cached 404
            # from before the first publish) must not answer for it right after the switch.
            url = base + key + (f"?v={uuid.uuid4().hex}" if fresh else "")
            for attempt in range(1, 5):
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Cache-Control": "no-cache"})
                try:
                    with urllib.request.urlopen(req, timeout=60) as r:
                        return r.read()
                except (urllib.error.URLError, http.client.HTTPException, OSError) as e:
                    if attempt == 4:
                        raise SystemExit(f"error: {base + key}: {e}") from None
                    time.sleep(10 * attempt)
        return read
    root = Path(base)

    def read_local(key: str, fresh: bool = False) -> bytes:
        try:
            return (root / key).read_bytes()
        except OSError as e:
            raise SystemExit(f"error: {key}: {e}") from None
    return read_local


def _get(read, key: str, sha: str, size: int) -> bytes:
    data = read(key)
    if len(data) != size or hashlib.sha256(data).hexdigest() != sha:
        raise SystemExit(f"error: {key} does not match its size/sha256")
    return data


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("base")
    ap.add_argument("--major", type=int, default=1)
    ap.add_argument("--release", type=int, help="expected release number (implies --legacy)")
    ap.add_argument("--legacy", action="store_true", help="walk the frozen world-1 release chain")
    ap.add_argument("--generation", type=int, help="expected head generation (index-1)")
    ap.add_argument("--only-new", metavar="DIR",
                    help="index-1: check the bytes only of the objects staged in DIR (a publish's out/cdn) "
                         "plus the index files; the upload step already checked that the rest exists")
    a = ap.parse_args()
    if not (a.legacy or a.release is not None):
        sys.path.insert(0, str(ROOT / "src"))
        from omniabus_importer import world_index as wi
        try:
            only = None
            if a.only_new:
                root = Path(a.only_new)
                only = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
            s = wi.verify(wi.make_reader(a.base), generation=a.generation, only=only, progress=print)
        except wi.WorldError as e:
            raise SystemExit(f"error: {e}") from None
        print(f"generation {s['generation']} OK")
        return 0
    read = _reader(a.base)
    m = a.major
    head = json.loads(read(f"latest/world-{m}.json", fresh=True))
    if head.get("format") != "head-v0" or head.get("major") != m:
        raise SystemExit("error: the pointer is not a head-v0 of this major")
    if a.release is not None and head.get("release") != a.release:
        raise SystemExit(f"error: live release is {head.get('release')}, expected {a.release}")
    ri = head["release_index"]
    index = json.loads(_get(read, f"releases/{m}/{ri['sha256']}.json", ri["sha256"], ri["size"]))
    if index.get("format") != "release-v0" or index.get("release") != head["release"]:
        raise SystemExit("error: release index does not match the head")
    att = index["attribution"]
    _get(read, f"sources/world/{m}/{index['release']}/attribution.json", att["sha256"], att["size"])
    for cell, ref in index["regions"].items():
        parts = 0
        manifest = json.loads(_get(read, f"manifests/{m}/{cell}/{ref['sha256']}.json", ref["sha256"], ref["size"]))
        for key, tile in manifest["tiles"].items():
            for p in tile["parts"].values():
                _get(read, f"tiles/{m}/{key}/{p['sha256']}.{p['file']}", p["sha256"], p["size"])
                parts += 1
        print(f"region {manifest.get('id')} ({cell}): {len(manifest['tiles'])} tiles, {parts} parts verified")
    print(f"release {index['release']} OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
