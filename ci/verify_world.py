#!/usr/bin/env python3
"""Walk a published world release the way the game does and check every hash (ADR 0016 §6).

    python3 ci/verify_world.py BASE [--major 1] [--release N]

BASE is a local bucket directory (a dry run into a local rclone remote) or an https base URL
such as https://cdn.omniabus.org/. Follows latest/world-<major>.json (the head) → release index
→ region manifests → every tile part, and checks size + sha256 of each. Exit 1 on the first
mismatch or missing object.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

from omniabus_importer import __version__

USER_AGENT = f"omniabus-importer/{__version__} (+https://github.com/OmniaBus/importer)"


def _reader(base: str):
    if base.startswith("https://"):
        base = base if base.endswith("/") else base + "/"

        def read(key: str) -> bytes:
            req = urllib.request.Request(base + key, headers={"User-Agent": USER_AGENT, "Cache-Control": "no-cache"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        return read
    root = Path(base)
    return lambda key: (root / key).read_bytes()


def _get(read, key: str, sha: str, size: int) -> bytes:
    data = read(key)
    if len(data) != size or hashlib.sha256(data).hexdigest() != sha:
        raise SystemExit(f"error: {key} does not match its size/sha256")
    return data


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("base")
    ap.add_argument("--major", type=int, default=1)
    ap.add_argument("--release", type=int, help="expected release number")
    a = ap.parse_args()
    read = _reader(a.base)
    m = a.major
    head = json.loads(read(f"latest/world-{m}.json"))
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
