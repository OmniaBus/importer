#!/usr/bin/env python3
"""Check every object of a DEM mirror manifest on a CDN (docs/dem-mirror.md). Standard library only.

    python3 -I ci/verify_mirror.py MANIFEST BASE [--only-new DIR] [--exact]

BASE is https://cdn.omniabus.org/ or a local directory (a bucket copy). Every object the
manifest names (blocks, climb reads, files) and the manifest's own provenance record
(mirror/dem/1/<sha256 of the manifest>.json, which must be the same bytes) is fetched and checked
against its size and sha256. --only-new DIR checks only the objects present under DIR (the
upload of one seed run). --exact (local BASE only, before an upload): BASE must hold nothing
but mirror objects the manifest names, so an upload of BASE can never write another prefix.
One HTTPS connection, reused (no lookup per object).
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import sys
import urllib.parse
from pathlib import Path

DEM_PREFIX = "mirror/dem/1/"
UA = "omniabus-importer-ci (+https://github.com/OmniaBus/importer)"


def expected(manifest: dict, doc: bytes) -> dict[str, tuple[str, int]]:
    """key -> (sha256, size) of everything the manifest names."""
    out: dict[str, tuple[str, int]] = {}
    for s in manifest.get("sources", {}).values():
        for e in list(s.get("blocks", {}).values()) + list(s.get("climb", {}).values()):
            if not e.get("empty"):
                out[f"{DEM_PREFIX}{e['sha256']}.tif"] = (e["sha256"], e["size"])
    for e in manifest.get("files", {}).values():
        out[e["key"]] = (e["sha256"], e["size"])
    sha = hashlib.sha256(doc).hexdigest()
    out[f"{DEM_PREFIX}{sha}.json"] = (sha, len(doc))
    return out


class Reader:
    def __init__(self, base: str):
        self.base = base if base.endswith("/") else base + "/"
        u = urllib.parse.urlsplit(self.base)
        self.local = None if u.scheme in ("http", "https") else Path(base)
        self.u = u
        self.conn = None

    def get(self, key: str) -> bytes | None:
        if self.local is not None:
            p = self.local / key
            return p.read_bytes() if p.is_file() else None
        for attempt in range(3):
            try:
                if self.conn is None:
                    cls = http.client.HTTPSConnection if self.u.scheme == "https" else http.client.HTTPConnection
                    self.conn = cls(self.u.netloc, timeout=120)
                self.conn.request("GET", self.u.path + key, headers={"User-Agent": UA})
                r = self.conn.getresponse()
                body = r.read()
                if r.status == 404:
                    return None
                if r.status != 200:
                    raise OSError(f"HTTP {r.status}")
                return body
            except (OSError, http.client.HTTPException) as e:
                if self.conn is not None:
                    self.conn.close()
                self.conn = None
                if attempt == 2:
                    raise OSError(f"{self.base}{key}: {e}") from e
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("manifest")
    ap.add_argument("base")
    ap.add_argument("--only-new", metavar="DIR", help="check only the objects under DIR (one seed's cdn/ tree)")
    ap.add_argument("--write-objects", metavar="FILE",
                    help="write every key the manifest names (for `upload.sh check`), derived from the manifest")
    ap.add_argument("--exact", action="store_true",
                    help="BASE (a local directory) holds only files the manifest names, all under mirror/")
    a = ap.parse_args(argv)
    doc = Path(a.manifest).read_bytes()
    manifest = json.loads(doc)
    if manifest.get("format") != "omniabus-dem-mirror":
        print(f"error: {a.manifest} is not a DEM mirror manifest", file=sys.stderr)
        return 2
    want = expected(manifest, doc)
    if a.write_objects:
        Path(a.write_objects).write_text("".join(k + "\n" for k in sorted(want)), encoding="utf-8")
    if a.only_new:
        root = Path(a.only_new)
        want = {k: v for k, v in want.items() if (root / k).is_file()}
    r = Reader(a.base)
    bad, total = [], 0
    if a.exact:
        if r.local is None:
            print("error: --exact needs a local directory", file=sys.stderr)
            return 2
        named = set(want)
        for p in sorted(r.local.rglob("*")):
            key = p.relative_to(r.local).as_posix()
            if p.is_symlink() or (not p.is_dir() and (key not in named or not key.startswith("mirror/"))):
                bad.append(f"not a mirror object of the manifest: {key}")
        want = {k: v for k, v in want.items() if (r.local / k).is_file()}
    try:
        for key, (sha, size) in sorted(want.items()):
            body = r.get(key)
            if body is None:
                bad.append(f"missing: {key}")
            elif len(body) != size or hashlib.sha256(body).hexdigest() != sha:
                bad.append(f"wrong content: {key}")
            else:
                total += size
    except OSError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for b in bad:
        print(b, file=sys.stderr)
    print(f"verify mirror: {len(want) - len(bad)} of {len(want)} objects OK ({total / 1e6:.0f} MB) at {a.base}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
