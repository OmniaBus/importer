#!/usr/bin/env python3
"""Build the curated regions of ci/curated.toml and package them as one world release.

    python3 ci/build_curated.py --release N --work WORK --out OUT [--osm FILE] [--commit SHA]

Steps per run: download the OSM extract (md5-checked; `--osm` uses a local file instead) →
per region: `extract` its bbox, `dem-window` from the remote DEM, fetch the geoid (sha256-
pinned), `build-region` → `cdn-release` of all regions into OUT (cdn/, release.json,
release.objects: the artifact `publish-world.yml` uploads). Downloads go only over https
and identify as the importer, without personal data.
"""

from __future__ import annotations

import argparse
import email.utils
import hashlib
import http.client
import shutil
import sys
import time
import tomllib
import urllib.error
import urllib.request
from pathlib import Path

from omniabus_importer import __version__
from omniabus_importer.cli import main as importer

USER_AGENT = f"omniabus-importer/{__version__} (+https://github.com/OmniaBus/importer)"


class _HttpsOnly(urllib.request.HTTPRedirectHandler):
    """Follow redirects only to https (Geofabrik redirects to http:// URLs: upgrade them)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if newurl.startswith("http://"):
            newurl = "https://" + newurl[len("http://"):]
        if not newurl.startswith("https://"):
            raise urllib.error.URLError(f"refusing redirect to {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_opener = urllib.request.build_opener(_HttpsOnly)


def fetch(url: str, dst: Path, algo: str | None = None, attempts: int = 5, delay: float = 10.0
          ) -> tuple[str, str, str | None]:
    """Download `url` to `dst`; returns (final URL, hex digest of `algo` or "", Last-Modified
    header or None). Retries
    transient network errors with exponential backoff (CI runners see short outages)."""
    if not url.startswith("https://"):
        raise SystemExit(f"error: not an https URL: {url}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".partial")
    for attempt in range(1, attempts + 1):
        h = hashlib.new(algo) if algo else None
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with _opener.open(req, timeout=120) as r, open(tmp, "wb") as f:
                final, modified = r.geturl(), r.headers.get("Last-Modified")
                while chunk := r.read(1 << 20):
                    f.write(chunk)
                    if h:
                        h.update(chunk)
            break
        except (urllib.error.URLError, http.client.HTTPException, OSError) as e:
            # 4xx answers are not transient; everything else (DNS, connect, reset, 5xx) is retried.
            if isinstance(e, urllib.error.HTTPError) and e.code < 500 and e.code != 429:
                raise SystemExit(f"error: {url}: HTTP {e.code}") from None
            if attempt == attempts:
                raise SystemExit(f"error: {url}: {e} (after {attempts} attempts)") from None
            wait = delay * 2 ** (attempt - 1)
            print(f"{url}: {e}; retrying in {wait:.0f} s ({attempt}/{attempts})", file=sys.stderr)
            time.sleep(wait)
    tmp.replace(dst)
    print(f"fetched {final} -> {dst}", file=sys.stderr)
    return final, h.hexdigest() if h else "", modified


def snapshot_stamp(url: str, last_modified: str | None) -> str:
    """YYMMDD of the OSM snapshot: from a dated file name (Geofabrik style "austria-261203"),
    else from the Last-Modified header, else "unknown"."""
    tail = url.rsplit("/", 1)[-1].split(".")[0].rsplit("-", 1)[-1]
    if len(tail) == 6 and tail.isdigit():
        return tail
    if last_modified:
        try:
            return email.utils.parsedate_to_datetime(last_modified).strftime("%y%m%d")
        except (TypeError, ValueError):
            pass
    return "unknown"


def run(*argv: str) -> None:
    print("+ omniabus-import " + " ".join(argv), file=sys.stderr)
    rc = importer(list(argv))
    if rc != 0:
        raise SystemExit(f"error: omniabus-import {argv[0]} failed ({rc})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=str(Path(__file__).with_name("curated.toml")))
    ap.add_argument("--release", required=True, type=int)
    ap.add_argument("--work", required=True, help="work directory (downloads, inputs, regions)")
    ap.add_argument("--out", required=True, help="empty output directory for the release")
    ap.add_argument("--osm", help="local OSM extract instead of downloading the configured one")
    ap.add_argument("--commit", help="importer commit for the release note")
    ap.add_argument("--mirror", default=str(Path(__file__).with_name("dem-mirror.json")),
                    help='DEM mirror manifest (docs/dem-mirror.md; "" = read the rasters only)')
    ap.add_argument("--pull-request", action="store_true",
                    help="never read the DEM rasters themselves; synthetic terrain where the mirror lacks the window")
    a = ap.parse_args()
    cfg = tomllib.loads(Path(a.config).read_text(encoding="utf-8"))
    work = Path(a.work)
    inputs = work / "inputs"   # exactly the files the manifests name -> published (ODbL)
    inputs.mkdir(parents=True, exist_ok=True)

    if a.osm:
        osm, stamp = Path(a.osm), Path(a.osm).name.split(".")[0].rsplit("-", 1)[-1]
    else:
        url = cfg["osm"]["url"]
        osm = work / "osm" / "extract.osm.pbf"
        final, got, modified = fetch(url, osm, "md5")
        # The .md5 of the file actually served (after redirects); a mismatch is most likely an
        # update between the two requests: run again.
        md5_file = work / "osm" / "extract.osm.pbf.md5"
        fetch(final + ".md5", md5_file)
        want = md5_file.read_text(encoding="ascii").split()[0].lower()
        if got != want:
            raise SystemExit(f"error: md5 of {final} is {got}, expected {want}")
        stamp = snapshot_stamp(final, modified)

    geoids: dict[str, Path] = {}
    for name, g in cfg.get("geoid", {}).items():
        dst = inputs / Path(g["url"]).name
        _, got, _ = fetch(g["url"], dst, "sha256")
        if got != g["sha256"]:
            raise SystemExit(f"error: sha256 of geoid {name} is {got}, expected {g['sha256']}")
        geoids[name] = dst

    regions = []
    for r in cfg["region"]:
        rid = r["id"]
        pbf = inputs / f"{rid}-{stamp}.osm.pbf"
        dem = inputs / f"{rid}-dem.tif"
        line = ["--ref", *r["refs"]] + (["--operator", r["operator"]] if r.get("operator") else [])
        run("extract", "--pbf", str(osm), "--out", str(pbf), "--bbox", *(str(v) for v in r["bbox"]))
        mirror = ["--mirror", a.mirror, "--mirror-cache", str(work / "dem-mirror")] if a.mirror else []
        mirror += ["--synthetic-if-unmirrored"] if a.pull_request else []
        run("dem-window", "--pbf", str(pbf), *line, "--src", *r["dem"], "--out", str(dem), *mirror)
        out = work / "regions" / rid
        if out.exists():
            shutil.rmtree(out)
        run("build-region", "--pbf", str(pbf), "--dem", str(dem), "--geoid", str(geoids[r["geoid"]]), *line,
            "--id", rid, "--name", r.get("name", rid), "--out", str(out))
        regions.append(str(out))

    run("cdn-release", "--region", *regions, "--release", str(a.release), "--out", a.out,
        "--sources", str(inputs), *(["--commit", a.commit] if a.commit else []))
    return 0


if __name__ == "__main__":
    sys.exit(main())
