#!/usr/bin/env python3
"""Catalogue job of publish-catalogue.yml (ADR 0019 §2, §5.5): line catalogue + overview.

    python3 ci/catalogue_build.py --out DIR [--config ci/catalogue.toml] [--osm URL=FILE ...]
                                  [--mirror ci/dem-mirror.json] [--pull-request]

Downloads the extracts of ci/catalogue.toml (md5-checked; `--osm` maps a URL to a local file
instead, for tests and local runs), builds the catalogue of all of them (one snapshot; the
cross-border union of contract/line-catalogue; climb_m from the countries' `dem` rasters) into
DIR/catalogue and renders the overview rasters over the union of the country boxes into
DIR/overview. The climb reads come from the DEM mirror where it holds them (the same arrays,
docs/dem-mirror.md); `--pull-request` (dry runs) never reads the rasters themselves: variants
on unmirrored rasters then get no climb_m.
"""

from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path

from build_curated import fetch

from omniabus_importer.cli import main as importer

ROOT = Path(__file__).resolve().parents[1]


def run(*argv: str) -> None:
    print("+ omniabus-import " + " ".join(argv), file=sys.stderr)
    rc = importer(list(argv))
    if rc != 0:
        raise SystemExit(f"error: omniabus-import {argv[0]} failed ({rc})")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=str(ROOT / "ci" / "catalogue.toml"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--osm", nargs="*", default=[], metavar="URL=FILE")
    ap.add_argument("--mirror", default=str(ROOT / "ci" / "dem-mirror.json"),
                    help='DEM mirror manifest (default ci/dem-mirror.json; "" = read the rasters only)')
    ap.add_argument("--mirror-base", default="", help="mirror base URL instead of the manifest's")
    ap.add_argument("--pull-request", action="store_true", help="never read the DEM rasters themselves")
    a = ap.parse_args(argv)
    cfg = tomllib.loads(Path(a.config).read_text(encoding="utf-8"))
    if cfg.get("format") != 1 or not cfg.get("country"):
        raise SystemExit("error: catalogue.toml needs format = 1 and at least one [[country]]")
    local = dict(s.split("=", 1) for s in a.osm)
    out = Path(a.out)
    pbfs: list[str] = []
    for c in cfg["country"]:
        for n, url in enumerate(c["osm"]):
            if url in local:
                pbfs.append(local[url])
                continue
            dst = out / "osm" / f"{c['cc']}-{n}.osm.pbf"
            final, got, _m = fetch(url, dst, "md5")
            md5 = out / "osm" / f"{c['cc']}-{n}.md5"
            fetch(final + ".md5", md5)
            want = md5.read_text(encoding="ascii").split()[0].lower()
            if got != want:
                raise SystemExit(f"error: md5 of {final} is {got}, expected {want}: run again")
            pbfs.append(str(dst))
    single = [c["cc"] for c in cfg["country"]]
    dem = [src for c in cfg["country"] for src in c.get("dem", [])]
    mirror: list[str] = []
    if dem and a.mirror:
        mirror = ["--dem-mirror", a.mirror, "--dem-mirror-cache", str(out / "dem-mirror")]
        mirror += ["--dem-mirror-base", a.mirror_base] if a.mirror_base else []
        mirror += ["--dem-mirror-only"] if a.pull_request else []
    elif dem and a.pull_request:
        dem = []  # no mirror: no climb_m rather than reading the rasters
    run("catalogue", "--pbf", *pbfs, "--out", str(out / "catalogue"),
        *(["--country", single[0]] if len(single) == 1 else []), *(["--dem", *dem, *mirror] if dem else []))
    boxes = [c["bbox"] for c in cfg["country"]]
    bbox = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
    run("overview", "--pbf", *pbfs, "--bbox", *(str(v) for v in bbox), "--out", str(out / "overview"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
