#!/usr/bin/env python3
"""Build job of build-tiles.yml (ADR 0019 §3.2): build one chunk of tiles.

    python3 ci/build_chunk.py --plan PLAN.json --sources DIR --chunk c000 --out REGION
                              [--mirror ci/dem-mirror.json] [--pull-request]

For the chunk (one z11 cell): cut its bbox (the decided tiles + TRANSIT_MARGIN, the same for
every build of the cell) out of every extract its area uses and merge the cuts, cut the DEM
window of the decided tiles, build the requested tiles (`omniabus-import build-tiles`) into a
region dir, and put the cut extract (published as the build's ODbL source) and `chunk.json`
(chunk id, countries, source files) beside the manifest.

The DEM window is read from the DEM mirror where it holds it (byte-identical, docs/dem-mirror.md),
else from the rasters themselves. `--pull-request` (dry runs) never reads them: a window the
mirror does not hold is replaced by synthetic terrain, so pull requests do not depend on
data.bev.gv.at.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import osmium

from omniabus_importer.cli import main as importer

ROOT = Path(__file__).resolve().parents[1]


def run(*argv: str) -> None:
    print("+ omniabus-import " + " ".join(argv[:12]) + (" …" if len(argv) > 12 else ""), file=sys.stderr)
    rc = importer(list(argv))
    if rc != 0:
        raise SystemExit(f"error: omniabus-import {argv[0]} failed ({rc})")


def merge_pbfs(inputs: list[Path], out: Path) -> None:
    """Merge extracts of the same snapshot (sorted by type and id; duplicates are written once)."""
    reader = osmium.MergeInputReader()
    for p in inputs:
        reader.add_file(str(p))
    with osmium.SimpleWriter(str(out), overwrite=True) as w:
        class _Write:
            def node(self, n):
                w.add_node(n)

            def way(self, x):
                w.add_way(x)

            def relation(self, r):
                w.add_relation(r)
        reader.apply(_Write(), simplify=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--plan", required=True)
    ap.add_argument("--sources", required=True, help="the sources job's directory")
    ap.add_argument("--chunk", required=True)
    ap.add_argument("--out", required=True, help="region directory to write")
    ap.add_argument("--work", default="", help="scratch directory (default: a temporary one); never inside "
                                              "the region's parent, which is uploaded as the artifact")
    ap.add_argument("--mirror", default=str(ROOT / "ci" / "dem-mirror.json"),
                    help='DEM mirror manifest (default ci/dem-mirror.json; "" = read the rasters only)')
    ap.add_argument("--mirror-base", default="", help="mirror base URL instead of the manifest's")
    ap.add_argument("--pull-request", action="store_true",
                    help="never read the DEM rasters themselves; synthetic terrain where the mirror lacks the window")
    a = ap.parse_args(argv)
    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    chunk = next((c for c in plan["chunks"] if c["chunk"] == a.chunk), None)
    if chunk is None:
        raise SystemExit(f"error: no chunk {a.chunk} in the plan")
    if not a.work:
        with tempfile.TemporaryDirectory(prefix=f"omniabus-{a.chunk}-") as tmp:
            return _build(a, plan, chunk, Path(tmp))
    Path(a.work).mkdir(parents=True, exist_ok=True)
    return _build(a, plan, chunk, Path(a.work))


def _build(a: argparse.Namespace, plan: dict, chunk: dict, work: Path) -> int:
    src = Path(a.sources)
    files = json.loads((src / "extracts.json").read_text(encoding="utf-8"))
    inputs = json.loads((src / "inputs.json").read_text(encoding="utf-8"))[chunk["area"]]
    tiles = chunk["tiles"].split()

    cuts = []
    for n, url in enumerate(chunk["osm"].split()):
        cut = work / f"cut-{n}.osm.pbf"
        run("extract", "--pbf", str(src / files[url]), "--out", str(cut), "--bbox", *chunk["bbox"].split())
        cuts.append(cut)
    snapshots = sorted({o["snapshot"] for o in inputs["osm"]})
    name = f"{chunk['area']}-{a.chunk}-{snapshots[-1]}.osm.pbf"
    pbf = work / name
    if len(cuts) == 1:
        cuts[0].replace(pbf)
    else:
        merge_pbfs(cuts, pbf)
    dem = work / "dem.tif"
    # The DEM window covers everything build-tiles decides: the chunk's z11 cell + margin rings.
    context = chunk.get("context", chunk["tiles"]).split()
    mirror = ["--mirror", a.mirror, "--mirror-cache", str(work / "dem-mirror")] if a.mirror else []
    if mirror and a.mirror_base:
        mirror += ["--mirror-base", a.mirror_base]
    if a.pull_request:
        mirror += ["--synthetic-if-unmirrored"]  # never the rasters themselves
    run("dem-window", "--tile", *context, "--src", *chunk["dem"].split(), "--out", str(dem), *mirror)
    out = Path(a.out)
    run("build-tiles", "--pbf", str(pbf), "--dem", str(dem), "--geoid", str(src / files[chunk["geoid"]]),
        "--id", chunk["area"], "--name", plan.get("area_names", {}).get(chunk["area"], chunk["area"]),
        "--out", str(out), "--tile", *tiles)
    shutil.copyfile(pbf, out / name)
    (out / "chunk.json").write_text(json.dumps({"chunk": a.chunk, "area": chunk["area"], "cc": chunk["cc"].split(),
                                                "sources": [name]}, indent=1, sort_keys=True) + "\n")
    print(f"chunk {a.chunk}: {len(tiles)} tiles -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
