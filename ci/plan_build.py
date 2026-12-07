#!/usr/bin/env python3
"""Plan job of build-tiles.yml (ADR 0019 §3.2): which tiles to build, in which chunks.

    python3 ci/plan_build.py --out DIR [--areas "linz,…"|all] [--weekly] [--range 14/x0-x1/y0-y1]
                             [--line linz:r1148642] [--force] [--live https://cdn.omniabus.org/]
                             [--importer VERSION] [--build-id ID] [--github-output FILE]

Fetches only the published .md5 of each extract the chosen areas use (for the weekly skip),
plus — for --line — the area's extracts themselves, scanned with the catalogue code, and the
live catalogue (a bbox-cut extract may lack the route_master). Reads the live head and index
over HTTPS (no secrets). Writes DIR/plan.json (chunks, skipped tiles, the inputs the plan
saw) and, for GitHub, the outputs `matrix` (JSON list of chunk entries), `chunks` and `tiles`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from build_curated import fetch

from omniabus_importer import __version__, build_plan as bp, world_index as wi

ROOT = Path(__file__).resolve().parents[1]


def _md5(url: str, work: Path) -> str:
    dst = work / "md5" / (wi.sha256(url.encode())[:16] + ".md5")
    fetch(url + ".md5", dst)
    return dst.read_text(encoding="ascii").split()[0].lower()


def _catalogue_lines(read, head) -> list[dict]:
    cat = wi.read_catalogue_index(read, head) if head else None
    lines: list[dict] = []
    for c in (cat or {}).get("countries", []):
        doc = wi.json_of(wi.zstd_decompress(wi.get(read, wi.CATALOGUE_PREFIX + c["file"], c)), c["file"])
        lines += doc.get("lines", [])
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=str(ROOT / "ci" / "build-areas.toml"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--areas", default="", help='comma-separated area ids, or "all"')
    ap.add_argument("--weekly", action="store_true", help="every area with weekly = true")
    ap.add_argument("--range", default="")
    ap.add_argument("--line", default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--live", default="https://cdn.omniabus.org/", help='live CDN, or "" for none')
    ap.add_argument("--importer", default=__version__)
    ap.add_argument("--build-id", default="")
    ap.add_argument("--github-output")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        cfg = bp.load_areas(a.config)
        ids = [s.strip() for s in a.areas.split(",") if s.strip()]
        if ids == ["all"]:
            ids = [x.id for x in cfg.areas]
        if a.weekly:
            ids += [x.id for x in cfg.areas if x.weekly and x.id not in ids]
        read = wi.make_reader(a.live) if a.live else None
        head = wi.read_head(read) if read else None
        live_index = wi.read_index(read, head) if head else None
        line = None
        if a.line:
            aid, rel = bp.parse_line(a.line)
            area = cfg.area(aid)
            from omniabus_importer.catalogue import union_scans
            from omniabus_importer.catalogue_scan import scan_extract
            scans = []
            for i, url in enumerate(area.osm):
                dst = out / "line" / f"{aid}-{i}.osm.pbf"
                fetch(url, dst)
                scans.append(scan_extract(str(dst)))
            line = (aid, bp.line_tiles(union_scans(scans), rel, _catalogue_lines(read, head) if read else None))
            print(f"line {a.line}: {len(line[1])} tiles (route + 1 ring of every variant)", file=sys.stderr)
        # Tiles take the sources of the first area containing them, which may be an area that
        # was not requested: know the inputs of every area (only .md5 files are fetched).
        md5s = {u: _md5(u, out) for x in cfg.areas for u in x.osm}
        inputs = {x.id: bp.area_inputs(x, md5s, cfg.geoids) for x in cfg.areas}
        plan = bp.plan(cfg, areas=ids, tile_range=a.range, line=line, live_index=live_index,
                       importer=a.importer, inputs=inputs, force=a.force)
        involved = sorted({c.area for c in plan.chunks})
        inputs = {aid: inputs[aid] for aid in involved}
    except (bp.PlanError, wi.WorldError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    matrix = bp.matrix(plan)
    doc = {"build_id": a.build_id, "area_names": {x.id: x.name for x in cfg.areas}, "importer": a.importer,
           "first": head is None, "live_generation": head["generation"] if head else None, "inputs": inputs,
           "skipped": plan.skipped, "chunks": bp.chunk_entries(plan, cfg),
           "extracts": sorted({u for aid in involved for u in cfg.area(aid).osm}),
           "geoids": {name: cfg.geoids[name] for name in sorted({cfg.area(aid).geoid for aid in involved})}}
    (out / "plan.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"plan: {len(plan.tiles)} tiles in {len(plan.chunks)} chunks, {len(plan.skipped)} skipped as unchanged")
    if a.github_output:
        with open(a.github_output, "a", encoding="utf-8") as f:
            f.write(f"matrix={json.dumps(matrix, separators=(',', ':'))}\n")
            f.write(f"chunks={len(plan.chunks)}\ntiles={len(plan.tiles)}\nfirst={'true' if head is None else 'false'}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
