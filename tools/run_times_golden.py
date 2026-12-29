"""Write the golden stop distances and run times of routes (docs/line-catalogue.md), with the part of
the catalogue scan they come from, so the test needs no extract.

    python tools/run_times_golden.py <pbf> <relation id>... > tests/fixtures/run_times/line38.json
"""

import json
import sys
from pathlib import Path

from omniabus_importer.catalogue import build_variant, union_scans
from omniabus_importer.catalogue_scan import scan_extract

if __name__ == "__main__":
    pbf, relations = sys.argv[1], [int(a) for a in sys.argv[2:]]
    scan = union_scans([scan_extract(pbf)])
    routes = {str(r): scan["routes"][str(r)] for r in relations}
    members = [m for r in routes.values() for m in r["members"]]
    way_ids = {str(ref) for typ, ref, _role in members if typ == "w"}
    ways = {w: scan["ways"][w] for w in sorted(way_ids) if w in scan["ways"]}
    nodes = {str(n[0]) for w in ways.values() for n in w}
    part = {"routes": routes, "ways": ways,
            "way_tags": {w: scan["way_tags"][w] for w in ways if w in scan["way_tags"]},
            "signals": {n: d for n, d in scan["signals"].items() if n in nodes},
            "places": {k: scan["places"][k] for k in sorted({f"{t}{r}" for t, r, _ in members}) if k in scan["places"]}}
    out = []
    for r in relations:
        v = build_variant(r, routes[str(r)], part)
        out.append({"relation": r, "name": v.tags.get("name", ""), "length_m": v.length_m,
                    "stops": [[s.name, s.osm_id, m, t] for s, m, t in zip(v.stops, v.times.stop_m, v.times.run_s)]})
    doc = {"about": f"Bus routes from {Path(pbf).name} (© OpenStreetMap contributors, ODbL); stops: name, id, "
                    "stop_m, run_s", "scan": part, "variants": out}
    sys.stdout.write(json.dumps(doc, ensure_ascii=False, separators=(",", ":")) + "\n")
