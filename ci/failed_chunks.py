#!/usr/bin/env python3
"""List the planned chunks that produced no region (failed builds) for the job summary.

    python3 ci/failed_chunks.py PLAN.json REGIONS_DIR      (standard library only)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def failed(plan: dict, regions: Path) -> list[dict]:
    return [c for c in plan["chunks"] if not (regions / c["chunk"] / "manifest.json").is_file()]


def main(argv=None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 2:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    plan = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    bad = failed(plan, Path(args[1]))
    for c in bad:
        print(f"- FAILED chunk {c['chunk']} (area {c['area']}, {c['count']} tiles, not published): {c['tiles']}")
    if not bad:
        print(f"all {len(plan['chunks'])} chunks built")
    return 0


if __name__ == "__main__":
    sys.exit(main())
