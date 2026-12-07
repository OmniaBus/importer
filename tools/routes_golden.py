"""Write the golden stitched route of a line from built tiles (docs/routes.md), for the game's tests.

    python tools/routes_golden.py <region dir> <pbf> <relation id>... > tests/fixtures/routes/line38.json
"""

import json
import sys

from omniabus_importer.route_pieces import golden

if __name__ == "__main__":
    doc = golden(sys.argv[1], sys.argv[2], [int(a) for a in sys.argv[3:]])
    sys.stdout.write(json.dumps(doc, ensure_ascii=False, separators=(",", ":")) + "\n")
