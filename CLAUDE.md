# importer — repo notes

OSM/DEM/GTFS -> OmniaBus tiles. Project-wide rules and decisions: `../CLAUDE.md` (read first;
commit/push window, GitHub remotes). Architecture: ADR 0009 in `../omniabus/docs/decisions/`.

- Python 3.11+, package `omniabus_importer` in `src/`, tests in `tests/` (pytest).
- Venv: `~/OmniaBus/.tools/venv-importer` (editable install of this repo).
  Test: `~/OmniaBus/.tools/venv-importer/bin/pytest -q`.
- Library code never prints/exits; only `cli.py` does. Keep it GUI-ready.
- Coordinates: `geo.py` implements ADR 0007 (WGS84/ECEF/ENU, Godot mapping) — tested against pyproj.
- Input data from `~/OmniaBus/data/` (never committed).
