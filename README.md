# OmniaBus importer

Generates OmniaBus world tiles from open data: OpenStreetMap, elevation models
(Copernicus DEM, national 1 m models), orthophotos and GTFS timetables.

> **Status: early development.** Builds a first v0 tile (terrain + roads + stops) around a transit line.

## Design

All logic lives in the `omniabus_importer` library. The `omniabus-import` CLI is a thin
front end; a graphical front end can be added later on top of the same library
(see ADR 0009 in the `omniabus` repo). Coordinates follow ADR 0007 (WGS84 + local
East-North-Up frames in metres).

## Setup

```sh
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest
```

## Tests

```sh
pytest -q                                   # all tests (~5 s)
pytest -q --cov --cov-report=term-missing   # with line + branch coverage (pytest-cov, in the `dev` extra)
pytest tests/test_cli.py -k build_tile      # a single test
```

Tests never touch real data: `tests/conftest.py` writes a tiny OSM extract (`OsmBuilder`) and a
tiny GeoTIFF DEM into a temporary directory, so they run anywhere, also in CI. Wheels for
osmium, rasterio, pyproj and shapely bundle their native libraries; no system GDAL is needed.
The GitHub Actions workflow (`.github/workflows/tests.yml`) runs the same command on Python 3.11
and 3.13 for every push to `main` and every pull request.

## Usage

```sh
# Cut a region out of a large extract (much faster for repeated runs)
omniabus-import extract --pbf austria-latest.osm.pbf --out linz.osm.pbf --bbox 14.20 48.24 14.40 48.37
# Inspect a line (length, stops, optional height profile from a DEM)
omniabus-import route-info --pbf linz.osm.pbf --ref 38 --operator "Linz Linien" --stops --dem dtm.tif
# Build a tile (format v0: omniabus/docs/formats/tile-v0.md)
omniabus-import build-tile --pbf linz.osm.pbf --dem dtm.tif --ref 38 --operator "Linz Linien" \
    --id linz38-dev --out tiles/linz38-dev
```

**DEM coverage.** `build-tile` fails (exit code 2) unless the DEM covers the whole tile area with
real data: samples outside the raster extent or on nodata/NaN cells count as uncovered. With
`--min-dem-coverage FRACTION` (0–1, default 1) a partly covered tile is accepted; uncovered
terrain cells then take the height of the nearest covered cell, a warning names the uncovered
percentage, and the tile stats report `dem_uncovered_fraction`. A tile with no coverage at all
always fails.

Source data is never committed. OpenStreetMap data © OpenStreetMap contributors, ODbL.

## License

GPL-3.0-or-later, see [LICENSE](LICENSE).
