# OmniaBus importer

Generates OmniaBus world tiles from open data: OpenStreetMap, elevation models
(Copernicus DEM, national 1 m models), orthophotos and GTFS timetables.

> **Status: early development.** Builds a first v0 tile (format 0.4: terrain + ground cover + roads +
> buildings + stops) around a transit line.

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
# Build the line catalogue (ADR 0017; format: docs/line-catalogue.md)
omniabus-import catalogue --pbf austria.osm.pbf --out catalogue/
```

**DEM coverage.** `build-tile` fails (exit code 2) unless the DEM covers the whole tile area with
real data: samples outside the raster extent or on nodata/NaN cells count as uncovered. With
`--min-dem-coverage FRACTION` (0–1, default 1) a partly covered tile is accepted; uncovered
terrain cells then take the height of the nearest covered cell, a warning names the uncovered
percentage, and the tile stats report `dem_uncovered_fraction`. A tile with no coverage at all
always fails.

**Tile format 0.4** (ADR 0012, migration step 1; spec: `omniabus/docs/formats/tile-v0.md`). The
game meshes the terrain itself, so `meshes.glb` holds no terrain any more:

| Part | Content |
|------|---------|
| `terrain.bin` | Height grid (2 m, row 0 = north) as int16 `height = offset + q * step` (step 1 cm, or 2 cm for tiles with more than ~650 m of relief; more than ~1300 m fails), stored as the residuals of the predictor W + N − NW (mod 2¹⁶) in one zstd frame (`encoding: int16-le-pred2d-zstd`) |
| `groundcover.bin` | Land-use class per 4 m point sample (`uint8`, row 0 = north, last row/column on the tile edge), indexing `groundcover.palette` in `tile.json` (`0` = `default`, no land-use area); the game owns the colours |
| `meshes.glb` | Roads, sidewalks, kerbs, markings (street light baked into the vertex alpha) and buildings |
| `lamps.bin`, `trees.bin` | Unchanged; the game computes the street-light glow on the terrain from `lamps.bin` |

Every part has its `sha256` in `tile.json`. The importer quantises the heights before it places
buildings, trees, lamps and stops, so they stand exactly on the heights the game decodes.

Source data is never committed. OpenStreetMap data © OpenStreetMap contributors, ODbL.

## License

GPL-3.0-or-later, see [LICENSE](LICENSE).
