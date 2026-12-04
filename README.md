# OmniaBus importer

Generates OmniaBus world tiles from open data: OpenStreetMap, elevation models
(Copernicus DEM, national 1 m models), orthophotos and GTFS timetables.

> **Status: early development.** Builds a region of z14 tiles (format 0.7: terrain + ground cover +
> roads + buildings + trees + street lights + stops) around one or more transit lines.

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
pytest -q                                   # all tests (~25 s)
pytest -q --cov --cov-report=term-missing   # with line + branch coverage (pytest-cov, in the `dev` extra)
pytest tests/test_cli.py -k build_region    # a single test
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
# Build a region (format 0.7: omniabus/docs/formats/tile-v0.md)
omniabus-import build-region --pbf linz.osm.pbf --dem dtm.tif --geoid geoid.tif --ref 38 \
    --operator "Linz Linien" --id linz38 --name Linz --out tiles/linz38
# Build the line catalogue (ADR 0017; format: docs/line-catalogue.md)
omniabus-import catalogue --pbf austria.osm.pbf --out catalogue/
```

`build-region` covers every z14 Web-Mercator tile the lines touch plus `--buffer-tiles` rings
(default 1) around them. The DEM must hold orthometric heights; `--geoid` (an undulation raster N,
e.g. the BEV geoid for Austria) or `--geoid-constant METRES` turns them into ellipsoidal heights
(ADR 0007; `--geoid-constant 0` if the DEM is already ellipsoidal). The region is built next to
`--out` and swapped in only when complete, so a failed or smaller rebuild never leaves stale or
mismatched parts; `--out` must be missing, empty or an earlier region. `--max-tiles` (default 64)
guards against accidentally huge regions (each tile holds ~10 MB of terrain during the build).
Inputs are recorded in the manifest with their sha256; remote or GDAL virtual paths
(`/vsicurl/…`) only with their location, without credentials or query string. The DEM is read
into memory as a whole, so cut a local window out of large remote rasters first (e.g.
`gdal_translate -projwin … /vsicurl/https://… dem.tif`) instead of passing the remote file.
An interrupted build leaves a hidden `.<name>.partial-*` work directory next to `--out`; it
can be deleted once no build is running.

**DEM coverage.** `build-region` fails (exit code 2) unless the DEM and geoid cover every tile with
real data: samples outside the raster extent or on nodata/NaN cells count as uncovered. With
`--min-dem-coverage FRACTION` (0–1, default 1) a partly covered tile is accepted; uncovered
terrain cells then take the height of the nearest covered cell, a warning names the uncovered
percentage, and the stats report `dem_uncovered_fraction`. A tile with no coverage at all
always fails.

**Tile format 0.7** (ADR 0012, migration steps 0.5 + 0.7; spec: `omniabus/docs/formats/tile-v0.md`).
A region directory holds `manifest.json` (region id, grid, sources, attribution, spawn point, the
lines with their stops and the tile of each route piece, and per tile the `sha256`, stored size
and raw size of every part) and `<z>/<x>/<y>/<part>.zst`, each part one zstd frame:

| Part | Content |
|------|---------|
| `tile.json` | Tile header: frame origin, bounds, corner quad, terrain/ground-cover grids, owned stops, route pieces, roads |
| `terrain.bin` | 1025 × 1025 height grid (row 0 = north) centred on the tile, spaced so it covers the tile plus at least one sample of overlap, as int16 `height = offset + q * step` (step 1 cm, or 2 cm for more than ~650 m of relief; more than ~1300 m fails), stored as the residuals of the predictor W + N − NW (mod 2¹⁶) (`encoding: int16-le-pred2d`) |
| `groundcover.bin` | Land-use class per 4 m point sample (`uint8`, row 0 = north), indexing `groundcover.palette` in `tile.json` (`0` = `default`, no land-use area); the game owns the colours |
| `meshes.glb` | Roads, sidewalks, kerbs, markings (street light baked into the vertex alpha) and buildings |
| `lamps.bin`, `trees.bin` | As in 0.4; the game computes the street-light glow on the terrain from `lamps.bin` |
| `objects.bin` *(optional, `part_version` 1)* | Generic placed objects (ADR 0014): traffic lights + signal controllers, traffic signs, bus/tram stop poles and furniture, benches, bins, bollards, … — see [docs/objects.md](docs/objects.md). Tiles without objects omit it |

`tile.json` also carries `region_keys` (country / state / city, e.g. `["at", "at.ooe", "at.ooe.linz"]`;
the game picks regional styles with them) and, when the tile has `objects.bin`, an `objects`
header (`encoding`, `count`, `controllers`).

Every tile has its own frame `enu-v1`: true East-North-Up at the Mercator tile centre, ellipsoidal
height 0, Godot `x = E, y = U, z = −N`. The importer decides everything region-wide once (roads,
junctions, buildings, trees, lamps); each object belongs to exactly one tile (half-open geodetic
bounds, by centroid or position) and is moved into that tile's frame with an exact rigid
transform via ECEF. A line is split into one route piece per tile it crosses; consecutive pieces
share their end point. The importer quantises the heights before it places buildings, trees,
lamps and stops, so they stand exactly on the heights the game decodes.

Source data is never committed. OpenStreetMap data © OpenStreetMap contributors, ODbL.

## License

GPL-3.0-or-later, see [LICENSE](LICENSE).
