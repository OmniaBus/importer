# OmniaBus importer

Generates OmniaBus world tiles from open data: OpenStreetMap, elevation models
(Copernicus DEM, national 1 m models), orthophotos and GTFS timetables.

> **Status: early development.** Builds a region of z14 tiles (format 0.9: terrain + ground cover +
> roads + buildings + trees + street lights + stops + water) around one or more transit lines.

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
# Build a region (format 0.9: omniabus/docs/formats/tile-v0.md + docs/routes.md); --water-polygons only near a coast
omniabus-import build-region --pbf linz.osm.pbf --dem dtm.tif --geoid geoid.tif --ref 38 \
    --operator "Linz Linien" --id linz38 --name Linz --out tiles/linz38 \
    [--water-polygons water-polygons-split-4326/water_polygons.shp]
# Build given tiles without a line list (ADR 0019 area builds; one chunk per call, docs/routes.md)
omniabus-import build-tiles --pbf linz.osm.pbf --dem dtm.tif --geoid geoid.tif --name Linz \
    --range 14/8840-8847/5672-5679 --out tiles/chunk
# Cut the DEM window a region needs out of a remote cloud-optimised GeoTIFF (range requests)
omniabus-import dem-window --pbf linz.osm.pbf --ref 38 --operator "Linz Linien" --out dtm.tif \
    --src /vsicurl/https://data.bev.gv.at/download/ALS/DTM/20250915/ALS_DTM_CRS3035RES50000mN2800000E4600000.tif
# Package built regions as a world release in the CDN layout (ADR 0016)
omniabus-import cdn-release --region tiles/linz38 --release 1 --out release/ --sources inputs/
# Build the line catalogue (ADR 0017; format: docs/line-catalogue.md)
omniabus-import catalogue --pbf austria.osm.pbf --out catalogue/
# World index (ADR 0019, docs/world-index.md): a local CDN-shaped tree (developer source),
# the overview rasters, a check like the game's, and the mini CDN fixture for game tests
omniabus-import publish-local ~/cdn-dev --region tiles/linz38 --cc AT
omniabus-import overview --pbf austria.osm.pbf --bbox 9.5 46.35 17.2 49.05 --out overview/
omniabus-import world-verify https://cdn.omniabus.org/
omniabus-import cdn-fixture /tmp/fixture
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

`build-tiles` writes exactly the given tiles (`--tile`, `--range`, default limit 120) into the
same kind of directory, with no `lines`. Each tile's parts are byte-identical however the tiles
are split into calls: each z11 cell (8 × 8 tiles) is always decided as a whole, plus one ring of
tiles, in its own working frame (`docs/routes.md`). Cut chunks along z11 cells.

The per-tile passes (terrain carve + ground conform, ground edges, meshes and parts) run in forked
worker processes (`parallel.py`): `OMNIABUS_JOBS=N` sets their number (default: the usable CPUs, at
most 4; `1` = all in one process), fewer when the free memory (MemAvailable, and the room left under
the process's cgroup v2 limit in a container) has no room for 1.5 GiB per worker. The output is
byte-identical for any number. At the end `build-tiles` prints the slowest stages and the peak RSS
of the main process, so a CI log shows where a chunk's time and memory went.

**Railways** (`rail.py`, part `rail.bin`). OSM `railway=rail|light_rail|tram|narrow_gauge|subway|funicular`
(not disused/abandoned/construction) become tracks, densified to 2 m, `tracks=N` as N parallel
tracks (tied to the way's end nodes; switches and crossings are only detected on single-track ways). Every point lying on a road carriageway of the importer's own road mesh (trams in streets,
level crossings) is *embedded*: its rail top is the road surface there, and the track record names
the road's OSM way (also trams on road bridges and in road tunnels). On rail bridges and in rail
tunnels the track lies at the level the structures module decides for that way (`structures.py`:
straight over bridges; in tunnels below the terrain by clear height + 1.5 m cover, grade-limited;
formation = rail top − 0.65 m); other tracks follow the terrain, smoothed over the track graph so
ways meeting at a node (and the structure ends) stay continuous. Ballast beds are carved into the
terrain after roads and water (never under road surfaces or water beds), before the structures pass,
to the formation level, with about 1:1.5 slopes. Switches (tagged `railway=switch|railway_crossing`, or any node where three or more track
branches meet) and level crossings (`railway=level_crossing|crossing|tram_level_crossing|tram_crossing`
with the road through the node) are emitted per tile by position. Electrified tracks
(`electrified=contact_line`) get generated supports (rail ~55 m, tram ~32 m apart, shorter in curves;
masts 3–3.5 m / 2–3.5 m beside the track, clear of other tracks, carriageways and buildings; trams
fall back to wall anchors on houses within 12 m, everything else to span poles up to 25 m away)
and a staggered contact wire from support to support. Tracks are cut at tile edges (the cut point
is in both tiles, `start_m` continues along the way); a wire span belongs to the tile of the support
it starts at. Tiles without rail have no `rail.bin`.

**DEM coverage.** `build-region` fails (exit code 2) unless the DEM and geoid cover every tile with
real data: samples outside the raster extent or on nodata/NaN cells count as uncovered. With
`--min-dem-coverage FRACTION` (0–1, default 1) a partly covered tile is accepted; uncovered
terrain cells then take the height of the nearest covered cell, a warning names the uncovered
percentage, and the stats report `dem_uncovered_fraction`. A tile with no coverage at all
always fails.

**Tile format 0.9** = 0.8 + per-tile route pieces of every bus/trolleybus/tram relation and their
stops and platforms in `tile.json` (ADR 0019 §4.8, `docs/routes.md`). **0.8** = 0.7 (ADR 0012,
migration steps 0.5 + 0.7) + the optional part `water.bin`
(spec: `omniabus/docs/formats/tile-v0.md`; the placed objects of ADR 0012/0014 move on to 0.9).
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
| `water.bin` | Optional (only tiles with water; manifest entry with `"part_version": 1`): water areas as rings with the water-surface height per vertex, and waterways as lines in flow direction with their width (`omniabus-water-v1`) |
| `structures.bin` | Optional (`part_version` 1, contract `structures`): bridge decks with parapets and supports, tunnel tubes, culverts and terrain holes at tunnel portals; see [docs/structures.md](docs/structures.md) |
| `ground.bin` | Optional (`part_version` 1, on every tile by default; `--no-ground` leaves it out): the constrained ground surface (ADR 0018) — one planar arrangement of road / sidewalk / path / terrain faces per tile with decided heights, tile edges shared exactly with the neighbour tiles; see [docs/ground.md](docs/ground.md) |
| `rail.bin` (optional) | Railway and tram tracks, switches, level crossings, overhead-line supports and contact wires (`"part_version": 1` in the manifest; layout: contract rail v0.1, see below) |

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

**Water.** Areas come from `natural=water`, `waterway=riverbank` and `landuse=reservoir/basin`
(multipolygons with their islands; dry retention basins are skipped), lines from
`waterway=river/stream/canal/ditch/drain` in their OSM direction (= flow direction), without
culverts and other underground parts. A line inside an area only gives the area its flow direction
(flag `IN_AREA`); outside it is a strip of its `width` (default river 10 m, stream 2 m, canal 8 m,
ditch 1 m). The water surface comes from the DEM, which shows water as its surface: a low
percentile of samples a few metres inside the shore. Standing water is level; rivers (and water
connected to them, e.g. harbour basins) and strips follow a profile along their centreline that
never rises downstream. The terrain is lowered below the surface inside the water (0.3 m at the
shore, 0.1 m deeper per metre, at most 1–5 m by kind), kept just above it right outside the shore,
and strips get sloped banks; this runs after the road carving. Per tile, areas are clipped to the
tile's geodetic edges (32 points per edge, the same for both neighbours, so the surfaces meet
exactly) and lines are cut where they cross them.

The **sea** comes from the coastline water polygons of osmdata.openstreetmap.de (ODbL, © OpenStreetMap
contributors), the split WGS84 variant (shapefile, ~800 MB):

```sh
curl -fLO -A "omniabus-importer" https://osmdata.openstreetmap.de/download/water-polygons-split-4326.zip
unzip water-polygons-split-4326.zip   # -> water-polygons-split-4326/water_polygons.shp
```

Only the `.shp` file is read (records outside the region are skipped by their bounds), its `.prj`
must be WGS84. The sea surface is orthometric height 0 (the geoid). A coastal tile also needs DEM
data over the sea (nodata there counts as uncovered, see `--min-dem-coverage`).

Source data is never committed. OpenStreetMap data © OpenStreetMap contributors, ODbL.

## World index (CDN, ADR 0019)

Since ADR 0019 the game reads one global tile index, the line catalogue and the overview from
`https://cdn.omniabus.org/latest/index-1.json`. `build-tiles.yml` (build areas in
`ci/build-areas.toml`, tile ranges, lines), `publish-catalogue.yml` (weekly) and
`retire-tiles.yml` publish it; formats, rules, rollout and the developer source are in
[docs/world-index.md](docs/world-index.md).

## DEM mirror

Builds read the BEV terrain from our own CDN first (`mirror/`, immutable, sha256-checked
against the committed manifest `ci/dem-mirror.json`; byte-identical to reading BEV) and fall
back to `data.bev.gv.at`; pull-request dry runs never read BEV. Seeded by the manual workflow
`seed-dem-mirror.yml`; design, sizes and steps in [docs/dem-mirror.md](docs/dem-mirror.md).

## World releases (CDN, ADR 0016/0017) — frozen

The release-2 chain below stays live, unchanged, until the game's ADR 0019 data layer is
merged; after that it gets no new releases. The curated regions (ADR 0017: built eagerly; today only `linz38`) are published to
`https://cdn.omniabus.org/` by `.github/workflows/publish-world.yml`, phase 1 of ADR 0016
(sha256 + HTTPS, no signing):

- **build** (no secrets): `ci/build_curated.py` builds every region of `ci/curated.toml` from
  public inputs and packages them with `cdn-release` into the bucket layout of ADR 0016 §2:
  `tiles/1/<z>/<x>/<y>/<sha256>.<file>`, the region manifest (`manifest.json` verbatim) under
  `manifests/1/8/<x>/<y>/<sha256>.json`, the release index (`release-v0`, with the extension
  `curated: [{id, name, region}]` so the game can install a region by id) and
  `sources/world/1/<release>/` (the OSM cut, DEM window and geoid the manifests name — ODbL
  §4.6 —, attribution and release note). Phase 1 allows one curated region per z8 cell.
- **simulate** (no secrets, also on pull requests that touch the pipeline): the same publish
  steps (`tools/cdn/upload.sh`, `switch_head.sh`, `omnia_cdn.py`) into a local rclone remote,
  then `ci/verify_world.py` walks pointer → head → release index → manifests → parts like the
  game and checks every hash. This is the dry run. Every CI job that runs rclone
  installs the same pinned release (`ci/install_rclone.sh`, sha256-checked).
- **publish** (environment `publish`): only on a manual dispatch on `main` without `dry-run`.
  A merge publishes nothing: every release needs a higher number, which is a decision. Order:
  refuse a release not above the live one → upload content (immutable, idempotent) → check
  completeness → head → pointer `latest/world-1.json` **last** → verify
  `https://cdn.omniabus.org/`. Without any of the five CDN names it is a dry run, with some of
  them it fails.

**How CI gets the inputs** (decision): the build runs entirely in CI from public sources, as
ADR 0016 §4 requires (only GitHub Actions on `main` publish, never a developer machine), and
needs no stored inputs:

- OSM: the Upper Austria extract of download.openstreetmap.fr (~170 MB, md5-checked; its
  date goes into the cut's file name), cut to each region's `bbox`. Not Geofabrik:
  download.geofabrik.de refuses connections from GitHub-hosted runners.
  The extracts are renewed only every other night. To build with a fresh OSM edit, dispatch
  *build-tiles* with `force` and `osm-updates`: the sources job then applies the minutely updates
  the same server publishes for the region (`ci/sources_build.py --osm-updates`).
  Until the next extract is out, a rebuild without `osm-updates` goes back to the older data.
- DEM: `dem-window` reads only the region's window (+250 m) of the BEV ALS DTM 1 m
  cloud-optimised GeoTIFF over HTTPS (~150 MB for linz38, about a minute), no resampling.
- Geoid: the BEV geoid from the PROJ CDN, pinned by sha256 in `ci/curated.toml`.

A build takes ~15 minutes for linz38. Its OSM data is that day's snapshot, so two releases of
the same code differ; the release note and the published inputs make each one reproducible.
Adding a region is an entry in `ci/curated.toml` (outside Austria with another extract URL and
DEM source).

**Publishing a release** (maintainer or coordinator): Actions → *publish-world* → *Run
workflow* on `main` with `release` = the next number (the first one: `1` with
`first_release`), or `gh workflow run publish-world.yml -f release=1 -f first_release=true`.
`dry-run` builds and simulates only.

**Maintainer setup** (once; details in `tools/cdn/README.md` §1–§4):

1. Cloudflare → R2: bucket `omniabus-cdn` (location Automatic, Standard, no jurisdiction),
   r2.dev URL disabled, no lifecycle rules except the default multipart abort.
2. Bucket → Settings → Custom Domains: `cdn.omniabus.org` (proxied); Bot Fight Mode off.
3. R2 → Manage API tokens: `gh-world-publish`, *Object Read & Write*, only bucket
   `omniabus-cdn`, TTL one year. (Bucket-scoped tokens cannot create buckets: the workflow sets
   `RCLONE_CONFIG_CDN_NO_CHECK_BUCKET`.)
4. GitHub `OmniaBus/importer` → Settings → Environments → `publish`, deployment branches:
   `main` only, no required reviewer. Secrets `CDN_ACCESS_KEY_ID`, `CDN_SECRET_ACCESS_KEY` (the
   token); variables `CDN_PROVIDER=Cloudflare`,
   `CDN_ENDPOINT=https://<account id>.r2.cloudflarestorage.com`, `CDN_BUCKET=omniabus-cdn`.

`tools/cdn/` is a copy of `OmniaBus/omniabus` `tools/cdn/` (templates, runbook, tests run by
the `cdn-tools` job); update it together with that directory.

## License

GPL-3.0-or-later, see [LICENSE](LICENSE).
