# DEM mirror

Tile builds (`build-tiles.yml`) and the line catalogue (`publish-catalogue.yml`, `climb_m`) read
the BEV ALS DTM 1 m from `data.bev.gv.at` by range requests. On 2026-12-29 that server timed out
for hours, which failed every build and every pull-request dry run. The DEM mirror keeps the
pixels our builds need on our own CDN, so builds do not depend on BEV being up.

Code: `src/omniabus_importer/dem_mirror.py`. Manifest: `ci/dem-mirror.json`. Seeding:
`.github/workflows/seed-dem-mirror.yml`. Check: `ci/verify_mirror.py`.

## What is mirrored

| Kind | What | Read by |
|---|---|---|
| **Blocks** | Each mirrored raster is cut into blocks of 2500 x 2500 pixels on its own pixel grid (block `c/r` = columns `c*2500…`, rows `r*2500…`, clipped at the raster edge), raw pixels, no resampling, deflate + float predictor (lossless). Blocks that are all nodata are recorded as `{"empty": true}` and not stored. | `dem-window` (`build_chunk.py`) |
| **Climb reads** | For each raster of `ci/catalogue.toml`: the array the climb reads (`climb.climb_read`: the whole raster averaged to ~32 m, from its overviews), keyed `"<width>x<height>"`. | `catalogue --dem` (`catalogue_build.py`) |
| **Files** | Small pinned inputs fetched whole: the geoids of `ci/build-areas.toml`, keyed by URL, only served when their sha256 equals the pin. | `sources_build.py` |

Which blocks: `omniabus-import dem-mirror seed --areas …` plans every chunk `build-tiles.yml`
would build for the areas (all their tiles, one z11 cell per chunk) and takes, per chunk, the
DEM window `dem-window` reads: the cell's decided tiles (the cell plus its margin rings), plus
the 250 m margin, snapped to the pixel grid, plus 2 guard pixels — exactly
`dem_window.snapped_bounds`, the function `cut_dem_window` uses. Builds of a line (`line:`)
inside an area use the same cells; a cell outside every area is not mirrored (it is read
from BEV).

### Sizes (2026-12-29)

| Need | Objects | Size |
|---|---|---|
| Linz (area `linz`, 4 chunks, 90 tiles) | 186 blocks of four BEV tiles: 148 of `N2800000E4600000`, 12 of `N2800000E4650000`, 24 of `N2750000E4600000`, 2 of `N2750000E4650000` | ~2.2 GB (12 MB per block, measured on BEV data) |
| Catalogue climb reads (Austria, 55 BEV tiles at 1/32) | 55 arrays of ~1563 x 1563 | ≤ ~340 MB (edge tiles are partly nodata) |
| Geoid | 1 file | 30 KB |

The catalogue needs far less than Linz: the climb reads only the 1/32 overviews, not the 1 m
pixels. Mirroring all of Austria at 1 m (~84 000 km², ~150 GB) is not needed and not done.
A chunk build downloads only its own blocks (≤ 80, ≤ ~1 GB); R2 has no egress fees.

**Several rasters per window.** A window may span several BEV tiles (Linz: the cells' decision
rings reach ~0.9 km east of E 4 650 000 and ~3.5 km south of N 2 800 000, so the area names the
tile with Linz and its east, south and south-east neighbours). Each raster is mirrored on its own
grid and gets its own VRT; `cut_dem_window` mosaics them as before (the first valid value wins). BEV tiles are
50001 x 50001 px (pixel centres on whole metres), so neighbours overlap by one pixel; there the
first raster in the list with a valid (non-nodata) value wins, through the mirror too (tested). A raster the
window does not reach gets no blocks and leaves the window byte-identical; a window across a
seam is byte-identical through the mirror, also with only some of its rasters mirrored (tests:
`test_a_window_across_four_sources_…`, `test_a_source_away_from_the_window_changes_nothing`).
`tests/test_build_areas_dem.py` checks that every chunk window of every area lies inside the
area's rasters (by the BEV tile names) and that each named tile is one of the release's.

A raster the manifest does not hold at all is opened at its source even if the window misses it
(its header is needed to know that). So a seed always mirrors every raster of an area, and
after a change to an area's rasters the order is: merge the change → seed (`seed-dem-mirror.yml`
reads `main`'s configuration) → commit the new manifest → rebuild.

## Layout on the CDN

```
mirror/dem/1/<sha256>.tif     blocks and climb reads (GeoTIFF; tags OMNIABUS_MIRROR_SOURCE,
                              OMNIABUS_MIRROR_WINDOW | OMNIABUS_MIRROR_CLIMB, LICENSE, ATTRIBUTION)
mirror/dem/1/<sha256>.json    provenance records: each seeded manifest, verbatim
mirror/files/1/<sha256>.<ext> pinned files (geoid)
```

All objects are immutable and content-addressed (uploaded with `upload.sh content`, which
refuses an object that does not hash to its name and never overwrites one). `mirror/` is not
in `GC_PREFIXES` of `tools/cdn/omnia_cdn.py`: the garbage collector never deletes from it
(tested). Mirror objects are named by no world head; the manifest in this repository names
them.

## Manifest (`ci/dem-mirror.json`)

```json
{"format": "omniabus-dem-mirror", "format_version": 1, "base_url": "https://cdn.omniabus.org/",
 "sources": {"https://data.bev.gv.at/download/ALS/DTM/20250915/ALS_DTM_CRS3035RES50000mN2800000E4600000.tif": {
    "edition": "20250915", "licence": "CC BY 4.0",
    "attribution": "Datenquelle: BEV – Bundesamt für Eich- und Vermessungswesen, ALS DTM Höhenraster 1m, CC BY 4.0",
    "crs": "<WKT>", "transform": [a, b, c, d, e, f], "width": 50000, "height": 50000,
    "dtype": "float32", "nodata": -9999.0, "read": "…", "block_px": 2500,
    "blocks": {"7/8": {"sha256": "…", "size": 12345678}, "9/3": {"empty": true}},
    "climb": {"1563x1563": {"sha256": "…", "size": 5432109}}}},
 "files": {"https://cdn.proj.org/at_bev_GEOID_GRS80_Oesterreich.tif": {
    "sha256": "…", "size": 29948, "key": "mirror/files/1/<sha256>.tif", "licence": "CC BY 4.0", "attribution": "…"}}}
```

Keys are the source URLs as in `ci/build-areas.toml` / `ci/catalogue.toml` without
`/vsicurl/`. The header fields are the source's own (as rasterio reads them); the dated path
segment is the edition. The committed manifest is the trust anchor: every fetched object is
checked against its size and sha256 before use. The manifest is not part of the importer id
(`build-tiles.yml` hashes `src/`, `ci/build_chunk.py`, `pyproject.toml`): committing a new
manifest does not rebuild tiles, because the pixels do not change.

## Reading (builds)

- **Window.** `cut_dem_window(…, mirror=…)` asks the mirror for each source. If the manifest
  holds every block the window touches and all of them download and verify, the source is
  replaced by a VRT with the source's size, transform, CRS and nodata in which the blocks sit
  at their pixel offsets. Everything after that (CRS/grid checks, snapping, `merge`, the
  GeoTIFF written) is unchanged, so the window is **byte-identical** to one read from BEV
  (`tests/test_dem_mirror.py` checks the bytes, with the source file removed). A source with
  a missing block or a failed download is read from BEV instead (whole source, logged).
- **Climb.** `ClimbDem(…, mirror=…)` takes the header from the manifest (no request to BEV to
  decide whether a raster is needed) and the averaged array from the mirror; the climbs are
  bit-identical (tested). An unmirrored raster is read from BEV.
- **Geoid.** `sources_build.py` takes the mirrored copy when its sha256 equals the pin,
  else downloads it from its URL (checked against the pin as before).
- **Pull requests never read BEV.** `build_chunk.py --pull-request` (build-tiles.yml) and
  `build_curated.py --pull-request` (the frozen publish-world.yml) pass
  `dem-window --synthetic-if-unmirrored`: where the mirror does not hold a window, the dry run
  builds on synthetic terrain (`dem_window.synthetic_window`; a warning annotation says so).
  `catalogue_build.py --pull-request` passes `--dem-mirror-only`: variants on unmirrored
  rasters get no `climb_m`. The workflows set the flag on `pull_request` events only;
  dispatched and weekly runs fall back to BEV. (The `sources` job still downloads the OSM
  extract and, if not mirrored, the geoid from the PROJ CDN — not BEV.)

The index's `builds.inputs.dem` keep naming the BEV URLs: the data is BEV's, the mirror is a
transport. The weekly skip (same importer + extract md5 + DEM URLs + geoid sha256) is
unaffected. Attribution is unchanged (BEV, CC BY 4.0; CLAUDE.md "Data sources"); every
mirrored object carries it in its tags and its manifest entry.

## Seeding (maintainer / coordinator)

`seed-dem-mirror.yml`, `workflow_dispatch` on `main` only (write access), inputs `areas`
(default `all`), `catalogue` (default on), `publish` (default **off**).

1. **seed** (no secrets; the only job that needs BEV): `dem-mirror plan` (counts), then
   `dem-mirror seed --manifest ci/dem-mirror.json` reads only what the committed manifest
   lacks (incremental; a source whose header differs from the recorded one is an error — a
   changed BEV release needs a new URL), then `dem-mirror prove`: every chunk window and every
   climb read once from BEV and once through the mirror (the new objects, then the live CDN for
   older ones) must be byte-identical, or the job fails. Artifact `dem-mirror`.
2. **publish** (environment `publish`, no Python packages): `verify_mirror.py --exact` (the
   artifact holds only mirror objects the manifest names), `upload.sh content` (immutable),
   `upload.sh check mirror.objects`, then `ci/verify_mirror.py` fetches every new object from
   `https://cdn.omniabus.org/` and checks it.
3. Commit the artifact's `dem-mirror.json` as `ci/dem-mirror.json` (a pull request). From the
   merge on, builds read the mirror.

```sh
gh workflow run seed-dem-mirror.yml -R OmniaBus/importer -f areas=all -f catalogue=true -f publish=false  # dry run
gh workflow run seed-dem-mirror.yml -R OmniaBus/importer -f areas=all -f catalogue=true -f publish=true
gh run download <run id> -R OmniaBus/importer -n dem-mirror -D /tmp/dem-mirror
cp /tmp/dem-mirror/dem-mirror.json ci/dem-mirror.json   # then commit + PR
```

Adding an area: add it to `ci/build-areas.toml`, merge, run the seed again (only the new
blocks are read). A new BEV edition: new URLs in the configs, seed again; old objects stay.

Locally (e.g. to inspect sizes): `omniabus-import dem-mirror plan --areas linz --catalogue
ci/catalogue.toml --manifest ci/dem-mirror.json --out /tmp/plan` (reads only headers).

## Proving identical tiles

The seed job proves byte-identical DEM windows for every chunk; identical inputs give identical
tiles (the build is deterministic, importer#31). End to end for one tile, locally, once BEV is
reachable (the pull-request tile 14/8842/5674; ~45 min, ~6 GB scratch):

```sh
w=~/.cache/omnia-proof && mkdir -p $w && cd ~/OmniaBus/importer   # a checkout with this code
omniabus-import dem-mirror seed --areas linz --no-geoids --manifest ci/dem-mirror.json --out $w/seed
python ci/plan_build.py --out $w/plan --range 14/8842/5674 --live ""
python ci/sources_build.py --plan $w/plan/plan.json --out $w/sources --mirror ""
python ci/build_chunk.py --plan $w/plan/plan.json --sources $w/sources --chunk c000 --out $w/direct/c000 \
  --work $w/work-direct --mirror ""
python ci/build_chunk.py --plan $w/plan/plan.json --sources $w/sources --chunk c000 --out $w/mirror/c000 \
  --work $w/work-mirror --mirror $w/seed/dem-mirror.json --mirror-base file://$w/seed/cdn/ --pull-request
cmp $w/work-direct/dem.tif $w/work-mirror/dem.tif && diff -r $w/direct $w/mirror && echo identical
```

(`--pull-request` forbids the BEV fallback; were the window not mirrored, the synthetic terrain
would make the comparison fail loudly.)
