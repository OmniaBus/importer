# World index on the CDN (ADR 0019)

The game is a dumb client: it knows the world only through what `https://cdn.omniabus.org/`
publishes. This importer writes all of it. The formats are defined in ADR 0019 §1
(`omniabus/docs/decisions/0019-dumb-client-all-world-data-from-the-cdn.md`); this page is the
importer side: code, workflows, runbook.

| Key | What | Written by |
|---|---|---|
| `latest/index-1.json` | head, the only mutable object (max-age 60) | every publish, last |
| `heads/1/<sha256>.json` | every published head (GC roots) | every publish |
| `index/1/<sha256>.tiles.json.zst` | the global tile index (canonical JSON, one zstd frame) | build, retire |
| `tiles/1/<z>/<x>/<y>/<sha256>.<part>.zst` | tile parts (unchanged keys since ADR 0016) | build |
| `catalogue/0/<sha256>.index.json`, `<sha256>.<CC>.json.zst` | line catalogue (`docs/line-catalogue.md`) | catalogue |
| `overview/1/<sha256>.index.json`, `<z>/<x>/<y>/<sha256>.webp` | overview rasters z6 + z10 | catalogue |
| `sources/world/1/b/<build id>/` | ODbL inputs (cut extracts), attribution, `release-note.json` | build |
| `attribution/<sha256>.json` | `attribution-v0` texts the head names | every publish |

The release-2 chain (`latest/world-1.json` → release index → region manifests, ADR 0016,
`publish-world.yml`) is untouched and frozen; nothing here reads or writes it.

## Code

- `world_index.py` — formats, validation, the index merge (`v` rule, `retired`), the head, and
  the walker that follows a head transitively (`verify`, GC object lists). Standard library
  only, so the publish jobs import it from a plain checkout without installing anything next to
  the CDN credentials (zstd through `zstandard`, Python 3.14 `compression.zstd` or the `zstd`
  command).
- `world_publish.py` — plans a publish against the live state (`prepare_build`,
  `prepare_catalogue`, `prepare_retire` → `Plan`), stages it for the upload scripts
  (`write_plan`) or applies it to a local tree (`apply_local`). Also standard library only.
- `build_plan.py` — areas / tile range / line → chunks of ≤ 120 tiles, weekly skip. A chunk is
  made of whole z11 cells (8 × 8 tiles), never a split one: `build-tiles` decides a whole cell +
  1 ring (docs/routes.md) and writes only the requested tiles, so the extract cut and the DEM
  window cover the chunk's cells + 1 ring (+ 2 km for the cut). Even a single-tile rebuild costs
  one whole-cell decision. Cells join a chunk only if they touch one of its cells and the chunk
  stays within 2 × 2 cells (a bounded DEM window). Each cell has one area, fixed by the
  configuration: the first area in file order that contains any of its tiles (a line's cells
  outside every area take the line's area); that area's extract must cover the cell + 1 ring.
- `overview.py` — the overview render: water, forest, settlement, main roads on a land colour.
- `cdn_fixture.py` — the mini CDN fixture for game tests (below).
- `ci/compat.toml` — lowest game version per tile format and part version → `min_game` of each
  entry, and `head_min_game`. A publish fails on a format or part version missing there.
- `ci/build-areas.toml` — named rectangles (`id`, `name`, `bbox`, `osm`, `dem`, `geoid`, `cc`,
  `weekly`). Every z14 tile intersecting a bbox belongs to the first area containing it.
- `ci/catalogue.toml` — countries of the weekly catalogue and overview (first: AT).

### Rules the merge applies (ADR 0019 §1.2–§1.3)

- `v` starts at 1 and rises only if a part's sha256 differs, or a part was added or removed. A
  byte-identical rebuild keeps `v` (the entry takes the new build id), so clients download
  nothing.
- A tile is never removed by a build. `retire-tiles.yml` moves entries into `retired`
  (tile id → last `v`), forever; a tile built again continues at last `v` + 1.
- Builds no tile references are dropped from `builds`. `head.min_game` never goes down.
- Tile `cc` comes from the area (`cc` in `ci/build-areas.toml`); a border area lists every
  country it touches.
- After the switch the publish job checks the bytes of the objects it uploaded plus the index
  files (`ci/verify_world.py --only-new out/cdn`); `upload.sh check` already proved that every
  other object the head names exists. A full walk (`ci/verify_world.py BASE`) re-reads all parts.
- Everything under `sources/world/1/b/<build>/` depends only on the build, so re-staging the
  same build after a partial publish yields identical immutable objects.
- Every publish makes generation + 1 and switches `latest/index-1.json` only after the objects
  are uploaded and checked. A plan carries the live generation it was made against; the switch
  is refused if the live pointer moved meanwhile (run again).

## Workflows

All three writers share concurrency group `cdn-publish-omniabus-cdn` (with `publish-world.yml`)
in their publish job, which uses the standard library only (`ci/world_stage.py`,
`ci/verify_world.py`) plus `tools/cdn/upload.sh` / `switch_head.sh index`.

- **`build-tiles.yml`** — dispatch with `areas` (ids or `all`), `range` (`14/x0-x1/y0-y1`,
  inside build areas, ≤ 5 000 tiles), `line` (`<area>:r<relation>`: the route + 1 ring of every
  variant of the line; the relation may be the route_master or any variant), `publish`, `force`,
  `first`; weekly on Sunday 01:00 UTC for areas with `weekly = true` (skipping tiles whose live
  entry has the same importer version+commit, extract md5s, DEM URLs and geoid sha256).
  Jobs: plan → sources (each extract downloaded once) → build (matrix, ≤ 14 / 5 parallel,
  `omniabus-import build-tiles` per chunk) → simulate (first publish into a local remote +
  verify) → publish. Failed chunks are listed in the summary and simply not published.
  Known limit: simulate and publish download every chunk's artifact at once, so a run holds at
  most 2 000 tiles (`MAX_RUN_TILES`, runner disk); Austria-scale runs need a per-chunk upload
  loop first. The importer id is `<version>+code.<hash of src/, ci/build_chunk.py and pyproject.toml>`,
  so the weekly skip holds until the code that builds tiles changes (dependency versions are not
  pinned: rebuild with `force` after a relevant upgrade). Each run attempt publishes under its own build id
  (`…-a<attempt>`), so "Re-run failed jobs" with a different set of chunks never collides with
  the immutable sources of the first attempt. Retired tiles stay retired in area and weekly
  runs; a range or line (or `force`) builds them again. A first publish (`first`) that already
switched cannot be re-run: dispatch a new run without `first` for the chunks that failed.
- **`publish-catalogue.yml`** — Mondays 03:00 UTC and on dispatch (`force`, `publish`): builds
  the catalogue and the overview from `ci/catalogue.toml`, simulates on the fixture's bootstrap
  head, publishes a head with the new `catalogue` + `overview` and the live `tiles`. Nothing is
  published when the live catalogue has the same OSM snapshot; without a live head it fails
  with "no head yet".
- **`retire-tiles.yml`** — dispatch with `range` and `dry-run` (default on).

### Rollout (ADR 0019 §8; coordinator or maintainer, outside the commit window)

```sh
gh workflow run build-tiles.yml -R OmniaBus/importer --ref main -f line=linz:r1148642 -f first=true
gh workflow run publish-catalogue.yml -R OmniaBus/importer --ref main
gh workflow run build-tiles.yml -R OmniaBus/importer --ref main -f areas=linz
python3 ci/verify_world.py https://cdn.omniabus.org/          # any time: walk + check every hash
```

Line 38's catalogue id is `r1148642` (its route_master); `r32260` and `r1148636` (the
variants) name the same 22 tiles. A bbox extract may drop route masters, so the planner also
looks the id up in the live catalogue.

## Developer source and the mini CDN fixture

```sh
omniabus-import publish-local ~/cdn-dev --region tiles/linz38 --cc AT      # tiles
omniabus-import publish-local ~/cdn-dev --catalogue catalogue/ --overview overview/
omniabus-import publish-local ~/cdn-dev --retire 14/8840/5673
omniabus-import world-verify file://$HOME/cdn-dev
omniabus-import cdn-fixture /tmp/fixture       # g1, g2, g3 + fixture.json, ~15 s, deterministic
```

`publish-local` starts a new tree only in a missing or empty directory (or with `--first`).
A local tree is laid out exactly like the CDN; the game reads it through
`OMNIABUS_WORLD_SOURCE=file:///abs/dir` (ADR 0019 §4.1). `cdn-fixture` builds a synthetic town
near Linz with the real importer (line "99", route_master `r600`, variants 500 and 501, four
stops, 15 real format-0.8 tiles with small heightfields) and publishes three trees with the real
publish code:

| Tree | Generation | Content |
|---|---|---|
| `g1` | 1 | bootstrap head: tiles only, no catalogue, no overview |
| `g2` | 2 | + catalogue (AT) + overview (z6, z10); same tiles |
| `g3` | 4 | build (3) + retire (4): tile `14/8841/5674` v2; `14/8842/5674` v2 with `min_game` 99.0.0; `14/8840/5673` retired; `14/8845/5674` new |

`fixture.json` in the output names the tiles, the line and the generations.

## Garbage collection (ADR 0016 §3, ADR 0019 §1.3)

`tools/cdn/omnia_cdn.py gc-plan` treats the pinned live index head and every older one that was
live within the last 90 days (the next generation's newest head is younger than that) as roots.
Unpinned heads at or above the live generation never went live (a failed switch); they are no
roots, and only the 7-day grace period protects a publish in progress. Each root keeps everything it names: run
`omniabus-import world-objects https://cdn.omniabus.org/ --head heads/1/<sha>.json >
<dir>/<sha>.objects` per head and pass `--world-objects <dir>`; lines ending in `/` are build
source prefixes that keep everything under them. Pin the head `latest/index-1.json` names
(`--pin heads/1/<sha>.json`): the planner refuses to run without it, since an orphan head left
by a failed switch would otherwise count as the next generation. The frozen release-2 chain is kept by the
release rule (newest release of a major); removing it 90 days after the freeze is a manual
decision. There is no GC workflow yet; the planner never deletes, it prints keys.
