# Line catalogue (format 0.1)

The line catalogue lists every bus (and trolleybus; tram ready) line found in OpenStreetMap, per
country, so the game can offer a line browser (country → city → line → stop) without any tile.
Design: ADR 0017 §1 in the `omniabus` repository. Code: `catalogue_scan.py` (first pass, one
extract) and `catalogue.py` (second pass: union, lines, files).

## Running it

```sh
# One step, small areas: scan and build in one process
omniabus-import catalogue --pbf linz.osm.pbf --snapshot 2026-12-01 --country AT --out catalogue/

# Source job: one scan per country extract (a CI matrix), then one build over all scans
omniabus-import catalogue-scan --pbf austria-261201.osm.pbf --out at.scan.json.zst
omniabus-import catalogue-scan --pbf germany-261201.osm.pbf --out de.scan.json.zst
omniabus-import catalogue --scan at.scan.json.zst de.scan.json.zst --out catalogue/
```

- `--snapshot` defaults to the `osmosis_replication_timestamp` of the extract headers
  without `-` and `:` (`2026-12-01T21:21:00Z` → `20261201T212100Z`). Geofabrik sets it;
  extracts cut by `omniabus-import extract` do not, so pass it there. The id is also a
  directory name: 1–64 characters `0-9 A-Z a-z . _ -`, starting with a letter or digit.
- `--country CC` is the country of stops that lie in no complete country boundary of any
  extract (small bbox extracts cut the boundary relations). Without it, such stops count as
  unknown (`ZZ`), and lines with no known country at all — typically the truncated foreign
  lines a country extract carries along its border — are left out (the build reports how
  many). With a full set of extracts every stop has a country.
- All scans must come from one OSM snapshot and use the same modes; the build refuses mixed
  snapshots unless `--snapshot` names one explicitly.
- `--modes` selects the OSM `route=*` values (default `bus trolleybus`; `tram` works the same way).

## How lines are built

1. **Scan** (per extract): `type=route` relations of the wanted modes with their full member
   lists, `type=route_master` relations, the member ways (node ids + positions) and stop /
   platform members that exist in the extract, and the admin boundaries (levels 2–8) that
   contain each stop. Boundaries whose rings are not closed in this extract are skipped;
   the scan lists them (`skipped_regions`) and reports them, naming country and state levels.
2. **Union** of all scans by relation, way and node id. A country extract keeps only the parts
   of a cross-border relation that lie inside it; after the union the line is whole again. A
   stop present in two extracts keeps the more detailed region path. If two extracts carry
   different versions of a relation, the higher version wins.
3. **Lines:** routes are grouped by their `route_master` (line id `r<master id>`). Routes
   without a master are grouped when mode, `ref`, `network` and `operator` agree and their
   extents are at most 2 km apart, also transitively (line id `r<lowest relation id>`); otherwise a route is a
   line of its own (`r<route id>`).
4. **Variants:** the route's ways are chained end to end (a reversed first way and roundabouts
   entered and left at any node are handled); stops come from members with role `stop*` and
   `platform*`, a platform being paired with the stop position before or after it when they
   are within 150 m, or within 400 m and carry the same name; an element listed twice in a row
   counts once. The stop position gives the position when there is one.
5. **Region path:** country = the `admin_level=2` boundary with an ISO 3166-1 code; state =
   `admin_level=4` (`STATE_LEVELS` per country); municipality = the deepest level above the
   state up to 8. A line's `region` is the municipality with most of its stops in that
   country, `also_in` the others; a line without any municipality falls back to its states.
6. **Tiles:** every z14 Web-Mercator tile (ADR 0012) a variant's polyline touches, each followed
   by its unseen ring neighbours, in route order; a variant without ways uses its stops.

### Quality issues (per variant)

| Issue | Meaning |
|---|---|
| `gap` | The ways do not chain or members are missing in every extract — **route incomplete** |
| `missing_members` | Ways or stops are missing in every extract (with `gap` when a way is missing) |
| `unordered` | A stop / platform member comes after the first way (PTv2 order) |
| `ptv1` | `public_transport:version=1` |
| `stop_without_platform` | A stop position without a platform |
| `unnamed_stop` | Neither stop position nor platform has a name |
| `no_stops`, `no_ways` | The relation has no usable stop / way members |

Each variant links to `https://www.openstreetmap.org/relation/<relation>`.

## Files

`<out>` corresponds to the CDN prefix `catalogue/<major>/` (major `0`). Every byte is
deterministic: JSON with sorted keys, no spaces, UTF-8 without `\u` escapes; zstd level 19, one
frame with the content size (the game needs it). Content addresses are the sha256 of the bytes
as served (the `.zst` file). The JSON is fully deterministic; the compressed bytes are stable
only for one zstd library version, so the release job must pin `zstandard` (it is only bounded
from below in `pyproject.toml`).

| File | Content |
|---|---|
| `<sha256>.index.json` | Country list (also written as `index.json` for local use) |
| `<sha256>.<CC>.json.zst` | One country (`CC` upper case ISO 3166-1 alpha-2, `ZZ` = unknown, only with `--country ZZ`) |
| `<snapshot>/lines/<line id>.json` | Tiny per-line object for the build service (ADR 0017 §1, §3) |

**Index:**

```json
{"format": "omniabus-line-catalogue-index", "format_version": "0.1", "snapshot": "…",
 "countries": [{"cc": "AT", "name": "Österreich", "names": {"en": "Austria"}, "lines": 2381,
                "file": "<sha256>.AT.json.zst", "sha256": "…", "size": 123456, "raw_size": 987654}]}
```

**Country file** (one country; a line serving several countries is in each of their files with
the same id):

```json
{"format": "omniabus-line-catalogue", "format_version": "0.1", "cc": "AT", "snapshot": "…",
 "regions": [{"name": "Oberösterreich", "level": 4, "parent": -1, "osm": 102303},
             {"name": "Linz", "level": 8, "parent": 0, "osm": 1234}],
 "stops": [["Rudolfstraße", 48312345, 14281234, 889360480]],
 "lines": [{"id": "r32260", "mode": "bus", "ref": "38", "name": "…", "network": "…",
            "operator": "…", "colour": "#DE7A36", "region": 1, "also_in": [],
            "countries": ["AT"], "bbox": [48311412, 14280488, 48346935, 14293928],
            "length_m": 4467, "stop_count": 22,
            "variants": [{"relation": 32260, "name": "…", "from": "…", "to": "…",
                          "length_m": 4366, "stops": [0, 1], "tiles": [8841, 5673, 1, 0],
                          "issues": []}]}]}
```

- `regions`: flat, parents before children, `parent` -1 = the country itself; `level` is the
  OSM `admin_level`. `region` / `also_in` index this list (-1 = only the country is known).
- `stops`: shared by all lines of the file: `[name, lat_e6, lon_e6, osm_id]`, coordinates as
  integer micro-degrees, `osm_id` positive for a node, negative for a way (platform areas),
  `name` `""` if unnamed.
- `bbox`: `[south, west, north, east]` in micro-degrees.
- `tiles`: z14 XYZ tiles, delta-coded `[x0, y0, dx1, dy1, …]`.
- Search fields for the browser: `ref`, `name`, `from`, `to`, `operator`, `network`, region and
  stop names.

**Per-line object:** `{"format": "omniabus-line", "format_version": "0.1", "snapshot", "id",
"mode", "ref", "countries", "tiles" (union of all variants, route order), "variants":
[{"relation", "tiles", "stops": [[name, lat_e6, lon_e6, osm_id], …]}]}`.

## Publishing (not automated yet)

Once CDN phase 1 runs (ADR 0016), the release job uploads the output directory to
`catalogue/0/` with `rclone copy --immutable` (all names except `index.json` are write-once:
content-addressed, or under the snapshot), lists every uploaded key in the release's `.objects`
and writes the index key into the release index field `catalogue` (ADR 0017 §1). The local
`index.json` copy is not uploaded.
