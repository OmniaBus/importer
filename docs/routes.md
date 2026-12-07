# Per-tile routes and stops (tile format 0.9) and `build-tiles`

ADR 0019 §4.8 (omniabus `docs/decisions/0019-dumb-client-all-world-data-from-the-cdn.md`). The
game builds a line's driving route from the tiles alone. It needs no region manifest and no
global index. The line catalogue says which lines exist and which tiles they cross; the tiles
hold the geometry the bus drives.

## Format 0.9

Format 0.9 = 0.8 with these `tile.json` changes. A 0.8 game refuses 0.9 tiles by
`format_version`, and the CDN index gates them with `min_game` (`ci/compat.toml`).

### `routes`

A piece for **every** `type=route` + `route=bus|trolleybus|tram` relation that has a way in the
tile:

```json
{"osm_relation": 32260, "ref": "38", "name": "Bus 38: Rudolfstraße => Jäger im Tal",
 "seq": 0, "points": [[x, y, z], ...], "lane_offsets": [1.75, ...]}
```

- `points`: the relation's ways chained end to end (as the line catalogue chains them: a reversed
  first way and roundabouts are handled), in the tile frame (`enu-v1`, Godot axes), metres,
  rounded to 1 mm. Each point lies on the road surface (the carved terrain under the road plus
  `ROAD_LIFT`). On a bridge or in a tunnel it lies at the way's decided level.
- `lane_offsets` (one per point): the centre of the rightmost lane, metres right of the line,
  for the segment starting at that point. The bus drives `points` shifted right by it.
- `seq`: the relation's separate passes through this tile, numbered from 0 in the relation's way
  order. It is local to the tile. 0.8 had `piece`, a region-wide index; 0.9 drops it.
- **Edges.** A piece that leaves the tile ends exactly on the tile edge: a meridian or parallel
  of the Web-Mercator grid. The crossing is found in WGS84 by linear interpolation between the two
  OSM nodes, so it depends only on those nodes. Its height is the decided centre-line height of
  the way there (road network profile, `PROFILE_SNAP`). Off the road network (e.g. a tram on its
  own track) it is the tile's road surface instead. Both tiles place that geodetic point in their
  own frame, so the two ends are the same point to 1 mm (output rounding). A piece shorter than 0.05 m that only clips a tile corner joins the piece
  before it, so a piece may end a few centimetres past the tile's edge.
- A gap in the relation (ways that do not connect, or a way missing from OSM) ends a piece
  without a continuation. That piece's last point is not on the tile edge.

**Stitching (reference: `route_pieces.stitch`).** Start with the piece of the relation that is
nearest the start stop. From its last point, continue with the piece of the same relation, in
the same tile or one of the 8 neighbours, whose first point lies within **0.05 m** after
transforming into that tile's frame (exact transform through ECEF, `grid.godot_transform`). Take
the nearest one that is not used yet. No match means the relation ends there, or the next tile
is not loaded (ADR 0019 §4.8 decides which).

Golden reference for the game: `tests/fixtures/routes/line38.json`. It holds both directions of
line 38 (r32260, r1148636), stitched from the Linz extract of 2026-12-01, in the frame of each
variant's start tile, with the tile and `seq` of every piece and the stops matched by id.
`tools/routes_golden.py` writes it.

### `stops`

Every stop position and platform of those relations that lies in the tile (by position):

```json
{"osm_id": 123456, "name": "Rudolfstraße", "position": [x, y, z], "role": "stop"}
```

- `osm_id` uses the line catalogue's convention: a node id, or **minus** a way id (platform areas
  and lines, placed at the mean of their nodes).
- `role`: `stop` (relation role `stop*`) or `platform` (`platform*`). An element that is a stop in
  one relation and a platform in another is a `stop`. Stops come first, each group sorted by id.
- `position`: 0.10 m above the terrain, rounded to 1 cm.

The catalogue's variant `stops[i][3]` is that same id, so stops match by id. ADR 0019 §4.8 gives
the name fallback.

### Manifest

`lines` lists the named lines of a `build-region` run (`build-tiles` has none). Each entry has
`tiles` (the tile of each piece in route order, as before) and `pieces: [{tile, seq}]`, which
replaces 0.8's `piece` index. `spawn` is on the first named line. A `build-tiles` run puts it on
the first relation with a stop, and leaves it out if there is none.

## `omniabus-import build-tiles`

```
omniabus-import build-tiles --pbf P --dem D --geoid G (--tile Z/X/Y ... | --range 14/x0-x1/y0-y1 ...) --out DIR
    [--name NAME] [--id ID] [--max-tiles 120] [--min-dem-coverage F] [--region-keys K] [--water-polygons SHP] [--no-ground]
```

It writes a normal region directory (`manifest.json` + `<z>/<x>/<y>/<part>.zst`) with exactly the
requested tiles. No line list is needed. The `.osm.pbf` must cover the tiles plus the decision
margin (the 2 km buffer of ADR 0019 §3.2 is enough).

### Chunk purity (ADR 0017 §6)

A tile's parts are **byte-identical** whether it is built alone, in one chunk or in another.
Tests: `tests/test_build_tiles.py` (synthetic, every part) and `tests/test_linz_routes.py`
(Linz, opt-in). Two rules make this hold:

1. **Decision margin.** Each call decides the requested tiles plus `margin_rings` rings of
   neighbour tiles: at least one, and enough to cover `DECISION_MARGIN` = 1000 m (z14 at Linz:
   1 ring, 1.6 km). Roads, profiles, junctions, structures, rail, buildings, the terrain carve,
   and the ground edges shared with a neighbour are decided over that area. Only the requested
   tiles are written. So every ground edge of a written tile is a shared edge
   (`shared_edges` all `true`), also at a chunk border.
2. **Fixed frame per cell.** All decisions are taken in one working frame. The frame is the
   ENU frame of the tile's **z11 cell** (`FRAME_CELL_LEVELS` = 3 levels up, 8 × 8 z14 tiles), and
   the reference height comes from a 9 × 9 DEM probe of that cell. The frame and the height do
   not depend on which tiles are built. A call that spans several z11 cells decides each cell's
   tiles separately (with their margins).

**Normalisation:** none for the parts. The manifest `id` and the tiles' `name` come from
`--id`/`--name`, and a chunked build must pass the same `--name` to every chunk. The `sources`
are per call.

**Known limit:** two neighbouring tiles in *different* z11 cells decide their common edge in two
different frames. Their route ends still match (WGS84 split, ≤ 1 mm). Their terrain and ground
edges agree only to float/quantisation precision (≤ 1 quantum, see the Linz test), not
bit for bit. Inside a z11 cell every edge is exact. `build-tiles.yml` should cut chunks along
z11 cells (8 × 8 tiles), so a chunk pays the margin only once.

**Cost:** a chunk of an 8 × 8 cell decides 10 × 10 tiles (1.56×). The margin tiles skip the
expensive output (meshes, ground mesh, zstd), so the measured cost is lower (see the PR).
