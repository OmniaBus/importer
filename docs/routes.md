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
  rounded to 1 mm. Heights as in 0.8: the terrain carved under the road plus `ROAD_LIFT`, that is
  `GROUND_BELOW_ROAD` (0.15 m) below the decided road surface. On a bridge or in a tunnel the
  points lie at the way's decided level. A tram way that is no road takes its rail top (embedded in
  a street: the rail top less `GROUND_BELOW_ROAD`, i.e. where a bus there lies).
- `lane_offsets` (one per point): the centre of the rightmost lane, metres right of the line,
  of the way that leads to the point. Where the road goes straight on with a smaller offset, its outer
  lane ends, and the point there has the smaller offset already: the bus moves over before the node, 10 m
  along the road per metre sideways (`route_lanes.in_lane`). Where no OSM node lies at the place the change
  begins, a point is put in there. Where the route takes an exit or the right branch of a fork (it turns
  right, and another road goes on to the left of it) the lane leads on, and the bus keeps it up to the node,
  unless the way ahead is a tunnel or bridge (its walls follow its own line). Where it passes an exit on the
  right, the outer lane leads to the exit: the bus is out of it at the node. Between a two-way and a one-way
  road the bus keeps its lane up to the node (their lines lie differently in the carriageway). Behind a turn
  into a narrower road a point 8 m after the node has the new road's offset, if the next point is more than
  9 m away. At a tile
  edge the offset is the one in between.
  The bus drives `points` shifted right by it.
- `seq`: the relation's separate passes through this tile, numbered from 0 in the relation's way
  order. It is local to the tile. 0.8 had `piece`, a region-wide index; 0.9 drops it.
- **Edges.** A piece that leaves the tile ends exactly on the tile edge: a meridian or parallel
  of the Web-Mercator grid. The crossing is found in WGS84 by linear interpolation between the two
  OSM nodes, so it depends only on those nodes. Its height comes from the decided line of the
  way there, on the same reference as the other points: the road network profile
  (`PROFILE_SNAP`), or the rail top of a tram's tracks (`RAIL_SNAP`). The inner points sample the
  1.6 m heightfield (with its junction planes), so a split point can sit up to ~0.15 m above the
  line through its neighbours (Linz lines 38/33: +1 to +13 cm, tested). Both tiles place that geodetic point in their own
  frame, so the two ends are the same point to 1 mm (output rounding). A way that is neither a
  road nor a track falls back to each tile's own road surface: horizontally the same, vertically
  only as close as the two heightfields (a few cm). A piece shorter than 0.05 m that only clips a
  tile corner joins the piece before it, so a piece may end a few centimetres past the tile's edge.
- A gap in the relation (ways that do not connect, or a way missing from OSM) ends a piece
  without a continuation. That piece's last point is not on the tile edge.

- `stops` (optional, additive; ADR 0020 §1, WP-S1): the stops this relation serves on this piece,
  `[[stop key, platform, side], ...]` in the order of the catalogue's variant. Left out when there
  are none, so such a piece is byte-identical to before.
  - `stop key`: the catalogue's stop id (the stop position, else the platform; negative for ways).
  - `platform`: the platform's id by the same convention; the stop key again for a stop that only has
    a platform; `0` = none known. The pairing is per relation (one stop node often serves both
    directions) and is the catalogue's own function (`catalogue.pair_stops`). Only a stop left without
    a platform takes the nearest platform of its name within 40 m on the right of the bus.
  - `side`: `"right"` or `"left"` of the travel direction, from the platform's position beside the
    route within 30 m of the stop; `"right"` without a platform.
  - The piece is the one that passes the stop (`stop_match.py`, the catalogue's `stop_m` rule), also
    where a street is driven twice. A stop exactly on a tile edge belongs to the piece that ends
    there; its own `stops` entry may lie in the neighbouring tile. A stop more than 150 m from the
    relation's ways (as far as the extract has them) is on no piece.
  - No distances or times: those are in the line catalogue (`stop_m`, `run_s`).
  - Linz, 2026-12-01: 248 relations, 3058 stops, 58 of them `left` (tram island platforms, termini,
    a few bus stations). Lines 38 and 33: every stop has a platform, all on the right.

**Stitching (reference: `route_pieces.stitch`, `route_pieces.variant`).** Start with the piece of
the relation in the start stop's tile that is nearest the stop (distance to its segments). A
piece whose nearest point to the stop is its very last point loses: a circular line ends next to
its first stop too. Remaining ties go to the lower `seq`. From each piece's last point, continue
with the piece of the same relation, in one of the 8 neighbours or the same tile, whose first
point lies within **0.05 m** after transforming into that tile's frame (exact transform through
ECEF, `grid.godot_transform`). Of those not used yet, a piece in **another tile** wins, then the
nearer one, then the lower `seq`. A route that turns back at a tile edge starts its next pass in
the same tile at the very same point, but it drives on into the neighbour first. No match means the relation ends there, or the next tile
is not loaded (ADR 0019 §4.8 decides which).

Golden reference for the game: `tests/fixtures/routes/line38.json`. It holds both directions of
line 38 (r32260, r1148636), stitched from the Linz extract of 2026-12-01, in the frame of each
variant's start tile, with the tile and `seq` of every piece, the stops matched by id, and `served`:
`[stop key, platform, side, tile, seq]` of the pieces' `stops` in route order.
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
omniabus-import build-tiles --pbf P --dem D --geoid G [--tile Z/X/Y [Z/X/Y ...]] [--range 14/x0-x1/y0-y1 [...]] --out DIR
    [--name NAME] [--id ID] [--max-tiles 120] [--min-dem-coverage F] [--region-keys K] [--water-polygons SHP] [--no-ground]
```

It writes a normal region directory (`manifest.json` + `<z>/<x>/<y>/<part>.zst`) with exactly the
requested tiles. No line list is needed. Each z11 cell is decided as a whole (below), so the
inputs must cover the requested tiles' **whole cells plus one tile ring**, and the `.osm.pbf`
another `TRANSIT_MARGIN` (0.02°) for the transit relations: about 4 km around the cell at Linz.
Missing data is no error: margin tiles outside the DEM take the nearest height. But the inputs
are part of a tile's identity. **Every build of a cell must use the same files** (the same cut
of the extract); otherwise its tiles are not byte-identical. `--max-tiles` limits the written tiles,
and a call may decide at most 4 × that many (one whole cell is always allowed): a few cells, not
scattered tiles.

### Chunk purity (ADR 0017 §6)

A tile's parts are **byte-identical** whether it is built alone, in one chunk or in another.
Tests: `tests/test_build_tiles.py` (synthetic, every part) and `tests/test_linz_routes.py`
(Linz, opt-in).

The road profile is one least-squares solve over the whole area a build decides
(`profile_solve.py`). Every change of that area moves all heights a little, and near a junction
plane a threshold can flip. With a plain margin of one ring around the requested tiles, one Linz
tile built alone differed from the same tile built in a pair by up to 16 cm in a few junction
clusters 800 m inside it. So a build never decides "the requested tiles plus a margin". It
decides a **fixed area per frame cell**:

1. **Frame cell.** Every tile belongs to the cell `FRAME_CELL_LEVELS` = 3 zoom levels up: the z11
   cell for z14 tiles, 8 × 8 tiles (~13 × 13 km at Linz). The cell gives the working frame (the
   ENU frame at its centre) and the reference height (a 9 × 9 DEM probe over the cell).
2. **Decision area.** A build decides the **whole cell plus `margin_rings` rings** around it
   (at least one ring, and at least `DECISION_MARGIN` = 1000 m: 1 ring at z14, so 10 × 10 tiles).
   It decides roads, profiles, junctions, structures, rail, buildings, lamps and objects, and
   uses the same inputs whichever tiles are requested. Terrain and ground are computed only
   for the requested tiles and their 8 neighbours, and only the requested tiles are written. A
   call that spans several cells decides each cell on its own.
3. **Ground edges** are shared (`shared_edges` `true`, decided once from both tiles) only
   between tiles of the **same cell**. An edge or corner on a cell boundary is decided from the
   cell's own tiles, and the game keeps a skirt there (`false`), as at a region border today. This
   holds in every build.

Inside a cell, every edge is exact. Across a cell boundary the two tiles come from two
different decision areas. Their route ends still meet: the split point is the same lon/lat to
1 mm, and the heights agree to the profile difference of the two cells, a few centimetres
(tested ≤ 0.05 m on the fixture). Their terrain and roads at the boundary agree only to that
precision, so the edge keeps a skirt.

**Normalisation:** none for the parts. The manifest `id` and the tiles' `name` come from
`--id`/`--name`; every chunk must get the same `--name`. `sources` are recorded per call.

**Chunks and cost.** `build-tiles.yml` should cut chunks along z11 cells: one cell = 64 tiles,
≤ 120 per job. Such a chunk decides 100 tiles (1.56×) and computes terrain for those 64 tiles
plus the 36 tiles of the ring. A single tile rebuild still decides its whole cell (100 tiles)
and computes 9 terrains. See the PR for measured times.
