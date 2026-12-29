# Constrained ground (`ground.bin`, ADR 0018)

Status: **stage 3, on by default.** `build-region` writes the part for every tile of a region
(`RegionConfig.ground`; `--no-ground` leaves it out, `--ground-tile` / `ground_tiles` = only these
tiles, as the stage-2 pilot did). The tile edges are decided once for both tiles along them (see
"Tile edges"), so neighbouring tiles meet exactly. This page is the importer's design note and
the game contract (`contract/ground-mesh`, `contract/ground-rollout`).

## What the importer decides

Per tile, a planar **arrangement** of faces in the tile frame covers the tile quad exactly once.
Every face has a class:

| class | heights | look (game) |
|---|---|---|
| `road` | decided: every ring vertex carries the stage-1 surface height | asphalt (roads material) |
| `sidewalk`, `path` | decided (raised sidewalks include the kerb) | paving (sidewalks material) |
| `paved`, `paving`, `gravel`, `sand` | terrain (surface.bin classes, from the OSM polygons) | the surface.bin looks |
| `rail` | terrain (the carved ballast bed) | gravel / terrain |
| `water` | terrain (the carved bed under water.bin's surface) | terrain |
| `ground` | terrain | terrain material (ground cover, surface raster as today) |
| `hole` | — (tunnel portals): not meshed | — |

- **Decided** faces: the height of a ring vertex is the topmost road/sidewalk/path triangle of
  today's meshes there (so the junction planes and ribbons of the profile solve, importer#17).
- **Terrain** faces: ring vertices shared with a decided face are **pinned** to that face's
  height (the highest one if several meet), so the ground meets the road and sidewalk edges
  exactly. The other vertices carry `HEIGHTFIELD`: they follow the tile's heightfield.
- **Priority** where footprints overlap: road > sidewalk > path > hole > rail > water > the
  surface areas (later paint wins, as in surface.bin; a grass paint makes ground again) > ground.
  A hole never removes a decided face: those are layer-0 ground (a road entering a tunnel is not,
  there), so a road beside a portal or over a culvert opening keeps its surface. Layer 0 is told
  against the terrain as carved by the roads and under the bridge decks, not by the water, rail
  and cutting carves (which may deepen the terrain under a road at a culvert or a portal). It has
  each road over its own ground (`carve(nearest=)`; where two roads lie on different levels, as
  at a bridge end, the lower one's): the terrain itself takes the lowest road within
  reach, also further down the same road, which put it a metre under the steep Seeweg (17 %) and
  let single road triangles there drop out of layer 0: strips of bare ground across the road.
- Only layer-0 ground enters: road/sidewalk parts on bridges and in tunnels are left out (decks
  and tubes stay with STRUCTURES).
- **Tile edges:** every tile's arrangement ends at its tile edges, whose vertices and heights are
  decided with the neighbour tile (next section): both tiles carry the same vertex sequence
  there, with explicit heights, so the ground of the two tiles meets without a gap or a step.
  (The road/sidewalk *meshes* of meshes.glb still go to the tile that holds a triangle's centre,
  for games without the part.) Only with `ground_tiles` (some tiles without the part) a ground
  tile still meets regular neighbours: its owned road faces reaching past the quad are reported
  as `seam_faces` (the stage-2 pilot limitation: overhangs not drawn, z-fighting on the other side).
- **Chunks:** faces never cross the lines x, z = k · 256 m of the tile frame, so the game can
  mesh chunk by chunk; chunk and tile edges are breaklines whose vertices both sides share.
- **No slits in a decided surface:** gaps narrower than 6 cm (`SLIT`) inside a road, sidewalk or path
  footprint are closed. They come from rounding (the triangles are rounded one by one before the
  union, or the two sides of a shared edge can part by a millimetre) and from ribbons that just
  miss each other (up to 4.7 cm in Linz). Left open, such a slit is a sliver of terrain, and where
  it reaches the kerb its vertices are pinned to the sidewalk or wall top: the mesher then stands a
  solid wall across the lane (0.94 m high near the stop Langfeldstraße until 2026-12).
  `_close_slits` closes the
  outlines after the simplification; `_absorb_slits` gives what later rounding opens again, a
  hairline face with ≥ 90 % of its outline on one decided class, that class. An island stays
  ground, but one sharper than about 20° can lose the end of its tip (20 cm at 10°, 1 m at 3°).
  `tools/road_obstacles.py <region>` lists what still stands in a carriageway (slits, bare ground,
  buildings, supports, parapets) with height and collision told apart.
- **Simplification:** decided outlines are simplified to 2 cm and re-split to ≤ 5 m edges (their
  heights are linear in between); area outlines to 25 cm.
- All coordinates and heights are snapped to the **millimetre lattice** (OverlayNG snap rounding);
  shared edges have identical vertices (the arrangement is noded once).
- **No crossing edges:** the game triangulates each face, and at the coarse LODs each chunk's
  outline (edges with no other face of the chunk beside them), with crossing constraints not
  allowed and no tolerance; one face or outline it cannot triangulate, or a ring with the wrong
  orientation, makes it ignore the tile's whole part (the tile keeps its terrain and road meshes).
  A needle a fraction of a millimetre wide between two nearly collinear outlines can fold over
  itself once its tip is fitted onto the tile edge (tile 14/8841/5676 until 2026-12), and a vertex
  can lie on another edge of its face (a T; scaled from millimetres to metres it may land a hair
  off the edge): where a vertex lies on or within 5 mm of an edge it crosses or touches, it is put
  into that edge in every face that has the edge (`untwisted` in the tile stats), so the faces on
  both sides keep sharing it; a spur (out and back along one edge) in a terrain face, or one an
  insertion leaves, is dropped (`spurs`), every face changed is looked at again, and the rings are
  oriented again afterwards. Never into an edge
  along the tile edge between two consecutive decided points (the neighbour tile has no vertex
  there; `untwist_skipped`). A face whose rings or chunk outline still cross, overlap or touch in
  a T, with a ring the wrong way round or without area, or with an edge twice in a terrain face
  that no decided face shares (the game splits it at the grid lines once per use), is counted as
  `rejected_faces` (where: `rejected_at_mm`) and the build warns (`ground_mesh.check_faces`; a
  spur in a decided face and rings meeting at a shared vertex are fine, as in the game).

## Tile edges (stage 3)

`ground_seams` decides every tile edge of the region once, for both tiles along it (rule 2–4 of
`contract/ground-rollout`):

- **Where:** an edge runs between two geodetic tile corners. Its points are geodetic (lon/lat on
  the Web-Mercator edge, linear in lon/lat, and an ellipsoidal height): the same 3D points for
  every tile, independent of any frame. Each tile
  transforms them into its own frame and snaps x, z (and the heights) to the millimetre lattice.
  At terrain height the shared edge therefore leans off the tile's straight quad (`tile.json`
  `corners`, at ellipsoidal height 0) by about h · d / R (d = distance from the tile centre: ~4 cm
  at 300 m, ~0.5 m at 2500 m, ~0.75 m at 4000 m on z14) and follows the bulge of the
  constant-latitude edges — intended: that is where the two tiles coincide. A tile edge is an
  edge used by exactly one face; which side it lies on is best told geodetically (its vertices'
  lon/lat lie on the Mercator edge to the millimetre at any height, as `ground_seams._side_points`
  does) or with a tolerance that grows with the height, not a fixed distance to the corner lines.
- **Points:** the edge split evenly into pieces of at most 3 heightfield spacings (≤ 4.8 m at
  z14; the smaller spacing of the two tiles), plus every crossing of a face outline (decided
  footprints, areas, holes) or chunk line of *either* tile with the edge, each computed in that
  tile's frame on the edge at terrain height. Points closer than 5 mm merge: a corner wins over a
  crossing, a crossing over a split point, crossings become their mean. The outline crossings of
  a tile are noded a millimetre or so off their merged point; the arrangement moves every vertex
  it has on the edge onto the nearest edge point (within 5 cm) and inserts the edge points a face
  passes along the edge, so the edge points are a tile's only vertices there and each face ring
  along the edge carries all of them. Corners are decided once over all (up to four) tiles.
- **Heights (explicit, never `HEIGHTFIELD`):** per point the terrain height = the mean of both
  tiles' final heightfields (bilinear, where the geodetic vertical meets them), and per decided
  class that touches the point (within 5 mm of its footprint in either tile) that class's surface
  height (the mean over the tiles it touches; the same road triangles, so they agree). Every
  face carries ONE height at an edge point: the topmost decided height there, else the terrain
  height — the same 3D point in both tiles. (The two tiles may put different classes next to an
  edge piece, e.g. a path on one side where the other's road wins after simplification; with one
  height per point the surfaces still meet.) A kerb crossing a tile edge therefore has no step
  right at the edge: the road face rises to the kerb top at that one point (a wall inside the
  tile still closes the step up to there).
- **Region border:** edges with one tile follow the same rules with that tile alone. Such an edge
  was not decided with the tile beyond it: a tile of another build (another region, an on-demand
  tile) places its points at the same lon/lat but splits, crosses and heights it on its own data,
  so the two need not match. `tile.json` `ground.shared_edges` (four booleans, edges NW–NE, NE–SE,
  SE–SW, SW–NW) tells which edges were decided with the neighbour tile; on the others the game
  keeps its skirt.
- **Game rule (contract rule 5):** an edge of one face whose two vertices both carry explicit
  heights is linear between them: not split at grid lines, kept at every LOD, no skirt when the
  neighbour has the part. The reference mesher does the same (it still cuts such an edge at the
  grid lines, but the cut points take the linear height: the same surface).
- **Conform pass:** toward a ground neighbour of the same build (`shared_edges`) the outermost
  heightfield row or column is conformed too; toward the region border it stays as carved.

`tools/ground_seams.py <region>` checks the edges: per shared edge equal vertex counts and the
largest 3D distance between matching vertices (expect ≤ 1.5 mm), and per tile the reference
mesh's cracks and non-manifold edges (expect 0).

## The heightfield on a ground tile (conform pass)

The game's terrain faces follow `terrain.bin`, so on a ground tile the heightfield must meet the
decided edges instead of carrying the road carve (ground 0.25 m under the road surface across
the half width + 2 m, blended back over 4 m: next to every pinned edge the grass would dive
~25 cm within half a metre). After the regular carves (roads → water → rail → structures,
`contract/tile-parts`) and before quantisation, `ground_tile.conform` reshapes the samples near
the decided surfaces (layer-0 road, sidewalk, path faces; E = the topmost decided surface at the
nearest outline point, i.e. the pinned height there; d = the distance to it):

- **Outside** the footprints, within 13 m: `E + (DEM − E) · smoothstep(d / 4 m)`, limited to
  `E ± d / 1.5` (an embankment or cutting at 1:1.5 where the road lies far above or below the
  ground; it may reach past the 4 m shoulder, up to ~8.7 m of height).
- **Inside**, within one cell diagonal of an outline: the decided surface height at the sample,
  so bilinear sampling at the outline (pinned vertices, grid crossings of terrain edges that end
  there) gives the edge height. **Deeper inside** the road carve stays (the game never samples
  there; it keeps games without `ground.bin` working away from the edges).
- Samples outside the footprints that a later carve changed (water bed, rail bed, tunnel
  cuttings, under decks) keep it (the edge samples inside take the surface height regardless), and
  the outermost rows and columns (beyond the quad, shared with the neighbour tiles) stay as
  carved, except toward a ground neighbour of the same build (stage 3: it conforms too). The
  decks carve runs once more afterwards, so a bank never reaches into a bridge deck.
- **At the tile edges** the heights are the explicit ones decided with the neighbour ("Tile
  edges"); next to them the terrain faces follow each tile's own conformed heightfield. A path
  crossing a tile edge is draped on each tile's conformed terrain, which agree up to the
  quantisation and the conform of each frame; at the edge itself both tiles carry the mean.
  With `ground_tiles` next to a regular tile (pilot): within one cell (~1.6 m) of the quad the
  terrain still dips toward the carve where a road crosses, and a path ribbon can step by up to
  ~0.25 m at the seam.
- **Paths** are draped once, onto the terrain conformed to the roads and sidewalks, and the
  terrain is then conformed to all decided edges including the paths (draping again would lift
  them by their lift again). Their meshes.glb ribbons and `ground.bin` faces use those heights.
- What stands on a road or sidewalk with a lift above the road carve (route points, stops,
  lamps, signals and other objects with a road/sidewalk surface) keeps today's height: the
  terrain as carved under the roads (before the pass) + its lift. On the conformed terrain the
  edge samples are at the surface, so terrain + lift would float. This also keeps the route split
  points and the objects a neighbour tile owns on the pilot's ground where they were: regular
  tiles are byte-identical. Buildings, trees and ground objects stand on the conformed terrain.

**Fallback:** a game without `ground.bin` draws the conformed heightfield under today's road
meshes: near the road edges the terrain reaches the road surface and pokes through in places.
Accepted: stage 3 makes `ground.bin` the ground (`--no-ground` builds the old output).

`tools/ground_pilot_metrics.py` reports `edge`: the heightfield (bilinear) at the pinned terrain
ring vertices minus their pinned heights (per decided class), and along the decided outlines the
heightfield 0.5 / 1 / 2 m outward minus the edge height.

## `ground.bin` v1 (part_version 1)

Optional part in the manifest `parts` with `"part_version": 1` (`contract/tile-parts`); a game
that does not know it, or a newer version, skips it and draws today's terrain + road meshes.
`tile.json` gets `"ground": {"encoding": "ground-v1", "classes": [...], "chunk": 256.0,
"faces": F, "vertices": V}`. Little-endian:

```
char[4]  "OBGD"
u32      version (1)
u32      V            vertex count
u32      F            face count
i32[V][2]  x, z       tile frame, millimetres; sorted by (x, z)
F times:
  u8     class        index into tile.json ground.classes
  u8     reserved (0)
  u16    R            ring count (1 outer + holes)
  u32[R] ring sizes
  R times:
    u32[n] vertex indices    outer ring with positive shoelace area in (x, z) (clockwise seen from
                             +y, since z points south), holes negative,
                             each starting at its smallest index
    i32[n] heights           millimetres (tile frame y), or -2^31 = follow the heightfield
```

Faces are sorted by the first vertex of their outer ring, holes by their first vertex: the same
input gives the same bytes.

A reader must check every count against the bytes left before using it, and reject (skip) the
part on a bad magic or version, a class ≥ the class count, a face without rings, a ring with
fewer than 3 vertices, a vertex index ≥ V, a `HEIGHTFIELD` height on a decided face (road,
sidewalk, path), or trailing bytes (`GroundPart.decode` does).
`tile.json` `ground.preview` is true for a debug `--ground-preview` build (see below).

## How the game meshes it (contract proposal)

1. Per face (chunk by chunk): a constrained Delaunay triangulation of its rings.
   - Decided faces: the ring vertices only; heights linear inside.
   - Terrain faces: plus the heightfield samples of the LOD step strictly inside the face, with
     their heightfield heights; `HEIGHTFIELD` ring vertices take the bilinear heightfield.
   - A ring edge of a terrain face that is not also an edge of a decided face is split where it
     crosses a grid line of the LOD step (x or z of a sample), and the split points take the
     bilinear heightfield, so long edges (chunk lines, the quad, area outlines — even between
     two pinned vertices, e.g. a chunk line from one road to the next) follow the terrain
     instead of a straight chord. Both faces along the edge split it at the same points. Edges
     shared with a decided face are linear between their ends (the decided face's surface), as
     in the reference mesher; so are tile edges (an edge of one face) with explicit heights at
     both ends — the stage-3 tile edges (see "Tile edges").
2. Where two faces meet with different heights at a shared vertex, a **vertical wall** closes the
   step along that shared edge (kerbs; path ends at a road), facing the lower side, kerb material.
3. Faces of class `hole` are not meshed (portal openings; the tunnel tube comes from
   structures.bin).
4. The same triangles are the collision of the tile (per chunk near the bus); the heightfield
   collision and terrain meshes of that tile are not built, nor the `roads_*`, `sidewalks_*`
   and `kerbs_*` nodes of meshes.glb (they stay in the file for older games) — **except** the
   `*_elevated_*` nodes: on a ground tile the importer moves every road/sidewalk/kerb face that
   is not layer-0 ground (bridges, tunnels, and junction surfaces off the terrain next to them)
   into `roads_elevated_*`, `sidewalks_elevated_*`, `kerbs_elevated_*`, and those are still drawn
   and collided. Markings, buildings, objects etc. are unchanged.
5. CDT: deterministic for the fixed input order with exact predicates; ADR 0018 names
   artem-ogre/CDT (header-only C++, MPL-2.0). No extra points on decided faces, no FMA.
6. LOD (pilot: LOD 0 only, 4.8 m = every 3rd sample). Proposal for stage 3: LOD 1/2 take every
   10th / 40th sample inside terrain faces and drop decided faces narrower than the step into the
   surrounding terrain face (their outline vertices stay), so roads stay visible at distance.

## Reference mesher (importer)

`ground_mesh.mesh` is the importer's reference: GEOS (shapely ≥ 2.1, already a dependency)
nodes all face outlines together with the heightfield grid lines (one snap-rounded union), terrain
pieces are triangulated per grid cell (whole cells as two triangles, cut cells by GEOS's
constrained Delaunay triangulation), decided faces are merged back from their pieces (their
outline keeps the grid crossings, so no T-junctions) and triangulated by their rings. It reports
cracks (edges with one triangle off the quad and holes), non-manifold edges and the walls. GEOS has
no Steiner points, so the reference cuts terrain faces along the grid instead; a CDT with the
samples as points (the game) yields fewer triangles for the same constraints.

`ground_preview=True` (debug only) writes this mesh into the pilot tile's meshes.glb under names
today's game already draws and collides with (`roads_ground_*`, `sidewalks_ground_*`,
`kerbs_ground_*`, `terrain_ground_*`) instead of its road/sidewalk/kerb nodes, and sinks the
tile's heightfield by 3 m under it — so the pilot can be looked at without game changes.

The regular build does not run the reference mesher (only `--ground-preview` does);
`tools/ground_pilot_metrics.py <region> <z/x/y>` compares a tile against today's output (build
the region once more with `--no-ground` for the comparison), `tools/ground_seams.py <region>`
checks the tile edges.
