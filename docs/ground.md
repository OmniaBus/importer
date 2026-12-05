# Constrained ground pilot (`ground.bin`, ADR 0018 stage 2)

Status: **pilot, off by default.** `RegionConfig.ground_tiles` lists the tiles that get the part;
the regular output is unchanged otherwise. This page is the importer's design note and the
proposed game contract (`contract/ground-mesh`, owned by the game side once accepted).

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
- **Priority** where footprints overlap: hole > road > sidewalk > path > rail > water > the
  surface areas (later paint wins, as in surface.bin; a grass paint makes ground again) > ground.
- Only layer-0 ground enters: road/sidewalk parts on bridges and in tunnels are left out (decks
  and tubes stay with STRUCTURES).
- **Pilot limitation (one ground tile among regular ones):** road/sidewalk triangles go to the
  tile that holds their centre, so a few reach past the quad. Next to a tile without the part
  the ground stops at the quad: the pilot tile's overhangs are not drawn (a strip of the
  neighbour's carved terrain shows) and the neighbour's overhangs into the pilot quad lie on the
  ground road (same plane, z-fighting). The importer reports them as `seam_faces`. Once every
  tile carries the part (stage 3), tile edges are shared breaklines and this goes away.
- **Chunks:** faces never cross the lines x, z = k · 256 m of the tile frame, so the game can
  mesh chunk by chunk; chunk and tile edges are breaklines whose vertices both sides share.
- **Simplification:** decided outlines are simplified to 2 cm and re-split to ≤ 5 m edges (their
  heights are linear in between); area outlines to 25 cm.
- All coordinates and heights are snapped to the **millimetre lattice** (OverlayNG snap rounding);
  shared edges have identical vertices (the arrangement is noded once).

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
  the outermost rows and columns (shared with the neighbour tiles) stay as carved. The decks
  carve runs once more afterwards, so a bank never reaches into a bridge deck.
- **Pilot seam limitation:** keeping the outermost rows and columns as carved keeps the terrain
  continuous with a regular neighbour, but where a road or path crosses the tile quad the
  ground.bin terrain within one cell (~1.6 m) of the quad still dips toward the carve; and a path
  crossing the quad is draped on the conformed terrain on the ground tile but on the carved one
  on the neighbour, so its ribbon can step by up to ~0.25 m at the seam. Both go away in stage 3,
  when every tile carries the part and runs the pass.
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
Accepted for the pilot (not released); stage 3 makes `ground.bin` the only ground.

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
     in the reference mesher.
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

`tools/ground_pilot_metrics.py <region> <z/x/y>` compares a tile against today's output.
