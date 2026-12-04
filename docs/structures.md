# Bridges and tunnels (`structures.bin`)

The importer decides the course and height of every way on a bridge or in a tunnel and the
structure around it. The road, path and track **surfaces** stay where they are (roads, sidewalks,
kerbs and markings in `meshes.glb`; tracks in RAIL's part). The optional part `structures.bin`
(`part_version` 1, binary layout: contract `structures` in the project memory, game spec in
`omniabus/docs/formats/`) carries the rest: deck bodies with parapets and supports, tunnel tubes,
culverts and the terrain holes at tunnel portals. Code: `src/omniabus_importer/structures.py`.

## What counts

| OSM | Result |
|-----|--------|
| `bridge=*` (not `no`) on `highway=*` or `railway=rail|light_rail|tram|subway|narrow_gauge|…` | deck |
| `man_made=bridge` (closed way) | outline: gives type and material to the bridge ways running at least 60 % inside it. Every **road** on it gets its own deck (both carriageways of a motorway, ramps) at its own height; paths and tracks within 20 m of a road ride on that road's deck (widened to cover them, never wider than the outline; paths are levelled onto it). Without a road, the longest chain carries the rest (parallel tracks) |
| `tunnel=yes|covered` on a highway or railway | tunnel (tube between portals, open cuttings where the ground is too low) |
| `tunnel=culvert|flooded` on `waterway=*` | culvert (pipe; `carries` = water) |
| `tunnel=building_passage|passage` | left out as before (not a tunnel; contract `structures`) |
| `covered=yes` (arcades) | ordinary ground way, no structure |
| tunnel components with fewer than two connections to ground roads | left out (underground garages, ramps) |

`layer` orders crossings (default 1 on bridges, −1 in tunnels, 0 otherwise); `bridge:structure`
(`beam`, `arch`, `humpback`, `truss`, `suspension`, `cable-stayed`, `tied-arch`) and
`bridge:material` / `material` choose the deck type and material (defaults: concrete; steel for
truss, suspension and cable-stayed bridges).

## Heights

- **Road bridges** (in the road network, `road_network.py`): the support points of a bridge
  component (bridge ways chained end to end between two ground roads) follow a vertical curve
  between the two anchors: a crest of 0.4 % of the length (at most 1 m, none under 15 m), raised
  where anything of a lower layer passes underneath — ground roads, ground paths, railways,
  waterways and lower bridges — so its surface keeps its clearance (road 4.5 m, path 2.5 m,
  rail 5.7 m above the rail, river/canal 3 m, stream 0.8 m, ditch 0.5 m) plus the deck depth.
  Only ways that actually cross the bridge count (at more than ~25°; tram tracks or sidewalks
  running along the approach do not). Grades are limited (road 6 %, path 8 %); where a crossing
  road or railway cannot be cleared within the grade from the ends (a short overpass whose
  approaches sit low in the terrain model), the approaches are lifted into ramps at the grade,
  at most 8 m (the road carve builds the embankments). Other requirements (waterways, paths)
  are never asked above what the grade allows. Navigable rivers (`CEMT`, `boat`/`ship=yes`)
  need 7 m.
  Waterways are cleared from their water surface (`water.Water.surface_at`), and pier
  placement, arch room and tied-arch decisions look at the water surface where it is above the
  ground; pier feet stand on the water-carved bed (the water carve runs before structures). Components are solved
  lowest layer first, so a bridge over a bridge clears it. Components that are not a simple chain
  (interchanges) interpolate between their two nearest anchors as before.
- **Path bridges**: the same curve, anchored on the ground at their chain ends.
- **Rail bridges and tunnels** (cross-pair rule with RAIL): the track level runs straight between
  the track levels at the structure ends (`structures.straight_level`, ground + 0.65 m); deck top
  and tube floor are the formation, 0.65 m below the track.
- **Tunnels** (road, path, rail; contract `tile-parts` 13:30/14:15): floor = min(straight between
  the two ends, ground − clear height − 1.5 m cover), grade-limited with ramps at the portals.
  Clear height floor to crown: road 5.5 m, path 2.7 m, tram / light rail / funicular 5.0 m, heavy
  rail 6.5 m; grade: road 7 %, path 8 %, tram 6 %, heavy rail 2.5 %. Rail is judged on the
  ground at the track centre (as RAIL's own `tunnel_profile`); `structure_profiles()` maps each
  OSM way id to its level (rail: track = formation + 0.65 m).
- **Culverts**: straight between the ground (stream bed) at both ends.

## Decks and supports

- Deck points every ≤ 2 m: centreline, top (road surface; rail: formation), width to the left
  and right outer edge (surface half width + 0.5 m parapet margin; on an outline: the distance to
  the outline along the cross-section), depth (road 0.8–3 m, rail 1.2–3.5 m, path 0.4–1.5 m by
  length; arches: deep at the supports, thin at the crown, soffit kept above the ground).
  Grouped decks sit under the lowest member surface at each station.
- Parapets: steel railing where a sidewalk or path runs along the edge (wooden on wooden
  bridges), stone on stone/brick bridges, concrete otherwise; rail decks get railings.
- Supports: an abutment at every true end (2 m wide, front face 3 m inside the deck end) unless a
  way passes right under that end; piers
  spaced by type (beam: road 35 m, rail 30 m, path 25 m; arch 60 m, truss 70 m, tied arch
  120 m, suspension 150 m, cable-stayed 120 m), shifted up to a third of the spacing to stay off
  every way passing underneath (also ramps branching off under the deck), only where the deck is at least 2 m above the ground; wall piers
  under wide (> 12 m), rail and long (> 150 m) decks, round columns otherwise. Foot = lowest
  carved ground of that tile under the footprint − 0.5 m.
- An end where another deck continues (a junction on the bridge) has no abutment (OPEN flag).

## Tunnels

The tube runs where the lowest ground across it covers the clear height + 0.8 m, at least 4 m
long and never within the approach zone at the OSM ends (half width + 4 m for roads). Elsewhere
the tunnel is an open cutting, carved like a road. Each portal gets a terrain hole (tube width
+ 1 m each side) from the cutting outside up to where the ground is 1.5 m above the crown, so the
heightfield does not cover the tube mouth. Holes are listed in every tile whose heightfield they
touch (in that tile's frame). Tunnel roads are drawn at their real level (below the ground) and
get no street lights; trees and buildings above them are unaffected.

## Terrain carve passes

Order (contract `tile-parts`): roads → water → rail → **structures** (last). The structures pass
carves tunnel cuttings to road level (stopping before the portals, whose holes cover the gap) and
cuts ground that pokes into a deck: below the underside − 0.3 m in the spans; within 3 m of a
true end only 0.1 m below the deck top (the embankment is hidden inside the deck body there, the
abutment stands in front of it). Ground lower than that, and the ground above tubes, stays
natural.

## Tile split

Decks and tubes are cut where their owner tile changes (owner = tile holding the point, as
everywhere). The cut point lies on the original centreline and appears in both tiles with
interpolated width, depth and height; the piece ends get the OPEN flag there. Supports belong to
the piece above them. A tile without structures has no `structures.bin` and no `structures`
entry in `tile.json`.
