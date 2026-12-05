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

- **Road bridges** (in the road network, `road_network.py`, `profile_solve.py`): decks are
  solved *with* their approaches, so the grade is continuous at every abutment. The first
  profile-solve pass treats a deck as a smooth link between its approaches (no terrain on it).
  Then every bridge component (bridge ways chained end to end between ground roads) gets a
  **floor** per support point: the straight line between its two anchors, raised where anything
  of a lower layer passes underneath — ground roads, ground paths, railways, waterways and lower
  bridges — so that thing keeps its clearance plus the girder depth. The second pass solves the
  decks again together with the ground, above their floors (`solve_profiles(floor=…)`: a lower
  bound, not a fixed height). Requirements are spread along the deck with the grade (road 6 %,
  path 8 %) and capped by what the grade allows from the ends; only ways that actually cross
  the bridge count (at more than ~25°; tram tracks or sidewalks along the approach do not).
  Where a crossing road or railway cannot be cleared within the grade (a short overpass whose
  approaches sit low in the terrain model), the approaches are raised into ramps at the grade,
  at most 8 m; the ramp is a floor too, so the solve rounds it off (the road carve builds the
  embankments). Other requirements (waterways, paths) are never asked above what the grade
  allows. Components that are not a simple chain (ramps joining on a bridge, interchanges) get
  floors from their requirements (capped by the grade from the nearest approach) and are solved
  the same way; their approaches are not raised. Near a bridge end the road may leave the
  terrain range (the bare-earth model has a gap at a bridgehead), less so further out
  (`RISE_GRADE`); at a tunnel portal it may not. Components are solved lowest layer first, so a
  bridge over a bridge clears it. In an interchange the decks form one connected network:
  components are split by layer (a point belongs to the lowest layer of its bridge ways), so a
  flyover (`layer=2`) joined to the decks below it (`layer=1`) is solved after them, anchored
  where it meets them, and clears them where it crosses. A way sharing a node with the
  structure (its approach, a deck it branches off) counts only where it crosses the structure
  away from the shared nodes (a flyover passing back over the deck it left). A bridge whose
  `layer` tag changes along it (no junction there) stays one chain; it is solved at its highest
  layer ahead of that layer's other decks and clears every deck built before it. Known limit:
  two such bridges crossing each other's lower part (a scissor) are only cleared in one order.
- **Merging decks** (a ramp joining or leaving a deck at a node, the two leaving it within
  30° of each other): the solve holds the lower-class deck level with the other where their
  surfaces touch, up to 80 m from the node (`profile_solve._level_ties`), so merging lanes
  have no step between them.
- **Report**: crossing decks that still leave less than the lower deck's clear height (the
  grade limits did not allow more) are listed by the build (`stacking_conflicts`, a warning
  with the OSM ids), not hidden.
- **Clearance** (what a deck leaves above the surface below): roads `maxheight:physical` as
  tagged, else the signed `maxheight` + 0.1 m, `maxheight=below_default` 3.8 m, otherwise (also
  `maxheight=default|none`) 4.5 m; paths 2.5 m; railways 5.7 m above the rail; rivers and canals
  3 m (navigable: `CEMT`, `boat`/`ship=yes`, 7 m), streams 0.8 m, ditches 0.5 m. Waterways are
  cleared from their water surface (`water.Water.surface_at`); pier placement, arch room and
  tied-arch decisions look at the water surface where it is above the ground; pier feet stand
  on the water-carved bed (the water carve runs before structures).
- **Path bridges** (outside the road network): the smoothest line above the same floor,
  anchored on the ground at their chain ends. Roads and railways below are cleared in full:
  the deck climbs up to 50 % (stairs, steep ramps) and where even that cannot reach the
  required height its end stands raised on its abutment (stairs or lifts beside a footbridge
  are not part of the bridge way).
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
  Girders thin to 60 % over the last 20 m before a true end, are never deeper than the room
  above what passes underneath (at least 0.3 m), and beam bridges with spans of 40 m or more
  get their depth by span instead of total length, 1.6 times deeper over the piers (haunches
  fading out over a quarter span).
  Grouped decks sit under the lowest member surface at each station. Decks of one outline side
  by side (both carriageways, the tram tracks between them) meet halfway between their
  centrelines, without a railing between them, and put their piers where the outline's main
  deck has them (one pier wall under the full width).
- Parapets: steel railing where a sidewalk or path runs along the edge (wooden on wooden
  bridges), stone on stone/brick bridges, concrete otherwise; rail decks get railings.
  Decks of roads that merge or diverge on a bridge (they share a node) and decks of one outline
  run side by side near a junction: a deck is cut where the other comes alongside (within
  0.75 m of height) or leaves it, and the pieces alongside have no parapet on
  that side (it would stand in the other's lane; the parapet type is per deck). Pieces are at
  least 10 m long, share the cut point and are open there.
- Supports: an abutment at every true end (2 m wide, front face 3 m inside the deck end) unless a
  way passes right under that end; piers
  spaced by type (beam: road 35 m, rail 30 m, path 25 m; arch 60 m, truss 70 m, tied arch
  120 m, suspension 150 m, cable-stayed 120 m), shifted up to a third of the spacing to stay off
  every way passing underneath (also ramps branching off under the deck), only where the deck is at least 2 m above the ground; wall piers
  under wide (> 12 m), rail and long (> 150 m) decks, round columns otherwise. Foot = lowest
  carved ground of that tile under the footprint − 0.5 m.
- Mapped `bridge:support=pier` nodes under a deck set its pier stations (one pier per 5 m);
  spans they leave open get generated piers only beyond 2.5 times the type's spacing (at
  most 120 m for beam bridges, side decks of cable-stayed or suspension bridges included); a
  pier under a lower deck that the deck crosses is not taken. Pylons stay where `_pylons` puts them.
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
