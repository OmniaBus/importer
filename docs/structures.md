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
| `tunnel=yes` on a highway or railway, `tunnel=covered` on a minor road or railway | tunnel (tube from portal to portal at the OSM ends) |
| `tunnel=covered` or `covered=yes` on a major road (`motorway` … `tertiary` and their links), or on any other road (not a path) with a `tunnel:name` | covered road ("Einhausung", cut-and-cover box at ground level): box tube from end to end, the road at its own level (a `covered=yes` system shorter than 50 m without `tunnel:name`, e.g. under a building or skywalk, gets no box) |
| `tunnel=culvert|flooded` on `waterway=*` | culvert (pipe; `carries` = water) |
| `tunnel=building_passage|passage` | left out as before (not a tunnel; contract `structures`) |
| `covered=yes` on other ways (arcades, roofs over yards and platforms) | ordinary ground way, no structure |
| a building over or in a ground road of a bus route | never in the way of a bus: cut through like a building passage whatever the tags (bus ways that continue each other as one; the opening takes in the carriageway where that lies a little beside the mapped way; a low building is made high enough), a raised one over the carriageway (`building:min_level`, `min_height`) lifted to a bus's height (one that only reaches onto it is moved back), a wall reaching onto the carriageway moved back to 0.3 m beside it. Leftovers narrower than 1 m or smaller than 4 m² go too, unless they hold the building together (the wall between two bus roads side by side); a building standing in the road with nothing else left is not built; one that lies more than half on a carriageway without being crossed stays as mapped |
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
- **Roads under a railway bridge**: some terrain models carry the embankment through under a
  railway bridge. Where the terrain at the crossing is less than 3 m below the tracks
  (`BURIED_ROOM`; track level: between the terrain at the abutments of all bridge ways joined
  to each other, the nearer the more), it does not count as the road's ground around that crossing, under the bridge and
  12 m beside the track bed (`BURIED_MARGIN`): the road runs through smoothly instead of climbing
  to the tracks. A road with no other terrain at all keeps what it has. Known limit: where the
  bridge's end nodes are mapped inside the opening, the track level reads too low and an open
  underpass loses a few decimetres of its dip.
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
- **Level of a rail tunnel mouth** (`rail.approach_level`): where the arriving track can get to, at the
  tunnel's grade, from the ground 2–6 m before it, not simply the ground at the OSM node: a terrain
  model shows the wall over the mouth as a slope, and the node often lies up on it (4 m above the
  track at Linz's Bahnhofstraße, where the tunnel then came up through the street).
- **Level of a rail bridge end**: the mirror image. The node may lie down on the end slope of the
  embankment (4 m at Linz's Voestschleife, where the bridge hung too low over the road), so the track
  arrives no lower than it can get down to, at its grade, from the ground 2–30 m before the bridge. Where
  it comes out of a tunnel just before, the wall over that mouth does not count. Both rules follow the
  track across OSM's way splits, and leave out funiculars and rack railways: they may climb at any grade.
  Where bridges join at a switch, or ground track begins at a node along one, they meet there in one
  level (`structures._bridge_levels`): what lies below such a switch is no measure (Linz, Turmstraße:
  the second bridge came down to 3 m above the road). Known rest:
  on end slopes longer than 10 m the ground track itself sags up to 1.2 m just before the bridge.
- **Tunnel networks** (ramps joining or leaving underground, so not a simple chain between two
  portals, `RoadNetwork._tunnel_network`): the smooth (harmonic) interpolation between the
  portals over the network (straight by distance along any one way), lowered under the same
  ceiling as a chain, never lower than the grade allows from the portals, and grade-limited along
  every link (before: each point between its two nearest portals, which left the Bindermichl
  carriageways on two levels joined by 30 % links).
- **Covered roads** are solved like tunnels, but without the cover ceiling: straight (or, in a
  network, smoothly) between their portals. The terrain model may show the ground beside a raised
  stretch, or not the road under the roof. They are drawn at their level like tunnel roads (no
  street lights, not part of the ground surface), and a bridge over one clears its box
  (5.5 m + 1.5 m roof and soil). A ground road mapped over a covered road's box without a layer (Niedernharter
  Straße on the Einhausung Niedernhart) is lifted onto the soil over the roof (a lower bound in
  the second pass, `RoadNetwork._over_covered`); roads joining the covered network (within 40 m
  of a shared node) and roads clearly below it keep their level.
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
  that side (it would stand in the other's lane; the parapet type is per deck). The same holds
  wherever the edge of a road deck stands on any other carriageway at its height. Pieces are at
  least 4 m long, share the cut point and are open there.
- A junction that reaches onto a bridge (the lane count changes at its end, a side road joins
  there): the deck's edges follow the junction's where it is up to 3.5 m (a lane) wider, and the side is open
  (no parapet) where it is wider still. The deck stays under the junction's surface, and paths riding
  on it come down with it. Exception: a tied arch is one arch over the whole span, never cut; it keeps
  its parapets.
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

Every tunnel way is in a tube from end to end: OSM maps a tunnel where it is, and the profile
(above) keeps it under the ground where the grade allows. Ways are chained end to end where two
tunnel ways meet; an end where another tunnel way continues is inside the tunnel (no portal).
Each carriageway mapped as a way of its own gets a tube of its own (Bindermichl: one tube per
direction), unless their clear spaces overlap or come within `SHARED_GAP` (3 m) of each other:
then the wider tube takes the narrower in (`_merge_overlaps`), so no wall stands in a lane. That
gives one shared tube for both directions in one bore (Römerbergtunnel), and a tube that widens
where a ramp leaves or joins a carriageway underground (Bindermichl, Einhausung Niedernhart);
the ramp's own tube starts where it is clear of the other. Tubes at different levels (one above
the other) stay apart. A widened tube is cut into pieces wherever its width changes by more than
`MERGE_TOLERANCE` (1.5 m) or its room (highest ceiling − lowest floor of what it holds) by more
than `ROOM_TOLERANCE` (0.6 m); each piece is wide and high enough for all of it (contract: one
width and one height per tube record), its centre shifted towards the wider side, pieces OPEN
where they meet. A piece's roof (floor + its one height) stays within `ROOF_SLACK` (0.3 m) of the
highest ceiling it holds and its floor within `FLOOR_SLACK` (0.3 m) below the lowest floor (hidden
under the road or track bed), so a shared tube's roof never stands out of the ground where the
room it needs is smaller than somewhere else in the piece (the tram tunnel to Linz Hbf, Neue
Westbahn). Where a lower or higher carriageway comes in (a piece of one step between two room
levels), the piece keeps the ceiling and the floor steps down under it (except at a real portal:
there the floor stays at what it holds, within `FLOOR_SLACK`, and the roof rises instead, behind
the portal facade); where it meets the next
piece the floor steps by up to `MERGE_STEP` (an open slot beside the roads, like the wall slots
between pieces of different widths: the contract has no end faces for OPEN ends).

Clear height: as above (road 5.5 m, …); an underpass the profile could not lower far enough
(a short one under an embankment) keeps under the highest ground over its tunnel system less
0.8 m (less 0.5 m for a road with no more than 4 m, or its lower signed height), never below `MIN_ROOM` (road 3.3 m: a bus fits, or the signed `maxheight` + 0.1 m where that is
lower; path 2.5 m, rail 4.5 m). Under less there is no tube at all, and the embankment stays in the lane. From a portal the tube begins
where the ground covers its roof; the ramp in front is an open cutting. At an underpass the road
still goes down under the outer track, and the ground covers the full height only some metres in:
there the tube begins at its portal (within `HOLE_OUTWARD`, 4 m) with a lower ceiling, as high as
the ground allows but at least `mouth_room` (a road tunnel with its full 5.5 m further in: `UNDERPASS_ROOM`, 4 m, so
that a lorry gets through; a lower one: `MOUTH_LOWER`, 1.5 m, less than further in, never below `MIN_ROOM`;
else the cutting stays), for at most `LOW_MOUTH` (15 m), and rises from there by
`MOUTH_RISE` (0.15 m) every 2 m. Carriageways that share a tube share the low mouth. A cutting there would
stop at the track bed, which nothing digs through, and leave the embankment in the lane. Tube points follow the road
profile within 2 cm (`TUBE_TOLERANCE`; the floor never cuts a chord above the road in a sag).

**Short tunnels span what crosses them** (`_span`): a road tunnel of a bus route up to `SPAN_LENGTH` (45 m) long often
carries its road, tracks or path not on the covered part but beside it, over the open cutting, and their ground would stand
in the lane. Its tube goes on under all of them (to the portal if less than `HOLE_OUTWARD` is left), there as high as a low
mouth (`mouth_room`), lower under a low road or track, down to `MIN_ROOM`. Where even that roof would cut a road or a track
(less than `MIN_ROOM` + `ROOF_SLACK` under its surface or formation), the tunnel stays as it is and the build names it ("stays
open under ..."); so it does where a road joins it in the
stretch the tube would take in, and where the open cutting of another tunnel, or a road or track as low as it is, lies so
close beside that stretch (within a terrain sample of the wall) that the ground over the tube would rise onto that lane.
A bridge over the cutting needs no tube, but one too low for the roof keeps the tunnel as it is, too (its deck would cut
the ground down into the tube). A path counts only where it goes on to the other side.
A path goes over the roof with the ground, which falls off beside the tube at `SPAN_SLOPE` (15 %),
but not onto roads, tracks, water or the open cutting of another tunnel. Such a tube has thin ground (`SPAN_COVER`, 0.1 m
over the roof slab) that begins `THIN_INSET` (half a sample) behind the mouth; its portal hole is no wider than its walls
and ends where that ground lies, so no gap shows beside the roof or under a way high above it. Road faces that reach into
it (the cap at the node in the mouth) belong to the tunnel, not to the ground (`faces_in_thin_tubes`): the terrain would
meet them inside the tube. The tubes are therefore decided after the tracks. Longer tunnels and roads without a bus route are not touched.

**Underpasses whose road is too high** (`RoadNetwork._dip`): the road between the two mouths is a guess (the
terrain model shows neither it nor the underside of the bridge), and at 7 % a short underpass cannot get
down between them. Where less than the clear height + 0.5 m roof is left under the highest ground over it,
the road goes lower as a whole, as short and as little as that takes: level with its old line under the
ground within 0.5 m of the highest, and back up through the mouths and out on the approaches, no steeper
than 7 % (or than it is anyway) and no tighter than a radius of 100 m (buses must not ground). It ends before the
next junction surface or structure; where that is too near, the road goes only as low as it can (and it keeps its old
line, with the bend in it, wherever that is lower)
(`RoadNetwork.dips`: metres lower than without the dip and metres still missing per OSM way). Ground less than 1 m above the road is
no embankment (the terrain model left out the bridge): nothing changes there. Only for `tunnel=yes` roads with a bus
route or from `tertiary` up; the clear height is `underpass_room`: 4 m, or the signed `maxheight`
(+ 0.1 m) where it is lower, so a low underpass stays low.
The metres are
those under the highest ground. What passes over the road keeps its height; a footway beside it follows the
ground at the lowered approach, and its own tunnel begins there.

Shape: box for covered roads, `tunnel=covered` and tunnel systems (tunnel ways joined at their
nodes) shorter than 60 m in all, arched otherwise; all tubes of a system share it. A system with a
tube wider than `WIDEST_VAULT` (20 m) over `WIDE_STRETCH` (50 m; several carriageways under one roof, like Linz's Bindermichl) is a
box: the game's vault over 33 m leaves 3 m of height half a metre from the wall, and buses touched it.
Each portal gets a terrain hole (tube width + 1 m each side) from 4 m outside the portal to
`PORTAL_HOLE_IN` (6 m) inside, or further until the ground is 1.5 m above the crown, so the
heightfield does not cover the tube mouth. Holes are listed in every tile whose heightfield they
touch (in that tile's frame). A portal taken into a wider tube (a ramp whose tunnel starts beside
the carriageway's) gets its own hole where none covers it, and a ground road running inside a tube
(the approach of such a ramp reaching into it) gets a hole along that stretch
(`inner_road_holes`; the ground mesh keeps the road at its level and the terrain between it and
the cover fill would rise inside the tube). A junction whose arms are all on structures (ramps meeting in a tunnel or under a cover, a
junction on a deck) is drawn at its level like its roads, not as ground. Paths, which have no approach road carved in front of their
portals, get a cutting 12 m beyond each portal at the portal level. Tunnel roads are drawn at
their real level (below the ground) and get no street lights; trees and buildings above them are
unaffected.

**Cover fill** (`structures.fill`): where the ground over a tube is lower than 1.5 m above its
crown (a cut-and-cover tunnel whose roof the terrain model does not show, a covered road at
ground level, the first metres behind a portal), it is raised to that over the tube and its
walls (0.5 m), and to the roof top one sample further out. So no terrain reaches into a tube, and
the roof carries the ground: grass, the park or the landuse on top, trees. Ground already higher
stays, and so do roads and rails above the crown (a street over a shallow tunnel); a water bed is
raised only to the roof top, never to the full cover (a river over a shallow tunnel keeps its bed
where it is above the roof). At a
portal the fill starts 1.5 samples inside: the approach road keeps its ground, and the slope
between lies in the portal hole.

## Terrain carve passes

Order (contract `tile-parts`): roads → water → rail → **structures** (last). The structures pass
carves the path cuttings in front of tunnel portals, then the cover fill over the tubes, then cuts
ground that pokes into a deck: below the underside − 0.3 m in the spans; within 3 m of a
true end only 0.1 m below the deck top (the embankment is hidden inside the deck body there, the
abutment stands in front of it). Ground lower than that stays natural.

## Tile split

Decks and tubes are cut where their owner tile changes (owner = tile holding the point, as
everywhere). The cut point lies on the original centreline and appears in both tiles with
interpolated width, depth and height; the piece ends get the OPEN flag there. Supports belong to
the piece above them. A tile without structures has no `structures.bin` and no `structures`
entry in `tile.json`.

## Checking the tubes of a region

`tools/tunnel_scan.py` decides one z11 cell up to its tubes (a `build-tiles` run stopped right
after `build_tubes`, minutes instead of the whole build) and writes every tube piece with its
issues as JSON: the roof standing above the natural ground away from portals (`roof_above_surface`,
covered roads at grade left out), a floor steeper than 10 % (`steep`), a centreline crossing or
turning back on itself (`twisted`), rail/path tubes merged far beyond their size (`bloated`),
pieces shorter than 0.5 m (`tiny`);
for information, deep cover (`deep`) and the steps of merged tubes where a carriageway comes in
(`step`). `run` scans several cells side by side, `report` lists the worst pieces, `compare`
counts two runs (each piece counted in the cell that owns it). `scan --dump` also writes the
decided tunnel ways and the ground around them, and `replay` runs `build_tubes` of the importer
on the path on such a dump in seconds (profiles upstream of `build_tubes` need a real scan). Run
it with the importer to test on the path (`PYTHONPATH=<checkout>/src`), from local OSM extracts
and DEM windows of the cells (`extract`, `dem-window`, as `ci/build_chunk.py` cuts them).
