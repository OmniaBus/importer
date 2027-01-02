# Placed objects (`objects.bin`)

The optional tile part `objects.bin` implements the generic placed objects of ADR 0014 §2 for
traffic lights, traffic signs and stop/street furniture. The importer decides **what** stands
**where** (a dotted class, a transform, typed parameters); the game decides **how it looks**
through a regional style (chosen with the tile's `region_keys`, most specific first, then
`builtin`). The binding contract is the project-memory entry `contract/objects` (owned by the
game side); this page documents the importer's side.

Manifest: `"objects.bin": {"file": "objects.bin.zst", "sha256", "size", "raw_size", "part_version": 1}`
(contract `tile-parts`: an optional part, no format-version bump). `tile.json` gets
`"objects": {"encoding": "omniabus-objects-v1", "count": N, "controllers": M}` when the part exists,
and `"region_keys"` in every tile.

## Binary layout (v1, little-endian, packed)

| Section | Content |
|---------|---------|
| header (32 B) | `"OBOB"`, u32 version = 1, u32 count N, u32 string count S, u32 strings bytes, u32 params bytes, u32 controllers bytes, u32 0 |
| strings | S × {u16 byte length, UTF-8}: class names, param keys, string values (≤ 1024 bytes each) |
| `class` | u16[N] string index |
| `x`, `y`, `z` | i32[N] each, centimetres in the tile frame (`enu-v1`); `y` = height of the object's **foot** |
| `heading` | i16[N] 1/10000 rad about +y, counter-clockwise seen from above, 0 = the front faces −z (north), range (−π, π] |
| `scale` | u16[N] 1/1000 |
| `params` | u32[N] offset into the params blob, `0xFFFFFFFF` = none |
| params blob | per offset: u8 n, then n × {u16 key, u8 type, value}; types 1 f32, 2 i32, 3 string (u16 index), 4 instance link (u32 record index in this tile), 5 i64. Identical parameter sets are stored once |
| controllers | UTF-8 JSON array of signal controllers (interim, until the ADR 0014 `network` part exists) |

**Limits** (contract `objects` LIMITS v0.3; the game refuses a part beyond them and loads the tile
without objects, so `encode()` raises instead): at most 200 000 objects and 4000 signal groups
per part, 32 groups and 8 programs per controller, 1–64 phases per program with durations of
0–3600 s, 48 schedule entries; controller and group ids 1–64 characters without `.` or `:`;
coordinates within 50 km (heights 10 km) of the tile origin; finite numbers only; `scale` only
for free-standing furniture (bench, bollard, waste_basket, post_box, bicycle_parking). Params
entries never overlap (identical sets share one entry). `cycle_s` is the sum of the phase
durations.

The **front** is the face road users see: signs and signal heads face the traffic they apply to
(heading = that traffic's travel direction + π); stop poles, shelters and benches face the road.
`omniabus_importer.objects.decode` reads a part back (tests, tools).

## Classes (registry v1) and how they are placed

Positions use the road cross-section (`road_profile.py`): kerb objects stand `0.7 m` outside the
carriageway edge (the junction/stop-line logic of `junctions.py` gives the distance along the
road). The foot height is the tile's quantised terrain plus the road lift (0.10 m) for objects at
the roadside, plus the kerb (0.12 m) on an attached sidewalk.

**Traffic lights** (`signals.py`)

- `traffic_light.vehicle.3aspect` — `signal_group` ("c3.g1"), `mounting` (`pole`, or `mast_arm` with
  `arm_length` m when the inbound lanes are wider than 6.5 m; the head hangs at
  pos + arm_length · (cos h, 0, −sin h), over the lanes).
- `traffic_light.pedestrian` — `signal_group`; one on each side of a signalised crossing, facing across.
- Controllers: a signalised junction (`highway=traffic_signals` on the node, or on an approach
  within 40 m — also past a way join — for its inbound traffic, `traffic_signals:direction`
  honoured) gets one controller. Signals on the node: a vehicle group per arm with inbound lanes;
  signals on the approaches: only the arms with such a light (head at the stop line, on the right
  of the inbound traffic). Lights for the outbound traffic out along the arms belong to the junction
  (no heads of their own). A pedestrian group per `crossing=traffic_signals` on its arms (heads on
  the way the crossing is mapped on). `traffic_signals=emergency|blinker|tram_priority|
  level_crossing` stop no road traffic and are ignored. Signals and signalised crossings elsewhere form `crossing` controllers (nodes of one road
  within 30 m; a vehicle group per allowed direction, `traffic_signals:direction` honoured).
  Each controller: `id`, `kind`, `position` (junction centre, foot height), `groups`
  (`{"g1": {"kind": "vehicle", "heading": rad}}` — heading = travel direction of the approaching
  traffic; pedestrians: that of the arm they cross) and a fixed-time `programs` hint in the
  ADR 0014 §3 shape (vehicle groups on one axis share a phase, pedestrians walk with the other axis,
  5 s intergreens, 90 s cycle at junctions, 60 s at crossings). Heads and their controller always
  go to the same tile (the controller's).

**Signs** (`signs.py`; params `code` = Austrian StVO code, `panel` = additional panel text (§54),
`value` for numbers, `stack` for several signs on one pole, `generated` = 1 for inferred signs)

- Mapped: `traffic_sign=*` (Austrian codes, e.g. `AT:52.10a[30],54[Schule]`; codes of other countries
  and unknown codes are skipped) and `highway=stop|give_way`. On a road node the sign stands on the
  right kerb of the traffic named by `direction`/`traffic_sign:direction` (stop/give-way without
  one: towards the nearer junction; city limits: both directions). Beside the road it stays where
  it is mapped and faces the traffic on its side.
- City limits (`city_limit`, `AT:53.17a`): the traffic entering the town sees `sign.info.city_limit`,
  the traffic leaving it `sign.info.city_limit_end` (`AT:53.17b`, the name crossed out; params as
  `city_limit`). Entering is the tagged `direction` (`city_limit=end`: the tagged direction leaves;
  on a lone spot `begin|end` is the sign itself); untagged, the traffic that comes closer to the OSM
  `place` of the sign's `name` (within 20 km) enters, else the traffic towards more buildings. The leaving
  side gets the end sign only (not the post's other signs).
- Generated: give way at the minor arms of unsignalised junctions with a priority road (unless a
  priority sign is mapped on the approach), speed limits where the tagged `maxspeed` changes between
  connected roads, one-way / no-entry at the junction ends of one-way streets (not roundabouts,
  secondary and bigger roads, links), street-name plates where differently named roads meet.
- Classes: `sign.priority.{stop,give_way,road,road_end}`, `sign.prohibition.{no_entry,closed,speed_limit,
  speed_limit_end,no_stopping,no_parking,no_left_turn,no_right_turn,no_u_turn,no_overtaking}`,
  `sign.info.{pedestrian_crossing,one_way,dead_end,zone_30,residential,city_limit,city_limit_end,
  street_name}`,
  `sign.warning.generic`.

**Stops and furniture** (`furniture.py`)

- `bus_stop.pole` / `bus_stop.pole.linz_ag` (regional variant, see `styles.py`: operator/network
  "Linz AG"/"Linz Linien", or untagged, inside `at.ooe.linz`) — `name`, `lines` (refs of the route
  relations using the stop, plus `route_ref`), `mode` (`bus`, `tram`, `bus;tram`), `timetable`,
  `departures_board`, `kerb`, `bay`, `tactile_paving`, and `stop` (i64 OSM id) when the stop is one of
  `tile.json` `stops` (that pole goes to the same tile as the first). Several lines' route stops at
  one physical stop link its one pole; `stops` (str `"id;id"`) then lists all of them (the game
  draws no fallback pole for any). One pole per stop: `highway=bus_stop`, `public_transport=platform`
  and tram platforms merge (same name within 30 m on the same side of the same road, any within 8 m;
  the platforms of the two directions, and of parallel roads, stay apart); a stop position joins the
  platform its route relation lists with it (within 40 m, names aside). Route stops of one name
  without a platform share a pole per side within 20 m. Mapped on the carriageway → moved to the kerb.
- Generated from the stop's tags where nothing is mapped within 12 m: `bus_stop.shelter`
  (`shelter=yes`; `length`, `depth`, 4 m upstream of the pole), else `bench` (`bench=yes`), and
  `waste_basket` (`bin=yes`).
- Mapped: `bench`, `waste_basket`, `bollard` (also along `barrier=bollard` ways, every 1.5 m),
  `post_box`, `bicycle_parking` (`capacity`), `bus_stop.shelter` (`amenity=shelter` +
  `shelter_type=public_transport`; size and orientation from the footprint). They face the nearest
  road within 15 m (or their `direction`).
- Nothing stands on a carriageway (`roadside.keep_off_carriageways`; mapped bollards excepted): every
  object keeps its centre 0.5 m outside all road surfaces, and shelters, benches, bins and bicycle
  stands their whole outline 0.3 m. An object that is too close moves to the nearest free spot,
  keeping its heading. Without one (a shelter etc.: within 12 m) it is dropped; the pole of a route
  stop always stays, on the nearest free spot there is. A bollard stays where it is mapped, also on a
  road, but not on a road of a bus route: there it moves out like the rest. If that is more than 1.5 m, it
  is left out where it stands on the road (a bus gate), and stays where it stands beside it (a narrow island).

## Region keys

`styles.region_keys` derives the keys from coarse bounding boxes (Austria, Upper Austria, Linz)
around the region centre; `RegionConfig.region_keys` overrides them (e.g. near a border).
