"""Generic placed objects (ADR 0014 §2): the `objects.bin` tile part, format "omniabus-objects-v1".

The importer decides WHAT stands where (a dotted class name, a transform and typed parameters);
the game resolves how it looks through regional styles. Placement lives in signals.py (traffic
lights), signs.py (traffic signs) and furniture.py (bus stops, benches, bins, ...); this module
holds the shared record type, the class registry and the binary encoding.

Binary layout (little-endian, packed, column-wise; contract "objects" v1):

    header (32 B)  char[4] "OBOB", u32 version = 1, u32 count N, u32 string count S,
                   u32 strings_bytes, u32 params_bytes, u32 controllers_bytes, u32 reserved = 0
    strings        S x {u16 byte length, UTF-8 bytes}: class names, param keys, string values
    class          u16[N]  string index
    x, y, z        i32[N] each, centimetres in the tile frame; y = height of the object's foot
    heading        i16[N]  1/10000 rad about +y, CCW seen from above, 0 = front faces -z (north)
    scale          u16[N]  1/1000
    params         u32[N]  byte offset into the params blob, 0xFFFFFFFF = none
    params blob    at an offset: u8 n, then n x {u16 key (string index), u8 type, value} with
                   type 1 f32, 2 i32, 3 string (u16 index), 4 instance link (u32 record index), 5 i64
    controllers    UTF-8 JSON array of signal controllers (interim home until the network part)
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass, field

import numpy as np

MAGIC = b"OBOB"
PART_VERSION = 1
ENCODING = "omniabus-objects-v1"
NO_PARAMS = 0xFFFFFFFF
MAX_STRING_BYTES = 1024
MAX_STRINGS = 65535
MAX_PARAMS = 255  # entries per record (u8 count)
# Limits of the game's reader (contract "objects", LIMITS v0.3): a part beyond them is refused as
# a whole and the tile loads without objects.
MAX_RECORDS = 200_000
MAX_GROUPS_TOTAL = 4000  # signal groups per part
MAX_ID = 64  # characters of a controller or group id (no '.' or ':', they build "c3.g1")
MAX_PROGRAMS = 8
MAX_PHASES = 64  # per program (at least 1)
MAX_DURATION = 3600.0  # s per phase
MAX_SCHEDULE = 48
# Classes whose scale the game applies; for all others (signs, poles, lights, shelters) it must be 1.
FREE_STANDING = frozenset({"bench", "bollard", "waste_basket", "post_box", "bicycle_parking"})
MAX_PARAMS_BYTES = 32 * 1024 * 1024
MAX_CONTROLLERS = 10_000
MAX_CONTROLLERS_BYTES = 4 * 1024 * 1024
MAX_GROUPS = 32  # per controller
MAX_HORIZONTAL = 50_000.0  # m from the tile origin
MAX_HEIGHT = 10_000.0  # m

T_F32, T_I32, T_STR, T_LINK, T_I64 = 1, 2, 3, 4, 5

# Where an object's foot stands; tile_build turns this into a height above the tile's terrain.
GROUND, ROAD, SIDEWALK = 0, 1, 2

# Class registry v1 (contract "objects"; the registry moves to the `world` repo later).
# class -> parameters it may carry (documentation and a guard against typos in the placers).
CLASSES: dict[str, tuple[str, ...]] = {
    "traffic_light.vehicle.3aspect": ("height", "mounting", "arm_length", "signal_group"),
    "traffic_light.pedestrian": ("height", "signal_group"),
    "sign.priority.stop": ("code", "panel", "stack", "height", "generated"),
    "sign.priority.give_way": ("code", "panel", "stack", "height", "generated"),
    "sign.priority.road": ("code", "panel", "stack", "height"),
    "sign.priority.road_end": ("code", "panel", "stack", "height"),
    "sign.prohibition.no_entry": ("code", "panel", "stack", "height", "generated"),
    "sign.prohibition.closed": ("code", "panel", "stack", "height"),
    "sign.prohibition.speed_limit": ("value", "code", "panel", "stack", "height", "generated"),
    "sign.prohibition.speed_limit_end": ("value", "code", "panel", "stack", "height"),
    "sign.prohibition.no_stopping": ("code", "panel", "stack", "height"),
    "sign.prohibition.no_parking": ("code", "panel", "stack", "height"),
    "sign.prohibition.no_left_turn": ("code", "panel", "stack", "height"),
    "sign.prohibition.no_right_turn": ("code", "panel", "stack", "height"),
    "sign.prohibition.no_u_turn": ("code", "panel", "stack", "height"),
    "sign.prohibition.no_overtaking": ("code", "panel", "stack", "height"),
    "sign.prohibition.weight_limit": ("value", "code", "panel", "stack", "height"),
    "sign.mandatory.straight": ("code", "panel", "stack", "height"),
    "sign.mandatory.left": ("code", "panel", "stack", "height"),
    "sign.mandatory.right": ("code", "panel", "stack", "height"),
    "sign.mandatory.keep_right": ("code", "panel", "stack", "height"),
    "sign.mandatory.keep_left": ("code", "panel", "stack", "height"),
    "sign.mandatory.roundabout": ("code", "panel", "stack", "height"),
    "sign.mandatory.bus_lane": ("code", "panel", "stack", "height"),
    "sign.info.pedestrian_crossing": ("code", "panel", "stack", "height"),
    "sign.info.one_way": ("code", "panel", "stack", "height", "generated"),
    "sign.info.dead_end": ("code", "panel", "stack", "height"),
    "sign.info.zone_30": ("value", "code", "panel", "stack", "height"),
    "sign.info.residential": ("code", "panel", "stack", "height"),
    "sign.info.bus_stop": ("code", "panel", "stack", "height"),
    "sign.info.city_limit": ("name", "code", "panel", "stack", "height"),
    "sign.info.city_limit_end": ("name", "code", "panel", "stack", "height"),
    "sign.info.street_name": ("name", "stack", "height", "generated"),
    "sign.warning.generic": ("code", "panel", "stack", "height"),
    "sign.warning.pedestrians": ("code", "panel", "stack", "height"),
    "sign.warning.children": ("code", "panel", "stack", "height"),
    "sign.warning.traffic_signals": ("code", "panel", "stack", "height"),
    "sign.warning.crossing": ("code", "panel", "stack", "height"),
    "sign.warning.roadworks": ("code", "panel", "stack", "height"),
    "bus_stop.pole": ("name", "lines", "mode", "timetable", "departures_board", "kerb", "bay",
                      "tactile_paving", "stop", "stops"),
    "bus_stop.pole.linz_ag": ("name", "lines", "mode", "timetable", "departures_board", "kerb", "bay",
                              "tactile_paving", "stop", "stops"),
    "bus_stop.shelter": ("length", "depth"),
    "bench": ("length",),
    "waste_basket": (),
    "bollard": (),
    "post_box": (),
    "bicycle_parking": ("capacity",),
}


@dataclass(frozen=True)
class Link:
    """An instance link: the placed object with this index (in the region-wide list; the
    writer maps it to the record index within the tile)."""

    index: int


@dataclass(frozen=True)
class I64:
    value: int


@dataclass(frozen=True)
class GroupRef:
    """A signal group of a controller (region-wide controller index + group id); written as
    the string "<controller id>.<group id>" with the controller's tile-local id."""

    controller: int
    group: str


@dataclass
class Placed:
    """One placed object in the region's working frame (x, z in metres; Godot axes)."""

    cls: str
    x: float
    z: float
    heading: float  # rad, front facing (-sin, -cos) in x, z
    surface: int = GROUND  # GROUND / ROAD / SIDEWALK: what the foot stands on
    params: dict = field(default_factory=dict)
    scale: float = 1.0
    # Working-frame point that decides the owning tile. Objects linked to each other (a
    # controller and its signal heads, a stop and its pole) share it, so links never cross tiles.
    own: tuple[float, float] | None = None
    # Owning tile index forced by the caller (a stop pole goes to the tile of its tile.json stop).
    tile: int | None = None

    def __post_init__(self):
        if self.cls not in CLASSES:
            raise ValueError(f"unknown object class {self.cls}")
        allowed = CLASSES[self.cls]
        bad = [k for k in self.params if k not in allowed]
        if bad:
            raise ValueError(f"{self.cls}: unknown params {bad}")

    @property
    def owner_point(self) -> tuple[float, float]:
        return self.own if self.own is not None else (self.x, self.z)


@dataclass
class Controller:
    """A signal controller (junction or signalised crossing), in the working frame.

    `groups`: id -> (kind "vehicle"|"pedestrian", heading of the approaching traffic in rad).
    `programs`: ADR 0014 §3 programs (the fixed-time hint, see signals.py)."""

    kind: str
    x: float
    z: float
    groups: dict[str, tuple[str, float]]
    programs: list[dict] = field(default_factory=list)


def heading_of(facing) -> float:
    """Heading (rad) of an object whose front faces the x, z direction `facing`."""
    return float(math.atan2(-facing[0], -facing[1]))


def normalise(h: float) -> float:
    """Angle in (-pi, pi]."""
    h = math.fmod(h, 2 * math.pi)
    if h <= -math.pi:
        h += 2 * math.pi
    elif h > math.pi:
        h -= 2 * math.pi
    return h


class _Strings:
    def __init__(self):
        self.index: dict[str, int] = {}
        self.items: list[bytes] = []

    def __call__(self, s: str) -> int:
        i = self.index.get(s)
        if i is None:
            b = s.encode("utf-8")
            if len(b) > MAX_STRING_BYTES:  # cut at a character boundary
                b = b[:MAX_STRING_BYTES].decode("utf-8", "ignore").encode("utf-8")
            if len(self.items) >= MAX_STRINGS:
                raise ValueError(f"more than {MAX_STRINGS} distinct strings in one objects part")
            i = self.index[s] = len(self.items)
            self.items.append(b)
        return i


def _check_id(what: str, v) -> None:
    if not isinstance(v, str) or not v or len(v) > MAX_ID or "." in v or ":" in v:
        raise ValueError(f"{what} id {v!r}: 1..{MAX_ID} characters without '.' or ':'")


def _check_controller(c: dict) -> None:
    """A controller as the game accepts it (contract objects, LIMITS v0.3)."""
    _check_id("controller", c.get("id"))
    groups = c.get("groups", {})
    if len(groups) > MAX_GROUPS:
        raise ValueError(f"controller {c.get('id')} has more than {MAX_GROUPS} signal groups")
    for g in groups:
        _check_id("signal group", g)
    programs = c.get("programs", [])
    if len(programs) > MAX_PROGRAMS:
        raise ValueError(f"controller {c.get('id')} has more than {MAX_PROGRAMS} programs")
    for p in programs:
        phases = p.get("phases", [])
        if "phases" in p and not 1 <= len(phases) <= MAX_PHASES:
            raise ValueError(f"controller {c.get('id')}: a program needs 1..{MAX_PHASES} phases")
        for ph in phases:
            dur = ph.get("duration_s")
            if not isinstance(dur, (int, float)) or not 0 <= dur <= MAX_DURATION:
                raise ValueError(f"controller {c.get('id')}: phase duration {dur!r} outside 0..{MAX_DURATION} s")
            if any(g not in groups for g in ph.get("green", [])):
                raise ValueError(f"controller {c.get('id')}: a phase names an unknown signal group")
    schedule = c.get("schedule", [])
    if len(schedule) > MAX_SCHEDULE or any(not isinstance(e.get("from"), str) or not isinstance(e.get("program"), str)
                                           for e in schedule):
        raise ValueError(f"controller {c.get('id')}: schedule needs <= {MAX_SCHEDULE} entries with string from/program")


def encode(records: list[tuple[str, np.ndarray, float, float, dict]], controllers: list[dict]) -> bytes:
    """objects.bin from records (class, position (3,) in the tile frame, heading, scale,
    params) whose params hold only plain values, `Link` (already a tile record index) and `I64`.
    Raises ValueError for anything the game's reader would refuse (contract limits, non-finite
    numbers, plain ints outside i32 — use `I64` for those)."""
    if len(records) > MAX_RECORDS:
        raise ValueError(f"{len(records)} objects in one tile, more than {MAX_RECORDS}")
    if len(controllers) > MAX_CONTROLLERS:
        raise ValueError(f"{len(controllers)} signal controllers in one tile, more than {MAX_CONTROLLERS}")
    for c in controllers:
        _check_controller(c)
    if sum(len(c.get("groups", {})) for c in controllers) > MAX_GROUPS_TOTAL:
        raise ValueError(f"more than {MAX_GROUPS_TOTAL} signal groups in one tile")
    strings = _Strings()
    n = len(records)
    cls = np.zeros(n, "<u2")
    pos = np.zeros((n, 3), "<i4")
    heading = np.zeros(n, "<i2")
    scale = np.zeros(n, "<u2")
    offs = np.full(n, NO_PARAMS, "<u4")
    blob = bytearray()
    seen: dict[bytes, int] = {}
    for i, (c, p, h, s, params) in enumerate(records):
        cls[i] = strings(c)
        pf = np.asarray(p, float)
        if not (np.all(np.isfinite(pf)) and math.isfinite(h) and math.isfinite(s)):
            raise ValueError(f"{c}: non-finite position, heading or scale")
        if max(abs(pf[0]), abs(pf[2])) > MAX_HORIZONTAL or abs(pf[1]) > MAX_HEIGHT:
            raise ValueError(f"{c}: position {pf.tolist()} outside the tile range")
        if s != 1.0 and c not in FREE_STANDING:
            raise ValueError(f"{c}: only free-standing furniture may be scaled")
        pos[i] = np.round(pf * 100.0)
        heading[i] = int(round(normalise(h) * 10000.0))
        scale[i] = min(max(int(round(s * 1000.0)), 1), 65535)
        if not params:
            continue
        if len(params) > MAX_PARAMS:
            raise ValueError(f"{c}: more than {MAX_PARAMS} params")
        entry = bytearray(struct.pack("<B", len(params)))
        for k in sorted(params):
            v = params[k]
            entry += struct.pack("<H", strings(k))
            if isinstance(v, Link):
                entry += struct.pack("<BI", T_LINK, v.index)
            elif isinstance(v, I64):
                entry += struct.pack("<Bq", T_I64, v.value)
            elif isinstance(v, bool):
                entry += struct.pack("<Bi", T_I32, int(v))
            elif isinstance(v, int):
                if not -2**31 <= v < 2**31:
                    raise ValueError(f"{c}: param {k} = {v} does not fit i32 (use I64 for 64-bit values)")
                entry += struct.pack("<Bi", T_I32, v)
            elif isinstance(v, float):
                if not math.isfinite(v):
                    raise ValueError(f"{c}: param {k} is not finite")
                entry += struct.pack("<Bf", T_F32, v)
            elif isinstance(v, str):
                entry += struct.pack("<BH", T_STR, strings(v))
            else:
                raise TypeError(f"{c}: param {k} has unsupported type {type(v).__name__}")
        key = bytes(entry)
        if key not in seen:
            seen[key] = len(blob)
            blob += key
        offs[i] = seen[key]
    if len(blob) > MAX_PARAMS_BYTES:
        raise ValueError(f"params blob of {len(blob)} bytes, more than {MAX_PARAMS_BYTES}")
    ctrl = json.dumps(controllers, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode() \
        if controllers else b""
    if len(ctrl) > MAX_CONTROLLERS_BYTES:
        raise ValueError(f"controllers section of {len(ctrl)} bytes, more than {MAX_CONTROLLERS_BYTES}")
    strs = b"".join(struct.pack("<H", len(b)) + b for b in strings.items)
    header = MAGIC + struct.pack("<7I", PART_VERSION, n, len(strings.items), len(strs), len(blob), len(ctrl), 0)
    return b"".join([header, strs, cls.tobytes(), pos[:, 0].tobytes(), pos[:, 1].tobytes(), pos[:, 2].tobytes(),
                     heading.tobytes(), scale.tobytes(), offs.tobytes(), bytes(blob), ctrl])


def decode(raw: bytes) -> tuple[list[dict], list[dict]]:
    """Records and controllers of an objects.bin (for tests and tools): each record
    {"class", "pos" (m), "heading", "scale", "params"}; links decode to `Link`."""
    if raw[:4] != MAGIC:
        raise ValueError("not an objects part")
    version, n, s, sb, pb, cb, _ = struct.unpack_from("<7I", raw, 4)
    if version != PART_VERSION:
        raise ValueError(f"objects part version {version}")
    o = 32
    strings = []
    end = o + sb
    while o < end:
        (ln,) = struct.unpack_from("<H", raw, o)
        strings.append(raw[o + 2:o + 2 + ln].decode("utf-8"))
        o += 2 + ln
    if len(strings) != s or o != end:
        raise ValueError("bad string table")

    def col(dtype, count=n):
        nonlocal o
        a = np.frombuffer(raw, dtype, count, o)
        o += a.nbytes
        return a

    cls, xs, ys, zs = col("<u2"), col("<i4"), col("<i4"), col("<i4")
    hs, ss, offs = col("<i2"), col("<u2"), col("<u4")
    blob = raw[o:o + pb]
    ctrl = raw[o + pb:o + pb + cb]
    if o + pb + cb != len(raw):
        raise ValueError("objects part size does not match its header")
    records = []
    for i in range(n):
        params = {}
        if offs[i] != NO_PARAMS:
            p = int(offs[i])
            (cnt,) = struct.unpack_from("<B", blob, p)
            p += 1
            for _ in range(cnt):
                k, t = struct.unpack_from("<HB", blob, p)
                p += 3
                if t == T_F32:
                    (v,) = struct.unpack_from("<f", blob, p)
                    p += 4
                elif t == T_I32:
                    (v,) = struct.unpack_from("<i", blob, p)
                    p += 4
                elif t == T_STR:
                    (si,) = struct.unpack_from("<H", blob, p)
                    v = strings[si]
                    p += 2
                elif t == T_LINK:
                    (li,) = struct.unpack_from("<I", blob, p)
                    v = Link(li)
                    p += 4
                elif t == T_I64:
                    (v,) = struct.unpack_from("<q", blob, p)
                    v = I64(v)
                    p += 8
                else:
                    raise ValueError(f"unknown param type {t}")
                params[strings[k]] = v
        records.append({"class": strings[cls[i]], "pos": np.array([xs[i], ys[i], zs[i]], float) / 100.0,
                        "heading": hs[i] / 10000.0, "scale": ss[i] / 1000.0, "params": params})
    return records, (json.loads(ctrl) if ctrl else [])
