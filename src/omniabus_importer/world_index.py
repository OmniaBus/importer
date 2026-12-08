"""The world head and the global tile index on the CDN (ADR 0019 §1).

    latest/index-1.json                         head: the one mutable pointer
    heads/1/<sha256>.json                       every published head
    index/1/<sha256>.tiles.json.zst             the global tile index (canonical JSON, one zstd frame)
    tiles/1/<z>/<x>/<y>/<sha256>.<part>.zst     tile parts
    catalogue/0/<sha256>.index.json (+ <sha256>.<CC>.json.zst)   line catalogue
    overview/1/<sha256>.index.json (+ <z>/<x>/<y>/<sha256>.webp)  overview rasters
    sources/world/1/b/<build id>/               ODbL inputs + release note of one build
    attribution/<sha256>.json                   attribution texts

This module holds the formats, the index merge (the per-tile `v` rule, `retired`), the head
and a walker that follows a head transitively the way the game does. It uses the standard
library only (zstd through `zstandard`, Python 3.14's `compression.zstd` or the `zstd`
command, whichever exists): the publish job imports it from a plain checkout, without
installing third-party code next to the CDN credentials.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import re
import shutil
import subprocess
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

MAJOR = 1
TILE_ZOOM = 14
HEAD_FORMAT = "omniabus-world-head"
INDEX_FORMAT = "omniabus-tile-index"
OVERVIEW_FORMAT = "omniabus-overview-index"
CATALOGUE_INDEX_FORMAT = "omniabus-line-catalogue-index"
ATTRIBUTION_FORMAT = "attribution-v0"
FORMAT_VERSION = 1
HEAD_KEY = f"latest/index-{MAJOR}.json"
CATALOGUE_PREFIX = "catalogue/0/"
OVERVIEW_PREFIX = f"overview/{MAJOR}/"
ZSTD_LEVEL = 19
VERIFY_WORKERS = 16
USER_AGENT = "omniabus-importer-ci (+https://github.com/OmniaBus/importer)"

HEX64 = re.compile(r"[0-9a-f]{64}")
PART_NAME = re.compile(r"[a-z0-9][a-z0-9_-]*\.[a-z0-9]+")
BUILD_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
SEMVER = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")
CC = re.compile(r"[A-Z]{2}")
TILE_KEY = re.compile(r"(0|[1-9][0-9]*)/(0|[1-9][0-9]*)/(0|[1-9][0-9]*)")


class WorldError(ValueError):
    """A world object is malformed, missing or does not match its hash; the message says which."""


class NotFound(WorldError):
    """The object does not exist (HTTP 404, or no such file in a local tree)."""


# --- keys -------------------------------------------------------------------------------------

def head_key(sha: str) -> str:
    return f"heads/{MAJOR}/{sha}.json"


def index_key(sha: str) -> str:
    return f"index/{MAJOR}/{sha}.tiles.json.zst"


def part_key(tile: str, sha: str, part: str) -> str:
    return f"tiles/{MAJOR}/{tile}/{sha}.{part}.zst"


def catalogue_index_key(sha: str) -> str:
    return f"{CATALOGUE_PREFIX}{sha}.index.json"


def overview_index_key(sha: str) -> str:
    return f"{OVERVIEW_PREFIX}{sha}.index.json"


def overview_raster_key(tile: str, sha: str) -> str:
    return f"{OVERVIEW_PREFIX}{tile}/{sha}.webp"


def attribution_key(sha: str) -> str:
    return f"attribution/{sha}.json"


def sources_prefix(build_id: str) -> str:
    return f"sources/world/{MAJOR}/b/{build_id}/"


# --- bytes ------------------------------------------------------------------------------------

def canonical(obj) -> bytes:
    """Canonical JSON (ADR 0019 §1.2): sorted keys, no spaces, UTF-8."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def ref(data: bytes, raw: bytes | None = None) -> dict:
    """{sha256, size[, raw_size]} of an object (`raw` = its uncompressed bytes)."""
    out = {"sha256": sha256(data), "size": len(data)}
    if raw is not None:
        out["raw_size"] = len(raw)
    return out


def zstd_compress(raw: bytes) -> bytes:
    """One zstd frame with the content size in its header."""
    try:
        import zstandard
        return zstandard.ZstdCompressor(level=ZSTD_LEVEL, write_content_size=True,
                                        write_checksum=False).compress(raw)
    except ImportError:
        pass
    try:
        from compression import zstd  # Python 3.14+
        return zstd.compress(raw, level=ZSTD_LEVEL)
    except ImportError:
        pass
    return _zstd_cli(["-q", f"-{ZSTD_LEVEL}", "-c", "--no-check", f"--stream-size={len(raw)}"], raw)


def zstd_decompress(blob: bytes, max_size: int = 1 << 30) -> bytes:
    """Decompress one zstd frame that declares its content size (as every world object does)."""
    size = _frame_content_size(blob)
    if size is None:
        raise WorldError("zstd frame without a content size")
    if size > max_size:
        raise WorldError(f"zstd frame declares {size} bytes, more than {max_size}")
    try:
        import zstandard
        try:
            raw = zstandard.ZstdDecompressor().decompress(blob, max_output_size=size)
        except zstandard.ZstdError as e:
            raise WorldError(f"bad zstd data: {e}") from None
    except ImportError:
        try:
            from compression import zstd  # Python 3.14+
            try:
                raw = zstd.decompress(blob)
            except zstd.ZstdError as e:
                raise WorldError(f"bad zstd data: {e}") from None
        except ImportError:
            raw = _zstd_cli(["-q", "-d", "-c"], blob)
    if len(raw) != size:
        raise WorldError(f"zstd frame declares {size} bytes but holds {len(raw)}")
    return raw


def _zstd_cli(args: list[str], data: bytes) -> bytes:
    exe = shutil.which("zstd")
    if exe is None:
        raise WorldError("no zstd implementation (install zstandard or the zstd command)")
    r = subprocess.run([exe, *args], input=data, capture_output=True, check=False)
    if r.returncode != 0:
        raise WorldError(f"zstd failed: {r.stderr.decode(errors='replace').strip()}")
    return r.stdout


def _frame_content_size(blob: bytes) -> int | None:
    """Frame_Content_Size from a zstd frame header (RFC 8878 §3.1.1.1), None if absent."""
    if len(blob) < 6 or blob[:4] != b"\x28\xb5\x2f\xfd":
        raise WorldError("not a zstd frame")
    fhd = blob[4]
    fcs_flag, single, dict_flag = fhd >> 6, (fhd >> 5) & 1, fhd & 3
    pos = 5 + (0 if single else 1) + (0, 1, 2, 4)[dict_flag]
    n = (1 if single else 0, 2, 4, 8)[fcs_flag]
    if n == 0:
        return None
    if len(blob) < pos + n:
        raise WorldError("truncated zstd frame header")
    v = int.from_bytes(blob[pos:pos + n], "little")
    return v + 256 if n == 2 else v


# --- versions and compatibility ---------------------------------------------------------------

def semver(text: str) -> tuple[int, int, int]:
    m = SEMVER.fullmatch(text) if isinstance(text, str) else None
    if m is None:
        raise WorldError(f"not a version X.Y.Z: {text!r}")
    return int(m[1]), int(m[2]), int(m[3])


def max_version(versions: Iterable[str]) -> str:
    return max(versions, key=semver)


@dataclass(frozen=True)
class Compat:
    """`ci/compat.toml`: the lowest game version per tile format and per part version."""

    head: str
    fmt: dict[str, str]
    parts: dict[str, dict[int, str]]

    def min_game(self, fmt: str, parts: dict) -> str:
        if fmt not in self.fmt:
            raise WorldError(f"tile format {fmt} is not in compat.toml: add the lowest game version that loads it")
        need = [self.fmt[fmt]]
        for name, p in sorted(parts.items()):
            pv = p.get("part_version")
            if pv is None:
                continue
            table = self.parts.get(name, {})
            if pv not in table:
                raise WorldError(f"part {name} version {pv} is not in compat.toml: add the lowest game version "
                                 "that reads it")
            need.append(table[pv])
        return max_version(need)


def load_compat(path: str | Path) -> Compat:
    return parse_compat(Path(path).read_text(encoding="utf-8"))


def parse_compat(text: str) -> Compat:
    try:
        doc = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise WorldError(f"compat.toml: {e}") from None
    if doc.get("format") != 1:
        raise WorldError("compat.toml: format must be 1")
    head = doc.get("head_min_game")
    semver(head)
    fmt = doc.get("fmt")
    if not isinstance(fmt, dict) or not fmt:
        raise WorldError("compat.toml: [fmt] needs at least one tile format")
    for k, v in fmt.items():
        semver(v)
    parts: dict[str, dict[int, str]] = {}
    for name, table in (doc.get("parts") or {}).items():
        if not PART_NAME.fullmatch(name) or not isinstance(table, dict):
            raise WorldError(f"compat.toml: bad [parts.{name}]")
        parts[name] = {}
        for k, v in table.items():
            if not k.isdigit():
                raise WorldError(f"compat.toml: part {name}: version {k!r} is not an integer")
            semver(v)
            parts[name][int(k)] = v
    return Compat(head=head, fmt=dict(fmt), parts=parts)


# --- tile ids ---------------------------------------------------------------------------------

def tile_key(z: int, x: int, y: int) -> str:
    if not (0 <= z <= 30 and 0 <= x < 1 << z and 0 <= y < 1 << z):
        raise WorldError(f"tile {z}/{x}/{y} is outside the grid")
    return f"{z}/{x}/{y}"


def check_tile_key(key: str) -> tuple[int, int, int]:
    m = TILE_KEY.fullmatch(key) if isinstance(key, str) else None
    if m is None:
        raise WorldError(f"tile id {key!r} is not canonical z/x/y")
    z, x, y = int(m[1]), int(m[2]), int(m[3])
    tile_key(z, x, y)
    return z, x, y


def parse_range(text: str, max_tiles: int = 5000) -> list[str]:
    """`14/x0-x1/y0-y1` (inclusive; a single number for one column/row) -> tile keys."""
    m = re.fullmatch(r"(\d+)/(\d+)(?:-(\d+))?/(\d+)(?:-(\d+))?", text.strip())
    if m is None:
        raise WorldError(f"range {text!r} is not z/x0-x1/y0-y1")
    z = int(m[1])
    x0, y0 = int(m[2]), int(m[4])
    x1, y1 = int(m[3] or x0), int(m[5] or y0)
    if z != TILE_ZOOM:
        raise WorldError(f"range {text!r}: tiles are z{TILE_ZOOM}")
    if x1 < x0 or y1 < y0:
        raise WorldError(f"range {text!r} is empty")
    n = (x1 - x0 + 1) * (y1 - y0 + 1)
    if n > max_tiles:
        raise WorldError(f"range {text!r} has {n} tiles, more than {max_tiles}")
    return [tile_key(z, x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]


def sort_tiles(keys: Iterable[str]) -> list[str]:
    return sorted(set(keys), key=check_tile_key)


# --- validation -------------------------------------------------------------------------------

def _need(cond: bool, what: str) -> None:
    if not cond:
        raise WorldError(what)


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def check_ref(r, what: str, raw: bool = False) -> dict:
    _need(isinstance(r, dict) and isinstance(r.get("sha256"), str) and HEX64.fullmatch(r["sha256"]) is not None
          and _is_int(r.get("size")) and r["size"] >= 0, f"{what}: needs sha256 and size")
    if raw:
        _need(_is_int(r.get("raw_size")) and r["raw_size"] >= 0, f"{what}: needs raw_size")
    return r


def check_head(head) -> dict:
    _need(isinstance(head, dict), "head is not an object")
    _need(head.get("format") == HEAD_FORMAT, f"head format is not {HEAD_FORMAT}")
    _need(head.get("format_version") == FORMAT_VERSION, f"head format_version is not {FORMAT_VERSION}")
    _need(head.get("major") == MAJOR, f"head major is not {MAJOR}")
    _need(_is_int(head.get("generation")) and head["generation"] >= 1, "head generation must be an integer >= 1")
    _need(isinstance(head.get("generated"), str), "head needs generated")
    semver(head.get("min_game"))
    _need("tiles" in head, "head needs tiles (the shard form is not written yet)")
    check_ref(head["tiles"], "head tiles", raw=True)
    check_ref(head.get("attribution"), "head attribution")
    for opt in ("catalogue", "overview"):
        if opt in head:
            check_ref(head[opt], f"head {opt}")
    return head


def check_entry(key: str, e) -> dict:
    check_tile_key(key)
    _need(isinstance(e, dict), f"tile {key}: entry is not an object")
    _need(_is_int(e.get("v")) and e["v"] >= 1, f"tile {key}: v must be an integer >= 1")
    _need(isinstance(e.get("fmt"), str), f"tile {key}: needs fmt")
    semver(e.get("min_game"))
    cc = e.get("cc")
    _need(isinstance(cc, list) and cc and all(isinstance(c, str) and CC.fullmatch(c) for c in cc)
          and cc == sorted(set(cc)), f"tile {key}: cc must be sorted, unique uppercase country codes")
    _need(isinstance(e.get("b"), str) and BUILD_ID.fullmatch(e["b"]) is not None, f"tile {key}: bad build id")
    parts = e.get("parts")
    _need(isinstance(parts, dict) and parts, f"tile {key}: no parts")
    for name, p in parts.items():
        _need(isinstance(name, str) and PART_NAME.fullmatch(name) is not None, f"tile {key}: bad part name {name!r}")
        check_ref(p, f"tile {key} part {name}", raw=True)
        _need(set(p) <= {"sha256", "size", "raw_size", "part_version"}, f"tile {key} part {name}: unknown fields")
        if "part_version" in p:
            _need(_is_int(p["part_version"]) and p["part_version"] >= 0, f"tile {key} part {name}: bad part_version")
    return e


def check_index(index) -> dict:
    _need(isinstance(index, dict), "index is not an object")
    _need(index.get("format") == INDEX_FORMAT, f"index format is not {INDEX_FORMAT}")
    _need(index.get("format_version") == FORMAT_VERSION, f"index format_version is not {FORMAT_VERSION}")
    _need(index.get("major") == MAJOR, f"index major is not {MAJOR}")
    _need(_is_int(index.get("generation")) and index["generation"] >= 1, "index generation must be >= 1")
    builds, retired, tiles = index.get("builds"), index.get("retired"), index.get("tiles")
    _need(isinstance(builds, dict) and isinstance(retired, dict) and isinstance(tiles, dict),
          "index needs builds, retired and tiles")
    for b, info in builds.items():
        _need(BUILD_ID.fullmatch(b) is not None and isinstance(info, dict), f"index: bad build {b!r}")
        _need(info.get("sources") == sources_prefix(b), f"index: build {b} sources must be {sources_prefix(b)}")
    for key, v in retired.items():
        check_tile_key(key)
        _need(_is_int(v) and v >= 1, f"index: retired {key} needs its last v")
        _need(key not in tiles, f"index: tile {key} is both listed and retired")
    for key, e in tiles.items():
        check_entry(key, e)
        _need(e["b"] in builds, f"tile {key}: build {e['b']} is not in builds")
    return index


# --- tile entries from a built region ---------------------------------------------------------

def entries_from_manifest(manifest: dict, compat: Compat, cc: list[str], build_id: str) -> dict[str, dict]:
    """Index entries (without `v`) of every tile of a region manifest (`build-region` output)."""
    _need(isinstance(manifest, dict) and manifest.get("format") == "omniabus-tile-manifest",
          "not an OmniaBus region manifest")
    _need(BUILD_ID.fullmatch(build_id) is not None, f"bad build id {build_id!r}")
    cc = sorted(set(c.upper() for c in cc))
    _need(bool(cc) and all(CC.fullmatch(c) for c in cc), f"bad country codes {cc}")
    out = {}
    tiles = manifest.get("tiles")
    _need(isinstance(tiles, dict) and tiles, "manifest has no tiles")
    for key, t in tiles.items():
        z, _x, _y = check_tile_key(key)
        _need(z == TILE_ZOOM, f"tile {key}: index tiles are z{TILE_ZOOM}")
        _need(isinstance(t, dict) and isinstance(t.get("format_version"), str), f"tile {key}: no format_version")
        parts = {}
        for name, p in (t.get("parts") or {}).items():
            _need(isinstance(p, dict) and p.get("file") == f"{name}.zst", f"tile {key} part {name}: file must be {name}.zst")
            q = {k: p[k] for k in ("sha256", "size", "raw_size", "part_version") if k in p}
            check_ref(q, f"tile {key} part {name}", raw=True)
            parts[name] = q
        entry = {"fmt": t["format_version"], "min_game": compat.min_game(t["format_version"], parts),
                 "cc": cc, "b": build_id, "parts": parts}
        check_entry(key, {**entry, "v": 1})
        out[key] = entry
    return out


def _part_hashes(parts: dict) -> dict[str, str]:
    return {name: p["sha256"] for name, p in parts.items()}


def empty_index() -> dict:
    return {"format": INDEX_FORMAT, "format_version": FORMAT_VERSION, "major": MAJOR, "generation": 1,
            "builds": {}, "retired": {}, "tiles": {}}


def merge_index(live: dict | None, built: dict[str, dict], builds: dict[str, dict], generation: int
                ) -> tuple[dict, dict]:
    """New index = `live` + `built` (entries without `v`) at `generation` (ADR 0019 §1.3 step 3).

    `v` rises only if a part's sha256 differs or a part was added or removed; a byte-identical
    rebuild keeps `v` (its entry takes the new build id). A tile listed in `retired` continues at
    `retired v + 1` and leaves `retired`. Nothing is ever removed. Builds no tile references any
    more are dropped. Returns (index, counts)."""
    index = json.loads(json.dumps(live)) if live is not None else empty_index()
    index["generation"] = generation
    counts = {"new": 0, "changed": 0, "unchanged": 0, "revived": 0}
    for b, info in builds.items():
        _need(BUILD_ID.fullmatch(b) is not None, f"bad build id {b!r}")
        index["builds"][b] = {**info, "sources": sources_prefix(b)}
    for key in sort_tiles(built):
        entry = built[key]
        _need(entry["b"] in index["builds"], f"tile {key}: build {entry['b']} is not described")
        old = index["tiles"].get(key)
        if old is not None:
            same = _part_hashes(old["parts"]) == _part_hashes(entry["parts"])
            v = old["v"] if same else old["v"] + 1
            counts["unchanged" if same else "changed"] += 1
        elif key in index["retired"]:
            v = index["retired"].pop(key) + 1
            counts["revived"] += 1
        else:
            v = 1
            counts["new"] += 1
        index["tiles"][key] = {**entry, "v": v}
    _drop_unused_builds(index)
    return check_index(index), counts


def retire_tiles(live: dict, keys: Iterable[str], generation: int) -> tuple[dict, list[str]]:
    """Move the listed tiles into `retired` (tile id -> last v). Returns (index, retired ids);
    ids that are not in the index are ignored."""
    index = json.loads(json.dumps(live))
    index["generation"] = generation
    done = []
    for key in sort_tiles(keys):
        e = index["tiles"].pop(key, None)
        if e is not None:
            index["retired"][key] = e["v"]
            done.append(key)
    _drop_unused_builds(index)
    return check_index(index), done


def _drop_unused_builds(index: dict) -> None:
    used = {e["b"] for e in index["tiles"].values()}
    index["builds"] = {b: info for b, info in index["builds"].items() if b in used}


def encode_index(index: dict) -> tuple[bytes, bytes]:
    """(zstd blob, canonical raw bytes) of a checked index."""
    raw = canonical(check_index(index))
    return zstd_compress(raw), raw


def make_head(*, generation: int, generated: str, min_game: str, tiles: dict, attribution: dict,
              catalogue: dict | None = None, overview: dict | None = None) -> dict:
    head = {"format": HEAD_FORMAT, "format_version": FORMAT_VERSION, "major": MAJOR, "generation": generation,
            "generated": generated, "min_game": min_game, "tiles": tiles, "attribution": attribution}
    if catalogue is not None:
        head["catalogue"] = catalogue
    if overview is not None:
        head["overview"] = overview
    return check_head(head)


def encode_head(head: dict) -> bytes:
    """Head bytes: indented, sorted JSON (it is read by people as well; it carries no hash)."""
    return (json.dumps(check_head(head), sort_keys=True, indent=1, ensure_ascii=False) + "\n").encode("utf-8")


def attribution_doc(texts: Iterable[str]) -> bytes:
    seen: list[str] = []
    for t in texts:
        if isinstance(t, str) and t and t not in seen:
            seen.append(t)
    return canonical({"format": ATTRIBUTION_FORMAT, "texts": seen})


def check_overview_index(doc) -> dict:
    _need(isinstance(doc, dict) and doc.get("format") == OVERVIEW_FORMAT, f"overview index format is not {OVERVIEW_FORMAT}")
    levels = doc.get("levels")
    _need(isinstance(levels, dict), "overview index needs levels")
    for z, tiles in levels.items():
        _need(isinstance(tiles, dict), f"overview level {z} is not an object")
        for key, r in tiles.items():
            tz, _x, _y = check_tile_key(key)
            _need(str(tz) == z, f"overview tile {key} is not on level {z}")
            check_ref(r, f"overview tile {key}")
    return doc


def check_catalogue_index(doc) -> dict:
    _need(isinstance(doc, dict) and doc.get("format") == CATALOGUE_INDEX_FORMAT,
          f"catalogue index format is not {CATALOGUE_INDEX_FORMAT}")
    _need(isinstance(doc.get("snapshot"), str), "catalogue index needs snapshot")
    countries = doc.get("countries")
    _need(isinstance(countries, list), "catalogue index needs countries")
    for c in countries:
        _need(isinstance(c, dict) and isinstance(c.get("file"), str) and isinstance(c.get("cc"), str)
              and CC.fullmatch(c["cc"]) is not None, "bad catalogue country")
        check_ref(c, f"catalogue country {c.get('cc')}")
        _need(c["file"] == f"{c['sha256']}.{c['cc']}.json.zst", f"catalogue country {c['cc']}: file does not match")
    return doc


# --- reading a CDN tree -----------------------------------------------------------------------

Reader = Callable[..., bytes]


def make_reader(base: str, attempts: int = 4, delay: float = 10.0) -> Reader:
    """read(key, fresh=False) -> bytes for an https base URL or a local directory (a developer
    source or a local rclone remote). Raises NotFound for a missing object. `fresh` adds a
    unique query string, so no edge cache answers for the mutable head."""
    if base.startswith(("https://", "http://localhost", "http://127.0.0.1")):
        root = base if base.endswith("/") else base + "/"

        def read(key: str, fresh: bool = False) -> bytes:
            url = root + urllib.parse.quote(key) + (f"?v={uuid.uuid4().hex}" if fresh else "")
            for attempt in range(1, attempts + 1):
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Cache-Control": "no-cache"})
                try:
                    with urllib.request.urlopen(req, timeout=60) as r:
                        return r.read()
                except urllib.error.HTTPError as e:
                    if e.code == 404:
                        raise NotFound(f"{root}{key}: not found") from None
                    if e.code < 500 and e.code != 429 or attempt == attempts:
                        raise WorldError(f"{root}{key}: HTTP {e.code}") from None
                except (urllib.error.URLError, http.client.HTTPException, OSError) as e:
                    if attempt == attempts:
                        raise WorldError(f"{root}{key}: {e}") from None
                time.sleep(delay * attempt)
            raise AssertionError("unreachable")
        return read
    if base.startswith("file://"):
        base = urllib.parse.urlparse(base).path
    local = Path(base)

    def read_local(key: str, fresh: bool = False) -> bytes:
        p = local / key
        try:
            return p.read_bytes()
        except FileNotFoundError:
            raise NotFound(f"{p}: not found") from None
        except OSError as e:
            raise WorldError(f"{p}: {e}") from None
    return read_local


def get(read: Reader, key: str, r: dict) -> bytes:
    """Read an immutable object and check its size and sha256."""
    data = read(key)
    if len(data) != r["size"] or sha256(data) != r["sha256"]:
        raise WorldError(f"{key} does not match its size/sha256")
    return data


def json_of(data: bytes, what: str):
    try:
        return json.loads(data)
    except (ValueError, UnicodeDecodeError) as e:
        raise WorldError(f"{what}: {e}") from None


def read_head(read: Reader) -> dict | None:
    """The live head, or None if nothing has been published yet."""
    try:
        data = read(HEAD_KEY, fresh=True)
    except NotFound:
        return None
    return check_head(json_of(data, HEAD_KEY))


def read_index(read: Reader, head: dict) -> dict:
    t = head["tiles"]
    blob = get(read, index_key(t["sha256"]), t)
    raw = zstd_decompress(blob)
    _need(len(raw) == t["raw_size"], "index raw_size does not match the head")
    index = check_index(json_of(raw, "index"))
    _need(index["generation"] <= head["generation"], "index generation is above the head's")
    return index


def read_catalogue_index(read: Reader, head: dict) -> dict | None:
    if "catalogue" not in head:
        return None
    c = head["catalogue"]
    return check_catalogue_index(json_of(get(read, catalogue_index_key(c["sha256"]), c), "catalogue index"))


def read_overview_index(read: Reader, head: dict) -> dict | None:
    if "overview" not in head:
        return None
    o = head["overview"]
    return check_overview_index(json_of(get(read, overview_index_key(o["sha256"]), o), "overview index"))


@dataclass
class Walk:
    """Everything a head names transitively: object keys (with their refs, None if the object
    is checked another way) and key prefixes (build sources)."""

    objects: dict[str, dict | None]
    prefixes: list[str]
    tiles: int
    parts: int


def walk(read: Reader, head: dict, head_name: str | None = None) -> Walk:
    """Follow `head` to the index, catalogue, overview and attribution (reading only those small
    objects) and list every key it names. `head_name` = its heads/1/<sha>.json key, if known."""
    objects: dict[str, dict | None] = {}
    if head_name:
        objects[head_name] = None
    index = read_index(read, head)
    objects[index_key(head["tiles"]["sha256"])] = head["tiles"]
    parts = 0
    for key, e in index["tiles"].items():
        for name, p in e["parts"].items():
            objects[part_key(key, p["sha256"], name)] = p
            parts += 1
    prefixes = sorted(info["sources"] for info in index["builds"].values())
    objects[attribution_key(head["attribution"]["sha256"])] = head["attribution"]
    cat = read_catalogue_index(read, head)
    if cat is not None:
        objects[catalogue_index_key(head["catalogue"]["sha256"])] = head["catalogue"]
        for c in cat["countries"]:
            objects[CATALOGUE_PREFIX + c["file"]] = {"sha256": c["sha256"], "size": c["size"]}
    ov = read_overview_index(read, head)
    if ov is not None:
        objects[overview_index_key(head["overview"]["sha256"])] = head["overview"]
        for tiles in ov["levels"].values():
            for key, r in tiles.items():
                objects[overview_raster_key(key, r["sha256"])] = r
    return Walk(objects=objects, prefixes=prefixes, tiles=len(index["tiles"]), parts=parts)


def verify(read: Reader, *, generation: int | None = None, only: set[str] | None = None,
           progress: Callable[[str], None] | None = None) -> dict:
    """Walk the live head the way the game does and check the size and sha256 of every object
    (ADR 0019 §1, §4.2). Raises WorldError on the first problem; returns a summary.

    `only`: check the bytes of just these keys (plus the index, catalogue and overview files the
    walk reads anyway) — after a publish, the objects it uploaded; the presence of the rest was
    checked by the upload step. A full walk re-reads every part of the world."""
    say = progress or (lambda _m: None)
    head = read_head(read)
    if head is None:
        raise WorldError(f"no head at {HEAD_KEY}")
    if generation is not None and head["generation"] != generation:
        raise WorldError(f"live generation is {head['generation']}, expected {generation}")
    w = walk(read, head)
    todo = [(key, r) for key, r in sorted(w.objects.items()) if r is not None and (only is None or key in only)]
    # Parallel GETs: a publish may name tens of thousands of new parts.
    def check(kr) -> None:
        get(read, *kr)  # returns nothing: map() holds results in order, the bytes must not pile up

    with ThreadPoolExecutor(max_workers=VERIFY_WORKERS) as pool:
        for _ in pool.map(check, todo):
            pass
    checked = len(todo)
    attribution = json_of(read(attribution_key(head["attribution"]["sha256"])), "attribution")
    _need(isinstance(attribution, dict) and attribution.get("format") == ATTRIBUTION_FORMAT, "bad attribution")
    for prefix in w.prefixes:
        try:
            note = json_of(read(prefix + "release-note.json"), f"{prefix}release-note.json")
        except NotFound:
            raise WorldError(f"build sources {prefix} have no release-note.json") from None
        _need(isinstance(note, dict), f"{prefix}release-note.json is not an object")
    say(f"generation {head['generation']}: {w.tiles} tiles, {w.parts} parts, {checked} objects verified, "
        f"{len(w.prefixes)} builds")
    return {"generation": head["generation"], "tiles": w.tiles, "parts": w.parts, "objects": checked,
            "builds": len(w.prefixes), "catalogue": "catalogue" in head, "overview": "overview" in head}
