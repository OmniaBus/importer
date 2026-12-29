"""Mirror of the terrain rasters and pinned build files on our own CDN (docs/dem-mirror.md).

Tile and catalogue builds read the BEV ALS DTM straight from data.bev.gv.at by range requests;
when that server is down, every build fails. The mirror keeps the pixels the builds need on
cdn.omniabus.org, immutable and content-addressed (sha256), described by a manifest that is
committed to this repository (`ci/dem-mirror.json`, the trust anchor: builds verify every
mirrored object against it).

- **Blocks.** A mirrored raster is cut into blocks of `BLOCK_PX` x `BLOCK_PX` pixels on its own
  pixel grid (block c/r = columns c*BLOCK_PX.., rows r*BLOCK_PX..), each a GeoTIFF of the raw
  pixels (no resampling, lossless deflate). `cut_dem_window` gets a VRT with the original
  raster's size, transform, CRS and nodata in which the fetched blocks sit at their pixel
  offsets: everything downstream sees the original raster, so the window it writes is
  byte-identical to one read from the source.
- **Climb reads.** The catalogue's climb (climb.py) reads each raster as a whole, averaged down
  to about 32 m. The mirror keeps exactly that array (read by the same call) per raster.
- **Files.** Small pinned inputs fetched whole (the geoid): `files[url] = {sha256, size}`.

Reading falls back to the source wherever the manifest lacks a needed block or an object
cannot be fetched or verified (unless the caller forbids the fallback: pull-request dry runs).
Objects live under `mirror/`, a prefix the CDN garbage collector never deletes from
(tools/cdn/omnia_cdn.py GC_PREFIXES).
"""

from __future__ import annotations

import hashlib
import http.client
import json
import math
import os
import re
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import rasterio
from affine import Affine
from rasterio.coords import BoundingBox
from rasterio.crs import CRS
from rasterio.transform import array_bounds
from rasterio.windows import Window

from . import __version__
from .dem_window import DEFAULT_MARGIN_M, DemWindowError, _gdal_env, snapped_bounds
from .grid import TileId

Progress = Callable[[str], None]

FORMAT = "omniabus-dem-mirror"
FORMAT_VERSION = 1
DEFAULT_BASE_URL = "https://cdn.omniabus.org/"
DEM_PREFIX = "mirror/dem/1/"      # blocks, climb reads, provenance records (<sha256>.tif|.json)
FILE_PREFIX = "mirror/files/1/"   # pinned whole files (<sha256>.<ext>)
BLOCK_PX = 2500                   # 2.5 km of the 1 m BEV grid, ~12 MB per block
GUARD_PX = 2                      # extra pixels around a window (merge rounds its read window)
FETCH_ATTEMPTS = 3
FETCH_TIMEOUT_S = 60
BASE_FAILURES_MAX = 2   # a base that failed this many objects in a row (network errors) rests …
BASE_COOLDOWN_S = 60.0  # … this long; then it is asked again (one success resets the count)
FETCH_PARALLEL = 6

# Licence and attribution of what may be mirrored, by URL prefix (CLAUDE.md "Data sources").
BEV_DTM_ATTRIBUTION = ("Datenquelle: BEV – Bundesamt für Eich- und Vermessungswesen, "
                       "ALS DTM Höhenraster 1m, CC BY 4.0")
PROVENANCE = {
    "https://data.bev.gv.at/download/ALS/DTM/": {"licence": "CC BY 4.0", "attribution": BEV_DTM_ATTRIBUTION},
    "https://cdn.proj.org/at_bev_": {"licence": "CC BY 4.0",
                                     "attribution": "Datenquelle: BEV – Bundesamt für Eich- und Vermessungswesen, "
                                                    "Geoid Österreich (via PROJ-data), CC BY 4.0"},
}

_GDAL_TYPES = {"uint8": "Byte", "int8": "Int8", "uint16": "UInt16", "int16": "Int16", "uint32": "UInt32",
               "int32": "Int32", "float32": "Float32", "float64": "Float64"}
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class DemMirrorError(ValueError):
    """The manifest is malformed, or seeding cannot proceed."""


class _ShortRead(OSError):
    """A download ended before the object's size (retried)."""


class DemMirrorMiss(DemWindowError):
    """The mirror cannot serve a read and the fallback to the source is not allowed."""


def source_key(src: str) -> str:
    """Manifest key of a raster path: the URL without GDAL's /vsicurl/ prefix."""
    return src[len("/vsicurl/"):] if src.startswith("/vsicurl/") else src


def provenance(url: str) -> dict:
    for prefix, p in PROVENANCE.items():
        if url.startswith(prefix):
            return dict(p)
    raise DemMirrorError(f"{url}: no licence known for it (add it to dem_mirror.PROVENANCE first)")


def edition(url: str) -> str:
    """The dated release in a source URL (BEV: .../DTM/20250915/...), or ""."""
    m = re.search(r"/(\d{8})/", url)
    return m.group(1) if m else ""


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --- manifest -----------------------------------------------------------------------------------

def empty_manifest(base_url: str = DEFAULT_BASE_URL) -> dict:
    return {"format": FORMAT, "format_version": FORMAT_VERSION, "base_url": base_url, "sources": {}, "files": {}}


def _check_obj(where: str, o) -> None:
    if not isinstance(o, dict) or not isinstance(o.get("sha256"), str) or not _HEX64.match(o["sha256"]) \
            or not isinstance(o.get("size"), int) or o["size"] < 0:
        raise DemMirrorError(f"{where}: needs sha256 (64 hex) and size")


def check_manifest(m) -> dict:
    """Validate the structure of a manifest; returns it."""
    if not isinstance(m, dict) or m.get("format") != FORMAT:
        raise DemMirrorError(f"not a {FORMAT} manifest")
    if m.get("format_version") != FORMAT_VERSION:
        raise DemMirrorError(f"unsupported {FORMAT} format_version {m.get('format_version')!r}")
    if not isinstance(m.get("base_url"), str) or not re.fullmatch(r"https://[^/?#]+/(?:[^?#]*/)?", m["base_url"]):
        raise DemMirrorError("base_url must be an https:// URL ending in /")
    for key, s in m.get("sources", {}).items():
        try:
            if len(s["transform"]) != 6 or s["dtype"] not in _GDAL_TYPES:
                raise DemMirrorError(f"source {key}: bad transform or dtype")
            int(s["width"]), int(s["height"]), int(s["block_px"]), str(s["crs"])
            for b, e in s.get("blocks", {}).items():
                if not re.fullmatch(r"\d+/\d+", b):
                    raise DemMirrorError(f"source {key}: bad block key {b!r}")
                if not e.get("empty"):
                    _check_obj(f"source {key} block {b}", e)
            for shape, e in s.get("climb", {}).items():
                if not re.fullmatch(r"\d+x\d+", shape):
                    raise DemMirrorError(f"source {key}: bad climb key {shape!r}")
                _check_obj(f"source {key} climb {shape}", e)
        except (KeyError, TypeError, ValueError) as e:
            if isinstance(e, DemMirrorError):
                raise
            raise DemMirrorError(f"source {key}: malformed ({e})") from e
    for url, e in m.get("files", {}).items():
        _check_obj(f"file {url}", e)
        if not isinstance(e.get("key"), str) or not re.fullmatch(re.escape(FILE_PREFIX + e["sha256"]) + r"(\.[a-z0-9]{1,8})?",
                                                                   e["key"]):
            raise DemMirrorError(f"file {url}: key must be {FILE_PREFIX}<its sha256>[.<ext>]")
    return m


def load_manifest(path: str | Path) -> dict:
    try:
        return check_manifest(json.loads(Path(path).read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError) as e:
        raise DemMirrorError(f"cannot read the mirror manifest {path}: {e}") from e


def dump_manifest(m: dict) -> bytes:
    return (json.dumps(m, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def object_keys(m: dict) -> list[str]:
    """Every CDN key the manifest names (for `upload.sh check` and verify_mirror.py)."""
    keys = set()
    for s in m.get("sources", {}).values():
        for e in s.get("blocks", {}).values():
            if not e.get("empty"):
                keys.add(f"{DEM_PREFIX}{e['sha256']}.tif")
        for e in s.get("climb", {}).values():
            keys.add(f"{DEM_PREFIX}{e['sha256']}.tif")
    for e in m.get("files", {}).values():
        keys.add(e["key"])
    return sorted(keys)


@dataclass(frozen=True)
class RasterMeta:
    """What `cut_dem_window` and the climb read from a raster's header, as the manifest keeps it."""
    crs: CRS
    transform: Affine
    width: int
    height: int
    dtype: str
    nodata: float | None

    @property
    def res(self) -> tuple[float, float]:
        return (abs(self.transform.a), abs(self.transform.e))

    @property
    def bounds(self):
        return BoundingBox(*array_bounds(self.height, self.width, self.transform))

    @classmethod
    def of(cls, ds) -> "RasterMeta":
        return cls(ds.crs, ds.transform, ds.width, ds.height, ds.dtypes[0], ds.nodata)

    @classmethod
    def from_entry(cls, e: dict) -> "RasterMeta":
        return cls(CRS.from_wkt(e["crs"]), Affine(*e["transform"]), int(e["width"]), int(e["height"]),
                   e["dtype"], e["nodata"])

    def entry(self) -> dict:
        return {"crs": self.crs.to_wkt(), "transform": list(self.transform)[:6], "width": self.width,
                "height": self.height, "dtype": self.dtype, "nodata": self.nodata}

    def same_as(self, other: "RasterMeta") -> bool:
        return (self.crs == other.crs and tuple(self.transform)[:6] == tuple(other.transform)[:6]
                and (self.width, self.height, self.dtype) == (other.width, other.height, other.dtype)
                and _same_nodata(self.nodata, other.nodata))


def _same_nodata(a, b) -> bool:
    if a is None or b is None:
        return a is b
    return (math.isnan(a) and math.isnan(b)) or a == b


def pixel_window(meta: RasterMeta, bounds: tuple[float, float, float, float],
                 guard: int = GUARD_PX) -> tuple[int, int, int, int] | None:
    """(col0, row0, col1, row1) of `bounds` in `meta`'s pixel grid, `guard` pixels wider, clamped to
    the raster; None if they do not overlap it."""
    left, bottom, right, top = bounds
    t = meta.transform
    col0 = math.floor((left - t.c) / t.a) - guard
    col1 = math.ceil((right - t.c) / t.a) + guard
    row0 = math.floor((top - t.f) / t.e) - guard
    row1 = math.ceil((bottom - t.f) / t.e) + guard
    col0, row0 = max(col0, 0), max(row0, 0)
    col1, row1 = min(col1, meta.width), min(row1, meta.height)
    if col0 >= col1 or row0 >= row1:
        return None
    return col0, row0, col1, row1


def blocks_of(window: tuple[int, int, int, int] | None, block_px: int) -> list[tuple[int, int]]:
    """(c, r) of every block a pixel window touches."""
    if window is None:
        return []
    col0, row0, col1, row1 = window
    return [(c, r) for r in range(row0 // block_px, (row1 - 1) // block_px + 1)
            for c in range(col0 // block_px, (col1 - 1) // block_px + 1)]


def block_window(meta: RasterMeta, c: int, r: int, block_px: int) -> Window:
    col, row = c * block_px, r * block_px
    return Window(col, row, min(block_px, meta.width - col), min(block_px, meta.height - row))


# --- reading ------------------------------------------------------------------------------------

class DemMirror:
    """Reads mirrored objects (fetched once into `cache_dir`, verified against the manifest).

    `base_url` overrides the manifest's (e.g. file:///…/cdn/ for a staged seed); a list of base
    URLs is tried in order per object."""

    def __init__(self, manifest: dict, cache_dir: str | Path, base_url: str | Sequence[str] | None = None,
                 progress: Progress | None = None):
        self.manifest = check_manifest(manifest)
        bases = [base_url] if isinstance(base_url, str) else list(base_url or [])
        self.bases = [b if b.endswith("/") else b + "/" for b in bases or [manifest["base_url"]]]
        self.cache = Path(cache_dir)
        self.progress = progress or (lambda _m: None)
        self.fetched = 0
        self.failed: list[str] = []
        self._lock = threading.Lock()
        self._base_failures: dict[str, int] = {}
        self._base_down_until: dict[str, float] = {}

    @classmethod
    def load(cls, path: str | Path, cache_dir: str | Path, base_url: str | Sequence[str] | None = None,
             progress: Progress | None = None) -> "DemMirror":
        return cls(load_manifest(path), cache_dir, base_url, progress)

    def entry(self, src: str) -> dict | None:
        return self.manifest["sources"].get(source_key(src))

    def meta(self, src: str) -> RasterMeta | None:
        e = self.entry(src)
        return RasterMeta.from_entry(e) if e else None

    # objects

    def _fetch(self, key: str, sha256: str, size: int) -> Path | None:
        """Local path of the verified object `key`, or None (reported) if it cannot be had."""
        dst = self.cache / key
        if dst.is_file() and dst.stat().st_size == size and sha256_file(dst) == sha256:
            return dst
        dst.parent.mkdir(parents=True, exist_ok=True)
        why = []
        for base in self.bases:
            if time.monotonic() < self._base_down_until.get(base, 0.0):
                why.append(f"{base}: resting after {BASE_FAILURES_MAX} failed objects")
                continue
            url = urllib.parse.urljoin(base, key)
            for attempt in range(FETCH_ATTEMPTS):
                tmp = dst.with_name(f"{dst.name}.{os.getpid()}.{threading.get_ident()}.partial")
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": f"omniabus-importer/{__version__}"})
                    with urllib.request.urlopen(req, timeout=FETCH_TIMEOUT_S) as r, open(tmp, "wb") as f:
                        shutil.copyfileobj(r, f, 1 << 20)
                    got_size = tmp.stat().st_size
                    if got_size != size:  # cut off (or a different object): try again
                        tmp.unlink()
                        raise _ShortRead(f"{got_size} of {size} bytes")
                    got = sha256_file(tmp)
                    if got != sha256:
                        why.append(f"{url}: sha256 mismatch (got {got[:12]}…)")
                        tmp.unlink()
                        break  # the right size but other bytes stay wrong here: try the next base
                    os.replace(tmp, dst)
                    with self._lock:
                        self.fetched += 1
                        self._base_failures[base] = 0
                    return dst
                except (OSError, http.client.HTTPException) as e:
                    tmp.unlink(missing_ok=True)
                    gone = isinstance(e, FileNotFoundError) or (
                        isinstance(e, urllib.error.HTTPError) and 400 <= e.code < 500 and e.code != 429) or (
                        isinstance(e, urllib.error.URLError) and isinstance(e.reason, FileNotFoundError))
                    if gone or attempt + 1 == FETCH_ATTEMPTS:
                        why.append(f"{url}: {e}")
                        if not gone:  # unreachable or hanging: stop asking this base soon
                            with self._lock:
                                n = self._base_failures.get(base, 0) + 1
                                # After a rest the base is half-open: one more failure rests it again.
                                self._base_failures[base] = BASE_FAILURES_MAX - 1 if n >= BASE_FAILURES_MAX else n
                                if n >= BASE_FAILURES_MAX:
                                    self._base_down_until[base] = time.monotonic() + BASE_COOLDOWN_S
                        break
                    time.sleep(2 * (attempt + 1))
        with self._lock:
            self.failed.append(key)
        self.progress(f"dem mirror: cannot use {key}: {'; '.join(why)}")
        return None

    def _fetch_all(self, objs: Sequence[tuple[str, str, int]]) -> list[Path | None]:
        if len(objs) <= 1:
            return [self._fetch(*o) for o in objs]
        with ThreadPoolExecutor(FETCH_PARALLEL) as ex:
            return list(ex.map(lambda o: self._fetch(*o), objs))

    def file(self, url: str, sha256: str) -> Path | None:
        """Mirrored copy of the pinned file `url` (whose sha256 must be `sha256`), or None."""
        e = self.manifest["files"].get(url)
        if not e or e["sha256"] != sha256:
            return None
        return self._fetch(e["key"], e["sha256"], e["size"])

    # windows

    def window_sources(self, sources: Sequence[str], tiles: Sequence[TileId], margin_m: float = DEFAULT_MARGIN_M,
                       fallback: bool = True) -> list[str]:
        """`sources` with every raster whose part of the window the mirror holds replaced by a VRT
        of its fetched blocks (same size, transform, CRS and nodata as the original)."""
        metas = [self.meta(s) for s in sources]
        first = metas[0]
        if first is None:
            if not fallback:
                raise DemMirrorMiss(f"{sources[0]} is not mirrored")
            with rasterio.Env(**_gdal_env()), rasterio.open(sources[0]) as ds:
                first = RasterMeta.of(ds)
        if first.crs is None:
            raise DemWindowError(f"{sources[0]} has no CRS")
        bounds = snapped_bounds(first.crs, first.transform, first.res, tiles, margin_m)
        out = []
        for s, meta in zip(sources, metas):
            vrt = self._vrt(s, meta, bounds) if meta is not None else None
            if vrt is None:
                if not fallback:
                    raise DemMirrorMiss(f"the mirror does not hold the window of {s}")
                self.progress(f"dem mirror: reading {s} from the source")
                out.append(s)
            else:
                self.progress(f"dem mirror: reading {s} from the mirror")
                out.append(vrt)
        return out

    def _vrt(self, src: str, meta: RasterMeta, bounds) -> str | None:
        e = self.entry(src)
        block_px = int(e["block_px"])
        need = blocks_of(pixel_window(meta, bounds), block_px)
        entries = []
        for c, r in need:
            b = e.get("blocks", {}).get(f"{c}/{r}")
            if b is None:
                self.progress(f"dem mirror: block {c}/{r} of {src} is not mirrored")
                return None
            if not b.get("empty"):
                entries.append(((c, r), b))
        paths = self._fetch_all([(f"{DEM_PREFIX}{b['sha256']}.tif", b["sha256"], b["size"]) for _cr, b in entries])
        if any(p is None for p in paths):
            return None
        placed = []
        for ((c, r), _b), path in zip(entries, paths):
            w = block_window(meta, c, r, block_px)
            with rasterio.open(path) as ds:
                if (ds.width, ds.height, ds.dtypes[0]) != (w.width, w.height, meta.dtype):
                    self.progress(f"dem mirror: block {c}/{r} of {src} has the wrong shape")
                    return None
            placed.append((path, w))
        doc = vrt_xml(meta, placed)
        name = hashlib.sha256(doc.encode("utf-8")).hexdigest()
        path = self.cache / "vrt" / f"{name}.vrt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(doc, encoding="utf-8")
        return str(path)

    # climb

    def climb_array(self, src: str, width: int, height: int) -> np.ndarray | None:
        """The climb read of `src` at width x height (climb.ClimbDem), or None if not mirrored."""
        e = self.entry(src)
        c = (e or {}).get("climb", {}).get(f"{width}x{height}")
        if c is None:
            return None
        path = self._fetch(f"{DEM_PREFIX}{c['sha256']}.tif", c["sha256"], c["size"])
        if path is None:
            return None
        with rasterio.open(path) as ds:
            if (ds.width, ds.height) != (width, height):
                self.progress(f"dem mirror: climb read of {src} has the wrong shape")
                return None
            return ds.read(1)


def _num(v: float) -> str:
    return "nan" if math.isnan(v) else repr(float(v))


def vrt_xml(meta: RasterMeta, placed: Iterable[tuple[Path, Window]]) -> str:
    """A VRT with `meta`'s grid holding each (file, window) at its pixel offset, nodata elsewhere."""
    t = meta.transform
    gt = ", ".join(_num(v) for v in (t.c, t.a, t.b, t.f, t.d, t.e))
    band = [f'  <VRTRasterBand dataType="{_GDAL_TYPES[meta.dtype]}" band="1">']
    if meta.nodata is not None:
        band.append(f"    <NoDataValue>{_num(meta.nodata)}</NoDataValue>")
    for path, w in placed:
        band += ["    <SimpleSource>",
                 f'      <SourceFilename relativeToVRT="0">{escape(str(Path(path).resolve()))}</SourceFilename>',
                 "      <SourceBand>1</SourceBand>",
                 f'      <SrcRect xOff="0" yOff="0" xSize="{w.width}" ySize="{w.height}"/>',
                 f'      <DstRect xOff="{w.col_off}" yOff="{w.row_off}" xSize="{w.width}" ySize="{w.height}"/>',
                 "    </SimpleSource>"]
    band.append("  </VRTRasterBand>")
    return "\n".join([f'<VRTDataset rasterXSize="{meta.width}" rasterYSize="{meta.height}">',
                      f"  <SRS>{escape(meta.crs.to_wkt())}</SRS>",
                      f"  <GeoTransform>{gt}</GeoTransform>", *band, "</VRTDataset>", ""])


# --- seeding ------------------------------------------------------------------------------------

@dataclass
class DemRead:
    """One DEM read of a build: the rasters (first wins) and the tiles whose window is cut."""
    label: str
    sources: list[str]
    tiles: list[TileId]


def build_windows(config: str | Path, area_ids: Sequence[str]) -> list[DemRead]:
    """The DEM window of every chunk build-tiles.yml would build for the areas (all their tiles):
    the decided tiles of each z11 cell (+ margin rings), with the cell area's rasters."""
    from . import build_plan as bp
    cfg = bp.load_areas(config)
    ids = [a.id for a in cfg.areas] if list(area_ids) == ["all"] else list(area_ids)
    p = bp.plan(cfg, areas=ids)
    return [DemRead(f"{e['area']}:{e['chunk']}", e["dem"].split(), [TileId.parse(t) for t in e["context"].split()])
            for e in bp.chunk_entries(p, cfg)]


def _write_tif(path: Path, data: np.ndarray, meta: RasterMeta, transform: Affine, tags: dict) -> None:
    profile = {"driver": "GTiff", "width": data.shape[1], "height": data.shape[0], "count": 1, "dtype": data.dtype,
               "crs": meta.crs, "transform": transform, "nodata": meta.nodata, "tiled": True, "blockxsize": 512,
               "blockysize": 512, "compress": "deflate", "predictor": 3 if data.dtype.kind == "f" else 2}
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data, 1)
        dst.update_tags(**tags)


def _store(tmp: Path, out_cdn: Path, prefix: str, ext: str) -> dict:
    sha = sha256_file(tmp)
    key = f"{prefix}{sha}{ext}"
    dst = out_cdn / key
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.replace(tmp, dst)
    return {"sha256": sha, "size": dst.stat().st_size, "key": key}


def seed(out_dir: str | Path, manifest: dict, windows: Sequence[DemRead] = (), climb_sources: Sequence[str] = (),
         climb_resolution_m: float | None = None, files: dict[str, str] | None = None,
         margin_m: float = DEFAULT_MARGIN_M, block_px: int = BLOCK_PX, progress: Progress | None = None,
         count_only: bool = False) -> dict:
    """Read what `windows` (tile builds), `climb_sources` (the catalogue) and `files` (url ->
    pinned sha256) need and is not in `manifest` yet from the sources, write the new objects to
    OUT/cdn/<key> and return the extended manifest (also written to OUT/dem-mirror.json, and as
    its own provenance record to OUT/cdn/mirror/dem/1/<sha256>.json; OUT/mirror.objects lists
    every key it names). Raises DemMirrorError if a source's header differs from the one the
    manifest recorded (a changed source needs a new edition URL, never a silent swap).

    `count_only` reads only the headers and returns the counts (`stats.needed`: source ->
    blocks needed / new), writing nothing."""
    from .climb import DEM_RESOLUTION_M, climb_read, climb_shape
    say = progress or (lambda _m: None)
    out = Path(out_dir)
    cdn = out / "cdn"
    tmpdir = out / "tmp"
    tmpdir.mkdir(parents=True, exist_ok=True)
    m = json.loads(json.dumps(check_manifest(manifest)))
    res_m = DEM_RESOLUTION_M if climb_resolution_m is None else climb_resolution_m
    stats = {"blocks_new": 0, "blocks_empty": 0, "bytes_new": 0, "climb_new": 0, "files_new": 0, "needed": {}}
    with rasterio.Env(**_gdal_env()):
        opened: dict[str, rasterio.io.DatasetReader] = {}

        def ds_of(src: str):
            if src not in opened:
                opened[src] = rasterio.open(src)
            return opened[src]

        def source_entry(src: str) -> dict:
            key = source_key(src)
            meta = RasterMeta.of(ds_of(src))
            if meta.crs is None:
                raise DemMirrorError(f"{src} has no CRS")
            e = m["sources"].get(key)
            if e is None:
                e = {**meta.entry(), **provenance(key), "edition": edition(key), "block_px": block_px,
                     "blocks": {}, "climb": {}, "read": "raw pixels, no resampling (blocks); "
                     "climb: Resampling.average to the shape in the key"}
                m["sources"][key] = e
            elif not RasterMeta.from_entry(e).same_as(meta):
                raise DemMirrorError(f"{src} differs from the header the mirror recorded: a changed source "
                                     "needs a new URL")
            return e

        try:
            need: dict[str, set[tuple[int, int]]] = {}
            for w in windows:
                first = RasterMeta.of(ds_of(w.sources[0]))
                bounds = snapped_bounds(first.crs, first.transform, first.res, w.tiles, margin_m)
                for s in w.sources:
                    e = source_entry(s)
                    blocks = blocks_of(pixel_window(RasterMeta.from_entry(e), bounds), int(e["block_px"]))
                    need.setdefault(s, set()).update(blocks)
                    say(f"{w.label}: {len(blocks)} blocks of {s.rsplit('/', 1)[-1]}")
            for s, blocks in need.items():
                e = source_entry(s)
                meta = RasterMeta.from_entry(e)
                bp_ = int(e["block_px"])
                todo = sorted(b for b in blocks if f"{b[0]}/{b[1]}" not in e["blocks"])
                say(f"{s}: {len(blocks)} blocks needed, {len(todo)} new")
                stats["needed"][source_key(s)] = {"blocks": len(blocks), "new": len(todo)}
                if count_only:
                    continue
                for n, (c, r) in enumerate(todo):
                    win = block_window(meta, c, r, bp_)
                    data = ds_of(s).read(1, window=win)
                    nd = meta.nodata
                    if nd is not None and (np.isnan(data).all() if math.isnan(nd) else (data == nd).all()):
                        e["blocks"][f"{c}/{r}"] = {"empty": True}
                        stats["blocks_empty"] += 1
                        continue
                    tmp = tmpdir / "block.tif"
                    transform = meta.transform @ Affine.translation(win.col_off, win.row_off)
                    _write_tif(tmp, data, meta, transform, {
                        "OMNIABUS_MIRROR_SOURCE": source_key(s), "OMNIABUS_MIRROR_WINDOW":
                        f"{win.col_off},{win.row_off},{win.width},{win.height}", "LICENSE": e["licence"],
                        "ATTRIBUTION": e["attribution"]})
                    o = _store(tmp, cdn, DEM_PREFIX, ".tif")
                    e["blocks"][f"{c}/{r}"] = {"sha256": o["sha256"], "size": o["size"]}
                    stats["blocks_new"] += 1
                    stats["bytes_new"] += o["size"]
                    if n % 10 == 9:
                        say(f"  {n + 1}/{len(todo)} blocks, {stats['bytes_new'] / 1e6:.0f} MB")
            for s in [] if count_only else climb_sources:
                e = source_entry(s)
                ds = ds_of(s)
                w_, h_ = climb_shape(ds.width, ds.height, ds.res[1], ds.crs.is_geographic, res_m)
                if f"{w_}x{h_}" in e["climb"]:
                    continue  # mirrored already: not read again
                data, transform, shape = climb_read(ds, res_m)
                tmp = tmpdir / "climb.tif"
                _write_tif(tmp, data, RasterMeta.of(ds), transform, {
                    "OMNIABUS_MIRROR_SOURCE": source_key(s), "OMNIABUS_MIRROR_CLIMB": f"{shape} average",
                    "LICENSE": e["licence"], "ATTRIBUTION": e["attribution"]})
                o = _store(tmp, cdn, DEM_PREFIX, ".tif")
                e["climb"][shape] = {"sha256": o["sha256"], "size": o["size"]}
                stats["climb_new"] += 1
                stats["bytes_new"] += o["size"]
                say(f"climb read of {s.rsplit('/', 1)[-1]} ({shape}): {o['size'] / 1e6:.1f} MB")
        finally:
            for ds in opened.values():
                ds.close()
    if count_only:
        shutil.rmtree(tmpdir, ignore_errors=True)
        return {"manifest": m, "stats": stats}
    for url, sha in (files or {}).items():
        if url in m["files"] and m["files"][url]["sha256"] == sha:
            continue
        tmp = tmpdir / "file"
        req = urllib.request.Request(url, headers={"User-Agent": f"omniabus-importer/{__version__}"})
        with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        got = sha256_file(tmp)
        if got != sha:
            raise DemMirrorError(f"{url}: sha256 {got}, pinned {sha}")
        ext = "".join(Path(urllib.parse.urlparse(url).path).suffixes[-1:])
        o = _store(tmp, cdn, FILE_PREFIX, ext)
        m["files"][url] = {**o, **provenance(url)}
        stats["files_new"] += 1
        stats["bytes_new"] += o["size"]
    shutil.rmtree(tmpdir, ignore_errors=True)
    check_manifest(m)
    doc = dump_manifest(m)
    (out / "dem-mirror.json").write_bytes(doc)
    rec = cdn / f"{DEM_PREFIX}{hashlib.sha256(doc).hexdigest()}.json"
    rec.parent.mkdir(parents=True, exist_ok=True)
    rec.write_bytes(doc)
    keys = object_keys(m) + [rec.relative_to(cdn).as_posix()]
    (out / "mirror.objects").write_text("".join(k + "\n" for k in sorted(keys)), encoding="utf-8")
    stats["objects"] = len(keys)
    stats["bytes_total"] = sum_bytes(m)
    stats["manifest_sha256"] = hashlib.sha256(doc).hexdigest()
    return {"manifest": m, "stats": stats}


def sum_bytes(m: dict) -> int:
    n = 0
    for s in m.get("sources", {}).values():
        n += sum(e.get("size", 0) for e in s.get("blocks", {}).values())
        n += sum(e["size"] for e in s.get("climb", {}).values())
    return n + sum(e["size"] for e in m.get("files", {}).values())


def prove(manifest: dict, base_url: str | Sequence[str], work: str | Path, windows: Sequence[DemRead] = (),
          climb_sources: Sequence[str] = (), climb_resolution_m: float | None = None,
          margin_m: float = DEFAULT_MARGIN_M, progress: Progress | None = None) -> list[dict]:
    """Read every window and climb raster once from the source and once from the mirror (no
    fallback) and compare: the window GeoTIFFs byte for byte, the climb arrays bit for bit.
    Returns one record per read with `same`."""
    from .climb import DEM_RESOLUTION_M, climb_read, climb_shape
    from .dem_window import cut_dem_window
    say = progress or (lambda _m: None)
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    mirror = DemMirror(manifest, work / "cache", base_url, progress)
    res_m = DEM_RESOLUTION_M if climb_resolution_m is None else climb_resolution_m
    out = []
    for w in windows:
        a, b = work / "direct.tif", work / "mirror.tif"
        cut_dem_window(w.sources, w.tiles, str(a), margin_m=margin_m)
        cut_dem_window(w.sources, w.tiles, str(b), margin_m=margin_m, mirror=mirror, fallback=False)
        rec = {"read": w.label, "direct": sha256_file(a), "mirror": sha256_file(b)}
        rec["same"] = rec["direct"] == rec["mirror"]
        say(f"prove {w.label}: {'identical' if rec['same'] else 'DIFFERENT'} ({rec['direct'][:12]}…)")
        out.append(rec)
        a.unlink()
        b.unlink()
    with rasterio.Env(**_gdal_env()):
        for s in climb_sources:
            with rasterio.open(s) as ds:
                data, _t, shape = climb_read(ds, res_m)
                w_, h_ = climb_shape(ds.width, ds.height, ds.res[1], ds.crs.is_geographic, res_m)
            got = mirror.climb_array(s, w_, h_)
            same = got is not None and got.dtype == data.dtype and got.tobytes() == data.tobytes()
            say(f"prove climb {s.rsplit('/', 1)[-1]} ({shape}): {'identical' if same else 'DIFFERENT'}")
            out.append({"read": f"climb:{source_key(s)}", "same": same})
    return out
