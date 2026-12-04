"""Package built regions as a world data release in the CDN layout (ADR 0016 §2, phase 1).

Input: one or more region directories as `build-region` writes them (`manifest.json` +
`<z>/<x>/<y>/<file>`) — the curated regions that ADR 0017 builds eagerly — and the local
copies of the build inputs their manifests name. Output (`out/`), the artifact that
`tools/cdn/publish-world.yml` uploads:

    out/cdn/tiles/<major>/<z>/<x>/<y>/<sha256>.<file>      every tile part, by content
    out/cdn/manifests/<major>/8/<x>/<y>/<sha256>.json      region manifest = manifest.json verbatim
    out/cdn/sources/world/<major>/<release>/               inputs, attribution, release note (§7)
    out/release.json                                       release index (release-v0)
    out/release.objects                                    every bucket key the release needs

The region manifest is the importer's `manifest.json` byte for byte, so a client installs a
region by writing it and the parts it names back into the local layout. Phase 1 keeps one
curated region per z8 cell (ADR 0012's region size); the release index lists them under
`regions` (z8 cell → manifest) and `curated` (installable regions by id). Nothing here talks
to the network; uploading is `tools/cdn/upload.sh`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .grid import TileId

Progress = Callable[[str], None]

MAJOR = 1
REGION_ZOOM = 8
DEFAULT_BASE_URL = "https://cdn.omniabus.org/"
MAX_RELEASE = 2_000_000_000
_HEX64 = re.compile(r"[0-9a-f]{64}")
_SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
# Files the release writes into sources/world/<major>/<release>/ itself.
_RESERVED = {"attribution.json", "ATTRIBUTION.md", "release-note.json"}


class ReleaseError(ValueError):
    pass


@dataclass(frozen=True)
class _Region:
    id: str
    name: str
    cell: str
    manifest_sha: str
    manifest_size: int


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical(obj) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=1) + "\n").encode("utf-8")


def _place(src: Path, dst: Path) -> None:
    """Hard-link (same file system) or copy `src` to `dst`; an existing identical file is kept."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def _write(dst: Path, data: bytes) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(data)


def _region_cell(tiles: Sequence[TileId], region_id: str) -> str:
    cells = set()
    for t in tiles:
        if t.z < REGION_ZOOM:
            raise ReleaseError(f"region {region_id}: tile {t} is coarser than z{REGION_ZOOM}")
        s = t.z - REGION_ZOOM
        cells.add((t.x >> s, t.y >> s))
    if len(cells) != 1:
        raise ReleaseError(f"region {region_id} spans {len(cells)} z{REGION_ZOOM} cells; phase 1 needs exactly one")
    x, y = cells.pop()
    return f"{REGION_ZOOM}/{x}/{y}"


def _package_region(region_dir: Path, cdn: Path, major: int, progress: Progress | None
                    ) -> tuple[_Region, dict]:
    """Copy the parts of one region into the content tree; returns the region and its manifest."""
    path = region_dir / "manifest.json"
    try:
        raw = path.read_bytes()
        manifest = json.loads(raw)
    except (OSError, ValueError) as e:
        raise ReleaseError(f"{path}: {e}") from None
    if not isinstance(manifest, dict) or manifest.get("format") != "omniabus-tile-manifest":
        raise ReleaseError(f"{path} is not an OmniaBus region manifest")
    region_id = manifest.get("id")
    if not isinstance(region_id, str) or not _SAFE_NAME.fullmatch(region_id):
        raise ReleaseError(f"{path}: region id {region_id!r} is not a plain name")
    tiles_doc = manifest.get("tiles")
    if not isinstance(tiles_doc, dict) or not tiles_doc:
        raise ReleaseError(f"{path}: no tiles")
    try:
        tiles = [TileId.parse(k) for k in tiles_doc]
    except ValueError as e:
        raise ReleaseError(f"{path}: {e}") from None
    for key, tile in zip(tiles_doc, tiles):
        if key != str(tile):  # e.g. "14/08842/5674": the client would look under another key
            raise ReleaseError(f"{path}: tile id {key!r} is not canonical")
    cell = _region_cell(tiles, region_id)
    parts = 0
    for tile in tiles:
        tile_parts = tiles_doc[str(tile)].get("parts") if isinstance(tiles_doc[str(tile)], dict) else None
        if not isinstance(tile_parts, dict) or not tile_parts:
            raise ReleaseError(f"region {region_id}: tile {tile} has no parts")
        for part, entry in tile_parts.items():
            if not isinstance(entry, dict):
                raise ReleaseError(f"region {region_id}: tile {tile} part {part}: not an object")
            file, sha, size = entry.get("file"), entry.get("sha256"), entry.get("size")
            if not (isinstance(file, str) and _SAFE_NAME.fullmatch(file) and isinstance(sha, str)
                    and _HEX64.fullmatch(sha) and isinstance(size, int) and not isinstance(size, bool)):
                raise ReleaseError(f"region {region_id}: tile {tile} part {part}: bad file/sha256/size")
            src = region_dir / str(tile) / file
            if not src.is_file() or src.stat().st_size != size or _sha256(src) != sha:
                raise ReleaseError(f"region {region_id}: {tile}/{file} is missing or does not match the manifest")
            _place(src, cdn / "tiles" / str(major) / str(tile) / f"{sha}.{file}")
            parts += 1
    sha = hashlib.sha256(raw).hexdigest()
    _write(cdn / "manifests" / str(major) / cell / f"{sha}.json", raw)
    if progress:
        progress(f"region {region_id} ({cell}): {len(tiles)} tiles, {parts} parts")
    return _Region(region_id, str(manifest.get("name") or ""), cell, sha, len(raw)), manifest


def package_release(regions: Sequence[str | Path], release: int, out: str | Path, *,
                    source_dirs: Sequence[str | Path] = (), major: int = MAJOR,
                    base_url: str = DEFAULT_BASE_URL, generated: str | None = None,
                    commit: str | None = None, progress: Progress | None = None) -> dict:
    """Write the release of `regions` into `out` (see the module docstring). `out` must be
    missing or empty. Every input a region manifest names with a sha256 (OSM extract, DEM,
    geoid) must be found under `source_dirs` with that hash: ODbL (ADR 0016 §7) needs the OSM
    input published with the release. Returns a summary."""
    if not 1 <= release <= MAX_RELEASE:
        raise ReleaseError(f"release must be 1..{MAX_RELEASE}")
    if not base_url.startswith("https://") or not base_url.endswith("/"):
        raise ReleaseError("base URL must be https://…/")
    if not regions:
        raise ReleaseError("no regions")
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise ReleaseError(f"{out} is not empty")
    cdn = out / "cdn"
    src_prefix = f"sources/world/{major}/{release}"
    sources_out = cdn / src_prefix
    generated = generated or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    packaged: list[_Region] = []
    attribution: list[str] = []
    inputs: dict[str, str] = {}  # file name -> sha256
    notes = []
    for region_dir in regions:
        region, manifest = _package_region(Path(region_dir), cdn, major, progress)
        if any(r.id == region.id for r in packaged):
            raise ReleaseError(f"region id {region.id} given twice")
        if any(r.cell == region.cell for r in packaged):
            raise ReleaseError(f"regions {region.id} and "
                               f"{next(r.id for r in packaged if r.cell == region.cell)} share z8 cell {region.cell}")
        packaged.append(region)
        for text in manifest.get("attribution") or []:
            if isinstance(text, str) and text not in attribution:
                attribution.append(text)
        for s in manifest.get("sources") or []:
            if not isinstance(s, dict) or not isinstance(s.get("sha256"), str):
                continue  # remote inputs are recorded by location only
            name = s.get("file")
            if not isinstance(name, str) or not _SAFE_NAME.fullmatch(name):
                raise ReleaseError(f"region {region.id}: source {s.get('id')!r} has no plain file name")
            if name in _RESERVED:
                raise ReleaseError(f"region {region.id}: input file name {name} is reserved for the release")
            if inputs.get(name, s["sha256"]) != s["sha256"]:
                raise ReleaseError(f"two different inputs are named {name}")
            if name not in inputs:
                found = next((Path(d) / name for d in source_dirs
                              if (Path(d) / name).is_file() and _sha256(Path(d) / name) == s["sha256"]), None)
                if found is None:
                    raise ReleaseError(f"input {name} (sha256 {s['sha256'][:12]}…) of region {region.id} "
                                       "not found in the source directories")
                _place(found, sources_out / name)
                inputs[name] = s["sha256"]
        notes.append({"id": region.id, "name": region.name, "region": region.cell,
                      "manifest": {"sha256": region.manifest_sha, "size": region.manifest_size},
                      "sources": manifest.get("sources") or []})

    attribution_json = _canonical({"format": "attribution-v0", "texts": attribution})
    _write(sources_out / "attribution.json", attribution_json)
    _write(sources_out / "ATTRIBUTION.md",
           ("# Attribution\n\n" + "".join(f"- {t}\n" for t in attribution)).encode("utf-8"))
    _write(sources_out / "release-note.json", _canonical({
        "format": "release-note-v0", "major": major, "release": release, "generated": generated,
        "importer": {"name": "omniabus-importer", "version": __version__, "commit": commit},
        "regions": notes, "inputs": [{"file": k, "sha256": v} for k, v in sorted(inputs.items())]}))

    index = {
        "format": "release-v0", "major": major, "release": release, "generated": generated,
        "regions": {r.cell: {"sha256": r.manifest_sha, "size": r.manifest_size} for r in packaged},
        "curated": [{"id": r.id, "name": r.name, "region": r.cell} for r in packaged],
        "packs": {},
        "attribution": {"sha256": hashlib.sha256(attribution_json).hexdigest(), "size": len(attribution_json)},
        "sources": f"{base_url}{src_prefix}/",
    }
    index_bytes = _canonical(index)
    _write(out / "release.json", index_bytes)
    index_sha = hashlib.sha256(index_bytes).hexdigest()
    keys = sorted(p.relative_to(cdn).as_posix() for p in cdn.rglob("*") if p.is_file())
    keys += [f"releases/{major}/{index_sha}.json", f"releases/{major}/{index_sha}.objects"]
    _write(out / "release.objects", ("\n".join(sorted(keys)) + "\n").encode("utf-8"))
    size = sum(p.stat().st_size for p in cdn.rglob("*") if p.is_file())
    return {"release": release, "regions": [r.id for r in packaged], "objects": len(keys),
            "bytes": size, "release_index_sha256": index_sha}
