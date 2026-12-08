"""Prepare and apply world publishes (ADR 0019 §1.3): builds, catalogues, retirements.

A publish is planned against the live state (head + index, read over HTTPS or from a local
tree) and produces a `Plan`: the new immutable objects by key, the new head, and the list of
every key the head names. The plan is then either

- written into a staging directory (`write_plan`) that the publish job uploads with
  `tools/cdn/upload.sh` (content, check) and `tools/cdn/switch_head.sh` (head, pointer last), or
- applied to a local CDN tree directly (`apply_local`): `omniabus-import publish-local`, the
  developer source of ADR 0019 §4.1 and the mini-CDN fixture.

Both paths follow the same order: objects first, the head copy under `heads/1/`, the pointer
`latest/index-1.json` last. The plan carries the live generation it was made against; a
publish refuses to switch if the live pointer moved in the meantime.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

from . import world_index as wi

Progress = Callable[[str], None]
RELEASE_NOTE_FORMAT = "release-note-v1"
# A region dir may carry this file next to manifest.json (written by the build job).
CHUNK_FILE = "chunk.json"


class PublishError(ValueError):
    pass


@dataclass
class Plan:
    live_generation: int | None  # None = nothing was published yet
    head: dict
    files: dict[str, Path | bytes] = field(default_factory=dict)  # new immutable objects
    objects: list[str] = field(default_factory=list)  # every key the head names (no prefixes)
    prefixes: list[str] = field(default_factory=list)
    summary: dict = field(default_factory=dict)

    @property
    def generation(self) -> int:
        return self.head["generation"]

    @property
    def head_bytes(self) -> bytes:
        return wi.encode_head(self.head)


@dataclass
class Live:
    head: dict | None
    index: dict | None

    @property
    def generation(self) -> int | None:
        return self.head["generation"] if self.head else None


def read_live(read: wi.Reader) -> Live:
    head = wi.read_head(read)
    return Live(head, wi.read_index(read, head) if head else None)


def _overlay(files: dict[str, Path | bytes], read: wi.Reader) -> wi.Reader:
    def r(key: str, fresh: bool = False) -> bytes:
        if key in files:
            v = files[key]
            return v if isinstance(v, bytes) else Path(v).read_bytes()
        return read(key, fresh)
    return r


def _finish(read: wi.Reader, live: Live, head: dict, files: dict[str, Path | bytes], summary: dict) -> Plan:
    w = wi.walk(_overlay(files, read), head)
    return Plan(live_generation=live.generation, head=head, files=files, objects=sorted(w.objects),
                prefixes=w.prefixes, summary={**summary, "generation": head["generation"], "tiles": w.tiles,
                                              "parts": w.parts})


def _live_attribution(read: wi.Reader, live: Live) -> list[str]:
    if live.head is None:
        return []
    a = live.head["attribution"]
    doc = wi.json_of(wi.get(read, wi.attribution_key(a["sha256"]), a), "attribution")
    return [t for t in doc.get("texts", []) if isinstance(t, str)]


def _add(files: dict, key: str, data: bytes | Path) -> None:
    if key in files:
        old = files[key]
        old_b = old if isinstance(old, bytes) else Path(old).read_bytes()
        new_b = data if isinstance(data, bytes) else Path(data).read_bytes()
        if old_b != new_b:
            raise PublishError(f"two different objects for {key}")
        return
    files[key] = data


def _canonical_pretty(obj) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=1) + "\n").encode("utf-8")


# --- build ------------------------------------------------------------------------------------

@dataclass
class Region:
    """A built region directory (`manifest.json` + `<z>/<x>/<y>/<part>.zst`) and its countries."""

    path: Path
    cc: list[str]
    sources: list[Path] = field(default_factory=list)  # input files published with the build (ODbL)
    chunk: str = ""


def load_region(path: str | Path, cc: list[str] | None = None) -> Region:
    """A region dir; `chunk.json` beside its manifest (written by the build job) supplies the
    countries, the chunk id and the input files to publish, unless `cc` is given."""
    p = Path(path)
    meta = {}
    if (p / CHUNK_FILE).is_file():
        meta = wi.json_of((p / CHUNK_FILE).read_bytes(), str(p / CHUNK_FILE))
    ccs = cc or meta.get("cc")
    if not ccs:
        raise PublishError(f"{p}: no country codes (chunk.json or --cc)")
    sources = []
    for name in meta.get("sources", []):
        if not isinstance(name, str) or "/" in name or name.startswith("."):
            raise PublishError(f"{p}/{CHUNK_FILE}: bad source file name {name!r}")
        if not (p / name).is_file():
            raise PublishError(f"{p}: source file {name} named in chunk.json is missing")
        sources.append(p / name)
    return Region(p, list(ccs), sources, str(meta.get("chunk", "")))


def prepare_build(read: wi.Reader, regions: list[Region], *, build_id: str, compat: wi.Compat, generated: str,
                  inputs: dict | None = None, importer: str = "", first: bool = False,
                  min_game_overrides: dict[str, str] | None = None, progress: Progress | None = None) -> Plan:
    """Plan the publish of built regions: their parts, the merged index, the build's sources
    prefix (inputs + release note + attribution) and a new head. `first` must be given exactly
    when nothing is live yet (a missing head is never assumed by accident).

    `min_game_overrides` (tile id -> version) exists for test fixtures only."""
    say = progress or (lambda _m: None)
    if not regions:
        raise PublishError("no regions to publish")
    live = read_live(read)
    if live.head is None and not first:
        raise PublishError(f"no live head at {wi.HEAD_KEY}; pass first only for the very first publish")
    if live.head is not None and first:
        raise PublishError(f"a head is live (generation {live.generation}); first is only for the very first publish "
                           "(re-running a first publish that already switched: dispatch a new run without first)")
    files: dict[str, Path | bytes] = {}
    built: dict[str, dict] = {}
    texts = _live_attribution(read, live)
    build_texts: list[str] = []  # the build's own (sources/ must not depend on the live state)
    prefix = wi.sources_prefix(build_id)
    chunks = []
    live_parts = {wi.part_key(k, p["sha256"], n) for k, e in (live.index or {"tiles": {}})["tiles"].items()
                  for n, p in e["parts"].items()}
    for region in regions:
        try:
            manifest = json.loads((region.path / "manifest.json").read_bytes())
        except (OSError, ValueError) as e:
            raise PublishError(f"{region.path}/manifest.json: {e}") from None
        entries = wi.entries_from_manifest(manifest, compat, region.cc, build_id)
        for key, entry in entries.items():
            if key in built:
                continue  # a tile in two regions: the first one wins (area file order)
            for name, p in entry["parts"].items():
                src = region.path / key / f"{name}.zst"
                if not src.is_file() or src.stat().st_size != p["size"]:
                    raise PublishError(f"{src} is missing or does not match the manifest")
                if wi.sha256(src.read_bytes()) != p["sha256"]:
                    raise PublishError(f"{src} does not match its sha256")
                if wi.part_key(key, p["sha256"], name) not in live_parts:  # unchanged parts are live already
                    _add(files, wi.part_key(key, p["sha256"], name), src)
            if min_game_overrides and key in min_game_overrides:
                entry = {**entry, "min_game": min_game_overrides[key]}
            built[key] = entry
        build_texts += [t for t in manifest.get("attribution") or [] if isinstance(t, str)]
        for s in region.sources:
            _add(files, prefix + s.name, s)
        chunks.append({"chunk": region.chunk, "tiles": wi.sort_tiles(entries), "cc": sorted(region.cc),
                       "sources": manifest.get("sources") or []})
        say(f"region {region.path.name}: {len(entries)} tiles")
    generation = (live.generation or 0) + 1
    build_info = {"importer": importer, "inputs": inputs or {}}
    index, counts = wi.merge_index(live.index, built, {build_id: build_info}, generation)
    blob, raw = wi.encode_index(index)
    _add(files, wi.index_key(wi.sha256(blob)), blob)
    att = wi.attribution_doc(texts + build_texts)
    _add(files, wi.attribution_key(wi.sha256(att)), att)
    # Everything under sources/…/b/<build>/ depends only on the build (regions, inputs,
    # importer), so staging the same build again — a re-run after a partial publish — yields
    # the same immutable bytes.
    own = wi.attribution_doc(build_texts)
    _add(files, prefix + "attribution.json", own)
    _add(files, prefix + "ATTRIBUTION.md",
         ("# Attribution\n\n" + "".join(f"- {t}\n" for t in json.loads(own)["texts"])).encode("utf-8"))
    _add(files, prefix + "release-note.json", _canonical_pretty({
        "format": RELEASE_NOTE_FORMAT, "major": wi.MAJOR, "build": build_id, "importer": importer,
        "inputs": inputs or {}, "chunks": sorted(chunks, key=lambda c: (c["chunk"], c["tiles"])),
        "files": sorted(s.name for r in regions for s in r.sources)}))
    keep = {k: live.head[k] for k in ("catalogue", "overview") if k in live.head} if live.head else {}
    head = wi.make_head(generation=generation, generated=generated,
                        min_game=_head_min_game(compat, live), tiles=wi.ref(blob, raw),
                        attribution=wi.ref(att), **keep)
    return _finish(read, live, head, files, {"kind": "build", "build": build_id, **counts,
                                             "built": len(built)})


def _head_min_game(compat: wi.Compat, live: Live) -> str:
    # Never lower than what is live: a client that adopted a head must keep parsing the next.
    return wi.max_version([compat.head] + ([live.head["min_game"]] if live.head else []))


# --- catalogue + overview ---------------------------------------------------------------------

def _catalogue_files(cat_dir: Path) -> tuple[dict, bytes, dict[str, Path]]:
    """The catalogue index (`index.json`, written by `omniabus-import catalogue`) and its files."""
    try:
        raw = (cat_dir / "index.json").read_bytes()
    except OSError as e:
        raise PublishError(f"{cat_dir}/index.json: {e}") from None
    doc = wi.check_catalogue_index(wi.json_of(raw, "catalogue index"))
    out = {}
    for c in doc["countries"]:
        p = cat_dir / c["file"]
        if not p.is_file() or wi.sha256(p.read_bytes()) != c["sha256"] or p.stat().st_size != c["size"]:
            raise PublishError(f"catalogue file {p} is missing or does not match the index")
        out[c["file"]] = p
    return doc, raw, out


def _overview_files(ov_dir: Path) -> tuple[bytes, dict[str, Path]]:
    """The overview index (`index.json`, written by `omniabus-import overview`) and its rasters."""
    try:
        raw = (ov_dir / "index.json").read_bytes()
    except OSError as e:
        raise PublishError(f"{ov_dir}/index.json: {e}") from None
    doc = wi.check_overview_index(wi.json_of(raw, "overview index"))
    out = {}
    for tiles in doc["levels"].values():
        for key, r in tiles.items():
            p = ov_dir / key / f"{r['sha256']}.webp"
            if not p.is_file() or wi.sha256(p.read_bytes()) != r["sha256"]:
                raise PublishError(f"overview raster {p} is missing or does not match the index")
            out[wi.overview_raster_key(key, r["sha256"])] = p
    return raw, out


def prepare_catalogue(read: wi.Reader, catalogue_dir: str | Path, *, generated: str,
                      overview_dir: str | Path | None = None, compat: wi.Compat,
                      attribution: Iterable[str] = (), force: bool = False) -> Plan | None:
    """Plan a catalogue (and overview) publish on top of the live head. Returns None if the
    live catalogue has the same OSM snapshot (nothing to do) unless `force`. Without a live
    head nothing can be published (ADR 0019 §1.1: "no head yet")."""
    live = read_live(read)
    if live.head is None:
        raise PublishError("no head yet: the first head comes from a build run (build-tiles.yml)")
    doc, raw, cfiles = _catalogue_files(Path(catalogue_dir))
    live_cat = wi.read_catalogue_index(read, live.head)
    if live_cat is not None and live_cat["snapshot"] == doc["snapshot"] and not force:
        return None
    files: dict[str, Path | bytes] = {wi.catalogue_index_key(wi.sha256(raw)): raw}
    for name, p in cfiles.items():
        files[wi.CATALOGUE_PREFIX + name] = p
    extra = {}
    if overview_dir is not None:
        oraw, ofiles = _overview_files(Path(overview_dir))
        files[wi.overview_index_key(wi.sha256(oraw))] = oraw
        files.update(ofiles)
        extra["overview"] = wi.ref(oraw)
    elif "overview" in live.head:
        extra["overview"] = live.head["overview"]
    texts = _live_attribution(read, live) + list(attribution)
    att = wi.attribution_doc(texts)
    files[wi.attribution_key(wi.sha256(att))] = att
    generation = live.generation + 1
    head = wi.make_head(generation=generation, generated=generated, min_game=_head_min_game(compat, live),
                        tiles=live.head["tiles"], attribution=wi.ref(att), catalogue=wi.ref(raw), **extra)
    return _finish(read, live, head, files, {"kind": "catalogue", "snapshot": doc["snapshot"],
                                             "countries": [c["cc"] for c in doc["countries"]],
                                             "overview": overview_dir is not None})


# --- retire -----------------------------------------------------------------------------------

def prepare_retire(read: wi.Reader, tiles: Iterable[str], *, generated: str, compat: wi.Compat) -> Plan | None:
    """Plan moving `tiles` into `retired`. Returns None if none of them is in the index."""
    live = read_live(read)
    if live.head is None:
        raise PublishError("no head yet: nothing to retire")
    generation = live.generation + 1
    index, done = wi.retire_tiles(live.index, tiles, generation)
    if not done:
        return None
    blob, raw = wi.encode_index(index)
    files: dict[str, Path | bytes] = {wi.index_key(wi.sha256(blob)): blob}
    keep = {k: live.head[k] for k in ("catalogue", "overview") if k in live.head}
    head = wi.make_head(generation=generation, generated=generated, min_game=_head_min_game(compat, live),
                        tiles=wi.ref(blob, raw), attribution=live.head["attribution"], **keep)
    return _finish(read, live, head, files, {"kind": "retire", "retired": done})


# --- output -----------------------------------------------------------------------------------

def _place(src: Path | bytes, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(src, bytes):
        tmp = dst.with_name(dst.name + ".tmp")
        tmp.write_bytes(src)
        os.replace(tmp, dst)
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def write_plan(plan: Plan, out: str | Path) -> dict:
    """Stage a plan for the publish job:

        OUT/cdn/<key>        every new immutable object (upload.sh content)
        OUT/head/head.json   the new head (switch_head.sh)
        OUT/head.objects     every key the head names, for upload.sh check
        OUT/plan.json        live generation it was made against, new generation, summary
    """
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise PublishError(f"{out} is not empty")
    for key, src in sorted(plan.files.items()):
        _place(src, out / "cdn" / key)
    _place(plan.head_bytes, out / "head" / "head.json")
    _place(("\n".join(plan.objects) + "\n").encode(), out / "head.objects")
    info = {"live_generation": plan.live_generation, "generation": plan.generation,
            "head_sha256": wi.sha256(plan.head_bytes), "summary": plan.summary}
    _place(_canonical_pretty(info), out / "plan.json")
    return info


def apply_local(plan: Plan, root: str | Path) -> dict:
    """Publish a plan into a local CDN tree: objects (never overwriting different bytes), the
    head under heads/1/, then the pointer last. Refuses if the live generation moved."""
    root = Path(root)
    live = wi.read_head(wi.make_reader(str(root)))
    if (live["generation"] if live else None) != plan.live_generation:
        raise PublishError(f"the live generation is {live['generation'] if live else None}, the plan was made "
                           f"against {plan.live_generation}: plan again")
    for key, src in sorted(plan.files.items()):
        dst = root / key
        data = src if isinstance(src, bytes) else Path(src).read_bytes()
        if dst.exists():
            if dst.read_bytes() != data:
                raise PublishError(f"{dst} exists with different bytes (immutable object)")
            continue
        _place(data, dst)
    missing = [k for k in plan.objects if not (root / k).is_file()]
    if missing:
        raise PublishError(f"{len(missing)} objects the head names are missing, e.g. {missing[0]}")
    head = plan.head_bytes
    _place(head, root / wi.head_key(wi.sha256(head)))
    _place(head, root / wi.HEAD_KEY)
    return {"generation": plan.generation, "objects": len(plan.objects), "new": len(plan.files)}
