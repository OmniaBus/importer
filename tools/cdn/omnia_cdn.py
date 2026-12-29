#!/usr/bin/env python3
"""Keys, signatures, release heads and garbage collection for the CDN (ADR 0016).

Signing scheme of ADR 0012 (same certificate and message format as the mod index's
`sign_index.py`, ADR 0015): Ed25519; an offline **root key** certifies short-lived signing
keys for exactly one role; signed messages are domain-separated by role.

Offline, on the machine that holds the root key (never in CI):
  root-init --out ROOT.pem                 new root key, passphrase-encrypted PKCS#8 PEM
  root-pub --root ROOT.pem                 print the root public key (base64)
  certify --root ROOT.pem --pub B64 --role ROLE --key-id ID [--days 90] [--out CERT.json]
  revoke --root ROOT.pem --list REVOCATIONS.json --key-id ID --reason TEXT [--new]

On the online machine (the seed goes straight into a GitHub environment secret):
  keygen --seed-out SEED                   new signing key: base64 seed (mode 600), prints pub

In CI (signing key from env OMNIA_SIGNING_KEY, base64 32-byte seed):
  head --release-index FILE --release N --mirrors MIRRORS.json --out HEAD.json
  head --from-head OLD.json --mirrors MIRRORS.json --out HEAD.json        (daily re-sign)
  sign FILE --cert CERT.json               writes FILE.sig (envelope, see `sign`)
  verify FILE --root-key B64 [--role R] [--revocations FILE] [--now TS]
  head-floor [--trusted HEAD] [--live HEAD] --root-key B64 [--major 1] [--revocations FILE]
                                           newest validly signed head (JSON)
  release-check --release N [--live N --unsigned N --pointer --first-release --recover --seen N --own N]
  check-objects --release-index F --objects F --content DIR   .objects covers every reference
  revocations-check --list F [--published F] --root-key B64   signed, not older than published
  cert-status --cert CERT.json [--warn-days 21]    exit 1 if expiring soon or expired
  gc-plan --listing LS.json --heads DIR --objects DIR [--world-objects DIR] --pin HEADKEY [--retention-days 90]

Root passphrase: prompted, or env OMNIA_ROOT_PASSPHRASE (tests only).
"""

from __future__ import annotations

import argparse
import base64
import datetime as _dt
import getpass
import hashlib
import json
import os
import re
import sys
from pathlib import Path

ROLES = ("world", "mod-index", "staging")
SIG_VERSION = "0.1"
MAX_CERT_DAYS = 366
TS_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
# Prefixes the garbage collector may delete from. latest/, keys/ and mirror/ (the importer's DEM
# mirror, named by no head: docs/dem-mirror.md in OmniaBus/importer) are never touched.
GC_PREFIXES = ("tiles/", "manifests/", "releases/", "heads/", "packs/", "assets/", "sources/", "index/",
               "catalogue/", "overview/", "attribution/")
WORLD_HEAD = "omniabus-world-head"  # ADR 0019 index-1 heads
HEX64 = re.compile(r"^[0-9a-f]{64}$")
MAX_RELEASE = 2_000_000_000
MAX_RELEASE_JUMP = 100  # clients refuse a release this much above the highest they have seen


# --- helpers --------------------------------------------------------------------------------

def canonical(obj) -> bytes:
    """The canonical form signed for certificates and revocation lists (other signed files are
    signed as raw bytes): sorted keys, no whitespace, ASCII only (non-ASCII as \\uXXXX escapes,
    so any JSON library can reproduce it). Identical to ADR 0015's form for ASCII data."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def b64(b: bytes) -> str:
    return base64.b64encode(b).decode()


def unb64(s: str) -> bytes:
    return base64.b64decode(s, validate=True)


def ts(t: _dt.datetime) -> str:
    return t.astimezone(_dt.timezone.utc).strftime(TS_FORMAT)


def parse_ts(s: str) -> _dt.datetime:
    return _dt.datetime.strptime(s, TS_FORMAT).replace(tzinfo=_dt.timezone.utc)


def utcnow() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0)


def sig_message(role: str, data: bytes) -> bytes:
    return b"omniabus-sig-v0\x00" + role.encode() + b"\x00" + data


def cert_message(cert: dict) -> bytes:
    return b"omniabus-cert-v0\x00" + canonical({k: v for k, v in cert.items() if k != "root_signature"})


def revocations_message(body: dict) -> bytes:
    return b"omniabus-revocations-v0\x00" + canonical(body)


def _crypto():
    # Imported lazily: gc-plan, head and cert-status work with the standard library only.
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
    return InvalidSignature, serialization, Ed25519PrivateKey, Ed25519PublicKey


def public_b64(key) -> str:
    _, ser, _, _ = _crypto()
    return b64(key.public_key().public_bytes(ser.Encoding.Raw, ser.PublicFormat.Raw))


def write_secret(path: Path, data: bytes) -> None:
    """Creates a new file readable only by the owner; never overwrites."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)


def passphrase(confirm: bool) -> bytes:
    env = os.environ.get("OMNIA_ROOT_PASSPHRASE")
    if env is not None:
        return env.encode()
    p = getpass.getpass("Root key passphrase: ")
    if confirm and p != getpass.getpass("Repeat passphrase: "):
        raise ValueError("passphrases differ")
    if confirm and len(p) < 12:
        raise ValueError("use a passphrase of at least 12 characters")
    return p.encode()


def load_root(path: Path):
    _, ser, Ed25519PrivateKey, _ = _crypto()
    key = ser.load_pem_private_key(path.read_bytes(), password=passphrase(False))
    if not isinstance(key, Ed25519PrivateKey):
        raise ValueError("root key is not an Ed25519 key")
    return key


def signing_key_from_env():
    _, _, Ed25519PrivateKey, _ = _crypto()
    seed = os.environ.pop("OMNIA_SIGNING_KEY", "")
    if not seed:
        raise ValueError("OMNIA_SIGNING_KEY is not set")
    return Ed25519PrivateKey.from_private_bytes(unb64(seed.strip()))


# --- certificates and revocations -----------------------------------------------------------

def make_certificate(root, pub_b64: str, key_id: str, role: str, not_before: _dt.datetime,
                     days: int) -> dict:
    if role not in ROLES:
        raise ValueError(f"unknown role {role!r} (known: {', '.join(ROLES)})")
    if not 1 <= days <= MAX_CERT_DAYS:
        raise ValueError(f"validity must be 1..{MAX_CERT_DAYS} days")
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{2,63}", key_id):
        raise ValueError("key id: 3-64 chars of a-z 0-9 . _ -")
    if len(unb64(pub_b64)) != 32:
        raise ValueError("public key must be 32 bytes (base64)")
    cert = {"key_id": key_id, "public_key": pub_b64, "role": role,
            "not_before": ts(not_before), "not_after": ts(not_before + _dt.timedelta(days=days))}
    cert["root_signature"] = b64(root.sign(cert_message(cert)))
    return cert


def check_certificate(cert: dict, root_pub, now: _dt.datetime, revoked: set[str]) -> None:
    InvalidSignature, _, _, _ = _crypto()
    try:
        root_pub.verify(unb64(cert["root_signature"]), cert_message(cert))
    except (InvalidSignature, ValueError, KeyError) as e:
        raise ValueError("certificate not signed by the root key") from e
    if cert["key_id"] in revoked:
        raise ValueError(f"signing key {cert['key_id']} is revoked")
    if not parse_ts(cert["not_before"]) <= now <= parse_ts(cert["not_after"]):
        raise ValueError("signing certificate expired or not yet valid")


def load_revocations(path: Path | None, root_pub) -> tuple[int, set[str]]:
    """Returns (serial, revoked key ids) of a root-signed list; (0, {}) without a file."""
    if path is None or not path.exists():
        return 0, set()
    InvalidSignature, _, _, _ = _crypto()
    doc = json.loads(path.read_bytes())
    body = doc["list"]
    try:
        root_pub.verify(unb64(doc["root_signature"]), revocations_message(body))
    except (InvalidSignature, ValueError, KeyError) as e:
        raise ValueError("revocation list not signed by the root key") from e
    return int(body["serial"]), {r["key_id"] for r in body["revoked"]}


def revoke(root, path: Path, key_id: str, reason: str, now: _dt.datetime,
           new: bool = False) -> dict:
    """Adds key_id to the root-signed list at path. A missing file is an error unless new=True:
    starting over from an outdated copy would drop earlier revocations and reset the serial."""
    if path.exists() == new:
        raise ValueError(f"{path} already exists" if new else
                         f"{path} not found: copy the current list here (or pass --new for the first one)")
    root_pub = root.public_key()
    serial, _ = load_revocations(path, root_pub)
    body = json.loads(path.read_bytes())["list"] if path.exists() else {
        "format": "revocations-v0", "serial": 0, "revoked": []}
    if any(r["key_id"] == key_id for r in body["revoked"]):
        raise ValueError(f"{key_id} is already revoked")
    body["revoked"].append({"key_id": key_id, "reason": reason, "date": ts(now)})
    body["serial"] = serial + 1
    body["issued"] = ts(now)
    return {"list": body, "root_signature": b64(root.sign(revocations_message(body)))}


# --- signatures -----------------------------------------------------------------------------

def sign(data: bytes, key, cert: dict) -> dict:
    """Detached signature envelope. `sha256` locates the signed file on the CDN
    (content address); the signature covers the bytes themselves."""
    if cert.get("public_key") != public_b64(key):
        raise ValueError("signing key does not match the certificate")
    return {"sig_version": SIG_VERSION, "key_id": cert["key_id"],
            "sha256": hashlib.sha256(data).hexdigest(),
            "signature": b64(key.sign(sig_message(cert["role"], data))), "certificate": cert}


def verify(data: bytes, envelope: dict, root_pub, now: _dt.datetime, role: str,
           revoked: set[str] = frozenset()) -> None:
    """What the game does before it trusts a signed file: hash, certificate chain, role,
    validity, revocation, signature."""
    InvalidSignature, _, _, Ed25519PublicKey = _crypto()
    if envelope.get("sig_version") != SIG_VERSION:
        raise ValueError("unknown signature envelope version")
    if envelope.get("sha256") != hashlib.sha256(data).hexdigest():
        raise ValueError("file does not match the signature envelope")
    cert = envelope["certificate"]
    check_certificate(cert, root_pub, now, revoked)
    if cert["role"] != role or envelope.get("key_id") != cert["key_id"]:
        raise ValueError(f"certificate role is {cert['role']!r}, expected {role!r}")
    pub = Ed25519PublicKey.from_public_bytes(unb64(cert["public_key"]))
    try:
        pub.verify(unb64(envelope["signature"]), sig_message(role, data))
    except (InvalidSignature, ValueError) as e:
        raise ValueError("bad signature") from e


# --- release heads --------------------------------------------------------------------------

def make_head(release_index_sha: str, release_index_size: int, release: int, major: int,
              mirrors: list, now: _dt.datetime, days: int) -> dict:
    if not HEX64.match(release_index_sha):
        raise ValueError("release index sha256 must be 64 lowercase hex digits")
    if not 1 <= release <= MAX_RELEASE or major < 0:
        raise ValueError(f"release must be 1..{MAX_RELEASE}, major >= 0")
    if not 1 <= days <= 30:
        raise ValueError("head validity must be 1..30 days")
    for m in mirrors:
        if not isinstance(m, dict) or not str(m.get("url", "")).startswith("https://") \
                or not str(m["url"]).endswith("/"):
            raise ValueError("every mirror needs an https:// url ending in '/'")
    return {"format": "head-v0", "channel": "world", "major": major, "release": release,
            "release_index": {"sha256": release_index_sha, "size": release_index_size},
            "generated": ts(now), "expires": ts(now + _dt.timedelta(days=days)),
            "mirrors": mirrors}


def check_head(head: dict, cert: dict, now: _dt.datetime, seen: tuple[int, str] | None) -> None:
    """Freshness rules of ADR 0016 (on top of `verify`): not expired, generated inside the
    certificate validity and not in the future (bounded no-rollback mark), and never older
    than the newest head the client has seen."""
    generated = parse_ts(head["generated"])
    if not parse_ts(cert["not_before"]) <= generated <= parse_ts(cert["not_after"]) \
            or generated > now + _dt.timedelta(days=1):
        raise ValueError("head generation time is not plausible")
    if parse_ts(head["expires"]) < now:
        raise ValueError("head expired (stale mirror?)")
    if seen is not None and (head["release"], head["generated"]) < seen:
        raise ValueError("head is older than one already seen (rollback)")


def head_floor(candidates: list[tuple[str, bytes, dict, bool]], root_pub, now: _dt.datetime,
               major: int, role: str = "world", revoked: set[str] = frozenset()
               ) -> tuple[dict | None, str | None, list[str]]:
    """The newest validly signed head of channel "world" and this format major among
    candidates (name, head bytes, envelope, trusted).

    Used by the publish/re-sign jobs to find what is live: the last head the workflow signed
    (its own artifact, trusted=True) and the head the bucket's pointer names (trusted=False).
    Every candidate must be signed through the root key by a non-revoked certificate that was
    valid when the head was generated. Only the trusted candidate may carry a certificate that
    has expired since (so an expired head can still be renewed); a bucket candidate needs a
    certificate that is valid now — otherwise a leaked *retired* key could back-date a head
    and get it re-signed with the current key. Taking the newest means a replayed older head
    (planted pointer, stale artifact) can never roll the release back.
    Returns (head, name, problems)."""
    best, best_name, problems = None, None, []
    trusted_release = None
    for _, data, _, trusted in candidates:
        if trusted:
            try:
                trusted_release = int(json.loads(data)["release"])
            except (ValueError, KeyError, TypeError):
                pass
    for name, data, envelope, trusted in candidates:
        try:
            head = json.loads(data)
            if not isinstance(head, dict) or head.get("format") != "head-v0":
                raise ValueError("not a head-v0 document")
            if head.get("channel") != "world" or head.get("major") != major:
                raise ValueError(f"not a world head of format major {major}")
            generated = parse_ts(head["generated"])
            if generated > now + _dt.timedelta(days=1):
                raise ValueError("head generated in the future")
            verify(data, envelope, root_pub, generated, role, revoked)
            if not trusted:
                check_certificate(envelope["certificate"], root_pub, now, revoked)
                release = head.get("release")
                if not isinstance(release, int) or not 1 <= release <= MAX_RELEASE or (
                        trusted_release is not None and release > trusted_release + MAX_RELEASE_JUMP):
                    raise ValueError(f"release {release} out of range (clients refuse it)")
        except (ValueError, KeyError, TypeError, RecursionError) as e:
            problems.append(f"{name}: {e}")
            continue
        if best is None or (head["release"], head["generated"]) > (best["release"], best["generated"]):
            best, best_name = head, name
    return best, best_name, problems


def release_check(release: int, live: int, unsigned: int, pointer: bool, first_release: bool,
                  recover: bool, seen: int, own: int, warnings: list[str] | None = None) -> int:
    """Decides whether `release` may be published (ADR 0016 §4); returns the base it must exceed.

    live: newest valid live release (0 = none); unsigned: last phase-1 release read unverified
    from the bucket (0 = none); pointer: a pointer exists in the bucket; seen: with `recover`,
    the highest release players saw (entered by the maintainer); own: release of the workflow's
    own last head, unverified. `unsigned` only matters for the first signed release: once a
    valid signed head is live it is ignored, and under `recover` (when the bucket is suspect)
    a value above `seen` only produces a warning."""
    warnings = warnings if warnings is not None else []
    if not 1 <= release <= MAX_RELEASE:
        raise ValueError(f"release must be 1..{MAX_RELEASE}")
    if recover:
        if live:
            raise ValueError(f"recover set, but valid release {live} is live")
        if seen < max(own, 1):
            raise ValueError(f"recover needs the highest release players saw (seen_release); it "
                             f"cannot be below {max(own, 1)}")
        if unsigned > seen:
            warnings.append(f"the bucket's unsigned pointer claims release {unsigned} > seen_release "
                            f"{seen}: ignored (unverified)")
        base = seen
    elif live == 0:
        if pointer:
            raise ValueError("a pointer exists but no valid live head: dispatch with recover "
                             "and seen_release (README §5e)")
        if not first_release:
            raise ValueError("nothing is live: dispatch with first_release")
        base = unsigned
    else:
        if first_release:
            raise ValueError(f"first_release set, but release {live} is live")
        base = live
    if release <= base:
        raise ValueError(f"release {release} <= {base}")
    if base and release > base + MAX_RELEASE_JUMP:
        raise ValueError(f"release {release} jumps more than {MAX_RELEASE_JUMP} above {base} "
                         "(clients refuse it)")
    return base


def check_objects(release_index: Path, objects: list[str], content: Path
                  ) -> tuple[list[str], list[str]]:
    """(missing, unchecked): sha256 references the objects list does not cover (GC keeps only
    what it lists), and listed JSON manifests that are not in the local tree to follow.

    Walks the release index and every JSON document it reaches through the local content tree
    (region manifests, pack manifests): each "sha256" value must name a key in `objects` —
    `<sha256>.<ext>`, or a listed local file under sources/ with that hash (attribution.json)."""
    by_sha: dict[str, str] = {}
    for key in objects:
        name = key.rsplit("/", 1)[-1]
        if HEX64.match(name[:64]) and name[64:65] == ".":
            by_sha.setdefault(name[:64], key)
        elif key.startswith("sources/") and (content / key).is_file():
            # Release-keyed files (attribution, release note, OSM input): hash by streaming.
            digest = hashlib.sha256()
            with open(content / key, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    digest.update(chunk)
            by_sha.setdefault(digest.hexdigest(), key)
    missing, unchecked, seen = [], [], set()
    todo = [json.loads(release_index.read_bytes())]
    while todo:
        stack = [todo.pop()]
        while stack:
            node = stack.pop()
            if isinstance(node, dict):
                for k, v in node.items():
                    if k == "sha256" and isinstance(v, str):
                        if v in seen:
                            continue
                        seen.add(v)
                        key = by_sha.get(v)
                        if key is None:
                            missing.append(v)
                        elif key.endswith(".json") and not key.startswith("sources/"):
                            if (content / key).is_file():
                                todo.append(json.loads((content / key).read_bytes()))
                            else:
                                unchecked.append(key)
                    else:
                        stack.append(v)
            elif isinstance(node, list):
                stack.extend(node)
    return sorted(missing), sorted(unchecked)


# --- garbage collection ---------------------------------------------------------------------

def gc_plan(listing: list[dict], heads: dict[str, dict], objects: dict[str, list[str]],
            now: _dt.datetime, retention_days: int, grace_days: int,
            max_fraction: float = 0.5, pinned: set[str] = frozenset()) -> list[str]:
    """Keys under GC_PREFIXES that no retained head references.

    listing: `rclone lsjson -R` entries (Path, ModTime, IsDir). heads: key -> head document.
    Two kinds of heads (ADR 0016 release heads, ADR 0019 index-1 heads) may be mixed:
    - a release head (head-v0) is retained if it is pinned (the head a live pointer names),
      belongs to the newest release of its format major, or its release was superseded — the
      first head of a higher release generated — inside the retention window; it keeps itself,
      its release index and everything in its objects list (`objects[<release index sha>]`,
      from `releases/<major>/<sha>.objects`);
    - an index-1 head (omniabus-world-head) is retained if it is pinned (latest/index-1.json,
      required), or is below the live generation and was live within the retention window (the
      next generation's newest head was generated inside it). Unpinned heads at or above the
      live generation never went live (a failed switch) and are not roots; only the grace
      period protects a publish in progress. A retained head keeps itself and everything it names transitively
      (`objects[<head key>]`, from `omniabus-import world-objects`): keys, and prefixes ending
      in "/" (build sources) that keep everything under them.
    Objects younger than the grace period are kept (an upload in progress has no
    head yet) — the listing must carry upload times (`rclone lsjson --use-server-modtime`),
    and GC must not overlap a publish (same concurrency group): content that is reused by a
    new release keeps its old upload time.
    """
    if not heads:
        raise ValueError("no heads found: refusing to plan (would delete everything)")
    missing = set(pinned) - set(heads)
    if missing:
        raise ValueError(f"pinned head(s) not found: {sorted(missing)}: refusing to plan")
    cutoff = now - _dt.timedelta(days=retention_days)

    def is_world(head: dict) -> bool:
        return head.get("format") == WORLD_HEAD

    # A failed switch leaves a newer index head that no pointer names; counted as the next
    # generation it would age the live one out. Only the pin says which one is live.
    if any(is_world(h) for h in heads.values()) and not any(is_world(heads[k]) for k in pinned):
        raise ValueError("index-1 heads exist but none is pinned: pin the head latest/index-1.json names "
                         "(--pin heads/1/<sha>.json); refusing to plan")

    # Index heads above the pinned (live) generation never went live (a failed switch). A head
    # below it was replaced when the next generation went live; an orphan of that generation was
    # staged before the publish that succeeded (check-live forbids staging on a stale pointer),
    # so the next generation's newest head marks the switch.
    live_gen: dict[int, int] = {}
    for k in pinned:  # several pins of one major (e.g. a pointer read twice): the highest is live
        if is_world(heads[k]):
            live_gen[heads[k]["major"]] = max(live_gen.get(heads[k]["major"], 0), heads[k]["generation"])

    def superseded_at(head: dict) -> _dt.datetime | None:
        if is_world(head):
            top = live_gen.get(head["major"])
            nxt = [h for h in heads.values() if is_world(h) and h["major"] == head["major"]
                   and head["generation"] < h["generation"] and (top is None or h["generation"] <= top)]
            if not nxt:
                return None
            gen = min(h["generation"] for h in nxt)
            return max(parse_ts(h["generated"]) for h in nxt if h["generation"] == gen)
        else:
            later = [parse_ts(h["generated"]) for h in heads.values()
                     if not is_world(h) and h["major"] == head["major"] and h["release"] > head["release"]]
        return min(later) if later else None

    keep: set[str] = set()
    keep_prefixes: list[str] = []
    for key, head in heads.items():
        until = superseded_at(head)
        if key not in pinned and until is not None and until < cutoff:
            continue
        if is_world(head) and key not in pinned and head["generation"] >= live_gen.get(head["major"], 1 << 62):
            continue  # never went live (failed switch); the grace period protects a publish in progress
        keep.add(key)
        if is_world(head):
            if key not in objects:
                raise ValueError(f"objects list of index head {key} is missing: refusing to plan")
            for k in objects[key]:
                (keep_prefixes.append(k) if k.endswith("/") else keep.add(k))
            continue
        sha = head["release_index"]["sha256"]
        if sha not in objects:
            raise ValueError(f"objects list of release index {sha} is missing: refusing to plan")
        keep.add(f"releases/{head['major']}/{sha}.json")
        keep.add(f"releases/{head['major']}/{sha}.objects")
        keep.update(objects[sha])
    prefixes = tuple(keep_prefixes)
    grace = now - _dt.timedelta(days=grace_days)
    managed, delete = 0, []
    for entry in listing:
        path = entry["Path"]
        if entry.get("IsDir") or not path.startswith(GC_PREFIXES):
            continue
        managed += 1
        if path in keep or (prefixes and path.startswith(prefixes)):
            continue
        mtime = _dt.datetime.fromisoformat(entry["ModTime"].replace("Z", "+00:00"))
        if mtime > grace:
            continue
        delete.append(path)
    if managed and len(delete) > max_fraction * managed:
        raise ValueError(f"plan deletes {len(delete)} of {managed} objects (> {max_fraction:.0%}): "
                         "refusing; check the inputs or raise --max-fraction")
    return sorted(delete)


# --- command line ---------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="omnia_cdn", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("root-init")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("root-pub")
    p.add_argument("--root", type=Path, required=True)
    p = sub.add_parser("keygen")
    p.add_argument("--seed-out", type=Path, required=True)
    p = sub.add_parser("certify")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--pub", required=True, help="signing public key, base64")
    p.add_argument("--role", required=True, choices=ROLES)
    p.add_argument("--key-id", required=True)
    p.add_argument("--days", type=int, default=90)
    p.add_argument("--not-before", help="UTC start (YYYY-MM-DDTHH:MM:SSZ), default now")
    p.add_argument("--out", type=Path)
    p = sub.add_parser("revoke")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--list", type=Path, required=True)
    p.add_argument("--key-id", required=True)
    p.add_argument("--reason", required=True)
    p.add_argument("--new", action="store_true", help="start the first list")
    p = sub.add_parser("head")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--release-index", type=Path)
    src.add_argument("--from-head", type=Path, help="re-sign: keep release and release index")
    p.add_argument("--release", type=int)
    p.add_argument("--major", type=int, default=1)
    p.add_argument("--mirrors", type=Path, required=True)
    p.add_argument("--days", type=int, default=7)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("sign")
    p.add_argument("file", type=Path)
    p.add_argument("--cert", type=Path, required=True)
    p = sub.add_parser("verify")
    p.add_argument("file", type=Path)
    p.add_argument("--root-key", required=True)
    p.add_argument("--role", default="world", choices=ROLES)
    p.add_argument("--revocations", type=Path)
    p.add_argument("--now")
    p = sub.add_parser("head-floor")
    p.add_argument("--trusted", type=Path, help="the workflow's own last head (FILE.sig next to it)")
    p.add_argument("--live", type=Path, help="the head the bucket's pointer names (FILE.sig next to it)")
    p.add_argument("--major", type=int, default=1)
    p.add_argument("--root-key", required=True)
    p.add_argument("--role", default="world", choices=ROLES)
    p.add_argument("--revocations", type=Path)
    p.add_argument("--now")
    p = sub.add_parser("release-check")
    p.add_argument("--release", type=int, required=True)
    p.add_argument("--live", type=int, default=0)
    p.add_argument("--unsigned", type=int, default=0)
    p.add_argument("--pointer", action="store_true")
    p.add_argument("--first-release", action="store_true")
    p.add_argument("--recover", action="store_true")
    p.add_argument("--seen", type=int, default=0)
    p.add_argument("--own", type=int, default=0)
    p = sub.add_parser("check-objects")
    p.add_argument("--release-index", type=Path, required=True)
    p.add_argument("--objects", type=Path, required=True, help="the release's .objects list")
    p.add_argument("--content", type=Path, required=True, help="local content tree (bucket layout)")
    p = sub.add_parser("revocations-check")
    p.add_argument("--list", type=Path, required=True, help="committed keys/revocations.json")
    p.add_argument("--published", type=Path, help="the list currently on the CDN, if any")
    p.add_argument("--root-key", required=True)
    p = sub.add_parser("cert-status")
    p.add_argument("--cert", type=Path, required=True)
    p.add_argument("--warn-days", type=int, default=21)
    p = sub.add_parser("gc-plan")
    p.add_argument("--listing", type=Path, required=True, help="rclone lsjson -R output")
    p.add_argument("--heads", type=Path, required=True, help="dir with heads/<major>/*.json")
    p.add_argument("--objects", type=Path, required=True, help="dir with releases/<major>/*.objects")
    p.add_argument("--world-objects", type=Path,
                   help="dir with <head sha>.objects per index-1 head (omniabus-import world-objects)")
    p.add_argument("--retention-days", type=int, default=90)
    p.add_argument("--grace-days", type=int, default=7)
    p.add_argument("--max-fraction", type=float, default=0.5)
    p.add_argument("--pin", action="append", default=[],
                   help="head key a live pointer names (heads/<major>/<sha>.json); always kept")
    p.add_argument("--now")
    a = ap.parse_args(argv)
    try:
        return _run(a)
    except (ValueError, KeyError, TypeError, OSError, RecursionError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


def _run(a) -> int:
    now = parse_ts(a.now) if getattr(a, "now", None) else utcnow()
    if a.cmd == "root-init":
        _, ser, Ed25519PrivateKey, _ = _crypto()
        key = Ed25519PrivateKey.generate()
        pem = key.private_bytes(ser.Encoding.PEM, ser.PrivateFormat.PKCS8,
                                ser.BestAvailableEncryption(passphrase(True)))
        write_secret(a.out, pem)
        print(public_b64(key))
    elif a.cmd == "root-pub":
        print(public_b64(load_root(a.root)))
    elif a.cmd == "keygen":
        _, ser, Ed25519PrivateKey, _ = _crypto()
        key = Ed25519PrivateKey.generate()
        seed = key.private_bytes(ser.Encoding.Raw, ser.PrivateFormat.Raw, ser.NoEncryption())
        write_secret(a.seed_out, b64(seed).encode())
        print(public_b64(key))
    elif a.cmd == "certify":
        start = parse_ts(a.not_before) if a.not_before else now
        cert = make_certificate(load_root(a.root), a.pub, a.key_id, a.role, start, a.days)
        text = json.dumps(cert, indent=2, sort_keys=True) + "\n"
        if a.out:
            a.out.write_text(text, "utf-8")
        else:
            sys.stdout.write(text)
    elif a.cmd == "revoke":
        doc = revoke(load_root(a.root), a.list, a.key_id, a.reason, now, a.new)
        a.list.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", "utf-8")
        print(f"{a.list}: serial {doc['list']['serial']}")
    elif a.cmd == "head":
        mirrors = json.loads(a.mirrors.read_text("utf-8"))["mirrors"]
        if a.from_head:
            old = json.loads(a.from_head.read_bytes())
            head = make_head(old["release_index"]["sha256"], old["release_index"]["size"],
                             old["release"], old["major"], mirrors, now, a.days)
        else:
            if a.release is None:
                raise ValueError("--release is required with --release-index")
            data = a.release_index.read_bytes()
            index = json.loads(data)
            if not isinstance(index, dict) or index.get("format") != "release-v0" \
                    or index.get("release") != a.release or index.get("major") != a.major:
                raise ValueError(f"release index is not release-v0 with release {a.release} and "
                                 f"major {a.major} (dispatch typo?)")
            head = make_head(hashlib.sha256(data).hexdigest(), len(data), a.release, a.major,
                             mirrors, now, a.days)
        a.out.write_bytes(canonical(head))
        print(a.out)
    elif a.cmd == "sign":
        cert = json.loads(a.cert.read_text("utf-8"))
        envelope = sign(a.file.read_bytes(), signing_key_from_env(), cert)
        out = a.file.with_name(a.file.name + ".sig")
        out.write_bytes(canonical(envelope))
        print(out)
    elif a.cmd == "verify":
        _, _, _, Ed25519PublicKey = _crypto()
        root_pub = Ed25519PublicKey.from_public_bytes(unb64(a.root_key))
        _, revoked = load_revocations(a.revocations, root_pub)
        data = a.file.read_bytes()
        envelope = json.loads(a.file.with_name(a.file.name + ".sig").read_bytes())
        verify(data, envelope, root_pub, now, a.role, revoked)
        doc = json.loads(data)
        if isinstance(doc, dict) and doc.get("format") == "head-v0":
            check_head(doc, envelope["certificate"], now, None)
        print("signature ok")
    elif a.cmd == "head-floor":
        _, _, _, Ed25519PublicKey = _crypto()
        root_pub = Ed25519PublicKey.from_public_bytes(unb64(a.root_key))
        _, revoked = load_revocations(a.revocations, root_pub)
        candidates = []
        for f, trusted in ((a.trusted, True), (a.live, False)):
            if f is None:
                continue
            sig = f.with_name(f.name + ".sig")
            if f.exists() and sig.exists():
                try:
                    candidates.append((str(f), f.read_bytes(), json.loads(sig.read_bytes()), trusted))
                except (ValueError, RecursionError) as e:  # JSONDecodeError is a ValueError
                    print(f"::warning::{f}: unreadable signature: {e}", file=sys.stderr)
        head, name, problems = head_floor(candidates, root_pub, now, a.major, a.role, revoked)
        for problem in problems:
            print(f"::warning::ignored {problem}", file=sys.stderr)
        print(json.dumps({"file": name, "release": head["release"] if head else 0,
                          "generated": head["generated"] if head else None}))
    elif a.cmd == "release-check":
        warnings: list[str] = []
        base = release_check(a.release, a.live, a.unsigned, a.pointer, a.first_release, a.recover,
                             a.seen, a.own, warnings)
        for w in warnings:
            print(f"::warning::{w}", file=sys.stderr)
        print(f"release {a.release} ok (above {base})")
    elif a.cmd == "check-objects":
        missing, unchecked = check_objects(a.release_index, a.objects.read_text("utf-8").split(),
                                           a.content)
        for key in unchecked:
            print(f"::warning::{key} is not in the local tree: its references were not checked",
                  file=sys.stderr)
        if missing:
            raise ValueError(f"{len(missing)} referenced object(s) not in the objects list "
                             f"(GC would delete them): {', '.join(missing[:5])}")
        print("objects list covers every reference")
    elif a.cmd == "revocations-check":
        _, _, _, Ed25519PublicKey = _crypto()
        root_pub = Ed25519PublicKey.from_public_bytes(unb64(a.root_key))
        serial, revoked = load_revocations(a.list, root_pub)
        if a.published and a.published.exists():
            try:
                old_serial, old_revoked = load_revocations(a.published, root_pub)
            except (ValueError, KeyError, TypeError, RecursionError) as e:
                # Forged or corrupt: replace it with the verified committed list, but report.
                print(f"::error::published revocation list is invalid ({e}): replacing it", file=sys.stderr)
                print(f"revocation list ok: serial {serial}, {len(revoked)} revoked")
                return 3
            if serial < old_serial or not old_revoked <= revoked:
                raise ValueError(f"committed list (serial {serial}) is older than the published one "
                                 f"(serial {old_serial}) or drops revoked keys: refusing")
        print(f"revocation list ok: serial {serial}, {len(revoked)} revoked")
    elif a.cmd == "cert-status":
        cert = json.loads(a.cert.read_text("utf-8"))
        left = parse_ts(cert["not_after"]) - now
        print(f"{cert['key_id']} ({cert['role']}): valid until {cert['not_after']} ({left.days} days)")
        if left < _dt.timedelta(days=a.warn_days):
            print("::warning::signing certificate expires soon: certify a new signing key (tools/cdn/README.md)")
            return 1
    elif a.cmd == "gc-plan":
        listing = json.loads(a.listing.read_text("utf-8"))
        heads = {f"heads/{p.relative_to(a.heads).as_posix()}": json.loads(p.read_bytes())
                 for p in sorted(a.heads.rglob("*.json"))}
        objects = {p.stem: p.read_text("utf-8").split()
                   for p in sorted(a.objects.rglob("*.objects"))}
        for key, head in heads.items():
            if head.get("format") == WORLD_HEAD and a.world_objects is not None:
                f = a.world_objects / f"{key.rsplit('/', 1)[1][:-len('.json')]}.objects"
                if f.is_file():
                    objects[key] = f.read_text("utf-8").split()
        for key in gc_plan(listing, heads, objects, now, a.retention_days, a.grace_days,
                           a.max_fraction, set(a.pin)):
            print(key)
    return 0


if __name__ == "__main__":
    sys.exit(main())
