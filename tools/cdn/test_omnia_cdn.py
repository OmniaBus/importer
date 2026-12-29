"""Unit tests for omnia_cdn.py (stdlib unittest, no network).

Run: python3 -m unittest discover -s tools/cdn -p 'test_*.py'
Key and signature tests need the `cryptography` package and are skipped without it.
"""

import datetime as dt
import hashlib
import io
import json
import os
import stat
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import omnia_cdn as oc

try:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
except ImportError:  # pragma: no cover
    Ed25519PrivateKey = None

NOW = dt.datetime(2026, 12, 3, 12, 0, 0, tzinfo=dt.timezone.utc)
SHA = "a" * 64


def run_cli(*args) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = oc.main([str(a) for a in args])
    return rc, out.getvalue(), err.getvalue()


@unittest.skipIf(Ed25519PrivateKey is None, "cryptography not installed")
class SignatureTests(unittest.TestCase):
    def setUp(self):
        self.root = Ed25519PrivateKey.generate()
        self.key = Ed25519PrivateKey.generate()
        self.cert = oc.make_certificate(self.root, oc.public_b64(self.key), "world-2026-12",
                                        "world", NOW - dt.timedelta(days=1), 90)
        self.data = b'{"format":"head-v0"}'

    def test_sign_verify_round_trip(self):
        env = oc.sign(self.data, self.key, self.cert)
        self.assertEqual(env["sha256"], hashlib.sha256(self.data).hexdigest())
        oc.verify(self.data, env, self.root.public_key(), NOW, "world")

    def test_compatible_with_mod_index_message_format(self):
        # ADR 0015's sign_index.py signs b"omniabus-sig-v0\0" + role + b"\0" + data.
        env = oc.sign(self.data, self.key, self.cert)
        self.key.public_key().verify(oc.unb64(env["signature"]),
                                     b"omniabus-sig-v0\x00world\x00" + self.data)

    def test_tampered_data_rejected(self):
        env = oc.sign(self.data, self.key, self.cert)
        with self.assertRaisesRegex(ValueError, "does not match"):
            oc.verify(self.data + b" ", env, self.root.public_key(), NOW, "world")
        env["sha256"] = hashlib.sha256(self.data + b" ").hexdigest()
        with self.assertRaisesRegex(ValueError, "bad signature"):
            oc.verify(self.data + b" ", env, self.root.public_key(), NOW, "world")

    def test_wrong_role_rejected(self):
        env = oc.sign(self.data, self.key, self.cert)
        with self.assertRaisesRegex(ValueError, "role"):
            oc.verify(self.data, env, self.root.public_key(), NOW, "mod-index")

    def test_foreign_root_rejected(self):
        env = oc.sign(self.data, self.key, self.cert)
        other = Ed25519PrivateKey.generate()
        with self.assertRaisesRegex(ValueError, "root key"):
            oc.verify(self.data, env, other.public_key(), NOW, "world")

    def test_edited_certificate_rejected(self):
        env = oc.sign(self.data, self.key, self.cert)
        env["certificate"] = dict(self.cert, not_after="2099-01-01T00:00:00Z")
        with self.assertRaisesRegex(ValueError, "root key"):
            oc.verify(self.data, env, self.root.public_key(), NOW, "world")

    def test_expired_and_revoked_rejected(self):
        env = oc.sign(self.data, self.key, self.cert)
        with self.assertRaisesRegex(ValueError, "expired"):
            oc.verify(self.data, env, self.root.public_key(), NOW + dt.timedelta(days=100), "world")
        with self.assertRaisesRegex(ValueError, "revoked"):
            oc.verify(self.data, env, self.root.public_key(), NOW, "world", {"world-2026-12"})

    def test_key_must_match_certificate(self):
        with self.assertRaisesRegex(ValueError, "does not match"):
            oc.sign(self.data, Ed25519PrivateKey.generate(), self.cert)

    def test_certificate_limits(self):
        pub = oc.public_b64(self.key)
        for kwargs, msg in (({"days": 400}, "validity"), ({"role": "tiles"}, "role"),
                            ({"key_id": "A B"}, "key id")):
            args = dict(pub_b64=pub, key_id="k-1", role="world", not_before=NOW, days=90)
            args.update(kwargs)
            with self.assertRaisesRegex(ValueError, msg):
                oc.make_certificate(self.root, **args)

    def test_revocation_list(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "revocations.json"
            with self.assertRaisesRegex(ValueError, "not found"):
                oc.revoke(self.root, path, "world-2026-12", "leaked", NOW)
            doc = oc.revoke(self.root, path, "world-2026-12", "leaked", NOW, new=True)
            path.write_text(json.dumps(doc))
            serial, revoked = oc.load_revocations(path, self.root.public_key())
            self.assertEqual((serial, revoked), (1, {"world-2026-12"}))
            doc = oc.revoke(self.root, path, "world-2027-03", "test", NOW)
            path.write_text(json.dumps(doc))
            self.assertEqual(oc.load_revocations(path, self.root.public_key())[0], 2)
            with self.assertRaisesRegex(ValueError, "already"):
                oc.revoke(self.root, path, "world-2026-12", "again", NOW)
            with self.assertRaisesRegex(ValueError, "already exists"):
                oc.revoke(self.root, path, "world-2027-06", "new list", NOW, new=True)
            doc["list"]["revoked"].pop()
            path.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError, "not signed"):
                oc.load_revocations(path, self.root.public_key())


@unittest.skipIf(Ed25519PrivateKey is None, "cryptography not installed")
class HeadFloorTests(unittest.TestCase):
    def setUp(self):
        self.root = Ed25519PrivateKey.generate()
        self.key = Ed25519PrivateKey.generate()
        self.cert = oc.make_certificate(self.root, oc.public_b64(self.key), "world-a", "world",
                                        NOW - dt.timedelta(days=60), 90)

    def signed(self, release, generated, key=None, cert=None, major=1):
        head = oc.make_head(SHA, 10, release, major, [], generated, 7)
        data = oc.canonical(head)
        return data, oc.sign(data, key or self.key, cert or self.cert)

    def floor(self, candidates, **kwargs):
        return oc.head_floor(candidates, self.root.public_key(), NOW, 1, **kwargs)

    def test_newest_valid_head_wins(self):
        old = self.signed(3, NOW - dt.timedelta(days=20))
        new = self.signed(4, NOW - dt.timedelta(days=1))
        head, name, problems = self.floor([("live", *old, False), ("artifact", *new, True)])
        self.assertEqual((head["release"], name, problems), (4, "artifact", []))

    def test_expired_head_still_counts(self):
        # The re-sign job must be able to renew a head whose 7-day expiry has passed.
        expired = self.signed(5, NOW - dt.timedelta(days=20))
        self.assertEqual(self.floor([("a", *expired, False)])[0]["release"], 5)

    def test_retired_key_counts_only_for_the_trusted_artifact(self):
        # A rotated-out key's certificate has expired. Its old heads stay renewable from the
        # workflow's own artifact, but a bucket head signed with it (possibly back-dated with
        # a leaked retired key) must not be laundered into a fresh signature.
        retired = oc.make_certificate(self.root, oc.public_b64(self.key), "world-old", "world",
                                      NOW - dt.timedelta(days=200), 90)
        planted = self.signed(999, NOW - dt.timedelta(days=150), cert=retired)
        current = self.signed(4, NOW - dt.timedelta(days=1))
        head, name, problems = self.floor([("artifact", *current, True), ("live", *planted, False)])
        self.assertEqual((head["release"], name), (4, "artifact"))
        self.assertIn("expired", problems[0])
        head, _, _ = self.floor([("artifact", *planted, True)])
        self.assertEqual(head["release"], 999)

    def test_bucket_head_out_of_range_ignored(self):
        own = self.signed(10, NOW - dt.timedelta(days=1))
        planted = self.signed(1_999_999_999, NOW - dt.timedelta(hours=1))
        next_one = self.signed(11, NOW - dt.timedelta(hours=1))  # lost artifact upload: +1 is fine
        head, name, problems = self.floor([("artifact", *own, True), ("live", *planted, False)])
        self.assertEqual((head["release"], name), (10, "artifact"))
        self.assertIn("out of range", problems[0])
        head, name, _ = self.floor([("artifact", *own, True), ("live", *next_one, False)])
        self.assertEqual((head["release"], name), (11, "live"))

    def test_deeply_nested_bucket_json_ignored(self):
        own = self.signed(10, NOW - dt.timedelta(days=1))
        deep = b"[" * 100000 + b"]" * 100000
        head, name, problems = self.floor([("artifact", *own, True), ("live", deep, {}, False)])
        self.assertEqual((head["release"], name, len(problems)), (10, "artifact", 1))

    def test_other_major_or_channel_ignored(self):
        other = self.signed(50, NOW - dt.timedelta(days=1), major=2)
        head, _, problems = self.floor([("live", *other, False)])
        self.assertIsNone(head)
        self.assertIn("major", problems[0])

    def test_forged_revoked_and_future_heads_ignored(self):
        good = self.signed(2, NOW - dt.timedelta(days=1))
        rogue = Ed25519PrivateKey.generate()
        rogue_cert = oc.make_certificate(rogue, oc.public_b64(rogue), "world-a", "world",
                                         NOW - dt.timedelta(days=60), 90)
        forged = self.signed(999, NOW, rogue, rogue_cert)
        future = self.signed(998, NOW + dt.timedelta(days=3))
        tampered_data, tampered_env = self.signed(997, NOW)
        tampered_data = tampered_data.replace(b'"release":997', b'"release":996')
        head, name, problems = self.floor(
            [("good", *good, True), ("forged", *forged, False), ("future", *future, False),
             ("tampered", tampered_data, tampered_env, False)])
        self.assertEqual((head["release"], name, len(problems)), (2, "good", 3))
        head, _, problems = self.floor([("good", *good, True)], revoked={"world-a"})
        self.assertIsNone(head)
        self.assertIn("revoked", problems[0])

    def test_generated_outside_certificate_validity_ignored(self):
        # A head counts only if its certificate was valid when the head was generated.
        late = self.signed(9, NOW + dt.timedelta(hours=1))
        short = oc.make_certificate(self.root, oc.public_b64(self.key), "world-b", "world",
                                    NOW - dt.timedelta(days=10), 5)
        data, env = self.signed(9, NOW - dt.timedelta(days=1), cert=short)
        head, _, problems = self.floor([("late-cert", data, env, True)])
        self.assertIsNone(head)
        self.assertIn("expired", problems[0])
        self.assertIsNotNone(self.floor([("ok", *late, True)])[0])

    def test_cli(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for name, (data, env) in (("a.json", self.signed(3, NOW - dt.timedelta(days=2))),
                                      ("b.json", self.signed(4, NOW - dt.timedelta(days=1)))):
                (d / name).write_bytes(data)
                (d / (name + ".sig")).write_bytes(oc.canonical(env))
            root = oc.public_b64(self.root)
            rc, out, err = run_cli("head-floor", "--trusted", d / "a.json", "--live", d / "b.json",
                                   "--root-key", root, "--now", oc.ts(NOW))
            self.assertEqual(rc, 0, err)
            self.assertEqual(json.loads(out)["file"], str(d / "b.json"))
            rc, out, _ = run_cli("head-floor", "--trusted", d / "missing.json", "--root-key", root)
            self.assertEqual(json.loads(out), {"file": None, "release": 0, "generated": None})
            doc = oc.revoke(self.root, d / "rev.json", "world-a", "leaked", NOW, new=True)
            (d / "rev.json").write_text(json.dumps(doc))
            rc, out, err = run_cli("head-floor", "--trusted", d / "a.json", "--live", d / "b.json",
                                   "--root-key", root, "--revocations", d / "rev.json", "--now", oc.ts(NOW))
            self.assertEqual((rc, json.loads(out)["release"]), (0, 0), err)
            self.assertIn("revoked", err)

    def test_revocations_check(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            root = oc.public_b64(self.root)
            one = oc.revoke(self.root, d / "l.json", "k-1", "x", NOW, new=True)
            (d / "one.json").write_text(json.dumps(one))
            (d / "l.json").write_text(json.dumps(one))
            two = oc.revoke(self.root, d / "l.json", "k-2", "y", NOW)
            (d / "two.json").write_text(json.dumps(two))
            rc, _, err = run_cli("revocations-check", "--list", d / "two.json", "--published",
                                 d / "one.json", "--root-key", root)
            self.assertEqual(rc, 0, err)
            rc, _, err = run_cli("revocations-check", "--list", d / "one.json", "--published",
                                 d / "two.json", "--root-key", root)
            self.assertEqual(rc, 1, "a stale commit must not un-revoke keys")
            (d / "forged.json").write_text('{"list": {"serial": 99, "revoked": []}, "root_signature": "AA=="}')
            rc, out, err = run_cli("revocations-check", "--list", d / "two.json", "--published",
                                   d / "forged.json", "--root-key", root)
            self.assertEqual(rc, 3, "an invalid published list is replaced, but reported")
            self.assertIn("replacing", err)
            (d / "deep.json").write_text("[" * 100000 + "]" * 100000)
            rc, _, err = run_cli("revocations-check", "--list", d / "two.json", "--published",
                                 d / "deep.json", "--root-key", root)
            self.assertEqual(rc, 3, "deeply nested JSON from the bucket must not crash the check")
            other = oc.public_b64(Ed25519PrivateKey.generate())
            rc, _, err = run_cli("revocations-check", "--list", d / "two.json", "--root-key", other)
            self.assertEqual(rc, 1)
            self.assertIn("not signed", err)


@unittest.skipIf(Ed25519PrivateKey is None, "cryptography not installed")
class CliTests(unittest.TestCase):
    def test_offline_and_ci_flow(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            os.environ["OMNIA_ROOT_PASSPHRASE"] = "correct horse battery"
            try:
                rc, root_pub, _ = run_cli("root-init", "--out", d / "root.pem")
                self.assertEqual(rc, 0)
                self.assertEqual(stat.S_IMODE((d / "root.pem").stat().st_mode), 0o600)
                self.assertIn(b"ENCRYPTED", (d / "root.pem").read_bytes())
                rc, _, err = run_cli("root-init", "--out", d / "root.pem")
                self.assertEqual(rc, 1, "must never overwrite a root key")
                rc, pub, _ = run_cli("keygen", "--seed-out", d / "seed")
                self.assertEqual(stat.S_IMODE((d / "seed").stat().st_mode), 0o600)
                rc, _, _ = run_cli("certify", "--root", d / "root.pem", "--pub", pub.strip(),
                                   "--role", "world", "--key-id", "world-test",
                                   "--out", d / "cert.json")
                self.assertEqual(rc, 0)
                os.environ["OMNIA_ROOT_PASSPHRASE"] = "wrong passphrase"
                rc, _, err = run_cli("root-pub", "--root", d / "root.pem")
                self.assertEqual(rc, 1)
            finally:
                del os.environ["OMNIA_ROOT_PASSPHRASE"]
            (d / "index.json").write_bytes(b'{"format":"release-v0","major":1,"release":3}')
            (d / "mirrors.json").write_text('{"mirrors": [{"url": "https://m.example/omniabus/"}]}')
            rc, _, err = run_cli("head", "--release-index", d / "index.json", "--release", 30,
                                 "--mirrors", d / "mirrors.json", "--out", d / "typo.json")
            self.assertEqual(rc, 1, "release number must match the release index")
            self.assertIn("dispatch typo", err)
            rc, _, err = run_cli("head", "--release-index", d / "index.json", "--release", 3,
                                 "--major", 2, "--mirrors", d / "mirrors.json", "--out", d / "typo.json")
            self.assertEqual(rc, 1, "format major must match the release index")
            rc, _, err = run_cli("head", "--release-index", d / "index.json", "--release", 3,
                                 "--mirrors", d / "mirrors.json", "--out", d / "head.json")
            self.assertEqual(rc, 0, err)
            os.environ["OMNIA_SIGNING_KEY"] = (d / "seed").read_text()
            rc, _, err = run_cli("sign", d / "head.json", "--cert", d / "cert.json")
            self.assertEqual(rc, 0, err)
            self.assertNotIn("OMNIA_SIGNING_KEY", os.environ, "seed must be dropped after use")
            rc, out, err = run_cli("verify", d / "head.json", "--root-key", root_pub.strip())
            self.assertEqual((rc, out.strip()), (0, "signature ok"), err)
            rc, _, _ = run_cli("verify", d / "head.json", "--root-key", root_pub.strip(),
                               "--role", "mod-index")
            self.assertEqual(rc, 1)
            later = oc.ts(oc.utcnow() + dt.timedelta(days=10))
            rc, _, err = run_cli("verify", d / "head.json", "--root-key", root_pub.strip(), "--now", later)
            self.assertEqual(rc, 1, "an expired head must fail")
            self.assertIn("expired", err)
            rc, out, _ = run_cli("cert-status", "--cert", d / "cert.json", "--warn-days", 21)
            self.assertEqual(rc, 0, out)
            rc, out, _ = run_cli("cert-status", "--cert", d / "cert.json", "--warn-days", 100)
            self.assertEqual(rc, 1)
            # Daily re-sign keeps release and index, refreshes the times.
            rc, _, err = run_cli("head", "--from-head", d / "head.json", "--mirrors",
                                 d / "mirrors.json", "--out", d / "head2.json")
            self.assertEqual(rc, 0, err)
            h1, h2 = (json.loads((d / n).read_bytes()) for n in ("head.json", "head2.json"))
            self.assertEqual((h1["release"], h1["release_index"]), (h2["release"], h2["release_index"]))


class HeadTests(unittest.TestCase):
    CERT = {"not_before": "2026-12-01T00:00:00Z", "not_after": "2027-03-01T00:00:00Z"}

    def head(self, release=5, now=NOW, days=7):
        return oc.make_head(SHA, 100, release, 1, [], now, days)

    def test_fresh_head_accepted(self):
        oc.check_head(self.head(), self.CERT, NOW, None)
        oc.check_head(self.head(), self.CERT, NOW, (5, oc.ts(NOW)))

    def test_expired_head_rejected(self):
        with self.assertRaisesRegex(ValueError, "expired"):
            oc.check_head(self.head(), self.CERT, NOW + dt.timedelta(days=8), None)

    def test_rollback_rejected(self):
        with self.assertRaisesRegex(ValueError, "rollback"):
            oc.check_head(self.head(release=4), self.CERT, NOW, (5, oc.ts(NOW - dt.timedelta(days=3))))
        with self.assertRaisesRegex(ValueError, "rollback"):  # same release, older re-sign
            oc.check_head(self.head(), self.CERT, NOW, (5, oc.ts(NOW + dt.timedelta(hours=1))))

    def test_future_generation_rejected(self):
        future = self.head(now=NOW + dt.timedelta(days=2))
        with self.assertRaisesRegex(ValueError, "plausible"):
            oc.check_head(future, self.CERT, NOW, None)
        outside = self.head(now=dt.datetime(2026, 11, 1, tzinfo=dt.timezone.utc), days=30)
        with self.assertRaisesRegex(ValueError, "plausible"):
            oc.check_head(outside, self.CERT, NOW, None)

    def test_head_input_checks(self):
        with self.assertRaisesRegex(ValueError, "sha256"):
            oc.make_head("A" * 64, 1, 1, 1, [], NOW, 7)
        with self.assertRaisesRegex(ValueError, "mirror"):
            oc.make_head(SHA, 1, 1, 1, [{"url": "http://insecure.example/"}], NOW, 7)
        with self.assertRaisesRegex(ValueError, "validity"):
            oc.make_head(SHA, 1, 1, 1, [], NOW, 90)
        with self.assertRaisesRegex(ValueError, "release must be"):
            oc.make_head(SHA, 1, 2_000_000_001, 1, [], NOW, 7)


class CheckObjectsTests(unittest.TestCase):
    def test_references_must_be_listed(self):
        a, b = "a" * 64, "b" * 64
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            manifest = d / "manifests" / "1" / "8" / "1" / "1" / f"{a}.json"
            manifest.parent.mkdir(parents=True)
            manifest.write_text(json.dumps({"14/1/1": {"parts": {"terrain": {"sha256": b}}}}))
            # The attribution lives under sources/ (keyed by release, not by hash).
            attribution = d / "sources" / "world" / "1" / "3" / "attribution.json"
            attribution.parent.mkdir(parents=True)
            attribution.write_text('{"osm": "© OpenStreetMap contributors"}')
            c = hashlib.sha256(attribution.read_bytes()).hexdigest()
            index = d / "release.json"
            index.write_text(json.dumps({"format": "release-v0", "regions": {"8/1/1": {"sha256": a}},
                                         "packs": {"p": {"1.0.0": {"sha256": "d" * 64}}},
                                         "attribution": {"sha256": c}}))
            listed = [f"manifests/1/8/1/1/{a}.json", f"tiles/1/14/1/1/{b}.terrain.zst",
                      "sources/world/1/3/attribution.json", f"packs/{'d' * 64}.pack.json"]
            # Only sources/ may be matched by content: a stray non-addressed key elsewhere is not.
            stray = d / "latest" / "x.json"
            stray.parent.mkdir()
            stray.write_bytes(attribution.read_bytes())
            self.assertEqual(oc.check_objects(index, listed[:2] + ["latest/x.json"] + listed[3:], d)[0], [c])
            # The pack manifest was uploaded by another job: listed, but not here to follow.
            self.assertEqual(oc.check_objects(index, listed, d), ([], [f"packs/{'d' * 64}.pack.json"]))
            self.assertEqual(oc.check_objects(index, [k for k in listed if "tiles" not in k], d)[0], [b])
            (d / "obj").write_text("\n".join(listed[1:]))
            rc, _, err = run_cli("check-objects", "--release-index", index, "--objects", d / "obj",
                                 "--content", d)
            self.assertEqual(rc, 1)
            self.assertIn("GC would delete", err)


class ReleaseCheckTests(unittest.TestCase):
    def check(self, release, **kw):
        args = dict(live=0, unsigned=0, pointer=False, first_release=False, recover=False, seen=0, own=0)
        args.update(kw)
        return oc.release_check(release, **args)

    def test_normal_publish(self):
        self.assertEqual(self.check(11, live=10, pointer=True), 10)
        for release in (10, 111, 0, 2_000_000_001):
            with self.assertRaises(ValueError):
                self.check(release, live=10, pointer=True)
        with self.assertRaisesRegex(ValueError, "first_release set"):
            self.check(11, live=10, pointer=True, first_release=True)

    def test_first_release(self):
        self.assertEqual(self.check(1, first_release=True), 0)
        with self.assertRaisesRegex(ValueError, "first_release"):
            self.check(1)
        with self.assertRaisesRegex(ValueError, "recover"):
            self.check(1, pointer=True, first_release=True)
        # First signed release after phase 1: above the last unsigned one.
        with self.assertRaises(ValueError):
            self.check(5, unsigned=7, first_release=True)
        self.assertEqual(self.check(8, unsigned=7, first_release=True), 7)

    def test_recover_counts_from_what_players_saw(self):
        # Phase 1 ended at 50, signed releases reached 250, then the key was revoked.
        self.assertEqual(self.check(251, unsigned=50, pointer=True, recover=True, seen=250, own=250), 250)
        with self.assertRaisesRegex(ValueError, "seen_release"):
            self.check(251, unsigned=50, pointer=True, recover=True, own=250)
        with self.assertRaisesRegex(ValueError, "cannot be below"):
            self.check(120, unsigned=50, pointer=True, recover=True, seen=100, own=250)
        with self.assertRaisesRegex(ValueError, "valid release"):
            self.check(251, live=250, pointer=True, recover=True, seen=250)
        with self.assertRaisesRegex(ValueError, "jumps"):
            self.check(400, pointer=True, recover=True, seen=250, own=250)

    def test_planted_unsigned_pointer_cannot_block(self):
        # A valid signed head is live: the (unverified) phase-1 pointer no longer matters.
        self.assertEqual(self.check(11, live=10, unsigned=2_000_000_000, pointer=True), 10)
        # Under recover an in-range planted value only warns.
        warnings = []
        self.assertEqual(oc.release_check(251, 0, 1_000_000_000, True, False, True, 250, 250, warnings), 250)
        self.assertIn("ignored", warnings[0])

    def test_cli(self):
        rc, out, _ = run_cli("release-check", "--release", 11, "--live", 10, "--pointer")
        self.assertEqual(rc, 0)
        rc, _, err = run_cli("release-check", "--release", 9, "--live", 10, "--pointer")
        self.assertEqual(rc, 1)


class GcTests(unittest.TestCase):
    def setUp(self):
        self.old = oc.ts(NOW - dt.timedelta(days=200))
        self.recent = oc.ts(NOW - dt.timedelta(days=10))
        # Release 2 superseded release 1 100 days ago (beyond the 90-day retention).
        self.heads = {
            "heads/1/h_old.json": {"major": 1, "release": 1, "generated": self.old,
                                   "release_index": {"sha256": "r1"}},
            "heads/1/h_new.json": {"major": 1, "release": 2,
                                   "generated": oc.ts(NOW - dt.timedelta(days=100)),
                                   "release_index": {"sha256": "r2"}},
        }
        self.objects = {"r1": ["tiles/1/14/1/1/t1.terrain.zst", "tiles/1/14/1/1/shared.meta.json"],
                        "r2": ["tiles/1/14/1/1/t2.terrain.zst", "tiles/1/14/1/1/shared.meta.json"]}

    def listing(self, paths, mtime=None):
        mtime = (mtime or self.old).replace("Z", ".123456789Z")  # rclone: nanoseconds
        return [{"Path": p, "ModTime": mtime, "IsDir": False} for p in paths]

    def test_unreferenced_old_objects_deleted(self):
        paths = ["heads/1/h_old.json", "heads/1/h_new.json", "releases/1/r1.json",
                 "releases/1/r1.objects", "releases/1/r2.json", "releases/1/r2.objects",
                 "tiles/1/14/1/1/t1.terrain.zst", "tiles/1/14/1/1/t2.terrain.zst",
                 "tiles/1/14/1/1/shared.meta.json", "latest/world-1.sig", "keys/revocations.json"]
        plan = oc.gc_plan(self.listing(paths), self.heads, self.objects, NOW, 90, 7, max_fraction=1)
        self.assertEqual(plan, ["heads/1/h_old.json", "releases/1/r1.json",
                                "releases/1/r1.objects", "tiles/1/14/1/1/t1.terrain.zst"])

    def test_dem_mirror_is_never_garbage(self):
        # mirror/ (the importer's DEM mirror, docs/dem-mirror.md) is named by no head; builds
        # find it through a committed manifest, so the collector must never touch it.
        self.assertFalse(any(p.startswith("mirror") for p in oc.GC_PREFIXES))
        paths = ["mirror/dem/1/" + "a" * 64 + ".tif", "mirror/files/1/" + "b" * 64 + ".tif",
                 "tiles/1/14/1/1/t1.terrain.zst"]
        plan = oc.gc_plan(self.listing(paths), self.heads, self.objects, NOW, 90, 7, max_fraction=1)
        self.assertEqual(plan, ["tiles/1/14/1/1/t1.terrain.zst"])

    def test_retention_counts_from_supersession(self):
        # Phase 1 has no daily re-sign: a release first published 200 days ago and superseded
        # yesterday must stay for the retention period, not vanish at once.
        heads = dict(self.heads)
        heads["heads/1/h_new.json"] = dict(heads["heads/1/h_new.json"], generated=self.recent)
        paths = ["heads/1/h_old.json", "tiles/1/14/1/1/t1.terrain.zst", "tiles/1/14/1/1/t2.terrain.zst"]
        self.assertEqual(oc.gc_plan(self.listing(paths), heads, self.objects, NOW, 90, 7), [])

    def test_pinned_live_head_kept(self):
        # A failed switch leaves a newer head in heads/ that no pointer names; the head the live
        # pointer names must survive even after the newer one superseded it long ago.
        paths = ["heads/1/h_old.json", "releases/1/r1.json", "tiles/1/14/1/1/t1.terrain.zst",
                 "tiles/1/14/1/1/t2.terrain.zst"]
        plan = oc.gc_plan(self.listing(paths), self.heads, self.objects, NOW, 90, 7,
                          max_fraction=1, pinned={"heads/1/h_old.json"})
        self.assertEqual(plan, [])
        unpinned = oc.gc_plan(self.listing(paths), self.heads, self.objects, NOW, 90, 7, max_fraction=1)
        self.assertIn("tiles/1/14/1/1/t1.terrain.zst", unpinned)
        with self.assertRaisesRegex(ValueError, "pinned"):
            oc.gc_plan([], self.heads, self.objects, NOW, 90, 7, pinned={"heads/1/gone.json"})

    def test_newest_head_kept_even_if_old(self):
        heads = {"heads/1/h_old.json": self.heads["heads/1/h_old.json"]}
        plan = oc.gc_plan(self.listing(["heads/1/h_old.json", "tiles/1/14/1/1/t1.terrain.zst"]),
                          heads, self.objects, NOW, 90, 7)
        self.assertEqual(plan, [])

    def test_newest_head_kept_per_major(self):
        heads = dict(self.heads)
        heads["heads/2/h2.json"] = {"major": 2, "release": 9, "generated": self.recent,
                                    "release_index": {"sha256": "r9"}}
        heads["heads/1/h_new.json"] = dict(heads["heads/1/h_new.json"], generated=self.old)
        objects = dict(self.objects, r9=["tiles/2/14/1/1/t9.terrain.zst"])
        paths = ["heads/1/h_new.json", "tiles/1/14/1/1/t2.terrain.zst", "tiles/2/14/1/1/t9.terrain.zst"]
        self.assertEqual(oc.gc_plan(self.listing(paths), heads, objects, NOW, 90, 7), [])

    def test_grace_period_protects_uploads_in_progress(self):
        listing = self.listing(["tiles/1/14/1/1/new.terrain.zst"], mtime=oc.ts(NOW - dt.timedelta(days=1)))
        listing += self.listing(["tiles/1/14/1/1/t2.terrain.zst"])
        self.assertEqual(oc.gc_plan(listing, self.heads, self.objects, NOW, 90, 7), [])

    def test_refuses_without_heads_or_objects(self):
        with self.assertRaisesRegex(ValueError, "no heads"):
            oc.gc_plan([], {}, {}, NOW, 90, 7)
        with self.assertRaisesRegex(ValueError, "missing"):
            oc.gc_plan([], self.heads, {"r1": []}, NOW, 90, 7)

    def test_refuses_mass_deletion(self):
        paths = [f"tiles/1/14/9/9/x{i}.terrain.zst" for i in range(10)] + ["tiles/1/14/1/1/t2.terrain.zst"]
        with self.assertRaisesRegex(ValueError, "refusing"):
            oc.gc_plan(self.listing(paths), self.heads, self.objects, NOW, 90, 7)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for key, head in self.heads.items():
                p = d / key
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(head))
            for sha, keys in self.objects.items():
                p = d / "releases" / "1" / f"{sha}.objects"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("\n".join(keys) + "\n")
            (d / "ls.json").write_text(json.dumps(self.listing(
                ["tiles/1/14/1/1/t1.terrain.zst", "tiles/1/14/1/1/t2.terrain.zst",
                 "heads/1/h_new.json", "releases/1/r2.json"])))
            rc, out, err = run_cli("gc-plan", "--listing", d / "ls.json", "--heads", d / "heads",
                                   "--objects", d / "releases", "--now", oc.ts(NOW))
            self.assertEqual((rc, out.split()), (0, ["tiles/1/14/1/1/t1.terrain.zst"]), err)
            rc, out, err = run_cli("gc-plan", "--listing", d / "ls.json", "--heads", d / "heads",
                                   "--objects", d / "releases", "--now", oc.ts(NOW),
                                   "--pin", "heads/1/h_old.json")
            self.assertEqual((rc, out.split()), (0, []), err)


class WorldGcTests(unittest.TestCase):
    """ADR 0019: index-1 heads are roots while they were live within the retention window."""

    def setUp(self):
        def head(gen, days):
            return {"format": "omniabus-world-head", "major": 1, "generation": gen,
                    "generated": oc.ts(NOW - dt.timedelta(days=days))}
        # g1 was replaced 120 days ago by g2, g2 was replaced 30 days ago by g3 (live).
        self.heads = {"heads/1/g1.json": head(1, 200), "heads/1/g2.json": head(2, 120),
                      "heads/1/g3.json": head(3, 30),
                      # The frozen release-2 chain: its newest release is always kept.
                      "heads/1/w2.json": {"major": 1, "release": 2, "generated": oc.ts(NOW - dt.timedelta(days=300)),
                                          "release_index": {"sha256": "r2"}}}
        self.objects = {
            "heads/1/g1.json": ["heads/1/g1.json", "index/1/i1.tiles.json.zst", "tiles/1/14/1/1/a.terrain.bin.zst",
                                "sources/world/1/b/b1/"],
            "heads/1/g2.json": ["heads/1/g2.json", "index/1/i2.tiles.json.zst", "tiles/1/14/1/1/b.terrain.bin.zst",
                                "catalogue/0/c1.index.json", "sources/world/1/b/b2/"],
            "heads/1/g3.json": ["heads/1/g3.json", "index/1/i3.tiles.json.zst", "tiles/1/14/1/1/b.terrain.bin.zst",
                                "catalogue/0/c2.index.json", "overview/1/o.index.json", "attribution/a.json",
                                "sources/world/1/b/b2/"],
            "r2": ["manifests/1/8/138/88/m.json", "tiles/1/14/8842/5674/x.terrain.bin.zst"]}
        self.paths = ["heads/1/g1.json", "heads/1/g2.json", "heads/1/g3.json", "heads/1/w2.json",
                      "index/1/i1.tiles.json.zst", "index/1/i2.tiles.json.zst", "index/1/i3.tiles.json.zst",
                      "tiles/1/14/1/1/a.terrain.bin.zst", "tiles/1/14/1/1/b.terrain.bin.zst",
                      "catalogue/0/c1.index.json", "catalogue/0/c2.index.json", "overview/1/o.index.json",
                      "attribution/a.json", "sources/world/1/b/b1/x.osm.pbf", "sources/world/1/b/b2/y.osm.pbf",
                      "sources/world/1/b/b2/release-note.json", "manifests/1/8/138/88/m.json",
                      "tiles/1/14/8842/5674/x.terrain.bin.zst", "releases/1/r2.json", "latest/index-1.json"]

    def listing(self):
        return [{"Path": p, "ModTime": oc.ts(NOW - dt.timedelta(days=300)), "IsDir": False} for p in self.paths]

    def test_heads_live_within_retention_keep_their_objects(self):
        plan = oc.gc_plan(self.listing(), self.heads, self.objects, NOW, 90, 7, max_fraction=1,
                          pinned={"heads/1/g3.json"})
        # g1 left the pointer 120 days ago: it and what only it names go; g2 was live 30 days ago.
        self.assertEqual(plan, ["heads/1/g1.json", "index/1/i1.tiles.json.zst", "sources/world/1/b/b1/x.osm.pbf",
                                "tiles/1/14/1/1/a.terrain.bin.zst"])

    def test_index_heads_need_the_live_one_pinned(self):
        with self.assertRaisesRegex(ValueError, "none is pinned"):
            oc.gc_plan(self.listing(), self.heads, self.objects, NOW, 90, 7, max_fraction=1)
        # An orphan g4 (head uploaded, pointer switch failed) must not age the pinned g3 out.
        heads = dict(self.heads, **{"heads/1/g4.json": {"format": "omniabus-world-head", "major": 1,
                                                         "generation": 4, "generated": oc.ts(NOW - dt.timedelta(days=100))}})
        objects = dict(self.objects, **{"heads/1/g4.json": ["heads/1/g4.json"]})
        plan = oc.gc_plan(self.listing(), heads, objects, NOW, 90, 7, max_fraction=1, pinned={"heads/1/g3.json"})
        self.assertNotIn("index/1/i3.tiles.json.zst", plan)

    def test_orphan_then_later_real_publish(self):
        # g4 orphan (switch failed) 200 days ago; the real g4 went live 10 days ago: g3 was live
        # until then and must stay, the orphan neither supersedes nor is kept by being newest.
        def head(gen, days):
            return {"format": "omniabus-world-head", "major": 1, "generation": gen,
                    "generated": oc.ts(NOW - dt.timedelta(days=days))}
        heads = {"heads/1/g3.json": head(3, 300), "heads/1/g4x.json": head(4, 200), "heads/1/g4.json": head(4, 10)}
        objects = {"heads/1/g3.json": ["heads/1/g3.json", "index/1/i3.tiles.json.zst"],
                   "heads/1/g4x.json": ["heads/1/g4x.json", "index/1/i4x.tiles.json.zst"],
                   "heads/1/g4.json": ["heads/1/g4.json", "index/1/i4.tiles.json.zst"]}
        paths = [p for keys in objects.values() for p in keys]
        listing = [{"Path": p, "ModTime": oc.ts(NOW - dt.timedelta(days=300)), "IsDir": False} for p in paths]
        plan = oc.gc_plan(listing, heads, objects, NOW, 90, 7, max_fraction=1, pinned={"heads/1/g4.json"})
        self.assertNotIn("index/1/i3.tiles.json.zst", plan)
        self.assertIn("index/1/i4x.tiles.json.zst", plan)  # the orphan's own objects go
        # Before the real g4: the orphan above the live generation does not age g3 out either.
        del heads["heads/1/g4.json"]
        plan = oc.gc_plan(listing, heads, objects, NOW, 90, 7, max_fraction=1, pinned={"heads/1/g3.json"})
        self.assertNotIn("index/1/i3.tiles.json.zst", plan)

    def test_several_pins_take_the_highest_generation(self):
        plan = oc.gc_plan(self.listing(), self.heads, self.objects, NOW, 90, 7, max_fraction=1,
                          pinned={"heads/1/g2.json", "heads/1/g3.json"})
        self.assertNotIn("index/1/i3.tiles.json.zst", plan)
        self.assertNotIn("index/1/i2.tiles.json.zst", plan)

    def test_world_heads_need_their_objects_lists(self):
        objects = dict(self.objects)
        del objects["heads/1/g2.json"]
        with self.assertRaisesRegex(ValueError, "index head heads/1/g2.json"):
            oc.gc_plan(self.listing(), self.heads, objects, NOW, 90, 7, pinned={"heads/1/g3.json"})

    def test_cli_reads_world_objects(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for key, head in self.heads.items():
                (d / key).parent.mkdir(parents=True, exist_ok=True)
                (d / key).write_text(json.dumps(head))
            (d / "releases").mkdir()
            (d / "releases" / "r2.objects").write_text("\n".join(self.objects["r2"]))
            (d / "wo").mkdir()
            for key in ("heads/1/g1.json", "heads/1/g2.json", "heads/1/g3.json"):
                name = key.rsplit("/", 1)[1][:-5]
                (d / "wo" / f"{name}.objects").write_text("\n".join(self.objects[key]) + "\n")
            (d / "ls.json").write_text(json.dumps(self.listing()))
            rc, out, err = run_cli("gc-plan", "--listing", d / "ls.json", "--heads", d / "heads",
                                   "--objects", d / "releases", "--world-objects", d / "wo",
                                   "--now", oc.ts(NOW), "--max-fraction", "1", "--pin", "heads/1/g3.json")
            self.assertEqual(rc, 0, err)
            self.assertEqual(out.split(), ["heads/1/g1.json", "index/1/i1.tiles.json.zst",
                                           "sources/world/1/b/b1/x.osm.pbf", "tiles/1/14/1/1/a.terrain.bin.zst"])
            rc, out, err = run_cli("gc-plan", "--listing", d / "ls.json", "--heads", d / "heads",
                                   "--objects", d / "releases", "--now", oc.ts(NOW), "--pin", "heads/1/g3.json")
            self.assertEqual(rc, 1)
            self.assertIn("index head", err)


if __name__ == "__main__":
    unittest.main()
