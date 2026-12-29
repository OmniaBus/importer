"""Tests for the shell helpers in tools/cdn (ADR 0016) against a local rclone remote.

Run: python3 -m unittest discover -s tools/cdn -p 'test_*.py'
Needs rclone (CI installs it); live_head.sh tests also need `cryptography`. No network: the
remote is a local directory and `gh` is a stub that serves a prepared `world-head` artifact.
"""

import datetime as dt
import hashlib
import json
import os
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

import omnia_cdn as oc

try:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
except ImportError:  # pragma: no cover
    Ed25519PrivateKey = None

HERE = Path(__file__).resolve().parent
RCLONE = shutil.which("rclone")
NOW = oc.utcnow()

GH_STUB = """#!/bin/sh
# Stub of the gh CLI for last_head.sh: one qualifying run (111) with or without the artifact.
case "$*" in
  *"/runs?branch=main"*) echo 111 ;;
  *"/runs/111/artifacts"*) if [ -d "$ARTIFACT_DIR" ]; then echo 1; else echo 0; fi ;;
  "run download 111"*) for a; do last=$a; done; cp "$ARTIFACT_DIR"/* "$last" ;;
  *) echo "unexpected gh $*" >&2; exit 1 ;;
esac
"""


@unittest.skipIf(RCLONE is None, "rclone not installed")
class ScriptTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="omnia-cdn-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.bucket = self.tmp / "bucket"
        self.bucket.mkdir()
        self.env = dict(os.environ, RCLONE_CONFIG_CDN_TYPE="local", RCLONE_CONFIG="/dev/null")
        self.remote = f"cdn:{self.bucket}"

    def sh(self, *args, cwd=None, env=None):
        return subprocess.run([str(a) for a in args], cwd=cwd or self.tmp, env=env or self.env,
                              capture_output=True, text=True, timeout=120)

    def content_tree(self, data=b"abc"):
        src = self.tmp / "src"
        sha = hashlib.sha256(data).hexdigest()
        f = src / "tiles" / "1" / "14" / "1" / "1" / f"{sha}.terrain.zst"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(data)
        return src, f"tiles/1/14/1/1/{sha}.terrain.zst"

    # --- upload.sh ---------------------------------------------------------------------------

    def test_upload_is_a_dry_run_by_default(self):
        src, key = self.content_tree()
        r = self.sh(HERE / "upload.sh", "content", src, self.remote)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertFalse((self.bucket / key).exists())
        r = self.sh(HERE / "upload.sh", "--apply", "content", src, self.remote)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue((self.bucket / key).exists())
        self.assertEqual(self.sh(HERE / "upload.sh", "--apply", "content", src, self.remote).returncode,
                         0, "re-running must skip identical objects")

    def test_upload_refuses_wrong_addresses_and_changed_objects(self):
        src, _ = self.content_tree()
        bad = src / "tiles" / ("0" * 64 + ".meta.json")
        bad.write_text("x")
        r = self.sh(HERE / "upload.sh", "--apply", "content", src, self.remote)
        self.assertEqual(r.returncode, 1)
        self.assertIn("does not match its address", r.stderr)
        bad.unlink()
        note = src / "sources" / "world" / "1" / "3" / "note.json"
        note.parent.mkdir(parents=True)
        note.write_text("a")
        self.assertEqual(self.sh(HERE / "upload.sh", "--apply", "content", src, self.remote).returncode, 0)
        note.write_text("b")
        r = self.sh(HERE / "upload.sh", "--apply", "content", src, self.remote)
        self.assertNotEqual(r.returncode, 0, "an existing object must never be overwritten")
        self.assertEqual((self.bucket / "sources/world/1/3/note.json").read_text(), "a")

    def test_content_upload_only_takes_content_prefixes(self):
        src, _ = self.content_tree()
        (src / "latest").mkdir()
        (src / "latest" / "world-1.json").write_text("{}")
        r = self.sh(HERE / "upload.sh", "--apply", "content", src, self.remote)
        self.assertEqual(r.returncode, 1)
        self.assertIn("not a content prefix", r.stderr)
        self.assertFalse((self.bucket / "latest").exists())

    def test_templates_place_the_release_index_before_uploading(self):
        for name in ("publish-world.yml", "publish-world-signed.yml"):
            text = (HERE / name).read_text()
            place = text.find("name: Place the release index and its objects list")
            upload = text.find("name: Upload content (immutable, idempotent)")
            self.assertTrue(0 <= place < upload, name)

    def test_check_and_pointer_guard(self):
        src, key = self.content_tree()
        self.sh(HERE / "upload.sh", "--apply", "content", src, self.remote)
        lst = self.tmp / "release.objects"
        lst.write_text(key + "\n")
        self.assertEqual(self.sh(HERE / "upload.sh", "check", lst, self.remote).returncode, 0)
        lst.write_text(key + "\ntiles/missing\n")
        self.assertEqual(self.sh(HERE / "upload.sh", "check", lst, self.remote).returncode, 1)
        r = self.sh(HERE / "upload.sh", "check", lst, f"cdn:{self.tmp / 'nonexistent'}")
        self.assertNotEqual(r.returncode, 0, "a listing error must not pass")
        r = self.sh(HERE / "upload.sh", "--apply", "pointer", lst, f"{self.remote}/tiles/x")
        self.assertEqual(r.returncode, 2)
        r = self.sh(HERE / "upload.sh", "--apply", "pointer", lst, f"{self.remote}/v0/index.json")
        self.assertEqual(r.returncode, 0, "the mod index is a mutable pointer (ADR 0015)")

    def test_object_mode_checks_the_address(self):
        f = self.tmp / "head.json"
        f.write_text("{}")
        sha = hashlib.sha256(b"{}").hexdigest()
        r = self.sh(HERE / "upload.sh", "--apply", "object", f, f"{self.remote}/heads/1/{'0' * 64}.json")
        self.assertEqual(r.returncode, 1)
        r = self.sh(HERE / "upload.sh", "--apply", "object", f, f"{self.remote}/heads/1/{sha}.json")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue((self.bucket / "heads" / "1" / f"{sha}.json").exists())

    def test_switch_head_writes_head_then_pointer(self):
        d = self.tmp / "h"
        d.mkdir()
        (d / "head.json").write_text('{"release": 3}')
        r = self.sh(HERE / "switch_head.sh", d, self.remote, "json")
        self.assertEqual(r.returncode, 0, r.stderr)
        sha = hashlib.sha256(b'{"release": 3}').hexdigest()
        self.assertTrue((self.bucket / "heads" / "1" / f"{sha}.json").exists())
        self.assertEqual((self.bucket / "latest" / "world-1.json").read_text(), '{"release": 3}')
        self.assertEqual(self.sh(HERE / "switch_head.sh", d, self.remote, "sig").returncode, 2,
                         "sig mode needs head.json.sig")
        # ADR 0019: the index head goes to latest/index-1.json.
        r = self.sh(HERE / "switch_head.sh", d, self.remote, "index")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual((self.bucket / "latest" / "index-1.json").read_text(), '{"release": 3}')
        self.assertEqual(self.sh(HERE / "switch_head.sh", d, self.remote, "other").returncode, 2)

    def test_content_upload_takes_the_index_prefixes(self):
        src = self.tmp / "idx"
        for key in ("index/1/x.json", "catalogue/0/x.json", "overview/1/6/1/1/x.webp", "attribution/x.json",
                    "mirror/dem/1/x.tif"):
            (src / key).parent.mkdir(parents=True, exist_ok=True)
            (src / key).write_text(key)
        r = self.sh(HERE / "upload.sh", "--apply", "content", src, self.remote)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual((self.bucket / "overview/1/6/1/1/x.webp").read_text(), "overview/1/6/1/1/x.webp")

    # --- live_head.sh / last_head.sh ---------------------------------------------------------

    @unittest.skipIf(Ed25519PrivateKey is None, "cryptography not installed")
    def test_live_head_picks_the_newest_valid_head(self):
        root, key = Ed25519PrivateKey.generate(), Ed25519PrivateKey.generate()
        cert = oc.make_certificate(root, oc.public_b64(key), "world-t", "world",
                                   NOW - dt.timedelta(days=1), 90)
        work = self.tmp / "repo"
        (work / "keys").mkdir(parents=True)
        (work / "keys" / "root.pub").write_text(oc.public_b64(root))
        bin_dir = self.tmp / "bin"
        bin_dir.mkdir()
        gh = bin_dir / "gh"
        gh.write_text(GH_STUB)
        gh.chmod(gh.stat().st_mode | stat.S_IEXEC)
        artifact = self.tmp / "artifact"

        def head_dir(name, release, signer=key, signer_cert=cert):
            d = self.tmp / name
            d.mkdir()
            data = oc.canonical(oc.make_head("a" * 64, 10, release, 1, [], NOW, 7))
            (d / "head.json").write_bytes(data)
            (d / "head.json.sig").write_bytes(oc.canonical(oc.sign(data, signer, signer_cert)))
            return d

        env = dict(self.env, PATH=f"{bin_dir}:{os.environ['PATH']}", ARTIFACT_DIR=str(artifact),
                   GITHUB_REPOSITORY="OmniaBus/importer",
                   GITHUB_WORKFLOW_REF="OmniaBus/importer/.github/workflows/publish-world.yml@refs/heads/main")

        def live(state):
            r = self.sh(HERE / "live_head.sh", state, self.remote, cwd=work, env=env)
            self.assertEqual(r.returncode, 0, r.stderr)
            floor = json.loads((work / state / "floor.json").read_text())
            return floor, r.stderr, (work / state)

        floor, _, st = live("s0")  # empty bucket, no artifact
        self.assertEqual((floor["release"], (st / "pointer").read_text().strip()), (0, "0"))

        unsigned = self.tmp / "p.json"
        unsigned.write_text('{"release": 7}')
        self.sh(HERE / "upload.sh", "--apply", "pointer", unsigned, f"{self.remote}/latest/world-1.json")
        _, _, st = live("s1")
        self.assertEqual((st / "unsigned_release").read_text().strip(), "7")
        unsigned.write_text('{"release": 99999999999}')  # unverified and implausible: ignored
        self.sh(HERE / "upload.sh", "--apply", "pointer", unsigned, f"{self.remote}/latest/world-1.json")
        _, err, st = live("s1b")
        self.assertEqual((st / "unsigned_release").read_text().strip(), "0")
        self.assertIn("out of range", err)
        unsigned.write_text('{"release": 7}')
        self.sh(HERE / "upload.sh", "--apply", "pointer", unsigned, f"{self.remote}/latest/world-1.json")

        h1, h2 = head_dir("h1", 1), head_dir("h2", 2)
        shutil.copytree(h2, artifact)
        self.sh(HERE / "switch_head.sh", h2, self.remote, "sig")
        floor, _, st = live("s2")
        self.assertEqual(floor["release"], 2)
        self.assertEqual((st / "own_release_raw").read_text().strip(), "2")
        self.assertEqual((st / "live_release_raw").read_text().strip(), "2")

        self.sh(HERE / "switch_head.sh", h1, self.remote, "sig")  # replayed older head
        floor, _, _ = live("s3")
        self.assertEqual((floor["release"], floor["file"].split("/")[-2]), (2, "artifact"))

        rogue = Ed25519PrivateKey.generate()
        rogue_cert = oc.make_certificate(rogue, oc.public_b64(rogue), "world-t", "world",
                                         NOW - dt.timedelta(days=1), 90)
        self.sh(HERE / "switch_head.sh", head_dir("h9", 99, rogue, rogue_cert), self.remote, "sig")
        floor, err, _ = live("s4")
        self.assertEqual(floor["release"], 2)
        self.assertIn("certificate not signed by the root key", err)

        revoked = oc.revoke(root, self.tmp / "rev.json", "world-t", "leaked", NOW, new=True)
        (work / "keys" / "revocations.json").write_text(json.dumps(revoked))
        floor, _, _ = live("s5")
        self.assertEqual(floor["release"], 0, "heads of a revoked key never count")
        (work / "keys" / "revocations.json").unlink()

        heads = self.bucket / "heads" / "1"
        heads.chmod(0)  # listing heads/ fails: must abort, not read as "missing head"
        try:
            r = self.sh(HERE / "live_head.sh", "s6", self.remote, cwd=work, env=env)
        finally:
            heads.chmod(0o755)
        self.assertNotEqual(r.returncode, 0)
        r = self.sh(HERE / "live_head.sh", "s7", f"cdn:{self.tmp / 'nonexistent'}", cwd=work, env=env)
        self.assertNotEqual(r.returncode, 0, "a listing error must abort")
        failing = dict(env, PATH=f"{self.tmp / 'nogh'}:{env['PATH']}")
        (self.tmp / "nogh").mkdir()
        (self.tmp / "nogh" / "gh").write_text("#!/bin/sh\nexit 1\n")
        (self.tmp / "nogh" / "gh").chmod(0o755)
        r = self.sh(HERE / "live_head.sh", "s8", self.remote, cwd=work, env=failing)
        self.assertNotEqual(r.returncode, 0, "a GitHub API error must abort")


if __name__ == "__main__":
    unittest.main()
