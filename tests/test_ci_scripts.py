"""ci/build_curated.py and ci/verify_world.py without network: a packaged release published
into a local directory with the tools/cdn steps, and the downloader's retry/redirect rules."""

import hashlib
import http.client
import importlib.util
import json
import shutil
import subprocess
import sys
import urllib.error
from pathlib import Path

import pytest

from omniabus_importer.cdn_release import package_release
from test_cdn_release import make_region

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "ci" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _publish_locally(tmp_path: Path, release: int = 5) -> Path:
    """What the simulate job does, without rclone: content tree + release + head + pointer."""
    region = make_region(tmp_path)
    out = tmp_path / "out"
    package_release([region], release, out, source_dirs=[tmp_path / "inputs"])
    bucket = tmp_path / "bucket"
    shutil.copytree(out / "cdn", bucket)
    raw = (out / "release.json").read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    (bucket / "releases/1").mkdir(parents=True)
    (bucket / f"releases/1/{sha}.json").write_bytes(raw)
    head = tmp_path / "head.json"
    subprocess.run([sys.executable, str(ROOT / "tools/cdn/omnia_cdn.py"), "head", "--release-index", str(out / "release.json"),
                    "--release", str(release), "--major", "1", "--mirrors", str(ROOT / "tools/cdn/mirrors.json"),
                    "--out", str(head)], check=True)
    (bucket / "latest").mkdir()
    shutil.copy(head, bucket / "latest/world-1.json")
    return bucket


def _verify(*args) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(ROOT / "ci/verify_world.py"), *args], capture_output=True, text=True)


def test_verify_world_accepts_a_published_release(tmp_path):
    bucket = _publish_locally(tmp_path)
    r = _verify(str(bucket), "--release", "5")
    assert r.returncode == 0, r.stderr
    assert "region linz38 (8/138/88): 2 tiles, 4 parts verified" in r.stdout and "release 5 OK" in r.stdout


@pytest.mark.parametrize("damage", ["part", "missing", "release", "pointer"])
def test_verify_world_refuses_damage(tmp_path, damage):
    bucket = _publish_locally(tmp_path)
    part = next((bucket / "tiles/1/14/8842/5674").iterdir())
    args = [str(bucket), "--legacy"]
    if damage == "part":
        part.write_bytes(b"tampered")
    elif damage == "missing":
        part.unlink()
    elif damage == "release":
        args += ["--release", "6"]
    else:
        (bucket / "latest/world-1.json").write_text(json.dumps({"format": "other"}))
    r = _verify(*args)
    assert r.returncode != 0 and "error:" in r.stderr


def test_redirects_are_upgraded_to_https_or_refused():
    bc = _load("build_curated")
    h = bc._HttpsOnly()
    import urllib.request
    req = urllib.request.Request("https://example.org/a")
    new = h.redirect_request(req, None, 302, "Found", {}, "http://example.org/b")
    assert new.full_url == "https://example.org/b"
    with pytest.raises(urllib.error.URLError):
        h.redirect_request(req, None, 302, "Found", {}, "ftp://example.org/b")


class _Resp:
    def __init__(self, data: bytes, url: str):
        self.data, self.url = data, url

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    headers = {"Last-Modified": "Thu, 03 Dec 2026 01:49:20 GMT"}

    def geturl(self):
        return self.url

    def read(self, n):
        d, self.data = self.data, b""
        return d


def test_fetch_retries_transient_errors(tmp_path, monkeypatch):
    bc = _load("build_curated")
    calls = []

    def fake_open(req, timeout):
        calls.append(req.full_url)
        if len(calls) == 1:
            raise urllib.error.URLError(OSError(101, "Network is unreachable"))
        if len(calls) == 2:
            raise http.client.IncompleteRead(b"partial")  # body cut off mid-download
        return _Resp(b"hello", "https://example.org/dated")
    monkeypatch.setattr(bc._opener, "open", fake_open)
    monkeypatch.setattr(bc.time, "sleep", lambda s: None)
    final, digest, modified = bc.fetch("https://example.org/latest", tmp_path / "f", "md5", delay=0)
    assert bc.snapshot_stamp(final, modified) == "261203"
    assert len(calls) == 3 and final == "https://example.org/dated"
    assert digest == hashlib.md5(b"hello").hexdigest() and (tmp_path / "f").read_bytes() == b"hello"


def test_fetch_gives_up_and_does_not_retry_client_errors(tmp_path, monkeypatch):
    bc = _load("build_curated")
    monkeypatch.setattr(bc.time, "sleep", lambda s: None)
    calls = []

    def unreachable(req, timeout):
        calls.append(1)
        raise urllib.error.URLError("down")
    monkeypatch.setattr(bc._opener, "open", unreachable)
    with pytest.raises(SystemExit, match="after 3 attempts"):
        bc.fetch("https://example.org/x", tmp_path / "f", attempts=3, delay=0)
    assert len(calls) == 3

    def not_found(req, timeout):
        calls.append(1)
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)
    calls.clear()
    monkeypatch.setattr(bc._opener, "open", not_found)
    with pytest.raises(SystemExit, match="HTTP 404"):
        bc.fetch("https://example.org/x", tmp_path / "f", delay=0)
    assert len(calls) == 1
    with pytest.raises(SystemExit, match="not an https URL"):
        bc.fetch("http://example.org/x", tmp_path / "f")


def test_snapshot_stamp():
    bc = _load("build_curated")
    assert bc.snapshot_stamp("https://x/europe/austria/austria-261203.osm.pbf", None) == "261203"
    assert bc.snapshot_stamp("https://x/oberosterreich.osm.pbf", "Thu, 03 Dec 2026 01:49:20 GMT") == "261203"
    assert bc.snapshot_stamp("https://x/oberosterreich.osm.pbf", "garbage") == "unknown"
    assert bc.snapshot_stamp("https://x/oberosterreich.osm.pbf", None) == "unknown"
