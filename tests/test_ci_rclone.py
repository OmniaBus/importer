"""CI installs one pinned rclone (ci/install_rclone.sh) in every job that needs rclone.

The apt rclone of the runners (1.60.1) asks R2 for the version it has just uploaded, which R2
answers with 501: every upload failed once. No network: `curl`, `sudo` and `unzip` are stubs.
"""

import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "ci" / "install_rclone.sh"
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
INSTALL = "run: ci/install_rclone.sh"
# What makes a job need rclone (comment lines are dropped first).
USES = re.compile(r"\brclone (lsf|cat|copy|copyto)\b|tools/cdn/(upload|switch_head)\.sh|-s tools/cdn\b")


def jobs():
    for path in WORKFLOWS:
        text = "".join(line for line in path.read_text().splitlines(True) if not line.lstrip().startswith("#"))
        body = text.split("\njobs:\n", 1)[1]
        parts = re.split(r"^  ([\w-]+):\n", body, flags=re.M)
        for name, job in zip(parts[1::2], parts[2::2]):
            yield f"{path.name}:{name}", job


def test_every_job_that_uses_rclone_installs_the_pinned_one_first():
    users = {name: job for name, job in jobs() if USES.search(job)}
    assert {"build-tiles.yml:simulate", "build-tiles.yml:publish", "publish-catalogue.yml:publish",
            "retire-tiles.yml:publish", "publish-world.yml:publish", "tests.yml:cdn-tools"} <= set(users)
    for name, job in users.items():
        assert INSTALL in job, name
        assert job.index(INSTALL) < USES.search(job).start(), name


def test_no_workflow_installs_rclone_any_other_way():
    for path in WORKFLOWS:
        assert not re.search(r"(apt|apt-get|snap|brew) .*install.*\brclone\b|rclone\.org/install", path.read_text()), path.name


def test_the_credentials_are_not_set_on_the_install_step():
    for name, job in jobs():
        for step in re.split(r"^      - ", job, flags=re.M):
            if INSTALL in step:
                assert "secrets." not in step, name


def test_a_download_with_the_wrong_hash_is_not_installed(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    called = tmp_path / "called"
    stubs = {
        "curl": 'while [ $# -gt 0 ]; do [ "$1" = -o ] && echo tampered > "$2"; shift; done\n',
        "unzip": f"echo unzip >> {called}\n",
        "sudo": f"echo sudo >> {called}\n",
    }
    for name, body in stubs.items():
        (bin_dir / name).write_text("#!/bin/sh\n" + body)
        (bin_dir / name).chmod(0o755)
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", TMPDIR=str(tmp_path), LC_ALL="C")
    r = subprocess.run([str(SCRIPT)], env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode != 0
    assert "FAILED" in r.stdout + r.stderr
    assert not called.exists(), "nothing may be unpacked or installed"
