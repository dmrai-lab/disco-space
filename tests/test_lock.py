"""requirements.lock is the hash-locked resolution of requirements.txt (tools/lock.sh), and the images install from it
with the hashes required. The full re-resolution runs in CI (lock.yml, ``tools/lock.sh --check``); these are its
offline counterpart and the install's refusal."""
import os
import re
import subprocess
import sys

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_lock(path=None):
    """{canonical name: (version, [sha256, ...])} of the lock."""
    out, name = {}, None
    for line in open(path or os.path.join(ROOT, "requirements.lock")):
        m = re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==(\S+?)(?: \\)?$", line.rstrip())
        if m:
            name = canonicalize_name(m.group(1)); out[name] = (m.group(2), [])
        elif line.strip().startswith("--hash=sha256:"):
            out[name][1].append(line.strip().split(":")[1].rstrip(" \\"))
        elif line.strip() and not line.startswith("#"):
            raise AssertionError(f"a line of the lock that is neither a pin nor a hash: {line!r}")
    return out


def read_input(path=None):
    reqs = []
    for line in open(path or os.path.join(ROOT, "requirements.txt")):
        line = line.split("#")[0].strip()
        if line:
            reqs.append(Requirement(line))
    return reqs


def unlocked(reqs, lock):
    """The requirements the lock does not satisfy: absent from it, or locked at a version the requirement excludes."""
    bad = []
    for r in reqs:
        got = lock.get(canonicalize_name(r.name))
        if got is None or not r.specifier.contains(got[0], prereleases=True):
            bad.append((str(r), got[0] if got else None))
    return bad


def test_every_locked_distribution_is_pinned_exactly_with_its_hashes():
    lock = read_lock()
    assert len(lock) > 50
    assert [n for n, (v, h) in lock.items() if not h] == []


def test_the_lock_satisfies_every_requirement_of_the_input():
    assert unlocked(read_input(), read_lock()) == []


def test_a_floating_pin_edited_without_re_locking_is_caught(tmp_path):
    """The plant: the input's floor of one formerly floating package is raised past its locked version."""
    lock = read_lock()
    reqs = read_input()
    assert [r.name for r in reqs if r.name == "requests"], "requests is in the input"
    planted = [Requirement("requests>=99") if r.name == "requests" else r for r in reqs]
    assert unlocked(planted, lock) == [("requests>=99", lock["requests"][0])]


@pytest.mark.parametrize("dockerfile", ["Dockerfile", "Dockerfile.base"])
def test_the_images_install_from_the_lock_with_hashes_required(dockerfile):
    text = open(os.path.join(ROOT, dockerfile)).read()
    installs = [l for l in text.splitlines() if "pip install" in l and "requirements" in l]
    assert installs and all("--require-hashes" in l and "requirements.lock" in l for l in installs), installs
    assert "requirements.txt" not in "".join(l for l in text.splitlines() if not l.lstrip().startswith("#"))


def test_pip_refuses_a_file_whose_hash_is_not_in_the_lock(tmp_path):
    """The plant: one locked distribution's hashes replaced by a wrong one; pip --require-hashes must refuse it (and
    accept it with the right hashes, so the refusal is the hash's)."""
    lock = read_lock()
    name = "annotated-doc"
    version, hashes = lock[name]
    good = tmp_path / "good.lock"
    good.write_text(f"{name}=={version} " + " ".join(f"--hash=sha256:{h}" for h in hashes) + "\n")
    bad = tmp_path / "bad.lock"
    bad.write_text(f"{name}=={version} --hash=sha256:{'0' * 64}\n")

    def download(lockfile, dest):
        return subprocess.run([sys.executable, "-m", "pip", "download", "--no-deps", "--require-hashes", "--disable-pip-version-check",
                               "-r", str(lockfile), "-d", str(dest)], capture_output=True, text=True)
    ok = download(good, tmp_path / "ok")
    assert ok.returncode == 0, ok.stderr[-600:]
    refused = download(bad, tmp_path / "refused")
    assert refused.returncode != 0 and "DO NOT MATCH THE HASHES" in refused.stderr, refused.stderr[-600:]
    assert not list((tmp_path / "refused").glob("*")) if (tmp_path / "refused").exists() else True
