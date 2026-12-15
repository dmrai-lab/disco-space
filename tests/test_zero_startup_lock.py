"""Verify the entry's lock gate using stubbed installed metadata."""

import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from space import zero_lock


ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / zero_lock.ZERO_LOCK
PACKAGE = "annotated-doc"


@pytest.fixture
def installed(monkeypatch):
    distributions = {}
    for name, version, hashes in zero_lock.read_lock(LOCK):
        origin = {
            "url": f"https://example.org/{name}-{version}-py3-none-any.whl",
            "archive_info": {"hashes": {"sha256": hashes[-1]}},
        }
        distributions[name] = SimpleNamespace(version=version, origin=origin)
        dist = distributions[name]
        dist.read_text = lambda filename, dist=dist: (
            json.dumps(dist.origin) if filename == "direct_url.json" else None
        )

    def distribution(name):
        if name not in distributions:
            raise zero_lock.metadata.PackageNotFoundError(name)
        return distributions[name]

    monkeypatch.setattr(zero_lock.metadata, "distribution", distribution)
    return distributions


def test_matching_installed_versions_and_wheel_hashes_are_accepted(installed):
    zero_lock.check_zero_lock(LOCK)


def test_legacy_direct_url_archive_hash_is_accepted(installed):
    archive = installed[PACKAGE].origin["archive_info"]
    archive["hash"] = f"sha256={archive.pop('hashes')['sha256']}"
    zero_lock.check_zero_lock(LOCK)


def test_startup_refuses_changed_version_before_importing_page_stack(installed, monkeypatch):
    locked_version = installed[PACKAGE].version
    installed[PACKAGE].version = "99.0"
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "4")
    monkeypatch.setenv("SPACE_ID", "example/space")
    monkeypatch.setitem(sys.modules, "space.forking", None)
    with pytest.raises(SystemExit, match=rf"zero_lock_mismatch: {PACKAGE} installed 99\.0, locked {locked_version}"):
        runpy.run_path(str(ROOT / "app.py"))


def test_startup_refuses_changed_archive_hash_by_package(installed):
    wrong = "0" * 64
    locked = installed[PACKAGE].origin["archive_info"]["hashes"]["sha256"]
    installed[PACKAGE].origin["archive_info"]["hashes"]["sha256"] = wrong
    with pytest.raises(SystemExit, match=rf"zero_lock_mismatch: {PACKAGE} installed .* / {wrong}, locked .*{locked}"):
        zero_lock.check_zero_lock(LOCK)


def test_startup_refuses_missing_archive_provenance_by_package(installed):
    installed[PACKAGE].read_text = lambda filename: None
    with pytest.raises(SystemExit, match=rf"zero_lock_mismatch: {PACKAGE} .*wheel archive SHA-256 unavailable"):
        zero_lock.check_zero_lock(LOCK)


def test_startup_refuses_missing_distribution_by_package(installed):
    del installed[PACKAGE]
    with pytest.raises(SystemExit, match=rf"zero_lock_mismatch: {PACKAGE} installed missing"):
        zero_lock.check_zero_lock(LOCK)
