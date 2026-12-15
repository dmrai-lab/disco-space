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
            json.dumps(dist.origin) if filename == "direct_url.json" and dist.origin is not None else None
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


def test_an_index_install_without_provenance_is_checked_by_version_and_reported(installed, capsys):
    """The Space builder installs by name from the index, which records no wheel hash: the version is checked and the
    count of version-only pins is stated (on 15 Dec every pin refused here, so the Space could never start)."""
    installed[PACKAGE].read_text = lambda filename: None
    zero_lock.check_zero_lock(LOCK)
    assert "zero_lock: 1 pins checked by version only" in capsys.readouterr().err


def test_a_missing_hash_in_an_install_report_is_still_refused(installed, tmp_path):
    """With pip's install report (the staged-pins install in CI) a pin's missing wheel hash is still refused."""
    report = tmp_path / "zero-install.json"
    report.write_text('{"version": "1", "install": []}', encoding="utf-8")
    with pytest.raises(SystemExit, match=r"zero_lock_mismatch: .*wheel archive SHA-256 unavailable"):
        zero_lock.check_zero_lock(LOCK, install_report=report)


def test_a_version_only_pin_with_a_drifted_version_is_still_refused(installed):
    installed[PACKAGE].read_text = lambda filename: None
    installed[PACKAGE].version = "0.0.0.dev0"
    with pytest.raises(SystemExit, match=rf"zero_lock_mismatch: {PACKAGE} installed 0.0.0.dev0"):
        zero_lock.check_zero_lock(LOCK)


def test_startup_refuses_missing_distribution_by_package(installed):
    del installed[PACKAGE]
    with pytest.raises(SystemExit, match=rf"zero_lock_mismatch: {PACKAGE} installed missing"):
        zero_lock.check_zero_lock(LOCK)


@pytest.mark.parametrize("evidence", ["matching", "changed hash", "missing wheel", "source archive"])
def test_index_install_report_holds_the_locked_wheel_hashes(installed, tmp_path, evidence):
    entries = {}
    for name, dist in installed.items():
        entries[name] = {
            "metadata": {"name": name.replace("-", "_"), "version": dist.version},
            "download_info": dist.origin,
        }
        dist.origin = None  # index installs have no direct_url.json with wheel provenance

    if evidence == "changed hash":
        entries[PACKAGE]["download_info"]["archive_info"]["hashes"]["sha256"] = "0" * 64
    elif evidence == "missing wheel":
        del entries[PACKAGE]
    elif evidence == "source archive":
        entries[PACKAGE]["download_info"]["url"] = "https://example.org/source.tar.gz"
    report = tmp_path / "zero-install.json"
    report.write_text(json.dumps({"version": "1", "install": list(entries.values())}), encoding="utf-8")

    if evidence == "matching":
        zero_lock.check_zero_lock(LOCK, install_report=report)
    else:
        with pytest.raises(SystemExit, match=rf"zero_lock_mismatch: {PACKAGE} "):
            zero_lock.check_zero_lock(LOCK, install_report=report)


def test_a_different_builder_owned_version_is_accepted_and_reported(installed):
    installed["spaces"].version = "0.52.1"
    installed["gradio"].version = "6.99.0"
    installed["spaces"].origin = installed["gradio"].origin = None   # the builder's install has no locked-wheel provenance
    assert zero_lock.check_zero_lock(LOCK) == {"spaces": "0.52.1", "gradio": "6.99.0"}


def test_a_missing_builder_owned_package_is_still_refused(installed):
    del installed["spaces"]
    with pytest.raises(SystemExit, match=r"zero_lock_mismatch: spaces installed missing"):
        zero_lock.check_zero_lock(LOCK)


def test_a_drifted_ordinary_pin_is_still_refused_beside_a_changed_builder_version(installed):
    installed["spaces"].version = "0.52.1"
    installed[PACKAGE].version = "99.0"
    with pytest.raises(SystemExit, match=rf"zero_lock_mismatch: {PACKAGE} installed 99\.0"):
        zero_lock.check_zero_lock(LOCK)
