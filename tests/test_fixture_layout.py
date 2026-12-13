"""The CI smoke's fixture layout (tests/fixtures/disco_layout/, made by tools/build_fixture_layout.py) is the one its recorded
sha256 names, is a layout of the Space's format the reader opens, is small, and the stored answer it is compared with is
compared with the structure exact and the floats within the derived tolerance (tools/smoke_pinned.py)."""
import hashlib
import os
import shutil
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import smoke_pinned as S  # noqa: E402


def test_the_layout_files_are_the_recorded_ones():
    manifest = S.fixture_hashes()                      # every file against its recorded hash; returns the manifest's
    with open(os.path.join(S.LAYOUT, "manifest.json"), "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == manifest


def test_a_changed_layout_file_is_refused(tmp_path, monkeypatch):
    """The plant: one byte of a layout file changed after the hashes were recorded."""
    copy = tmp_path / "disco_layout"
    shutil.copytree(S.LAYOUT, copy)
    name = sorted(os.listdir(copy))[1]
    with open(copy / name, "r+b") as f:
        b = f.read(1)
        f.seek(0); f.write(bytes([b[0] ^ 1]))
    monkeypatch.setattr(S, "LAYOUT", str(copy))
    with pytest.raises(AssertionError, match="differs from its recorded sha256"):
        S.fixture_hashes()


def test_the_layout_is_tiny_and_opens_in_the_readers_format():
    from dmipy_replay.replay.time_segments import TimeSegmentLayout
    size = sum(os.path.getsize(os.path.join(S.LAYOUT, n)) for n in os.listdir(S.LAYOUT))
    assert size < 100_000, size
    layout = TimeSegmentLayout.open(S.LAYOUT)
    assert list(layout.partitions) == [S.CLASS]
    assert tuple(layout.grid.shape) == (40, 40, 40)
    assert (layout.weights.sum(1) > 0).sum() == 6, "six populated voxels"


def test_a_changed_stored_answer_fails_the_smoke(tmp_path):
    """The plant: the stored answer's streamline count changed by one digit; the byte comparison must refuse it, and
    accept the stored file as it stands."""
    text = open(S.EXPECTED).read()
    assert text.startswith(S.FORMAT + "\n")
    S.compare(text, S.EXPECTED)
    changed = tmp_path / "changed.txt"
    changed.write_text(text.replace("streamlines ", "streamlines 1", 1))
    with pytest.raises(AssertionError, match="the answer differs"):
        S.compare(text, str(changed))
    trailing = tmp_path / "trailing.txt"
    trailing.write_text(text + "\n")
    with pytest.raises(AssertionError, match="the answer differs"):
        S.compare(text, str(trailing))
