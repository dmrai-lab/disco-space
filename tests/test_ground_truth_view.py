"""The ground-truth tab opens: ``Disco.truth_views`` asks ``strands_path`` for the strand file with the page's config (a
dict), and the file's cache must not need that dict to be hashable. The Hub is a stub here (no network): it hands back a
tiny ``.tck`` written by dmipy-sim's own writer, and records what it was asked for."""
import numpy as np
import pytest

from space import lean
from space import pipeline as P
from space.sources import disco as D

CFG = P.config()


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """``huggingface_hub.hf_hub_download`` replaced by a stub that serves three short strands and records its calls."""
    import huggingface_hub
    pts = np.array([[1, 1, 1], [2, 1, 1], [3, 1, 1], [5, 5, 5], [5, 6, 5], [9, 9, 9], [9, 9, 10]], dtype=float) * D.VOXEL_M
    path = tmp_path / "strands.tck"
    lean.strands().write_tck(str(path), pts, np.array([0, 3, 5, 7]), coordinate_unit_m=D.VOXEL_M)
    calls = []

    def fake(repo, filename, **kw):
        calls.append((repo, filename, kw))
        return str(path)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake)
    D._fetch_strands.cache_clear()
    yield calls
    D._fetch_strands.cache_clear()


def test_strands_path_takes_the_config_dict_and_asks_the_hub_once_for_the_pinned_file(hub):
    first = D.strands_path(CFG)
    assert D.strands_path(CFG) == first and len(hub) == 1, "the second call is answered from the cache"
    repo, filename, kw = hub[0]
    assert repo == "/".join(CFG["data"]["pack"][len("hf://"):].split("/")[:2])
    assert filename == CFG["data"]["strands"] and kw["revision"] == CFG["data"]["pack_revision"] and kw["repo_type"] == "dataset"
    assert D.strands_path() == first, "no config: the page's own"


def test_the_ground_truth_view_opens_on_the_page_source(hub):
    src = D.Disco(CFG)
    strands_fig, matrices_fig = src.truth_views()
    assert len(strands_fig.data) >= 1 and matrices_fig.size[0] > 0
    assert "3 of 3 ground-truth strands" in strands_fig.layout.title.text


def test_the_ground_truth_tab_handler_opens_on_the_fixture_layout(hub, monkeypatch):
    """The tab's own handler (``space.app.ground_truth_views``) on the page loaded from the committed fixture layout, the
    page's state isolated from the process's."""
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
    import smoke_pinned as S
    manifest = S.fixture_hashes()
    with S.served_on_fixture(S.LAYOUT, manifest) as (A, _):
        monkeypatch.setattr(A, "_state", {"source": None, "error": None})
        monkeypatch.setenv("DISCO_BACKEND", "torch")      # the backend the ZeroGPU Space and the smoke run on
        strands_fig, matrices_fig = A.ground_truth_views()
        assert A._state["error"] is None, A._state["error"]
        assert strands_fig is not None and matrices_fig is not None
        assert A.ground_truth_views()[0] is strands_fig, "drawn once per process"
