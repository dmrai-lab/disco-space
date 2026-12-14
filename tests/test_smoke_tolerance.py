"""The smoke's comparison across hosts: the stored answer is kept (made on one host); structural and integer fields are
compared EXACTLY, the floating fields within a tolerance DERIVED in tools/smoke_pinned.py (float32 eps times the
reduction length of the step that makes each: no guessed constant). A hosted runner's float32 sums differ from the
stored host's in the last digits (peak_amp 6.699132e-01 against 6.699127e-01, relative 7e-7); a real change does not hide
inside the bound."""
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import smoke_pinned as S  # noqa: E402

CROSS_HOST = 7e-7                      # the relative difference the hosted runner showed in peak_amp


def _edit(text, key, scale=None, shift=None, which=0, index=0):
    """``text`` with the ``index``-th value of the ``which``-th line starting ``key`` scaled by ``1 + scale`` (every value of
    every such line when ``which`` is None and ``index`` is None) or shifted by ``shift``, printed to 6 significant digits."""
    lines = text.split("\n")
    hits = [i for i, l in enumerate(lines) if l.startswith(key + " ")]
    for n, i in enumerate(hits):
        if which is not None and n != which:
            continue
        vals = lines[i].split()[1:]
        for j, v in enumerate(vals):
            if index is None or j == index:
                x = float(v)
                x = x * (1 + scale) if scale is not None else x + shift
                vals[j] = "%.6e" % x
        lines[i] = key + " " + " ".join(vals)
    return "\n".join(lines)


def _stored():
    return open(S.EXPECTED).read()


def test_the_cross_host_float32_difference_passes_and_a_1e_minus_3_shift_in_one_replayed_signal_fails():
    """The plant: one replayed signal moved by 1e-3 must fail; the cross-host 7e-7 (relative, on every peak amplitude and
    every replayed signal) must pass."""
    text = _stored()
    S.compare(text, S.EXPECTED)
    S.compare(_edit(text, "peak_amp", scale=CROSS_HOST, which=None, index=None), S.EXPECTED)
    S.compare(_edit(text, "dwi", scale=CROSS_HOST, which=None, index=None), S.EXPECTED)
    with pytest.raises(AssertionError, match=r"dwi value 7.*derived tolerance"):
        S.compare(_edit(text, "dwi", shift=1e-3, which=1, index=7), S.EXPECTED)


def test_a_1e_minus_3_relative_change_of_a_peak_amplitude_fails():
    with pytest.raises(AssertionError, match="peak_amp.*derived tolerance"):
        S.compare(_edit(_stored(), "peak_amp", scale=1e-3, which=2, index=0), S.EXPECTED)


def test_structure_and_integers_are_exact():
    text = _stored()
    for old, new in (("streamlines ", "streamlines 1"), ("populated voxels 6", "populated voxels 7"), ("measurements 31", "measurements 32"),
                     ("class d10.2-D16.7", "class d10.2-D16.8"), ("backend torch", "backend jax"), ("voxel 1 16 20", "voxel 1 16 21")):
        with pytest.raises(AssertionError, match="the answer differs"):
            S.compare(text.replace(old, new, 1), S.EXPECTED)
    rows = text.split("\n"); i = rows.index("matrix") + 1
    rows[i] = "1" + rows[i][1:]                                             # one connectome count
    with pytest.raises(AssertionError, match="exact field"):
        S.compare("\n".join(rows), S.EXPECTED)


def test_the_tolerances_are_float32_eps_times_the_reduction_lengths_read_from_the_layout_and_the_code():
    """Recomputed here from the committed manifest, the stored answer and the page's SH order, not read back from the tool."""
    with open(os.path.join(S.LAYOUT, "manifest.json")) as f:
        m = json.load(f)
    n_seg = len(m["partitions"][S.CLASS]["segments"]); n_walkers = m["source"]["walk"]["n_walkers"]
    assert (n_seg, n_walkers) == (2, 32)
    n_meas = int(next(l.split()[1] for l in _stored().splitlines() if l.startswith("measurements ")))
    n_coef = (8 + 1) * (8 + 2) // 2
    eps = float(np.finfo(np.float32).eps)
    assert eps == 2.0 ** -23
    dwi_abs, peak_rel = S.derived_tolerances(n_meas)
    assert dwi_abs == eps * 3 * n_seg * n_walkers
    assert peak_rel == eps * (3 * n_seg * n_walkers + n_meas + n_coef)
    assert CROSS_HOST < dwi_abs and CROSS_HOST < peak_rel < 1e-3            # the cross-host difference is inside, a 1e-3 change is outside
