"""The hosted acceptance refuses an all-zero connectivity matrix by name (the check runs on CPU against fake answers)."""
import ast
import os

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
sys.path.insert(0, os.path.join(ROOT, "tools"))
import acceptance_checks as C  # noqa: E402


def _matrix(n=16, pairs=()):
    M = np.zeros((n, n))
    for i, j, c in pairs:
        M[i, j] = M[j, i] = c
    return M


def test_an_all_zero_matrix_is_refused_by_name():
    with pytest.raises(AssertionError, match="acceptance_matrix_all_zero"):
        C.require_matrix_not_all_zero(_matrix(), 10310)


def test_a_matrix_with_only_a_diagonal_is_refused_by_name():
    M = _matrix(); M[3, 3] = 5
    with pytest.raises(AssertionError, match="acceptance_matrix_all_zero"):
        C.require_matrix_not_all_zero(M, 10310)


def test_a_non_zero_matrix_passes_and_returns_the_counted_connections():
    assert C.require_matrix_not_all_zero(_matrix(pairs=[(0, 1, 7), (2, 5, 3)]), 100) == 10


def test_more_counted_connections_than_streamlines_is_refused():
    with pytest.raises(AssertionError, match="acceptance_matrix_all_zero"):
        C.require_matrix_not_all_zero(_matrix(pairs=[(0, 1, 7)]), 5)


def test_the_hosted_tool_applies_the_check_to_every_answer_it_gets():
    """The check is called inside the per-call loop of tools/hosted_four_calls.py, on the answer's matrix."""
    tree = ast.parse(open(os.path.join(ROOT, "tools", "hosted_four_calls.py")).read())
    loops = [n for n in ast.walk(tree) if isinstance(n, ast.For) and any(
        isinstance(c, ast.Attribute) and c.attr == "run_pipeline" for c in ast.walk(n))]
    assert loops, "no per-call loop found"
    called = [c for n in loops for c in ast.walk(n) if isinstance(c, ast.Call) and getattr(c.func, "attr", "") == "require_matrix_not_all_zero"]
    assert called, "the per-call loop does not check the matrix"
