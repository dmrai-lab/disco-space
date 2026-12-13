"""Checks the hosted acceptance applies to the answer the Space's request path returns (no torch, no page: plain numpy)."""
import numpy as np

REFUSAL = "acceptance_matrix_all_zero"


def require_matrix_not_all_zero(matrix, n_streamlines):
    """Refuse (``AssertionError`` naming ``acceptance_matrix_all_zero``) an answer whose connectivity matrix is trivial.

    The matrix is the symmetrised region-by-region streamline-count matrix with a zero diagonal. The condition, exactly:
    it is square and finite; at least one off-diagonal entry is > 0; it is symmetric, so its entries sum to twice the
    upper triangle's sum (the counted connections); and that count is at most ``n_streamlines`` (each streamline is
    counted at most once; those that do not join two regions are not counted, so equality is not expected).
    Returns the counted connections."""
    M = np.asarray(matrix, dtype=float)
    assert M.ndim == 2 and M.shape[0] == M.shape[1], f"{REFUSAL}: the matrix is not square ({M.shape})"
    assert np.isfinite(M).all(), f"{REFUSAL}: the matrix has non-finite entries"
    off = M - np.diag(np.diag(M))
    assert (off > 0).any(), f"{REFUSAL}: no off-diagonal entry of the {M.shape[0]}x{M.shape[0]} matrix is > 0 ({int(n_streamlines)} streamlines)"
    assert np.allclose(off, off.T), f"{REFUSAL}: the matrix is not symmetric"
    counted = float(np.triu(off, 1).sum())
    assert counted <= float(n_streamlines), f"{REFUSAL}: {counted:g} counted connections exceed the {int(n_streamlines)} streamlines"
    return counted
