"""Tests for `gsvae.evaluation.spectral`."""

from __future__ import annotations

import numpy as np
import pytest

from gsvae.evaluation.spectral import (
    jaccard_top_n,
    per_eigenvector_mass,
    sigma_min_coverage,
    spearman_alignment,
)


# ─────────────────────────────────────────────────────────────────────────────
# spearman_alignment
# ─────────────────────────────────────────────────────────────────────────────

def test_spearman_perfect_monotone_correlation():
    a = np.linspace(0, 1, 50)
    b = a ** 2 + 0.01      # strictly monotonic in a
    assert spearman_alignment(a, b) == pytest.approx(1.0, abs=1e-9)


def test_spearman_perfect_anticorrelation():
    a = np.linspace(0, 1, 50)
    b = -a + 5.0
    assert spearman_alignment(a, b) == pytest.approx(-1.0, abs=1e-9)


def test_spearman_constant_inputs_returns_zero():
    a = np.zeros(20)
    b = np.linspace(0, 1, 20)
    assert spearman_alignment(a, b) == 0.0
    assert spearman_alignment(b, a) == 0.0


def test_spearman_shape_mismatch_raises():
    with pytest.raises(ValueError, match="shape mismatch"):
        spearman_alignment(np.zeros(5), np.zeros(7))


# ─────────────────────────────────────────────────────────────────────────────
# jaccard_top_n
# ─────────────────────────────────────────────────────────────────────────────

def test_jaccard_full_overlap():
    a = np.array([1, 2, 3, 4, 5])
    assert jaccard_top_n(a, a, n=3) == 1.0


def test_jaccard_zero_overlap():
    # top-2 of a is {3, 4}; top-2 of b is {0, 1}.
    a = np.array([0.0, 0.0, 0.0, 1.0, 2.0])
    b = np.array([2.0, 1.0, 0.0, 0.0, 0.0])
    assert jaccard_top_n(a, b, n=2) == 0.0


def test_jaccard_partial_overlap():
    # top-3 of a is {3, 4, 5}; top-3 of b is {2, 4, 5}; intersection {4, 5} (size 2);
    # union {2, 3, 4, 5} (size 4); J = 2/4 = 0.5.
    a = np.array([0.0, 0.1, 0.2, 1.0, 2.0, 3.0])
    b = np.array([0.0, 0.1, 1.5, 0.2, 2.0, 3.0])
    assert jaccard_top_n(a, b, n=3) == 0.5


def test_jaccard_n_must_be_positive():
    with pytest.raises(ValueError, match="n must be > 0"):
        jaccard_top_n(np.zeros(5), np.zeros(5), n=0)


# ─────────────────────────────────────────────────────────────────────────────
# sigma_min_coverage
# ─────────────────────────────────────────────────────────────────────────────

def test_sigma_min_full_rank_orthonormal_submatrix():
    """Identity rows ⇒ submatrix is identity ⇒ σ_min = 1.0."""
    K = 4
    U = np.eye(10, K)
    S = np.array([0, 1, 2, 3])
    assert sigma_min_coverage(U, S) == pytest.approx(1.0, abs=1e-9)


def test_sigma_min_rank_deficient_set_too_small():
    """If |S| < K, submatrix is rank-deficient. We return 0.0 by convention."""
    U = np.random.default_rng(0).standard_normal((20, 5))
    S = np.array([0, 1, 2])     # |S|=3 < K=5
    assert sigma_min_coverage(U, S) == 0.0


def test_sigma_min_well_chosen_set_is_positive():
    rng = np.random.default_rng(1)
    Q, _ = np.linalg.qr(rng.standard_normal((20, 5)))   # 20x5 orthonormal-cols
    S = np.array([0, 5, 10, 15, 19])
    sm = sigma_min_coverage(Q, S)
    assert sm > 0.0


# ─────────────────────────────────────────────────────────────────────────────
# per_eigenvector_mass
# ─────────────────────────────────────────────────────────────────────────────

def test_per_eigenvector_mass_uniform_p_bar_equals_mean_p():
    """For unit-norm columns of U_K and uniform p̄ = c, c_k = c · 1 = c."""
    rng = np.random.default_rng(0)
    Q, _ = np.linalg.qr(rng.standard_normal((30, 5)))
    p = np.full(30, 0.2)
    c = per_eigenvector_mass(p, Q)
    assert c.shape == (5,)
    assert np.allclose(c, 0.2, atol=1e-9)


def test_per_eigenvector_mass_concentrated_p_bar():
    """If p̄ is supported on a single node, c_k = u_k(v)²."""
    rng = np.random.default_rng(1)
    Q, _ = np.linalg.qr(rng.standard_normal((10, 4)))
    v = 3
    p = np.zeros(10)
    p[v] = 1.0
    c = per_eigenvector_mass(p, Q)
    expected = Q[v, :] ** 2
    np.testing.assert_allclose(c, expected, atol=1e-9)
