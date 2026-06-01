"""Tests for `gsvae.data.signals.bandlimited`."""

from __future__ import annotations

import numpy as np
import pytest

from gsvae.data.signals import bandlimited


def _orthonormal_basis(N: int, K: int, seed: int = 0) -> np.ndarray:
    """Build an N×K orthonormal matrix (columns ⊥, ‖·‖=1) for testing."""
    rng = np.random.default_rng(seed)
    M = rng.standard_normal(size=(N, K))
    Q, _ = np.linalg.qr(M)
    return Q.astype(np.float32)


def test_shape_and_dtype():
    U_K = _orthonormal_basis(N=20, K=5)
    X = bandlimited(U_K, n_samples=7, rng=np.random.default_rng(0))
    assert X.shape == (7, 20)
    assert X.dtype == np.float32


def test_lies_in_span_of_U_K():
    """Each generated signal projects onto span(U_K) with ~zero residual."""
    U_K = _orthonormal_basis(N=20, K=5)
    X = bandlimited(U_K, n_samples=10, rng=np.random.default_rng(0))
    # U_K is orthonormal so the projector is U_K U_K^T.
    P = U_K @ U_K.T
    residual = X - X @ P.T
    assert np.linalg.norm(residual) < 1e-4


def test_reproducible_for_same_seed():
    U_K = _orthonormal_basis(N=20, K=5)
    X_a = bandlimited(U_K, n_samples=3, rng=np.random.default_rng(42))
    X_b = bandlimited(U_K, n_samples=3, rng=np.random.default_rng(42))
    np.testing.assert_array_equal(X_a, X_b)


def test_different_seeds_produce_different_signals():
    U_K = _orthonormal_basis(N=20, K=5)
    X_a = bandlimited(U_K, n_samples=3, rng=np.random.default_rng(1))
    X_b = bandlimited(U_K, n_samples=3, rng=np.random.default_rng(2))
    assert not np.allclose(X_a, X_b)


def test_validates_n_samples():
    U_K = _orthonormal_basis(N=20, K=5)
    with pytest.raises(ValueError, match="n_samples"):
        bandlimited(U_K, n_samples=0, rng=np.random.default_rng(0))


def test_validates_K_at_least_one():
    empty_basis = np.zeros((20, 0), dtype=np.float32)
    with pytest.raises(ValueError, match="K"):
        bandlimited(empty_basis, n_samples=3, rng=np.random.default_rng(0))


def test_validates_2d_input():
    with pytest.raises(ValueError, match="2D"):
        bandlimited(
            np.zeros(20, dtype=np.float32),
            n_samples=3,
            rng=np.random.default_rng(0),
        )
