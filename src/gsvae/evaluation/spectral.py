"""Pure NumPy/SciPy spectral-diagnostics primitives.

Used by the evaluation layer to compare the model's learned per-node
selection (`p̄_v`) against classical sampling theory predictions on the
graph's top-K Laplacian eigenvectors.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr


def spearman_alignment(p_bar: np.ndarray, leverage: np.ndarray) -> float:
    """Spearman rank correlation between learned selection scores and leverage.

    Returns 0.0 when either array is constant (no variance to rank against).
    Always returns a finite float (NaN-safe).
    """
    p = np.asarray(p_bar)
    l = np.asarray(leverage)
    if p.shape != l.shape:
        raise ValueError(f"shape mismatch: p_bar {p.shape} vs leverage {l.shape}")
    if p.std() == 0 or l.std() == 0:
        return 0.0
    rho, _ = spearmanr(p, l)
    return 0.0 if np.isnan(rho) else float(rho)


def jaccard_top_n(scores_a: np.ndarray, scores_b: np.ndarray, n: int) -> float:
    """Jaccard overlap of the top-n indices of two score arrays.

    `J = |S_a ∩ S_b| / |S_a ∪ S_b|`, in [0, 1].
    """
    a = np.asarray(scores_a)
    b = np.asarray(scores_b)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    if n <= 0:
        raise ValueError(f"n must be > 0, got {n}")
    n = min(n, a.size)
    s_a = set(np.argsort(a)[-n:].tolist())
    s_b = set(np.argsort(b)[-n:].tolist())
    union = s_a | s_b
    if not union:
        return 0.0
    return len(s_a & s_b) / len(union)


def sigma_min_coverage(U_K: np.ndarray, learned_set: np.ndarray) -> float:
    """`σ_min(U_K|_S)` — smallest singular value of the |S|×K submatrix.

    Quantifies whether `S` is a valid uniqueness set for K-bandlimited recovery
    (positive ⇒ recoverable; magnitude ⇒ conditioning).

    Returns 0.0 if `|S| < K` (the submatrix is rank-deficient by construction).
    """
    U = np.asarray(U_K)
    S = np.asarray(learned_set, dtype=int)
    K = U.shape[1]
    if S.size < K:
        return 0.0
    sub = U[S, :]
    sv = np.linalg.svd(sub, compute_uv=False)
    return float(sv[-1])


def per_eigenvector_mass(p_bar: np.ndarray, U_K: np.ndarray) -> np.ndarray:
    """Per-eigenvector contribution: `c_k = Σ_v p̄_v · u_k(v)²` for k=1..K.

    Returns array of shape (K,). Used for the "selection mass per eigenvector"
    bar chart in P3's spectral plotter and P4's plot 5/6 supplements.
    """
    p = np.asarray(p_bar)[:, None]                # (N, 1)
    U = np.asarray(U_K)                            # (N, K)
    return (p * (U ** 2)).sum(axis=0)              # (K,)
