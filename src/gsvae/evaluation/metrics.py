"""Test-set evaluation metrics for the Graph-Signal VAE.

Implements the doc §6.3 quantities:

- `D(β)`: mean test reconstruction MSE, averaged over `n_z_samples` ε draws.
- `R(β)`: mean test `p_v · KL_v` (per retained-node, per-element mean — same
  averaging convention as `model.loss`).
- `R_MI`: `R - KL(q̄ ‖ p)`, with `q̄` estimated by moment-matching a diagonal
  Gaussian to the encoded means and variances on the test set.
- `MMD(q̄, N(0, I))`: RBF-kernel MMD with the median heuristic for bandwidth.
- Per-node selection statistics: empirical retention frequency, feature
  magnitudes, fraction-active.

All accumulators run in a single pass over the test set; per-node summaries
use the same `perm % N` aggregation pattern as P3's spectral plotter.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from gsvae.models import GraphSignalVAE


# ─────────────────────────────────────────────────────────────────────────────
# Core evaluation
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_one_model(
    model: GraphSignalVAE,
    test_loader: DataLoader,
    *,
    device: str = "cuda",
    n_z_samples: int = 50,
    mmd_n_samples: int = 1000,
    mmd_seed: int = 0,
) -> dict:
    """Compute the per-β test-set metrics in one pass.

    Returns a dict with keys:
        D                  — mean reconstruction MSE (per-element, ε-averaged)
        R                  — mean p_v · KL_v (matches `model.loss` convention)
        R_MI               — R − KL(q̄ ‖ p)
        kl_q_bar_to_prior  — KL(q̄ ‖ p), estimated via diag-Gaussian fit
        retention_freq     — (N,) empirical p̄_v
        mu_norm_mean       — (N,) E[‖μ_v‖²]
        feat_var_mean      — (N,) E[Σ_d σ_v(d)²]; combined with mu_norm
                              gives the "feature magnitude" used by Plot 4.
        kl_per_active_node — mean per-node KL conditioned on score > 0.5
        frac_active        — fraction of nodes with retention_freq > 0.5
        MMD                — biased RBF-kernel MMD² to N(0, I)
    """
    model.eval()
    device_obj = torch.device(device)
    N = int(test_loader.dataset.N)

    # Reconstruction accumulators
    rec_se_per_batch: list[float] = []
    batch_sizes: list[int] = []

    # KL accumulators (loss_feat-style mean: matches training's R)
    kl_weighted_sum = 0.0
    kl_weighted_count = 0

    # Active-node KL (score > 0.5)
    kl_active_sum = 0.0
    kl_active_count = 0

    # Per-node statistics — collect indices/weights, aggregate via bincount.
    orig_ids_chunks: list[np.ndarray] = []
    score_chunks: list[np.ndarray] = []
    mu_norm_chunks: list[np.ndarray] = []
    feat_var_chunks: list[np.ndarray] = []

    # Aggregate-posterior data
    mus_chunks: list[np.ndarray] = []
    logvars_chunks: list[np.ndarray] = []

    for batch in test_loader:
        batch = batch.to(device_obj)
        B = int(batch.num_graphs)
        edge_weight = getattr(batch, "edge_weight", None)

        # ---- Encode once (deterministic given x) ----
        mu, logvar, perm, score, _bp = model.encoder(
            batch.x, batch.edge_index, edge_weight, batch.batch,
        )

        # Per-node KL (closed-form Gaussian).
        kl_per_node = 0.5 * (
            mu.pow(2) + logvar.exp() - 1.0 - logvar
        ).sum(dim=-1)                                         # (B*N',)

        # KL weighted by score (matches model.loss `loss_feat`).
        score_flat = score.squeeze()
        kl_w = score_flat * kl_per_node
        kl_weighted_sum += kl_w.sum().item()
        kl_weighted_count += int(kl_w.numel())

        # Active-node KL.
        active_mask = score_flat > 0.5
        if active_mask.any():
            kl_active_sum += float(kl_per_node[active_mask].sum().item())
            kl_active_count += int(active_mask.sum().item())

        # Per-node stats: collect for later bincount aggregation.
        orig_ids_chunks.append((perm % N).cpu().numpy())
        score_chunks.append(score_flat.cpu().numpy())
        mu_norm_chunks.append(mu.pow(2).sum(dim=-1).cpu().numpy())
        feat_var_chunks.append(logvar.exp().sum(dim=-1).cpu().numpy())

        # For MMD / R_MI.
        mus_chunks.append(mu.cpu().numpy())
        logvars_chunks.append(logvar.cpu().numpy())

        # ---- Decode `n_z_samples` times for D estimate ----
        x_orig = batch.x
        mse_acc = 0.0
        for _ in range(n_z_samples):
            z = model.reparameterize(mu, logvar)
            x_rec = model.decoder(
                z, perm, batch.edge_index, edge_weight, batch.x.size(0),
            )
            mse_acc += float(((x_orig - x_rec) ** 2).mean().item())
        mse_acc /= n_z_samples
        rec_se_per_batch.append(mse_acc)
        batch_sizes.append(B)

    # ---- Aggregate per-node statistics ----
    orig_ids = np.concatenate(orig_ids_chunks)
    scores = np.concatenate(score_chunks)
    mu_norms = np.concatenate(mu_norm_chunks)
    feat_vars = np.concatenate(feat_var_chunks)

    n_test = sum(batch_sizes)
    p_count = np.bincount(orig_ids, minlength=N).astype(np.float64)
    p_score_sum = np.bincount(orig_ids, weights=scores, minlength=N)
    mu_norm_sum = np.bincount(orig_ids, weights=mu_norms, minlength=N)
    feat_var_sum = np.bincount(orig_ids, weights=feat_vars, minlength=N)

    retention_freq = p_count / max(n_test, 1)
    safe_count = np.where(p_count > 0, p_count, 1)
    mu_norm_mean = mu_norm_sum / safe_count
    feat_var_mean = feat_var_sum / safe_count

    # ---- D, R ----
    rec_se_per_batch = np.asarray(rec_se_per_batch)
    batch_sizes_arr = np.asarray(batch_sizes, dtype=np.float64)
    D = float(np.average(rec_se_per_batch, weights=batch_sizes_arr))
    R = kl_weighted_sum / max(kl_weighted_count, 1)

    # ---- R_MI = R − KL(q̄ ‖ p) ----
    mus_flat = np.concatenate(mus_chunks, axis=0)               # (n_total, latent_dim)
    logvars_flat = np.concatenate(logvars_chunks, axis=0)
    q_bar_mean, q_bar_var = fit_aggregate_gaussian(mus_flat, logvars_flat)
    kl_q_bar = kl_diag_gaussian_to_standard(q_bar_mean, q_bar_var)
    R_MI = R - kl_q_bar

    # ---- MMD(q̄, N(0, I)) ----
    rng = np.random.default_rng(mmd_seed)
    n_for_mmd = min(mmd_n_samples, mus_flat.shape[0])
    sample_idx = rng.choice(mus_flat.shape[0], size=n_for_mmd, replace=False)
    # Sample one z per row to approximate q(z|x), giving samples from q̄(z).
    eps = rng.standard_normal(size=mus_flat[sample_idx].shape).astype(np.float32)
    z_samples = mus_flat[sample_idx] + np.exp(0.5 * logvars_flat[sample_idx]) * eps
    prior_samples = rng.standard_normal(size=z_samples.shape).astype(np.float32)
    mmd = compute_mmd_rbf(z_samples, prior_samples)

    return {
        "D": D,
        "R": R,
        "R_MI": float(R_MI),
        "kl_q_bar_to_prior": float(kl_q_bar),
        "retention_freq": retention_freq,
        "mu_norm_mean": mu_norm_mean,
        "feat_var_mean": feat_var_mean,
        "kl_per_active_node": (
            kl_active_sum / max(kl_active_count, 1) if kl_active_count > 0 else 0.0
        ),
        "frac_active": float((retention_freq > 0.5).mean()),
        "MMD": float(mmd),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Aggregate-posterior helpers
# ─────────────────────────────────────────────────────────────────────────────

def fit_aggregate_gaussian(
    mus: np.ndarray, logvars: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Moment-match a diagonal Gaussian to `q̄(z) = E_x[q(z|x)]`.

    `E[z]   = E[μ]`
    `Var[z] = E[σ²] + Var[μ]`   (law of total variance, diag-only)
    """
    if mus.shape != logvars.shape:
        raise ValueError(f"shape mismatch: mus {mus.shape} vs logvars {logvars.shape}")
    if mus.ndim != 2:
        raise ValueError(f"expected 2D arrays, got mus.shape = {mus.shape}")
    mean = mus.mean(axis=0)
    var = np.exp(logvars).mean(axis=0) + mus.var(axis=0)
    return mean, var


def kl_diag_gaussian_to_standard(mean: np.ndarray, var: np.ndarray) -> float:
    """Closed-form KL(N(mean, diag(var)) ‖ N(0, I)). Returns nats."""
    var = np.asarray(var, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    var = np.maximum(var, 1e-12)                   # numerical floor
    return float(0.5 * np.sum(mean ** 2 + var - 1.0 - np.log(var)))


# ─────────────────────────────────────────────────────────────────────────────
# MMD
# ─────────────────────────────────────────────────────────────────────────────

def compute_mmd_rbf(
    X: np.ndarray, Y: np.ndarray, *, bandwidth: Optional[float] = None,
) -> float:
    """Biased RBF-kernel MMD² estimator. Median heuristic for bandwidth.

    `MMD² = E[k(x, x')] + E[k(y, y')] − 2 E[k(x, y)]` with
    `k(a, b) = exp(−‖a − b‖² / (2 · bandwidth))`.
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if X.ndim != 2 or Y.ndim != 2:
        raise ValueError(f"expected 2D, got X.shape={X.shape}, Y.shape={Y.shape}")
    if X.shape[1] != Y.shape[1]:
        raise ValueError(f"feature-dim mismatch: {X.shape[1]} vs {Y.shape[1]}")

    XY = np.concatenate([X, Y], axis=0)
    diffs = XY[:, None, :] - XY[None, :, :]                 # (n+m, n+m, d)
    sq = np.sum(diffs ** 2, axis=-1)                        # (n+m, n+m)

    if bandwidth is None:
        med = np.median(sq[sq > 0]) if np.any(sq > 0) else 1.0
        bandwidth = float(med) if med > 1e-12 else 1.0

    K = np.exp(-sq / (2.0 * bandwidth))
    nx, ny = X.shape[0], Y.shape[0]
    Kxx = K[:nx, :nx].mean()
    Kyy = K[nx:, nx:].mean()
    Kxy = K[:nx, nx:].mean()
    return float(Kxx + Kyy - 2.0 * Kxy)
