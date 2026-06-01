"""Tests for `gsvae.evaluation.metrics`."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from torch_geometric.loader import DataLoader

from gsvae.data.datasets import BandlimitedGraphSignalDataset
from gsvae.evaluation.metrics import (
    compute_mmd_rbf,
    evaluate_one_model,
    fit_aggregate_gaussian,
    kl_diag_gaussian_to_standard,
)
from gsvae.models import GraphSignalVAE


# ─────────────────────────────────────────────────────────────────────────────
# fit_aggregate_gaussian
# ─────────────────────────────────────────────────────────────────────────────

def test_fit_aggregate_gaussian_law_of_total_variance():
    """For mus drawn from N(0,1) and σ²=1 fixed, q̄ should have variance ≈ 2."""
    rng = np.random.default_rng(0)
    n, d = 5000, 3
    mus = rng.standard_normal((n, d))
    logvars = np.zeros((n, d))                  # σ² = 1
    mean, var = fit_aggregate_gaussian(mus, logvars)
    assert mean.shape == (d,)
    assert var.shape == (d,)
    np.testing.assert_allclose(mean, 0.0, atol=0.05)
    np.testing.assert_allclose(var, 2.0, atol=0.05)


def test_fit_aggregate_gaussian_shape_mismatch():
    with pytest.raises(ValueError, match="shape mismatch"):
        fit_aggregate_gaussian(np.zeros((10, 3)), np.zeros((10, 4)))


def test_kl_diag_gaussian_to_standard_zero_at_prior():
    """KL(N(0, I) || N(0, I)) = 0."""
    mean = np.zeros(5)
    var = np.ones(5)
    assert kl_diag_gaussian_to_standard(mean, var) == pytest.approx(0.0, abs=1e-9)


def test_kl_diag_gaussian_known_value():
    """KL(N(0, σ²) || N(0, 1)) = 0.5 · (σ² − 1 − log σ²) per dim."""
    mean = np.zeros(2)
    var = np.array([4.0, 4.0])
    expected_per_dim = 0.5 * (4.0 - 1.0 - np.log(4.0))
    expected_total = 2 * expected_per_dim
    got = kl_diag_gaussian_to_standard(mean, var)
    assert got == pytest.approx(expected_total, abs=1e-9)


# ─────────────────────────────────────────────────────────────────────────────
# compute_mmd_rbf
# ─────────────────────────────────────────────────────────────────────────────

def test_mmd_zero_at_self():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, 4))
    mmd = compute_mmd_rbf(X, X)
    assert abs(mmd) < 1e-12      # exactly 0 by construction


def test_mmd_positive_for_distinct_distributions():
    """MMD²(N(0, I), N(5, I)) should be substantially > 0."""
    rng = np.random.default_rng(1)
    X = rng.standard_normal((300, 3))
    Y = 5.0 + rng.standard_normal((300, 3))
    mmd = compute_mmd_rbf(X, Y)
    assert mmd > 0.05            # easily distinguishable


def test_mmd_small_for_same_distribution():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((300, 3))
    Y = rng.standard_normal((300, 3))
    mmd = compute_mmd_rbf(X, Y)
    assert mmd < 0.05


def test_mmd_dimension_mismatch_raises():
    with pytest.raises(ValueError, match="feature-dim mismatch"):
        compute_mmd_rbf(np.zeros((10, 3)), np.zeros((10, 4)))


# ─────────────────────────────────────────────────────────────────────────────
# evaluate_one_model — end-to-end on tiny config
# ─────────────────────────────────────────────────────────────────────────────

def _build_model_and_loader(tmp_path, n_test=12):
    ds = BandlimitedGraphSignalDataset(
        root=str(tmp_path / "ds"),
        graph_name="sensor", graph_kwargs={"N": 20, "seed": 0},
        K=5, n_samples=n_test, signal_seed=42, split="test",
        subgraph_hop_radius=1,
    )
    model = GraphSignalVAE(
        in_channels=1, hidden=8, latent_dim=4, pool_ratio=0.2,
        edge_index_p=ds.edge_index_p, edge_weight_p=ds.edge_weight_p,
        num_nodes_per_graph=ds.N,
    )
    loader = DataLoader(ds, batch_size=4, shuffle=False)
    return model, loader, ds


def test_evaluate_one_model_returns_expected_keys(tmp_path):
    torch.manual_seed(0)
    model, loader, _ = _build_model_and_loader(tmp_path)
    metrics = evaluate_one_model(
        model, loader, device="cpu", n_z_samples=4, mmd_n_samples=20,
    )
    expected = {
        "D", "R", "R_MI", "kl_q_bar_to_prior",
        "retention_freq", "mu_norm_mean", "feat_var_mean",
        "kl_per_active_node", "frac_active", "MMD",
    }
    assert set(metrics.keys()) == expected


def test_evaluate_one_model_shapes_and_finiteness(tmp_path):
    torch.manual_seed(0)
    model, loader, ds = _build_model_and_loader(tmp_path)
    metrics = evaluate_one_model(
        model, loader, device="cpu", n_z_samples=4, mmd_n_samples=20,
    )
    assert metrics["retention_freq"].shape == (ds.N,)
    assert metrics["mu_norm_mean"].shape == (ds.N,)
    assert metrics["feat_var_mean"].shape == (ds.N,)
    for k in ["D", "R", "R_MI", "kl_q_bar_to_prior", "MMD",
              "frac_active", "kl_per_active_node"]:
        v = metrics[k]
        assert math.isfinite(v), f"non-finite {k} = {v}"


def test_evaluate_one_model_retention_freq_in_range(tmp_path):
    torch.manual_seed(0)
    model, loader, _ = _build_model_and_loader(tmp_path)
    metrics = evaluate_one_model(
        model, loader, device="cpu", n_z_samples=4, mmd_n_samples=20,
    )
    rf = metrics["retention_freq"]
    assert (rf >= 0).all() and (rf <= 1).all()


def test_evaluate_one_model_R_matches_loss_feat(tmp_path):
    """`metrics['R']` should equal `loss_feat` averaged over the test set."""
    torch.manual_seed(0)
    model, loader, _ = _build_model_and_loader(tmp_path)
    metrics = evaluate_one_model(
        model, loader, device="cpu", n_z_samples=2, mmd_n_samples=20,
    )

    # Recompute manually with the model's loss path.
    model.eval()
    feats = []
    with torch.no_grad():
        for batch in loader:
            x_rec, mu, logvar, score, _ = model(batch)
            _, _, feat = model.loss(batch, x_rec, mu, logvar, score, beta=0.0)
            feats.append(feat.item())
    expected_R = float(np.mean(feats))
    assert metrics["R"] == pytest.approx(expected_R, abs=1e-3)
