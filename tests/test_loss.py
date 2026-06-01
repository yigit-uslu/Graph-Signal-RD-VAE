"""Tests for the loss formula in GraphSignalVAE.loss."""

from __future__ import annotations

import pytest
import torch
from torch_geometric.loader import DataLoader

from gsvae.data.datasets import BandlimitedGraphSignalDataset
from gsvae.models import GraphSignalVAE


def _build(tmp_path, *, B=4, N=20, K=5, hidden=8, latent_dim=4, pool_ratio=0.2, p=1):
    ds = BandlimitedGraphSignalDataset(
        root=str(tmp_path),
        graph_name="sensor",
        graph_kwargs={"N": N, "seed": 0},
        K=K, n_samples=B * 2,
        signal_seed=42, split="train", subgraph_hop_radius=p,
    )
    model = GraphSignalVAE(
        in_channels=1, hidden=hidden, latent_dim=latent_dim, pool_ratio=pool_ratio,
        edge_index_p=ds.edge_index_p,
        edge_weight_p=ds.edge_weight_p,
        num_nodes_per_graph=ds.N,
    )
    loader = DataLoader(ds, batch_size=B, shuffle=False)
    return ds, model, next(iter(loader))


def test_loss_total_is_rec_plus_beta_feat(tmp_path):
    torch.manual_seed(0)
    _, model, batch = _build(tmp_path)
    x_rec, mu, logvar, score, _ = model(batch)
    for beta in [0.0, 0.5, 1.0, 3.0]:
        total, rec, feat = model.loss(batch, x_rec, mu, logvar, score, beta=beta)
        torch.testing.assert_close(total, rec + beta * feat, atol=1e-6, rtol=0)


def test_kl_zero_at_standard_normal(tmp_path):
    """If μ=0 and logσ²=0 (i.e., σ=1), per-node KL must be exactly 0."""
    torch.manual_seed(0)
    _, model, batch = _build(tmp_path)
    x_rec, mu, logvar, score, _ = model(batch)
    mu_zero = torch.zeros_like(mu)
    logvar_zero = torch.zeros_like(logvar)
    _, _, feat = model.loss(batch, x_rec, mu_zero, logvar_zero, score, beta=1.0)
    assert feat.abs().item() < 1e-6


def test_loss_feat_matches_closed_form(tmp_path):
    torch.manual_seed(0)
    _, model, batch = _build(tmp_path)
    x_rec, mu, logvar, score, _ = model(batch)
    _, _, feat = model.loss(batch, x_rec, mu, logvar, score, beta=1.0)
    # Closed-form per-node KL of N(μ, σ²) || N(0, I), summed over latent dim:
    expected_kl = 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar).sum(dim=-1)
    expected_feat = (score.squeeze() * expected_kl).mean()
    torch.testing.assert_close(feat, expected_feat, atol=1e-6, rtol=0)


def test_loss_rec_zero_at_perfect_reconstruction(tmp_path):
    torch.manual_seed(0)
    _, model, batch = _build(tmp_path)
    x_rec_perfect = batch.x.clone()
    _, mu, logvar, score, _ = model(batch)
    _, rec, _ = model.loss(batch, x_rec_perfect, mu, logvar, score, beta=1.0)
    assert rec.abs().item() < 1e-12


def test_doubling_score_doubles_feat_loss(tmp_path):
    """Verifies the p_v weighting: scaling score by 2 should scale loss_feat by 2."""
    torch.manual_seed(0)
    _, model, batch = _build(tmp_path)
    x_rec, mu, logvar, score, _ = model(batch)
    _, _, feat_orig = model.loss(batch, x_rec, mu, logvar, score, beta=1.0)
    _, _, feat_doubled = model.loss(batch, x_rec, mu, logvar, 2 * score, beta=1.0)
    torch.testing.assert_close(feat_doubled, 2 * feat_orig, atol=1e-5, rtol=1e-5)


def test_loss_finite(tmp_path):
    """Catch NaN/Inf in loss for nominal inputs."""
    torch.manual_seed(0)
    _, model, batch = _build(tmp_path)
    x_rec, mu, logvar, score, _ = model(batch)
    total, rec, feat = model.loss(batch, x_rec, mu, logvar, score, beta=1.0)
    assert torch.isfinite(total).item()
    assert torch.isfinite(rec).item()
    assert torch.isfinite(feat).item()
