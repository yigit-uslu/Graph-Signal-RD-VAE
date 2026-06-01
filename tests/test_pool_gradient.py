"""Critical test: gradient must flow through `score` into TopKPooling's
projection vector `pool.select.weight`, otherwise the encoder can't learn
to allocate rate via node selection — doc §6.5 prediction #5.
"""

from __future__ import annotations

import torch
from torch_geometric.loader import DataLoader

from gsvae.data.datasets import BandlimitedGraphSignalDataset
from gsvae.models import GraphSignalVAE


def _build(tmp_path, *, B=4, N=20, K=5):
    ds = BandlimitedGraphSignalDataset(
        root=str(tmp_path),
        graph_name="sensor",
        graph_kwargs={"N": N, "seed": 0},
        K=K, n_samples=B * 2,
        signal_seed=42, split="train",
    )
    model = GraphSignalVAE(
        in_channels=1, hidden=8, latent_dim=4, pool_ratio=0.2,
        edge_index_p=ds.edge_index_p,
        edge_weight_p=ds.edge_weight_p,
        num_nodes_per_graph=ds.N,
    )
    loader = DataLoader(ds, batch_size=B, shuffle=False)
    return ds, model, next(iter(loader))


def test_pool_select_weight_receives_gradient(tmp_path):
    """After loss.backward(), the pooling layer's projection vector
    `pool.select.weight` must have a non-trivial gradient."""
    torch.manual_seed(0)
    _, model, batch = _build(tmp_path)

    x_rec, mu, logvar, score, _ = model(batch)
    loss, _, _ = model.loss(batch, x_rec, mu, logvar, score, beta=1.0)
    loss.backward()

    pool_w = model.encoder.pool.select.weight
    assert pool_w.grad is not None, "pool.select.weight has no .grad attribute"
    assert torch.isfinite(pool_w.grad).all().item(), "pool gradient contains NaN/Inf"
    assert pool_w.grad.abs().sum().item() > 0, "pool gradient is identically zero"


def test_pool_gradient_responds_to_beta(tmp_path):
    """Doubling β should change the pool gradient (since L_feat depends on score
    and L_feat is scaled by β)."""
    torch.manual_seed(0)

    def _grad_at_beta(model, batch, beta):
        for p in model.parameters():
            if p.grad is not None:
                p.grad.zero_()
        x_rec, mu, logvar, score, _ = model(batch)
        loss, _, _ = model.loss(batch, x_rec, mu, logvar, score, beta=beta)
        loss.backward()
        return model.encoder.pool.select.weight.grad.detach().clone()

    _, model, batch = _build(tmp_path)
    g1 = _grad_at_beta(model, batch, beta=1.0)
    g2 = _grad_at_beta(model, batch, beta=2.0)
    assert not torch.allclose(g1, g2, atol=1e-7), (
        "pool gradient is independent of β — KL path through score is broken"
    )


def test_full_backward_finite(tmp_path):
    """Smoke check: every learnable parameter receives a finite gradient."""
    torch.manual_seed(0)
    _, model, batch = _build(tmp_path)
    x_rec, mu, logvar, score, _ = model(batch)
    loss, _, _ = model.loss(batch, x_rec, mu, logvar, score, beta=0.1)
    loss.backward()

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        assert param.grad is not None, f"no gradient on {name}"
        assert torch.isfinite(param.grad).all().item(), f"non-finite gradient on {name}"
