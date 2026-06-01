"""Forward-pass shape and dtype tests for GraphSignalVAE."""

from __future__ import annotations

import pytest
import torch
from torch_geometric.loader import DataLoader

from gsvae.data.datasets import BandlimitedGraphSignalDataset
from gsvae.models import GraphSignalVAE


GRAPH_PARAMS = [
    pytest.param("sensor", {"N": 20, "seed": 0}, id="sensor"),
    pytest.param("nngraph_knn", {"N": 20, "k": 4, "seed": 0}, id="nngraph_knn"),
]


def _build_ds_and_model(tmp_path, graph_name, graph_kwargs, *, p=1, batch_size=4,
                        K=5, hidden=8, latent_dim=4, pool_ratio=0.2):
    ds = BandlimitedGraphSignalDataset(
        root=str(tmp_path),
        graph_name=graph_name,
        graph_kwargs=graph_kwargs,
        K=K,
        n_samples=batch_size * 2,    # at least one full batch
        signal_seed=42,
        split="train",
        subgraph_hop_radius=p,
    )
    model = GraphSignalVAE(
        in_channels=1,
        hidden=hidden,
        latent_dim=latent_dim,
        pool_ratio=pool_ratio,
        edge_index_p=ds.edge_index_p,
        edge_weight_p=ds.edge_weight_p,
        num_nodes_per_graph=ds.N,
    )
    return ds, model


@pytest.mark.parametrize("graph_name,graph_kwargs", GRAPH_PARAMS)
def test_forward_shapes(tmp_path, graph_name, graph_kwargs):
    torch.manual_seed(0)
    B = 4
    N = graph_kwargs["N"]
    pool_ratio = 0.2
    latent_dim = 4
    N_prime = int(N * pool_ratio)

    ds, model = _build_ds_and_model(
        tmp_path, graph_name, graph_kwargs,
        batch_size=B, latent_dim=latent_dim, pool_ratio=pool_ratio,
    )
    loader = DataLoader(ds, batch_size=B, shuffle=False)
    batch = next(iter(loader))

    x_rec, mu, logvar, score, perm = model(batch)

    # Reconstruction at full graph scale
    assert x_rec.shape == (B * N, 1)
    assert x_rec.dtype == torch.float32

    # Bottleneck: B graphs × N' retained nodes per graph
    assert mu.shape == (B * N_prime, latent_dim)
    assert logvar.shape == (B * N_prime, latent_dim)

    # TopK outputs
    assert perm.shape == (B * N_prime,)
    assert perm.dtype == torch.long
    assert int(perm.min()) >= 0
    assert int(perm.max()) < B * N

    assert score.shape == (B * N_prime,)
    assert score.dtype == torch.float32
    assert (score >= 0).all() and (score <= 1).all()


def test_pool_ratio_05_yields_half_retained(tmp_path):
    """Sanity check that pool_ratio actually controls the retained count."""
    torch.manual_seed(0)
    B = 2
    N = 20
    ratio = 0.5
    ds, model = _build_ds_and_model(
        tmp_path, "sensor", {"N": N, "seed": 0},
        batch_size=B, pool_ratio=ratio,
    )
    loader = DataLoader(ds, batch_size=B, shuffle=False)
    batch = next(iter(loader))
    _, mu, _, _, _ = model(batch)
    assert mu.shape[0] == B * int(N * ratio)


def test_higher_p_yields_more_subgraph_edges(tmp_path):
    """At p=2 the post-pool subgraph should have at least as many edges as at p=1.

    We exercise the encoder's _extract_subgraph by counting edges produced for
    the same perm under different p settings.
    """
    torch.manual_seed(0)
    B = 4
    ds_p1, model_p1 = _build_ds_and_model(
        tmp_path / "p1", "sensor", {"N": 20, "seed": 0}, p=1, batch_size=B,
    )
    # Build a model_p2 using the SAME perm path: same dataset signals, but
    # different precomputed edge_index_p inside the model.
    ds_p2 = BandlimitedGraphSignalDataset(
        root=str(tmp_path / "p2"),
        graph_name="sensor", graph_kwargs={"N": 20, "seed": 0},
        K=5, n_samples=B * 2, signal_seed=42, split="train",
        subgraph_hop_radius=2,
    )
    model_p2 = GraphSignalVAE(
        in_channels=1, hidden=8, latent_dim=4, pool_ratio=0.2,
        edge_index_p=ds_p2.edge_index_p,
        edge_weight_p=ds_p2.edge_weight_p,
        num_nodes_per_graph=ds_p2.N,
    )

    loader = DataLoader(ds_p1, batch_size=B, shuffle=False)
    batch = next(iter(loader))

    # Force both models to produce the same perm by copying pool weights.
    model_p2.encoder.pool.load_state_dict(model_p1.encoder.pool.state_dict())
    for k, v in model_p1.encoder.enc1.state_dict().items():
        model_p2.encoder.enc1.state_dict()[k].copy_(v)
    for k, v in model_p1.encoder.enc2.state_dict().items():
        model_p2.encoder.enc2.state_dict()[k].copy_(v)

    # Run encoder up through subgraph extraction by reproducing the steps
    edge_index = batch.edge_index
    edge_weight = batch.edge_weight
    batch_idx = batch.batch
    with torch.no_grad():
        h = model_p1.encoder.enc1(batch.x, edge_index, edge_weight).relu()
        h = model_p1.encoder.enc2(h, edge_index, edge_weight).relu()
        _, _, _, _, perm, _ = model_p1.encoder.pool(
            h, edge_index, edge_attr=edge_weight, batch=batch_idx
        )
        ei_p1, _ = model_p1.encoder._extract_subgraph(perm, batch_idx)
        ei_p2, _ = model_p2.encoder._extract_subgraph(perm, batch_idx)

    assert ei_p2.shape[1] >= ei_p1.shape[1]


def test_score_is_in_unit_interval_across_seeds(tmp_path):
    """Doc's spike-and-slab interpretation requires p_v in [0, 1].

    PyG's TopKPooling default `nonlinearity='tanh'` yields scores in [-1, 1],
    making `loss_feat = score * KL` negative for some nodes — meaningless as
    a 'selection probability'. Encoder must pass `nonlinearity='sigmoid'`.
    """
    for seed in [0, 1, 7, 42, 137]:
        torch.manual_seed(seed)
        _, model = _build_ds_and_model(
            tmp_path / f"s{seed}", "sensor", {"N": 20, "seed": 0},
        )
        loader = DataLoader(
            BandlimitedGraphSignalDataset(
                root=str(tmp_path / f"ds_{seed}"),
                graph_name="sensor", graph_kwargs={"N": 20, "seed": 0},
                K=5, n_samples=8, signal_seed=42, split="train",
            ),
            batch_size=4, shuffle=False,
        )
        batch = next(iter(loader))
        _, _, _, score, _ = model(batch)
        assert (score >= 0).all() and (score <= 1).all(), (
            f"score out of [0,1] at seed {seed}: "
            f"range=[{score.min().item():.4f}, {score.max().item():.4f}]"
        )


def test_z_dimensionality_matches_latent_dim(tmp_path):
    """The reparameterized z should be (B*N', latent_dim)."""
    torch.manual_seed(0)
    B = 2
    latent_dim = 7
    ds, model = _build_ds_and_model(
        tmp_path, "sensor", {"N": 20, "seed": 0},
        batch_size=B, latent_dim=latent_dim,
    )
    loader = DataLoader(ds, batch_size=B, shuffle=False)
    batch = next(iter(loader))
    _, mu, logvar, _, _ = model(batch)
    z = model.reparameterize(mu, logvar)
    assert z.shape == mu.shape == (B * 4, latent_dim)
