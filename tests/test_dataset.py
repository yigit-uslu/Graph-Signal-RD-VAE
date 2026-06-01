"""Tests for `gsvae.data.datasets.BandlimitedGraphSignalDataset`."""

from __future__ import annotations

import pytest
import torch

from gsvae.data.datasets import BandlimitedGraphSignalDataset

# Two graph builders × small kwargs, exercised by parametrized tests
# wherever both should behave equivalently.
GRAPH_PARAMS = [
    pytest.param("sensor", {"N": 20, "seed": 0}, id="sensor"),
    pytest.param("nngraph_knn", {"N": 20, "k": 4, "seed": 0}, id="nngraph_knn"),
]


def _make_dataset(
    tmp_path,
    *,
    graph_name="sensor",
    graph_kwargs=None,
    K=5,
    n_samples=10,
    split="train",
    signal_seed=42,
    subdir="ds",
):
    if graph_kwargs is None:
        graph_kwargs = {"N": 20, "seed": 0}
    return BandlimitedGraphSignalDataset(
        root=str(tmp_path / subdir),
        graph_name=graph_name,
        graph_kwargs=graph_kwargs,
        K=K,
        n_samples=n_samples,
        signal_seed=signal_seed,
        split=split,
    )


@pytest.mark.parametrize("graph_name,graph_kwargs", GRAPH_PARAMS)
def test_length_and_data_shapes(tmp_path, graph_name, graph_kwargs):
    n_samples = 7
    K = 5
    ds = _make_dataset(
        tmp_path, graph_name=graph_name, graph_kwargs=graph_kwargs,
        K=K, n_samples=n_samples,
    )
    assert len(ds) == n_samples

    data = ds[0]
    N = graph_kwargs["N"]
    assert data.x.shape == (N, 1)
    assert data.x.dtype == torch.float32
    assert data.edge_index.dim() == 2
    assert data.edge_index.shape[0] == 2
    assert data.edge_index.dtype == torch.long
    assert data.num_nodes == N


@pytest.mark.parametrize("graph_name,graph_kwargs", GRAPH_PARAMS)
def test_graph_level_attrs(tmp_path, graph_name, graph_kwargs):
    K = 5
    ds = _make_dataset(
        tmp_path, graph_name=graph_name, graph_kwargs=graph_kwargs, K=K,
    )
    N = graph_kwargs["N"]
    assert ds.U_K.shape == (N, K)
    assert ds.eigenvalues.shape == (N,)
    assert ds.leverage.shape == (N,)
    assert ds.U_K.dtype == torch.float32
    assert ds.leverage.dtype == torch.float32


@pytest.mark.parametrize("graph_name,graph_kwargs", GRAPH_PARAMS)
def test_leverage_matches_definition(tmp_path, graph_name, graph_kwargs):
    """leverage[v] == sum_k U_K[v, k]^2 (Anis-Gadde-Ortega leverage scores)."""
    K = 5
    ds = _make_dataset(
        tmp_path, graph_name=graph_name, graph_kwargs=graph_kwargs, K=K,
    )
    expected = (ds.U_K ** 2).sum(dim=1)
    torch.testing.assert_close(ds.leverage, expected)


@pytest.mark.parametrize("graph_name,graph_kwargs", GRAPH_PARAMS)
def test_signals_lie_in_span_of_U_K(tmp_path, graph_name, graph_kwargs):
    """End-to-end: every dataset sample is genuinely K-bandlimited."""
    K = 5
    ds = _make_dataset(
        tmp_path, graph_name=graph_name, graph_kwargs=graph_kwargs, K=K,
    )
    P = ds.U_K @ ds.U_K.T  # projector onto span(U_K)
    for i in range(len(ds)):
        x = ds[i].x.squeeze(-1)            # (N,)
        residual = x - P @ x
        assert residual.norm().item() < 1e-3


def test_splits_have_distinct_signals(tmp_path):
    """Same graph + same signal_seed, different splits → different first sample."""
    common = dict(
        graph_name="sensor",
        graph_kwargs={"N": 20, "seed": 0},
        K=5,
        n_samples=3,
        signal_seed=42,
    )
    ds_train = BandlimitedGraphSignalDataset(
        root=str(tmp_path / "train"), split="train", **common
    )
    ds_val = BandlimitedGraphSignalDataset(
        root=str(tmp_path / "val"), split="val", **common
    )
    ds_test = BandlimitedGraphSignalDataset(
        root=str(tmp_path / "test"), split="test", **common
    )
    assert not torch.allclose(ds_train[0].x, ds_val[0].x)
    assert not torch.allclose(ds_val[0].x, ds_test[0].x)
    assert not torch.allclose(ds_train[0].x, ds_test[0].x)


def test_same_split_same_seed_reproducible(tmp_path):
    ds_a = _make_dataset(tmp_path, subdir="a", n_samples=3, signal_seed=7)
    ds_b = _make_dataset(tmp_path, subdir="b", n_samples=3, signal_seed=7)
    for i in range(len(ds_a)):
        torch.testing.assert_close(ds_a[i].x, ds_b[i].x)


def test_cache_filename_depends_on_K(tmp_path):
    ds_K5 = _make_dataset(tmp_path, subdir="K5", K=5)
    ds_K7 = _make_dataset(tmp_path, subdir="K7", K=7)
    assert ds_K5.processed_file_names[0] != ds_K7.processed_file_names[0]


def test_cache_filename_depends_on_signal_seed(tmp_path):
    ds_s1 = _make_dataset(tmp_path, subdir="s1", signal_seed=1)
    ds_s2 = _make_dataset(tmp_path, subdir="s2", signal_seed=2)
    assert ds_s1.processed_file_names[0] != ds_s2.processed_file_names[0]


def test_validates_K_le_N(tmp_path):
    with pytest.raises(ValueError, match="K must be <= N"):
        BandlimitedGraphSignalDataset(
            root=str(tmp_path),
            graph_name="sensor",
            graph_kwargs={"N": 5, "seed": 0},
            K=10,
            n_samples=3,
            signal_seed=42,
            split="train",
        )


def test_validates_split(tmp_path):
    with pytest.raises(ValueError, match="split"):
        BandlimitedGraphSignalDataset(
            root=str(tmp_path),
            graph_name="sensor",
            graph_kwargs={"N": 20, "seed": 0},
            K=5,
            n_samples=3,
            signal_seed=42,
            split="bogus",
        )


def test_validates_n_samples(tmp_path):
    with pytest.raises(ValueError, match="n_samples"):
        BandlimitedGraphSignalDataset(
            root=str(tmp_path),
            graph_name="sensor",
            graph_kwargs={"N": 20, "seed": 0},
            K=5,
            n_samples=0,
            signal_seed=42,
            split="train",
        )


def test_validates_K_positive(tmp_path):
    with pytest.raises(ValueError, match="K must be >= 1"):
        BandlimitedGraphSignalDataset(
            root=str(tmp_path),
            graph_name="sensor",
            graph_kwargs={"N": 20, "seed": 0},
            K=0,
            n_samples=3,
            signal_seed=42,
            split="train",
        )
