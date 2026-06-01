"""Tests for the (I+A)^p densified adjacency exposed by the dataset."""

from __future__ import annotations

import pytest
import torch

from gsvae.data.datasets import BandlimitedGraphSignalDataset


def _make(tmp_path, p=1, **overrides):
    kwargs = dict(
        root=str(tmp_path / f"p{p}"),
        graph_name="sensor",
        graph_kwargs={"N": 20, "seed": 0},
        K=5,
        n_samples=3,
        signal_seed=42,
        split="train",
        subgraph_hop_radius=p,
    )
    kwargs.update(overrides)
    return BandlimitedGraphSignalDataset(**kwargs)


def _dense_adj(edge_index: torch.Tensor, edge_weight: torch.Tensor, N: int) -> torch.Tensor:
    A = torch.zeros(N, N, dtype=edge_weight.dtype)
    A[edge_index[0], edge_index[1]] = edge_weight
    return A


def test_p1_equals_identity_plus_A(tmp_path):
    """For p=1: (I + A)^1 = I + A, so edge_index_p should match edge_index ∪ self-loops."""
    ds = _make(tmp_path, p=1)
    A_orig = _dense_adj(ds.edge_index, ds.edge_weight, ds.N)
    A_p = _dense_adj(ds.edge_index_p, ds.edge_weight_p, ds.N)
    expected = torch.eye(ds.N, dtype=torch.float32) + A_orig
    torch.testing.assert_close(A_p, expected, atol=1e-5, rtol=1e-5)


def test_p2_matches_matrix_power(tmp_path):
    """For p=2: dense (I+A)^2 should reconstruct exactly from edge_index_p."""
    ds = _make(tmp_path, p=2)
    A_orig = _dense_adj(ds.edge_index, ds.edge_weight, ds.N)
    A_p_dense = _dense_adj(ds.edge_index_p, ds.edge_weight_p, ds.N)
    expected = torch.linalg.matrix_power(
        torch.eye(ds.N, dtype=torch.float32) + A_orig, 2
    )
    torch.testing.assert_close(A_p_dense, expected, atol=1e-4, rtol=1e-4)


def test_higher_p_is_denser(tmp_path):
    """Increasing p should monotonically increase the number of nonzero edges."""
    ds_p1 = _make(tmp_path, p=1)
    ds_p2 = _make(tmp_path, p=2)
    ds_p3 = _make(tmp_path, p=3)
    e1 = ds_p1.edge_index_p.shape[1]
    e2 = ds_p2.edge_index_p.shape[1]
    e3 = ds_p3.edge_index_p.shape[1]
    assert e1 <= e2 <= e3
    # For a connected graph with mean degree ~10 at N=20, p=2 should be much denser.
    assert e2 > e1


def test_p_does_not_invalidate_signal_cache(tmp_path):
    """Changing p alone should produce the same processed file name (signals don't depend on p)."""
    ds_p1 = _make(tmp_path, p=1)
    ds_p2 = _make(tmp_path, p=2)
    assert ds_p1.processed_file_names[0] == ds_p2.processed_file_names[0]


def test_p_preserves_signal_content(tmp_path):
    """For two datasets sharing every signal-affecting param, the actual x values must be identical
    regardless of p (which only affects the densified adjacency)."""
    ds_p1 = _make(tmp_path, p=1)
    ds_p2 = _make(tmp_path, p=2, root=str(tmp_path / "p2_alt"))
    for i in range(len(ds_p1)):
        torch.testing.assert_close(ds_p1[i].x, ds_p2[i].x)


def test_validates_p_positive(tmp_path):
    with pytest.raises(ValueError, match="subgraph_hop_radius"):
        _make(tmp_path, p=0)


def test_p_attrs_present_and_correct_shapes(tmp_path):
    ds = _make(tmp_path, p=2)
    assert ds.edge_index_p.dim() == 2
    assert ds.edge_index_p.shape[0] == 2
    assert ds.edge_weight_p.dim() == 1
    assert ds.edge_index_p.shape[1] == ds.edge_weight_p.shape[0]
    assert ds.edge_index_p.dtype == torch.long
    assert ds.edge_weight_p.dtype == torch.float32
