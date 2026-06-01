"""File-existence smoke tests for the seven §6.4 plot functions.

The plotters are pure visualization; we assert they produce a valid PNG
without inspecting pixel content. A small synthetic `results_per_beta` dict
is used so tests don't depend on a trained model.
"""

from __future__ import annotations

import numpy as np
import pytest

from gsvae.evaluation.plots import (
    plot_active_nodes_and_budget,
    plot_aggregate_posterior,
    plot_beta_vs_rd,
    plot_eigenvector_overlay,
    plot_rd_curve,
    plot_selection_maps,
    plot_spectral_alignment_vs_beta,
)


def _png_magic_ok(p):
    return p.exists() and p.stat().st_size > 0 and p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def _fake_results(N=20, K=5):
    """Synthetic per-β results, monotone-ish in β to give plots non-trivial shape."""
    rng = np.random.default_rng(0)
    betas = [1e-3, 1e-2, 1e-1, 1.0, 10.0]
    out = {}
    for i, b in enumerate(betas):
        # As β grows: D ↑, R ↓, MMD ↓, frac_active ↓
        retention = rng.uniform(0.0, 1.0, size=N)
        retention = retention * max(0.0, 1.0 - 0.15 * i)            # shrink at large β
        out[b] = {
            "D": 0.05 + 0.02 * i,
            "R": 1.0 / (i + 1),
            "R_MI": 0.5 / (i + 1),
            "kl_q_bar_to_prior": 0.5 / (i + 1),
            "MMD": 0.3 / (i + 1),
            "retention_freq": retention,
            "mu_norm_mean": rng.uniform(0.0, 1.0, size=N),
            "feat_var_mean": rng.uniform(0.5, 1.0, size=N),
            "frac_active": max(0.0, 0.4 - 0.07 * i),
            "kl_per_active_node": 1.5 - 0.2 * i,
        }
    return out


def _fake_graph(N=20):
    rng = np.random.default_rng(1)
    coords = rng.uniform(0.0, 1.0, size=(N, 2))
    # Build a simple sparse edge_index — for plotting we just need (2, E) ints.
    src = np.arange(N - 1)
    dst = np.arange(1, N)
    edge_index = np.stack([np.concatenate([src, dst]), np.concatenate([dst, src])])
    leverage = rng.uniform(0.05, 0.5, size=N)
    return coords, edge_index, leverage


def _fake_U_K(N=20, K=5, seed=2):
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((N, K))
    Q, _ = np.linalg.qr(M)
    return Q


# ─────────────────────────────────────────────────────────────────────────────

def test_plot_rd_curve(tmp_path):
    p = plot_rd_curve(_fake_results(), tmp_path)
    assert _png_magic_ok(p)


def test_plot_beta_vs_rd(tmp_path):
    p = plot_beta_vs_rd(_fake_results(), tmp_path)
    assert _png_magic_ok(p)


def test_plot_aggregate_posterior(tmp_path):
    p = plot_aggregate_posterior(_fake_results(), tmp_path)
    assert _png_magic_ok(p)


def test_plot_selection_maps(tmp_path):
    coords, edge_index, _ = _fake_graph()
    p = plot_selection_maps(
        _fake_results(), coords, edge_index,
        representative_betas=[1e-3, 1e-2, 1e-1, 1.0],
        output_dir=tmp_path,
    )
    assert _png_magic_ok(p)


def test_plot_eigenvector_overlay(tmp_path):
    coords, edge_index, leverage = _fake_graph()
    p = plot_eigenvector_overlay(
        _fake_results(), coords, edge_index, leverage,
        representative_betas=[1e-3, 1e-2, 1e-1, 1.0],
        output_dir=tmp_path,
    )
    assert _png_magic_ok(p)


def test_plot_spectral_alignment_vs_beta(tmp_path):
    _, _, leverage = _fake_graph()
    U_K = _fake_U_K()
    p = plot_spectral_alignment_vs_beta(
        _fake_results(), leverage=leverage, U_K=U_K, pool_ratio=0.2,
        output_dir=tmp_path,
    )
    assert _png_magic_ok(p)


def test_plot_active_nodes_and_budget(tmp_path):
    p = plot_active_nodes_and_budget(_fake_results(), tmp_path)
    assert _png_magic_ok(p)
