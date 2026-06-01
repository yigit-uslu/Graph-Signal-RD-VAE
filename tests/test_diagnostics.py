"""Tests for the training diagnostic plotters."""

from __future__ import annotations

import pytest
import torch

from gsvae.data.datasets import BandlimitedGraphSignalDataset
from gsvae.models import GraphSignalVAE
from gsvae.training import (
    DiagnosticsPlotter,
    SignalReconstructionPlotter,
    SpectralAlignmentPlotter,
    plot_diagnostics,
)


# ─────────────────────────────────────────────────────────────────────────────
# DiagnosticsPlotter
# ─────────────────────────────────────────────────────────────────────────────

def _fake_history(n_epochs=4, beta_target=1e-2, warmup=2):
    return {
        "epoch": list(range(n_epochs)),
        "beta": [beta_target * min(e / warmup, 1.0) for e in range(n_epochs)],
        "train_rec": [0.2 - 0.01 * e for e in range(n_epochs)],
        "train_kl":  [0.1 + 0.005 * e for e in range(n_epochs)],
        "train_grad_norm": [0.5 - 0.05 * e for e in range(n_epochs)],
        "val_rec":   [0.21 - 0.01 * e for e in range(n_epochs)],
        "val_kl":    [0.11 + 0.005 * e for e in range(n_epochs)],
    }


def test_plot_diagnostics_writes_png(tmp_path):
    out = tmp_path / "diagnostics.png"
    plot_diagnostics(_fake_history(), beta_target=1e-2, output_path=out)
    assert out.exists()
    assert out.stat().st_size > 0
    # Quick PNG-magic-bytes check
    with out.open("rb") as f:
        assert f.read(8) == b"\x89PNG\r\n\x1a\n"


def test_diagnostics_plotter_respects_plot_every(tmp_path):
    """Plotter only renders when len(history) % plot_every == 0."""
    out = tmp_path / "diag.png"
    plotter = DiagnosticsPlotter(out, beta_target=1e-2, plot_every=3)
    plotter(_fake_history(n_epochs=1))   # 1 % 3 != 0 → skip
    assert not out.exists()
    plotter(_fake_history(n_epochs=3))   # 3 % 3 == 0 → render
    assert out.exists()


def test_diagnostics_plotter_accepts_model_arg(tmp_path):
    """Signature compatibility: must accept (history, model) like the trainer sends."""
    out = tmp_path / "diag.png"
    plotter = DiagnosticsPlotter(out, beta_target=1e-2, plot_every=1)
    plotter(_fake_history(n_epochs=2), model=None)   # ignores model
    assert out.exists()


# ─────────────────────────────────────────────────────────────────────────────
# SignalReconstructionPlotter
# ─────────────────────────────────────────────────────────────────────────────

def _build_model_and_datasets(tmp_path):
    common = dict(
        graph_name="sensor",
        graph_kwargs={"N": 20, "seed": 0},
        K=5, signal_seed=42, subgraph_hop_radius=1,
    )
    ds_train = BandlimitedGraphSignalDataset(
        root=str(tmp_path / "tr"), n_samples=8, split="train", **common,
    )
    ds_val = BandlimitedGraphSignalDataset(
        root=str(tmp_path / "vl"), n_samples=4, split="val", **common,
    )
    model = GraphSignalVAE(
        in_channels=1, hidden=8, latent_dim=4, pool_ratio=0.2,
        edge_index_p=ds_train.edge_index_p,
        edge_weight_p=ds_train.edge_weight_p,
        num_nodes_per_graph=ds_train.N,
    )
    return model, ds_train, ds_val


def test_signal_plotter_writes_png(tmp_path):
    torch.manual_seed(0)
    model, ds_train, ds_val = _build_model_and_datasets(tmp_path)
    out = tmp_path / "signals.png"
    plotter = SignalReconstructionPlotter(
        ds_train, ds_val, out, beta_target=1e-2, plot_every=1,
    )
    plotter(_fake_history(n_epochs=2), model=model)
    assert out.exists()
    assert out.stat().st_size > 0
    with out.open("rb") as f:
        assert f.read(8) == b"\x89PNG\r\n\x1a\n"


def test_signal_plotter_respects_plot_every(tmp_path):
    torch.manual_seed(0)
    model, ds_train, ds_val = _build_model_and_datasets(tmp_path)
    out = tmp_path / "signals.png"
    plotter = SignalReconstructionPlotter(
        ds_train, ds_val, out, beta_target=1e-2, plot_every=5,
    )
    plotter(_fake_history(n_epochs=1), model=model)   # 1 % 5 != 0
    assert not out.exists()
    plotter(_fake_history(n_epochs=5), model=model)   # 5 % 5 == 0
    assert out.exists()


def test_signal_plotter_restores_train_mode(tmp_path):
    """The plotter must put the model back into train() if it was training."""
    torch.manual_seed(0)
    model, ds_train, ds_val = _build_model_and_datasets(tmp_path)
    out = tmp_path / "signals.png"
    plotter = SignalReconstructionPlotter(
        ds_train, ds_val, out, beta_target=1e-2, plot_every=1,
    )
    model.train()
    plotter(_fake_history(n_epochs=1), model=model)
    assert model.training is True


def test_signal_plotter_errors_without_coords(tmp_path):
    """Plotter raises a clear ValueError if dataset.coords is None."""
    torch.manual_seed(0)
    model, ds_train, ds_val = _build_model_and_datasets(tmp_path)
    ds_train.coords = None
    out = tmp_path / "signals.png"
    with pytest.raises(ValueError, match="coords"):
        SignalReconstructionPlotter(
            ds_train, ds_val, out, beta_target=1e-2, plot_every=1,
        )


# ─────────────────────────────────────────────────────────────────────────────
# SpectralAlignmentPlotter
# ─────────────────────────────────────────────────────────────────────────────

def test_spectral_plotter_writes_png(tmp_path):
    torch.manual_seed(0)
    model, ds_train, _ = _build_model_and_datasets(tmp_path)
    out = tmp_path / "spectral.png"
    plotter = SpectralAlignmentPlotter(
        ds_train, out, beta_target=1e-2, plot_every=1,
        n_samples_for_average=4, seed=0,
    )
    plotter(_fake_history(n_epochs=2), model=model)
    assert out.exists()
    assert out.stat().st_size > 0
    with out.open("rb") as f:
        assert f.read(8) == b"\x89PNG\r\n\x1a\n"


def test_spectral_plotter_traces_spearman_over_calls(tmp_path):
    """The Spearman ρ trace should grow by 1 entry per render."""
    torch.manual_seed(0)
    model, ds_train, _ = _build_model_and_datasets(tmp_path)
    out = tmp_path / "spectral.png"
    plotter = SpectralAlignmentPlotter(
        ds_train, out, beta_target=1e-2, plot_every=1,
        n_samples_for_average=4, seed=0,
    )
    assert len(plotter.spearman_trace) == 0
    plotter(_fake_history(n_epochs=1), model=model)
    plotter(_fake_history(n_epochs=2), model=model)
    plotter(_fake_history(n_epochs=3), model=model)
    assert len(plotter.spearman_trace) == 3
    epochs_traced = [e for e, _ in plotter.spearman_trace]
    assert epochs_traced == [0, 1, 2]
    # ρ values are floats in [-1, 1].
    for _, rho in plotter.spearman_trace:
        assert -1.0 - 1e-9 <= rho <= 1.0 + 1e-9


def test_spectral_plotter_respects_plot_every(tmp_path):
    torch.manual_seed(0)
    model, ds_train, _ = _build_model_and_datasets(tmp_path)
    out = tmp_path / "spectral.png"
    plotter = SpectralAlignmentPlotter(
        ds_train, out, beta_target=1e-2, plot_every=4,
        n_samples_for_average=4, seed=0,
    )
    plotter(_fake_history(n_epochs=1), model=model)   # 1 % 4 != 0
    plotter(_fake_history(n_epochs=2), model=model)   # 2 % 4 != 0
    assert not out.exists()
    plotter(_fake_history(n_epochs=4), model=model)   # 4 % 4 == 0
    assert out.exists()


def test_spectral_plotter_errors_without_coords(tmp_path):
    torch.manual_seed(0)
    _, ds_train, _ = _build_model_and_datasets(tmp_path)
    ds_train.coords = None
    with pytest.raises(ValueError, match="coords"):
        SpectralAlignmentPlotter(
            ds_train, tmp_path / "spectral.png",
            beta_target=1e-2, plot_every=1, n_samples_for_average=4,
        )


def test_spectral_plotter_restores_train_mode(tmp_path):
    torch.manual_seed(0)
    model, ds_train, _ = _build_model_and_datasets(tmp_path)
    plotter = SpectralAlignmentPlotter(
        ds_train, tmp_path / "spectral.png",
        beta_target=1e-2, plot_every=1, n_samples_for_average=4, seed=0,
    )
    model.train()
    plotter(_fake_history(n_epochs=1), model=model)
    assert model.training is True
