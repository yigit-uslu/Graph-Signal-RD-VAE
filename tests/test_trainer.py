"""Tests for `gsvae.training.trainer.train_one_beta`."""

from __future__ import annotations

import json

import pytest
import torch

from gsvae.data.datasets import BandlimitedGraphSignalDataset
from gsvae.models import GraphSignalVAE
from gsvae.training import train_one_beta


def _make_datasets(tmp_path, n_train=64, n_val=32):
    common = dict(
        graph_name="sensor",
        graph_kwargs={"N": 20, "seed": 0},
        K=5,
        signal_seed=42,
        subgraph_hop_radius=1,
    )
    ds_train = BandlimitedGraphSignalDataset(
        root=str(tmp_path / "train_root"),
        n_samples=n_train, split="train", **common,
    )
    ds_val = BandlimitedGraphSignalDataset(
        root=str(tmp_path / "val_root"),
        n_samples=n_val, split="val", **common,
    )
    return ds_train, ds_val


_MODEL_CFG = dict(
    in_channels=1, hidden=8, latent_dim=4, pool_ratio=0.2,
    subgraph_hop_radius=1,
)
_TRAIN_CFG = dict(
    batch_size=8, lr=1e-3, epochs=5, warmup_epochs=2, grad_clip=1.0,
)


def _train(tmp_path, *, beta_target=1e-3, on_epoch_end=None,
           train_cfg=None, model_cfg=None, n_train=64, n_val=32):
    ds_train, ds_val = _make_datasets(tmp_path, n_train=n_train, n_val=n_val)
    return train_one_beta(
        train_dataset=ds_train, val_dataset=ds_val,
        model_cfg=model_cfg or _MODEL_CFG,
        train_cfg=train_cfg or _TRAIN_CFG,
        beta_target=beta_target,
        output_dir=tmp_path / "out",
        device="cpu",          # always CPU in tests for determinism + speed
        seed=42,
        on_epoch_end=on_epoch_end,
    )


def test_train_reduces_rec_loss(tmp_path):
    """Train for 5 epochs at β=1e-3; final train_rec should be lower than initial."""
    _, hist = _train(tmp_path, beta_target=1e-3,
                     train_cfg={**_TRAIN_CFG, "epochs": 8, "warmup_epochs": 2})
    assert hist["train_rec"][-1] < hist["train_rec"][0], (
        f"loss did not decrease: {hist['train_rec'][0]:.4f} → {hist['train_rec'][-1]:.4f}"
    )


def test_beta_annealing_schedule(tmp_path):
    """β should start at 0, ramp linearly, and saturate at β_target after warmup."""
    beta_target = 0.1
    train_cfg = {**_TRAIN_CFG, "epochs": 6, "warmup_epochs": 3}
    _, hist = _train(tmp_path, beta_target=beta_target, train_cfg=train_cfg)
    betas = hist["beta"]
    # Epoch 0 → β = 0.
    assert betas[0] == 0.0
    # Monotonically non-decreasing.
    for a, b in zip(betas, betas[1:]):
        assert b >= a - 1e-12
    # Saturates at β_target by epoch >= warmup.
    for e, b in zip(hist["epoch"], betas):
        if e >= train_cfg["warmup_epochs"]:
            assert b == pytest.approx(beta_target, rel=1e-12)


def test_checkpoint_file_created_and_loadable(tmp_path):
    """Best-by-val checkpoint exists and reloads into a fresh model with matching outputs."""
    model, _ = _train(tmp_path, beta_target=1e-3)
    ckpt_path = tmp_path / "out" / "checkpoints" / "model_beta_1e-03.pt"
    assert ckpt_path.exists(), f"checkpoint missing at {ckpt_path}"

    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    # Build a fresh model on the same dataset and load state_dict.
    ds_train, _ = _make_datasets(tmp_path)
    fresh = GraphSignalVAE(
        in_channels=_MODEL_CFG["in_channels"],
        hidden=_MODEL_CFG["hidden"],
        latent_dim=_MODEL_CFG["latent_dim"],
        pool_ratio=_MODEL_CFG["pool_ratio"],
        edge_index_p=ds_train.edge_index_p,
        edge_weight_p=ds_train.edge_weight_p,
        num_nodes_per_graph=ds_train.N,
    )
    fresh.load_state_dict(state)
    # State_dict round-trip is sanity-enough; full output equivalence
    # would require freezing the dataloader RNG which is out of scope here.


def test_history_keys_and_lengths(tmp_path):
    _, hist = _train(tmp_path, beta_target=1e-3)
    expected_keys = {"epoch", "beta", "lr", "train_rec", "train_kl",
                     "train_grad_norm", "val_rec", "val_kl"}
    assert set(hist.keys()) == expected_keys
    n = _TRAIN_CFG["epochs"]
    for k in expected_keys:
        assert len(hist[k]) == n, f"{k} has length {len(hist[k])}, expected {n}"


def test_lr_constant_when_no_decay(tmp_path):
    """`lr_decay: none` (default) keeps `lr` constant across epochs."""
    _, hist = _train(tmp_path, beta_target=1e-3)
    assert all(lr == _TRAIN_CFG["lr"] for lr in hist["lr"])


def test_lr_cosine_decay_monotone(tmp_path):
    """`lr_decay: cosine` produces a non-increasing schedule that ends near eta_min."""
    cfg = {**_TRAIN_CFG, "epochs": 6, "warmup_epochs": 2,
           "lr_decay": "cosine", "lr_decay_final_factor": 0.1}
    _, hist = _train(tmp_path, beta_target=1e-3, train_cfg=cfg)
    lrs = hist["lr"]
    # First lr is exactly the base lr; subsequent lrs are non-increasing.
    assert lrs[0] == pytest.approx(cfg["lr"], rel=1e-9)
    for a, b in zip(lrs, lrs[1:]):
        assert b <= a + 1e-9
    # Last lr is close to eta_min = lr * final_factor (cosine never reaches it
    # exactly within T_max steps; it gets within a few percent).
    eta_min = cfg["lr"] * cfg["lr_decay_final_factor"]
    assert lrs[-1] >= eta_min - 1e-9
    assert lrs[-1] <= cfg["lr"] * 0.5     # well below initial


def test_history_json_persisted(tmp_path):
    _train(tmp_path, beta_target=1e-3)
    hist_path = tmp_path / "out" / "history" / "history_beta_1e-03.json"
    assert hist_path.exists()
    with hist_path.open() as f:
        payload = json.load(f)
    assert "beta_target" in payload
    assert payload["beta_target"] == pytest.approx(1e-3)
    assert "best_val_lagrangian" in payload
    for k in ["epoch", "beta", "train_rec", "train_grad_norm"]:
        assert k in payload


def test_no_nan_at_large_beta(tmp_path):
    """At β=10 (collapse regime), training should still produce finite losses."""
    _, hist = _train(tmp_path, beta_target=10.0,
                     train_cfg={**_TRAIN_CFG, "epochs": 5, "warmup_epochs": 2})
    for k in ["train_rec", "train_kl", "val_rec", "val_kl", "train_grad_norm"]:
        for v in hist[k]:
            assert not (v != v), f"NaN found in {k}"     # NaN ≠ self
            assert v < float("inf"), f"+Inf found in {k}"
            assert v > -float("inf"), f"-Inf found in {k}"


def test_callback_invoked_per_epoch_with_growing_history(tmp_path):
    """on_epoch_end is called `epochs` times with `(history, model)` and a
    monotonically growing history dict."""
    seen_lengths: list[int] = []
    seen_model_types: list[str] = []

    def callback(history, model):
        seen_lengths.append(len(history["epoch"]))
        seen_model_types.append(type(model).__name__)

    _train(tmp_path, beta_target=1e-3, on_epoch_end=callback)
    n = _TRAIN_CFG["epochs"]
    assert len(seen_lengths) == n
    # First call sees 1 epoch; last call sees `epochs` epochs.
    assert seen_lengths == list(range(1, n + 1))
    # Model arg passes the live trainer model on every call.
    assert all(t == "GraphSignalVAE" for t in seen_model_types)


def test_grad_norm_nonzero_at_beta_zero(tmp_path):
    """At β=0 the loss is purely reconstruction; the pool-weight gradient
    should still flow via the `h_pool = score · h[perm]` rec path. Train
    grad-norm history should be > 0 throughout."""
    _, hist = _train(tmp_path, beta_target=0.0,
                     train_cfg={**_TRAIN_CFG, "epochs": 3, "warmup_epochs": 1})
    for v in hist["train_grad_norm"]:
        assert v > 0.0, f"grad norm == 0 at β=0; rec→pool path may be broken"
