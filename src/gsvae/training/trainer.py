"""Single-β trainer for the Graph-Signal VAE.

Per-epoch loop:
1. Linear β-annealing from 0 to `beta_target` over `warmup_epochs`.
2. Train pass: forward → loss → backward → grad-clip → optimizer step.
   Records mean rec/KL/grad-norm per epoch.
3. Val pass: same loss decomposition under no_grad.
4. Best-checkpoint by val Lagrangian at *target* β (constant across epochs,
   so the criterion is comparable across the warmup phase).

The function takes plain Python args (not DictConfig) so it's testable
without Hydra. The Hydra entry point in scripts/train_sweep.py does the
config → kwargs mapping.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping

import torch
from torch_geometric.loader import DataLoader

from gsvae.data.datasets import BandlimitedGraphSignalDataset
from gsvae.models import GraphSignalVAE
from gsvae.utils.io import write_json
from gsvae.utils.seeding import set_seed


def _new_history() -> dict[str, list]:
    return {
        "epoch": [],
        "beta": [],
        "lr": [],
        "train_rec": [],
        "train_kl": [],
        "train_grad_norm": [],
        "val_rec": [],
        "val_kl": [],
    }


def _build_lr_scheduler(
    optimizer: "torch.optim.Optimizer",
    train_cfg: Mapping[str, Any],
):
    """Optional LR scheduler. Returns None if `lr_decay` is unset or "none".

    Supported `lr_decay` values:
        "none"   — no scheduler (default)
        "cosine" — `CosineAnnealingLR(T_max=epochs, eta_min=lr * lr_decay_final_factor)`
    """
    decay = str(train_cfg.get("lr_decay", "none")).lower()
    if decay in ("", "none"):
        return None
    epochs = int(train_cfg["epochs"])
    base_lr = float(train_cfg["lr"])
    final_factor = float(train_cfg.get("lr_decay_final_factor", 0.1))
    if decay == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=base_lr * final_factor,
        )
    raise ValueError(
        f"unknown lr_decay {decay!r}; supported: none, cosine"
    )


def _checkpoint_path(output_dir: Path, beta_target: float) -> Path:
    return output_dir / "checkpoints" / f"model_beta_{beta_target:.0e}.pt"


def _history_path(output_dir: Path, beta_target: float) -> Path:
    return output_dir / "history" / f"history_beta_{beta_target:.0e}.json"


def train_one_beta(
    *,
    train_dataset: BandlimitedGraphSignalDataset,
    val_dataset: BandlimitedGraphSignalDataset,
    model_cfg: Mapping[str, Any],
    train_cfg: Mapping[str, Any],
    beta_target: float,
    output_dir: Path,
    device: str = "cuda",
    seed: int = 42,
    on_epoch_end: Callable[[dict, GraphSignalVAE], None] | None = None,
) -> tuple[GraphSignalVAE, dict]:
    """Train one model for a single β_target.

    Args:
        train_dataset, val_dataset: Already-instantiated datasets sharing the
            same graph and (I+A)^p.
        model_cfg: Plain dict with keys {in_channels, hidden, latent_dim,
            pool_ratio, subgraph_hop_radius}.
        train_cfg: Plain dict with keys {batch_size, lr, epochs,
            warmup_epochs, grad_clip}.
        beta_target: The KL weight after warmup completes.
        output_dir: Base directory; checkpoint and history JSON land in
            sub-dirs `checkpoints/` and `history/`.
        device: "cuda" or "cpu".
        seed: Sets Python/NumPy/Torch RNGs at the start.
        on_epoch_end: Optional callback receiving `(history, model)` after
            each epoch — e.g., `DiagnosticsPlotter(...)`,
            `SignalReconstructionPlotter(...)`, or a composition of both.

    Returns:
        (trained model, history dict). Best-by-val-Lagrangian state_dict is
        saved to disk; the returned model has the *final*-epoch state.
    """
    set_seed(seed)
    output_dir = Path(output_dir)

    # Resolve device with fallback.
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    device_obj = torch.device(device)

    # Generator for shuffled DataLoader, seeded for reproducibility.
    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=0,
        generator=g,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=False,
        num_workers=0,
    )

    # Build model with dataset-provided densified adjacency.
    model = GraphSignalVAE(
        in_channels=model_cfg["in_channels"],
        hidden=model_cfg["hidden"],
        latent_dim=model_cfg["latent_dim"],
        pool_ratio=model_cfg["pool_ratio"],
        edge_index_p=train_dataset.edge_index_p,
        edge_weight_p=train_dataset.edge_weight_p,
        num_nodes_per_graph=train_dataset.N,
    ).to(device_obj)

    optimizer = torch.optim.Adam(model.parameters(), lr=train_cfg["lr"])
    scheduler = _build_lr_scheduler(optimizer, train_cfg)
    grad_clip = float(train_cfg["grad_clip"])
    epochs = int(train_cfg["epochs"])
    warmup = max(int(train_cfg["warmup_epochs"]), 1)

    history = _new_history()
    ckpt_path = _checkpoint_path(output_dir, beta_target)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    best_val_lagrangian = float("inf")

    for epoch in range(epochs):
        # Capture the LR being used during this epoch (before any step()).
        current_lr = float(optimizer.param_groups[0]["lr"])

        # Linear β-annealing (epoch-level, matching doc §9.3 reference code).
        beta = beta_target * min(epoch / warmup, 1.0)

        # ---- Train pass ----
        model.train()
        rec_sum = kl_sum = gnorm_sum = 0.0
        n_batches = 0
        for batch in train_loader:
            batch = batch.to(device_obj)
            x_rec, mu, logvar, score, _perm = model(batch)
            total, rec, feat = model.loss(
                batch, x_rec, mu, logvar, score, beta=beta
            )
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=grad_clip
            )
            optimizer.step()

            rec_sum += rec.item()
            kl_sum += feat.item()
            gnorm_sum += float(grad_norm)
            n_batches += 1

        train_rec = rec_sum / n_batches
        train_kl = kl_sum / n_batches
        train_gnorm = gnorm_sum / n_batches

        # ---- Validation pass ----
        model.eval()
        v_rec_sum = v_kl_sum = 0.0
        n_val_batches = 0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device_obj)
                x_rec, mu, logvar, score, _perm = model(batch)
                _, rec, feat = model.loss(
                    batch, x_rec, mu, logvar, score, beta=beta
                )
                v_rec_sum += rec.item()
                v_kl_sum += feat.item()
                n_val_batches += 1
        val_rec = v_rec_sum / n_val_batches
        val_kl = v_kl_sum / n_val_batches

        # ---- Append to history ----
        history["epoch"].append(epoch)
        history["beta"].append(beta)
        history["lr"].append(current_lr)
        history["train_rec"].append(train_rec)
        history["train_kl"].append(train_kl)
        history["train_grad_norm"].append(train_gnorm)
        history["val_rec"].append(val_rec)
        history["val_kl"].append(val_kl)

        # ---- Checkpoint best by Lagrangian at TARGET β (not annealed β),
        #      so the criterion is constant across epochs.
        val_lagrangian = val_rec + beta_target * val_kl
        if val_lagrangian < best_val_lagrangian:
            best_val_lagrangian = val_lagrangian
            torch.save(model.state_dict(), ckpt_path)

        # ---- Step LR scheduler (after the LR for this epoch was used + recorded).
        if scheduler is not None:
            scheduler.step()

        if on_epoch_end is not None:
            on_epoch_end(history, model)

    # Persist history JSON.
    hist_path = _history_path(output_dir, beta_target)
    write_json(hist_path, {**history, "beta_target": beta_target,
                           "best_val_lagrangian": best_val_lagrangian})

    return model, history
