"""P3 smoke test: train a single intermediate β to verify training health.

Trains one model at β_target = 1e-2 (intermediate regime per doc §6.2)
on a moderate-scale dataset, with diagnostic plotting after every epoch.
On completion, verifies:

  (a) train_rec at the end is lower than at the start (training is
      reducing the reconstruction loss).
  (b) all history values are finite throughout (no NaN / Inf).
  (c) checkpoint and diagnostics PNG files were written.

Run via:  bash scripts/smoke_test.sh
"""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import torch

from gsvae.data.datasets import BandlimitedGraphSignalDataset
from gsvae.training import (
    DiagnosticsPlotter,
    SignalReconstructionPlotter,
    SpectralAlignmentPlotter,
    train_one_beta,
)


def main() -> int:
    # Moderate-scale config: full doc-default graph, smaller sample count
    # and fewer epochs than the full sweep so this runs in ~1–2 minutes.
    BETA_TARGET = 1e-2

    model_cfg = dict(
        in_channels=1, hidden=64, latent_dim=16,
        pool_ratio=0.2, subgraph_hop_radius=1,
    )
    train_cfg = dict(
        batch_size=64, lr=1e-3, epochs=80, warmup_epochs=20, grad_clip=1.0,
    )

    work = Path(tempfile.mkdtemp(prefix="gsvae_smoke_"))
    print(f"[smoke] work dir: {work}")
    print(f"[smoke] β_target = {BETA_TARGET:.0e}")

    ds_train = BandlimitedGraphSignalDataset(
        root=str(work / "ds_root"),
        graph_name="sensor", graph_kwargs={"N": 100, "seed": 0},
        K=15, n_samples=500, signal_seed=42, split="train",
        subgraph_hop_radius=model_cfg["subgraph_hop_radius"],
    )
    ds_val = BandlimitedGraphSignalDataset(
        root=str(work / "ds_root"),
        graph_name="sensor", graph_kwargs={"N": 100, "seed": 0},
        K=15, n_samples=100, signal_seed=42, split="val",
        subgraph_hop_radius=model_cfg["subgraph_hop_radius"],
    )
    print(f"[smoke] train: {len(ds_train)} samples, val: {len(ds_val)} samples")

    diagnostics_path = work / "diagnostics.png"
    signals_path = work / "signals.png"
    spectral_path = work / "spectral.png"
    metrics_plotter = DiagnosticsPlotter(
        diagnostics_path,
        beta_target=BETA_TARGET,
        plot_every=5,                     # redraw every 5 epochs
        title_suffix="smoke run",
    )
    signals_plotter = SignalReconstructionPlotter(
        ds_train, ds_val, signals_path,
        beta_target=BETA_TARGET,
        plot_every=10,                    # forward pass per call; cheaper to amortize
    )
    spectral_plotter = SpectralAlignmentPlotter(
        ds_train, spectral_path,
        beta_target=BETA_TARGET,
        plot_every=10,                    # forward pass per call
        n_samples_for_average=64,
        seed=0,
    )

    def callback(history, model):
        metrics_plotter(history, model)
        signals_plotter(history, model)
        spectral_plotter(history, model)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[smoke] device: {device}")

    _, hist = train_one_beta(
        train_dataset=ds_train,
        val_dataset=ds_val,
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        beta_target=BETA_TARGET,
        output_dir=work,
        device=device,
        seed=42,
        on_epoch_end=callback,
    )

    # Always render a final plot regardless of plot_every.
    from gsvae.training import plot_diagnostics
    plot_diagnostics(
        hist, beta_target=BETA_TARGET, output_path=diagnostics_path,
        title_suffix="smoke run (final)",
    )

    # ---- Verifications ----
    failures: list[str] = []

    # (a) loss decrease (compare last 5 epochs to first 5)
    n = len(hist["train_rec"])
    early = sum(hist["train_rec"][:5]) / 5
    late = sum(hist["train_rec"][-5:]) / 5
    rec_drop = (early - late) / early if early > 0 else 0.0
    if late >= early:
        failures.append(
            f"(a) train_rec did not decrease: early={early:.4f}, late={late:.4f}"
        )
    else:
        print(f"[smoke] ✓ train_rec dropped {rec_drop*100:.1f}%  "
              f"({early:.4f} → {late:.4f} mean of first/last 5 epochs)")

    # (b) finite values
    for k in ["train_rec", "train_kl", "val_rec", "val_kl", "train_grad_norm"]:
        for i, v in enumerate(hist[k]):
            if math.isnan(v) or math.isinf(v):
                failures.append(f"(b) non-finite {k}[{i}] = {v}")
    if not any(f.startswith("(b)") for f in failures):
        print(f"[smoke] ✓ all {len(hist['train_rec'])} epochs of history are finite")

    # (c) artefacts on disk
    ckpt = work / "checkpoints" / f"model_beta_{BETA_TARGET:.0e}.pt"
    hist_json = work / "history" / f"history_beta_{BETA_TARGET:.0e}.json"
    for path, label in [(ckpt, "checkpoint"),
                         (hist_json, "history JSON"),
                         (diagnostics_path, "diagnostics PNG"),
                         (signals_path, "signals PNG"),
                         (spectral_path, "spectral PNG")]:
        if not path.exists():
            failures.append(f"(c) {label} missing at {path}")
        else:
            print(f"[smoke] ✓ {label}: {path}")

    print(f"\n[smoke] final β = {hist['beta'][-1]:.4f}")
    print(f"[smoke] final train_rec = {hist['train_rec'][-1]:.4f}")
    print(f"[smoke] final train_kl  = {hist['train_kl'][-1]:.4f}")
    print(f"[smoke] final val_rec   = {hist['val_rec'][-1]:.4f}")
    print(f"[smoke] final val_kl    = {hist['val_kl'][-1]:.4f}")
    print(f"[smoke] final grad_norm = {hist['train_grad_norm'][-1]:.4f}")

    if failures:
        print("\n[smoke] FAILED:")
        for f in failures:
            print(f"    {f}")
        return 1
    print("\n[smoke] PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
