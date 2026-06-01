"""Hydra entry point for the full β sweep.

Builds train + val datasets once, then runs `run_sweep` over the configured
β grid. All checkpoints, histories, diagnostics, and the summary CSV land
in `outputs/<date>/<time>/` (Hydra's default run dir).

Run:
    bash scripts/train_sweep.sh                    # full doc-default sweep
    bash scripts/train_sweep.sh sweep.betas=[1e-3,1.0]   # restricted micro-sweep
"""

from __future__ import annotations

from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from gsvae.data.datasets import BandlimitedGraphSignalDataset
from gsvae.training import (
    DiagnosticsPlotter,
    SignalReconstructionPlotter,
    SpectralAlignmentPlotter,
    run_sweep,
)
from gsvae.utils.seeding import set_seed


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))
    set_seed(int(cfg.seed))

    output_dir = Path(cfg.output_dir)
    print(f"[train_sweep] output dir: {output_dir}")

    common_ds = dict(
        graph_name=cfg.data.graph.name,
        graph_kwargs=OmegaConf.to_container(cfg.data.graph.kwargs, resolve=True),
        K=int(cfg.data.signal.K),
        signal_seed=int(cfg.data.dataset.signal_seed),
        subgraph_hop_radius=int(cfg.model.subgraph_hop_radius),
    )
    ds_train = BandlimitedGraphSignalDataset(
        root=str(cfg.data.dataset.root),
        n_samples=int(cfg.data.dataset.n_train),
        split="train",
        **common_ds,
    )
    ds_val = BandlimitedGraphSignalDataset(
        root=str(cfg.data.dataset.root),
        n_samples=int(cfg.data.dataset.n_val),
        split="val",
        **common_ds,
    )

    model_cfg = OmegaConf.to_container(cfg.model, resolve=True)
    train_cfg = OmegaConf.to_container(cfg.train, resolve=True)
    betas = [float(b) for b in cfg.sweep.betas]

    # Production plot frequencies — total plotting overhead ~4 min across the
    # full 12-β / 300-epoch sweep; tuned so the Spearman-ρ trace gets ~15
    # data points per β for a smooth alignment-over-training curve.
    def _make_plotter(beta: float):
        metrics = DiagnosticsPlotter(
            output_dir / "diagnostics" / f"diagnostics_beta_{beta:.0e}.png",
            beta_target=beta, plot_every=10,
        )
        signals = SignalReconstructionPlotter(
            ds_train, ds_val,
            output_dir / "diagnostics" / f"signals_beta_{beta:.0e}.png",
            beta_target=beta, plot_every=20,
        )
        spectral = SpectralAlignmentPlotter(
            ds_train,
            output_dir / "diagnostics" / f"spectral_beta_{beta:.0e}.png",
            beta_target=beta, plot_every=20, n_samples_for_average=64, seed=0,
        )

        def cb(history, model):
            metrics(history, model)
            signals(history, model)
            spectral(history, model)
        return cb

    run_sweep(
        train_dataset=ds_train,
        val_dataset=ds_val,
        betas=betas,
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        output_dir=output_dir,
        device=str(cfg.device),
        seed=int(cfg.seed),
        callback_factory=_make_plotter,
    )


if __name__ == "__main__":
    main()
