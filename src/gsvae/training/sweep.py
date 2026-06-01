"""Sequential β sweep driver.

Iterates the β grid, calls `train_one_beta` per value, aggregates final
metrics into a CSV at `output_dir/sweep.csv`.

Each β gets its own checkpoint and history JSON under `output_dir/`. A
crashed sweep can be resumed by re-running only the missing β values
(checkpoints are written incrementally, not at sweep end).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping

from gsvae.data.datasets import BandlimitedGraphSignalDataset
from gsvae.training.trainer import train_one_beta
from gsvae.utils.io import write_csv


def run_sweep(
    *,
    train_dataset: BandlimitedGraphSignalDataset,
    val_dataset: BandlimitedGraphSignalDataset,
    betas: list[float],
    model_cfg: Mapping[str, Any],
    train_cfg: Mapping[str, Any],
    output_dir: Path,
    device: str = "cuda",
    seed: int = 42,
    callback_factory: Callable[[float], Callable | None] | None = None,
) -> Path:
    """Train one model per β; write summary CSV. Returns the CSV path.

    Args:
        train_dataset, val_dataset: shared across all β values (graph and
            (I+A)^p are fixed; only β changes).
        betas: list of β_target values (e.g., 12-value doc grid).
        callback_factory: optional `lambda β: callback`. If supplied, each
            run uses `callback_factory(β)` as `on_epoch_end`. Use to attach
            a per-β `DiagnosticsPlotter` writing to its own PNG.
    """
    output_dir = Path(output_dir)
    rows: list[dict[str, Any]] = []

    for i, beta in enumerate(betas):
        print(f"\n[sweep] {i+1}/{len(betas)}: training at β_target = {beta:.0e}")
        cb = callback_factory(beta) if callback_factory is not None else None
        _model, hist = train_one_beta(
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            model_cfg=model_cfg,
            train_cfg=train_cfg,
            beta_target=beta,
            output_dir=output_dir,
            device=device,
            seed=seed,
            on_epoch_end=cb,
        )
        rows.append({
            "beta": beta,
            "final_train_rec": hist["train_rec"][-1],
            "final_train_kl": hist["train_kl"][-1],
            "final_val_rec": hist["val_rec"][-1],
            "final_val_kl": hist["val_kl"][-1],
            "best_val_lagrangian": min(
                r + beta * k
                for r, k in zip(hist["val_rec"], hist["val_kl"])
            ),
        })

    csv_path = output_dir / "sweep.csv"
    write_csv(csv_path, rows)
    print(f"\n[sweep] wrote {csv_path}")
    return csv_path
