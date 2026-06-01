"""Hydra entry point for P4 evaluation.

Loads checkpoints from a P3 run dir, computes test-set R-D and spectral
metrics, writes the seven plots from doc §6.4 plus `metrics_eval.csv`.

Run:
    bash scripts/evaluate.sh eval.run_dir=outputs/2026-05-10/14-23-15

Architecture and dataset kwargs are read from `<run_dir>/.hydra/config.yaml`
(the snapshot saved by the training run), so eval is robust to subsequent
edits of the live Hydra config.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch_geometric.loader import DataLoader

from gsvae.data.datasets import BandlimitedGraphSignalDataset
from gsvae.evaluation import (
    evaluate_one_model,
    plot_active_nodes_and_budget,
    plot_aggregate_posterior,
    plot_beta_vs_rd,
    plot_eigenvector_overlay,
    plot_rd_curve,
    plot_selection_maps,
    plot_spectral_alignment_vs_beta,
)
from gsvae.models import GraphSignalVAE
from gsvae.utils.io import write_csv
from gsvae.utils.seeding import set_seed


_BETA_RE = re.compile(r"model_beta_([0-9eE+\-.]+)\.pt$")


def _parse_beta_from_filename(p: Path) -> float:
    m = _BETA_RE.search(p.name)
    if not m:
        raise ValueError(f"could not parse beta from filename: {p.name}")
    return float(m.group(1))


def _build_test_dataset(
    saved_cfg: DictConfig,
) -> BandlimitedGraphSignalDataset:
    return BandlimitedGraphSignalDataset(
        root=str(saved_cfg.data.dataset.root),
        graph_name=str(saved_cfg.data.graph.name),
        graph_kwargs=OmegaConf.to_container(
            saved_cfg.data.graph.kwargs, resolve=True
        ),
        K=int(saved_cfg.data.signal.K),
        n_samples=int(saved_cfg.data.dataset.n_test),
        signal_seed=int(saved_cfg.data.dataset.signal_seed),
        split="test",
        subgraph_hop_radius=int(saved_cfg.model.subgraph_hop_radius),
    )


def _build_model(
    saved_cfg: DictConfig, ds: BandlimitedGraphSignalDataset, device: str,
) -> GraphSignalVAE:
    model = GraphSignalVAE(
        in_channels=int(saved_cfg.model.in_channels),
        hidden=int(saved_cfg.model.hidden),
        latent_dim=int(saved_cfg.model.latent_dim),
        pool_ratio=float(saved_cfg.model.pool_ratio),
        edge_index_p=ds.edge_index_p,
        edge_weight_p=ds.edge_weight_p,
        num_nodes_per_graph=ds.N,
    ).to(device)
    return model


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> int:
    set_seed(int(cfg.seed))

    run_dir = Path(str(cfg.eval.run_dir)).resolve()
    if not run_dir.is_dir():
        print(f"[eval] ERROR: run_dir not found: {run_dir}", file=sys.stderr)
        return 1

    snapshot_path = run_dir / ".hydra" / "config.yaml"
    if not snapshot_path.is_file():
        print(
            f"[eval] ERROR: no .hydra/config.yaml inside {run_dir}; "
            f"is this a Hydra-managed P3 run?",
            file=sys.stderr,
        )
        return 1
    saved_cfg = OmegaConf.load(snapshot_path)
    print(f"[eval] loaded snapshot: {snapshot_path}")

    ckpt_dir = run_dir / "checkpoints"
    ckpts = sorted(ckpt_dir.glob("model_beta_*.pt"))
    if not ckpts:
        print(f"[eval] ERROR: no model_beta_*.pt found in {ckpt_dir}", file=sys.stderr)
        return 1
    print(f"[eval] {len(ckpts)} checkpoints found")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[eval] device: {device}")

    ds_test = _build_test_dataset(saved_cfg)
    print(f"[eval] test set: N={ds_test.N}, n_samples={len(ds_test)}, K={saved_cfg.data.signal.K}")

    test_loader = DataLoader(
        ds_test,
        batch_size=int(saved_cfg.train.batch_size),
        shuffle=False, num_workers=0,
    )

    results: dict[float, dict] = {}
    for ckpt_path in ckpts:
        beta = _parse_beta_from_filename(ckpt_path)
        print(f"\n[eval] evaluating β = {beta:.0e}  ({ckpt_path.name})")

        model = _build_model(saved_cfg, ds_test, device)
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(state)

        metrics = evaluate_one_model(
            model, test_loader,
            device=device,
            n_z_samples=int(cfg.eval.n_z_samples),
            mmd_n_samples=int(cfg.eval.mmd_n_samples),
            mmd_seed=int(cfg.seed),
        )
        results[beta] = metrics
        print(
            f"           D = {metrics['D']:.4f}   R = {metrics['R']:.4f}   "
            f"R_MI = {metrics['R_MI']:.4f}   MMD² = {metrics['MMD']:.4f}   "
            f"frac_active = {metrics['frac_active']:.3f}"
        )

    # ─────────────────────────────────────────────────────────────────────
    # Generate the 7 plots from doc §6.4.
    # ─────────────────────────────────────────────────────────────────────
    plot_dir = run_dir / "plots"
    coords = ds_test.coords.cpu().numpy() if ds_test.coords is not None else None
    edge_index = ds_test.edge_index.cpu().numpy()
    leverage = ds_test.leverage.cpu().numpy()
    U_K = ds_test.U_K.cpu().numpy()
    pool_ratio = float(saved_cfg.model.pool_ratio)
    rep_betas = [float(b) for b in cfg.eval.representative_betas]

    print("\n[eval] generating plots …")
    p1 = plot_rd_curve(results, plot_dir)
    print(f"  {p1.name}")
    p2 = plot_beta_vs_rd(results, plot_dir)
    print(f"  {p2.name}")
    p3 = plot_aggregate_posterior(results, plot_dir)
    print(f"  {p3.name}")

    if coords is not None:
        p4 = plot_selection_maps(results, coords, edge_index, rep_betas, plot_dir)
        print(f"  {p4.name}")
        p5 = plot_eigenvector_overlay(
            results, coords, edge_index, leverage, rep_betas, plot_dir
        )
        print(f"  {p5.name}")
    else:
        print("  [skipped] Plots 4 & 5 require dataset.coords")

    p6 = plot_spectral_alignment_vs_beta(
        results, leverage, U_K, pool_ratio, plot_dir,
    )
    print(f"  {p6.name}")
    p7 = plot_active_nodes_and_budget(results, plot_dir)
    print(f"  {p7.name}")

    # ─────────────────────────────────────────────────────────────────────
    # Aggregated CSV.
    # ─────────────────────────────────────────────────────────────────────
    rows = []
    for b in sorted(results.keys()):
        r = results[b]
        rows.append({
            "beta": b,
            "D": r["D"],
            "R": r["R"],
            "R_MI": r["R_MI"],
            "kl_q_bar_to_prior": r["kl_q_bar_to_prior"],
            "MMD": r["MMD"],
            "frac_active": r["frac_active"],
            "kl_per_active_node": r["kl_per_active_node"],
        })
    csv_path = run_dir / "metrics_eval.csv"
    write_csv(csv_path, rows)
    print(f"\n[eval] wrote {csv_path}")
    print(f"[eval] plots written under {plot_dir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
