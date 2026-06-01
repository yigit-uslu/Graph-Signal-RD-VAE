"""Training-diagnostic plotting callbacks.

Three callable plotters, all compatible with the trainer's
`on_epoch_end(history, model)` signature:

- `DiagnosticsPlotter`: 2×2 metrics figure (β schedule, rec loss, KL, grad norm).
  Uses `history` only; ignores `model`.
- `SignalReconstructionPlotter`: 2×3 figure visualising one fixed signal from
  train and one from val alongside their current reconstructions and residuals,
  with TopK-retained nodes ringed. Uses `model` and the dataset's 2D coords.
- `SpectralAlignmentPlotter`: 1×3 figure showing how the learned selection
  relates to the top-K Laplacian eigenvectors:
    * spatial overlay of leverage scores (background) and empirical retention
      frequency (foreground);
    * bar chart of `Σ_v retention_freq(v) · u_k(v)²` for k = 1..K (per-mode
      mass captured by selection);
    * Spearman ρ(retention_freq, leverage) traced across epochs.
  Uses `model` (forward pass over a cached train batch) and the dataset's
  `U_K`, `leverage`, `coords`.

All three render in headless-safe `Agg` mode and overwrite the same output
PNG on each call so the saved file always reflects the most recent epoch.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.stats import spearmanr
from torch_geometric.data import Batch


# ─────────────────────────────────────────────────────────────────────────────
# Metrics figure
# ─────────────────────────────────────────────────────────────────────────────

def plot_diagnostics(
    history: Mapping[str, list],
    *,
    beta_target: float,
    output_path: str | Path,
    title_suffix: str = "",
) -> Path:
    """Render the 2×2 metrics figure to `output_path`. Returns the path."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = history["epoch"]
    if len(epochs) == 0:
        raise ValueError("plot_diagnostics: history is empty")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    ax = axes[0, 0]
    ax.plot(epochs, history["beta"], color="#534AB7", linewidth=2,
            label=r"current $\beta$")
    ax.axhline(beta_target, color="#D85A30", linestyle="--",
               label=rf"$\beta_\mathrm{{target}}$ = {beta_target:.0e}")
    ax.set_xlabel("epoch"); ax.set_ylabel(r"$\beta$")
    ax.set_title(r"$\beta$-annealing schedule")
    ax.legend(loc="lower right", fontsize=9); ax.grid(alpha=0.3)

    ax = axes[0, 1]
    ax.plot(epochs, history["train_rec"], color="#534AB7", label="train")
    ax.plot(epochs, history["val_rec"], color="#D85A30", linestyle="--", label="val")
    ax.set_xlabel("epoch")
    ax.set_ylabel(r"$\mathrm{MSE}(x, \hat{x})$")
    ax.set_title("reconstruction loss"); ax.set_yscale("log")
    ax.legend(loc="upper right", fontsize=9); ax.grid(alpha=0.3, which="both")

    ax = axes[1, 0]
    ax.plot(epochs, history["train_kl"], color="#534AB7", label="train")
    ax.plot(epochs, history["val_kl"], color="#D85A30", linestyle="--", label="val")
    ax.set_xlabel("epoch")
    ax.set_ylabel(r"mean $p_v \cdot \mathrm{KL}_v$  (nats per node)")
    ax.set_title(r"rate ($p_v$-weighted KL)")
    ax.legend(loc="upper right", fontsize=9); ax.grid(alpha=0.3)

    ax = axes[1, 1]
    ax.plot(epochs, history["train_grad_norm"], color="#1D9E75")
    ax.set_xlabel("epoch")
    ax.set_ylabel(r"$\|g\|_2$  (mean over batches, pre-clip)")
    ax.set_title("gradient norm"); ax.grid(alpha=0.3)

    suptitle = rf"training diagnostics ($\beta_\mathrm{{target}}$ = {beta_target:.0e})"
    if title_suffix:
        suptitle = f"{suptitle} — {title_suffix}"
    fig.suptitle(suptitle, fontsize=12); fig.tight_layout()
    fig.savefig(output_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return output_path


class DiagnosticsPlotter:
    """Callable wrapper around `plot_diagnostics`.

    Signature: `__call__(history, model=None)`. The `model` argument is ignored;
    accepted only so this plotter is interchangeable with
    `SignalReconstructionPlotter` under the trainer's callback contract.
    """

    def __init__(
        self,
        output_path: str | Path,
        *,
        beta_target: float,
        plot_every: int = 1,
        title_suffix: str = "",
    ):
        self.output_path = Path(output_path)
        self.beta_target = beta_target
        self.plot_every = max(int(plot_every), 1)
        self.title_suffix = title_suffix

    def __call__(self, history: Mapping[str, list], model=None) -> None:
        n_epochs_done = len(history["epoch"])
        if n_epochs_done == 0 or (n_epochs_done % self.plot_every) != 0:
            return
        plot_diagnostics(
            history, beta_target=self.beta_target,
            output_path=self.output_path, title_suffix=self.title_suffix,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Signal-reconstruction figure
# ─────────────────────────────────────────────────────────────────────────────

class SignalReconstructionPlotter:
    """Plot one fixed train and one fixed val signal alongside their current
    reconstructions, with TopK-retained nodes highlighted.

    Layout (2 rows × 3 cols):

        train | original | reconstruction (with TopK ringed) | residual
        val   | original | reconstruction (with TopK ringed) | residual

    Color scale per row is shared between original and reconstruction so the
    comparison is honest. Residual uses its own diverging scale.

    Requires `dataset.coords` (the 2D node positions). `sensor` and
    `nngraph_knn` builders provide these automatically.
    """

    def __init__(
        self,
        train_dataset,
        val_dataset,
        output_path: str | Path,
        *,
        beta_target: float,
        plot_every: int = 5,
        sample_index: int = 0,
    ):
        if train_dataset.coords is None or val_dataset.coords is None:
            raise ValueError(
                "SignalReconstructionPlotter requires `dataset.coords`. "
                "The current graph builder doesn't expose 2D node positions."
            )
        self.output_path = Path(output_path)
        self.beta_target = beta_target
        self.plot_every = max(int(plot_every), 1)

        # Cache fixed samples and the (single-graph) edge_index/coords once.
        # Datasets share the graph, so train_dataset.coords == val_dataset.coords.
        self.train_data = train_dataset[sample_index]
        self.val_data = val_dataset[sample_index]
        self.coords = train_dataset.coords.cpu().numpy()
        self.edge_index = train_dataset.edge_index.cpu().numpy()

    def __call__(self, history: Mapping[str, list], model) -> None:
        n_epochs_done = len(history["epoch"])
        if n_epochs_done == 0 or (n_epochs_done % self.plot_every) != 0:
            return

        device = next(model.parameters()).device
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                tr_batch = Batch.from_data_list([self.train_data]).to(device)
                vl_batch = Batch.from_data_list([self.val_data]).to(device)
                tr_x_rec, _, _, _, tr_perm = model(tr_batch)
                vl_x_rec, _, _, _, vl_perm = model(vl_batch)
        finally:
            if was_training:
                model.train()

        train_x = self.train_data.x.squeeze(-1).cpu().numpy()
        val_x = self.val_data.x.squeeze(-1).cpu().numpy()
        train_rec = tr_x_rec.squeeze(-1).cpu().numpy()
        val_rec = vl_x_rec.squeeze(-1).cpu().numpy()
        train_perm = tr_perm.cpu().numpy()
        val_perm = vl_perm.cpu().numpy()

        epoch = history["epoch"][-1]
        beta_now = history["beta"][-1]
        train_mse = float(((train_x - train_rec) ** 2).mean())
        val_mse = float(((val_x - val_rec) ** 2).mean())

        fig, axes = plt.subplots(2, 3, figsize=(14, 8))

        # Row 1 — train
        tr_lim = max(np.abs(train_x).max(), np.abs(train_rec).max())
        self._draw_panel(axes[0, 0], train_x, "train: original",
                         vmin=-tr_lim, vmax=tr_lim)
        self._draw_panel(axes[0, 1], train_rec, "train: reconstruction",
                         vmin=-tr_lim, vmax=tr_lim, highlight=train_perm)
        res = train_x - train_rec
        rlim = max(abs(res.min()), abs(res.max()), 1e-6)
        self._draw_panel(axes[0, 2], res, "train: residual",
                         vmin=-rlim, vmax=rlim, cmap="PuOr")

        # Row 2 — val
        vl_lim = max(np.abs(val_x).max(), np.abs(val_rec).max())
        self._draw_panel(axes[1, 0], val_x, "val: original",
                         vmin=-vl_lim, vmax=vl_lim)
        self._draw_panel(axes[1, 1], val_rec, "val: reconstruction",
                         vmin=-vl_lim, vmax=vl_lim, highlight=val_perm)
        res = val_x - val_rec
        rlim = max(abs(res.min()), abs(res.max()), 1e-6)
        self._draw_panel(axes[1, 2], res, "val: residual",
                         vmin=-rlim, vmax=rlim, cmap="PuOr")

        fig.suptitle(
            rf"signal reconstruction — epoch {epoch}, "
            rf"$\beta$ = {beta_now:.4f} "
            rf"($\beta_\mathrm{{target}}$ = {self.beta_target:.0e}) — "
            rf"train MSE {train_mse:.4f}, val MSE {val_mse:.4f}",
            fontsize=11,
        )
        fig.tight_layout()
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(self.output_path, dpi=100, bbox_inches="tight")
        plt.close(fig)

    def _draw_panel(
        self, ax, values, title, *,
        vmin=None, vmax=None, cmap="RdBu_r", highlight=None,
    ):
        # Edges
        for src, dst in self.edge_index.T:
            ax.plot(
                [self.coords[src, 0], self.coords[dst, 0]],
                [self.coords[src, 1], self.coords[dst, 1]],
                color="lightgray", linewidth=0.3, zorder=1,
            )
        # Nodes
        sc = ax.scatter(
            self.coords[:, 0], self.coords[:, 1],
            c=values, cmap=cmap, vmin=vmin, vmax=vmax,
            s=60, edgecolors="black", linewidths=0.3, zorder=2,
        )
        # TopK retained
        if highlight is not None and len(highlight) > 0:
            ax.scatter(
                self.coords[highlight, 0], self.coords[highlight, 1],
                facecolors="none", edgecolors="lime",
                linewidths=2.0, s=180, zorder=3,
            )
        ax.set_title(title, fontsize=10)
        ax.set_aspect("equal")
        ax.axis("off")
        plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)


# ─────────────────────────────────────────────────────────────────────────────
# Spectral-alignment figure
# ─────────────────────────────────────────────────────────────────────────────

class SpectralAlignmentPlotter:
    """Visualise the learned TopK selection in terms of the top-K Laplacian
    eigenvectors of the original graph.

    Aggregates per-node empirical retention frequency over a cached batch of
    train signals at each call:

        retention_freq[v] = (# samples in which v was retained) / n_samples

    Renders three panels:

      1. **Spatial overlay** — graph layout with leverage scores `ℓ_v` as a
         faint orange background and `retention_freq[v]` as blue circles
         (size + color). Visually answers: do learned and classical
         "spectrally important" nodes overlap?

      2. **Per-eigenvector mass** — bar chart of
         `c_k = Σ_v retention_freq(v) · u_k(v)²` for k = 1..K. Reference line
         at the value uniform selection would give. Tells you which spectral
         modes the selection has energy on.

      3. **Spearman ρ over epochs** — `ρ(retention_freq, leverage)` accumulated
         across calls. Doc §6.4 Plot 6 prediction: peaks at moderate β.

    Requires `dataset.coords`, `dataset.U_K`, and `dataset.leverage`.
    """

    def __init__(
        self,
        train_dataset,
        output_path: str | Path,
        *,
        beta_target: float,
        plot_every: int = 10,
        n_samples_for_average: int = 64,
        seed: int = 0,
    ):
        if train_dataset.coords is None:
            raise ValueError(
                "SpectralAlignmentPlotter requires `dataset.coords`."
            )
        if not hasattr(train_dataset, "U_K") or not hasattr(train_dataset, "leverage"):
            raise ValueError(
                "SpectralAlignmentPlotter requires `dataset.U_K` and "
                "`dataset.leverage`."
            )

        self.output_path = Path(output_path)
        self.beta_target = beta_target
        self.plot_every = max(int(plot_every), 1)
        n = min(int(n_samples_for_average), len(train_dataset))
        self.n_samples = max(n, 1)

        # Deterministic sample indices for stable diagnostic plots across calls.
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(train_dataset), size=self.n_samples, replace=False)
        self.cached_data_list = [train_dataset[int(i)] for i in idx]

        self.coords = train_dataset.coords.cpu().numpy()
        self.edge_index = train_dataset.edge_index.cpu().numpy()
        self.U_K = train_dataset.U_K.cpu().numpy()           # (N, K)
        self.leverage = train_dataset.leverage.cpu().numpy()  # (N,)
        self.N = int(train_dataset.N)
        self.K = int(self.U_K.shape[1])

        # Time series (epoch, ρ) accumulated over calls.
        self.spearman_trace: list[tuple[int, float]] = []

    def __call__(self, history: Mapping[str, list], model) -> None:
        n_done = len(history["epoch"])
        if n_done == 0 or (n_done % self.plot_every) != 0:
            return

        device = next(model.parameters()).device
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                batch = Batch.from_data_list(self.cached_data_list).to(device)
                _, _, _, score, perm = model(batch)
            perm_np = perm.cpu().numpy()
        finally:
            if was_training:
                model.train()

        # Empirical retention frequency per original node id.
        # PyG batches by offsetting node ids by N per graph, so original id = perm % N.
        orig_ids = perm_np % self.N
        p_count = np.bincount(orig_ids, minlength=self.N).astype(np.float64)
        retention_freq = p_count / self.n_samples            # (N,) in [0, 1]

        # Spearman ρ vs leverage.
        if retention_freq.std() > 0 and self.leverage.std() > 0:
            rho_val, _ = spearmanr(retention_freq, self.leverage)
            rho_val = float(rho_val) if not np.isnan(rho_val) else 0.0
        else:
            rho_val = 0.0

        epoch = int(history["epoch"][-1])
        beta_now = float(history["beta"][-1])
        self.spearman_trace.append((epoch, rho_val))

        # Per-eigenvector mass: c_k = Σ_v retention_freq(v) · u_k(v)².
        c_per_k = (retention_freq[:, None] * (self.U_K ** 2)).sum(axis=0)
        c_uniform_ref = retention_freq.mean()  # uniform retention → c_k = mean(p̄) for unit-norm u_k.

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # Panel 1 — spatial overlay (concentric encoding so leverage is
        # visible as a halo around every node regardless of retention).
        ax = axes[0]
        for src, dst in self.edge_index.T:
            ax.plot(
                [self.coords[src, 0], self.coords[dst, 0]],
                [self.coords[src, 1], self.coords[dst, 1]],
                color="lightgray", linewidth=0.3, zorder=1,
            )
        # Outer halo: leverage (fixed large size; always visible).
        # Use the data range as vmin/vmax so the colormap spans the actual variation.
        halo_size = 320.0
        sc_lev = ax.scatter(
            self.coords[:, 0], self.coords[:, 1],
            c=self.leverage, cmap="Oranges", s=halo_size,
            edgecolors="#A04F00", linewidths=0.4,
            alpha=0.85, zorder=2,
            vmin=float(self.leverage.min()),
            vmax=float(self.leverage.max()),
        )
        # Inner disk: retention freq (always smaller than the halo).
        inner_min, inner_max = 15.0, 180.0           # capped below halo_size
        denom = max(retention_freq.max(), 1e-9)
        sizes = inner_min + (inner_max - inner_min) * (retention_freq / denom)
        sc_ret = ax.scatter(
            self.coords[:, 0], self.coords[:, 1],
            c=retention_freq, cmap="Blues", s=sizes,
            edgecolors="#185FA5", linewidths=0.5,
            alpha=0.95, zorder=3, vmin=0.0, vmax=1.0,
        )
        ax.set_title(
            rf"selection (inner blue) vs leverage (outer orange)   "
            rf"$\rho$ = {rho_val:+.3f}",
            fontsize=10,
        )
        ax.set_aspect("equal")
        ax.axis("off")
        # Two colorbars side-by-side; retention closest, leverage further right
        # so the "retention freq" label has clear room before the second colorbar.
        divider = make_axes_locatable(ax)
        cax_ret = divider.append_axes("right", size="3.5%", pad=0.05)
        cax_lev = divider.append_axes("right", size="3.5%", pad=0.85)
        fig.colorbar(sc_ret, cax=cax_ret, label="retention freq")
        fig.colorbar(sc_lev, cax=cax_lev, label=r"leverage  $\ell_v$")

        # Panel 2 — per-eigenvector mass
        ax = axes[1]
        ks = np.arange(self.K)
        ax.bar(ks, c_per_k, color="#534AB7", edgecolor="black", linewidth=0.4)
        ax.axhline(
            c_uniform_ref, color="gray", linestyle="--", linewidth=1.2,
            label=rf"uniform ref: mean $\bar{{p}}$ = {c_uniform_ref:.3f}",
        )
        ax.set_xticks(ks)
        ax.set_xticklabels([str(k + 1) for k in ks], fontsize=8)
        ax.set_xlabel(r"eigenvector index $k$ (1 = lowest frequency)")
        ax.set_ylabel(r"$\sum_v \bar{p}_v\, u_k(v)^2$")
        ax.set_title("selection mass per eigenvector")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(alpha=0.3, axis="y")

        # Panel 3 — Spearman ρ trace over epochs
        ax = axes[2]
        if self.spearman_trace:
            xs, ys = zip(*self.spearman_trace)
            ax.plot(xs, ys, "o-", color="#1D9E75", linewidth=1.5, markersize=4)
        ax.axhline(0.0, color="gray", linewidth=0.6)
        ax.set_xlabel("epoch")
        ax.set_ylabel(r"Spearman $\rho(\bar{p}_v,\, \ell_v)$")
        ax.set_ylim(-1.05, 1.05)
        ax.set_title("alignment over training")
        ax.grid(alpha=0.3)

        fig.suptitle(
            rf"spectral alignment — epoch {epoch}, "
            rf"$\beta$ = {beta_now:.4f} "
            rf"($\beta_\mathrm{{target}}$ = {self.beta_target:.0e})",
            fontsize=11,
        )
        fig.tight_layout()
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(self.output_path, dpi=100, bbox_inches="tight")
        plt.close(fig)
