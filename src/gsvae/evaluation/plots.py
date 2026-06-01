"""The seven plots from doc §6.4.

Each function takes `results: dict[float, dict]` keyed by β, where each
inner dict matches the schema returned by `evaluate_one_model`. Plots write
to `output_dir/plots/` as PNGs at `dpi=300`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1 import make_axes_locatable

from gsvae.evaluation.spectral import (
    jaccard_top_n,
    sigma_min_coverage,
    spearman_alignment,
)


# Shared color palette (matches P3 plotters for visual continuity).
_C_PRIMARY = "#534AB7"
_C_ACCENT = "#D85A30"
_C_OK = "#1D9E75"
_C_BLUE_MARK = "#185FA5"
_DPI = 300


def _sorted_betas(results: Mapping[float, dict]) -> list[float]:
    return sorted(float(b) for b in results.keys())


def _ensure_dir(output_dir: str | Path) -> Path:
    p = Path(output_dir)
    p.mkdir(parents=True, exist_ok=True)
    return p


# ─────────────────────────────────────────────────────────────────────────────
# Plot 1 — R-D curve
# ─────────────────────────────────────────────────────────────────────────────

def plot_rd_curve(results: Mapping[float, dict], output_dir: str | Path) -> Path:
    out = _ensure_dir(output_dir) / "01_rd_curve.png"
    betas = _sorted_betas(results)
    Rs = [results[b]["R"] for b in betas]
    Ds = [results[b]["D"] for b in betas]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(Rs, Ds, "o-", color=_C_PRIMARY, markersize=6, linewidth=1.2)
    for b, r, d in zip(betas, Rs, Ds):
        ax.annotate(
            rf"$\beta$={b:.0e}", (r, d), fontsize=7,
            textcoords="offset points", xytext=(5, 5),
        )
    ax.set_xlabel(r"rate $R$ (nats / retained node)")
    ax.set_ylabel(r"distortion $D$  (MSE)")
    ax.set_title("R–D curve  (each point = one trained model)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=_DPI, bbox_inches="tight")
    plt.close(fig)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Plot 2 — β vs R, β vs D
# ─────────────────────────────────────────────────────────────────────────────

def plot_beta_vs_rd(results: Mapping[float, dict], output_dir: str | Path) -> Path:
    out = _ensure_dir(output_dir) / "02_beta_vs_rd.png"
    betas = _sorted_betas(results)
    Rs = [results[b]["R"] for b in betas]
    Ds = [results[b]["D"] for b in betas]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.semilogx(betas, Rs, "o-", color=_C_PRIMARY, markersize=5)
    ax1.set_xlabel(r"$\beta$"); ax1.set_ylabel(r"rate $R$")
    ax1.set_title(r"$\beta$ vs rate"); ax1.grid(alpha=0.3, which="both")

    ax2.semilogx(betas, Ds, "s-", color=_C_ACCENT, markersize=5)
    ax2.set_xlabel(r"$\beta$"); ax2.set_ylabel(r"distortion $D$")
    ax2.set_title(r"$\beta$ vs distortion"); ax2.grid(alpha=0.3, which="both")

    fig.tight_layout()
    fig.savefig(out, dpi=_DPI, bbox_inches="tight")
    plt.close(fig)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Plot 3 — aggregate-posterior diagnostics
# ─────────────────────────────────────────────────────────────────────────────

def plot_aggregate_posterior(
    results: Mapping[float, dict], output_dir: str | Path,
) -> Path:
    out = _ensure_dir(output_dir) / "03_aggregate_posterior.png"
    betas = _sorted_betas(results)
    mmd = [results[b]["MMD"] for b in betas]
    kl_qbar = [results[b]["kl_q_bar_to_prior"] for b in betas]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.semilogx(betas, mmd, "o-", color=_C_PRIMARY, markersize=5)
    ax1.set_xlabel(r"$\beta$")
    ax1.set_ylabel(r"$\mathrm{MMD}^2(\bar{q}, \mathcal{N}(0, I))$")
    ax1.set_title("aggregate posterior — MMD")
    ax1.grid(alpha=0.3, which="both")

    ax2.semilogx(betas, kl_qbar, "s-", color=_C_ACCENT, markersize=5)
    ax2.set_xlabel(r"$\beta$")
    ax2.set_ylabel(r"$\mathrm{KL}(\bar{q}_{\mathrm{fit}} \,\|\, \mathcal{N}(0,I))$")
    ax2.set_title(r"aggregate posterior — diag-Gaussian fit KL")
    ax2.grid(alpha=0.3, which="both")

    fig.tight_layout()
    fig.savefig(out, dpi=_DPI, bbox_inches="tight")
    plt.close(fig)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Plot 4 — selection frequency map (4 representative β)
# ─────────────────────────────────────────────────────────────────────────────

def _pick_betas(results: Mapping[float, dict], requested: Sequence[float]) -> list[float]:
    """For each requested β, return the closest available β in `results`."""
    available = sorted(float(b) for b in results.keys())
    if not available:
        return []
    chosen: list[float] = []
    for r in requested:
        nearest = min(available, key=lambda a: abs(np.log10(a) - np.log10(r)))
        if nearest not in chosen:
            chosen.append(nearest)
    return chosen


def plot_selection_maps(
    results: Mapping[float, dict],
    coords: np.ndarray,
    edge_index: np.ndarray,
    representative_betas: Sequence[float],
    output_dir: str | Path,
) -> Path:
    """Spatial overlay: node color = retention_freq (white-to-blue),
    node size = mean feature magnitude (`E[‖μ‖² + tr(σ²)]`)."""
    out = _ensure_dir(output_dir) / "04_selection_maps.png"
    betas = _pick_betas(results, representative_betas)
    n = len(betas)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, b in zip(axes, betas):
        r = results[b]
        feat_mag = r["mu_norm_mean"] + r["feat_var_mean"]
        denom = max(feat_mag.max(), 1e-9)
        sizes = 30 + 240 * (feat_mag / denom)

        for src, dst in edge_index.T:
            ax.plot(
                [coords[src, 0], coords[dst, 0]],
                [coords[src, 1], coords[dst, 1]],
                color="lightgray", linewidth=0.3, zorder=1,
            )
        sc = ax.scatter(
            coords[:, 0], coords[:, 1],
            c=r["retention_freq"], cmap="Blues", s=sizes,
            edgecolors=_C_BLUE_MARK, linewidths=0.5,
            alpha=0.95, zorder=2, vmin=0.0, vmax=1.0,
        )
        ax.set_title(rf"$\beta$ = {b:.0e}", fontsize=11)
        ax.set_aspect("equal"); ax.axis("off")
        plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label="retention freq")

    fig.suptitle(
        "Plot 4 — selection frequency (color) and feature magnitude (size)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=_DPI, bbox_inches="tight")
    plt.close(fig)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Plot 5 — eigenvector overlay (4 representative β)
# ─────────────────────────────────────────────────────────────────────────────

def plot_eigenvector_overlay(
    results: Mapping[float, dict],
    coords: np.ndarray,
    edge_index: np.ndarray,
    leverage: np.ndarray,
    representative_betas: Sequence[float],
    output_dir: str | Path,
) -> Path:
    """Concentric overlay (matching P3 SpectralAlignmentPlotter): leverage as
    outer halo, retention_freq as inner blue disk. One panel per β."""
    out = _ensure_dir(output_dir) / "05_eigenvector_overlay.png"
    betas = _pick_betas(results, representative_betas)
    n = len(betas)
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, b in zip(axes, betas):
        r = results[b]
        retention = r["retention_freq"]
        rho = spearman_alignment(retention, leverage)

        for src, dst in edge_index.T:
            ax.plot(
                [coords[src, 0], coords[dst, 0]],
                [coords[src, 1], coords[dst, 1]],
                color="lightgray", linewidth=0.3, zorder=1,
            )
        # Outer halo: leverage
        sc_lev = ax.scatter(
            coords[:, 0], coords[:, 1],
            c=leverage, cmap="Oranges", s=320,
            edgecolors="#A04F00", linewidths=0.4,
            alpha=0.85, zorder=2,
            vmin=float(leverage.min()), vmax=float(leverage.max()),
        )
        # Inner: retention
        denom = max(retention.max(), 1e-9)
        sizes = 15 + 165 * (retention / denom)
        sc_ret = ax.scatter(
            coords[:, 0], coords[:, 1],
            c=retention, cmap="Blues", s=sizes,
            edgecolors=_C_BLUE_MARK, linewidths=0.5,
            alpha=0.95, zorder=3, vmin=0.0, vmax=1.0,
        )
        ax.set_title(rf"$\beta$ = {b:.0e}    $\rho$ = {rho:+.3f}", fontsize=10)
        ax.set_aspect("equal"); ax.axis("off")
        divider = make_axes_locatable(ax)
        cax_ret = divider.append_axes("right", size="3.5%", pad=0.05)
        cax_lev = divider.append_axes("right", size="3.5%", pad=0.85)
        fig.colorbar(sc_ret, cax=cax_ret, label="retention")
        fig.colorbar(sc_lev, cax=cax_lev, label=r"leverage  $\ell_v$")

    fig.suptitle(
        "Plot 5 — leverage scores (outer orange) vs learned retention (inner blue)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=_DPI, bbox_inches="tight")
    plt.close(fig)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Plot 6 — spectral alignment vs β
# ─────────────────────────────────────────────────────────────────────────────

def plot_spectral_alignment_vs_beta(
    results: Mapping[float, dict],
    leverage: np.ndarray,
    U_K: np.ndarray,
    pool_ratio: float,
    output_dir: str | Path,
) -> Path:
    """ρ(retention, leverage), Jaccard, and σ_min(U_K|_S) vs β (semilog-x)."""
    out = _ensure_dir(output_dir) / "06_spectral_alignment_vs_beta.png"
    betas = _sorted_betas(results)
    N = len(leverage)
    N_prime = max(int(round(pool_ratio * N)), 1)

    rhos: list[float] = []
    jaccs: list[float] = []
    sigmas: list[float] = []
    for b in betas:
        retention = results[b]["retention_freq"]
        rhos.append(spearman_alignment(retention, leverage))
        jaccs.append(jaccard_top_n(retention, leverage, N_prime))
        S_learned = np.argsort(retention)[-N_prime:]
        sigmas.append(sigma_min_coverage(U_K, S_learned))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.semilogx(betas, rhos, "o-", color=_C_PRIMARY, label=r"Spearman $\rho$")
    ax1.semilogx(betas, jaccs, "s--", color=_C_OK, label="Jaccard")
    ax1.set_xlabel(r"$\beta$")
    ax1.set_ylabel("alignment")
    ax1.set_title(r"selection $\leftrightarrow$ leverage alignment")
    ax1.legend(fontsize=9, loc="lower right")
    ax1.set_ylim(-0.05, 1.05)
    ax1.grid(alpha=0.3, which="both")

    ax2.semilogx(betas, sigmas, "D-", color=_C_ACCENT)
    ax2.set_xlabel(r"$\beta$")
    ax2.set_ylabel(r"$\sigma_{\min}(U_K|_{S_{\mathrm{learned}}})$")
    ax2.set_title("spectral coverage")
    ax2.grid(alpha=0.3, which="both")

    fig.tight_layout()
    fig.savefig(out, dpi=_DPI, bbox_inches="tight")
    plt.close(fig)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Plot 7 — active node count + per-active-node KL
# ─────────────────────────────────────────────────────────────────────────────

def plot_active_nodes_and_budget(
    results: Mapping[float, dict], output_dir: str | Path,
) -> Path:
    """Dual-axis: fraction active (left, blue) and per-active-node KL (right, orange)."""
    out = _ensure_dir(output_dir) / "07_active_nodes_and_budget.png"
    betas = _sorted_betas(results)
    frac = [results[b]["frac_active"] for b in betas]
    kl_active = [results[b]["kl_per_active_node"] for b in betas]

    fig, ax1 = plt.subplots(figsize=(7.5, 4.8))
    ax1.semilogx(betas, frac, "o-", color=_C_PRIMARY, markersize=5)
    ax1.set_xlabel(r"$\beta$")
    ax1.set_ylabel(r"fraction active  $(\bar{p}_v > 0.5)$", color=_C_PRIMARY)
    ax1.tick_params(axis="y", labelcolor=_C_PRIMARY)
    ax1.set_ylim(-0.02, 1.02)
    ax1.grid(alpha=0.3, which="both")

    ax2 = ax1.twinx()
    ax2.semilogx(betas, kl_active, "s--", color=_C_ACCENT, markersize=5)
    ax2.set_ylabel(r"mean per-active-node $\mathrm{KL}_v$  (nats)", color=_C_ACCENT)
    ax2.tick_params(axis="y", labelcolor=_C_ACCENT)

    fig.suptitle("Plot 7 — active nodes and per-node rate budget", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=_DPI, bbox_inches="tight")
    plt.close(fig)
    return out
