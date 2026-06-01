"""Evaluation layer: per-β test-set metrics, spectral diagnostics, and the
seven plots from doc §6.4."""

from gsvae.evaluation.metrics import (
    compute_mmd_rbf,
    evaluate_one_model,
    fit_aggregate_gaussian,
    kl_diag_gaussian_to_standard,
)
from gsvae.evaluation.plots import (
    plot_active_nodes_and_budget,
    plot_aggregate_posterior,
    plot_beta_vs_rd,
    plot_eigenvector_overlay,
    plot_rd_curve,
    plot_selection_maps,
    plot_spectral_alignment_vs_beta,
)
from gsvae.evaluation.spectral import (
    jaccard_top_n,
    per_eigenvector_mass,
    sigma_min_coverage,
    spearman_alignment,
)

__all__ = [
    # metrics
    "evaluate_one_model",
    "compute_mmd_rbf",
    "fit_aggregate_gaussian",
    "kl_diag_gaussian_to_standard",
    # spectral
    "spearman_alignment",
    "jaccard_top_n",
    "sigma_min_coverage",
    "per_eigenvector_mass",
    # plots
    "plot_rd_curve",
    "plot_beta_vs_rd",
    "plot_aggregate_posterior",
    "plot_selection_maps",
    "plot_eigenvector_overlay",
    "plot_spectral_alignment_vs_beta",
    "plot_active_nodes_and_budget",
]
