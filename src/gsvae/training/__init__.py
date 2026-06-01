"""Training layer: per-β trainer, sweep driver, diagnostic plotting callback."""

from gsvae.training.diagnostics import (
    DiagnosticsPlotter,
    SignalReconstructionPlotter,
    SpectralAlignmentPlotter,
    plot_diagnostics,
)
from gsvae.training.sweep import run_sweep
from gsvae.training.trainer import train_one_beta

__all__ = [
    "train_one_beta",
    "run_sweep",
    "DiagnosticsPlotter",
    "SignalReconstructionPlotter",
    "SpectralAlignmentPlotter",
    "plot_diagnostics",
]
