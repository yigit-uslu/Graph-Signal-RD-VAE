# Phase 3 — Training Layer

**Date:** 2026-05-10
**Phase:** P3 (single-β trainer with β-annealing, sweep driver, diagnostics callback, smoke test, Hydra entry point).

## What was changed and why

Built the training pipeline. The trainer is a pure function (no Hydra
coupling) taking already-instantiated datasets and plain Python config
dicts; the Hydra entry point in `scripts/train_sweep.py` does the
config→kwargs mapping. Per-epoch history captures the four signals needed
to diagnose a R-D experiment: reconstruction loss, p_v-weighted KL, β
schedule, and pre-clip gradient norm. A `DiagnosticsPlotter` callback
renders these as a 2×2 figure live during training.

## Files modified or created

| Path | Purpose |
|---|---|
| [src/gsvae/training/__init__.py](../../src/gsvae/training/__init__.py) | Re-exports `train_one_beta`, `run_sweep`, `DiagnosticsPlotter`, `plot_diagnostics`. |
| [src/gsvae/training/trainer.py](../../src/gsvae/training/trainer.py) | `train_one_beta(*, train_dataset, val_dataset, model_cfg, train_cfg, beta_target, output_dir, device, seed, on_epoch_end)` — single-β training loop. |
| [src/gsvae/training/diagnostics.py](../../src/gsvae/training/diagnostics.py) | Two callable plotters: `DiagnosticsPlotter` (2×2 metrics — β schedule, rec loss, KL, grad norm; uses `history` only) and `SignalReconstructionPlotter` (2×3 figure of one fixed train + one fixed val signal alongside their current reconstruction and residual, with TopK-retained nodes ringed green; uses `model` and dataset coords). Both compatible with the trainer's `on_epoch_end(history, model)` contract. |
| [src/gsvae/training/sweep.py](../../src/gsvae/training/sweep.py) | `run_sweep(...)` — sequential β-grid driver. Writes per-β checkpoint, per-β history JSON, aggregated `sweep.csv`. Optional `callback_factory` builds a per-β `DiagnosticsPlotter`. |
| [scripts/smoke_test.py](../../scripts/smoke_test.py) | Single-β training-health verification at moderate scale (N=100, n_train=500, epochs=80, β=1e-2). Asserts (a) loss decreases, (b) all history finite, (c) artefacts on disk. |
| [scripts/smoke_test.sh](../../scripts/smoke_test.sh) | Bash launcher: sources `_preamble.sh`, then runs `smoke_test.py` in the env. |
| [scripts/train_sweep.py](../../scripts/train_sweep.py) | Hydra entry point (`@hydra.main`) for the full β sweep. Builds datasets once, loops via `run_sweep`. |
| [scripts/train_sweep.sh](../../scripts/train_sweep.sh) | Bash launcher; forwards `$@` to Hydra so overrides like `train.epochs=100` work end-to-end. |
| [tests/test_trainer.py](../../tests/test_trainer.py) | 8 tests: loss-decrease, β schedule, checkpoint round-trip, history shape, history JSON persisted, no-NaN at β=10, callback receives growing history, grad-norm ≠ 0 at β=0. |

## Design decisions

### 1. Pure-function trainer (no Hydra coupling)

`train_one_beta` takes plain dicts (`model_cfg`, `train_cfg`) and already-built
`Dataset` objects. Tests construct these directly without spinning up a
Hydra context. The Hydra entry point in `scripts/train_sweep.py` does the
config→kwargs translation via `OmegaConf.to_container(..., resolve=True)`.

### 2. Best-checkpoint criterion: val Lagrangian at *target* β (not annealed β)

`val_lagrangian = val_rec + beta_target * val_kl`. The criterion is constant
across epochs, so the warmup phase isn't artificially favored
(during warmup, current β is still small, making total loss appear low for
the wrong reason). Matches doc §9.3 reference code.

### 3. Diagnostics callback architecture

`on_epoch_end: Optional[Callable[[dict, GraphSignalVAE], None]]` invoked
after each epoch with the *growing* history dict and the live model.
Default `None` for production sweeps where JSON+CSV is enough.

Two plotters share the contract:

- `DiagnosticsPlotter`: history-only metrics; ignores the `model` arg.
- `SignalReconstructionPlotter`: needs the `model` for forward passes on
  one cached train sample and one cached val sample, plus the dataset's
  2D `coords` for spatial layout.

Both cache renders via `plot_every` (default 1 for metrics, 5 for signals
since each signal-plot call costs a forward pass). To use both in one run,
compose them inline:

```python
def callback(history, model):
    metrics_plotter(history, model)
    signals_plotter(history, model)
```

This is the smoke-test pattern; the sweep entry point's `_make_plotter`
factory does the same per β.

`plot_diagnostics` is a standalone function so it can also be called
post-hoc on a saved history JSON.

`matplotlib.use("Agg")` set at module level so plotters are headless-safe.

### 4. Gradient norm captured as a first-class diagnostic

`torch.nn.utils.clip_grad_norm_` returns the **pre-clip** gradient norm; we
record this per-batch and average per-epoch. Exposes posterior collapse
(grad → 0) and exploding-KL pathologies (grad spikes), both of which doc
§9.6 / §6.5 warn about.

### 5. Sequential sweep, single Hydra job

Per Q-decision: 12 β values trained back-to-back. All artefacts land in
one `outputs/<date>/<time>/` directory:

```
outputs/2026-05-10/14-23-15/
├── .hydra/                                 (config snapshot)
├── checkpoints/
│   ├── model_beta_1e-04.pt
│   ├── model_beta_3e-04.pt
│   └── ...                                 (12 files)
├── history/
│   ├── history_beta_1e-04.json
│   ├── history_beta_3e-04.json
│   └── ...
├── diagnostics/
│   ├── diagnostics_beta_1e-04.png
│   └── ...
└── sweep.csv                               (aggregate)
```

Each per-β file is written *immediately* after that β finishes — a crashed
sweep loses at most the in-progress β, not all prior work.

### 6. Reproducibility plumbing

- `set_seed(seed)` at trainer entry, seeds Python/NumPy/Torch (CPU+CUDA).
- DataLoader's shuffle uses an explicit `torch.Generator(...).manual_seed(seed)`.
- `num_workers=0` (via `_TRAIN_CFG`) avoids non-determinism from worker process scheduling.
- `optimizer.zero_grad(set_to_none=True)` is the modern default.

### 7. Loss averaging conventions inherited from P2 unchanged

`loss_rec = mse_loss(reduction='mean')`, `loss_feat = (score * kl_per_node).mean()`.
The trainer accumulates the per-epoch mean of these per-batch values, so
the doc's β grid stays calibrated.

## Verification results

### Unit tests

```
$ pytest tests/ -v
... 53 passed in 5.86s ...
```

8 new tests in [test_trainer.py](../../tests/test_trainer.py); all 45 prior
tests still green.

### End-to-end smoke test

`bash scripts/smoke_test.sh` at β=1e-2, N=100, n_train=500, n_val=100,
epochs=80, warmup=20:

```
[smoke] ✓ train_rec dropped 43.1%  (0.1180 → 0.0672 mean of first/last 5 epochs)
[smoke] ✓ all 80 epochs of history are finite
[smoke] ✓ checkpoint, history JSON, diagnostics PNG all written
[smoke] PASSED
```

Diagnostics figure: [p3_smoke_diagnostics.png](p3_smoke_diagnostics.png)
(also embedded below). Per-epoch history: [p3_smoke_history.json](p3_smoke_history.json).

The four panels visually confirm:

1. **β schedule:** linear ramp 0 → 1e-2 over epochs 0-20; saturates exactly at target.
2. **Reconstruction (log y):** train and val track each other closely (no overfitting). Steady decrease 0.10 → 0.07. Oscillation during the β ramp (epochs 10-25) — expected as KL pressure is gradually introduced.
3. **p_v-weighted KL:** spike at epochs ~5-10 (model spends rate while β is still small), then squeezed as β saturates; settles at ~0.2 nats/node — the model is in the "useful rate" regime, not collapsed (KL > 0) and not exploding.
4. **Gradient norm:** bounded throughout (max ~0.27, well below the clip threshold 1.0). No vanishing, no explosion.

This is the canonical healthy R-D training signature.

## Edge cases worth tests / attention in P4

- **CSV summary columns.** P4's evaluation will need to read `sweep.csv`
  to plot the R-D curve (Plot 1, doc §6.4). Confirm column names match
  what P4 expects; current schema:
  `[beta, final_train_rec, final_train_kl, final_val_rec, final_val_kl,
  best_val_lagrangian]`. P4 likely needs to load the actual checkpoint
  per-β to compute the doc §6.3 metrics (mean over multiple z samples,
  MMD, leverage correlation), not just the final-epoch numbers.
- **`x_rec` distribution range.** No data normalization happens anywhere;
  bandlimited signals are roughly N(0, K/N)-distributed in each entry.
  P4 reconstruction quality plots should report MSE in the same units
  (no rescaling) so β-grid comparisons stay meaningful.
- **Seed-dependence at large β.** At β=10, `test_no_nan_at_large_beta`
  passes (no NaN), but the model may be in posterior collapse. P4 should
  visualize selection scores and feature norms at large β to confirm
  the collapse-onset threshold β★ from doc §3.1.
- **Resuming a crashed sweep.** Currently `run_sweep` overwrites prior
  checkpoints / histories silently. If we want resume support in P4 or
  beyond, add an `if ckpt_path.exists(): skip` early-return. Out of scope
  for this phase since the full sweep is 3-4 h and uninterrupted runs are
  expected.

## Path of this summary

[docs/agent_summaries/p3_training.md](p3_training.md)
