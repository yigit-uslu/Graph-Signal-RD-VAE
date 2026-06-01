# Graph-Signal RD-VAE

Empirical Rate-Distortion analysis of a Graph-Signal VAE with stochastic node selection.
The full method, derivation, and experimental protocol are documented in
[docs/agent_summaries/rd_analysis_updated.md](docs/agent_summaries/rd_analysis_updated.md).

## Layout

```
configs/                Hydra config groups (data/, model/, train/, sweep/) + config.yaml
src/gsvae/              Package source
  data/                 Graph builders, signal generators, PyG dataset (P1)
  models/               Encoder, decoder, full VAE (P2)
  training/             Training loop with beta-annealing; sweep driver (P3)
  evaluation/           R-D metrics, spectral diagnostics, plotting (P4)
  utils/                Deterministic seeding, JSON/CSV IO
scripts/                Bash launchers (sourcing _preamble.sh) + Python entry points
tests/                  pytest suite (P1+ adds coverage per layer)
docs/agent_summaries/   Per-phase implementation summaries
```

## Environment

This project uses the existing `graph-signal-diffusion` conda env. The exact
package versions and the runtime `LD_LIBRARY_PATH` fix are documented in
[docs/agent_summaries/portable_environment_template_2026-05-10.md](docs/agent_summaries/portable_environment_template_2026-05-10.md).

### One-time install

```bash
bash scripts/install.sh
```

This adds `pygsp` and the `gsvae` package (editable) into the existing env, both
with `--no-deps` so `torch` / `torch_geometric` / `numpy` / `scipy` /
`matplotlib` versions stay frozen.

### Running anything in Python

Always source the preamble first (it sets `LD_LIBRARY_PATH` so the env's own
`libstdc++` is loaded — required on Ubuntu 20.04):

```bash
source scripts/_preamble.sh
conda run -n graph-signal-diffusion python -c "import gsvae; print(gsvae.__version__)"
```

The bash launchers in `scripts/` source the preamble automatically; you only
need to do it manually for ad-hoc REPLs / one-liners.

## Phase status

- **P0** — Scaffold (this commit): env spec, package skeleton, Hydra configs, install bootstrapper.
- P1 — Data layer (graphs, bandlimited signals, PyG dataset).
- P2 — Model layer (encoder, decoder, p_v-weighted KL).
- P3 — Training (beta-annealing, sweep driver, smoke test).
- P4 — Evaluation (R-D metrics, spectral diagnostics, 7 plots).
